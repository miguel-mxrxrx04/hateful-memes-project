"""Iteraciones controladas sobre clip_interaction (protocolo sin fuga) + baselines re-entrenados con el mismo protocolo.

Protocolo: train.jsonl se divide (estratificado, semilla fija) en 85 % entrenamiento / 15 % validación. La época se elige
con AUROC de validación; Temperature Scaling y umbral se ajustan en validación; `dev` solo se usa para reportar.

Uso: PYTHONPATH=. python src/training/run_iterations.py --variants clip_interaction B1_ls0.05 ...
     PYTHONPATH=. python src/training/run_iterations.py --reselect          # reaplica la regla de selección sin entrenar
"""
import argparse
import copy
import gc
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from src.evaluation.hitl_utils import calibration_params, core_metrics, ece_score, route_scores, sigmoid
from src.models.fusion_zoo import MultimodalFusionZoo
from src.training.run_experiments import LazyMultimodalDataset, fast_collate, seed_everything

SEEDS = [42, 1024, 2026]
BATCH_SIZE = 128
MC_PASSES = 5
PRED_DIR = Path("results/predictions")
OUT_JSON = Path("results/metrics/iterations_clip_interaction.json")
VAL_TOL = 0.002   # tolerancia (AUROC de validación) para considerar equivalentes a los mejores candidatos
BASE = dict(arch="clip_interaction", epochs=15, lr=3e-4, wd=1e-2, aux=0.2, md=0.25, ls=0.0)
VARIANTS: dict[str, dict] = {
    # baselines (mismo protocolo)
    "text_only": {**BASE, "arch": "text_only"},
    "clip_concat": {**BASE, "arch": "clip_concat"},
    "clip_hadamard": {**BASE, "arch": "clip_hadamard"},
    "clip_interaction": dict(BASE),
    # Exp B: regularización anti-atajo (un cambio cada vez)
    "B1_ls0.05": {**BASE, "ls": 0.05},
    "B2_md0.20": {**BASE, "md": 0.20},
    "B3_md0.35": {**BASE, "md": 0.35},
    # Exp C: pérdida auxiliar / weight decay
    "C1_aux0.10": {**BASE, "aux": 0.10},
    "C2_aux0.40": {**BASE, "aux": 0.40},
    "C3_wd0.05": {**BASE, "wd": 5e-2},
    # Candidato confirmatorio, fijado a priori: combina lo que mostró señal en Exp. A/B. No entra en la selección.
    "F_md0.35_ls0.05": {**BASE, "md": 0.35, "ls": 0.05},
}


def load_split(path: str, arch: str) -> dict[str, torch.Tensor]:
    """Carga las características de un split como tensores fp16 compactos (CLIP: 2x512 por muestra)."""
    ds = LazyMultimodalDataset(path, "data/features", arch=arch)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=False, collate_fn=fast_collate)
    parts: dict[str, list] = {}
    for batch in loader:
        for k, v in batch.items():
            parts.setdefault(k, []).append(v)
    out = {k: torch.cat(v) for k, v in parts.items()}
    out.pop("resnet")  # ningún modelo de estas iteraciones usa ResNet
    return out


def load_unified_split(path: str) -> dict[str, torch.Tensor]:
    """Carga un split con embeddings `bert` (768) y `clip_img`/`clip_txt` (512) en `fp16` sin cargar ResNet."""
    feats = load_split(path, "clip_interaction")
    feats["bert"] = load_split(path, "text_only")["bert"]
    return feats


def take(feats: dict[str, torch.Tensor], idx: np.ndarray) -> dict[str, torch.Tensor]:
    return {k: v[idx] for k, v in feats.items()}


@torch.no_grad()
def predict(model: nn.Module, feats: dict, device: torch.device, blind: bool = False) -> tuple[np.ndarray, np.ndarray]:
    z, zt = [], []
    n = len(feats["label"])
    for i in range(0, n, BATCH_SIZE):
        b = {k: v[i:i + BATCH_SIZE].to(device) for k, v in feats.items()}
        c_img = torch.zeros_like(b["clip_img"]) if blind else b["clip_img"]
        with torch.amp.autocast("cuda"):
            out = model(torch.empty(len(b["label"]), 0, device=device), b["bert"], c_img, b["clip_txt"])
        z.append(out["logit"].float().cpu().numpy())
        zt.append(out["logit_text"].float().cpu().numpy())
    return np.concatenate(z), np.concatenate(zt)


def mc_logits(model: nn.Module, feats: dict, device: torch.device) -> np.ndarray:
    """MC-Dropout (solo nn.Dropout activo, como SelectiveSafetyRouter)."""
    model.eval()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()
    out = np.stack([predict(model, feats, device)[0] for _ in range(MC_PASSES)])
    model.eval()
    return out


def fit_best_head(
    cfg: dict,
    tr: dict[str, torch.Tensor],
    val: dict[str, torch.Tensor],
    seed: int,
    device: torch.device,
    pos_weight: float = 1.78,
) -> tuple[nn.Module, dict, int, float, float]:
    """Entrena una cabeza de fusión en AMP seleccionando la mejor época exclusivamente en `val`."""
    seed_everything(seed)
    model = MultimodalFusionZoo(arch=cfg["arch"], modality_dropout=cfg["md"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=device))
    keys = ("bert", "clip_img", "clip_txt", "label")
    loader = DataLoader(
        TensorDataset(*[tr[k] for k in keys]),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=False,
    )
    y_val = val["label"].numpy()
    best_auc, best_state, best_epoch = -1.0, None, 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        for bert, c_img, c_txt, y in loader:
            bert, c_img, c_txt, y = (t.to(device) for t in (bert, c_img, c_txt, y))
            y_s = y * (1.0 - cfg["ls"]) + 0.5 * cfg["ls"]
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                out = model(torch.empty(len(y), 0, device=device), bert, c_img, c_txt)
                loss = bce(out["logit"], y_s) + cfg["aux"] * (bce(out["logit_text"], y_s) + bce(out["logit_image"], y_s))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        model.eval()
        auc = float(roc_auc_score(y_val, predict(model, val, device)[0]))
        if auc > best_auc:
            best_auc, best_epoch, best_state = auc, epoch, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    peak_vram = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else 0.0
    del opt, scaler
    return model, best_state, best_epoch, best_auc, peak_vram


def train_one(cfg: dict, tr: dict, val: dict, dev: dict, seed: int, device: torch.device) -> dict:
    model, best_state, best_epoch, best_auc, peak_vram = fit_best_head(cfg, tr, val, seed, device)
    z, zt = predict(model, dev, device)
    res = {
        "dev_z": z, "dev_zt": zt, "dev_zb": predict(model, dev, device, blind=True)[0],
        "dev_zmc": mc_logits(model, dev, device), "val_z": predict(model, val, device)[0],
        "val_y": val["label"].numpy(), "dev_y": dev["label"].numpy(),
        "best_epoch": best_epoch, "val_auroc": best_auc, "peak_vram_gb": peak_vram,
    }
    del model, best_state
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return res


def eval_logits(
    z: np.ndarray,
    zt: np.ndarray,
    zb: np.ndarray,
    zmc: np.ndarray,
    y: np.ndarray,
    conf: np.ndarray,
    temp: float = 1.0,
    tau: float = 0.5,
) -> dict[str, float]:
    """Evalúa métricas completas (AUROC, F1, FPR@TPR60, AURC, ECE y dependencias modales) desde logits."""
    s = route_scores(z, zb, zmc, temp, tau)
    m = core_metrics(y, conf, z, s["pred"], s["classic"], s["diagnostic"])
    p, p_txt, p_blind = sigmoid(z), sigmoid(zt), sigmoid(zb)
    m.update(
        ece=ece_score(sigmoid(z / temp), y),
        shortcut_gap=float(np.mean(np.abs(p - p_txt))),
        visual_delta=float(np.mean(np.abs(p - p_blind))),
        temp=temp,
        tau=tau,
    )
    return m


def seed_metrics(r: dict, conf: np.ndarray, temp: float, tau: float) -> dict[str, float]:
    return eval_logits(r["dev_z"], r["dev_zt"], r["dev_zb"], r["dev_zmc"], r["dev_y"], conf, temp, tau)


def summarize(per_seed: list[dict]) -> dict:
    return {k: {"mean": round(float(np.mean([m[k] for m in per_seed])), 4),
                "std": round(float(np.std([m[k] for m in per_seed])), 4)} for k in per_seed[0]}


def mean_val_auroc(name: str) -> float:
    return float(np.mean([float(np.load(PRED_DIR / f"{name}_seed{s}.npz")["val_auroc"]) for s in SEEDS]))


def select_winner(variants: dict) -> dict:
    """Regla v2 invariante al punto de operación (reemplaza a v1 basada en FPR a umbral fijo 0.5).

    1) Filtro sin fuga: conserva variantes dentro de VAL_TOL del máximo AUROC en validación interna (`val_auroc`).
       También registra `val_only_leader` (máximo estricto en validación interna sin tocar `dev`).
    2) Desempate de seguridad en confounders (modo canónico `raw`, sin desplazamiento de umbral):
       minimiza `fpr_conf_at_tpr60 + aurc_c_diag` (FPR en confounders a TPR=0.60 + AURC Confounders diagnóstico).
    El candidato confirmatorio `F_md0.35_ls0.05` queda fuera del pool exploratorio.
    """
    pool = {n: v for n, v in variants.items() if n == "clip_interaction" or n.startswith(("B", "C"))}
    val = {n: mean_val_auroc(n) for n in pool}
    val_leader = max(val, key=val.get)
    max_val = val[val_leader]

    def score_fn(name: str) -> float:
        m = pool[name]["modes"]["raw"]
        return float(m["fpr_conf_at_tpr60"]["mean"] + m["aurc_c_diag"]["mean"])

    ref_score = score_fn("clip_interaction")
    best_name, best_score = "clip_interaction", ref_score
    for name in pool:
        if val[name] < max_val - VAL_TOL:
            continue
        sc = score_fn(name)
        if sc < best_score - 1e-9:
            best_name, best_score = name, sc

    m_best = pool[best_name]["modes"]["raw"]
    return {
        "variant": best_name,
        "mode": "raw",
        "rule": "v2_val_auroc_and_tpr60_aurc_conf",
        "val_auroc": round(val[best_name], 4),
        "val_only_leader": {"variant": val_leader, "val_auroc": round(max_val, 4)},
        "objective_fpr60_plus_aurc_conf": round(best_score, 4),
        "baseline_objective": round(ref_score, 4),
        "fpr_conf_at_tpr60": m_best["fpr_conf_at_tpr60"]["mean"],
        "aurc_c_diag": m_best["aurc_c_diag"]["mean"],
    }


def reselect(path: Path) -> None:
    """Reaplica la regla v2 sobre resultados ya calculados (sin reentrenar), conservando la decisión v1."""
    results = json.load(open(path))
    old = results.get("winner")
    if old and not str(old.get("rule", "")).startswith("v2"):
        results["winner_v1_deprecated"] = old
    for name, v in results["variants"].items():
        v["val_auroc_mean"] = round(mean_val_auroc(name), 4)
    results["winner"] = select_winner(results["variants"])
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(results, indent=2), encoding="utf-8")
    tmp.replace(path)
    print("Ganador (regla v2):", results["winner"], "| v1 obsoleto:", results.get("winner_v1_deprecated"))


def run(names: list[str], out_json: Path = OUT_JSON) -> None:
    device = torch.device("cuda")
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    conf = np.zeros(500, dtype=bool)
    conf[json.load(open("data/processed/dev_confounders.json"))] = True
    results = json.load(open(out_json)) if out_json.exists() else {"variants": {}}
    data_cache: dict[str, tuple] = {}

    for name in names:
        cfg = VARIANTS[name]
        family = "text" if cfg["arch"] == "text_only" else "clip"
        if family not in data_cache:
            train_all = load_split("data/raw/train.jsonl", cfg["arch"])
            dev = load_split("data/raw/dev.jsonl", cfg["arch"])
            tr_idx, val_idx = train_test_split(np.arange(len(train_all["label"])), test_size=0.15, random_state=0,
                                               stratify=train_all["label"].numpy())
            data_cache[family] = (take(train_all, tr_idx), take(train_all, val_idx), dev)
            del train_all
        tr, val, dev = data_cache[family]
        print(f"\n=== {name} | {cfg} ===", flush=True)
        runs = []
        for seed in SEEDS:
            r = train_one(cfg, tr, val, dev, seed, device)
            np.savez_compressed(PRED_DIR / f"{name}_seed{seed}.npz", **{k: np.asarray(v) for k, v in r.items()})
            runs.append(r)
            print(f"  seed={seed} epoch*={r['best_epoch']} val_auroc={r['val_auroc']:.4f} vram={r['peak_vram_gb']:.2f}GB", flush=True)
        params = [calibration_params(r) for r in runs]
        per_seed_raw = [seed_metrics(r, conf, *p["raw"]) for r, p in zip(runs, params)]
        modes = {mode: summarize([seed_metrics(r, conf, *p[mode]) for r, p in zip(runs, params)])
                 for mode in ("raw", "ts", "thr", "ts_thr")}
        entry = {
            "config": cfg,
            "best_epochs": [r["best_epoch"] for r in runs],
            "val_auroc_per_seed": [round(float(r["val_auroc"]), 4) for r in runs],
            "val_auroc_mean": round(float(np.mean([r["val_auroc"] for r in runs])), 4),
            "val_auroc_std": round(float(np.std([r["val_auroc"] for r in runs])), 4),
            "peak_vram_gb": round(float(max(r["peak_vram_gb"] for r in runs)), 4),
            "per_seed_raw": [{k: round(float(v), 4) for k, v in sr.items()} for sr in per_seed_raw],
            "modes": modes,
        }
        if OUT_JSON.exists() and out_json != OUT_JSON:
            base_it = json.load(open(OUT_JSON))
            if "clip_interaction" in base_it.get("variants", {}):
                ref = base_it["variants"]["clip_interaction"]["modes"]["raw"]
                entry["delta_vs_clip_interaction_raw"] = {
                    k: round(float(modes["raw"][k]["mean"] - ref[k]["mean"]), 4) for k in modes["raw"]
                }
        results["variants"][name] = entry
        m = modes["raw"]
        print(f"  RAW  AUROC {m['auroc']['mean']:.4f}±{m['auroc']['std']:.4f} F1 {m['f1']['mean']:.4f} "
              f"FPRc {m['fpr_conf']['mean']:.4f} FPR@TPR60 {m['fpr_conf_at_tpr60']['mean']:.4f} ECE {m['ece']['mean']:.4f}", flush=True)
        m = modes["ts_thr"]
        print(f"  TS+τ AUROC {m['auroc']['mean']:.4f} F1 {m['f1']['mean']:.4f} FPRc {m['fpr_conf']['mean']:.4f} "
              f"ECE {m['ece']['mean']:.4f} (T={m['temp']['mean']:.2f}, τ={m['tau']['mean']:.3f})", flush=True)
        tmp = out_json.with_suffix(".json.tmp")
        if "clip_interaction" in results["variants"] and out_json == OUT_JSON:
            results["winner"] = select_winner(results["variants"])
        tmp.write_text(json.dumps(results, indent=2), encoding="utf-8")
        tmp.replace(out_json)
        gc.collect()
        torch.cuda.empty_cache()
    print("\nGanador provisional:", results.get("winner"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", nargs="+", default=["clip_interaction"], choices=list(VARIANTS))
    parser.add_argument("--out", type=Path, default=OUT_JSON, help="JSON de salida (se fusiona con el existente)")
    parser.add_argument("--reselect", action="store_true", help="Solo reaplica la regla de selección v2 (sin entrenar)")
    args = parser.parse_args()
    reselect(args.out) if args.reselect else run(args.variants, args.out)
