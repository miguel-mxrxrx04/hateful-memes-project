"""Reentrenamiento limpio (sin fuga) de las 4 arquitecturas clave sobre `train_85 + train_synth` (3 semillas).

Reutiliza inferencia (`predict`, `mc_logits`) y métricas (`eval_logits`) de `src/training/run_iterations.py`.
Guarda pesos en `models/weights/*_synth_best.pt` y resultados en `results/metrics/synthetic_confounders_eval.json`.

Uso: PYTHONPATH=. ./.venv/bin/python src/training/train_synthetic_confounders.py
"""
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

from src.evaluation.hitl_utils import calibration_params
from src.models.fusion_zoo import MultimodalFusionZoo
from src.training.run_experiments import seed_everything
from src.training.run_iterations import (
    BATCH_SIZE,
    SEEDS,
    eval_logits,
    load_unified_split,
    mc_logits,
    predict,
    summarize,
    take,
)

TRAIN_SYNTH_NPZ = Path("data/processed/train_synthetic_confounders.npz")
DEV_SYNTH_NPZ = Path("data/processed/dev_synth_stress.npz")
PRED_DIR = Path("results/predictions")
WEIGHTS_DIR = Path("models/weights")
OUT_JSON = Path("results/metrics/synthetic_confounders_eval.json")

KEY_MODELS: dict[str, dict] = {
    "text_only": dict(arch="text_only", epochs=15, lr=3e-4, wd=1e-2, aux=0.2, md=0.25, ls=0.0),
    "clip_concat": dict(arch="clip_concat", epochs=15, lr=3e-4, wd=1e-2, aux=0.2, md=0.25, ls=0.0),
    "clip_interaction": dict(arch="clip_interaction", epochs=15, lr=3e-4, wd=1e-2, aux=0.2, md=0.25, ls=0.0),
    "F_md0.35_ls0.05": dict(arch="clip_interaction", epochs=15, lr=3e-4, wd=1e-2, aux=0.2, md=0.35, ls=0.05),
}


def load_all_splits() -> tuple[dict, dict, dict, dict, np.ndarray]:
    """Carga `train_85`, `val_15`, `dev_human`, `dev_stress` (solo tensores) y `conf_stress`."""
    tr_all = load_unified_split("data/raw/train.jsonl")
    dev_human = load_unified_split("data/raw/dev.jsonl")
    y_all = tr_all["label"].numpy()
    tr_idx, val_idx = train_test_split(np.arange(len(y_all)), test_size=0.15, random_state=0, stratify=y_all)
    tr_85, val_15 = take(tr_all, tr_idx), take(tr_all, val_idx)
    del tr_all

    ds = np.load(DEV_SYNTH_NPZ)
    dev_stress = {k: torch.from_numpy(ds[k]) for k in ("bert", "clip_img", "clip_txt", "label")}
    return tr_85, val_15, dev_human, dev_stress, ds["conf_mask"].astype(bool)


def fit_and_eval(
    cfg: dict,
    tr_data: dict[str, torch.Tensor],
    val_15: dict[str, torch.Tensor],
    dev_human: dict[str, torch.Tensor],
    dev_stress: dict[str, torch.Tensor],
    seed: int,
    pos_weight: float,
    device: torch.device,
) -> tuple[dict, dict]:
    seed_everything(seed)
    model = MultimodalFusionZoo(arch=cfg["arch"], modality_dropout=cfg["md"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    scaler = torch.amp.GradScaler("cuda")
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=device))

    keys = ("bert", "clip_img", "clip_txt", "label")
    loader = DataLoader(TensorDataset(*[tr_data[k] for k in keys]), batch_size=BATCH_SIZE, shuffle=True,
                        num_workers=0, pin_memory=False)
    y_val = val_15["label"].numpy()
    best_auc, best_epoch, best_state = -1.0, 0, None
    torch.cuda.reset_peak_memory_stats(device)

    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        for bert, c_img, c_txt, y in loader:
            bert, c_img, c_txt, y = (t.to(device) for t in (bert, c_img, c_txt, y))
            y_s = y * (1.0 - cfg["ls"]) + 0.5 * cfg["ls"]
            with torch.amp.autocast("cuda"):
                out = model(torch.empty(len(y), 0, device=device), bert, c_img, c_txt)
                loss = bce(out["logit"], y_s) + cfg["aux"] * (bce(out["logit_text"], y_s) + bce(out["logit_image"], y_s))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        model.eval()
        auc = float(roc_auc_score(y_val, predict(model, val_15, device)[0]))
        if auc > best_auc:
            best_auc, best_epoch, best_state = auc, epoch, copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    zh, zht = predict(model, dev_human, device)
    zs, zst = predict(model, dev_stress, device)
    pack = {
        "val_z": predict(model, val_15, device)[0], "val_y": y_val,
        "dev_z": zh, "dev_zt": zht, "dev_zb": predict(model, dev_human, device, blind=True)[0],
        "dev_zmc": mc_logits(model, dev_human, device), "dev_y": dev_human["label"].numpy(),
        "stress_z": zs, "stress_zt": zst, "stress_zb": predict(model, dev_stress, device, blind=True)[0],
        "stress_zmc": mc_logits(model, dev_stress, device), "stress_y": dev_stress["label"].numpy(),
        "best_epoch": best_epoch, "val_auroc": best_auc,
        "peak_vram_gb": torch.cuda.max_memory_allocated(device) / (1024 ** 3),
    }
    del model, opt, scaler
    gc.collect()
    torch.cuda.empty_cache()
    return pack, best_state


def _score_pack(pack: dict, prefix: str, conf: np.ndarray, temp: float = 1.0) -> dict[str, float]:
    m = eval_logits(pack[f"{prefix}_z"], pack[f"{prefix}_zt"], pack[f"{prefix}_zb"],
                    pack[f"{prefix}_zmc"], pack[f"{prefix}_y"], conf, temp=temp)
    m.pop("temp", None); m.pop("tau", None)
    return m


def run() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

    tr_85, val_15, dev_human, dev_stress, conf_stress = load_all_splits()
    ts = np.load(TRAIN_SYNTH_NPZ)
    tr_aug = {k: torch.cat([tr_85[k], torch.from_numpy(ts[k])], dim=0) for k in ("bert", "clip_img", "clip_txt", "label")}

    conf_human = np.zeros(len(dev_human["label"]), dtype=bool)
    conf_human[json.load(open("data/processed/dev_confounders.json"))] = True
    y_aug = tr_aug["label"].numpy()
    pos_w_aug = float((len(y_aug) - y_aug.sum()) / y_aug.sum())

    out: dict = {
        "protocol": {
            "train_base_n": int(len(tr_85["label"])), "train_synth_added_n": int(len(tr_aug["label"]) - len(tr_85["label"])),
            "train_total_n": int(len(tr_aug["label"])), "val_internal_clean_n": int(len(val_15["label"])),
            "dev_human_n": int(len(dev_human["label"])), "dev_human_benign_confounders_n": int((conf_human & (dev_human["label"].numpy() == 0)).sum()),
            "dev_synth_stress_total_n": int(len(dev_stress["label"])), "dev_synth_stress_benign_confounders_n": int((conf_stress & (dev_stress["label"].numpy() == 0)).sum()),
            "pos_weight_augmented": round(pos_w_aug, 4), "seeds": SEEDS,
        },
        "pre_synth_on_stress_and_human": {}, "post_synth_models": {},
    }

    for name, cfg in KEY_MODELS.items():
        pre_h, pre_s = [], []
        for seed in SEEDS:
            pack, _ = fit_and_eval(cfg, tr_85, val_15, dev_human, dev_stress, seed, 1.78, device)
            np.savez_compressed(PRED_DIR / f"{name}_presynth_stress_seed{seed}.npz", **{k: np.asarray(v) for k, v in pack.items()})
            pre_h.append(_score_pack(pack, "dev", conf_human))
            pre_s.append(_score_pack(pack, "stress", conf_stress))
        out["pre_synth_on_stress_and_human"][name] = {"dev_human_79": summarize(pre_h), "dev_synth_stress_500": summarize(pre_s)}

        post_h, post_s, post_hts, post_sts, epochs, val_aucs, vrams = [], [], [], [], [], [], []
        best_val, best_state = -1.0, None
        for seed in SEEDS:
            pack, state = fit_and_eval(cfg, tr_aug, val_15, dev_human, dev_stress, seed, pos_w_aug, device)
            np.savez_compressed(PRED_DIR / f"{name}_synth_seed{seed}.npz", **{k: np.asarray(v) for k, v in pack.items()})
            epochs.append(int(pack["best_epoch"])); val_aucs.append(round(float(pack["val_auroc"]), 4)); vrams.append(float(pack["peak_vram_gb"]))
            if pack["val_auroc"] > best_val:
                best_val, best_state = pack["val_auroc"], state
            t_cal, _ = calibration_params(pack)["ts"]
            post_h.append(_score_pack(pack, "dev", conf_human)); post_s.append(_score_pack(pack, "stress", conf_stress))
            post_hts.append(_score_pack(pack, "dev", conf_human, temp=t_cal)); post_sts.append(_score_pack(pack, "stress", conf_stress, temp=t_cal))

        wpath = WEIGHTS_DIR / f"{name}_synth_best.pt"
        torch.save(best_state, wpath)
        sh, ss = summarize(post_h), summarize(post_s)
        ph_ref, ps_ref = out["pre_synth_on_stress_and_human"][name]["dev_human_79"], out["pre_synth_on_stress_and_human"][name]["dev_synth_stress_500"]
        out["post_synth_models"][name] = {
            "config": cfg, "weights_path": str(wpath), "best_epochs": epochs, "val_auroc_per_seed": val_aucs,
            "val_auroc_mean": round(float(np.mean(val_aucs)), 4), "peak_vram_gb": round(float(max(vrams)), 4),
            "dev_human_79_raw": sh, "dev_human_79_ts": summarize(post_hts),
            "dev_synth_stress_500_raw": ss, "dev_synth_stress_500_ts": summarize(post_sts),
            "delta_vs_presynth_human": {k: round(float(sh[k]["mean"] - ph_ref[k]["mean"]), 4) for k in sh},
            "delta_vs_presynth_stress": {k: round(float(ss[k]["mean"] - ps_ref[k]["mean"]), 4) for k in ss},
        }
        gc.collect()
        torch.cuda.empty_cache()

    tmp = OUT_JSON.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(out, indent=2), encoding="utf-8")
    tmp.replace(OUT_JSON)
    print(f"Guardado {OUT_JSON}")


if __name__ == "__main__":
    run()
