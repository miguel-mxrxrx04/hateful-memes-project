import argparse
import gc
import json
from pathlib import Path
import numpy as np
import torch
from tqdm import tqdm

from src.models.fusion_zoo import MultimodalFusionZoo, SUPPORTED_ARCHS
from src.training.run_experiments import LazyMultimodalDataset, seed_everything
from src.utils.selective_router import SelectiveSafetyRouter


def compute_aurc(risks: list[float], coverages: list[float]) -> float:
    """Calcula el Área bajo la Curva Risk-Coverage (menor es mejor)."""
    order = np.argsort(coverages)
    cov_sorted = np.array(coverages)[order]
    risk_sorted = np.array(risks)[order]
    return float(np.trapezoid(risk_sorted, cov_sorted))


def evaluate_single_arch(
    arch: str,
    weights_path: Path,
    dev_file: str,
    features_dir: str,
    confounder_set: set[int],
    device: torch.device,
) -> dict:
    seed_everything(42)
    dev_ds = LazyMultimodalDataset(dev_file, features_dir, arch=arch)

    model = MultimodalFusionZoo(arch=arch).to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    router = SelectiveSafetyRouter(model=model)

    records = []
    for idx in tqdm(range(len(dev_ds)), desc=f"Selective [{arch}]", leave=False):
        item = dev_ds[idx]
        res = router.route(
            item["resnet"].unsqueeze(0).to(device),
            item["bert"].unsqueeze(0).to(device),
            item["clip_img"].unsqueeze(0).to(device),
            item["clip_txt"].unsqueeze(0).to(device),
        )
        p = res["prob_joint"]
        y = int(item["label"].item())
        pred = 1 if p >= 0.5 else 0

        classic_uncertainty = 1.0 - abs(2.0 * p - 1.0)
        shortcut_penalty = max(0.0, 0.25 - res["visual_dependency_delta"]) if pred == 1 else 0.0
        diagnostic_risk_score = res["epistemic_variance"] * 10.0 + shortcut_penalty + 0.3 * classic_uncertainty

        records.append({
            "error": int(pred != y),
            "is_confounder_fp": int((idx in confounder_set) and (y == 0) and (pred == 1)),
            "classic_score": classic_uncertainty,
            "diagnostic_score": diagnostic_risk_score,
            "action": res["action"],
            "reason": res["reason"],
        })

    coverages = np.linspace(1.0, 0.5, 11).tolist()
    arch_results = {"coverages": [round(c, 2) for c in coverages], "classic": {}, "diagnostic": {}}

    for strategy, key in [("classic", "classic_score"), ("diagnostic", "diagnostic_score")]:
        sorted_recs = sorted(records, key=lambda r: r[key])
        global_risks, conf_fprs = [], []

        for cov in coverages:
            k = max(1, int(len(sorted_recs) * cov))
            accepted = sorted_recs[:k]
            global_risks.append(round(float(np.mean([r["error"] for r in accepted])), 4))
            conf_fprs.append(round(float(np.mean([r["is_confounder_fp"] for r in accepted])), 4))

        arch_results[strategy] = {
            "global_risk": global_risks,
            "confounder_fp_rate": conf_fprs,
            "aurc_global": round(compute_aurc(global_risks, coverages), 4),
            "aurc_confounders": round(compute_aurc(conf_fprs, coverages), 4),
        }

    del model, router, dev_ds
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return arch_results


def discover_available_archs(weights_dir: Path) -> list[str]:
    ordered = [a for a in SUPPORTED_ARCHS if (weights_dir / f"{a}_best.pt").exists()]
    for pt_file in sorted(weights_dir.glob("*_best.pt")):
        arch_name = pt_file.name.removesuffix("_best.pt")
        if arch_name in SUPPORTED_ARCHS and arch_name not in ordered:
            ordered.append(arch_name)
    return ordered


def evaluate_selective_routing(
    raw_dir: str = "data/raw",
    features_dir: str = "data/features",
    confounders_path: str = "data/processed/dev_confounders.json",
    weights_dir: str = "models/weights",
    archs: list[str] | None = None,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_file = f"{raw_dir}/dev.jsonl" if Path(f"{raw_dir}/dev.jsonl").exists() else f"{raw_dir}/dev_seen.jsonl"
    if Path(confounders_path).exists():
        with open(confounders_path, "r", encoding="utf-8") as f:
            confounder_set = set(json.load(f))
    else:
        confounder_set = set()

    wdir = Path(weights_dir)
    target_archs = archs if archs else discover_available_archs(wdir)
    if not target_archs:
        raise FileNotFoundError(f"No se encontraron pesos *_best.pt válidos en {wdir}")

    by_arch = {}
    print(f"Evaluación Risk-Coverage (AURC) sobre {len(target_archs)} arquitecturas: {target_archs}")
    for arch in target_archs:
        weights_path = wdir / f"{arch}_best.pt"
        if not weights_path.exists():
            print(f"  [SKIP] {arch}: no existe {weights_path}")
            continue
        arch_res = evaluate_single_arch(arch, weights_path, dev_file, features_dir, confounder_set, device)
        by_arch[arch] = arch_res
        print(
            f"  {arch:18s} | AURC Global (Clásico -> Diagnóstico): "
            f"{arch_res['classic']['aurc_global']:.4f} -> {arch_res['diagnostic']['aurc_global']:.4f} | "
            f"AURC Confounders: {arch_res['classic']['aurc_confounders']:.4f} -> {arch_res['diagnostic']['aurc_confounders']:.4f}"
        )

    primary_arch = "cross_attn" if "cross_attn" in by_arch else next(iter(by_arch))
    results = {
        "primary_arch": primary_arch,
        "coverages": by_arch[primary_arch]["coverages"],
        "classic": by_arch[primary_arch]["classic"],
        "diagnostic": by_arch[primary_arch]["diagnostic"],
        "by_arch": by_arch,
    }

    Path("results/metrics").mkdir(parents=True, exist_ok=True)
    out_path = Path("results/metrics/selective_routing_eval.json")
    tmp_path = out_path.with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)
    tmp_path.replace(out_path)

    print(f"\nEvaluación Risk-Coverage guardada en {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archs", nargs="+", default=None, help="Lista opcional de arquitecturas a evaluar")
    parser.add_argument("--weights-dir", type=str, default="models/weights")
    args = parser.parse_args()
    evaluate_selective_routing(weights_dir=args.weights_dir, archs=args.archs)
