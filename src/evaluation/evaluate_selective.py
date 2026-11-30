import json
from pathlib import Path
import numpy as np
import torch

from src.models.fusion_zoo import MultimodalFusionZoo
from src.training.run_experiments import CachedMultimodalDataset
from src.utils.selective_router import SelectiveSafetyRouter


def compute_aurc(risks: list[float], coverages: list[float]) -> float:
    """Calcula el Área bajo la Curva Risk-Coverage (menor es mejor)."""
    order = np.argsort(coverages)
    cov_sorted = np.array(coverages)[order]
    risk_sorted = np.array(risks)[order]
    return float(np.trapezoid(risk_sorted, cov_sorted))


def evaluate_selective_routing(
    raw_dir: str = "data/raw",
    features_dir: str = "data/features",
    confounders_path: str = "data/processed/dev_confounders.json",
    weights_path: str = "models/weights/cross_attn_best.pt",
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_file = f"{raw_dir}/dev.jsonl" if Path(f"{raw_dir}/dev.jsonl").exists() else f"{raw_dir}/dev_seen.jsonl"
    dev_ds = CachedMultimodalDataset(dev_file, features_dir)
    confounder_set = set(json.load(open(confounders_path))) if Path(confounders_path).exists() else set()

    model = MultimodalFusionZoo(arch="cross_attn").to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    router = SelectiveSafetyRouter(model=model)

    records = []
    for idx in range(len(dev_ds)):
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
    results = {"coverages": [round(c, 2) for c in coverages], "classic": {}, "diagnostic": {}}

    for strategy, key in [("classic", "classic_score"), ("diagnostic", "diagnostic_score")]:
        sorted_recs = sorted(records, key=lambda r: r[key])
        global_risks, conf_fprs = [], []

        for cov in coverages:
            k = max(1, int(len(sorted_recs) * cov))
            accepted = sorted_recs[:k]
            global_risks.append(round(float(np.mean([r["error"] for r in accepted])), 4))
            conf_fprs.append(round(float(np.mean([r["is_confounder_fp"] for r in accepted])), 4))

        results[strategy] = {
            "global_risk": global_risks,
            "confounder_fp_rate": conf_fprs,
            "aurc_global": round(compute_aurc(global_risks, coverages), 4),
            "aurc_confounders": round(compute_aurc(conf_fprs, coverages), 4),
        }

    Path("results/metrics").mkdir(parents=True, exist_ok=True)
    with open("results/metrics/selective_routing_eval.json", "w") as f:
        json.dump(results, f, indent=4)

    print("Evaluación Risk-Coverage completada:")
    print(f"  AURC Global (Clásico vs. Diagnóstico):      {results['classic']['aurc_global']} -> {results['diagnostic']['aurc_global']}")
    print(f"  AURC Confounders (Clásico vs. Diagnóstico): {results['classic']['aurc_confounders']} -> {results['diagnostic']['aurc_confounders']}")


if __name__ == "__main__":
    evaluate_selective_routing()
