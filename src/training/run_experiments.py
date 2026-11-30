import argparse
import json
import random
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, TensorDataset
from sklearn.metrics import roc_auc_score, f1_score

from src.models.fusion_zoo import MultimodalFusionZoo


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class CachedMultimodalDataset(Dataset):
    def __init__(self, jsonl_path: str, features_dir: str = "data/features", max_samples: int | None = None):
        records = [json.loads(line) for line in open(jsonl_path, "r", encoding="utf-8")]
        if max_samples is not None and max_samples < len(records):
            rng = random.Random(42)
            records = rng.sample(records, max_samples)
        self.records = records
        self.features_dir = Path(features_dir)
        self.cache = {idx: self._load_item(idx) for idx in range(len(self.records))}

    def _load_item(self, idx: int) -> dict:
        r = self.records[idx]
        sid = r["id"]
        return {
            "resnet": torch.load(self.features_dir / f"{sid}_resnet.pt", weights_only=True),
            "bert": torch.load(self.features_dir / f"{sid}_distilbert.pt", weights_only=True),
            "clip_img": torch.load(self.features_dir / f"{sid}_clip_img.pt", weights_only=True),
            "clip_txt": torch.load(self.features_dir / f"{sid}_clip_txt.pt", weights_only=True),
            "label": torch.tensor(float(r.get("label", 0)), dtype=torch.float32),
        }

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        return self.cache[idx]


def build_smoke_loaders(batch_size: int = 16):
    def _make_ds(n: int):
        res = torch.randn(n, 2048, 7, 7, dtype=torch.float16)
        bert = torch.randn(n, 768, dtype=torch.float16)
        c_img = torch.randn(n, 512, dtype=torch.float16)
        c_txt = torch.randn(n, 512, dtype=torch.float16)
        labels = torch.randint(0, 2, (n,), dtype=torch.float32)
        return TensorDataset(res, bert, c_img, c_txt, labels)

    class DictWrapper(Dataset):
        def __init__(self, tds):
            self.tds = tds
        def __len__(self):
            return len(self.tds)
        def __getitem__(self, idx):
            r, b, ci, ct, y = self.tds[idx]
            return {"resnet": r, "bert": b, "clip_img": ci, "clip_txt": ct, "label": y}

    return (
        DataLoader(DictWrapper(_make_ds(64)), batch_size=batch_size, shuffle=True),
        DataLoader(DictWrapper(_make_ds(32)), batch_size=batch_size, shuffle=False),
        [0, 2, 4, 6, 8, 10],
    )


def run_ablation(
    raw_dir: str = "data/raw",
    features_dir: str = "data/features",
    confounders_path: str = "data/processed/dev_confounders.json",
    max_samples: int | None = None,
    epochs: int = 15,
    batch_size: int = 64,
    lr: float = 3e-4,
    seeds: list[int] = [42, 1024, 2026],
    smoke_test: bool = False,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Path("models/weights").mkdir(parents=True, exist_ok=True)
    Path("results/metrics").mkdir(parents=True, exist_ok=True)

    if smoke_test:
        print("Ejecutando validación multi-semilla en modo --smoke-test...")
        train_loader, dev_loader, confounder_idx = build_smoke_loaders(batch_size=16)
        epochs = 2
        seeds = [42, 1024]
    else:
        train_ds = CachedMultimodalDataset(f"{raw_dir}/train.jsonl", features_dir, max_samples=max_samples)
        dev_file = f"{raw_dir}/dev.jsonl" if Path(f"{raw_dir}/dev.jsonl").exists() else f"{raw_dir}/dev_seen.jsonl"
        dev_ds = CachedMultimodalDataset(dev_file, features_dir, max_samples=None)
        print(f"Train samples: {len(train_ds)} | Dev samples: {len(dev_ds)}")
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        dev_loader = DataLoader(dev_ds, batch_size=batch_size, shuffle=False)
        confounder_idx = json.load(open(confounders_path)) if Path(confounders_path).exists() else []

    architectures = [
        "text_only",
        "image_only",
        "concat",
        "hadamard",
        "cross_attn",
        "clip_concat",
        "clip_hadamard",
    ]

    pos_weight = torch.tensor([1.78], device=device)
    aggregated_summary = {}

    for arch in architectures:
        print(f"\n=== Arquitectura: {arch} ({len(seeds)} semillas) ===")
        seed_runs = []
        best_overall_auroc = -1.0

        for seed in seeds:
            seed_everything(seed)
            model = MultimodalFusionZoo(arch=arch).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
            bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

            best_seed_auroc = -1.0
            best_seed_metrics = {}

            for _ in range(epochs):
                model.train()
                for batch in train_loader:
                    y = batch["label"].to(device)
                    optimizer.zero_grad()
                    out = model(
                        batch["resnet"].to(device),
                        batch["bert"].to(device),
                        batch["clip_img"].to(device),
                        batch["clip_txt"].to(device),
                    )
                    loss = bce(out["logit"], y) + 0.2 * (bce(out["logit_text"], y) + bce(out["logit_image"], y))
                    loss.backward()
                    optimizer.step()

                model.eval()
                p_joint, p_text, p_blind, targets = [], [], [], []
                with torch.no_grad():
                    for batch in dev_loader:
                        res = batch["resnet"].to(device)
                        bert = batch["bert"].to(device)
                        c_img = batch["clip_img"].to(device)
                        c_txt = batch["clip_txt"].to(device)

                        out = model(res, bert, c_img, c_txt)
                        out_blind = model(torch.zeros_like(res), bert, torch.zeros_like(c_img), c_txt)

                        p_joint.extend(torch.sigmoid(out["logit"]).cpu().numpy())
                        p_text.extend(torch.sigmoid(out["logit_text"]).cpu().numpy())
                        p_blind.extend(torch.sigmoid(out_blind["logit"]).cpu().numpy())
                        targets.extend(batch["label"].numpy())

                p_joint = np.array(p_joint)
                p_text = np.array(p_text)
                p_blind = np.array(p_blind)
                targets = np.array(targets)
                auroc = float(roc_auc_score(targets, p_joint)) if len(np.unique(targets)) > 1 else 0.5

                if auroc >= best_seed_auroc:
                    best_seed_auroc = auroc
                    preds_bin = (p_joint >= 0.5).astype(int)
                    f1 = float(f1_score(targets, preds_bin, zero_division=0))

                    fpr_conf = 0.0
                    if confounder_idx:
                        c_targets = targets[confounder_idx]
                        c_preds = preds_bin[confounder_idx]
                        benign = (c_targets == 0)
                        fpr_conf = float(c_preds[benign].mean()) if benign.sum() > 0 else 0.0

                    best_seed_metrics = {
                        "auroc": best_seed_auroc,
                        "f1": f1,
                        "fpr_confounders": fpr_conf,
                        "shortcut_gap": float(np.mean(np.abs(p_joint - p_text))),
                        "visual_delta": float(np.mean(np.abs(p_joint - p_blind))),
                    }

                    if not smoke_test and best_seed_auroc > best_overall_auroc:
                        best_overall_auroc = best_seed_auroc
                        torch.save(model.state_dict(), f"models/weights/{arch}_best.pt")

            seed_runs.append(best_seed_metrics)

        agg = {}
        for metric_key in ["auroc", "f1", "fpr_confounders", "shortcut_gap", "visual_delta"]:
            vals = [r[metric_key] for r in seed_runs]
            agg[f"{metric_key}_mean"] = round(float(np.mean(vals)), 4)
            agg[f"{metric_key}_std"] = round(float(np.std(vals)), 4)
        aggregated_summary[arch] = agg
        print(f"  AUROC: {agg['auroc_mean']:.4f} ± {agg['auroc_std']:.4f} | "
              f"FPR Confounders: {agg['fpr_confounders_mean']:.4f} ± {agg['fpr_confounders_std']:.4f} | "
              f"Delta Vis: {agg['visual_delta_mean']:.4f}")

    suffix = f"n{max_samples}" if max_samples else "full"
    out_name = "smoke_multiseed.json" if smoke_test else f"ablation_{suffix}.json"
    with open(f"results/metrics/{out_name}", "w") as f:
        json.dump(aggregated_summary, f, indent=4)
    print(f"\nResumen guardado en results/metrics/{out_name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=15)
    args = parser.parse_args()
    run_ablation(max_samples=args.max_samples, epochs=args.epochs, smoke_test=args.smoke_test)
