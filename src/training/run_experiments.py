import argparse
import json
import gc
import random
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, TensorDataset
from sklearn.metrics import roc_auc_score, f1_score
from tqdm import tqdm

from src.models.fusion_zoo import MultimodalFusionZoo, SUPPORTED_ARCHS


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class LazyMultimodalDataset(Dataset):
    """Carga bajo demanda desde disco (con caché compacta memmap para evitar lecturas 32x por vistas de batch)."""
    _MODALITY_SPECS = {
        "resnet": ("_resnet.pt", (2048, 7, 7), np.float16),
        "bert": ("_distilbert.pt", (768,), np.float16),
        "clip_img": ("_clip_img.pt", (512,), np.float16),
        "clip_txt": ("_clip_txt.pt", (512,), np.float16),
    }

    def __init__(
        self,
        jsonl_path: str,
        features_dir: str = "data/features",
        arch: str = "cross_attn",
        max_samples: int | None = None,
    ):
        with open(jsonl_path, "r", encoding="utf-8") as f:
            records = [json.loads(line) for line in f]
        if max_samples is not None and max_samples < len(records):
            rng = random.Random(42)
            records = rng.sample(records, max_samples)
        self.records = records
        self.features_dir = Path(features_dir)
        self.is_clip = arch.startswith("clip_")
        self.need_resnet = (not self.is_clip) and (arch != "text_only")
        self.need_bert = (not self.is_clip) and (arch != "image_only")

        self._mmaps: dict[str, np.ndarray] = {}
        if max_samples is None and len(records) > 0:
            split_tag = Path(jsonl_path).stem
            cache_dir = self.features_dir.parent / "processed" / "mmap_cache"
            cache_dir.mkdir(parents=True, exist_ok=True)
            needed = ["clip_img", "clip_txt"] if self.is_clip else (
                (["resnet"] if self.need_resnet else []) + (["bert"] if self.need_bert else [])
            )
            for mod in needed:
                self._mmaps[mod] = self._open_or_build_mmap(cache_dir, split_tag, mod)

    def _open_or_build_mmap(self, cache_dir: Path, split_tag: str, mod: str) -> np.ndarray:
        suffix, feat_shape, dtype = self._MODALITY_SPECS[mod]
        n = len(self.records)
        first_id = self.records[0]["id"]
        last_id = self.records[-1]["id"]
        cache_path = cache_dir / f"{split_tag}_{mod}_{n}_{first_id}_{last_id}.npy"
        if not cache_path.exists():
            tmp_path = cache_dir / f"{cache_path.stem}.tmp.npy"
            mm = np.lib.format.open_memmap(tmp_path, mode="w+", dtype=dtype, shape=(n, *feat_shape))
            for i, r in enumerate(tqdm(self.records, desc=f"Compactando caché {split_tag}/{mod}", leave=False)):
                t = torch.load(self.features_dir / f"{r['id']}{suffix}", weights_only=True)
                mm[i] = t.detach().cpu().contiguous().numpy()
            mm.flush()
            del mm
            tmp_path.replace(cache_path)
        return np.load(cache_path, mmap_mode="r")

    def __len__(self) -> int:
        return len(self.records)

    def _load_modality(self, idx: int, sid, mod: str) -> torch.Tensor:
        if mod in self._mmaps:
            return torch.from_numpy(np.array(self._mmaps[mod][idx], copy=True))
        suffix = self._MODALITY_SPECS[mod][0]
        return torch.load(self.features_dir / f"{sid}{suffix}", weights_only=True)

    def __getitem__(self, idx: int) -> dict:
        r = self.records[idx]
        sid = r["id"]
        item = {"label": torch.tensor(float(r.get("label", 0)), dtype=torch.float32)}

        if self.is_clip:
            item["clip_img"] = self._load_modality(idx, sid, "clip_img")
            item["clip_txt"] = self._load_modality(idx, sid, "clip_txt")
            item["resnet"] = torch.empty(0)
            item["bert"] = torch.zeros(1, dtype=torch.float16)
        else:
            item["resnet"] = self._load_modality(idx, sid, "resnet") if self.need_resnet else torch.empty(0)
            item["bert"] = self._load_modality(idx, sid, "bert") if self.need_bert else torch.zeros(1, dtype=torch.float16)
            item["clip_img"] = torch.empty(0)
            item["clip_txt"] = torch.empty(0)

        return item


def fast_collate(batch: list[dict]) -> dict:
    """Apila tensores float16 vía NumPy para evitar el cuello de botella de torch.stack(fp16) en CPU."""
    out = {}
    for k in batch[0]:
        vals = [b[k] for b in batch]
        if vals[0].numel() == 0:
            out[k] = torch.empty((len(vals), 0), dtype=vals[0].dtype)
        elif vals[0].dtype == torch.float16:
            out[k] = torch.from_numpy(np.stack([v.numpy() for v in vals], axis=0))
        else:
            out[k] = torch.stack(vals, dim=0)
    return out


def build_smoke_loaders(arch: str = "cross_attn", batch_size: int = 16):
    is_clip = arch.startswith("clip_")
    need_resnet = (not is_clip) and (arch != "text_only")
    need_bert = (not is_clip) and (arch != "image_only")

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
            return {
                "resnet": r if need_resnet else torch.empty(0),
                "bert": b if need_bert else torch.zeros(1, dtype=torch.float16),
                "clip_img": ci if is_clip else torch.empty(0),
                "clip_txt": ct if is_clip else torch.empty(0),
                "label": y,
            }

    return (
        DataLoader(DictWrapper(_make_ds(64)), batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=False),
        DataLoader(DictWrapper(_make_ds(32)), batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=False),
        [0, 2, 4, 6, 8, 10],
    )


def run_ablation(
    architectures: list[str],
    raw_dir: str = "data/raw",
    features_dir: str = "data/features",
    confounders_path: str = "data/processed/dev_confounders.json",
    max_samples: int | None = None,
    epochs: int = 15,
    batch_size: int = 128,
    grad_accum: int = 1,
    lr: float = 3e-4,
    seeds: list[int] = [42, 1024, 2026],
    smoke_test: bool = False,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    Path("models/weights").mkdir(parents=True, exist_ok=True)
    Path("results/metrics").mkdir(parents=True, exist_ok=True)

    suffix = f"n{max_samples}" if max_samples else "full"
    out_name = "smoke_multiseed.json" if smoke_test else f"ablation_{suffix}.json"
    out_path = Path(f"results/metrics/{out_name}")

    # Cargar resultados previos si existen para ir acumulando arquitecturas incrementalmente
    if out_path.exists() and not smoke_test:
        with open(out_path, "r", encoding="utf-8") as f:
            aggregated_summary = json.load(f)
    else:
        aggregated_summary = {}

    if smoke_test:
        epochs = 2
        seeds = [42, 1024]
        confounder_idx = [0, 2, 4, 6, 8, 10]
    else:
        dev_file = f"{raw_dir}/dev.jsonl" if Path(f"{raw_dir}/dev.jsonl").exists() else f"{raw_dir}/dev_seen.jsonl"
        if Path(confounders_path).exists():
            with open(confounders_path, "r", encoding="utf-8") as f:
                confounder_idx = json.load(f)
        else:
            confounder_idx = []

    pos_weight = torch.tensor([1.78], device=device)

    for arch in architectures:
        print(f"\n=== Arquitectura: {arch} ({len(seeds)} semillas | batch_size={batch_size} | grad_accum={grad_accum} | AMP={use_amp}) ===")
        if smoke_test:
            train_ds = dev_ds = None
            train_loader, dev_loader, _ = build_smoke_loaders(arch=arch, batch_size=16)
        else:
            train_ds = LazyMultimodalDataset(f"{raw_dir}/train.jsonl", features_dir, arch=arch, max_samples=max_samples)
            dev_ds = LazyMultimodalDataset(dev_file, features_dir, arch=arch, max_samples=None)
            train_loader = DataLoader(
                train_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=False, collate_fn=fast_collate
            )
            dev_loader = DataLoader(
                dev_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=False, collate_fn=fast_collate
            )

        seed_runs = []
        best_overall_auroc = -1.0

        for seed in seeds:
            seed_everything(seed)
            model = MultimodalFusionZoo(arch=arch).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
            scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
            bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

            best_seed_auroc = -1.0
            best_seed_metrics = {}

            if use_amp:
                torch.cuda.reset_peak_memory_stats(device)

            epoch_bar = tqdm(range(1, epochs + 1), desc=f"{arch} [seed={seed}]", leave=True)
            for _ in epoch_bar:
                model.train()
                optimizer.zero_grad(set_to_none=True)
                num_batches = len(train_loader)
                for step, batch in enumerate(train_loader, start=1):
                    y = batch["label"].to(device)
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        out = model(
                            batch["resnet"].to(device),
                            batch["bert"].to(device),
                            batch["clip_img"].to(device),
                            batch["clip_txt"].to(device),
                        )
                        loss = bce(out["logit"], y) + 0.2 * (bce(out["logit_text"], y) + bce(out["logit_image"], y))
                        loss = loss / grad_accum
                    scaler.scale(loss).backward()
                    if step % grad_accum == 0 or step == num_batches:
                        scaler.step(optimizer)
                        scaler.update()
                        optimizer.zero_grad(set_to_none=True)

                model.eval()
                p_joint, p_text, p_blind, targets = [], [], [], []
                with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp):
                    for batch in dev_loader:
                        res = batch["resnet"].to(device)
                        bert = batch["bert"].to(device)
                        c_img = batch["clip_img"].to(device)
                        c_txt = batch["clip_txt"].to(device)

                        out = model(res, bert, c_img, c_txt)
                        out_blind = model(torch.zeros_like(res), bert, torch.zeros_like(c_img), c_txt)

                        p_joint.extend(torch.sigmoid(out["logit"]).float().cpu().numpy())
                        p_text.extend(torch.sigmoid(out["logit_text"]).float().cpu().numpy())
                        p_blind.extend(torch.sigmoid(out_blind["logit"]).float().cpu().numpy())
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

                peak_vram_gb = (torch.cuda.max_memory_allocated(device) / (1024 ** 3)) if use_amp else 0.0
                epoch_bar.set_postfix(auroc=f"{auroc:.4f}", best=f"{best_seed_auroc:.4f}", vram=f"{peak_vram_gb:.2f}GB")

            seed_runs.append(best_seed_metrics)

            del model, optimizer, scaler
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        agg = {}
        for metric_key in ["auroc", "f1", "fpr_confounders", "shortcut_gap", "visual_delta"]:
            vals = [r[metric_key] for r in seed_runs]
            agg[f"{metric_key}_mean"] = round(float(np.mean(vals)), 4)
            agg[f"{metric_key}_std"] = round(float(np.std(vals)), 4)
        aggregated_summary[arch] = agg

        # Guardado incremental atómico tras cada arquitectura (preservando claves previas)
        tmp_path = out_path.with_suffix(".json.tmp")
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(aggregated_summary, f, indent=4)
        tmp_path.replace(out_path)

        print(f"  AUROC: {agg['auroc_mean']:.4f} ± {agg['auroc_std']:.4f} | "
              f"F1: {agg['f1_mean']:.4f} ± {agg['f1_std']:.4f} | "
              f"FPR Confounders: {agg['fpr_confounders_mean']:.4f} ± {agg['fpr_confounders_std']:.4f} | "
              f"Delta Vis: {agg['visual_delta_mean']:.4f}")

        # Liberar memoria explícitamente entre arquitecturas
        del train_loader, dev_loader, train_ds, dev_ds
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"\nResumen acumulado guardado en {out_path}")


if __name__ == "__main__":
    all_archs = list(SUPPORTED_ARCHS)
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--archs", nargs="+", default=all_archs, help="Lista de arquitecturas a ejecutar")
    args = parser.parse_args()
    run_ablation(
        architectures=args.archs,
        max_samples=args.max_samples,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        smoke_test=args.smoke_test,
    )