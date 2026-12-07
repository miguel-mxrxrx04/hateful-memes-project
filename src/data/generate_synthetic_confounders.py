"""Generación disjunta de benign confounders sintéticos sin fuga de datos (data leakage).

Aislamiento garantizado:
- `train_synthetic_confounders.npz`: usa exclusivamente el 85 % de entrenamiento (`train_85`),
  excluyendo índices de `val_15` y cualquier texto presente en `val_15` o `dev`.
- `dev_synth_stress.npz`: usa exclusivamente muestras de `dev.jsonl` (500 benign confounders sintéticos
  + 250 positivos reales de `dev`), preservando intacto `dev_confounders.json` (`dev_human_79`).

Uso: PYTHONPATH=. ./.venv/bin/python src/data/generate_synthetic_confounders.py
"""
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from src.training.run_iterations import load_unified_split

OUT_DIR = Path("data/processed")
TRAIN_SYNTH_PATH = OUT_DIR / "train_synthetic_confounders.npz"
DEV_SYNTH_PATH = OUT_DIR / "dev_synth_stress.npz"
META_PATH = OUT_DIR / "synthetic_confounders_meta.json"


def _norm_text(t: str) -> str:
    return " ".join(t.strip().lower().split())


def _l2_norm(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def _pair_counterfactuals(
    pos_pool: np.ndarray,
    neg_pool: np.ndarray,
    clip_img: np.ndarray,
    clip_txt: np.ndarray,
    texts_norm: list[str],
    pairs_per_pos: int,
    max_pairs: int | None,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Empareja textos positivos con imágenes benignas no duplicadas del mismo split (50 % ortogonales, 50 % superficie)."""
    v_hat = _l2_norm(clip_img.astype(np.float32))
    t_hat = _l2_norm(clip_txt.astype(np.float32))
    pos_candidates = pos_pool.copy()
    rng.shuffle(pos_candidates)
    if max_pairs is not None:
        pos_candidates = pos_candidates[: max(1, (max_pairs + pairs_per_pos - 1) // pairs_per_pos)]

    v_neg = v_hat[neg_pool]
    usage = np.zeros(len(neg_pool), dtype=np.int32)
    src_txt, src_img, modes = [], [], []

    for p_idx in pos_candidates:
        cos_vv, cos_vt = v_neg @ v_hat[p_idx], v_neg @ t_hat[p_idx]
        same_txt = np.array([texts_norm[n] == texts_norm[p_idx] for n in neg_pool])
        valid = (~same_txt) & (cos_vv < 0.45)
        if valid.sum() < pairs_per_pos:
            valid = ~same_txt

        for _ in range(pairs_per_pos):
            if max_pairs is not None and len(src_txt) >= max_pairs:
                break
            if len(src_txt) % 2 == 0:
                band, tag = valid & (cos_vt <= np.quantile(cos_vt[valid], 0.45)), 0
            else:
                q_lo, q_hi = np.quantile(cos_vt[valid], [0.45, 0.85])
                band, tag = valid & (cos_vt > q_lo) & (cos_vt <= q_hi), 1
            cand = np.where(band)[0]
            if len(cand) == 0:
                cand = np.where(valid)[0]

            least_used = cand[usage[cand] == usage[cand].min()]
            chosen = int(rng.choice(least_used))
            usage[chosen] += 1
            valid[chosen] = False
            src_txt.append(int(p_idx))
            src_img.append(int(neg_pool[chosen]))
            modes.append(tag)

    txt_arr, img_arr = np.array(src_txt, dtype=np.int64), np.array(src_img, dtype=np.int64)
    stats = {
        "n_pairs": int(len(txt_arr)),
        "unique_source_texts": int(len(np.unique(txt_arr))),
        "unique_benign_images": int(len(np.unique(img_arr))),
        "orthogonal_fraction": round(float(np.mean(np.array(modes) == 0)), 4),
        "cos_vt_mean": round(float(np.sum(v_hat[img_arr] * t_hat[txt_arr], axis=1).mean()), 4),
        "cos_vt_std": round(float(np.sum(v_hat[img_arr] * t_hat[txt_arr], axis=1).std()), 4),
        "cos_vv_orig_mean": round(float(np.sum(v_hat[img_arr] * v_hat[txt_arr], axis=1).mean()), 4),
    }
    return txt_arr, img_arr, stats


def generate(n_train_synth: int = 800, dev_pairs_per_pos: int = 2) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train_texts = [_norm_text(json.loads(l)["text"]) for l in open("data/raw/train.jsonl", encoding="utf-8")]
    dev_texts = [_norm_text(json.loads(l)["text"]) for l in open("data/raw/dev.jsonl", encoding="utf-8")]

    tr_feats = load_unified_split("data/raw/train.jsonl")
    dev_feats = load_unified_split("data/raw/dev.jsonl")

    y_train = tr_feats["label"].numpy()
    tr_idx, val_idx = train_test_split(np.arange(len(y_train)), test_size=0.15, random_state=0, stratify=y_train)
    forbidden = {train_texts[i] for i in val_idx} | set(dev_texts)
    tr_pos = np.array([i for i in tr_idx if y_train[i] == 1 and train_texts[i] not in forbidden], dtype=np.int64)
    tr_neg = np.array([i for i in tr_idx if y_train[i] == 0 and train_texts[i] not in forbidden], dtype=np.int64)

    tr_t, tr_i, tr_stats = _pair_counterfactuals(
        tr_pos, tr_neg, tr_feats["clip_img"].numpy(), tr_feats["clip_txt"].numpy(),
        train_texts, pairs_per_pos=1, max_pairs=n_train_synth, rng=np.random.default_rng(2026),
    )
    np.savez_compressed(
        TRAIN_SYNTH_PATH,
        bert=tr_feats["bert"].numpy()[tr_t],
        clip_txt=tr_feats["clip_txt"].numpy()[tr_t],
        clip_img=tr_feats["clip_img"].numpy()[tr_i],
        label=np.zeros(len(tr_t), dtype=np.float32),
        src_txt_idx=tr_t,
        src_img_idx=tr_i,
    )

    y_dev = dev_feats["label"].numpy()
    dev_pos, dev_neg = np.where(y_dev == 1)[0], np.where(y_dev == 0)[0]
    dev_t, dev_i, dev_stats = _pair_counterfactuals(
        dev_pos, dev_neg, dev_feats["clip_img"].numpy(), dev_feats["clip_txt"].numpy(),
        dev_texts, pairs_per_pos=dev_pairs_per_pos, max_pairs=None, rng=np.random.default_rng(42),
    )
    np.savez_compressed(
        DEV_SYNTH_PATH,
        bert=np.concatenate([dev_feats["bert"].numpy()[dev_pos], dev_feats["bert"].numpy()[dev_t]], axis=0),
        clip_txt=np.concatenate([dev_feats["clip_txt"].numpy()[dev_pos], dev_feats["clip_txt"].numpy()[dev_t]], axis=0),
        clip_img=np.concatenate([dev_feats["clip_img"].numpy()[dev_pos], dev_feats["clip_img"].numpy()[dev_i]], axis=0),
        label=np.concatenate([np.ones(len(dev_pos), dtype=np.float32), np.zeros(len(dev_t), dtype=np.float32)]),
        conf_mask=np.concatenate([np.zeros(len(dev_pos), dtype=bool), np.ones(len(dev_t), dtype=bool)]),
        synth_src_txt_idx=dev_t,
        synth_src_img_idx=dev_i,
    )

    assert set(tr_t).isdisjoint(val_idx) and set(tr_i).isdisjoint(val_idx), "Fuga hacia val_15"
    assert all(train_texts[i] not in forbidden for i in tr_t), "Fuga léxica hacia val_15/dev"
    assert len(dev_t) >= 450, f"Se requieren N >= 450 pares sintéticos en dev, obtenidos {len(dev_t)}"

    meta = {
        "leakage_checks": {
            "train_synth_disjoint_from_val15_indices": True,
            "train_synth_zero_text_overlap_with_val15_and_dev": True,
            "dev_synth_exclusively_from_dev": True,
            "dev_human_79_preserved_untouched": True,
        },
        "train_synth": tr_stats,
        "dev_synth_stress": {**dev_stats, "n_real_positives_included": int(len(dev_pos)),
                             "n_total_stress_benchmark": int(len(dev_pos) + len(dev_t))},
    }
    META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    generate()
