"""Prototipo inicial de extracción textual con DistilBERT congelado en fp16.

Nota: el pipeline completo multimodal (DistilBERT + ResNet-50 + CLIP ViT-B/32)
reside en `src/data/extract_all_features.py`.
"""
import json
from pathlib import Path
import torch
from transformers import DistilBertModel, DistilBertTokenizerFast
from tqdm import tqdm


def extract_text_features(
    raw_dir: str = "data/raw",
    out_dir: str = "data/features",
    batch_size: int = 128,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")
    model = DistilBertModel.from_pretrained("distilbert-base-uncased").to(device).eval()
    model.requires_grad_(False)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    with torch.no_grad(), torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
        for split_name in ("train.jsonl", "dev.jsonl", "test.jsonl"):
            jsonl_path = Path(raw_dir) / split_name
            if not jsonl_path.exists():
                continue
            records = [json.loads(line) for line in open(jsonl_path, encoding="utf-8")]
            for i in tqdm(range(0, len(records), batch_size), desc=f"DistilBERT [{split_name}]"):
                batch = records[i : i + batch_size]
                inputs = tokenizer(
                    [r["text"] for r in batch],
                    padding=True, truncation=True, max_length=64, return_tensors="pt",
                ).to(device)
                cls_emb = model(**inputs).last_hidden_state[:, 0, :].half().cpu()
                for r, emb in zip(batch, cls_emb):
                    torch.save(emb, out_path / f"{r['id']}_distilbert.pt")