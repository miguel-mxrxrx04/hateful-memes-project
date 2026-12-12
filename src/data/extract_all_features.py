import json
from pathlib import Path
from PIL import Image
import torch
from torchvision import transforms
from torchvision.models import resnet50, ResNet50_Weights
from transformers import (
    DistilBertTokenizerFast,
    DistilBertModel,
    CLIPProcessor,
    CLIPModel,
)
from tqdm import tqdm


def extract_all(
    raw_dir: str = "data/raw",
    out_dir: str = "data/features",
    processed_dir: str = "data/processed",
    batch_size: int = 32,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    Path(processed_dir).mkdir(parents=True, exist_ok=True)

    print(f"Cargando backbones en {device}...")

    bert_name = "distilbert-base-uncased"
    tokenizer = DistilBertTokenizerFast.from_pretrained(bert_name)
    bert_model = DistilBertModel.from_pretrained(bert_name).to(device).eval()

    resnet = resnet50(weights=ResNet50_Weights.DEFAULT)
    spatial_resnet = torch.nn.Sequential(*list(resnet.children())[:-2]).to(device).eval()
    resnet_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    clip_name = "openai/clip-vit-base-patch32"
    clip_processor = CLIPProcessor.from_pretrained(clip_name)
    clip_model = CLIPModel.from_pretrained(clip_name).to(device).eval()

    # Congelacion explicita de backbones preentrenados (solo feature extraction en fp16)
    for backbone in (bert_model, spatial_resnet, clip_model):
        backbone.requires_grad_(False)

    splits = ["train.jsonl", "dev.jsonl", "dev_seen.jsonl", "test.jsonl"]
    for filename in splits:
        jsonl_path = Path(raw_dir) / filename
        if not jsonl_path.exists():
            continue

        records = [json.loads(line) for line in open(jsonl_path, "r", encoding="utf-8")]
        print(f"\nProcesando {filename} ({len(records)} muestras)...")

        with torch.no_grad(), torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
            for i in tqdm(range(0, len(records), batch_size)):
                batch = records[i : i + batch_size]
                texts = [r["text"] for r in batch]
                pil_imgs = [Image.open(Path(raw_dir) / r["img"]).convert("RGB") for r in batch]

                toks = tokenizer(texts, padding=True, truncation=True, max_length=64, return_tensors="pt").to(device)
                bert_emb = bert_model(**toks).last_hidden_state[:, 0, :].half().cpu()

                img_tensors = torch.stack([resnet_tf(im) for im in pil_imgs]).to(device)
                res_maps = spatial_resnet(img_tensors).half().cpu()

                clip_inputs = clip_processor(text=texts, images=pil_imgs, return_tensors="pt", padding=True, truncation=True).to(device)
                clip_out = clip_model(**clip_inputs)
                clip_img = clip_out.image_embeds.half().cpu()
                clip_txt = clip_out.text_embeds.half().cpu()

                for idx, r in enumerate(batch):
                    sid = r["id"]
                    torch.save(bert_emb[idx], Path(out_dir) / f"{sid}_distilbert.pt")
                    torch.save(res_maps[idx], Path(out_dir) / f"{sid}_resnet.pt")
                    torch.save(clip_img[idx], Path(out_dir) / f"{sid}_clip_img.pt")
                    torch.save(clip_txt[idx], Path(out_dir) / f"{sid}_clip_txt.pt")

        if filename in ["dev.jsonl", "dev_seen.jsonl"]:
            text_groups = {}
            for idx, r in enumerate(records):
                key = r["text"].strip().lower()
                text_groups.setdefault(key, []).append((idx, r.get("label", 0)))

            confounder_indices = [
                idx for items in text_groups.values()
                if len({lbl for _, lbl in items}) > 1
                for idx, _ in items
            ]
            with open(Path(processed_dir) / "dev_confounders.json", "w") as f:
                json.dump(confounder_indices, f)
            print(f"Aislados {len(confounder_indices)} ejemplos contrafactuales en dev_confounders.json")


if __name__ == "__main__":
    extract_all()
