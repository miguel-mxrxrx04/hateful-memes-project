from pathlib import Path
from typing import Dict, List, Optional, Union
import json
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as transforms


class HatefulMemesDataset(Dataset):
    """Dataset base de imágenes en streaming y embeddings de texto precalculados.

    Nota: el pipeline principal de entrenamiento sobre embeddings `fp16` cacheados
    con `np.memmap` utiliza `LazyMultimodalDataset` en `src/training/run_experiments.py`.
    """

    def __init__(
        self,
        jsonl_path: Union[str, Path],
        img_dir: Union[str, Path] = "data/raw/img",
        features_dir: Union[str, Path] = "data/features",
        is_train: bool = True,
        max_samples: Optional[int] = None,
        seed: int = 42,
        zero_text: bool = False,
        zero_image: bool = False,
        img_size: int = 224,
    ) -> None:
        self.img_dir = Path(img_dir)
        self.features_dir = Path(features_dir)
        self.is_train = is_train
        self.zero_text = zero_text
        self.zero_image = zero_image
        self.transform = transforms.Compose([
            transforms.Resize((img_size, 
            img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        self.samples: List[Dict] = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.samples.append(json.loads(line))

        if max_samples is not None and max_samples < len(self.samples):
            generator = torch.Generator().manual_seed(seed)
            indices = torch.randperm(len(self.samples), generator=generator)[:max_samples].tolist()
            self.samples = [self.samples[i] for i in indices]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        sample = self.samples[idx]
        img_path = self.img_dir / Path(sample["img"]).name
        image = self.transform(Image.open(img_path).convert("RGB"))
        if self.zero_image:
            image = torch.zeros_like(image)

        feature_path = self.features_dir / f"{sample['id']}_distilbert.pt"
        text_features = torch.load(feature_path, weights_only=True).squeeze()
        if self.zero_text:
            text_features = torch.zeros_like(text_features)

        label = torch.tensor(float(sample.get("label", 0)), dtype=torch.float32)
        return image, text_features, label