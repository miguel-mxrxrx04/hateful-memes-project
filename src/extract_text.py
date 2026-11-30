import os
import torch
from datasets import load_dataset
from transformers import DistilBertTokenizer, DistilBertModel
from tqdm import tqdm


def extract_text_features(batch_size=128):
    print("Cargando DistilBERT...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")
    model = DistilBertModel.from_pretrained("distilbert-based-uncased").to(device)
    model.eval()

    dataset = load_dataset("limjiayi/hateful_memes_expanded")
    os.makedirs("data/features", exist_ok=True)

    for split in dataset.keys():
        print(f"\nProcesando partición: {split}")
        split_data = dataset[split]
        text_features_dict = {}
        for i in tqdm(range(0,len(split_data), batch_size)):
            batch = split_data[i : i + batch_size]
            ids = batch['id']
            texts = batch['text']

            inputs = tokenizer(
                texts,
                padding='max_length',
                truncation=True,
                max_length=64,
                return_tensors="pt"
            ).to(device)
            with torch.no_grad():
                outputs = model(**inputs)