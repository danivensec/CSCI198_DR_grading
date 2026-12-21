from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image
from .data_utils import load_aptos_csv, add_image_paths
from .model_utils import load_biomedclip

@torch.no_grad()
def extract_embeddings(csv_path, image_dir, output_npz, batch_size=32, device=None):
    df = add_image_paths(load_aptos_csv(csv_path), image_dir)
    model, _, preprocess_val, _, device = load_biomedclip(device)
    features, labels, ids = [], [], []
    for start in range(0, len(df), batch_size):
        batch_df = df.iloc[start:start + batch_size]
        batch = []
        for path in batch_df["image_path"]:
            with Image.open(path) as im:
                batch.append(preprocess_val(im.convert("RGB")))
        x = torch.stack(batch).to(device)
        z = model.encode_image(x)
        z = z / z.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        features.append(z.cpu().numpy().astype(np.float32))
        labels.extend(batch_df["diagnosis"].tolist())
        ids.extend(batch_df["id_code"].tolist())
    features = np.concatenate(features, axis=0)
    output_npz = Path(output_npz)
    output_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_npz, embeddings=features, labels=np.asarray(labels), id_codes=np.asarray(ids))
    print(f"Saved embeddings {features.shape} to {output_npz}")
    return features, np.asarray(labels), np.asarray(ids)
