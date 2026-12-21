from pathlib import Path
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from .data_utils import load_aptos_csv, add_image_paths
from .model_utils import load_biomedclip
from .lora_model import ImageClassifier
from .coral import coral_loss, coral_decode
from .metrics import evaluate_predictions

class RetinopathyDataset(Dataset):
    def __init__(self, csv_path, image_dir, transform):
        self.df = add_image_paths(load_aptos_csv(csv_path), image_dir).reset_index(drop=True)
        self.transform = transform
    def __len__(self):
        return len(self.df)
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        with Image.open(row.image_path) as im:
            x = self.transform(im.convert("RGB"))
        return x, int(row.diagnosis), row.id_code

def run_training(train_csv, val_csv, image_dir, output_dir,
                 head_type="ce", epochs=3, batch_size=16, lr=1e-3,
                 max_train_samples=None, max_val_samples=None, device=None):
    """
    Small-subset head-training loop. By default the backbone is frozen.
    For actual LoRA training, attach LoRA before building ImageClassifier and verify
    that LoRA parameters are trainable; see notebook cell below.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    clip, _, transform, _, device = load_biomedclip(device)
    train_ds = RetinopathyDataset(train_csv, image_dir, transform)
    val_ds = RetinopathyDataset(val_csv, image_dir, transform)
    if max_train_samples:
        train_ds.df = train_ds.df.iloc[:max_train_samples].reset_index(drop=True)
    if max_val_samples:
        val_ds.df = val_ds.df.iloc[:max_val_samples].reset_index(drop=True)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2)
    model = ImageClassifier(clip, head_type=head_type).to(device)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    ce_loss = nn.CrossEntropyLoss()
    best_qwk = -2
    history = []
    for epoch in range(epochs):
        model.train()
        train_losses = []
        for images, labels, _ in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = ce_loss(logits, labels) if head_type == "ce" else coral_loss(logits, labels)
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.item()))
        model.eval()
        ys, preds = [], []
        with torch.no_grad():
            for images, labels, _ in val_loader:
                images = images.to(device)
                logits = model(images)
                pred = logits.argmax(1) if head_type == "ce" else coral_decode(logits)
                ys.extend(labels.numpy().tolist())
                preds.extend(pred.cpu().numpy().tolist())
        metrics = evaluate_predictions(ys, preds, verbose=False)
        record = {"epoch": epoch + 1, "train_loss": sum(train_losses)/max(1,len(train_losses)), **{k:v for k,v in metrics.items() if k != "confusion_matrix"}}
        history.append(record)
        print(record)
        if metrics["qwk"] > best_qwk:
            best_qwk = metrics["qwk"]
            torch.save({"model_state_dict": model.state_dict(), "head_type": head_type,
                        "epoch": epoch + 1, "metrics": metrics},
                       output_dir / f"best_{head_type}_checkpoint.pt")
    pd.DataFrame(history).to_csv(output_dir / f"training_history_{head_type}.csv", index=False)
    return model, pd.DataFrame(history)
