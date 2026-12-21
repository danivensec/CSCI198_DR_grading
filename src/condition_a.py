from pathlib import Path
import pandas as pd
import torch
from PIL import Image
from .data_utils import load_aptos_csv, add_image_paths
from .model_utils import load_biomedclip, encode_class_prompts, CLASS_NAMES
from .metrics import evaluate_predictions, random_baseline, majority_baseline

@torch.no_grad()
def run_condition_a(csv_path, image_dir, output_csv, batch_size=32, device=None):
    df = add_image_paths(load_aptos_csv(csv_path), image_dir)
    model, _, preprocess_val, tokenizer, device = load_biomedclip(device)
    text_features = encode_class_prompts(model, tokenizer, device)
    all_preds = []
    for start in range(0, len(df), batch_size):
        batch_df = df.iloc[start:start + batch_size]
        images = []
        for path in batch_df["image_path"]:
            with Image.open(path) as im:
                images.append(preprocess_val(im.convert("RGB")))
        pixel_values = torch.stack(images).to(device)
        image_features = model.encode_image(pixel_values)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        # CLIP-style similarity; use logit_scale if exposed, but argmax is unchanged by positive scalar.
        logits = image_features @ text_features.T
        all_preds.extend(logits.argmax(dim=1).cpu().tolist())

    results = pd.DataFrame({
        "id_code": df["id_code"].values,
        "true_label": df["diagnosis"].values,
        "predicted_label": all_preds,
    })
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_csv, index=False)
    print(f"Saved predictions: {output_csv}")
    evaluate_predictions(results.true_label, results.predicted_label)
    return results

if __name__ == "__main__":
    raise SystemExit("Import run_condition_a from a notebook and pass your CSV/image paths.")
