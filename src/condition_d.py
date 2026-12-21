from pathlib import Path
import pandas as pd
from PIL import Image
from .data_utils import load_aptos_csv, add_image_paths
from .preprocessing import apply_optional_preprocessing, save_processed_image

VALID_METHODS = {"none", "crop", "clahe", "segmentation"}

def normalize_agent_choice(text):
    """Parse one exact method name from a model response."""
    text = str(text).strip().lower()
    for method in VALID_METHODS:
        if text == method:
            return method
    # Conservative extraction if response includes a short explanation.
    tokens = text.replace("`", " ").replace(".", " ").replace(",", " ").split()
    matches = [t for t in tokens if t in VALID_METHODS]
    if len(matches) == 1:
        return matches[0]
    return "none"

def process_with_agent_choices(csv_path, image_dir, output_dir, choose_method,
                               segmenter=None, max_images=None):
    """
    choose_method(PIL.Image) -> string. Connect this to LLaVA-Med in a separate
    notebook cell. This function processes a full CSV and records every choice.
    """
    df = add_image_paths(load_aptos_csv(csv_path), image_dir)
    if max_images is not None:
        df = df.iloc[:max_images].copy()
    output_dir = Path(output_dir)
    image_output_dir = output_dir / "processed_images"
    image_output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, row in df.reset_index(drop=True).iterrows():
        with Image.open(row.image_path) as im:
            original = im.convert("RGB")
            raw_choice = choose_method(original.copy())
            method = normalize_agent_choice(raw_choice)
            try:
                processed = apply_optional_preprocessing(original, method, segmenter=segmenter)
            except NotImplementedError:
                # Do not claim segmentation happened; log the failure and keep original.
                method = "none"
                processed = original
            out_path = image_output_dir / f"{row.id_code}.jpg"
            save_processed_image(processed, out_path)
        rows.append({
            "id_code": row.id_code, "diagnosis": int(row.diagnosis),
            "original_path": row.image_path, "selected_method": method,
            "agent_raw_output": str(raw_choice), "processed_path": str(out_path)
        })
        if (i + 1) % 25 == 0:
            print(f"Processed {i+1}/{len(df)} images")
    manifest = pd.DataFrame(rows)
    manifest_path = output_dir / "condition_d_preprocessing_manifest.csv"
    manifest.to_csv(manifest_path, index=False)
    print(f"Saved manifest: {manifest_path}")
    return manifest
