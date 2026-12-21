from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

def load_aptos_csv(csv_path):
    """Load a labeled APTOS CSV containing id_code and diagnosis."""
    df = pd.read_csv(csv_path)
    required = {"id_code", "diagnosis"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing columns {missing}; found {list(df.columns)}")
    df = df.copy()
    df["id_code"] = df["id_code"].astype(str)
    df["diagnosis"] = pd.to_numeric(df["diagnosis"], errors="raise").astype(int)
    if not df["diagnosis"].between(0, 4).all():
        raise ValueError("Expected diagnosis labels 0–4.")
    return df

def image_path_for_id(image_dir, id_code):
    """APTOS images commonly use .png; checks common extensions."""
    image_dir = Path(image_dir)
    for ext in (".png", ".jpg", ".jpeg", ".tif", ".tiff"):
        candidate = image_dir / f"{id_code}{ext}"
        if candidate.exists():
            return str(candidate)
    # Return conventional path so caller gets a useful FileNotFoundError.
    return str(image_dir / f"{id_code}.png")

def add_image_paths(df, image_dir):
    out = df.copy()
    out["image_path"] = out["id_code"].map(lambda x: image_path_for_id(image_dir, x))
    missing = out.loc[~out["image_path"].map(lambda p: Path(p).exists()), "image_path"]
    if len(missing):
        raise FileNotFoundError(
            f"{len(missing)} image(s) not found. First missing paths: {missing.head(5).tolist()}"
        )
    return out

def make_splits(csv_path, output_dir, test_size=0.15, val_size=0.15, seed=42):
    """
    Create stratified train/validation/test splits from the labeled train.csv.
    val_size and test_size are fractions of the full dataset.
    """
    df = load_aptos_csv(csv_path)
    trainval, test = train_test_split(
        df, test_size=test_size, random_state=seed, stratify=df["diagnosis"]
    )
    val_fraction_of_trainval = val_size / (1.0 - test_size)
    train, val = train_test_split(
        trainval, test_size=val_fraction_of_trainval,
        random_state=seed, stratify=trainval["diagnosis"]
    )
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    train.to_csv(output_dir / "train_split.csv", index=False)
    val.to_csv(output_dir / "val_split.csv", index=False)
    test.to_csv(output_dir / "test_split.csv", index=False)
    print(f"Saved splits to {output_dir}")
    print(f"Rows: train={len(train)}, val={len(val)}, test={len(test)}")
    print("Train class counts:", train["diagnosis"].value_counts().sort_index().to_dict())
    print("Validation class counts:", val["diagnosis"].value_counts().sort_index().to_dict())
    print("Test class counts:", test["diagnosis"].value_counts().sort_index().to_dict())
    return train, val, test
