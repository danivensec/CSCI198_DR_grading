import torch
import open_clip

BIOMEDCLIP_ID = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"

CLASS_NAMES = [
    "no diabetic retinopathy",
    "mild diabetic retinopathy",
    "moderate diabetic retinopathy",
    "severe diabetic retinopathy",
    "proliferative diabetic retinopathy",
]

def load_biomedclip(device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, preprocess_train, preprocess_val = open_clip.create_model_and_transforms(BIOMEDCLIP_ID)
    tokenizer = open_clip.get_tokenizer(BIOMEDCLIP_ID)
    model = model.to(device)
    model.eval()
    return model, preprocess_train, preprocess_val, tokenizer, device

@torch.no_grad()
def encode_class_prompts(model, tokenizer, device):
    tokens = tokenizer(CLASS_NAMES).to(device)
    text_features = model.encode_text(tokens)
    text_features = text_features / text_features.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return text_features

def get_image_encoder(model):
    """OpenCLIP model exposes encode_image(); keep access through the public API."""
    if not hasattr(model, "encode_image"):
        raise AttributeError("Loaded model does not expose encode_image().")
    return model
