import torch
import torch.nn as nn

class ImageClassifier(nn.Module):
    def __init__(self, clip_model, num_classes=5, head_type="ce"):
        super().__init__()
        self.clip_model = clip_model
        # Freeze everything unless LoRA adapters are attached and explicitly made trainable.
        for p in self.clip_model.parameters():
            p.requires_grad = False
        vision = getattr(clip_model, "visual", None)
        if vision is None:
            raise AttributeError("Expected OpenCLIP model.visual image encoder.")
        self.feature_dim = getattr(vision, "output_dim", None)
        if self.feature_dim is None:
            # Common ViT-B/16 BiomedCLIP embedding size.
            self.feature_dim = 512
        self.head_type = head_type
        if head_type == "ce":
            self.head = nn.Linear(self.feature_dim, num_classes)
        elif head_type == "coral":
            from .coral import CoralHead
            self.head = CoralHead(self.feature_dim, num_classes)
        else:
            raise ValueError("head_type must be 'ce' or 'coral'")

    def forward(self, images):
        features = self.clip_model.encode_image(images)
        features = features / features.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        return self.head(features)

import torch
from peft import LoraConfig, get_peft_model

def attach_lora_to_openclip(model, r=8, alpha=16, dropout=0.1,
                            last_n_blocks=4):

    visual = model.visual
    blocks = visual.trunk.blocks

    # Freeze the entire visual encoder first
    for param in visual.parameters():
        param.requires_grad = False

    # Identify qkv and proj layers in the last N blocks
    start_block = len(blocks) - last_n_blocks

    target_modules = []

    for block_idx in range(start_block, len(blocks)):
        target_modules.extend([
            f"trunk.blocks.{block_idx}.attn.qkv",
            f"trunk.blocks.{block_idx}.attn.proj"
        ])

    print("LoRA target modules:")
    for name in target_modules:
        print(name)

    config = LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=target_modules,
        bias="none",
        task_type=None
    )

    # Attach LoRA to the visual encoder
    model.visual = get_peft_model(visual, config)

    # Freeze all original model parameters and enable LoRA parameters
    for name, param in model.named_parameters():

      if "lora_" in name.lower():
          param.requires_grad = True

      elif name.startswith("head."):
          param.requires_grad = True

      else:
          param.requires_grad = False

    return model
