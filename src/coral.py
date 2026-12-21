import torch
import torch.nn as nn
import torch.nn.functional as F

class CoralHead(nn.Module):
    """
    CORAL-style ordinal head for K ordered classes.
    Produces K-1 logits for events y > threshold_k.
    Shared feature weights, threshold-specific biases.
    """
    def __init__(self, in_features, num_classes=5):
        super().__init__()
        self.num_classes = num_classes
        self.linear = nn.Linear(in_features, 1, bias=False)

        # Initialize 4 separate biases (thresholds) as defined in standard CORAL
        # They should not start at zero (e.g., evenly spaced values between 1 and -1)
        self.bias = nn.Parameter(torch.linspace(1.0, -1.0, num_classes - 1))

    def forward(self, features):
        return self.linear(features) + self.bias

def coral_targets(labels, num_classes=5):
    """labels [B] in 0..K-1 -> binary targets [B,K-1], target[k]=1 iff label > k."""
    thresholds = torch.arange(num_classes - 1, device=labels.device).view(1, -1)
    return (labels.view(-1, 1) > thresholds).float()

def coral_loss(logits, labels, num_classes=5):
    targets = coral_targets(labels, num_classes=num_classes).to(logits.dtype)
    return F.binary_cross_entropy_with_logits(logits, targets)

def coral_decode(logits):
    """Decode monotone threshold probabilities by counting logits > 0."""
    return (logits > 0).sum(dim=1).long()
