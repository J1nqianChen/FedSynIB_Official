import torch.nn as nn


class BaseHeadSplit(nn.Module):
    """Minimal base/head wrapper used by FedSynIB."""

    def __init__(self, base, head):
        super().__init__()
        self.base = base
        self.head = head

    def forward(self, x):
        return self.head(self.base(x))


def rearrange_model(model):
    """Split the AlexNet-style classifier into encoder and classifier head."""
    if hasattr(model, "encoder") and hasattr(model, "head"):
        return BaseHeadSplit(model.encoder, model.head)
    raise ValueError(f"Unsupported model type for BaseHeadSplit: {type(model)}")
