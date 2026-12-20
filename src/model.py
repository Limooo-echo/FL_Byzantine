"""The common CNN and parameter-vector representation."""

import torch
from torch import nn


class TwoLayerCNN(nn.Module):
    """Two convolutional layers, without BatchNorm or client-local buffers."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(3136, 128), nn.ReLU(), nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.layers(x)


def get_flat_params(model):
    """Return a detached copy of all parameters in module order."""
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()])


@torch.no_grad()
def set_flat_params(model, vec):
    """Copy a flat vector into the model, preserving Parameter objects."""
    if vec.ndim != 1 or vec.numel() != sum(p.numel() for p in model.parameters()):
        raise ValueError("Parameter vector has the wrong size.")
    offset = 0
    for parameter in model.parameters():
        count = parameter.numel()
        parameter.copy_(vec[offset:offset + count].view_as(parameter))
        offset += count
