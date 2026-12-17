"""Siamese network (two branches with shared weights) for pair verification.

Branch: three 3x3 convolutional blocks (32, 64, 128 channels), max pooling after
the first two, global average -> 128 values. Head: |f(left) - f(right)| ->
Linear -> ReLU -> Dropout(0.5) -> Linear -> one logit (high = same hand). The
network is symmetric by construction. `batchnorm=False` builds the variant
without normalization.
"""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

CHANNELS = (32, 64, 128)
DROPOUT = 0.5

# Module prefixes in checkpoints saved before the refactoring.
_LEGACY_PREFIXES = {"ramo.strati.": "branch.layers.", "testa.": "head."}


def _conv_block(c_in: int, c_out: int, batchnorm: bool) -> list[nn.Module]:
    if batchnorm:
        return [nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU()]
    return [nn.Conv2d(c_in, c_out, 3, padding=1), nn.ReLU()]


class GlobalAvgPool(nn.Module):
    """Mean over height and width. Same as AdaptiveAvgPool2d(1), with a reproducible gradient on CUDA."""

    def forward(self, feature_maps: torch.Tensor) -> torch.Tensor:
        return feature_maps.mean(dim=(2, 3))


class Branch(nn.Module):
    """From a (1, H, W) mask to a 128-value embedding."""

    def __init__(self, batchnorm: bool = True) -> None:
        super().__init__()
        channels_1, channels_2, channels_3 = CHANNELS
        self.layers = nn.Sequential(
            *_conv_block(1, channels_1, batchnorm), nn.MaxPool2d(2),
            *_conv_block(channels_1, channels_2, batchnorm), nn.MaxPool2d(2),
            *_conv_block(channels_2, channels_3, batchnorm),
            GlobalAvgPool(),
        )

    def forward(self, masks: torch.Tensor) -> torch.Tensor:
        return self.layers(masks)


class SiameseNet(nn.Module):
    def __init__(self, batchnorm: bool = True) -> None:
        super().__init__()
        self.branch = Branch(batchnorm)
        width = CHANNELS[-1]
        self.head = nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Dropout(DROPOUT),
                                  nn.Linear(width, 1))

    def embedding(self, masks: torch.Tensor) -> torch.Tensor:
        return self.branch(masks)

    def forward(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        # one pass over the 2B images: the same computation for both sides, and
        # BatchNorm statistics that do not depend on the pair order
        features = self.branch(torch.cat([left, right]))
        left_features, right_features = features.split(len(left))
        return self.head((left_features - right_features).abs()).squeeze(1)


def n_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def upgrade_state_dict(state: dict) -> dict:
    """Rename the keys of checkpoints saved with the Italian module names."""
    out = {}
    for key, value in state.items():
        for old, new in _LEGACY_PREFIXES.items():
            if key.startswith(old):
                key = new + key[len(old):]
                break
        out[key] = value
    return out


def save_checkpoint(path: Path, model: SiameseNet, epochs: int, seed: int, batchnorm: bool,
                    selection_signers: list[int]) -> None:
    torch.save({"state": model.state_dict(), "epochs": epochs, "seed": seed,
                "batchnorm": batchnorm, "selection_signers": selection_signers}, path)


def load_checkpoint(path: Path, device: torch.device | str = "cpu") -> tuple[SiameseNet, dict]:
    """Network and metadata; checkpoints saved with Italian keys are accepted too."""
    checkpoint = torch.load(path, map_location="cpu")
    if "stato" in checkpoint:
        state = checkpoint["stato"]
        checkpoint = {"state": state, "epochs": checkpoint["epoche"], "seed": checkpoint["seed"],
                      # the earliest checkpoints did not store the flag: BatchNorm buffers reveal it
                      "batchnorm": checkpoint.get("batchnorm",
                                                  any("running_mean" in k for k in state)),
                      "selection_signers": checkpoint["firmatari_selezione"]}
    model = SiameseNet(checkpoint["batchnorm"])
    model.load_state_dict(upgrade_state_dict(checkpoint["state"]))
    return model.to(device), {k: v for k, v in checkpoint.items() if k != "state"}
