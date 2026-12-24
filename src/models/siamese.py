"""Siamese networks (two branches with shared weights) for pair verification.

Head: |f(left) - f(right)| -> Linear -> ReLU -> Dropout(0.5) -> Linear -> one
logit (high = same hand); the network is symmetric by construction.

CNN branch: three 3x3 convolutional blocks (32, 64, 128 channels), max pooling
after the first two, global average -> 128 values. `batchnorm=False` builds the
variant without normalization.

Fine-tuned ResNet branch: ResNet-18 with ImageNet weights, `fc` removed, global
average -> 512 values; the mask is repeated on 3 channels and normalized with
the ImageNet statistics. `conv1`, `bn1` and `layer1` are frozen, their
BatchNorm layers always in evaluation mode; `freeze` changes which modules learn.
The two-stage ResNet is the same network, trained first with the whole branch
frozen and then like the fine-tuned one.
"""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from src.features.resnet import IMAGENET_MEAN, IMAGENET_STD

CHANNELS = (32, 64, 128)
DROPOUT = 0.5
CNN = "cnn"
FINETUNED_RESNET = "finetuned-resnet"
TWO_STAGE_RESNET = "two-stage-resnet"
RESNET_ARCHITECTURES = (FINETUNED_RESNET, TWO_STAGE_RESNET)
RESNET_WIDTH = 512
RESNET_WEIGHTS = ResNet18_Weights.IMAGENET1K_V1
FROZEN_RESNET_MODULES = ("conv1", "bn1", "layer1")
RESNET_MODULES = ("conv1", "bn1", "layer1", "layer2", "layer3", "layer4")   # every one with parameters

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


class ResNetBranch(nn.Module):
    """From a (1, H, W) mask to the 512 values of a ResNet-18; `pretrained=False` leaves it random."""

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        self.net = resnet18(weights=RESNET_WEIGHTS if pretrained else None)
        self.net.avgpool = GlobalAvgPool()
        self.net.fc = nn.Identity()
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)
        self.freeze(FROZEN_RESNET_MODULES)

    def freeze(self, names: tuple[str, ...]) -> None:
        """Only the modules `names` stop learning: no gradient, BatchNorm always in evaluation mode."""
        self.frozen = tuple(names)
        for name in RESNET_MODULES:
            for parameter in getattr(self.net, name).parameters():
                parameter.requires_grad_(name not in self.frozen)
        self.train(self.training)

    def train(self, mode: bool = True) -> "ResNetBranch":
        super().train(mode)
        for name in self.frozen:
            getattr(self.net, name).eval()
        return self

    def forward(self, masks: torch.Tensor) -> torch.Tensor:
        return self.net((masks.repeat(1, 3, 1, 1) - self.mean) / self.std)


class PairNet(nn.Module):
    """A branch applied to both images and the head on |left - right|."""

    def __init__(self, branch: nn.Module, width: int) -> None:
        super().__init__()
        self.branch = branch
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


class SiameseNet(PairNet):
    """The CNN trained from scratch."""

    def __init__(self, batchnorm: bool = True) -> None:
        super().__init__(Branch(batchnorm), CHANNELS[-1])


class FinetunedResNet(PairNet):
    def __init__(self, pretrained: bool = True) -> None:
        super().__init__(ResNetBranch(pretrained), RESNET_WIDTH)


def resnet_weights_path() -> Path:
    """Where torchvision keeps the downloaded ImageNet weights."""
    return Path(torch.hub.get_dir()) / "checkpoints" / Path(RESNET_WEIGHTS.url).name


def n_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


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


def save_checkpoint(path: Path, model: PairNet, epochs: int, seed: int, batchnorm: bool,
                    selection_signers: list[int], architecture: str = CNN, extra: dict | None = None) -> None:
    """CNN checkpoints carry no architecture key, as before the fine-tuned ResNet existed."""
    extra = dict(extra or {})
    if architecture != CNN:
        extra["architecture"] = architecture
    torch.save({"state": model.state_dict(), "epochs": epochs, "seed": seed,
                "batchnorm": batchnorm, "selection_signers": selection_signers, **extra}, path)


def load_checkpoint(path: Path, device: torch.device | str = "cpu") -> tuple[PairNet, dict]:
    """Network and metadata; checkpoints saved with Italian keys are accepted too."""
    checkpoint = torch.load(path, map_location="cpu")
    if "stato" in checkpoint:
        state = checkpoint["stato"]
        checkpoint = {"state": state, "epochs": checkpoint["epoche"], "seed": checkpoint["seed"],
                      # the earliest checkpoints did not store the flag: BatchNorm buffers reveal it
                      "batchnorm": checkpoint.get("batchnorm",
                                                  any("running_mean" in k for k in state)),
                      "selection_signers": checkpoint["firmatari_selezione"]}
    if checkpoint.get("architecture", CNN) in RESNET_ARCHITECTURES:
        model = FinetunedResNet(pretrained=False)
    else:
        model = SiameseNet(checkpoint["batchnorm"])
    model.load_state_dict(upgrade_state_dict(checkpoint["state"]))
    return model.to(device), {k: v for k, v in checkpoint.items() if k != "state"}
