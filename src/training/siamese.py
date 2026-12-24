"""Siamese-network training: device, seeds, augmentation, epochs, early stopping.

Procedure: a run on 26 training signers picks the epoch with the lowest loss
on 7 held-out training signers (early stopping); a second run on all 33
signers lasts exactly that many epochs. Validation chooses nothing.

The two-stage ResNet does this twice in a row: first the head alone on the
frozen ResNet, then the fine-tuning with lower learning rates, starting from the
first stage at its chosen epoch; the second stage may last zero epochs.
"""
from __future__ import annotations

import copy
import math
import os
import random
import time
from contextlib import contextmanager
from dataclasses import dataclass, replace

# on CUDA this must be set before cuBLAS initializes, for reproducible matrix products
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from src.config import SEED  # noqa: E402
from src.data.pair_data import PairData  # noqa: E402
from src.data.pairs import all_training_pairs, pair_arrays, sample_from_pools  # noqa: E402
from src.data.splits import hold_out_signers, restrict_to_signers  # noqa: E402
from src.evaluation.metrics import validation_report  # noqa: E402
from src.models.siamese import (FROZEN_RESNET_MODULES, RESNET_ARCHITECTURES, RESNET_MODULES,  # noqa: E402
                                CNN, FinetunedResNet, PairNet, SiameseNet)

PAIRS_PER_EPOCH = 8000
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
PRETRAINED_LEARNING_RATE = 1e-4   # fine-tuned ResNet: the trainable pretrained layers
MAX_EPOCHS = 30
PATIENCE = 6
N_SELECTION_SIGNERS = 7
ROTATION_DEGREES = 5.0
TRANSLATION = 0.05       # fraction of the side
SCALING = 0.05
EVAL_BATCH = 128         # pairs per forward pass at evaluation
RESNET_EVAL_BATCH = 32
STAGE_SEED_OFFSET = 500  # two-stage ResNet: pairs, augmentation and dropout of the second stage


@dataclass(frozen=True)
class ResNetStage:
    """The ResNet modules that do not learn; Adam learning rates of the pretrained layers and of the head."""
    frozen: tuple[str, ...]
    pretrained_learning_rate: float
    head_learning_rate: float


FINETUNING = ResNetStage(FROZEN_RESNET_MODULES, PRETRAINED_LEARNING_RATE, LEARNING_RATE)
HEAD_ONLY = ResNetStage(RESNET_MODULES, 0.0, LEARNING_RATE)
GENTLE_FINETUNING = ResNetStage(FROZEN_RESNET_MODULES, PRETRAINED_LEARNING_RATE / 10, LEARNING_RATE / 10)


@dataclass
class TrainingSetup:
    batchnorm: bool = True
    eval_batch: int = EVAL_BATCH
    architecture: str = CNN
    stage: ResNetStage = FINETUNING   # ResNet only

    def new_model(self) -> PairNet:
        if self.architecture in RESNET_ARCHITECTURES:
            return FinetunedResNet()
        return SiameseNet(self.batchnorm)

    def new_optimizer(self, model: PairNet) -> torch.optim.Optimizer:
        """Adam. For the ResNet it first freezes the modules of the stage, then gives the pretrained
        layers that learn and the head their learning rates."""
        if self.architecture in RESNET_ARCHITECTURES:
            model.branch.freeze(self.stage.frozen)
            pretrained = [p for p in model.branch.parameters() if p.requires_grad]
            groups = [{"params": pretrained, "lr": self.stage.pretrained_learning_rate},
                      {"params": list(model.head.parameters()), "lr": self.stage.head_learning_rate}]
            return torch.optim.Adam([g for g in groups if g["params"]])
        return torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)


def choose_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def configure_precision(architecture: str) -> None:
    """Full float32 on CUDA for the fine-tuned ResNet: no TF32 in convolutions or matrix products.

    The CNN keeps PyTorch's defaults, with which its published files were produced.
    """
    if architecture in RESNET_ARCHITECTURES:
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False


@contextmanager
def evaluation_precision(architecture: str):
    """The precision of `architecture` (`configure_precision`) inside the block, the previous one after."""
    saved = torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32
    try:
        configure_precision(architecture)
        yield
    finally:
        torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = saved


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and torch; on CUDA also require deterministic algorithms (error if missing)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True)


def to_device(masks: np.ndarray, device: torch.device) -> torch.Tensor:
    """All masks on the device as uint8 (2,640 x 192 x 384 = 195 MB)."""
    return torch.from_numpy(masks).to(device)


def image_batch(images: torch.Tensor, indices: np.ndarray) -> torch.Tensor:
    """Selected images as float (B, 1, H, W) in {0, 1}."""
    index = torch.as_tensor(indices, device=images.device, dtype=torch.long)
    return images.index_select(0, index).unsqueeze(1).float()


def augment(batch_images: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Random affine per image: small rotation, scaling and translation, nearest interpolation.

    Parameters are drawn on the CPU, so they depend only on the seed; the mask
    stays binary.
    """
    n_images, _, height, width = batch_images.shape
    angle = (torch.rand(n_images, generator=generator) * 2 - 1) * math.radians(ROTATION_DEGREES)
    scale = 1 + (torch.rand(n_images, generator=generator) * 2 - 1) * SCALING
    tx = (torch.rand(n_images, generator=generator) * 2 - 1) * 2 * TRANSLATION
    ty = (torch.rand(n_images, generator=generator) * 2 - 1) * 2 * TRANSLATION
    cos, sin = torch.cos(angle), torch.sin(angle)
    # rotation in pixels on a non-square canvas needs the H/W and W/H factors
    theta = torch.stack([
        torch.stack([cos / scale, -sin * height / width / scale, tx], 1),
        torch.stack([sin * width / height / scale, cos / scale, ty], 1)], 1).to(batch_images.device)
    grid = F.affine_grid(theta, list(batch_images.shape), align_corners=False)
    return F.grid_sample(batch_images, grid, mode="nearest", padding_mode="zeros", align_corners=False)


@torch.no_grad()
def pair_logits(model, images, left, right, batch: int = EVAL_BATCH) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(left), batch):
        out.append(model(image_batch(images, left[i:i + batch]),
                         image_batch(images, right[i:i + batch])).cpu())
    return torch.cat(out).numpy().astype(np.float64)


def bce_loss(logits: np.ndarray, labels: np.ndarray) -> float:
    return float(F.binary_cross_entropy_with_logits(
        torch.as_tensor(logits), torch.as_tensor(labels, dtype=torch.float64)))


def train_epoch(model, optimizer, images, left, right, labels, generator, augmentation: bool = True) -> float:
    model.train()
    targets = torch.as_tensor(labels, device=images.device)
    total, count = 0.0, 0
    for i in range(0, len(left), BATCH_SIZE):
        left_batch = image_batch(images, left[i:i + BATCH_SIZE])
        right_batch = image_batch(images, right[i:i + BATCH_SIZE])
        if augmentation:
            left_batch, right_batch = augment(left_batch, generator), augment(right_batch, generator)
        loss = F.binary_cross_entropy_with_logits(model(left_batch, right_batch), targets[i:i + BATCH_SIZE])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item() * len(left_batch)
        count += len(left_batch)
    return total / count


def train_model(setup: TrainingSetup, pools, images, device, epochs: int, seed: int,
                monitor=None, patience: int | None = None, label: str = "",
                pairs_per_epoch: int = PAIRS_PER_EPOCH, model: PairNet | None = None,
                best: float = math.inf):
    """Train for at most `epochs` epochs, resampling the pairs with seed + epoch.

    Without `model` a new network is built; with it, training continues from its
    weights with a new optimizer. `monitor(model) -> dict` adds measures at each
    epoch; with `patience` the "loss_selection" key drives early stopping, which
    must improve on `best`.
    """
    seed_everything(seed)
    generator = torch.Generator().manual_seed(seed)
    if model is None:
        model = setup.new_model().to(device)
    optimizer = setup.new_optimizer(model)
    rows, best_state, waited = [], None, 0
    for epoch in range(1, epochs + 1):
        start = time.time()
        epoch_pairs = sample_from_pools(pools, seed=seed + epoch, n_pairs=pairs_per_epoch)
        left, right, labels = pair_arrays(epoch_pairs)
        train_loss = train_epoch(model, optimizer, images, left, right, labels, generator)
        row = {"run": label, "epoch": epoch, "loss_training": round(train_loss, 5)}
        if monitor is not None:
            row.update(monitor(model))
        row["seconds"] = round(time.time() - start, 1)
        rows.append(row)
        print("  " + "  ".join(f"{k}={v}" for k, v in row.items() if k != "run"), flush=True)
        if patience is not None:
            if row["loss_selection"] < best:
                best, waited = row["loss_selection"], 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                waited += 1
                if waited >= patience:
                    print(f"  early stopping: {patience} epochs without improvement")
                    break
    return model, rows, best_state


def selection_split(split) -> tuple[list[int], list[int], tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Training signers kept for run A, the held-out ones and their fixed pairs; depends only on SEED."""
    kept, held_out = hold_out_signers(split, N_SELECTION_SIGNERS, SEED)
    return kept, held_out, pair_arrays(sample_from_pools(
        all_training_pairs(restrict_to_signers(split, held_out)), seed=SEED))


def selection_monitor(setup: TrainingSetup, images, left, right, labels):
    """Loss and AUC on the pairs of the held-out training signers."""
    def monitor(model):
        logits = pair_logits(model, images, left, right, setup.eval_batch)
        return {"loss_selection": round(bce_loss(logits, labels), 5),
                "auc_selection": round(float(roc_auc_score(labels, logits)), 4)}
    return monitor


def validation_monitor(setup: TrainingSetup, images, data: PairData):
    """Loss and EER on validation, for the curves only."""
    def monitor(model):
        logits = pair_logits(model, images, data.val_left, data.val_right, setup.eval_batch)
        probabilities = 1 / (1 + np.exp(-logits))
        scores = probabilities.reshape(-1, data.n_references).max(axis=1)
        report = validation_report(scores, data.val_labels, data.val_kinds, data.ink_gap)
        return {"loss_validation": round(bce_loss(logits, data.val_pair_labels), 5),
                "EER_validation_max": report["EER_combined"],
                "EER_clean_max": report["EER_clean"]}
    return monitor


def select_epoch(setup: TrainingSetup, split, images, device,
                 seed: int = SEED) -> tuple[int, list[dict], list[int]]:
    """Run A: the epoch with the lowest loss on held-out training signers.

    The held-out signers and their pairs depend only on SEED; `seed` drives the training.
    """
    kept, held_out, (selection_left, selection_right, selection_labels) = selection_split(split)
    pools = all_training_pairs(restrict_to_signers(split, kept))
    print(f"A. selection: {len(kept)} signers, epoch chosen on {len(held_out)} "
          f"({held_out}), {len(selection_left)} pairs")
    monitor = selection_monitor(setup, images, selection_left, selection_right, selection_labels)
    _, rows, _ = train_model(setup, pools, images, device, MAX_EPOCHS, seed, monitor, PATIENCE,
                             "A selection")
    best_epoch = min(rows, key=lambda r: r["loss_selection"])["epoch"]
    print(f"  chosen epoch: {best_epoch}")
    return best_epoch, rows, held_out


def train_final(setup: TrainingSetup, split, images, device, n_epochs: int, data: PairData,
                seed: int = SEED):
    """Run B: all training signers for `n_epochs`; validation only for the curves."""
    pools = all_training_pairs(split)
    print(f"B. final: 33 signers, {n_epochs} epochs")
    model, rows, _ = train_model(setup, pools, images, device, n_epochs, seed,
                                 validation_monitor(setup, images, data), None, "B final")
    return model, rows


def epochs_improving_on(rows: list[dict], best: float) -> int:
    """The epoch with the lowest selection loss if it is below `best`, otherwise zero."""
    lowest = min(rows, key=lambda r: r["loss_selection"])
    return lowest["epoch"] if lowest["loss_selection"] < best else 0


def select_two_stage_epochs(setup: TrainingSetup, split, images, device,
                            seed: int = SEED) -> tuple[int, int, list[dict], list[int]]:
    """Run A of the two-stage ResNet: the epochs of the head alone, then those of the fine-tuning.

    The fine-tuning starts from the head stage at its chosen epoch and must improve on
    its selection loss; otherwise it lasts zero epochs.
    """
    kept, held_out, (selection_left, selection_right, selection_labels) = selection_split(split)
    pools = all_training_pairs(restrict_to_signers(split, kept))
    print(f"A. selection: {len(kept)} signers, epochs chosen on {len(held_out)} "
          f"({held_out}), {len(selection_left)} pairs")
    monitor = selection_monitor(setup, images, selection_left, selection_right, selection_labels)
    print("A1. head only, ResNet frozen")
    model, head_rows, head_state = train_model(replace(setup, stage=HEAD_ONLY), pools, images, device,
                                               MAX_EPOCHS, seed, monitor, PATIENCE, "A1 selection, head")
    head_epochs = min(head_rows, key=lambda r: r["loss_selection"])["epoch"]
    head_loss = min(r["loss_selection"] for r in head_rows)
    print(f"  chosen epochs, head only: {head_epochs}")
    model.load_state_dict(head_state)
    print(f"A2. fine-tuning from epoch {head_epochs} of the head, to beat {head_loss}")
    _, finetune_rows, _ = train_model(replace(setup, stage=GENTLE_FINETUNING), pools, images, device,
                                      MAX_EPOCHS, seed + STAGE_SEED_OFFSET, monitor, PATIENCE,
                                      "A2 selection, fine-tuning", model=model, best=head_loss)
    finetune_epochs = epochs_improving_on(finetune_rows, head_loss)
    print(f"  chosen epochs, fine-tuning: {finetune_epochs}")
    return head_epochs, finetune_epochs, head_rows + finetune_rows, held_out


def train_two_stage_final(setup: TrainingSetup, split, images, device, head_epochs: int,
                          finetune_epochs: int, data: PairData, seed: int = SEED):
    """Run B of the two-stage ResNet on all training signers: the final model, the model at the
    end of the head stage, and the curves; validation only for the curves."""
    pools = all_training_pairs(split)
    monitor = validation_monitor(setup, images, data)
    print(f"B. final: 33 signers, {head_epochs} epochs of the head, then {finetune_epochs} of fine-tuning")
    model, rows, _ = train_model(replace(setup, stage=HEAD_ONLY), pools, images, device, head_epochs, seed,
                                 monitor, None, "B1 final, head")
    head_model = copy.deepcopy(model)
    if finetune_epochs:
        model, finetune_rows, _ = train_model(replace(setup, stage=GENTLE_FINETUNING), pools, images, device,
                                              finetune_epochs, seed + STAGE_SEED_OFFSET, monitor, None,
                                              "B2 final, fine-tuning", model=model)
        rows += finetune_rows
    return model, head_model, rows


@torch.no_grad()
def branch_embeddings(model, images, ids: np.ndarray, batch: int) -> np.ndarray:
    """Branch output for the images `ids`, as float64."""
    model.eval()
    return torch.cat([model.embedding(image_batch(images, ids[i:i + batch])).cpu()
                      for i in range(0, len(ids), batch)]).numpy().astype(np.float64)


def embedding_cosine(model, images, left, right, batch: int) -> np.ndarray:
    """Cosine between the branch embeddings, without the head."""
    ids, inverse = np.unique(np.concatenate([left, right]), return_inverse=True)
    embeddings = branch_embeddings(model, images, ids, batch)
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-12
    left_rows, right_rows = np.split(inverse, 2)
    return (embeddings[left_rows] * embeddings[right_rows]).sum(axis=1)


def pair_probabilities(model, images, left, right, batch: int) -> np.ndarray:
    """Pair score of a trained network: the sigmoid of its logit, high = same hand."""
    return 1 / (1 + np.exp(-pair_logits(model, images, left, right, batch)))


def untrained_cosine(setup: TrainingSetup, seed: int, images, left, right, batch: int) -> np.ndarray:
    """Embedding cosine of the network as `seed` initializes it: random weights for the CNN,
    ImageNet weights for the ResNet."""
    seed_everything(seed)
    return embedding_cosine(setup.new_model().to(images.device), images, left, right, batch)


@torch.no_grad()
def dead_channels(model, images, indices, label: str, batch: int, attempt: int) -> list[dict]:
    """Per layer, the channels that are zero after the ReLU at every position of every image."""
    model.eval()
    relus = [layer for layer in model.branch.layers if isinstance(layer, torch.nn.ReLU)]
    maxima: list[torch.Tensor | None] = [None] * len(relus)
    indices = np.asarray(indices)
    for i in range(0, len(indices), batch):
        activations = image_batch(images, indices[i:i + batch])
        relu_index = 0
        for layer in model.branch.layers:
            activations = layer(activations)
            if isinstance(layer, torch.nn.ReLU):
                channel_max = activations.amax(dim=(0, 2, 3)).cpu()
                maxima[relu_index] = (channel_max if maxima[relu_index] is None
                                      else torch.maximum(maxima[relu_index], channel_max))
                relu_index += 1
    return [{"attempt": attempt, "network": label, "layer": relu_index + 1,
             "channels": int(channel_max.numel()), "never_active": int((channel_max == 0).sum()),
             "images": len(indices)}
            for relu_index, channel_max in enumerate(maxima)]


def overfit_check(setup: TrainingSetup, split, images, device, steps: int = 300) -> dict:
    """32 fixed pairs without augmentation: the loss must go almost to zero."""
    seed_everything(SEED)
    left, right, labels = pair_arrays(sample_from_pools(all_training_pairs(split), seed=SEED,
                                                        n_pairs=BATCH_SIZE))
    model = setup.new_model().to(device)
    optimizer = setup.new_optimizer(model)
    left_batch, right_batch = image_batch(images, left), image_batch(images, right)
    targets = torch.as_tensor(labels, device=device)
    history = []
    for step in range(1, steps + 1):
        model.train()
        loss = F.binary_cross_entropy_with_logits(model(left_batch, right_batch), targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step in (1, 10, 50, 100, 200, steps):
            history.append((step, round(loss.item(), 5)))
    logits = pair_logits(model, images, left, right, setup.eval_batch)
    return {"positive_in_batch": int(labels.sum()), "loss_per_step": history,
            "final_loss_without_dropout": round(bce_loss(logits, labels), 5),
            "final_accuracy": float(((logits > 0) == (labels == 1)).mean())}


def symmetry_check(model, images, data: PairData, batch: int, n_pairs: int = 512) -> dict:
    """Largest difference between net(left, right) and net(right, left): must be zero."""
    left, right = data.val_left[:n_pairs], data.val_right[:n_pairs]
    logits = pair_logits(model, images, left, right, batch)
    swapped = pair_logits(model, images, right, left, batch)
    return {"pairs": n_pairs, "max_difference": float(np.abs(logits - swapped).max())}


def pilot_run(setup: TrainingSetup, split, images, device, seed: int = SEED) -> list[dict]:
    """5 signers, 2 epochs of 1,000 pairs: checks that the machine works, anticipates no results."""
    pools = pilot_signers(split)
    counts = {k: len(v) for k, v in pools.items()}
    left, right, labels = pair_arrays(sample_from_pools(pools, seed=seed, n_pairs=1000))
    sample = image_batch(images, left[:4])
    print(f"  pools: {counts}; pairs per epoch {len(left)}, positive {int(labels.sum())}; "
          f"batch {tuple(sample.shape)}, values {sorted(torch.unique(sample).tolist())}")
    _, rows, _ = train_model(setup, pools, images, device, 2, seed, None, None, "pilot",
                             pairs_per_epoch=1000)
    return rows


def pilot_signers(split) -> dict:
    """Pair pools of the first 5 training signers."""
    signers = sorted(int(s) for s in split["train_images"])[:5]
    return all_training_pairs(restrict_to_signers(split, signers))


def two_stage_pilot(setup: TrainingSetup, split, images, device, seed: int = SEED) -> list[dict]:
    """The pilot of the two-stage ResNet: one 1,000-pair epoch of the head, then one of fine-tuning."""
    pools = pilot_signers(split)
    model, rows, _ = train_model(replace(setup, stage=HEAD_ONLY), pools, images, device, 1, seed, None, None,
                                 "pilot, head", pairs_per_epoch=1000)
    _, finetune_rows, _ = train_model(replace(setup, stage=GENTLE_FINETUNING), pools, images, device, 1,
                                      seed + STAGE_SEED_OFFSET, None, None, "pilot, fine-tuning",
                                      pairs_per_epoch=1000, model=model)
    return rows + finetune_rows


def head_stage_check(setup: TrainingSetup, split, images, device, ids: np.ndarray) -> dict:
    """One 1,000-pair epoch of the head stage: the branch (weights, BatchNorm statistics and
    embeddings of the images `ids`) must not change, the head must."""
    seed_everything(SEED)
    model = setup.new_model().to(device)
    branch_before = {k: v.detach().cpu().clone() for k, v in model.branch.state_dict().items()}
    head_before = [p.detach().cpu().clone() for p in model.head.parameters()]
    embeddings_before = branch_embeddings(model, images, ids, setup.eval_batch)
    train_model(replace(setup, stage=HEAD_ONLY), pilot_signers(split), images, device, 1, SEED, None, None,
                "head stage check", pairs_per_epoch=1000, model=model)
    branch_after = {k: v.detach().cpu() for k, v in model.branch.state_dict().items()}
    changed = [k for k in branch_before if not torch.equal(branch_before[k], branch_after[k])]
    difference = max((float((branch_after[k].double() - branch_before[k].double()).abs().max())
                      for k in changed), default=0.0)
    embeddings_after = branch_embeddings(model, images, ids, setup.eval_batch)
    return {"branch_tensors": len(branch_before), "branch_tensors_changed": len(changed),
            "max_branch_difference": difference,
            "max_embedding_difference": float(np.abs(embeddings_after - embeddings_before).max()),
            "head_changed": any(not torch.equal(before, after.detach().cpu())
                                for before, after in zip(head_before, model.head.parameters()))}

