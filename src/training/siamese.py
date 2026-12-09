"""Addestramento della rete siamese: dispositivo, seed, augmentation, epoche, arresto anticipato.

Procedura: un addestramento su 26 firmatari di training sceglie l'epoca con la
loss minima su 7 firmatari di training tenuti fuori (early stopping); un
secondo addestramento su tutti i 33 firmatari dura esattamente quelle epoche.
Validation non sceglie niente.
"""
from __future__ import annotations

import math
import os
import random
import time
from dataclasses import dataclass

# su CUDA serve prima che cuBLAS si inizializzi, per prodotti di matrici ripetibili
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
from src.models.siamese import SiameseNet  # noqa: E402

PAIRS_PER_EPOCH = 8000
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
MAX_EPOCHS = 30
PATIENCE = 6
N_SELECTION_SIGNERS = 7
ROTATION_DEGREES = 5.0
TRANSLATION = 0.05       # frazione del lato
SCALING = 0.05
EVAL_BATCH = 128         # coppie per passaggio in valutazione: cambia solo la memoria


@dataclass
class TrainingSetup:
    batchnorm: bool = True
    eval_batch: int = EVAL_BATCH

    def new_model(self) -> SiameseNet:
        return SiameseNet(self.batchnorm)


def choose_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def seed_everything(seed: int) -> None:
    """Seed di Python, NumPy e torch; su CUDA anche algoritmi deterministici (errore se mancano)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True)


def to_device(masks: np.ndarray, device: torch.device) -> torch.Tensor:
    """Tutte le maschere sul dispositivo come uint8 (2.640 x 192 x 384 = 195 MB)."""
    return torch.from_numpy(masks).to(device)


def image_batch(images: torch.Tensor, indices: np.ndarray) -> torch.Tensor:
    """Immagini scelte come float (B, 1, H, W) in {0, 1}."""
    index = torch.as_tensor(indices, device=images.device, dtype=torch.long)
    return images.index_select(0, index).unsqueeze(1).float()


def augment(x: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Affine casuale per immagine: rotazione, scala e traslazione piccole, interpolazione nearest.

    I parametri si estraggono sulla CPU, quindi dipendono solo dal seed; la
    maschera resta binaria.
    """
    batch, _, height, width = x.shape
    angle = (torch.rand(batch, generator=generator) * 2 - 1) * math.radians(ROTATION_DEGREES)
    scale = 1 + (torch.rand(batch, generator=generator) * 2 - 1) * SCALING
    tx = (torch.rand(batch, generator=generator) * 2 - 1) * 2 * TRANSLATION
    ty = (torch.rand(batch, generator=generator) * 2 - 1) * 2 * TRANSLATION
    cos, sin = torch.cos(angle), torch.sin(angle)
    # rotazione in pixel su una tela non quadrata: servono i fattori H/W e W/H
    theta = torch.stack([
        torch.stack([cos / scale, -sin * height / width / scale, tx], 1),
        torch.stack([sin * width / height / scale, cos / scale, ty], 1)], 1).to(x.device)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, mode="nearest", padding_mode="zeros", align_corners=False)


@torch.no_grad()
def pair_logits(model, images, a, b, batch: int = EVAL_BATCH) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(a), batch):
        out.append(model(image_batch(images, a[i:i + batch]), image_batch(images, b[i:i + batch])).cpu())
    return torch.cat(out).numpy().astype(np.float64)


def bce_loss(logits: np.ndarray, labels: np.ndarray) -> float:
    return float(F.binary_cross_entropy_with_logits(
        torch.as_tensor(logits), torch.as_tensor(labels, dtype=torch.float64)))


def train_epoch(model, optimizer, images, a, b, labels, generator, augmentation: bool = True) -> float:
    model.train()
    targets = torch.as_tensor(labels, device=images.device)
    total, count = 0.0, 0
    for i in range(0, len(a), BATCH_SIZE):
        xa, xb = image_batch(images, a[i:i + BATCH_SIZE]), image_batch(images, b[i:i + BATCH_SIZE])
        if augmentation:
            xa, xb = augment(xa, generator), augment(xb, generator)
        loss = F.binary_cross_entropy_with_logits(model(xa, xb), targets[i:i + BATCH_SIZE])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item() * len(xa)
        count += len(xa)
    return total / count


def train_model(setup: TrainingSetup, pools, images, device, epochs: int, seed: int,
                monitor=None, patience: int | None = None, label: str = "",
                pairs_per_epoch: int = PAIRS_PER_EPOCH):
    """Addestra per al piu' `epochs` epoche, ricampionando le coppie con seed + epoca.

    `monitor(model) -> dict` aggiunge misure a ogni epoca; con `patience` la
    chiave "loss_selezione" guida l'arresto anticipato.
    """
    seed_everything(seed)
    generator = torch.Generator().manual_seed(seed)
    model = setup.new_model().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    rows, best, best_state, waited = [], math.inf, None, 0
    for epoch in range(1, epochs + 1):
        start = time.time()
        a, b, labels = pair_arrays(sample_from_pools(pools, seed=seed + epoch, n_pairs=pairs_per_epoch))
        train_loss = train_epoch(model, optimizer, images, a, b, labels, generator)
        row = {"addestramento": label, "epoca": epoch, "loss_training": round(train_loss, 5)}
        if monitor is not None:
            row.update(monitor(model))
        row["secondi"] = round(time.time() - start, 1)
        rows.append(row)
        print("  " + "  ".join(f"{k}={v}" for k, v in row.items() if k != "addestramento"), flush=True)
        if patience is not None:
            if row["loss_selezione"] < best:
                best, waited = row["loss_selezione"], 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                waited += 1
                if waited >= patience:
                    print(f"  early stopping: {patience} epochs without improvement")
                    break
    return model, rows, best_state


def select_epoch(setup: TrainingSetup, split, images, device) -> tuple[int, list[dict], list[int]]:
    """Addestramento A: epoca con la loss minima su firmatari di training tenuti fuori."""
    kept, held_out = hold_out_signers(split, N_SELECTION_SIGNERS, SEED)
    pools = all_training_pairs(restrict_to_signers(split, kept))
    sel_a, sel_b, sel_labels = pair_arrays(sample_from_pools(
        all_training_pairs(restrict_to_signers(split, held_out)), seed=SEED))
    print(f"A. selection: {len(kept)} signers, epoch chosen on {len(held_out)} "
          f"({held_out}), {len(sel_a)} pairs")

    def monitor(model):
        logits = pair_logits(model, images, sel_a, sel_b, setup.eval_batch)
        return {"loss_selezione": round(bce_loss(logits, sel_labels), 5),
                "auc_selezione": round(float(roc_auc_score(sel_labels, logits)), 4)}

    _, rows, _ = train_model(setup, pools, images, device, MAX_EPOCHS, SEED, monitor, PATIENCE,
                             "A selezione")
    best_epoch = min(rows, key=lambda r: r["loss_selezione"])["epoca"]
    print(f"  chosen epoch: {best_epoch}")
    return best_epoch, rows, held_out


def train_final(setup: TrainingSetup, split, images, device, n_epochs: int, data: PairData):
    """Addestramento B: tutti i firmatari di training per `n_epochs`; validation solo per le curve."""
    pools = all_training_pairs(split)
    print(f"B. final: 33 signers, {n_epochs} epochs")

    def monitor(model):
        logits = pair_logits(model, images, data.val_a, data.val_b, setup.eval_batch)
        probabilities = 1 / (1 + np.exp(-logits))
        scores = probabilities.reshape(-1, data.n_references).max(axis=1)
        report = validation_report(scores, data.val_labels, data.val_kinds, data.ink_gap)
        return {"loss_validation": round(bce_loss(logits, data.val_pair_labels), 5),
                "EER_validation_max": report["EER_combinata"],
                "EER_pulita_max": report["EER_pulita"]}

    model, rows, _ = train_model(setup, pools, images, device, n_epochs, SEED, monitor, None, "B finale")
    return model, rows


@torch.no_grad()
def embedding_cosine(model, images, a, b, batch: int) -> np.ndarray:
    """Coseno fra gli embedding del ramo, senza la testa."""
    model.eval()
    ids, inverse = np.unique(np.concatenate([a, b]), return_inverse=True)
    embeddings = torch.cat([model.embedding(image_batch(images, ids[i:i + batch])).cpu()
                            for i in range(0, len(ids), batch)]).numpy().astype(np.float64)
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-12
    ia, ib = np.split(inverse, 2)
    return (embeddings[ia] * embeddings[ib]).sum(axis=1)


@torch.no_grad()
def dead_channels(model, images, indices, label: str, batch: int, attempt: int) -> list[dict]:
    """Per strato, i canali che dopo la ReLU valgono zero su ogni posizione di ogni immagine."""
    model.eval()
    relus = [m for m in model.branch.layers if isinstance(m, torch.nn.ReLU)]
    maxima: list[torch.Tensor | None] = [None] * len(relus)
    indices = np.asarray(indices)
    for i in range(0, len(indices), batch):
        x = image_batch(images, indices[i:i + batch])
        k = 0
        for layer in model.branch.layers:
            x = layer(x)
            if isinstance(layer, torch.nn.ReLU):
                m = x.amax(dim=(0, 2, 3)).cpu()
                maxima[k] = m if maxima[k] is None else torch.maximum(maxima[k], m)
                k += 1
    return [{"tentativo": attempt, "rete": label, "strato": k + 1, "canali": int(m.numel()),
             "mai_attivi": int((m == 0).sum()), "immagini": len(indices)}
            for k, m in enumerate(maxima)]


def overfit_check(setup: TrainingSetup, split, images, device, steps: int = 300) -> dict:
    """32 coppie fisse senza augmentation: la loss deve andare quasi a zero."""
    seed_everything(SEED)
    a, b, labels = pair_arrays(sample_from_pools(all_training_pairs(split), seed=SEED, n_pairs=BATCH_SIZE))
    model = setup.new_model().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    xa, xb = image_batch(images, a), image_batch(images, b)
    targets = torch.as_tensor(labels, device=device)
    history = []
    for step in range(1, steps + 1):
        model.train()
        loss = F.binary_cross_entropy_with_logits(model(xa, xb), targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step in (1, 10, 50, 100, 200, steps):
            history.append((step, round(loss.item(), 5)))
    logits = pair_logits(model, images, a, b, setup.eval_batch)
    return {"positive_in_batch": int(labels.sum()), "loss_per_step": history,
            "final_loss_without_dropout": round(bce_loss(logits, labels), 5),
            "final_accuracy": float(((logits > 0) == (labels == 1)).mean())}


def symmetry_check(model, images, data: PairData, batch: int, n: int = 512) -> dict:
    """Massima differenza fra rete(a, b) e rete(b, a): deve essere zero."""
    a, b = data.val_a[:n], data.val_b[:n]
    ab, ba = pair_logits(model, images, a, b, batch), pair_logits(model, images, b, a, batch)
    return {"pairs": n, "max_difference": float(np.abs(ab - ba).max())}


def pilot_run(setup: TrainingSetup, split, images, device, seed: int = SEED) -> list[dict]:
    """5 firmatari, 2 epoche da 1.000 coppie: verifica che la macchina funzioni, non anticipa risultati."""
    signers = sorted(int(s) for s in split["train_images"])[:5]
    pools = all_training_pairs(restrict_to_signers(split, signers))
    counts = {k: len(v) for k, v in pools.items()}
    a, b, labels = pair_arrays(sample_from_pools(pools, seed=seed, n_pairs=1000))
    sample = image_batch(images, a[:4])
    print(f"  pools: {counts}; pairs per epoch {len(a)}, positive {int(labels.sum())}; "
          f"batch {tuple(sample.shape)}, values {sorted(torch.unique(sample).tolist())}")
    _, rows, _ = train_model(setup, pools, images, device, 2, seed, None, None, "pilota",
                             pairs_per_epoch=1000)
    return rows
