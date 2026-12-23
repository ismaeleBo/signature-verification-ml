"""Reading and checking the result files of a siamese training run: curves, scores, validation."""
from __future__ import annotations

import numpy as np

from src.evaluation.metrics import validation_report

CONDITIONS = ("combined", "clean", "skilled", "density_matched")


def column(rows: list[dict], name: str) -> np.ndarray:
    return np.array([float(r[name]) for r in rows])


def chosen_epoch(curve: list[dict]) -> int:
    selection = [r for r in curve if r["run"] == "A selection"]
    return int(min(selection, key=lambda r: float(r["loss_selection"]))["epoch"])


def chosen_stage_epochs(curve: list[dict]) -> tuple[int, int]:
    """Two-stage ResNet: the epochs of the head and of the fine-tuning, which must beat the head's loss."""
    def lowest(label: str) -> dict:
        return min((r for r in curve if r["run"] == label), key=lambda r: float(r["loss_selection"]))
    head, finetune = lowest("A1 selection, head"), lowest("A2 selection, fine-tuning")
    improves = float(finetune["loss_selection"]) < float(head["loss_selection"])
    return int(head["epoch"]), int(finetune["epoch"]) if improves else 0


def check_alignment(reference: list[dict], other: list[dict]) -> None:
    """Both score files must hold the same decisions, computed from the same features."""
    keys = ("decision", "query", "claimed_signer", "kind", "label")
    if len(reference) != len(other) or any(
            tuple(reference_row[k] for k in keys) != tuple(other_row[k] for k in keys)
            for reference_row, other_row in zip(reference, other)):
        raise ValueError("the two score files do not hold the same decisions")
    if any(reference_row["ink_gap"] != other_row["ink_gap"]
           for reference_row, other_row in zip(reference, other)):
        raise ValueError("different ink gap: the two runs used different features; "
                         "on the 3070, copy features.npz from the Mac")


def check_metrics(scores: list[dict], validation: list[dict], models: dict[tuple[str, str], str]) -> None:
    """Each model of `models` once in the validation rows, with the EER and AUC of its per-decision scores.

    `models` maps (model, aggregation) of a validation row to the score column it is computed from.
    """
    found = [(r["model"], r["aggregation"]) for r in validation]
    if sorted(found) != sorted(models):
        raise ValueError(f"validation rows {found}, expected each of {list(models)} once")
    labels = np.array([int(r["label"]) for r in scores])
    kinds = np.array([r["kind"] for r in scores], dtype=object)
    for r in validation:
        report = validation_report(column(scores, models[r["model"], r["aggregation"]]),
                                   labels, kinds, column(scores, "ink_gap"))
        for field, value in report.items():
            if float(r[field]) != value:
                raise ValueError(f"{r['model']} {r['aggregation']} {field}: {r[field]} in the validation "
                                 f"file, {value} from the scores")
