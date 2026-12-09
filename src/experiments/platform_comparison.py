"""La stessa rete siamese su due macchine (Mac con MPS, RTX 3070 con CUDA): quanto cambiano i numeri.

Legge i file fase5-* e fase5-cuda-* dei due tentativi e confronta controlli,
epoca scelta, canali spenti ed EER, con bootstrap appaiato sulle stesse 737
decisioni. Non addestra niente.

    python -m src.experiments.platform_comparison
"""
from __future__ import annotations

import sys

import numpy as np

from src.config import RESULTS_DIR
from src.evaluation.bootstrap import bootstrap_eer_diff, outcome
from src.evaluation.metrics import condition_masks, eer
from src.experiments.siamese_cnn import file_prefix
from src.tables import read_csv, write_csv

PLATFORMS = {"mac": "mps", "3070": "cuda"}
SCORE_COLUMNS = ("cnn_media", "cnn_max", "iniziale_media", "iniziale_max")


def file_name(platform_name: str, attempt: int, kind: str) -> str:
    return f"{file_prefix(PLATFORMS[platform_name], attempt)}{kind}.csv"


def missing_files(kinds=("curve", "punteggi", "canali-morti")) -> list[str]:
    """File necessari al confronto; controlli e ambiente sono solo informativi."""
    expected = [file_name(p, t, k) for p in PLATFORMS for t in (1, 2) for k in kinds]
    return [f for f in expected if not (RESULTS_DIR / f).exists()]


def read_if_present(name: str) -> list[dict]:
    if (RESULTS_DIR / name).exists():
        return read_csv(RESULTS_DIR / name)
    return [{"controllo": "FILE MANCANTE", "voce": "FILE MANCANTE", "valore": name}]


def check_alignment(mac: list[dict], cuda: list[dict]) -> None:
    """Le due macchine devono aver valutato le stesse decisioni, con le stesse feature."""
    keys = ("decisione", "query", "firmatario_dichiarato", "tipo", "etichetta")
    if len(mac) != len(cuda) or any(tuple(a[k] for k in keys) != tuple(b[k] for k in keys)
                                    for a, b in zip(mac, cuda)):
        raise ValueError("the two platforms did not evaluate the same decisions")
    if any(a["divario_inchiostro"] != b["divario_inchiostro"] for a, b in zip(mac, cuda)):
        raise ValueError("different ink gap: features differ between machines; copy features.npz from the Mac")


def compare_scores(mac: list[dict], cuda: list[dict], attempt: int) -> list[dict]:
    check_alignment(mac, cuda)
    labels = np.array([int(r["etichetta"]) for r in mac])
    kinds = np.array([r["tipo"] for r in mac], dtype=object)
    gap = np.array([float(r["divario_inchiostro"]) for r in mac])
    groups = np.array([int(r["firmatario_dichiarato"]) for r in mac])
    rows = []
    for column in SCORE_COLUMNS:
        mac_scores = np.array([float(r[column]) for r in mac])
        cuda_scores = np.array([float(r[column]) for r in cuda])
        max_difference = float(np.abs(mac_scores - cuda_scores).max())
        rank_correlation = float(np.corrcoef(np.argsort(np.argsort(mac_scores)),
                                             np.argsort(np.argsort(cuda_scores)))[0, 1])
        for condition, mask in condition_masks(kinds, gap).items():
            b = bootstrap_eer_diff(cuda_scores, mac_scores, labels, groups, mask)
            rows.append({
                "tentativo": attempt, "punteggio": column, "condizione": condition,
                "EER_mac": round(eer(mac_scores[mask], labels[mask])[0], 4), "EER_3070": b["EER"],
                "diff_3070_meno_mac": b["diff"], "ic95_inf": b["diff_ic95"][0], "ic95_sup": b["diff_ic95"][1],
                "esito": outcome(b["diff_ic95"], "3070 piu' bassa", "mac piu' bassa"),
                "punteggi_identici": bool(np.array_equal(mac_scores, cuda_scores)),
                "massima_differenza_punteggi": float(f"{max_difference:.3g}"),
                "correlazione_di_rango": round(rank_correlation, 4),
            })
    return rows


def chosen_epoch(curve: list[dict]) -> int:
    selection = [r for r in curve if r["addestramento"] == "A selezione"]
    return int(min(selection, key=lambda r: float(r["loss_selezione"]))["epoca"])


def print_side_by_side(title: str, mac: list[dict], cuda: list[dict], key: str, value: str) -> None:
    print(f"\n{title}")
    mac_values = {r[key]: r[value] for r in mac}
    cuda_values = {r[key]: r[value] for r in cuda}
    for k in dict.fromkeys(list(mac_values) + list(cuda_values)):
        print(f"  {k[:62]:62s} {str(mac_values.get(k, '—'))[:24]:>24s}  "
              f"{str(cuda_values.get(k, '—'))[:24]:>24s}")


def main() -> None:
    missing = missing_files()
    if missing:
        print("Missing files from one of the platforms:")
        for f in missing:
            print(f"  results/{f}")
        print("Each machine writes them with `python -m src.experiments.siamese_cnn --checks` and "
              "`python -m src.experiments.siamese_cnn`, with and without `--attempt 1`.")
        sys.exit(1)
    for f in missing_files(("controlli", "ambiente")):
        print(f"WARNING: results/{f} is missing; the comparison of the numbers still runs")

    rows = []
    for attempt in (2, 1):
        print_side_by_side(f"attempt {attempt}: environment{' ' * 44}mac{' ' * 22}3070",
                           read_if_present(file_name("mac", attempt, "ambiente")),
                           read_if_present(file_name("3070", attempt, "ambiente")), "voce", "valore")
        print_side_by_side(f"attempt {attempt}: checks", read_if_present(file_name("mac", attempt, "controlli")),
                           read_if_present(file_name("3070", attempt, "controlli")), "controllo", "valore")
        mac_curve = read_csv(RESULTS_DIR / file_name("mac", attempt, "curve"))
        cuda_curve = read_csv(RESULTS_DIR / file_name("3070", attempt, "curve"))
        print(f"  chosen epoch: mac {chosen_epoch(mac_curve)}, 3070 {chosen_epoch(cuda_curve)}")
        mac_dead = {(r["rete"], r["strato"]): r["mai_attivi"]
                    for r in read_csv(RESULTS_DIR / file_name("mac", attempt, "canali-morti"))}
        cuda_dead = {(r["rete"], r["strato"]): r["mai_attivi"]
                     for r in read_csv(RESULTS_DIR / file_name("3070", attempt, "canali-morti"))}
        print("  never-active channels (net, layer): " + "; ".join(
            f"{k[0]} {k[1]}: {mac_dead[k]} vs {cuda_dead.get(k, '—')}" for k in mac_dead))
        attempt_rows = compare_scores(read_csv(RESULTS_DIR / file_name("mac", attempt, "punteggi")),
                                      read_csv(RESULTS_DIR / file_name("3070", attempt, "punteggi")), attempt)
        attempt_rows = [{**r, "epoca_mac": chosen_epoch(mac_curve), "epoca_3070": chosen_epoch(cuda_curve)}
                        for r in attempt_rows]
        for r in attempt_rows:
            print(f"  {r['punteggio']:15s} {r['condizione']:16s} mac {r['EER_mac']:.4f}  "
                  f"3070 {r['EER_3070']:.4f}  diff {r['diff_3070_meno_mac']:+.4f} "
                  f"[{r['ic95_inf']:+.4f}; {r['ic95_sup']:+.4f}]  {r['esito']}")
        rows += attempt_rows
    write_csv(rows, RESULTS_DIR / "piattaforme-confronto.csv")


if __name__ == "__main__":
    main()
