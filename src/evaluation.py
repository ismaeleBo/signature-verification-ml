"""Valutazione: punteggi, soglia, metriche — usato da tutte le fasi dalla 3 in poi.

Scritto una volta sola e riusato da baseline, SVM e CNN, cosi' i modelli si
confrontano con metriche identiche e non con varianti leggermente diverse.

CONVENZIONE SUI PUNTEGGI
Un punteggio alto significa "stessa mano". Chi produce distanze le deve
negare prima di passarle di qui.

L'UNITA' E' LA DECISIONE
Una decisione e' una query piu' un'identita' dichiarata. Il punteggio della
decisione aggrega i confronti della query con i riferimenti registrati di
quell'identita'. La regola di aggregazione e' un parametro, perche' quale
sia la migliore e' una domanda sperimentale (esperimento E4).

METRICHE
Oltre alle metriche standard del corso si riportano quelle biometriche:
  FAR  false acceptance rate: falsificazioni accettate come autentiche
  FRR  false rejection rate: firme autentiche rifiutate
  EER  equal error rate: il punto in cui FAR e FRR coincidono
Sono una ridenominazione di 1-precision e 1-recall nel linguaggio del
dominio, ma rendono i risultati confrontabili con la letteratura e
riconoscono che i due errori hanno costi diversi: accettare una firma falsa
in banca costa piu' che rifiutarne una vera.

LA REGOLA SUL TEST SET
La soglia si sceglie SOLO su validation. `pick_threshold` accetta per questo
i punteggi di validation; passarle quelli di test invaliderebbe i numeri
finali.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

SAME, DIFF = 1, 0

AGGREGATIONS = {
    "mean": np.mean,      # media dei confronti con i riferimenti
    "max": np.max,        # basta un riferimento molto simile
    "min": np.min,        # devono somigliare tutti
    "median": np.median,
}


# --------------------------------------------------------------------------
# punteggi
# --------------------------------------------------------------------------

def score_decisions(decisions, pair_score, aggregate: str = "mean") -> np.ndarray:
    """Punteggio per decisione, aggregando i confronti query-riferimento.

    `pair_score(a, b) -> float` riceve due indici immagine e restituisce un
    punteggio in cui piu' alto significa piu' simile.
    """
    agg = AGGREGATIONS[aggregate]
    return np.array([agg([pair_score(d.query, r) for r in d.references])
                     for d in decisions], dtype=np.float64)


def labels_of(decisions) -> np.ndarray:
    return np.array([d.label for d in decisions], dtype=int)


def kinds_of(decisions) -> np.ndarray:
    return np.array([d.kind for d in decisions], dtype=object)


# --------------------------------------------------------------------------
# soglia ed errori
# --------------------------------------------------------------------------

def far_frr(scores: np.ndarray, labels: np.ndarray, thr: float) -> tuple[float, float]:
    """FAR e FRR a una data soglia. Accetta se punteggio >= soglia."""
    pos, neg = labels == SAME, labels == DIFF
    frr = float((scores[pos] < thr).mean()) if pos.any() else 0.0
    far = float((scores[neg] >= thr).mean()) if neg.any() else 0.0
    return far, frr


def _candidate_thresholds(scores: np.ndarray) -> np.ndarray:
    u = np.unique(scores)
    if u.size == 1:
        return np.array([u[0], u[0] + 1e-9])
    mid = (u[:-1] + u[1:]) / 2.0
    return np.concatenate([[u[0] - 1e-9], mid, [u[-1] + 1e-9]])


def sweep(scores: np.ndarray, labels: np.ndarray) -> dict[str, np.ndarray]:
    """FAR e FRR al variare della soglia. E' la curva da mettere in relazione."""
    thrs = _candidate_thresholds(scores)
    pos = np.sort(scores[labels == SAME])
    neg = np.sort(scores[labels == DIFF])
    # Accettazione per score >= soglia: searchsorted conta gli score < soglia.
    frr = np.searchsorted(pos, thrs) / len(pos) if len(pos) else np.zeros(len(thrs))
    far = ((len(neg) - np.searchsorted(neg, thrs)) / len(neg)
           if len(neg) else np.zeros(len(thrs)))
    return {"threshold": thrs, "far": far, "frr": frr, "hter": (far + frr) / 2.0}


def pick_threshold(val_scores: np.ndarray, val_labels: np.ndarray) -> float:
    """Soglia che minimizza (FAR + FRR) / 2 sul VALIDATION set.

    Criterio didattico esplicito: tratta i due errori come ugualmente
    costosi. In un sistema reale il costo di un falso accettato e' piu' alto
    e la soglia andrebbe spostata; qui la scelta va dichiarata, non assunta.
    """
    s = sweep(val_scores, val_labels)
    return float(s["threshold"][int(np.argmin(s["hter"]))])


def eer(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """Equal error rate e soglia a cui si verifica."""
    s = sweep(scores, labels)
    i = int(np.argmin(np.abs(s["far"] - s["frr"])))
    return float((s["far"][i] + s["frr"][i]) / 2.0), float(s["threshold"][i])


def auc_roc(scores: np.ndarray, labels: np.ndarray) -> float:
    """AUC via statistica di Mann-Whitney: non dipende dalla soglia."""
    pos, neg = scores[labels == SAME], scores[labels == DIFF]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(order.size, dtype=np.float64)
    ranks[order] = np.arange(1, order.size + 1)
    # media dei ranghi per i pareggi
    allv = np.concatenate([pos, neg])
    for v in np.unique(allv):
        m = allv == v
        if m.sum() > 1:
            ranks[m] = ranks[m].mean()
    return float((ranks[:pos.size].sum() - pos.size * (pos.size + 1) / 2) / (pos.size * neg.size))


# --------------------------------------------------------------------------
# metriche
# --------------------------------------------------------------------------

@dataclass
class Metrics:
    n: int
    n_same: int
    n_diff: int
    accuracy: float
    precision: float
    recall: float
    f1: float
    far: float
    frr: float
    hter: float
    tp: int
    fp: int
    tn: int
    fn: int

    def row(self) -> dict:
        return {"n": self.n, "accuracy": round(self.accuracy, 4),
                "precision": round(self.precision, 4), "recall": round(self.recall, 4),
                "f1": round(self.f1, 4), "FAR": round(self.far, 4),
                "FRR": round(self.frr, 4), "HTER": round(self.hter, 4),
                "TP": self.tp, "FP": self.fp, "TN": self.tn, "FN": self.fn}


def metrics_at(scores: np.ndarray, labels: np.ndarray, thr: float) -> Metrics:
    pred = (scores >= thr).astype(int)
    tp = int(((pred == SAME) & (labels == SAME)).sum())
    fp = int(((pred == SAME) & (labels == DIFF)).sum())
    tn = int(((pred == DIFF) & (labels == DIFF)).sum())
    fn = int(((pred == DIFF) & (labels == SAME)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    far, frr = far_frr(scores, labels, thr)
    return Metrics(n=len(labels), n_same=int((labels == SAME).sum()),
                   n_diff=int((labels == DIFF).sum()),
                   accuracy=(tp + tn) / len(labels), precision=prec, recall=rec, f1=f1,
                   far=far, frr=frr, hter=(far + frr) / 2, tp=tp, fp=fp, tn=tn, fn=fn)


def evaluate(name: str, val_scores, val_labels, test_scores, test_labels,
             test_kinds, aggregate: str = "mean",
             test_density_gap: np.ndarray | None = None) -> dict:
    """Valutazione completa di un modello. La soglia viene da validation.

    Riporta la condizione combinata e, separatamente, il caso facile
    (negative casuali) e quello difficile (negative abili): un numero solo
    nasconderebbe quale dei due problemi il modello sta risolvendo.

    `test_density_gap` abilita una quarta condizione, **densita appaiata**:
    il terzile di decisioni in cui le due immagini hanno quasi la stessa
    densita di inchiostro. Li' un modello non puo' cavarsela confrontando
    quanto inchiostro c'e', e deve guardare come e' distribuito. Un crollo
    rispetto alla condizione combinata segnala che il modello si appoggiava
    alla densita'; va pero' letto sapendo che quel sottoinsieme e' anche
    intrinsecamente piu' difficile, perche' trattiene le negative piu'
    insidiose.
    """
    thr = pick_threshold(val_scores, val_labels)
    out = {"modello": name, "aggregazione": aggregate, "soglia": round(thr, 6),
           "condizioni": {}}

    pos = test_kinds == "positiva"
    conditions = {
        "combinata": np.ones(len(test_labels), dtype=bool),
        "solo_casuali": pos | (test_kinds == "negativa_casuale"),
        "solo_abili": pos | (test_kinds == "negativa_abile"),
    }
    if test_density_gap is not None:
        cut = np.quantile(test_density_gap, 1 / 3)
        conditions["densita_appaiata"] = test_density_gap <= cut
    for cname, mask in conditions.items():
        m = metrics_at(test_scores[mask], test_labels[mask], thr)
        e, _ = eer(test_scores[mask], test_labels[mask])
        row = m.row()
        row["EER"] = round(e, 4)
        row["AUC"] = round(auc_roc(test_scores[mask], test_labels[mask]), 4)
        out["condizioni"][cname] = row
    return out


def print_report(res: dict) -> None:
    print(f"\n{'='*78}\n{res['modello']}  (aggregazione: {res['aggregazione']}, "
          f"soglia da validation: {res['soglia']})\n{'='*78}")
    hdr = f"{'condizione':16s} {'n':>5s} {'acc':>7s} {'F1':>7s} {'FAR':>7s} {'FRR':>7s} {'EER':>7s} {'AUC':>7s}"
    print(hdr); print("-" * len(hdr))
    for c, r in res["condizioni"].items():
        print(f"{c:16s} {r['n']:5d} {r['accuracy']:7.3f} {r['f1']:7.3f} "
              f"{r['FAR']:7.3f} {r['FRR']:7.3f} {r['EER']:7.3f} {r['AUC']:7.3f}")
    r = res["condizioni"]["combinata"]
    print(f"\nmatrice di confusione (combinata, soglia scelta):")
    print(f"                  predetto SAME   predetto DIFF")
    print(f"  reale SAME      {r['TP']:13d}   {r['FN']:13d}")
    print(f"  reale DIFF      {r['FP']:13d}   {r['TN']:13d}")


def plot_far_frr(scores, labels, thr, title: str, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = sweep(scores, labels)
    e, ethr = eer(scores, labels)
    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    ax.plot(s["threshold"], s["far"], label="FAR — falsificazioni accettate")
    ax.plot(s["threshold"], s["frr"], label="FRR — autentiche rifiutate")
    ax.axvline(thr, ls="--", c="gray", lw=1, label=f"soglia scelta su val = {thr:.3f}")
    ax.plot([ethr], [e], "o", c="crimson", label=f"EER = {e:.3f}")
    ax.set_xlabel("soglia"); ax.set_ylabel("tasso di errore")
    ax.set_title(title); ax.legend(fontsize=8); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------
# rapporto su validation (Fasi 4 e 5: il test si apre solo in Fase 6)
# --------------------------------------------------------------------------

VAL_CONDITIONS = ("combinata", "pulita", "abili", "densita_appaiata")


def validation_masks(kinds: np.ndarray, density_gap: np.ndarray) -> dict[str, np.ndarray]:
    pos = kinds == "positiva"
    return {
        "combinata": np.ones(len(kinds), dtype=bool),
        "pulita": pos | (kinds == "negativa_casuale"),
        "abili": pos | (kinds == "negativa_abile"),
        "densita_appaiata": density_gap <= np.quantile(density_gap, 1 / 3),
    }


def val_report(scores: np.ndarray, labels: np.ndarray, kinds: np.ndarray,
               density_gap: np.ndarray) -> dict:
    """EER e AUC per condizione, sul solo validation. Nessuna soglia.

    Serve a confrontare modelli durante lo sviluppo senza toccare il test.
    Riporta solo metriche indipendenti dalla soglia: una soglia scelta su
    validation e valutata su validation darebbe accuracy ottimistiche.

      combinata          tutte le decisioni
      pulita             positive contro negative casuali: entrambe le
                         immagini sono autentiche, quindi di dicembre 2003,
                         e l'artefatto di sessione non puo' agire (E7)
      abili              positive contro falsificazioni: sessioni diverse
      densita_appaiata   il terzile con il minimo divario di inchiostro
    """
    masks = validation_masks(kinds, density_gap)
    out = {}
    for c, m in masks.items():
        out[f"EER_{c}"] = round(eer(scores[m], labels[m])[0], 4)
        out[f"AUC_{c}"] = round(auc_roc(scores[m], labels[m]), 4)
    return out


def bootstrap_eer_diff(scores_a: np.ndarray, scores_b: np.ndarray, labels: np.ndarray,
                       groups: np.ndarray, mask: np.ndarray | None = None,
                       n_boot: int = 2000, seed: int = 42) -> dict:
    """Intervallo bootstrap dell'EER di A e della differenza A - B.

    Si ricampionano i FIRMATARI registrati, non le decisioni: le decisioni
    di uno stesso firmatario condividono i riferimenti e non sono
    indipendenti, e ricampionarle una a una darebbe intervalli troppo
    stretti. Il bootstrap e' APPAIATO: in ogni replica A e B sono valutati
    sugli stessi firmatari, quindi la differenza non paga la varianza dovuta
    a quali firmatari capitano, che e' la parte grande.

    Su 11 firmatari l'intervallo e' largo, ed e' esattamente l'informazione
    che serve: dice quali differenze fra modelli si possono affermare.
    """
    if mask is not None:
        scores_a, scores_b, labels, groups = (x[mask] for x in (scores_a, scores_b, labels, groups))
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    idx_of = {g: np.flatnonzero(groups == g) for g in ug}
    ea, d = [], []
    for _ in range(n_boot):
        pick = np.concatenate([idx_of[g] for g in rng.choice(ug, size=len(ug), replace=True)])
        y = labels[pick]
        if y.min() == y.max():
            continue
        a, b = eer(scores_a[pick], y)[0], eer(scores_b[pick], y)[0]
        ea.append(a); d.append(a - b)
    ea, d = np.array(ea), np.array(d)
    return {"EER": round(eer(scores_a, labels)[0], 4),
            "EER_ic95": [round(float(np.quantile(ea, .025)), 4), round(float(np.quantile(ea, .975)), 4)],
            "diff": round(eer(scores_a, labels)[0] - eer(scores_b, labels)[0], 4),
            "diff_ic95": [round(float(np.quantile(d, .025)), 4), round(float(np.quantile(d, .975)), 4)],
            "p_peggiore": round(float((d >= 0).mean()), 4)}
