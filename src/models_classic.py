"""Feature esplicite + SVM e Random Forest — Fase 4.

TRE SVM, NON UNA
  forma               cosa la forma da sola sa fare
  spessore_pressione  il pavimento onesto: un modello che non vede la forma
  entrambe            il modello pratico
Se la terza non migliora la prima, il secondo blocco non aggiunge niente.
Se la seconda va gia' bene da sola, la prima va letta con cautela. Un numero
unico non direbbe quale parte del segnale produce il risultato.

LA CROSS VALIDATION E' SUI FIRMATARI, NON SULLE COPPIE
Le coppie non sono campioni indipendenti: la stessa immagine ne compone
decine. Un k-fold sulle coppie metterebbe la stessa firma in train e in
validation dentro ogni fold, e la grid search sceglierebbe i parametri che
memorizzano meglio. Qui i 33 firmatari di training sono divisi in 5 gruppi;
per ogni fold:
  - addestramento: coppie i cui firmatari stanno TUTTI fuori dal gruppo
  - valutazione:   coppie i cui firmatari stanno TUTTI dentro il gruppo
Le negative casuali che mescolano un firmatario dentro e uno fuori vengono
scartate per quel fold: tenerle porterebbe immagini del gruppo nel training.
`signer_folds` lo verifica con un'asserzione.

LO SCALER STA DENTRO LA PIPELINE
StandardScaler e SVC formano un'unica Pipeline, quindi in ogni fold lo
scaler e' stimato sulle sole coppie di addestramento di quel fold, e nel fit
finale sulle sole coppie di training. Stimarlo su tutto il dataset sarebbe
leakage senza nessun errore visibile.

IL TEST NON SI TOCCA
Il piano apre il test set una volta, in Fase 6, per tutti i modelli insieme.
Qui tutto si misura su validation: la grid search sceglie gli iperparametri
con la CV sui firmatari di training, validation confronta i modelli.
La regola di confronto e' quella fissata in Fase 3: a parita' di risultato
combinato si guarda l'EER a densita' appaiata.

RAPPRESENTAZIONE DI HOG
  --hog pca     (default) le 648 colonne di HOG ridotte a 32 componenti
                principali, stimate sulle sole immagini di training
  --hog pieno   le 648 colonne cosi' come sono: il primo tentativo,
                conservato perche' il confronto e' un risultato
I file di --hog pieno hanno il prefisso fase4-hog-pieno-.

Uso:
    python -m src.models_classic                 # ~5 minuti
    python -m src.models_classic --hog pieno     # ~25 minuti
"""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src import features as fe
from src.evaluation import AGGREGATIONS, labels_of, kinds_of, val_report, bootstrap_eer_diff
from src.pairs import sample_training_pairs, eval_decisions, decisions_to_pairs

RESULTS = Path("results")
MODELS = RESULTS / "models"          # fuori da git: si rigenerano col seed
MEDIA = Path("media")
SPLIT = Path("data/splits/split_seed42.json")

SEED = 42
N_FOLDS = 5
N_JOBS = -1

SVM_GRID = [
    {"svc__kernel": ["linear"], "svc__C": [0.01, 0.1, 1.0]},
    {"svc__kernel": ["rbf"], "svc__C": [0.1, 1.0, 10.0, 100.0],
     "svc__gamma": ["scale", 0.1, 0.01]},
]
# gamma numerico e' relativo a feature standardizzate: 'scale' vale
# 1 / n_feature, cioe' circa 0.0014 con entrambi i blocchi.

RF_GRID = {"max_features": ["sqrt", 0.2], "min_samples_leaf": [1, 5]}
RF_TREES = 300

BLOCKS = ("forma", "spessore_pressione", "entrambe")


# --------------------------------------------------------------------------
# dati
# --------------------------------------------------------------------------

def load_data(split: dict, F: dict) -> dict:
    tr = sample_training_pairs(split, seed=SEED)
    val = eval_decisions(split, "val", seed=SEED)
    cp = decisions_to_pairs(val)
    n_ref = len(val[0].references)
    assert all(len(d.references) == n_ref for d in val)
    ink = F["ink"][:, 0]                                  # frazione di inchiostro
    gap = np.array([np.mean([abs(ink[d.query] - ink[r]) for r in d.references])
                    for d in val])
    return {
        "a": np.array([p.a for p in tr]), "b": np.array([p.b for p in tr]),
        "y": np.array([p.label for p in tr]),
        "kind": np.array([p.kind for p in tr]),
        "sa": np.array([p.signer_a for p in tr]), "sb": np.array([p.signer_b for p in tr]),
        "va": np.array([p.a for p in cp]), "vb": np.array([p.b for p in cp]),
        "vy_pair": np.array([p.label for p in cp]),
        "val": val, "vy": labels_of(val), "vk": kinds_of(val),
        "gap": gap, "n_ref": n_ref,
        "train_signers": sorted(int(s) for s in split["train_images"]),
    }


def signer_folds(signers: list[int], sa: np.ndarray, sb: np.ndarray,
                 k: int = N_FOLDS, seed: int = SEED) -> list[tuple[np.ndarray, np.ndarray]]:
    """Fold per firmatario, nel formato che GridSearchCV accetta come `cv`."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(signers)
    groups = [set(int(s) for s in g) for g in np.array_split(perm, k)]
    folds = []
    for g in groups:
        in_a, in_b = np.isin(sa, list(g)), np.isin(sb, list(g))
        tr = np.flatnonzero(~in_a & ~in_b)
        te = np.flatnonzero(in_a & in_b)
        # nessun firmatario del gruppo compare nelle coppie di addestramento
        assert not (set(sa[tr]) | set(sb[tr])) & g
        assert (set(sa[te]) | set(sb[te])) <= g
        folds.append((tr, te))
    return folds


# --------------------------------------------------------------------------
# modelli
# --------------------------------------------------------------------------

def svm_pipeline() -> Pipeline:
    return Pipeline([("scaler", StandardScaler()),
                     ("svc", SVC(cache_size=2000))])


def rf_model() -> RandomForestClassifier:
    # gli alberi non hanno bisogno di scaler: sono invarianti alla scala
    return RandomForestClassifier(n_estimators=RF_TREES, n_jobs=N_JOBS,
                                  random_state=SEED)


def pair_scores(model, X: np.ndarray) -> np.ndarray:
    """Punteggio di coppia: alto = stessa mano."""
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    return model.predict_proba(X)[:, 1]


def decision_scores(model, Xv: np.ndarray, n_ref: int, agg: str) -> np.ndarray:
    s = pair_scores(model, Xv).reshape(-1, n_ref)
    return np.array([AGGREGATIONS[agg](r) for r in s])


def fold_hog(raw, D, tr):
    """PCA sulle sole firme presenti nelle coppie di training del fold."""
    ids = np.unique(np.concatenate([D["a"][tr], D["b"][tr]]))
    compact = fe.compact(raw, ids)
    cols = [i for i, n in enumerate(compact["shape_names"]) if n.startswith("hog_pc_")]
    return compact["shape"][:, cols]


def fold_matrix(X, indices, D, hog_cols, embedding):
    subset = X[indices]
    if embedding is not None and len(hog_cols):
        subset[:, hog_cols] = np.abs(embedding[D["a"][indices]] - embedding[D["b"][indices]])
    return subset


def grid_search(estimator, grid, X, names, D, folds, embeddings, name):
    """Costruisce le feature di ciascun fold una volta e le riusa per tutta la griglia."""
    t = time.time()
    cols = [i for i, n in enumerate(names) if n.startswith("hog_pc_")]
    X_cv, y_cv, cv_indices = X, D["y"], folds
    if cols:
        matrices, labels, cv_indices = [], [], []
        offset = 0
        for (tr, te), embedding in zip(folds, embeddings, strict=True):
            indices = np.concatenate([tr, te])
            matrices.append(fold_matrix(X, indices, D, cols, embedding))
            labels.append(D["y"][indices])
            boundary = offset + len(tr)
            cv_indices.append((np.arange(offset, boundary),
                               np.arange(boundary, boundary + len(te))))
            offset += len(indices)
        X_cv, y_cv = np.concatenate(matrices), np.concatenate(labels)
    gs = GridSearchCV(estimator, grid, cv=cv_indices, scoring="roc_auc",
                      n_jobs=N_JOBS, refit=False, error_score="raise")
    gs.fit(X_cv, y_cv)
    model = clone(estimator).set_params(**gs.best_params_).fit(X, D["y"])
    el = time.time() - t
    cv = gs.cv_results_
    rows = [{"modello": name,
             "parametri": json.dumps({k.replace("svc__", ""): v
                                      for k, v in p.items()}),
             "AUC_cv_media": round(float(m), 4), "AUC_cv_sd": round(float(s), 4),
             "rango": int(r), "tempo_fit_s": round(float(ft), 1)}
            for p, m, s, r, ft in zip(cv["params"], cv["mean_test_score"],
                                      cv["std_test_score"], cv["rank_test_score"],
                                      cv["mean_fit_time"])]
    print(f"  {name}: migliore {gs.best_params_}  AUC cv {gs.best_score_:.4f}  "
          f"({el / 60:.1f} min)")
    return model, gs.best_params_, rows


def report_row(name: str, block: str, model, Xv, D, params: str = "") -> list[dict]:
    rows = []
    s_pair = pair_scores(model, Xv)
    auc_pair = roc_auc_score(D["vy_pair"], s_pair)
    for agg in ("mean", "max"):
        s = np.array([AGGREGATIONS[agg](r) for r in s_pair.reshape(-1, D["n_ref"])])
        rows.append({"modello": name, "blocco": block, "aggregazione": agg,
                     "parametri": params, "AUC_coppie": round(float(auc_pair), 4),
                     **val_report(s, D["vy"], D["vk"], D["gap"])})
    return rows


def floors(F: dict, D: dict) -> list[dict]:
    """I comparatori senza apprendimento, sulle stesse immagini centrate."""
    sims = fe.pair_similarities(F, D["va"], D["vb"])
    rows = []
    for j, n in enumerate(fe.PAIR_NAMES):
        for agg in ("mean", "max"):
            s = np.array([AGGREGATIONS[agg](r) for r in sims[:, j].reshape(-1, D["n_ref"])])
            rows.append({"modello": f"soglia su {n}", "blocco": "nessun apprendimento",
                         "aggregazione": agg, "parametri": "",
                         "AUC_coppie": round(float(roc_auc_score(D["vy_pair"], sims[:, j])), 4),
                         **val_report(s, D["vy"], D["vk"], D["gap"])})
    return rows


def cv_pairs_vs_signers(raw, X, names, D, folds, embeddings, params):
    """Stesse coppie di valutazione e stessi conteggi per tipo nel training."""
    cols = [i for i, n in enumerate(names) if n.startswith("hog_pc_")]
    rows = []
    rng = np.random.default_rng(SEED)
    for k, ((tr, te), embedding) in enumerate(zip(folds, embeddings, strict=True)):
        available = np.setdiff1d(np.arange(len(X)), te)
        kinds, counts = np.unique(D["kind"][tr], return_counts=True)
        sampled = np.concatenate([
            rng.choice(available[D["kind"][available] == kind], count, replace=False)
            for kind, count in zip(kinds, counts)
        ])
        rng.shuffle(sampled)
        for protocol, train in (("firmatari", tr), ("coppie", sampled)):
            z = embedding
            if protocol == "coppie" and cols:
                z = fold_hog(raw, D, train)
            model = svm_pipeline().set_params(**params)
            model.fit(fold_matrix(X, train, D, cols, z), D["y"][train])
            scores = pair_scores(model, fold_matrix(X, te, D, cols, z))
            train_ids = np.union1d(D["a"][train], D["b"][train])
            eval_ids = np.union1d(D["a"][te], D["b"][te])
            row = {"fold": k, "protocollo": protocol, "n_train": len(train),
                   "immagini_in_comune": len(np.intersect1d(train_ids, eval_ids))}
            for kind, count in zip(kinds, counts):
                row[f"train_{kind}"] = int(count)
                row[f"val_{kind}"] = int(np.sum(D["kind"][te] == kind))
            for condition in ("combinata", "negativa_abile", "negativa_casuale"):
                mask = np.ones(len(te), dtype=bool) if condition == "combinata" else (
                    (D["y"][te] == 1) | (D["kind"][te] == condition))
                row[f"AUC_{condition}"] = roc_auc_score(D["y"][te][mask], scores[mask])
            rows.append(row)
    return rows


# --------------------------------------------------------------------------
# importanza delle feature, per gruppo
# --------------------------------------------------------------------------

def group_permutation(model, Xv, yv, names, n_rep: int = 5, seed: int = SEED) -> list[dict]:
    """Calo di AUC su validation permutando insieme le colonne di un gruppo.

    Si permuta il GRUPPO, non la singola colonna: le 648 colonne di HOG sono
    fortemente correlate, e permutarne una alla volta darebbe a ciascuna
    un'importanza quasi nulla anche se il gruppo intero conta molto.
    """
    rng = np.random.default_rng(seed)
    base = roc_auc_score(yv, pair_scores(model, Xv))
    groups = sorted({fe.group_of(n) for n in names})
    out = []
    for g in groups:
        cols = [i for i, n in enumerate(names) if fe.group_of(n) == g]
        drops = []
        for _ in range(n_rep):
            Xp = Xv.copy()
            Xp[:, cols] = Xv[rng.permutation(len(Xv))][:, cols]
            drops.append(base - roc_auc_score(yv, pair_scores(model, Xp)))
        out.append({"gruppo": g, "n_colonne": len(cols),
                    "calo_AUC": round(float(np.mean(drops)), 4),
                    "calo_AUC_sd": round(float(np.std(drops)), 4)})
    return out


def plot_importance(perm: dict[str, list[dict]], rf, names, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    ax = axes[0]
    groups = [r["gruppo"] for r in next(iter(perm.values()))]
    w = 0.8 / len(perm)
    for k, (mname, rows) in enumerate(perm.items()):
        ax.barh(np.arange(len(groups)) + k * w, [r["calo_AUC"] for r in rows], w,
                xerr=[r["calo_AUC_sd"] for r in rows], label=mname)
    ax.set_yticks(np.arange(len(groups)) + w * (len(perm) - 1) / 2)
    ax.set_yticklabels(groups)
    ax.set_xlabel("calo di AUC su validation permutando il gruppo")
    ax.set_title("Importanza per gruppo di feature")
    ax.legend(fontsize=8); ax.grid(alpha=.3, axis="x")

    ax = axes[1]
    imp = rf.feature_importances_
    top = np.argsort(imp)[::-1][:15][::-1]
    ax.barh(range(len(top)), imp[top],
            color=["tab:orange" if fe.block_of(names[i]) == "spessore_pressione"
                   else "tab:blue" for i in top])
    ax.set_yticks(range(len(top))); ax.set_yticklabels([names[i] for i in top], fontsize=8)
    ax.set_xlabel("importanza (riduzione di impurita')")
    ax.set_title("Random Forest: 15 feature piu' usate\n(blu forma, arancio spessore/pressione)")
    ax.grid(alpha=.3, axis="x")
    fig.tight_layout(); fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------

def bootstrap_table(F: dict, D: dict, models: dict, floor: str = "hog_coseno",
                    floor_agg: str = "max") -> list[dict]:
    """Ogni modello contro il miglior comparatore senza apprendimento.

    Il pavimento e' la soglia sul coseno di HOG con aggregazione massimo, il
    migliore dei tre su validation in condizione combinata.
    """
    sims = fe.pair_similarities(F, D["va"], D["vb"])
    j = fe.PAIR_NAMES.index(floor)
    sb = np.array([AGGREGATIONS[floor_agg](r) for r in sims[:, j].reshape(-1, D["n_ref"])])
    groups = np.array([d.claimed_signer for d in D["val"]])
    pos = D["vk"] == "positiva"
    conds = {"combinata": None,
             "pulita": pos | (D["vk"] == "negativa_casuale"),
             "abili": pos | (D["vk"] == "negativa_abile"),
             "densita_appaiata": D["gap"] <= np.quantile(D["gap"], 1 / 3)}
    rows = []
    for name, (model, Xv) in models.items():
        for agg in ("mean", "max"):
            sa = decision_scores(model, Xv, D["n_ref"], agg)
            for c, m in conds.items():
                r = bootstrap_eer_diff(sa, sb, D["vy"], groups, m)
                rows.append({"modello": name, "aggregazione": agg, "condizione": c,
                             "EER": r["EER"], "EER_ic95": json.dumps(r["EER_ic95"]),
                             "diff_vs_pavimento": r["diff"],
                             "diff_ic95": json.dumps(r["diff_ic95"]),
                             "frazione_repliche_non_migliore": r["p_peggiore"]})
    return rows


def write_csv(rows: list[dict], path: Path) -> None:
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader(); w.writerows(rows)
    print(f"scritto {path}  ({len(rows)} righe)")


def print_table(rows: list[dict]) -> None:
    hdr = (f"{'modello':34s} {'agg':5s} {'comb':>6s} {'pulita':>7s} {'abili':>6s} "
           f"{'dens.app':>8s} {'AUC':>6s}")
    print(hdr); print("-" * len(hdr))
    for r in rows:
        print(f"{r['modello'][:34]:34s} {r['aggregazione']:5s} {r['EER_combinata']:6.3f} "
              f"{r['EER_pulita']:7.3f} {r['EER_abili']:6.3f} "
              f"{r['EER_densita_appaiata']:8.3f} {r['AUC_combinata']:6.3f}")


def train_images(split: dict) -> list[int]:
    return sorted(i for s in split["train_images"].values()
                  for k in ("genuine", "forged") for i in s[k])


def load_features(split: dict, hog: str = "pca") -> dict:
    F = fe.with_pair_maps(fe.load())
    if hog == "pca":
        F = fe.compact(F, train_images(split))
    elif hog != "pieno":
        raise ValueError(hog)
    return F


def main(hog: str = "pca") -> None:
    split = json.loads(SPLIT.read_text())
    raw = fe.with_pair_maps(fe.load())
    F = fe.compact(raw, train_images(split)) if hog == "pca" else raw
    D = load_data(split, F)
    tag = "fase4" if hog == "pca" else "fase4-hog-pieno"
    msuf = "" if hog == "pca" else "_hog_pieno"
    if hog == "pca":
        print(f"HOG ridotto a {fe.HOG_PCA} componenti, varianza spiegata "
              f"{F['hog_pca_varianza']:.3f} (stimata su {len(train_images(split))} immagini di training)")
    folds = signer_folds(D["train_signers"], D["sa"], D["sb"])
    embeddings = [fold_hog(raw, D, tr) if hog == "pca" else None for tr, _ in folds]
    print(f"coppie di training: {len(D['y'])}  decisioni di validation: {len(D['val'])}  "
          f"confronti di validation: {len(D['vy_pair'])}")
    for i, (tr, te) in enumerate(folds):
        print(f"  fold {i}: {len(tr)} coppie di addestramento, {len(te)} di valutazione")

    RESULTS.mkdir(exist_ok=True); MODELS.mkdir(exist_ok=True); MEDIA.mkdir(exist_ok=True)
    res_rows = floors(F, D)
    grid_rows: list[dict] = []
    fitted: dict[str, tuple] = {}

    # ---- tre SVM ----
    print("\ngrid search SVM (CV su 5 gruppi di firmatari, metrica AUC)")
    for block in BLOCKS:
        X, names = fe.pair_matrix(F, D["a"], D["b"], block)
        Xv, _ = fe.pair_matrix(F, D["va"], D["vb"], block)
        model, best, rows = grid_search(svm_pipeline(), SVM_GRID, X, names, D, folds, embeddings, f"svm_{block}")
        grid_rows += rows
        params = json.dumps({k.replace("svc__", ""): v for k, v in best.items()})
        res_rows += report_row(f"svm_{block}", block, model, Xv, D, params)
        fitted[f"svm_{block}"] = (model, Xv, names, best)
        joblib.dump(model, MODELS / f"svm_{block}{msuf}.joblib")

    # ---- Random Forest, stesse feature del modello completo ----
    print("\ngrid search Random Forest (stessi fold)")
    X, names = fe.pair_matrix(F, D["a"], D["b"], "entrambe")
    Xv, _ = fe.pair_matrix(F, D["va"], D["vb"], "entrambe")
    model, best, rows = grid_search(rf_model(), RF_GRID, X, names, D, folds, embeddings, "rf_entrambe")
    grid_rows += rows
    res_rows += report_row("rf_entrambe", "entrambe", model, Xv, D,
                           json.dumps(best))
    rf = model
    joblib.dump(rf, MODELS / f"rf_entrambe{msuf}.joblib")

    comparison = cv_pairs_vs_signers(raw, X, names, D, folds, embeddings,
                                    fitted["svm_entrambe"][3])
    write_csv(comparison, RESULTS / f"{tag}-cv-controllata.csv")

    # ---- ablation dentro il blocco forma ----
    # Iperparametri della svm_forma, non ricercati di nuovo per ogni
    # sottoinsieme: rifare la griglia quadruplicherebbe il tempo, e lo
    # scopo e' confrontare i sottoinsiemi a parita' di modello.
    print("\nablation sul blocco forma (iperparametri di svm_forma)")
    _, _, fnames, fparams = fitted["svm_forma"]
    Xf, _ = fe.pair_matrix(F, D["a"], D["b"], "forma")
    Xfv, _ = fe.pair_matrix(F, D["va"], D["vb"], "forma")
    abl_rows = []
    subsets = {"solo geometria": {"geometria"}, "solo HOG": {"hog"},
               "solo misure di coppia": {"coppia"},
               "forma senza misure di coppia": {"geometria", "hog"},
               "forma completa": {"geometria", "hog", "coppia"}}
    for sname, gset in subsets.items():
        cols = [i for i, n in enumerate(fnames) if fe.group_of(n) in gset]
        m = svm_pipeline().set_params(**fparams).fit(Xf[:, cols], D["y"])
        for r in report_row(sname, "forma", m, Xfv[:, cols], D):
            r["n_feature"] = len(cols)
            abl_rows.append(r)
        print(f"  {sname:30s} {len(cols):4d} feature")

    # ---- importanze ----
    print("\nimportanza per gruppo (permutazione su validation)")
    m_svm, Xv_e, names_e, _ = fitted["svm_entrambe"]
    perm = {"svm_entrambe": group_permutation(m_svm, Xv_e, D["vy_pair"], names_e),
            "rf_entrambe": group_permutation(rf, Xv_e, D["vy_pair"], names_e)}
    imp_rows = [{"modello": k, **r} for k, rows in perm.items() for r in rows]
    for r in imp_rows:
        print(f"  {r['modello']:14s} {r['gruppo']:20s} {r['n_colonne']:4d} col  "
              f"calo AUC {r['calo_AUC']:.4f} ± {r['calo_AUC_sd']:.4f}")
    plot_importance(perm, rf, names_e, MEDIA / f"{tag}-importanze.png")
    print(f"scritto {MEDIA / f'{tag}-importanze.png'}")

    print("\nbootstrap appaiato sui firmatari di validation contro soglia su hog_coseno (max)")
    boot_models = {k: (v[0], v[1]) for k, v in fitted.items()}
    boot_models["rf_entrambe"] = (rf, Xv_e)
    boot_rows = bootstrap_table(F, D, boot_models)
    for r in boot_rows:
        if r["condizione"] in ("combinata", "abili", "pulita", "densita_appaiata"):
            print(f"  {r['modello']:24s} {r['aggregazione']:4s} {r['condizione']:17s} "
                  f"EER {r['EER']:.3f} {r['EER_ic95']:16s} diff {r['diff_vs_pavimento']:+.3f} "
                  f"{r['diff_ic95']:18s} non migliore in {r['frazione_repliche_non_migliore']:.1%}")

    print("\n=== validation: modelli ===")
    print_table(res_rows)
    print("\n=== validation: ablation sul blocco forma ===")
    print_table(abl_rows)

    write_csv(res_rows, RESULTS / f"{tag}-validation.csv")
    write_csv(grid_rows, RESULTS / f"{tag}-grid-search.csv")
    write_csv(abl_rows, RESULTS / f"{tag}-ablation.csv")
    write_csv(imp_rows, RESULTS / f"{tag}-importanze.csv")
    write_csv(boot_rows, RESULTS / f"{tag}-bootstrap.csv")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--hog", choices=["pca", "pieno"], default="pca")
    main(ap.parse_args().hog)
