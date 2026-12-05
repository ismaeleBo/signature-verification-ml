"""HOG scritto a mano contro ResNet-18 congelato, a parita' di tutto il resto.

Proposta 1 di docs/contesto-progetto.md. Risponde a una domanda sola: la
nostra rappresentazione e' il collo di bottiglia della Fase 4?

La motivazione iniziale attribuiva la diversa importanza di coseno e differenze
alla funzione di coppia. Il coseno usa HOG fine e le differenze HOG grossolano
con PCA: la sostituzione con ResNet valuta la pipeline nel suo complesso.
Inoltre, bin_224 cambia le proporzioni e interpola i pixel; la parita' stretta
vale per bin_nativo. Il livello 4 stima il filtro delle costanti in ogni fold.

COME SI OTTIENE LA PARITA'
Non si riscrive la Fase 4: si sostituisce il descrittore dentro la stessa
catena. Da `src/features.py` si prende il dizionario di feature e se ne fa una
copia in cui:
  - le 648 colonne di HOG del blocco forma diventano le 512 dimensioni
    dell'embedding, con nomi `hog_*` cosi' che `compact` le riduca a 32
    componenti principali esattamente come faceva con HOG;
  - `hog_fine`, usato solo per il coseno di coppia, diventa l'embedding,
    quindi `hog_coseno` diventa il coseno del ResNet.
Tutto il resto e' invariato e condiviso: le 58 colonne di geometria, le 6 di
spessore e pressione, chamfer e IoU sulle stesse maschere centrate, lo split
versionato, i fold per firmatario, la griglia di iperparametri, le regole di
aggregazione, le quattro condizioni di valutazione.

La riga di riferimento `hog (Fase 4)` viene ricalcolata nello stesso run: se
non coincide con results/fase4-validation.csv, il confronto non e' a parita' e
il resto della tabella non si legge.

QUATTRO LIVELLI
1. Pavimenti senza apprendimento: una soglia sul coseno. E' il confronto piu'
   pulito fra descrittori, perche' non c'e' nessun classificatore in mezzo.
2. Modelli addestrati sul blocco `entrambe`, SVM e Random Forest, con la PCA
   stimata dentro ciascun fold come nella Fase 4 corretta.
3. Bootstrap appaiato fra descrittori, sia per i pavimenti sia per i modelli
   addestrati: dice quali differenze sono affermabili su 11 firmatari. Va
   fatto su ENTRAMBI i livelli, altrimenti si verifica con rigore solo la
   differenza che conviene a una delle due parti.
4. Etichetta da una firma sola: confronto anche a 32 e a 6 dimensioni.
   In CEDAR autenticita' e sessione coincidono. La predizione puo' usare
   intensita', forma o entrambe e non identifica la causa del vantaggio.

INSIEMI. I livelli 1, 2 e 3 sono su VALIDATION. Il livello 4 caratterizza i
descrittori e non valuta un sistema di verifica, quindi usa le immagini di
training e validation insieme, 44 firmatari; i firmatari di TEST sono esclusi,
perche' le sue conclusioni orientano il progetto della Fase 5 e il test resta
chiuso fino alla Fase 6.

Uso:
    python -m src.resnet_check
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from src import artifact_check as ac
from src import features as fe
from src import models_classic as mc

PROC = Path("data/processed")
RESULTS = Path("results")
EMB = PROC / "resnet.npz"


def con_embedding(F: dict, z: np.ndarray) -> dict:
    """Copia di F con HOG sostituito dall'embedding, in entrambi i suoi usi."""
    names = [str(n) for n in F["shape_names"]]
    keep = [i for i, n in enumerate(names) if not n.startswith("hog_")]
    G = dict(F)
    G["shape"] = np.concatenate([F["shape"][:, keep], z], axis=1).astype(np.float32)
    G["shape_names"] = np.array([names[i] for i in keep] +
                                [f"hog_{k}" for k in range(z.shape[1])])
    G["hog_fine"] = z                      # il coseno di coppia diventa il suo
    return G


def pavimenti(F: dict, D: dict, etichetta: str) -> list[dict]:
    """Solo la riga del coseno: chamfer e IoU non dipendono dal descrittore."""
    sims = fe.pair_similarities(F, D["va"], D["vb"])
    j = fe.PAIR_NAMES.index("hog_coseno")
    rows = []
    for agg in ("mean", "max"):
        s = np.array([mc.AGGREGATIONS[agg](r)
                      for r in sims[:, j].reshape(-1, D["n_ref"])])
        rows.append({"descrittore": etichetta, "modello": "soglia sul coseno",
                     "aggregazione": agg,
                     "AUC_coppie": round(float(mc.roc_auc_score(D["vy_pair"], sims[:, j])), 4),
                     **mc.val_report(s, D["vy"], D["vk"], D["gap"])})
    return rows


def addestrati(F_raw: dict, D: dict, folds, etichetta: str,
               train_imgs: list[int]) -> tuple[list[dict], dict]:
    """SVM e Random Forest sul blocco `entrambe`, PCA dentro i fold."""
    F = fe.compact(F_raw, train_imgs)
    X, names = fe.pair_matrix(F, D["a"], D["b"], "entrambe")
    Xv, _ = fe.pair_matrix(F, D["va"], D["vb"], "entrambe")
    embeddings = [mc.fold_hog(F_raw, D, tr) for tr, _ in folds]
    rows, fitted = [], {}
    for nome, est, grid in (("svm", mc.svm_pipeline(), mc.SVM_GRID),
                            ("rf", mc.rf_model(), mc.RF_GRID)):
        model, best, _ = mc.grid_search(est, grid, X, names, D, folds,
                                        embeddings, f"{etichetta}/{nome}")
        fitted[nome] = (model, Xv)
        for r in mc.report_row(nome, "entrambe", model, Xv, D, json.dumps(
                {k.replace("svc__", ""): v for k, v in best.items()})):
            rows.append({"descrittore": etichetta, **r})
    return rows, fitted


def verifica_riferimento_hog(rows: list[dict], path: Path) -> None:
    """Confronta le sei righe HOG con le metriche pubblicate, alla precisione del CSV."""
    modelli = {"soglia sul coseno": "soglia su hog_coseno", "svm": "svm_entrambe",
               "rf": "rf_entrambe"}
    with path.open(newline="") as fh:
        ref = {(r["modello"], r["aggregazione"]): r for r in csv.DictReader(fh)}
    attese = {(nome, agg) for nome in modelli for agg in ("mean", "max")}
    if {(r["modello"], r["aggregazione"]) for r in rows} != attese or len(rows) != len(attese):
        raise ValueError("Il controllo richiede sei configurazioni HOG distinte")
    for row in rows:
        key = (modelli[row["modello"]], row["aggregazione"])
        for campo, valore in ref[key].items():
            if campo.startswith(("AUC_", "EER_")) and float(row[campo]) != float(valore):
                raise ValueError(f"Riferimento HOG {key}, {campo}: {row[campo]} contro {valore}")


def confronto_bootstrap(D: dict, rif: dict, altri: dict[str, dict]) -> list[dict]:
    """Bootstrap appaiato fra descrittori, a parita' di classificatore.

    Confronta il modello col ResNet contro QUELLO CON HOG dello stesso tipo e
    con la stessa aggregazione: l'unica cosa che cambia e' il descrittore. Si
    ricampionano gli 11 firmatari di validation, non le decisioni, come in
    Fase 4. Se l'intervallo al 95% contiene lo zero, la differenza fra i due
    descrittori non e' affermabile — ed e' il controllo che serve, perche' in
    Fase 4 abbiamo misurato che su 11 firmatari due punti di EER non si
    distinguono.
    """
    groups = np.array([d.claimed_signer for d in D["val"]])
    pos = D["vk"] == "positiva"
    conds = {"combinata": None,
             "pulita": pos | (D["vk"] == "negativa_casuale"),
             "abili": pos | (D["vk"] == "negativa_abile"),
             "densita_appaiata": D["gap"] <= np.quantile(D["gap"], 1 / 3)}
    rows = []
    for etichetta, fitted in altri.items():
        for nome in ("svm", "rf"):
            for agg in ("mean", "max"):
                sa = mc.decision_scores(*fitted[nome], D["n_ref"], agg)
                sb = mc.decision_scores(*rif[nome], D["n_ref"], agg)
                for c, m in conds.items():
                    r = mc.bootstrap_eer_diff(sa, sb, D["vy"], groups, m)
                    rows.append({"livello": "addestrato", "descrittore": etichetta,
                                 "modello": nome, "aggregazione": agg,
                                 "condizione": c, "EER_resnet": r["EER"],
                                 "diff_vs_hog": r["diff"],
                                 "diff_ic95": json.dumps(r["diff_ic95"]),
                                 "esito": esito(r["diff_ic95"])})
    return rows


def bootstrap_pavimenti(D: dict, F_raw: dict, Fs: dict[str, dict]) -> list[dict]:
    """Bootstrap appaiato fra i COSENI: ResNet contro HOG, stessa aggregazione.

    Senza questo, il livello 1 direbbe "il coseno del ResNet e' peggiore"
    senza averlo verificato, mentre il livello 2 verifica con rigore la
    differenza che va nell'altra direzione: un'asimmetria nel controllo che
    favorirebbe una delle due conclusioni.
    """
    j = fe.PAIR_NAMES.index("hog_coseno")
    groups = np.array([d.claimed_signer for d in D["val"]])
    pos = D["vk"] == "positiva"
    conds = {"combinata": None,
             "pulita": pos | (D["vk"] == "negativa_casuale"),
             "abili": pos | (D["vk"] == "negativa_abile"),
             "densita_appaiata": D["gap"] <= np.quantile(D["gap"], 1 / 3)}
    cos_hog = fe.pair_similarities(F_raw, D["va"], D["vb"])[:, j]
    rows = []
    for v, F in Fs.items():
        cos_rn = fe.pair_similarities(F, D["va"], D["vb"])[:, j]
        for agg in ("mean", "max"):
            sa = np.array([mc.AGGREGATIONS[agg](r) for r in cos_rn.reshape(-1, D["n_ref"])])
            sb = np.array([mc.AGGREGATIONS[agg](r) for r in cos_hog.reshape(-1, D["n_ref"])])
            for c, m in conds.items():
                r = mc.bootstrap_eer_diff(sa, sb, D["vy"], groups, m)
                rows.append({"livello": "pavimento", "descrittore": f"resnet {v}",
                             "modello": "soglia sul coseno", "aggregazione": agg,
                             "condizione": c, "EER_resnet": r["EER"],
                             "diff_vs_hog": r["diff"],
                             "diff_ic95": json.dumps(r["diff_ic95"]),
                             "esito": esito(r["diff_ic95"])})
    return rows


def esito(ic: list[float]) -> str:
    """Quale dei due e' affermabilmente migliore, o nessuno."""
    if ic[1] < 0:
        return "resnet migliore"
    if ic[0] > 0:
        return "hog migliore"
    return "non affermabile"


def sessione(X: np.ndarray, y: np.ndarray, groups: np.ndarray,
             k: int | None) -> tuple[float, float]:
    """Quanto bene UNA firma predice la sessione, con k dimensioni.

    Stesso classificatore di src/artifact_check.py: Random Forest da 300
    alberi, GroupKFold a 5 sui firmatari, il caso vale 0,500. Con `k` la
    riduzione sta DENTRO la pipeline — scaler e PCA stimati sul solo fold di
    addestramento — perche' stimarla prima su tutte le immagini sarebbe la
    stessa fuga che la pull request #1 ha chiuso in Fase 4.
    """
    from sklearn.decomposition import PCA
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.feature_selection import VarianceThreshold
    from sklearn.metrics import accuracy_score, roc_auc_score
    from sklearn.model_selection import GroupKFold, cross_val_predict
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    steps = [("variabili", VarianceThreshold())]
    if k is not None:
        steps.extend([("scaler", StandardScaler()), ("pca", PCA(k, random_state=0))])
    steps.append(("rf", RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1)))
    model = Pipeline(steps)
    prob = cross_val_predict(model, X, y, groups=groups, cv=GroupKFold(n_splits=5),
                             method="predict_proba", n_jobs=1)[:, 1]
    return accuracy_score(y, (prob >= 0.5).astype(int)), roc_auc_score(y, prob)


def artefatto_per_descrittore(z, F_raw: dict, split: dict) -> list[dict]:
    """Quanto predice l'etichetta ciascun descrittore?

    Il descrittore di una singola firma predice la SESSIONE di scansione?

    E' il test di src/artifact_check.py — Random Forest in GroupKFold sui
    firmatari, il caso vale 0,500 — applicato alle 512 dimensioni della rete
    invece che alle statistiche di intensita'. Non ci sono coppie: si chiede
    se da UNA firma si indovina autentica/falsificata, cosa che in CEDAR
    equivale a indovinare dicembre 2003 contro gennaio 2004.

    Il confronto misura quanto ciascun ingresso predice l'etichetta.
    L'origine del segnale resta indeterminata.
    """
    from sklearn.model_selection import GroupKFold

    man = ac.load_manifest()
    test = {int(t) for t in split["signers"]["test"]}
    keep = np.array([int(r["signer"]) not in test for r in man])
    y = np.array([1 if r["label"] == "forged" else 0 for r in man])[keep]
    groups = np.array([int(r["signer"]) for r in man])[keep]

    nomi_shape = [str(n) for n in F_raw["shape_names"]]
    hog_cols = [i for i, n in enumerate(nomi_shape) if n.startswith("hog_")]
    geo_cols = [i for i, n in enumerate(nomi_shape) if not n.startswith("hog_")]
    blocchi = [
        ("nostro: hog", F_raw["shape"][:, hog_cols]),
        ("nostro: geometria", F_raw["shape"][:, geo_cols]),
        ("nostro: spessore_pressione", F_raw["ink"]),
    ] + [(f"resnet {v}", z[v]) for v in z.files]

    out = []
    for etichetta, X in blocchi:
        X = np.asarray(X, dtype=np.float64)[keep]
        utili = int(np.count_nonzero(np.ptp(X, axis=0)))
        dimensioni_fold = [int(np.count_nonzero(np.ptp(X[tr], axis=0)))
                           for tr, _ in GroupKFold(5).split(X, groups=groups)]
        minimo, massimo = min(dimensioni_fold), max(dimensioni_fold)
        for k in (None, 32, 6):
            if k is not None and (k >= utili or k > minimo):
                continue                       # non si riduce a piu' di quanto c'e'
            acc, auc = sessione(X, y, groups, k)
            out.append({"descrittore": etichetta,
                        "dimensioni_originali": X.shape[1],
                        "dimensioni_non_costanti": utili,
                        "dimensioni_usate_min": minimo if k is None else k,
                        "dimensioni_usate_max": massimo if k is None else k,
                        "riduzione": "nessuna" if k is None else f"PCA a {k}",
                        "accuratezza": round(acc, 4), "auc": round(auc, 4),
                        "firmatari": len(set(groups)), "immagini": int(keep.sum())})
    return out


def tabella(rows: list[dict], chiavi: tuple[str, ...]) -> None:
    larg = [30] + [11] * (len(chiavi) - 1)
    testa = " ".join(f"{k[:w]:>{w}s}" if i else f"{k:<{w}s}"
                     for i, (k, w) in enumerate(zip(chiavi, larg)))
    print(testa)
    print("-" * len(testa))
    for r in rows:
        celle = []
        for i, (k, w) in enumerate(zip(chiavi, larg)):
            v = r.get(k, "")
            if i == 0:
                celle.append(f"{str(v):<{w}s}")
            elif isinstance(v, float):
                celle.append(f"{v:>{w}.4f}")
            else:
                celle.append(f"{str(v):>{w}s}")
        print(" ".join(celle))


def livello_quattro(z, F_raw, split):
    print("Predizione dell'etichetta da una firma sui firmatari di training e validation")
    art = artefatto_per_descrittore(z, F_raw, split)
    tabella(art, ("descrittore", "riduzione", "dimensioni_usate_min", "dimensioni_usate_max", "accuratezza", "auc"))
    mc.write_csv(art, RESULTS / "resnet-artefatto.csv")


def main(solo_livello_quattro=False) -> None:
    split = json.loads(mc.SPLIT.read_text())
    if solo_livello_quattro:
        with np.load(EMB) as z:
            livello_quattro(z, fe.load(), split)
        return
    train_imgs = mc.train_images(split)
    F_raw = fe.with_pair_maps(fe.load())
    D = mc.load_data(split, fe.compact(F_raw, train_imgs))
    folds = mc.signer_folds(D["train_signers"], D["sa"], D["sb"])
    z = np.load(EMB)
    varianti = list(z.files)
    print(f"decisioni di validation: {len(D['val'])}   varianti: {', '.join(varianti)}\n")

    # ---- livello 1: pavimenti senza apprendimento ----
    print("coseno di coppia come unico punteggio, su validation")
    righe = pavimenti(F_raw, D, "hog (Fase 4)")
    Fs = {v: con_embedding(F_raw, z[v]) for v in varianti}
    for v in varianti:
        righe += pavimenti(Fs[v], D, f"resnet {v}")
    chiavi = ("descrittore", "aggregazione", "EER_combinata", "EER_pulita",
              "EER_abili", "EER_densita_appaiata", "AUC_combinata")
    tabella([{**r, "descrittore": f"{r['descrittore']}"} for r in righe], chiavi)

    # la variante da portare al livello 2: quella a parita' con HOG, piu' la
    # migliore per AUC combinata se diversa
    best = max((r for r in righe if r["descrittore"] != "hog (Fase 4)"),
               key=lambda r: r["AUC_combinata"])["descrittore"]
    scelte = ["resnet bin_nativo"]
    if best not in scelte:
        scelte.append(best)
    print(f"\nal livello 2: {', '.join(scelte)}  (parita' con HOG, e la migliore)")

    # ---- livello 2: modelli addestrati ----
    print("\ngrid search sul blocco entrambe")
    addestr, rif = addestrati(F_raw, D, folds, "hog (Fase 4)", train_imgs)
    verifica_riferimento_hog([r for r in righe if r["descrittore"] == "hog (Fase 4)"]
                             + addestr, RESULTS / "fase4-validation.csv")
    altri = {}
    for etichetta in scelte:
        v = etichetta.split()[1]
        r, f = addestrati(Fs[v], D, folds, etichetta, train_imgs)
        addestr += r
        altri[etichetta] = f
    print()
    tabella(addestr, ("descrittore", "modello", "aggregazione", "EER_combinata",
                      "EER_abili", "EER_densita_appaiata", "AUC_combinata"))

    # ---- livello 3: la differenza e' affermabile? ----
    print("\nbootstrap appaiato sui firmatari: ResNet contro HOG, stesso classificatore")
    boot = bootstrap_pavimenti(D, F_raw, Fs) + confronto_bootstrap(D, rif, altri)
    tabella([r for r in boot if r["condizione"] in ("combinata", "abili")],
            ("descrittore", "livello", "modello", "aggregazione", "condizione",
             "diff_vs_hog", "diff_ic95", "esito"))
    mc.write_csv(boot, RESULTS / "resnet-congelato-bootstrap.csv")
    print(f"scritto {RESULTS / 'resnet-congelato-bootstrap.csv'}  ({len(boot)} righe)")

    livello_quattro(z, F_raw, split)

    RESULTS.mkdir(exist_ok=True)
    tutte = [{"livello": "pavimento", **r} for r in righe] + \
            [{"livello": "addestrato", **r} for r in addestr]
    campi = ["livello", "descrittore", "modello", "aggregazione", "parametri",
             "AUC_coppie", "EER_combinata", "AUC_combinata", "EER_pulita",
             "AUC_pulita", "EER_abili", "AUC_abili", "EER_densita_appaiata",
             "AUC_densita_appaiata"]
    with open(RESULTS / "resnet-congelato.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=campi, extrasaction="ignore")
        w.writeheader()
        for r in tutte:
            w.writerow({k: r.get(k, "") for k in campi})
    print(f"\nscritto {RESULTS / 'resnet-congelato.csv'}  ({len(tutte)} righe)")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solo-livello-4", action="store_true")
    main(parser.parse_args().solo_livello_4)
