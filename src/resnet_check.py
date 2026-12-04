"""HOG scritto a mano contro ResNet-18 congelato, a parita' di tutto il resto.

Proposta 1 di docs/contesto-progetto.md. Risponde a una domanda sola: la
nostra rappresentazione e' il collo di bottiglia della Fase 4?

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

DUE LIVELLI
1. Pavimenti senza apprendimento: una soglia sul coseno. E' il confronto piu'
   pulito fra descrittori, perche' non c'e' nessun classificatore in mezzo.
2. Modelli addestrati sul blocco `entrambe`, SVM e Random Forest, con la PCA
   stimata dentro ciascun fold come nella Fase 4 corretta.

3. Bootstrap appaiato fra descrittori, a parita' di classificatore e
   aggregazione: dice quali differenze sono affermabili su 11 firmatari.
4. Controllo sull'artefatto: il descrittore di UNA firma predice la sessione
   di scansione? Serve a separare "vede la scrittura" da "vede lo scanner",
   che il confronto fra descrittori da solo non distingue. Si misura su
   entrambi i lati — i nostri quattro blocchi e le quattro varianti del
   ResNet — perche' "il ResNet porta l'artefatto" senza sapere quanto ne
   porti HOG non e' un confronto.

Il livello 1 e' il confronto fra descrittori piu' pulito, il 3 dice cosa si
puo' affermare, il 4 dice se un vantaggio e' reale o artefatto. Nessuna delle
quattro tabelle da sola risponde alla domanda: vanno lette insieme.

TUTTO SU VALIDATION. Il test resta chiuso fino alla Fase 6.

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
                    rows.append({"descrittore": etichetta, "modello": nome,
                                 "aggregazione": agg, "condizione": c,
                                 "EER_resnet": r["EER"],
                                 "diff_vs_hog": r["diff"],
                                 "diff_ic95": json.dumps(r["diff_ic95"]),
                                 "esclude_lo_zero":
                                     "sì" if r["diff_ic95"][1] < 0 else "no"})
    return rows


def artefatto_per_descrittore(z, F_raw: dict, train_imgs: list[int]) -> list[dict]:
    """Quanto artefatto di sessione porta CIASCUN descrittore?

    Il descrittore di una singola firma predice la SESSIONE di scansione?

    E' il test di src/artifact_check.py — Random Forest in GroupKFold sui
    firmatari, il caso vale 0,500 — applicato alle 512 dimensioni della rete
    invece che alle statistiche di intensita'. Non ci sono coppie: si chiede
    se da UNA firma si indovina autentica/falsificata, cosa che in CEDAR
    equivale a indovinare dicembre 2003 contro gennaio 2004.

    Serve a decidere la cosa che il confronto fra descrittori da solo non
    separa: se la variante sul grigio vince perche' vede la scrittura o
    perche' vede lo scanner. L'artifact check di Fase 1 aveva misurato 0,729
    sul grigio contro 0,501 sulla binaria con statistiche di intensita'; qui
    si ripete la domanda su una rappresentazione molto piu' ricca.
    """
    man = ac.load_manifest()
    y = np.array([1 if r["label"] == "forged" else 0 for r in man])
    groups = np.array([int(r["signer"]) for r in man])

    # i nostri descrittori, dal vettore per singola firma di Fase 4
    nomi_shape = [str(n) for n in F_raw["shape_names"]]
    hog_cols = [i for i, n in enumerate(nomi_shape) if n.startswith("hog_")]
    geo_cols = [i for i, n in enumerate(nomi_shape) if not n.startswith("hog_")]
    F_pca = fe.compact(F_raw, train_imgs)
    nomi_pca = [str(n) for n in F_pca["shape_names"]]
    pca_cols = [i for i, n in enumerate(nomi_pca) if n.startswith("hog_pc_")]

    blocchi = [
        ("nostro: hog (648)", F_raw["shape"][:, hog_cols]),
        ("nostro: hog PCA (32)", F_pca["shape"][:, pca_cols]),
        ("nostro: geometria (58)", F_raw["shape"][:, geo_cols]),
        ("nostro: spessore_pressione (6)", F_raw["ink"]),
    ]
    blocchi += [(f"resnet {v} (512)", z[v]) for v in z.files]

    out = []
    for etichetta, X in blocchi:
        nomi = [f"d{k}" for k in range(X.shape[1])]
        r = ac.evaluate(np.asarray(X, dtype=np.float64), y, groups, nomi, etichetta)
        out.append({"descrittore": etichetta, "n_feature": r["n_feature"],
                    "accuratezza": r["accuracy"], "auc": r["auc"]})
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


def main() -> None:
    split = json.loads(mc.SPLIT.read_text())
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
    boot = confronto_bootstrap(D, rif, altri)
    tabella([r for r in boot if r["condizione"] in ("combinata", "abili")],
            ("descrittore", "modello", "aggregazione", "condizione",
             "diff_vs_hog", "diff_ic95", "esclude_lo_zero"))
    mc.write_csv(boot, RESULTS / "resnet-congelato-bootstrap.csv")
    print(f"scritto {RESULTS / 'resnet-congelato-bootstrap.csv'}  ({len(boot)} righe)")

    # ---- livello 4: il vantaggio del grigio e' scrittura o scanner? ----
    print("\nl'embedding di UNA firma predice la sessione di scansione?"
          "  (il caso vale 0,500)")
    art = artefatto_per_descrittore(z, F_raw, train_imgs)
    tabella(art, ("descrittore", "n_feature", "accuratezza", "auc"))
    mc.write_csv(art, RESULTS / "resnet-artefatto.csv")
    print(f"scritto {RESULTS / 'resnet-artefatto.csv'}  ({len(art)} righe)")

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
    main()
