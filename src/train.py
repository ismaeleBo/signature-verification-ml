"""Addestramento e valutazione della CNN a due rami — Fase 5.

LA DISCIPLINA DEL PIANO, IN QUEST'ORDINE
  python -m src.train --controlli    pilota su 5 firmatari, overfitting di un
                                     batch fisso, simmetria. Pochi minuti
  python -m src.train                addestramento completo e valutazione

DUE TENTATIVI
  --tentativo 1   la rete del piano senza normalizzazione. Conservato perche'
                  il suo difetto, misurato, e' un risultato: file con il
                  prefisso fase5-tentativo1-
  --tentativo 2   (default) la stessa rete con BatchNorm, l'unica modifica.
                  File fase5-
La seconda versione e' stata adottata PRIMA di vederne i numeri su
validation, perche' corregge un difetto misurato sulle immagini di training:
i canali che non si attivano mai, contati da `canali_morti`. Cosi' la scelta
fra i due tentativi non usa validation.

QUALE EPOCA TENERE: UNO SCOSTAMENTO DAL PIANO
Il piano diceva "checkpoint sulla loss di validation minima". Non lo
facciamo, per la stessa ragione per cui la Fase 4 sceglie gli iperparametri
con la cross validation sui firmatari di training e usa validation solo per
confrontare i modelli: se l'epoca si sceglie sugli 11 firmatari di
validation, l'EER della CNN su quegli stessi firmatari e' ottimistico, e il
confronto con la Random Forest non e' alla pari. E' il difetto che la
revisione del 2026-12-05 ha trovato nella variante sul grigio del ResNet,
"scelta sugli stessi firmatari su cui e' misurata".

Quindi due addestramenti con lo stesso seed:
  A. selezione  7 dei 33 firmatari di training restano fuori; si addestra
                sugli altri 26 e si tiene l'epoca con la loss minima sulle
                coppie dei 7. Arresto anticipato dopo PAZIENZA epoche senza
                miglioramento.
  B. finale     tutti i 33 firmatari, esattamente per quel numero di epoche.
                Validation si misura a ogni epoca SOLO per le curve: non
                sceglie niente.

COPPIE PER EPOCA
8.000 coppie ricampionate a ogni epoca dai pool di `all_training_pairs`, con
seed SEED + epoca: meta' positive, un quarto abili, un quarto casuali.

DATA AUGMENTATION
Solo piccole trasformazioni affini, indipendenti per le due immagini:
rotazione entro +-5 gradi, traslazione e scala entro il 5%. Niente
ribaltamenti (una firma specchiata non e' una firma), niente variazioni di
colore (l'ingresso e' binario), niente ritagli che tagliano il tratto.
Interpolazione al pixel piu' vicino, cosi' la maschera resta binaria: una
bilineare introdurrebbe livelli intermedi, il difetto trovato in `bin_224`.

VALUTAZIONE
Su VALIDATION, mai sul test, con le stesse decisioni della Fase 4 (737, con
5 riferimenti ciascuna) e le stesse quattro condizioni. Il punteggio di una
coppia e' la probabilita' (sigmoide del logit); la decisione aggrega i 5
punteggi per media o per massimo. Bootstrap appaiato sui firmatari contro
la Random Forest della Fase 4 e contro il pavimento senza apprendimento, il
coseno di HOG. Il numero da leggere per primo e' la condizione PULITA, dove
la sessione di scansione non puo' agire.

DUE PIATTAFORME IN PARALLELO, LO STESSO CODICE
La CNN gira sul Mac (arm64, GPU via MPS) e su una RTX 3070 (CUDA). Il codice
e' lo stesso: dalla piattaforma dipendono solo il dispositivo, le impostazioni
che rendono ripetibile l'addestramento e il batch di valutazione, che serve
solo alla memoria. Se le due strade eseguissero logiche diverse, una
differenza fra i loro numeri non si saprebbe attribuire.
  - I file del Mac hanno il prefisso fase5-, quelli di CUDA fase5-cuda-:
    il Mac e' stata la prima strada e i suoi file erano gia' pubblicati.
  - Ogni esecuzione scrive anche `<prefisso>ambiente.csv` (macchina, GPU,
    versioni, commit), `<prefisso>controlli.csv` e i punteggi per decisione,
    `<prefisso>punteggi.csv`, che servono a confrontare le due strade con il
    bootstrap appaiato: `python -m src.confronto_piattaforme`.
  - Su CUDA si attivano cuDNN deterministico e
    `torch.use_deterministic_algorithms`, che solleva un errore se
    un'operazione non ha una versione ripetibile. `--controlli` verifica che
    due esecuzioni con lo stesso seed diano la stessa loss.
Anche con lo stesso seed Mac e CUDA non danno gli stessi numeri: il dropout
pesca dal generatore casuale della GPU, che e' diverso. Quanto si spostano e'
proprio quello che il confronto misura.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import random
import subprocess
import time
from pathlib import Path

# su CUDA serve prima che cuBLAS si inizializzi, per avere prodotti ripetibili
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import torch.nn.functional as Fnn

from src import dataset as ds
from src import features as fe
from src import models_classic as mc
from src.evaluation import AGGREGATIONS, bootstrap_eer_diff, val_report
from src.model_cnn import ReteDueRami, n_parametri
from src.pairs import all_training_pairs, sample_from_pools

RESULTS = Path("results")
MEDIA = Path("media")
CHECKPOINT = RESULTS / "models" / "cnn_due_rami.pt"
PREFISSO = "fase5-"
BATCHNORM = True
BATCH_VALUTAZIONE = 128     # solo memoria: in valutazione non cambia i risultati


def prefisso(piattaforma: str, tentativo: int) -> str:
    """fase5-[cuda-][tentativo1-]: il Mac non ha etichetta, era la prima strada."""
    tag = "" if piattaforma == "mps" else f"{piattaforma}-"
    return f"fase5-{tag}" + ("" if tentativo == 2 else "tentativo1-")


def imposta_tentativo(n: int, piattaforma: str | None = None) -> None:
    """1 = rete del piano senza normalizzazione; 2 = con BatchNorm."""
    global CHECKPOINT, PREFISSO, BATCHNORM
    assert n in (1, 2)
    p = piattaforma or scegli_device().type
    BATCHNORM = n == 2
    PREFISSO = prefisso(p, n)
    nome = "cnn_due_rami" + ("" if p == "mps" else f"_{p}") + ("" if n == 2 else "_tentativo1")
    CHECKPOINT = RESULTS / "models" / f"{nome}.pt"


def nuova_rete() -> ReteDueRami:
    return ReteDueRami(BATCHNORM)

SEED = 42
COPPIE_PER_EPOCA = 8000
BATCH = 32
LR = 1e-3
EPOCHE_MAX = 30
PAZIENZA = 6
N_INTERNI = 7
ROTAZIONE = 5.0          # gradi
TRASLAZIONE = 0.05       # frazione del lato
SCALA = 0.05


# --------------------------------------------------------------------------
# infrastruttura
# --------------------------------------------------------------------------

def scegli_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def semina(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)          # semina anche MPS e CUDA
    if torch.cuda.is_available():
        # cuDNN sceglie per default l'algoritmo piu' veloce, che puo' cambiare
        # fra esecuzioni; cosi' sceglie sempre lo stesso. E ogni operazione
        # senza una versione ripetibile solleva un errore invece di passare
        # inosservata. Su MPS non servono: due esecuzioni danno gli stessi bit
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True)


def su_device(maschere: np.ndarray, dev: torch.device) -> torch.Tensor:
    """Tutte le maschere sul device, uint8: 2.640 x 192 x 384 sono 195 MB."""
    return torch.from_numpy(maschere).to(dev)


def lotto(imgs: torch.Tensor, idx: np.ndarray) -> torch.Tensor:
    """Immagini di indice `idx` come float (B, 1, H, W) in {0, 1}."""
    t = torch.as_tensor(idx, device=imgs.device, dtype=torch.long)
    return imgs.index_select(0, t).unsqueeze(1).float()


def aumenta(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Affine casuale per immagine. I parametri si estraggono sulla CPU con
    un generatore dedicato, cosi' dipendono solo dal seed."""
    B, _, H, W = x.shape
    ang = (torch.rand(B, generator=gen) * 2 - 1) * math.radians(ROTAZIONE)
    s = 1 + (torch.rand(B, generator=gen) * 2 - 1) * SCALA
    tx = (torch.rand(B, generator=gen) * 2 - 1) * 2 * TRASLAZIONE
    ty = (torch.rand(B, generator=gen) * 2 - 1) * 2 * TRASLAZIONE
    c, sn = torch.cos(ang), torch.sin(ang)
    # rotazione in pixel espressa nelle coordinate normalizzate di una tela
    # non quadrata (W = 2H): senza i fattori H/W e W/H la firma si deformerebbe
    theta = torch.stack([
        torch.stack([c / s, -sn * H / W / s, tx], 1),
        torch.stack([sn * W / H / s, c / s, ty], 1)], 1).to(x.device)
    grid = Fnn.affine_grid(theta, list(x.shape), align_corners=False)
    return Fnn.grid_sample(x, grid, mode="nearest", padding_mode="zeros",
                           align_corners=False)


@torch.no_grad()
def logit_coppie(model, imgs, a, b, batch: int | None = None) -> np.ndarray:
    model.eval()
    batch = batch or BATCH_VALUTAZIONE
    out = []
    for i in range(0, len(a), batch):
        out.append(model(lotto(imgs, a[i:i + batch]), lotto(imgs, b[i:i + batch])).cpu())
    return torch.cat(out).numpy().astype(np.float64)


def bce(logit: np.ndarray, y: np.ndarray) -> float:
    return float(Fnn.binary_cross_entropy_with_logits(
        torch.as_tensor(logit), torch.as_tensor(y, dtype=torch.float64)))


def auc(score: np.ndarray, y: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, score))


def epoca(model, opt, imgs, a, b, y, gen, aug: bool = True) -> float:
    model.train()
    yt = torch.as_tensor(y, device=imgs.device)
    tot, n = 0.0, 0
    for i in range(0, len(a), BATCH):
        xa, xb = lotto(imgs, a[i:i + BATCH]), lotto(imgs, b[i:i + BATCH])
        if aug:
            xa, xb = aumenta(xa, gen), aumenta(xb, gen)
        loss = Fnn.binary_cross_entropy_with_logits(model(xa, xb), yt[i:i + BATCH])
        opt.zero_grad()
        loss.backward()
        opt.step()
        tot += loss.item() * len(xa)
        n += len(xa)
    return tot / n


# --------------------------------------------------------------------------
# i due addestramenti
# --------------------------------------------------------------------------

def addestra(pools, imgs, dev, epoche: int, seed: int, sorveglia=None,
             pazienza: int | None = None, etichetta: str = "",
             coppie_per_epoca: int = COPPIE_PER_EPOCA):
    """Addestra per al piu' `epoche` epoche.

    `sorveglia(model) -> dict` si chiama a fine epoca e restituisce le misure
    da registrare; se `pazienza` e' dato, la chiave "loss_selezione" decide
    l'arresto anticipato e lo stato migliore.
    """
    semina(seed)
    gen = torch.Generator().manual_seed(seed)
    model = nuova_rete().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    righe, migliore, stato, attesa = [], math.inf, None, 0
    for e in range(1, epoche + 1):
        t0 = time.time()
        a, b, y = ds.indici(sample_from_pools(pools, seed=seed + e, n_pairs=coppie_per_epoca))
        loss_tr = epoca(model, opt, imgs, a, b, y, gen)
        riga = {"addestramento": etichetta, "epoca": e, "loss_training": round(loss_tr, 5)}
        if sorveglia is not None:
            riga.update(sorveglia(model))
        riga["secondi"] = round(time.time() - t0, 1)
        righe.append(riga)
        print("  " + "  ".join(f"{k}={v}" for k, v in riga.items() if k != "addestramento"),
              flush=True)
        if pazienza is not None:
            if riga["loss_selezione"] < migliore:
                migliore, attesa = riga["loss_selezione"], 0
                stato = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                attesa += 1
                if attesa >= pazienza:
                    print(f"  arresto anticipato: {pazienza} epoche senza miglioramento")
                    break
    return model, righe, stato


def selezione(split, imgs, dev) -> tuple[int, list[dict], list[int]]:
    """Addestramento A: sceglie l'epoca su firmatari di training tenuti fuori."""
    resto, interni = ds.firmatari_interni(split, N_INTERNI, SEED)
    pools = all_training_pairs(ds.sottoinsieme(split, resto))
    ia, ib, iy = ds.indici(sample_from_pools(
        all_training_pairs(ds.sottoinsieme(split, interni)), seed=SEED))
    print(f"A. selezione: {len(resto)} firmatari, epoca scelta su {len(interni)} "
          f"({interni}), {len(ia)} coppie")

    def sorveglia(model):
        lg = logit_coppie(model, imgs, ia, ib)
        return {"loss_selezione": round(bce(lg, iy), 5), "auc_selezione": round(auc(lg, iy), 4)}

    _, righe, _ = addestra(pools, imgs, dev, EPOCHE_MAX, SEED, sorveglia, PAZIENZA, "A selezione")
    migliore = min(righe, key=lambda r: r["loss_selezione"])["epoca"]
    print(f"  epoca scelta: {migliore}")
    return migliore, righe, interni


def finale(split, imgs, dev, n_epoche: int, D: dict):
    """Addestramento B: tutti i firmatari di training, per `n_epoche`."""
    pools = all_training_pairs(split)
    print(f"B. finale: 33 firmatari, {n_epoche} epoche")

    def sorveglia(model):
        # solo per le curve: validation non sceglie niente
        lg = logit_coppie(model, imgs, D["va"], D["vb"])
        p = 1 / (1 + np.exp(-lg))
        s = p.reshape(-1, D["n_ref"]).max(axis=1)
        rep = val_report(s, D["vy"], D["vk"], D["gap"])
        return {"loss_validation": round(bce(lg, D["vy_pair"]), 5),
                "EER_validation_max": rep["EER_combinata"],
                "EER_pulita_max": rep["EER_pulita"]}

    model, righe, _ = addestra(pools, imgs, dev, n_epoche, SEED, sorveglia, None, "B finale")
    return model, righe


# --------------------------------------------------------------------------
# valutazione su validation
# --------------------------------------------------------------------------

def riferimenti_fase4(split: dict, D: dict) -> dict[str, np.ndarray]:
    """Punteggi per decisione della RF di Fase 4 e del pavimento, ricalcolati.

    Controllo di parita': le righe ricalcolate devono coincidere con
    `fase4-validation.csv`, altrimenti il bootstrap confronterebbe la CNN con
    qualcosa che non e' la Fase 4.
    """
    import joblib
    raw = fe.with_pair_maps(fe.load())
    F = fe.compact(raw, mc.train_images(split))
    Xv, _ = fe.pair_matrix(F, D["va"], D["vb"], "entrambe")
    rf = joblib.load(mc.MODELS / "rf_entrambe.joblib")
    s_rf = mc.decision_scores(rf, Xv, D["n_ref"], "max")
    sims = fe.pair_similarities(F, D["va"], D["vb"])
    cos = sims[:, fe.PAIR_NAMES.index("hog_coseno")].reshape(-1, D["n_ref"]).max(axis=1)

    with open(RESULTS / "fase4-validation.csv", newline="") as fh:
        rif = {(r["modello"], r["blocco"], r["aggregazione"]): r for r in csv.DictReader(fh)}
    for chiave, s in ((("rf_entrambe", "entrambe", "max"), s_rf),
                      (("soglia su hog_coseno", "nessun apprendimento", "max"), cos)):
        atteso = rif[chiave]
        for k, v in val_report(s, D["vy"], D["vk"], D["gap"]).items():
            assert float(atteso[k]) == v, f"parita' Fase 4 {chiave} {k}: {v} contro {atteso[k]}"
    return {"rf Fase 4 (entrambe, max)": s_rf, "soglia sul coseno di HOG (max)": cos}


@torch.no_grad()
def coseno_embedding(model, imgs, a, b, batch: int | None = None) -> np.ndarray:
    """Coseno fra gli embedding del ramo, senza la testa."""
    model.eval()
    batch = batch or 2 * BATCH_VALUTAZIONE        # immagini, non coppie
    ids, inv = np.unique(np.concatenate([a, b]), return_inverse=True)
    f = torch.cat([model.embedding(lotto(imgs, ids[i:i + batch])).cpu()
                   for i in range(0, len(ids), batch)]).numpy().astype(np.float64)
    f /= np.linalg.norm(f, axis=1, keepdims=True) + 1e-12
    ia, ib = np.split(inv, 2)
    return (f[ia] * f[ib]).sum(axis=1)


def valuta(model, imgs, D: dict, split: dict) -> tuple[list[dict], list[dict], list[dict]]:
    """Righe per la CNN e per il suo controllo, bootstrap contro la Fase 4,
    e i punteggi per decisione.

    Il controllo e' la STESSA rete prima dell'addestramento (stesso seed,
    stessa inizializzazione), usata come distanza: coseno fra gli embedding
    del ramo, senza la testa, che da non addestrata ha un verso casuale.
    Dice quanto della prestazione viene dall'addestramento e quanto
    dall'architettura con pesi casuali.

    I punteggi per decisione vanno su file perche' il confronto fra
    piattaforme li usa nel bootstrap appaiato: due EER messi vicini non dicono
    se la differenza si puo' affermare.
    """
    lg = logit_coppie(model, imgs, D["va"], D["vb"])
    p = 1 / (1 + np.exp(-lg))
    semina(SEED)
    iniziale = nuova_rete().to(imgs.device)
    cos0 = coseno_embedding(iniziale, imgs, D["va"], D["vb"])
    righe, punteggi, colonne = [], {}, {}
    for nome, chiave, sc in (("cnn due rami", "cnn", p),
                             ("ramo all'inizializzazione, coseno", "iniziale", cos0)):
        for agg in ("mean", "max"):
            s = np.array([AGGREGATIONS[agg](r) for r in sc.reshape(-1, D["n_ref"])])
            colonne[f"{chiave}_{'media' if agg == 'mean' else 'max'}"] = s
            if nome == "cnn due rami":
                punteggi[agg] = s
            righe.append({"modello": nome, "aggregazione": agg,
                          "AUC_coppie": round(auc(sc, D["vy_pair"]), 4),
                          **val_report(s, D["vy"], D["vk"], D["gap"])})
    per_decisione = [{"decisione": i, "query": d.query, "firmatario_dichiarato": d.claimed_signer,
                      "firmatario_vero": d.true_signer, "tipo": d.kind, "etichetta": d.label,
                      "divario_inchiostro": float(D["gap"][i]),
                      **{k: float(v[i]) for k, v in colonne.items()}}
                     for i, d in enumerate(D["val"])]

    rif = riferimenti_fase4(split, D)
    gruppi = np.array([d.claimed_signer for d in D["val"]])
    masks = {"combinata": None,
             "pulita": (D["vk"] == "positiva") | (D["vk"] == "negativa_casuale"),
             "abili": (D["vk"] == "positiva") | (D["vk"] == "negativa_abile"),
             "densita_appaiata": D["gap"] <= np.quantile(D["gap"], 1 / 3)}
    boot = []
    for agg, s in punteggi.items():
        for nome, s_rif in rif.items():
            for c, m in masks.items():
                r = bootstrap_eer_diff(s, s_rif, D["vy"], gruppi, m)
                lo, hi = r["diff_ic95"]
                boot.append({"cnn_aggregazione": agg, "contro": nome, "condizione": c,
                             "EER_cnn": r["EER"], "EER_cnn_ic95": json.dumps(r["EER_ic95"]),
                             "diff": r["diff"], "diff_ic95": json.dumps(r["diff_ic95"]),
                             "esito": "cnn migliore" if hi < 0 else
                                      "cnn peggiore" if lo > 0 else "non affermabile"})
    return righe, boot, per_decisione


def ambiente(dev: torch.device) -> list[dict]:
    """Su che cosa ha girato: macchina, GPU, versioni, commit del codice."""
    import sklearn

    def git(*args) -> str:
        try:
            return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()
        except OSError:
            return ""
    # conta solo il codice: un documento non committato non cambia i numeri
    sporco = bool(git("status", "--porcelain", "--untracked-files=no", "--", "src"))
    gpu = (torch.cuda.get_device_name(0) if dev.type == "cuda"
           else "GPU Apple (MPS)" if dev.type == "mps" else "nessuna")
    voci = {"piattaforma": dev.type, "gpu": gpu, "sistema": platform.platform(),
            "architettura": platform.machine(), "python": platform.python_version(),
            "torch": torch.__version__, "cuda": torch.version.cuda or "",
            "cudnn": torch.backends.cudnn.version() if dev.type == "cuda" else "",
            "numpy": np.__version__, "scikit_learn": sklearn.__version__,
            "batch_valutazione": BATCH_VALUTAZIONE,
            "commit": git("rev-parse", "--short", "HEAD") + ("+modifiche" if sporco else "")}
    # gli ingressi devono essere gli stessi su tutte le macchine: l'impronta
    # dei file lo dimostra senza doverli confrontare a mano
    for nome, path in (("sha256_maschere_centrate", ds.CACHE),
                       ("sha256_features", fe.CACHE),
                       ("sha256_rf_fase4", mc.MODELS / "rf_entrambe.joblib")):
        voci[nome] = impronta(path)
    return [{"voce": k, "valore": v} for k, v in voci.items()]


def impronta(path: Path) -> str:
    """I primi 16 caratteri dello SHA-256 del file: bastano a dire se due file sono uguali."""
    import hashlib
    if not Path(path).exists():
        return "assente"
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blocco in iter(lambda: fh.read(1 << 20), b""):
            h.update(blocco)
    return h.hexdigest()[:16]


def scrivi(righe: list[dict], path: Path) -> None:
    mc.write_csv(righe, path)


def figura_curve(righe: list[dict], scelta: int, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    A = [r for r in righe if r["addestramento"] == "A selezione"]
    B = [r for r in righe if r["addestramento"] == "B finale"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot([r["epoca"] for r in A], [r["loss_training"] for r in A], label="training (26 firmatari)")
    ax[0].plot([r["epoca"] for r in A], [r["loss_selezione"] for r in A], label="selezione (7 firmatari di training)")
    ax[0].axvline(scelta, ls="--", c="grey", lw=1)
    ax[0].set_title(f"A. scelta dell'epoca: {scelta}")
    ax[1].plot([r["epoca"] for r in B], [r["loss_training"] for r in B], label="training (33 firmatari)")
    ax[1].plot([r["epoca"] for r in B], [r["loss_validation"] for r in B], label="validation (solo curva)")
    ax[1].set_title("B. addestramento finale")
    for a in ax:
        a.set_xlabel("epoca"); a.set_ylabel("BCE per coppia"); a.legend(); a.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print(f"scritto {path}")


# --------------------------------------------------------------------------
# i tre controlli del piano
# --------------------------------------------------------------------------

def controllo_overfit(split, imgs, dev, passi: int = 300) -> dict:
    """Un batch fisso di 32 coppie, senza augmentation: la loss deve andare
    quasi a zero. Se non ci va, c'e' un bug nelle etichette o nel ciclo."""
    semina(SEED)
    a, b, y = ds.indici(sample_from_pools(all_training_pairs(split), seed=SEED, n_pairs=BATCH))
    model = nuova_rete().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    xa, xb = lotto(imgs, a), lotto(imgs, b)
    yt = torch.as_tensor(y, device=dev)
    storia = []
    for p in range(1, passi + 1):
        model.train()
        loss = Fnn.binary_cross_entropy_with_logits(model(xa, xb), yt)
        opt.zero_grad(); loss.backward(); opt.step()
        if p in (1, 10, 50, 100, 200, passi):
            storia.append((p, round(loss.item(), 5)))
    lg = logit_coppie(model, imgs, a, b)
    return {"positive_nel_batch": int(y.sum()), "loss_per_passo": storia,
            "loss_finale_senza_dropout": round(bce(lg, y), 5),
            "accuratezza_finale": float(((lg > 0) == (y == 1)).mean())}


def controllo_simmetria(model, imgs, D: dict, n: int = 512) -> dict:
    a, b = D["va"][:n], D["vb"][:n]
    ab, ba = logit_coppie(model, imgs, a, b), logit_coppie(model, imgs, b, a)
    return {"coppie": n, "massima_differenza": float(np.abs(ab - ba).max())}


def pilota(split, imgs, dev, seed: int = SEED) -> list[dict]:
    """5 firmatari, 2 epoche da 1.000 coppie: fa girare la macchina, non
    anticipa niente del run completo."""
    firmatari = sorted(int(s) for s in split["train_images"])[:5]
    pools = all_training_pairs(ds.sottoinsieme(split, firmatari))
    conteggi = {k: len(v) for k, v in pools.items()}
    a, b, y = ds.indici(sample_from_pools(pools, seed=seed, n_pairs=1000))
    xa = lotto(imgs, a[:4])
    print(f"  pool: {conteggi}; coppie per epoca {len(a)}, positive {int(y.sum())}; "
          f"lotto {tuple(xa.shape)}, valori {sorted(torch.unique(xa).tolist())}")
    _, righe, _ = addestra(pools, imgs, dev, 2, seed, None, None, "pilota", coppie_per_epoca=1000)
    return righe


def controlli() -> None:
    dev = scegli_device()
    split = ds.carica_split()
    imgs = su_device(ds.maschere_centrate(), dev)
    print(f"device {dev}; maschere {tuple(imgs.shape)}; parametri {n_parametri(nuova_rete())}")
    print("\n1. pilota su 5 firmatari, due volte con lo stesso seed")
    p1 = pilota(split, imgs, dev)
    p2 = pilota(split, imgs, dev)
    diff = max(abs(r1["loss_training"] - r2["loss_training"]) for r1, r2 in zip(p1, p2))
    print(f"  differenza massima di loss fra le due esecuzioni: {diff:.2e}")
    print("\n2. overfitting di un batch fisso di 32 coppie")
    o = controllo_overfit(split, imgs, dev)
    print("  ", o)
    print("\n3. simmetria: rete(a, b) contro rete(b, a), rete appena inizializzata")
    D = mc.load_data(split, fe.load())
    semina(SEED)
    s = controllo_simmetria(nuova_rete().to(dev), imgs, D)
    print("  ", s)

    righe = [{"controllo": f"pilota, esecuzione {k}, epoca {r['epoca']}: loss", "valore": r["loss_training"]}
             for k, p in ((1, p1), (2, p2)) for r in p]
    righe += [
        {"controllo": "pilota: differenza massima di loss fra le due esecuzioni", "valore": diff},
        {"controllo": "pilota: secondi per epoca da 1.000 coppie, media",
         "valore": round(float(np.mean([r["secondi"] for r in p1 + p2])), 2)},
        {"controllo": "overfitting: loss al passo 300", "valore": o["loss_per_passo"][-1][1]},
        {"controllo": "overfitting: loss finale senza dropout", "valore": o["loss_finale_senza_dropout"]},
        {"controllo": "overfitting: accuratezza finale", "valore": o["accuratezza_finale"]},
        {"controllo": "simmetria: massima differenza, rete inizializzata", "valore": s["massima_differenza"]},
    ]
    scrivi(righe, RESULTS / f"{PREFISSO}controlli.csv")
    scrivi(ambiente(dev), RESULTS / f"{PREFISSO}ambiente.csv")


# --------------------------------------------------------------------------

def main() -> None:
    dev = scegli_device()
    split = ds.carica_split()
    imgs = su_device(ds.maschere_centrate(), dev)
    D = mc.load_data(split, fe.load())
    print(f"device {dev}, torch {torch.__version__}, {platform.machine()}; "
          f"parametri {n_parametri(nuova_rete())}")
    t0 = time.time()

    scelta, righe_a, interni = selezione(split, imgs, dev)
    model, righe_b = finale(split, imgs, dev, scelta, D)
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"stato": model.state_dict(), "epoche": scelta, "seed": SEED,
                "batchnorm": BATCHNORM, "firmatari_selezione": interni}, CHECKPOINT)
    print(f"checkpoint {CHECKPOINT}")

    # il difetto del primo tentativo si misura sulle immagini di TRAINING
    semina(SEED)
    morti = canali_morti(nuova_rete().to(dev), imgs, mc.train_images(split), "iniziale") + \
        canali_morti(model, imgs, mc.train_images(split), "addestrata")
    for r in morti:
        print(f"  {r['rete']:10s} strato {r['strato']}: {r['mai_attivi']} canali su "
              f"{r['canali']} mai attivi su {r['immagini']} immagini di training")

    righe, boot, per_decisione = valuta(model, imgs, D, split)
    sim = controllo_simmetria(model, imgs, D)
    print(f"simmetria sul modello finale: {sim}")
    mc.print_table([{**r, "modello": r["modello"]} for r in righe])
    scrivi(righe_a + righe_b, RESULTS / f"{PREFISSO}curve.csv")
    scrivi(morti, RESULTS / f"{PREFISSO}canali-morti.csv")
    scrivi(righe, RESULTS / f"{PREFISSO}validation.csv")
    scrivi(boot, RESULTS / f"{PREFISSO}bootstrap.csv")
    scrivi(per_decisione, RESULTS / f"{PREFISSO}punteggi.csv")
    scrivi(ambiente(dev), RESULTS / f"{PREFISSO}ambiente.csv")
    figura_curve(righe_a + righe_b, scelta, MEDIA / f"{PREFISSO}curve.png")
    print(f"totale {(time.time() - t0) / 60:.1f} minuti")


@torch.no_grad()
def canali_morti(model, imgs, idx, nome: str, batch: int | None = None) -> list[dict]:
    """Per ogni strato, quanti canali non si attivano mai dopo la ReLU.

    Un canale che esce zero su ogni posizione di ogni immagine non riceve
    gradiente e non puo' tornare in vita: e' capacita' persa. Si misura in
    modalita' di valutazione, sulle immagini indicate.
    """
    model.eval()
    batch = batch or BATCH_VALUTAZIONE
    relu = [m for m in model.ramo.strati if isinstance(m, torch.nn.ReLU)]
    massimi: list[torch.Tensor | None] = [None] * len(relu)
    idx = np.asarray(idx)
    for i in range(0, len(idx), batch):
        x = lotto(imgs, idx[i:i + batch])
        k = 0
        for layer in model.ramo.strati:
            x = layer(x)
            if isinstance(layer, torch.nn.ReLU):
                m = x.amax(dim=(0, 2, 3)).cpu()
                massimi[k] = m if massimi[k] is None else torch.maximum(massimi[k], m)
                k += 1
    return [{"tentativo": 2 if BATCHNORM else 1, "rete": nome, "strato": k + 1,
             "canali": int(m.numel()), "mai_attivi": int((m == 0).sum()),
             "immagini": len(idx)} for k, m in enumerate(massimi)]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--controlli", action="store_true")
    ap.add_argument("--tentativo", type=int, choices=(1, 2), default=2)
    ap.add_argument("--batch-valutazione", type=int, default=BATCH_VALUTAZIONE,
                    help="coppie per passaggio in valutazione: solo memoria, "
                         "64 sta negli 8 GB di una RTX 3070")
    args = ap.parse_args()
    BATCH_VALUTAZIONE = args.batch_valutazione
    imposta_tentativo(args.tentativo)
    controlli() if args.controlli else main()
