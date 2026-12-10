# Verifica di firme autografe offline

Progetto del corso di Machine Learning — Laurea Magistrale, Università di Catania.

## Gruppo

- Anno: xx
- Gruppo: xx
- Membri (nome, cognome, matricola):
  - Studente 1
  - Studente 2
  - Studente 3

## Il problema

Data una firma in questione e le firme di riferimento di un firmatario dichiarato,
stabilire se la firma è autentica o una falsificazione.

Il progetto è formulato come **verifica writer-independent a coppie**: il modello non
impara com'è fatta la firma di una persona specifica, impara a misurare la discrepanza
fra due firme. Di conseguenza funziona anche su firmatari mai visti in addestramento,
e registrare una persona nuova non richiede alcun riaddestramento.

Dataset: **CEDAR**, 55 firmatari, 24 firme autentiche e 24 falsificazioni abili ciascuno.

## Struttura

```
.
├── CLAUDE.md    regole operative del repository
├── data/        dataset e split (i dati non sono versionati, gli split sì)
├── docs/        documentazione e relazione
├── media/       figure, screenshot, immagini per la relazione
├── notebooks/   notebook di analisi ed esperimenti
├── results/     documenti di fase, metriche, tabelle
└── src/         codice sorgente
```

Mappa completa, con il contenuto di ogni file e le colonne di ogni tabella:
[`docs/mappa-del-repository.md`](docs/mappa-del-repository.md).

## Documenti

**Si parte da [`docs/contesto-progetto.md`](docs/contesto-progetto.md).** Se si legge un
solo file, è quello: contiene la formulazione esatta del problema, le decisioni già prese
con il loro perché, lo stato delle fasi e i debiti aperti.

### Orientamento

| File | Contenuto |
|---|---|
| [`docs/contesto-progetto.md`](docs/contesto-progetto.md) | **Punto d'ingresso**: formulazione, decisioni prese, stato, proposte aperte |
| [`results/risultati-consolidati.md`](results/risultati-consolidati.md) | **Tutti i numeri in un posto**, con l'insieme su cui sono misurati e il file che li contiene |
| [`docs/glossario.md`](docs/glossario.md) | Ogni termine, acronimo e libreria spiegati in italiano |
| [`docs/mappa-del-repository.md`](docs/mappa-del-repository.md) | Quale file produce cosa, le colonne dei CSV, la mappa verso le sezioni della relazione |
| [`CLAUDE.md`](CLAUDE.md) | Le regole operative: cosa non si viola, come si scrive, come si committa |

### Progettazione

| File | Contenuto |
|---|---|
| [`docs/analisi-e-proposta.md`](docs/analisi-e-proposta.md) | Analisi del problema, dei dataset e degli approcci, con la proposta motivata |
| [`docs/piano-di-implementazione.md`](docs/piano-di-implementazione.md) | Piano di lavoro in dieci fasi: cosa resta da fare |
| [`docs/report-template.md`](docs/report-template.md) | Il template della relazione fornito dal corso |

### Relazioni di fase

| File | Contenuto |
|---|---|
| [`results/inventario-cedar.md`](results/inventario-cedar.md) | Fase 0 — verifica del dataset sui file reali |
| [`results/preprocessing-fase1.md`](results/preprocessing-fase1.md) | Fase 1 — preprocessing, misura dell'artefatto di acquisizione, split |
| [`results/fase3-baseline.md`](results/fase3-baseline.md) | Fase 3 — baseline a soglia: il pavimento da battere |
| [`results/fase3-diagnosi-forma.md`](results/fase3-diagnosi-forma.md) | Fase 3 — forma, spessore o densità: che cosa distingue davvero due firme |
| [`results/fase4-svm.md`](results/fase4-svm.md) | Fase 4 — feature esplicite, SVM e Random Forest, con bootstrap sui firmatari |
| [`results/hog-orientazioni.md`](results/hog-orientazioni.md) | Fase 4 — il nostro HOG usa 4 orientazioni su 9 sulle maschere binarie: causa, misura e rimedio non ancora provato |
| [`results/resnet-congelato.md`](results/resnet-congelato.md) | Fase 4 — HOG scritto a mano contro ResNet-18 congelato: la rappresentazione è il collo di bottiglia? |

Le verifiche eseguite stanno nei notebook: [`02-coppie.ipynb`](notebooks/02-coppie.ipynb)
(generazione delle coppie) e [`03-feature-svm.ipynb`](notebooks/03-feature-svm.ipynb)
(feature, fold, grid search, bootstrap).

## Ambiente

```bash
conda env create -f environment.yml
conda activate signature-verification
```

Python 3.10, canale conda-forge. Senza attivare l'ambiente:
`conda run -n signature-verification <comando>`.

## Come riprodurre

Il dataset non è versionato. Si scarica e si estrae così:

```bash
curl -L -o signatures.rar https://cedar.buffalo.edu/NIJ/data/signatures.rar
```

```bash
mkdir -p data/raw/cedar && bsdtar -xf signatures.rar -C data/raw/cedar
```

SHA-256 dell'archivio: `f74b859352783b82399c1be48078b79ad637160ba11f16baf92911dd5568f4d6`.
Serve `bsdtar`: `p7zip` non sa decomprimere questo RAR e produce file vuoti senza
segnalare l'errore.

Poi, nell'ordine:

```bash
conda run -n signature-verification python -m src.pipeline.preprocess
```

```bash
conda run -n signature-verification python -m src.pipeline.make_split --seed 42
```

```bash
conda run -n signature-verification python -m src.experiments.acquisition_artifact
```

```bash
conda run -n signature-verification python -m src.experiments.preprocessing_figures
```

```bash
conda run -n signature-verification python -m src.experiments.threshold_baselines
```

```bash
conda run -n signature-verification python -m src.experiments.shape_diagnostics
```

```bash
conda run -n signature-verification python -m src.pipeline.build_features
```

```bash
conda run -n signature-verification python -m src.experiments.classic_models
```

```bash
conda run -n signature-verification python -m src.experiments.cv_protocol_composition
```

```bash
conda run -n signature-verification python -m src.experiments.hog_orientations
```

```bash
conda run -n signature-verification python -m src.pipeline.extract_resnet
```

```bash
conda run -n signature-verification python -m src.experiments.resnet_comparison
```

```bash
conda run -n signature-verification python -m src.experiments.siamese_cnn --checks
```

```bash
conda run -n signature-verification python -m src.experiments.siamese_cnn
```

```bash
conda run -n signature-verification python -m src.experiments.siamese_cnn --attempt 1
```

```bash
conda run -n signature-verification python -m src.experiments.platform_comparison
```

```bash
conda run -n signature-verification python -m unittest discover -s tests
```

`src.pipeline.build_features` e `src.experiments.classic_models` sono la Fase 4: feature in circa 15 secondi, grid
search e valutazione in circa 5 minuti. `--hog full` riproduce il primo tentativo con HOG
non compresso (circa 25 minuti). I due comandi `src.experiments.siamese_cnn` sono la Fase 5: i controlli in
circa 2 minuti, ciascun addestramento completo della CNN fra 14 e 17 minuti sul Mac con GPU (MPS) libera.

## Stato

| Fase | Stato |
|---|---|
| 0 — Verifica del dataset | fatta |
| 1 — Preprocessing e split | fatta |
| 2 — Generazione delle coppie | fatta |
| 3 — Baseline a soglia | fatta, su **test** |
| 4 — Feature esplicite + SVM | fatta, su **validation** |
| 5 — CNN a due rami | fatta, su **validation** |
| 6 — Esperimenti di metodo (riapre il test) | da fare |
| 7 — Acquisizione delle firme del gruppo | da fare |
| 8 — Demo | da fare |
| 9 — Relazione | da fare |

Dove siamo: il meglio che abbiamo, **su validation**, è una Random Forest sui due blocchi
di feature con aggregazione per massimo — EER 0,086 sulla condizione combinata, 0,009
sulla condizione pulita. Il margine sul miglior metodo senza apprendimento è di 2,3 punti
e, su 11 firmatari, non è statisticamente affermabile tranne che nella condizione pulita.
Dettagli e intervalli in [`results/risultati-consolidati.md`](results/risultati-consolidati.md).

> I numeri della Fase 3 sono su test, quelli della Fase 4 su validation: **non si
> confrontano fra loro.** Il test si riapre una volta sola, in Fase 6.
