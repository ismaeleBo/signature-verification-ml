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
├── data/        dataset e split (i dati non sono versionati, gli split sì)
├── docs/        documentazione e relazione
├── media/       figure, screenshot, immagini per la relazione
├── notebooks/   notebook di analisi ed esperimenti
├── results/     risultati, metriche, log
└── src/         codice sorgente
```

## Documenti

| File | Contenuto |
|---|---|
| [`docs/analisi-e-proposta.md`](docs/analisi-e-proposta.md) | Analisi del problema, dei dataset e degli approcci, con la proposta motivata |
| [`docs/piano-di-implementazione.md`](docs/piano-di-implementazione.md) | Piano di lavoro in dieci fasi |
| [`results/inventario-cedar.md`](results/inventario-cedar.md) | Verifica del dataset sui file reali |
| [`results/preprocessing-fase1.md`](results/preprocessing-fase1.md) | Preprocessing, misura dell'artefatto di acquisizione, split |
| [`results/fase3-baseline.md`](results/fase3-baseline.md) | Baseline a soglia: il pavimento da battere |
| [`results/fase3-diagnosi-forma.md`](results/fase3-diagnosi-forma.md) | Forma, spessore o densità: che cosa distingue davvero due firme |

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
conda run -n signature-verification python -m src.preprocessing
```

```bash
conda run -n signature-verification python -m src.splits --seed 42
```

```bash
conda run -n signature-verification python -m src.artifact_check
```

```bash
conda run -n signature-verification python -m src.figures
```

## Stato

| Fase | Stato |
|---|---|
| 0 — Verifica del dataset | fatta |
| 1 — Preprocessing e split | fatta |
| 2 — Generazione delle coppie | fatta |
| 3 — Baseline a soglia | fatta |
| 4 — Feature esplicite + SVM | da fare |
| 5 — CNN a due rami | da fare |
| 6 — Esperimenti di metodo | da fare |
| 7 — Acquisizione delle firme del gruppo | da fare |
| 8 — Demo | da fare |
| 9 — Relazione | da fare |
