# Architettura del codice

Come è organizzato `src/`, perché il codice fa le scelte che fa, e che cosa è
cambiato con il refactoring del 2026-12-09. Le motivazioni che prima stavano
nelle docstring sono qui: nel codice restano solo comportamento, significato dei
dati e vincoli tecnici. Le convenzioni di scrittura sono in [`../CLAUDE.md`](../CLAUDE.md).

## 1. La struttura

```
src/
├── config.py          percorsi e seed condivisi
├── tables.py          lettura, scrittura e stampa dei CSV
├── environment.py     macchina, versioni, commit e impronta degli ingressi di un run
├── data/              dati: preprocessing, split, coppie, contenitori
│   ├── preprocessing.py   catena per-immagine: grigio, Otsu, pulizia, ritaglio, ridimensionamento
│   ├── manifest.py        manifest e immagini preprocessate
│   ├── splits.py          split per firmatario, riferimenti e query
│   ├── pairs.py           coppie di training, decisioni di verifica, asserzioni del protocollo
│   ├── pair_data.py       PairData: coppie e decisioni come array, per gli esperimenti
│   └── masks.py           cache delle maschere centrate (ingresso della CNN)
├── features/          descrittori
│   ├── alignment.py       centraggio sul centroide su tela 192 x 384
│   ├── handcrafted.py     feature esplicite in due blocchi, cache, PCA di HOG
│   ├── pair_features.py   vettore di coppia |f_a - f_b| e somiglianze dirette
│   └── resnet.py          embedding di una ResNet-18 congelata
├── evaluation/        metriche
│   ├── metrics.py         punteggi per decisione, condizioni, soglie, FAR/FRR/EER, AUC
│   ├── bootstrap.py       bootstrap appaiato per firmatario sulla differenza di EER
│   └── plots.py           figure per la relazione
├── models/
│   ├── classic.py         SVM, Random Forest, fold per firmatario, grid search
│   └── siamese.py         rete siamese, checkpoint
├── training/
│   └── siamese.py         dispositivo, seed, augmentation, epoche, arresto anticipato, controlli
├── pipeline/          script che preparano i dati
│   ├── preprocess.py      images_{gray,bin,skel}.npy e manifest.csv
│   ├── make_split.py      data/splits/split_seed42.json
│   ├── count_pairs.py     asserzioni e conteggi delle coppie
│   ├── build_features.py  data/processed/features.npz
│   └── extract_resnet.py  data/processed/resnet.npz
└── experiments/       script che producono i risultati in results/ e media/
    ├── acquisition_artifact.py     artefatto di acquisizione (Fase 1)
    ├── preprocessing_figures.py    figure del preprocessing (Fase 1)
    ├── threshold_baselines.py      baseline a soglia, su test (Fase 3)
    ├── shape_diagnostics.py        forma, scheletro, spessore e pressione (Fase 3)
    ├── classic_models.py           SVM e Random Forest (Fase 4)
    ├── cv_protocol_composition.py  composizione dei fold nei due protocolli di CV (Fase 4)
    ├── hog_orientations.py         orientazioni vive di HOG (verifica di Fase 4)
    ├── hog_ablations.py            sfocatura di HOG e funzione di coppia (verifica di Fase 4)
    ├── resnet_comparison.py        HOG contro ResNet congelata (proposta 1)
    ├── siamese_cnn.py              rete siamese (Fase 5)
    └── platform_comparison.py      la stessa rete su Mac e RTX 3070 (Fase 5)
```

Le dipendenze vanno in una sola direzione: `experiments` e `pipeline` usano gli
altri pacchetti, mai il contrario. Un esperimento non importa un altro
esperimento, con un'eccezione: `platform_comparison` riusa il nome dei file di
`siamese_cnn` (`file_prefix`).

## 2. Che cosa resta in italiano, e perché

Il codice è in inglese. Restano in italiano, per compatibilità con i file già
pubblicati e con la relazione:

- i **nomi dei file** di risultati (`fase4-validation.csv`, `fase5-tentativo1-curve.csv`);
- **colonne e valori dei CSV** (`EER_pulita`, `negativa_abile`, `non affermabile`);
- i **nomi delle feature** (`frazione_inchiostro`, `prof_riga_3`), che finiscono nelle importanze;
- i **testi delle figure** in `media/`;
- gli avvisi del preprocessing, che finiscono nel manifest.

Così ogni CSV rigenerato è identico a quello storico, e la verifica del
refactoring si fa confrontando i file byte per byte.

**Checkpoint.** Quelli salvati prima del refactoring hanno chiavi italiane
(`stato`, `epoche`) e moduli con nomi italiani (`ramo.strati`, `testa`).
`models.siamese.load_checkpoint` li riconosce e li converte; i nuovi si salvano
con chiavi inglesi. I nomi dei file di checkpoint (`cnn_due_rami.pt`) sono
rimasti quelli.

## 3. Le scelte incorporate nel codice

Per ogni area, il vincolo che il codice rispetta e dove è motivato per esteso.

### Preprocessing (`data/preprocessing.py`)

- **Ogni operazione usa solo la singola immagine.** In CEDAR le autentiche sono
  state scansionate a dicembre 2003 e le falsificate a gennaio 2004: una
  statistica stimata sul dataset trasporterebbe la differenza fra sessioni.
  Soglia di Otsu, carta e inchiostro della normalizzazione sono stimati
  sull'immagine. Vedi [`../results/preprocessing-fase1.md`](../results/preprocessing-fase1.md).
- **Righe di scansione.** Una componente che tocca il bordo, spessa al massimo 5
  px e lunga almeno l'80% del lato non è un tratto. Riguarda 10 immagini su
  2.640, 8 delle quali falsificate: poche, ma correlate con l'etichetta.
- **Tre uscite.** Il grigio normalizzato conserva la texture del tratto. La
  binaria la toglie ed è la rappresentazione principale. Lo scheletro toglie
  anche lo spessore, quindi isola la geometria. Le proporzioni si conservano
  nel ridimensionamento, perché in CEDAR ci sono 1.937 formati originali diversi.

### Split e coppie (`data/splits.py`, `data/pairs.py`)

- 33/11/11 firmatari con seed 42; 5 riferimenti per firmatario di validation e
  test, scelti con seed `seed * 1000 + firmatario`. Le coppie si costruiscono
  **dopo** lo split e **dentro** ciascun insieme; `pairs.verify` lo controlla.
- Training: coppie bilanciate 1:1 fra stessa mano e mano diversa; le negative
  per metà abili e per metà casuali. Validation e test: l'unità è la
  **decisione**, cioè una query con i riferimenti dell'identità dichiarata; le
  negative casuali sono campionate in numero pari alle abili.
- `leaky_pairs` costruisce di proposito lo split sbagliato, per l'esperimento E1.

### Feature esplicite (`features/`)

- **Due blocchi.** Spessore e pressione valgono da soli AUC 0,862 nella
  condizione pulita ([`../results/fase3-diagnosi-forma.md`](../results/fase3-diagnosi-forma.md)):
  sono informazione sullo scrivente, quindi restano in un blocco separato per
  leggere quanto contribuisce ciascuno.
- **Feature di forma normalizzate**: profili divisi per l'inchiostro totale e
  momenti normalizzati per scala descrivono come è distribuito l'inchiostro,
  non quanto ce n'è.
- **Centraggio sul centroide** prima di ogni descrittore: equivale ad allineare
  ogni coppia, e in Fase 3 valeva 2 punti di EER sulle abili. La tela 192 x 384
  non taglia inchiostro, e `compute_all` lo verifica.
- **HOG compresso a 32 componenti**: le 648 colonne standardizzate pesavano nel
  kernel RBF molto più delle 6 di spessore e pressione. La PCA si stima solo
  sulle immagini di training, e dentro ogni fold nella CV
  ([`../results/fase4-svm.md`](../results/fase4-svm.md)).
- **Limite noto**: sulle maschere binarie HOG usa 4 orientazioni su 9
  ([`../results/hog-orientazioni.md`](../results/hog-orientazioni.md)).
- La rappresentazione di coppia è **simmetrica** e **non contiene l'identità**
  del firmatario.

### Valutazione (`evaluation/`)

- Un punteggio alto significa "stessa mano"; le distanze si negano. Il
  punteggio di una decisione aggrega i confronti con i riferimenti (media,
  massimo, minimo, mediana).
- **Le condizioni** si calcolano in un solo punto, `metrics.condition_masks`:
  - *combinata*: tutte le decisioni;
  - *pulita*: positive contro negative casuali, cioè solo firme autentiche, tutte
    della stessa sessione di scansione, dove l'artefatto non può agire;
  - *abili*: positive contro falsificazioni;
  - *densità appaiata*: il terzo delle decisioni con il minor divario di
    inchiostro fra query e riferimenti.
- La soglia operativa si sceglie solo su validation (`pick_threshold`, minimo di
  (FAR + FRR) / 2). Su validation si riportano solo metriche indipendenti dalla
  soglia (EER, AUC).
- **Bootstrap appaiato** (`bootstrap.py`): si ricampionano i firmatari
  dichiarati, perché le decisioni di uno stesso firmatario condividono i
  riferimenti. Limite in §6.

### Modelli classici (`models/classic.py`)

- Lo scaler sta nella `Pipeline`, quindi si stima sul solo training del fold.
- Nei fold per firmatario si scartano le negative casuali che mescolano un
  firmatario dentro e uno fuori dal gruppo.
- La grid search ottimizza l'AUC **per coppia**, mentre il sistema decide per
  query: debito 5 del contesto.

### Rete siamese (`models/siamese.py`, `training/siamese.py`)

- Architettura del piano, più una **BatchNorm** dopo ogni convoluzione: senza,
  59 canali su 128 dell'ultimo strato si spengono durante l'addestramento
  ("ReLU morte", un canale sempre a zero non riceve gradiente).
  [`../results/fase5-cnn.md`](../results/fase5-cnn.md).
- **Media globale** al posto di `AdaptiveAvgPool2d(1)`: stesso calcolo, ma il
  gradiente del secondo non è ripetibile su CUDA.
- Le due immagini passano insieme nel ramo: stesso calcolo per a e b, e
  statistiche di BatchNorm che non dipendono dall'ordine della coppia.
- **L'epoca si sceglie su 7 firmatari di training tenuti fuori**, non su
  validation, per non dare alla rete un vantaggio di selezione rispetto alla
  Random Forest (decisione 16 del contesto).
- 8.000 coppie ricampionate a ogni epoca con seed `seed + epoca`. Augmentation
  solo affine e piccola, con interpolazione *nearest*, così la maschera resta binaria.
- **Ripetibilità**: su CUDA cuDNN deterministico, `use_deterministic_algorithms`
  e `CUBLAS_WORKSPACE_CONFIG`; su MPS due esecuzioni danno gli stessi bit. Il
  batch di valutazione cambia solo la memoria usata.
- **Baseline con embedding a pesi casuali**: la stessa rete prima
  dell'addestramento, usata come distanza (coseno fra gli embedding del ramo).
  Vedi §6, punto (d), per che cosa può dire e che cosa no.

## 4. Corrispondenza fra vecchi e nuovi nomi

Per leggere i documenti scritti prima del 2026-12-09.

| Prima | Dopo |
|---|---|
| `python -m src.preprocessing` | `python -m src.pipeline.preprocess` |
| `python -m src.splits --seed 42` | `python -m src.pipeline.make_split --seed 42` |
| `python -m src.pairs` | `python -m src.pipeline.count_pairs` |
| `python -m src.features` | `python -m src.pipeline.build_features` |
| `python -m src.resnet_features` | `python -m src.pipeline.extract_resnet` |
| `python -m src.artifact_check` | `python -m src.experiments.acquisition_artifact` |
| `python -m src.figures` | `python -m src.experiments.preprocessing_figures` |
| `python -m src.baseline` | `python -m src.experiments.threshold_baselines` |
| `python -m src.shape_check` | `python -m src.experiments.shape_diagnostics` |
| `python -m src.models_classic [--hog pieno]` | `python -m src.experiments.classic_models [--hog full]` |
| `python -m src.protocol_check` | `python -m src.experiments.cv_protocol_composition` |
| `python -m src.hog_check` | `python -m src.experiments.hog_orientations` |
| `python -m src.hog_confronti` | `python -m src.experiments.hog_ablations` |
| `python -m src.resnet_check [--solo-livello-4]` | `python -m src.experiments.resnet_comparison [--level4-only]` |
| `python -m src.train [--controlli] [--tentativo 1] [--batch-valutazione N]` | `python -m src.experiments.siamese_cnn [--checks] [--attempt 1] [--eval-batch N]` |
| `python -m src.confronto_piattaforme` | `python -m src.experiments.platform_comparison` |
| `evaluation.validation_masks`, `val_report`, `evaluate` | `evaluation.metrics.condition_masks`, `validation_report`, `threshold_report` |
| `features.load`, `with_pair_maps`, `compact` | `features.handcrafted.load_features`, `add_pair_maps`, `compress_hog` |
| `models_classic.load_data` e il dizionario `D` | `data.pair_data.load_pair_data` e `PairData` |
| `models_classic.fold_hog` | `models.classic.fold_hog_embedding` |
| `dataset.maschere_centrate`, `sottoinsieme`, `firmatari_interni`, `indici` | `data.masks.centered_masks`, `data.splits.restrict_to_signers`, `hold_out_signers`, `data.pairs.pair_arrays` |
| `model_cnn.ReteDueRami`, `Ramo`, `MediaGlobale` | `models.siamese.SiameseNet`, `Branch`, `GlobalAvgPool` |
| `train.selezione`, `finale`, `valuta`, `riferimenti_fase4` | `training.siamese.select_epoch`, `train_final`; `experiments.siamese_cnn.evaluate`, `phase4_references` |
| `train.canali_morti`, `coseno_embedding`, `ambiente`, `impronta` | `training.siamese.dead_channels`, `embedding_cosine`; `environment.environment_rows`, `fingerprint` |
| `resnet_check.con_embedding`, `pavimenti`, `addestrati`, `sessione`, `verifica_riferimento_hog` | `experiments.resnet_comparison.with_embedding`, `cosine_rows`, `trained_rows`, `single_signature_accuracy`, `check_hog_reference` |
| `hog_check.istogramma_angoli` | `experiments.hog_orientations.angle_histogram` |

## 5. Registro del refactoring (2026-12-09)

### Che cosa è stato fatto

- `src/` riorganizzato per responsabilità: 19 moduli piatti diventano 7
  pacchetti; gli script che producono risultati sono separati dal codice
  riutilizzabile.
- Nomi, messaggi e opzioni da riga di comando in inglese; docstring accorciate,
  motivazioni spostate qui.
- **Duplicazioni eliminate**: le condizioni di valutazione erano riscritte a mano
  in cinque punti (CNN, Fase 4, ResNet due volte, confronto controllato fra
  protocolli), con nomi diversi nella Fase 3; il manifest si leggeva in tre
  moduli; il CSV si scriveva in sei modi; c'erano due funzioni per scegliere il
  dispositivo e due per stampare tabelle.
- Il dizionario `D` con chiavi come `va`, `vy`, `gap` è diventato la dataclass
  `PairData` con nomi parlanti.
- Lo stato globale di `train.py` (tentativo, prefisso dei file, batch di
  valutazione, modificati da una funzione) è diventato una configurazione
  esplicita: `CnnRun` e `TrainingSetup`.

### Come è stato verificato

Riesecuzione completa sul Mac (MPS) con il codice del commit `f35223c`, dal
preprocessing al confronto fra piattaforme: 19 passi, tutti terminati con codice
di uscita 0. Gli output rigenerati sono stati confrontati con quelli pubblicati
con `git diff` (byte per byte) e, per gli array, con `numpy.array_equal`.

- **Identici**: immagini preprocessate e manifest, split, conteggi delle coppie,
  tutti i CSV di Fase 1, 3 e 4 (tranne la colonna dei tempi, sotto), le figure in
  `media/`, gli array delle feature e degli embedding ResNet, le maschere
  centrate, e per entrambi i tentativi della rete siamese le curve di loss, le
  EER di validation, il bootstrap, i punteggi per decisione e i canali morti;
  identico anche `piattaforme-confronto.csv`.
- **Diversi solo dove il file misura tempo o ambiente**: `tempo_fit_s` in
  `fase4-grid-search.csv`, `secondi` nelle curve della Fase 5, il tempo del
  pilota nei controlli, il commit in `fase5-ambiente.csv`. Per questi file sono
  stati ripristinati quelli pubblicati: i numeri non cambiano e i file storici
  descrivono l'esecuzione che li ha prodotti per prima. Le epoche da oltre
  16.000 secondi del tentativo 1 cadono di notte: con ogni probabilità il Mac è
  andato in stop (non verificato).
- **Osservato**: sulla stessa macchina anche l'addestramento della rete siamese
  è riproducibile; due addestramenti a giorni di distanza danno le stesse loss a
  ogni epoca e gli stessi punteggi.
- Prima della riesecuzione, i checkpoint salvati dal codice vecchio (chiavi
  italiane) erano stati caricati con il codice nuovo e avevano riprodotto
  validation, bootstrap e punteggi identici.
- I 19 test in `tests/` passano.

### Che cosa è cambiato di proposito

- I messaggi a console e le opzioni da riga di comando (tabella in §4).
- I nuovi checkpoint si salvano con chiavi inglesi; i vecchi si caricano ancora.
- La chiave interna `hog_pca_varianza` del dizionario delle feature compresse è
  diventata `hog_pca_explained_variance`; non finisce in nessun file.
- Una costante non usata (`PAIRS` in `figures.py`) è stata tolta.

## 6. Problemi noti, segnalati durante il refactoring

Segnalati da una revisione esterna del codice il 2026-12-09 e verificati qui.

**(a) Le soglie possono dare un EER sbagliato con punteggi `float32`.**
*Osservato*: `_candidate_thresholds` calcola i punti medi fra punteggi adiacenti
nel tipo dei punteggi. In `float32` il punto medio fra due valori che distano
un'unità di arrotondamento coincide con uno dei due, e i `±1e-9` agli estremi
spariscono. Riprodotto: tre punteggi perfettamente separabili danno EER 0,25
invece di 0 in 6 casi su 10 valori di prova. *Dove può pesare*: i punteggi delle
soglie sulle somiglianze dirette (`pair_similarities`, coseno di HOG, chamfer,
IoU) sono `float32`; quelli di SVM, Random Forest, CNN e baseline della Fase 3
sono `float64`. *Correzione*: in un commit separato dopo il refactoring, con un
test di regressione, verificando se cambia qualche numero pubblicato.

**(b) Le cache sono valide solo in base all'esistenza del file.**
`data/processed/features.npz` e `maschere_centrate.npy` si riusano se esistono,
anche se gli array da cui derivano sono stati rigenerati. *Osservato* dalla
revisione: sostituendo l'ingresso, il loader restituisce la maschera vecchia.
Non ha toccato i risultati pubblicati (il preprocessing non è mai cambiato), ma
è un rischio. *Correzione proposta*: legare la cache all'impronta degli ingressi.
Rinviata a dopo il refactoring perché cambia il comportamento.

**(c) Condizioni di valutazione duplicate.** Corretto nel refactoring (§5).

**(d) Il confronto con la rete a pesi casuali cambia anche il punteggio.** La CNN
addestrata usa la testa di classificazione, il riferimento non addestrato il
coseno fra embedding. La vicinanza dei loro EER descrive le due configurazioni,
ma **non isola il contributo dell'addestramento**: cambiano insieme i pesi e la
funzione di confronto. Il riferimento va chiamato *baseline con embedding a pesi
casuali*. Per isolare l'effetto dell'addestramento sugli embedding servirebbe il
coseno anche sulla rete addestrata: non è stato misurato.

**(e) Il bootstrap per firmatario dichiarato lascia una dipendenza fra gruppi.**
*Osservato* su `fase5-punteggi.csv`: 149 delle 473 query distinte di validation
compaiono con più di un firmatario dichiarato. Una query autentica di S è una
decisione positiva per S e una negativa casuale per un altro firmatario.
Coinvolge 149 decisioni positive e tutte le 264 negative casuali. Ricampionare
per firmatario dichiarato tiene conto dei riferimenti condivisi, ma la stessa
query può finire in due gruppi diversi, quindi i gruppi non sono del tutto
indipendenti. Riguarda le condizioni che contengono le negative casuali
(combinata, pulita, densità appaiata), non quella delle abili, dove ogni query
compare una volta sola. *Verso ed entità dell'effetto sugli intervalli non sono
stati misurati*: va dichiarato come limite.

## 7. Candidati alla rimozione, da decidere insieme

Niente di questo è stato eliminato. Per ciascuno: chi lo usa e che valore ha per la relazione.

| Elemento | Chi lo usa | Valore per la relazione | Proposta |
|---|---|---|---|
| `classic_models --hog full` e i file `fase4-hog-pieno-*` (4 CSV, 1 figura, 4 modelli locali) | notebook 03 (confronto delle grid search), [`fase4-svm.md`](../results/fase4-svm.md), risultati consolidati | alto: è il primo tentativo che motiva la PCA di HOG, cioè il percorso | tenere |
| `siamese_cnn --attempt 1` e i file `fase5-tentativo1-*` | [`fase5-cnn.md`](../results/fase5-cnn.md), confronto fra piattaforme | alto: è la prova del difetto delle ReLU morte e della correzione | tenere |
| `platform_comparison` e i file `fase5-cuda-*` (16 file) | [`piattaforme-confronto.md`](../results/piattaforme-confronto.md) | medio: mostra la variabilità dovuta alla macchina | tenere |
| `data.pairs.leaky_pairs` | solo il notebook 02, per ora | alto in futuro: serve all'esperimento E1 della Fase 6 | tenere |
| aggregazioni `min` e `median` | `min` solo dalla baseline della Fase 3; `median` da nessuno | basso; `median` potrebbe servire all'esperimento E4 | tenere `min`; `median` da decidere |
| opzione `--n-pairs` di `pipeline.count_pairs` | nessuno | nullo | eliminabile |
| ramo locale `pr1-new` e remoto `pr1/revisione` | nessuno: residui della pull request #1, già unita | nullo | eliminabili |

Un'incoerenza che non si può togliere senza rompere i CSV storici: la stessa
condizione si chiama `solo_casuali` in `fase3-baseline.csv`, `pulita (pos vs casuali)`
in `fase3-diagnosi-forma.csv` e `pulita` dalla Fase 4 in poi. Il codice ora le calcola
in un solo modo e cambia solo il nome scritto; in relazione va usato un nome solo.
