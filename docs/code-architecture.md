# Architettura del codice

Come è organizzato `src/`, perché il codice fa le scelte che fa, e che cosa è
cambiato con il refactoring del 2026-12-09 e con la traduzione in inglese di
file e CSV del 2026-12-10. Le motivazioni che prima stavano
nelle docstring sono qui: nel codice restano solo comportamento, significato dei
dati e vincoli tecnici. Le convenzioni di scrittura sono in [`../CLAUDE.md`](../CLAUDE.md).

## 1. La struttura

```
src/
├── config.py          percorsi, seed, prefissi dei file e checkpoint delle reti siamesi
├── tables.py          lettura, scrittura e stampa dei CSV
├── environment.py     macchina, versioni, commit e impronta degli ingressi di un run
├── legacy.py          nomi in uso prima della traduzione in inglese (file, colonne, valori, feature)
├── data/              dati: preprocessing, split, coppie, contenitori
│   ├── preprocessing.py   catena per-immagine: grigio, Otsu, pulizia, ritaglio, ridimensionamento
│   ├── manifest.py        manifest e immagini preprocessate
│   ├── splits.py          split per firmatario, riferimenti e query
│   ├── pairs.py           coppie di training, decisioni di verifica, asserzioni del protocollo
│   ├── pair_data.py       PairData ed EvalData: coppie e decisioni come array, per gli esperimenti
│   └── masks.py           cache delle maschere centrate (ingresso della CNN)
├── features/          descrittori
│   ├── alignment.py       centraggio sul centroide su tela 192 x 384
│   ├── handcrafted.py     feature esplicite in due blocchi, cache, PCA di HOG
│   ├── pair_features.py   vettore di coppia |f(left) - f(right)| e somiglianze dirette
│   └── resnet.py          embedding di una ResNet-18 congelata
├── evaluation/        metriche
│   ├── metrics.py         punteggi per decisione, condizioni, soglie, FAR/FRR/EER, AUC
│   ├── bootstrap.py       bootstrap appaiato per firmatario sulla differenza di EER
│   ├── run_files.py       lettura e controllo dei file di una corsa siamese
│   └── plots.py           figure per la relazione
├── models/
│   ├── classic.py         SVM, Random Forest, fold per firmatario, grid search
│   └── siamese.py         reti siamesi (CNN da zero, ResNet-18 fine-tunata), checkpoint
├── training/
│   └── siamese.py         dispositivo, seed, augmentation, epoche, arresto anticipato, controlli
├── pipeline/          script che preparano i dati
│   ├── preprocess.py      images_{gray,bin,skel}.npy e manifest.csv
│   ├── make_split.py      data/splits/split_seed42.json
│   ├── count_pairs.py     asserzioni e conteggi delle coppie
│   ├── build_features.py  data/processed/features.npz
│   ├── extract_resnet.py  data/processed/resnet.npz
│   └── translate_legacy_results.py  conversione una tantum dei file storici in inglese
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
    ├── siamese_cnn.py              rete siamese (Fase 5), ResNet-18 fine-tunata (decisione 20) e in due fasi
    ├── finetuned_resnet_seeds.py   la ResNet-18 fine-tunata, v1 o in due fasi, sui tre seed
    ├── platform_comparison.py      la stessa rete su Mac e RTX 3070 (Fase 5)
    └── test_evaluation.py          i modelli salvati sul test, una volta, e i confronti (Fase 6)
```

Le dipendenze vanno in una sola direzione: `experiments` e `pipeline` usano gli
altri pacchetti, mai il contrario. Un esperimento non importa un altro
esperimento. Fino al 2026-12-10 c'era un'eccezione: `platform_comparison`
importava da `siamese_cnn` il prefisso dei file, e con esso PyTorch, anche se
legge solo CSV. Ora il prefisso è `siamese_prefix` in `config.py` (§9).

## 2. Lingua: che cosa è in inglese e che cosa in italiano

Dal 2026-12-10 sono in inglese il codice (nomi, commenti, docstring, messaggi),
i **nomi di tutti i file** (risultati, figure, documenti, notebook, modelli e
cache locali), le **colonne e i valori dei CSV**, i nomi delle feature e gli
avvisi del preprocessing scritti nel manifest. Restano in italiano il
**contenuto dei documenti** e i **testi delle figure** destinate alla relazione
(titoli, assi, legende); gli identificatori che compaiono nelle figure (nomi di
feature, gruppi, modelli) sono quelli dei CSV.

Il percorso: il refactoring del 2026-12-09 aveva tradotto solo il codice e
lasciato in italiano file e CSV, così da verificarlo confrontando byte per byte
i file rigenerati con quelli storici. Il giorno dopo si è deciso di tradurre
anche questi; la verifica è passata dal confronto con i file storici al
confronto con i file storici *convertiti* (§6).

**Una condizione, un nome.** Prima della traduzione la stessa condizione aveva
nomi diversi a seconda del file: `solo_casuali` nella baseline della Fase 3,
`pulita (pos vs casuali)` nella diagnosi di forma, `negativa_casuale` nelle
colonne AUC del confronto controllato fra protocolli, `pulita` altrove. Ora è
`clean` ovunque. Allo stesso modo `skilled` (prima `solo_abili`, `contaminata
(pos vs abili)`, `negativa_abile`, `abili`), `combined` e `density_matched`.
Nei documenti, in italiano, restano i nomi descrittivi: condizione combinata,
pulita, delle abili, a densità appaiata.

**File scritti prima della traduzione.** I nomi vecchi stanno in una sola
tabella, `src/legacy.py`, usata sia dalla conversione sia dal codice che legge:

- i **checkpoint** con chiavi italiane (`stato`, `epoche`) e moduli italiani
  (`ramo.strati`, `testa`) si caricano con `models.siamese.load_checkpoint`;
- `features.npz` con i nomi italiani delle feature: `load_features` li traduce
  alla lettura;
- `resnet.npz` con le chiavi `bin_nativo`, `gray_nativo`: `load_embeddings` le
  traduce;
- modelli, checkpoint e cache con il nome vecchio (`rf_entrambe.joblib`,
  `cnn_due_rami.pt`, `maschere_centrate.npy`): `legacy.existing` ripiega sul
  nome vecchio se il nuovo non c'è. `python -m src.pipeline.translate_legacy_results`
  li rinomina una volta per tutte.

## 3. Le scelte incorporate nel codice

Per ogni area, il vincolo che il codice rispetta e dove è motivato per esteso.

### Preprocessing (`data/preprocessing.py`)

- **Ogni operazione usa solo la singola immagine.** In CEDAR le autentiche sono
  state scansionate a dicembre 2003 e le falsificate a gennaio 2004: una
  statistica stimata sul dataset trasporterebbe la differenza fra sessioni.
  Soglia di Otsu, carta e inchiostro della normalizzazione sono stimati
  sull'immagine. Vedi [`../results/phase1-preprocessing.md`](../results/phase1-preprocessing.md).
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
- `leaky_pairs` costruisce di proposito lo split sbagliato, per l'esperimento E1, che poi
  non si è fatto (decisione del 2026-12-23); lo usa il notebook 02.
- Le decisioni di validation e di test diventano array con `pair_data.load_eval_data`
  (`EvalData`); quelle di validation sono le stesse di `PairData`, e un test lo controlla.
  `pairs.reference_sweep_decisions` costruisce le decisioni con 10 riferimenti annidati per
  variare il numero di riferimenti: le query sono le stesse per ogni numero.

### Feature esplicite (`features/`)

- **Due blocchi.** Spessore e pressione valgono da soli AUC 0,862 nella
  condizione pulita ([`../results/phase3-shape-diagnostics.md`](../results/phase3-shape-diagnostics.md)):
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
  ([`../results/phase4-svm.md`](../results/phase4-svm.md)).
- **Limite noto**: sulle maschere binarie HOG usa 4 orientazioni su 9
  ([`../results/hog-orientations.md`](../results/hog-orientations.md)).
- La rappresentazione di coppia è **simmetrica** e **non contiene l'identità**
  del firmatario.

### Valutazione (`evaluation/`)

- Un punteggio alto significa "stessa mano"; le distanze si negano. Il
  punteggio di una decisione aggrega i confronti con i riferimenti (media,
  massimo, minimo, mediana).
- **Le condizioni** si calcolano in un solo punto, `metrics.condition_masks`:
  - *combinata* (`combined`): tutte le decisioni;
  - *pulita* (`clean`): positive contro negative casuali, cioè solo firme
    autentiche, tutte della stessa sessione di scansione, dove l'artefatto non può agire;
  - *abili* (`skilled`): positive contro falsificazioni;
  - *densità appaiata* (`density_matched`): il terzo delle decisioni con il
    minor divario di inchiostro fra query e riferimenti.
- La soglia operativa si sceglie solo su validation (`pick_threshold`, minimo di
  (FAR + FRR) / 2). Su validation si riportano solo metriche indipendenti dalla
  soglia (EER, AUC).
- **Bootstrap appaiato** (`bootstrap.py`): si ricampionano i firmatari
  dichiarati, perché le decisioni di uno stesso firmatario condividono i
  riferimenti. Limite in §7.
- **I file di una corsa siamese** (`run_files.py`): l'epoca scelta letta dalla
  curva (per la ResNet in due fasi le epoche delle due fasi, `chosen_stage_epochs`,
  con la stessa regola di `epochs_improving_on`), il controllo che le metriche di
  validation si ricalcolino dai punteggi
  per decisione e quello che due file di punteggi contengano le stesse decisioni.
  Stavano in `platform_comparison`; il 2026-12-22 sono passati qui perché li usa
  anche `finetuned_resnet_seeds`, e un esperimento non ne importa un altro. I
  quattro CSV di `platform_comparison`, rigenerati, sono identici byte per byte.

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
  [`../results/phase5-cnn.md`](../results/phase5-cnn.md).
- **Media globale** al posto di `AdaptiveAvgPool2d(1)`: stesso calcolo, ma il
  gradiente del secondo non è ripetibile su CUDA.
- Le due immagini passano insieme nel ramo: stesso calcolo per i due lati, e
  statistiche di BatchNorm che non dipendono dall'ordine della coppia.
- **L'epoca si sceglie su 7 firmatari di training tenuti fuori**, non su
  validation, per non dare alla rete un vantaggio di selezione rispetto alla
  Random Forest (decisione 16 del contesto).
- 8.000 coppie ricampionate a ogni epoca con seed `seed + epoca`. Augmentation
  solo affine e piccola, con interpolazione *nearest*, così la maschera resta binaria.
- **Ripetibilità**: su CUDA cuDNN deterministico, `use_deterministic_algorithms`
  e `CUBLAS_WORKSPACE_CONFIG`; su MPS due esecuzioni danno gli stessi bit. Il
  batch di valutazione può cambiare i punteggi per arrotondamento: sul Mac, fra 32
  e 128, EER e AUC delle reti finali coincidono alla precisione pubblicata
  (`src.experiments.eval_batch`).
- **Baseline con embedding a pesi casuali**: la stessa rete prima
  dell'addestramento, usata come distanza (coseno fra gli embedding del ramo).
  Vedi §7, punto (d), per che cosa può dire e che cosa no.
- **Il punteggio di una rete** sta in `training.siamese`: `pair_probabilities` (sigmoide del
  logit) e `untrained_cosine` (la rete come il seed la inizializza). Il 2026-12-23 sono
  uscite da `siamese_cnn.evaluate`, perché le usa anche `test_evaluation`, e
  `resnet_weights_path` è passata in `models.siamese`. Verificato sul Mac: le tre CNN
  riproducono con differenza 0,0 i punteggi pubblicati, sia della rete addestrata (nei
  controlli di `test_evaluation`) sia di quella a pesi casuali (con uno script temporaneo,
  non nel repository; sulla 3070 è nei controlli). `evaluation_precision` valuta ogni
  rete con la precisione con cui è stata addestrata e poi la ripristina.

**La ResNet-18 fine-tunata** (dal 2026-12-21) usa la stessa procedura e lo
stesso script, con `--architecture finetuned-resnet`. Le scelte sono quelle del
[protocollo](finetuned-resnet-protocol.md), fissate prima di scrivere il codice.
Nel codice:

- **Una sola classe per la coppia**, `PairNet`: ramo condiviso e testa su
  `|left − right|`. `SiameseNet` (la CNN) e `FinetunedResNet` cambiano solo il
  ramo e la larghezza dell'embedding. La CNN costruisce ramo e testa nello
  stesso ordine di prima, quindi consuma i numeri casuali nello stesso ordine.
- **`ResNetBranch`** ripete la maschera su 3 canali e la normalizza con le
  statistiche di ImageNet *dentro* la rete: l'augmentation lavora ancora sulla
  maschera binaria, e lo sfondo aggiunto dalla trasformazione affine vale carta.
  `avgpool` è sostituito dalla media globale, come nella CNN.
- **Strati congelati**: `conv1`, `bn1` e `layer1` non hanno gradiente e restano in
  modalità di valutazione anche quando la rete è in addestramento (`train` è
  ridefinito), così le loro BatchNorm non aggiornano le statistiche.
- **Due learning rate**: `TrainingSetup.new_optimizer` dà ad Adam un gruppo per
  gli strati pre-addestrati che si addestrano (1·10⁻⁴) e uno per la testa
  (1·10⁻³). Per la CNN resta `Adam(model.parameters())`, come prima.
- **Checkpoint**: quelli della ResNet hanno la chiave `architecture`; quelli
  della CNN no, così restano identici byte per byte a quelli già salvati.
  `load_checkpoint` ricostruisce la ResNet senza scaricare i pesi di ImageNet.
- **Controllo di parità**: con `--checks`, la rete prima del fine-tuning, con il
  coseno fra gli embedding, deve ridare le righe `resnet bin_native` di
  `frozen-resnet.csv`. Sul Mac, se una metrica differisce di più di un'unità
  nell'ultima cifra pubblicata, lo script si ferma.
- I canali spenti si misurano solo per la CNN.
- **Niente TF32**: `configure_precision` disattiva il TF32 nelle convoluzioni di
  cuDNN e nei prodotti fra matrici quando l'architettura è la ResNet. Sulle GPU
  Ampere, come la 3070, PyTorch lo permette per impostazione predefinita, e
  sulla 3070 spostava gli embedding fino a 0,00694; con il TF32 la parità con
  la ResNet congelata non tornava. La CNN mantiene le impostazioni predefinite,
  con cui sono stati prodotti i suoi file. È la prima deviazione dal
  [protocollo](finetuned-resnet-protocol.md).

**La ResNet in due fasi** (dal 2026-12-22), `--architecture two-stage-resnet`, è
la stessa rete addestrata come dice il suo [protocollo](two-stage-resnet-protocol.md):
prima la sola testa, poi il fine-tuning con learning rate dieci volte più bassi.
Nel codice:

- **Una fase è un `ResNetStage`**: i moduli che non imparano e i due learning
  rate. `FINETUNING` è la v1, `HEAD_ONLY` congela tutto il ramo,
  `GENTLE_FINETUNING` divide per dieci i learning rate della v1.
  `TrainingSetup.new_optimizer` congela i moduli della fase
  (`ResNetBranch.freeze`) e poi costruisce Adam; un gruppo senza parametri non
  entra nell'ottimizzatore.
- **`train_model` può continuare da una rete esistente** (`model=`), con un
  ottimizzatore nuovo, e con `best=` l'arresto anticipato deve migliorare una
  loss data: così la seconda fase parte dalla prima all'epoca scelta e deve
  battere la sua loss di selezione, altrimenti dura zero epoche
  (`epochs_improving_on`). Senza i due argomenti fa le stesse operazioni, nello
  stesso ordine, di prima.
- **Seed della seconda fase**: `seed + STAGE_SEED_OFFSET` (500) per coppie,
  augmentation e dropout.
- **Valutazione**: accanto al modello finale e alla rete prima
  dell'addestramento, il modello alla fine della prima fase della corsa
  finale (`head_model`), senza bootstrap. Le colonne dei punteggi sono
  `resnet_*`, `head_*` e `initial_*`.
- **Controlli in più**: il pilota fa un'epoca per fase (`two_stage_pilot`), e
  `head_stage_check` verifica che un'epoca della prima fase lasci identici pesi,
  statistiche delle BatchNorm ed embedding del ramo, e cambi la testa.
- Le curve hanno una figura loro, `plot_two_stage_curves`: la seconda fase è
  disegnata dopo le epoche scelte della prima.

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
| `train.selezione`, `finale`, `valuta`, `riferimenti_fase4` | `training.siamese.select_epoch`, `train_final`; `experiments.siamese_cnn.evaluate`, `reference_model_scores` (fino al 2026-12-10 `phase4_references`) |
| prefisso dei file in `train.py` | `config.siamese_prefix` (fino al 2026-12-10 `experiments.siamese_cnn.file_prefix`) |
| campi `a`, `b`, `signer_a`, `signer_b` delle coppie | `left`, `right`, `left_signer`, `right_signer`; in `PairData` `train_left`, `val_left`, `train_left_signer` e così via (dal 2026-12-10, §9) |
| `train.canali_morti`, `coseno_embedding`, `ambiente`, `impronta` | `training.siamese.dead_channels`, `embedding_cosine`; `environment.environment_rows`, `fingerprint` |
| `resnet_check.con_embedding`, `pavimenti`, `addestrati`, `sessione`, `verifica_riferimento_hog` | `experiments.resnet_comparison.with_embedding`, `cosine_rows`, `trained_rows`, `single_signature_accuracy`, `check_hog_reference` |
| `hog_check.istogramma_angoli` | `experiments.hog_orientations.angle_histogram` |

Dal 2026-12-10 cambiano anche i nomi dei file. Le regole principali sono sotto;
l'elenco completo, file per file, è il dizionario `FILES` in `src/legacy.py`.

| Prima | Dopo |
|---|---|
| `fase3-*`, `fase4-*`, `fase5-*` | `phase3-*`, `phase4-*`, `phase5-*` |
| `fase4-hog-pieno-*` | `phase4-full-hog-*` |
| `fase5-tentativo1-*`, `fase5-cuda-tentativo1-*` | `phase5-attempt1-*`, `phase5-cuda-attempt1-*` |
| `fase5-*{curve,canali-morti,punteggi,controlli,ambiente}.csv` | `phase5-*{curves,dead-channels,scores,checks,environment}.csv` |
| `fase4-importanze.*`, `fase4-cv-controllata.csv`, `fase4-composizione-protocolli.csv` | `phase4-importances.*`, `phase4-controlled-cv.csv`, `phase4-protocol-composition.csv` |
| `fase3-diagnosi-forma.*`, `preprocessing-fase1.md` | `phase3-shape-diagnostics.*`, `phase1-preprocessing.md` |
| `artefatto-acquisizione.csv`, `artefatto-sottoinsiemi.csv`, `conteggi-coppie.csv` | `acquisition-artifact.csv`, `acquisition-artifact-subsets.csv`, `pair-counts.csv` |
| `hog-orientazioni.*`, `hog-sfocatura.csv`, `hog-confronti-validation.csv` | `hog-orientations.*`, `hog-blur.csv`, `hog-ablations-validation.csv` |
| `resnet-congelato*`, `resnet-artefatto.csv` | `frozen-resnet*`, `resnet-label-prediction.csv` |
| `piattaforme-confronto.*`, `risultati-consolidati.md`, `inventario-cedar.md` | `platform-comparison.*`, `consolidated-results.md`, `cedar-inventory.md` |
| `docs/contesto-progetto.md`, `glossario.md`, `mappa-del-repository.md` | `docs/project-context.md`, `glossary.md`, `repository-map.md` |
| `docs/piano-di-implementazione.md`, `analisi-e-proposta.md`, `architettura-del-codice.md` | `docs/implementation-plan.md`, `analysis-and-proposal.md`, `code-architecture.md` |
| `notebooks/02-coppie.ipynb`, `03-feature-svm.ipynb` | `notebooks/02-pairs.ipynb`, `03-features-svm.ipynb` |
| `media/preprocessing-prima-dopo.png`, `artefatto-istogrammi.png`, `dimensioni-originali.png` | `media/preprocessing-before-after.png`, `artifact-histograms.png`, `original-sizes.png` |
| `media/coppie-esempio.png`, `pipeline-sperimentale.png` | `media/pair-examples.png`, `experimental-pipeline.png` |
| modelli `svm_forma`, `svm_spessore_pressione`, `svm_entrambe`, `rf_entrambe` | `svm_shape`, `svm_thickness_pressure`, `svm_both`, `rf_both` |
| checkpoint `cnn_due_rami[_cuda][_tentativo1].pt` | `siamese_cnn[_cuda][_attempt1].pt` |
| cache `maschere_centrate.npy`; chiavi `bin_nativo`, `gray_nativo` di `resnet.npz` | `centered_masks.npy`; `bin_native`, `gray_native` |

Blocchi e gruppi di feature: `forma` → `shape`, `spessore_pressione` →
`thickness_pressure`, `entrambe` → `both`; gruppi `geometria`, `coppia` →
`geometry`, `pair`. Tipi di coppia: `positiva`, `negativa_abile`,
`negativa_casuale` → `positive`, `skilled_negative`, `random_negative`. Esito
di un bootstrap: `non affermabile` → `not significant`. Colonne e valori uno
per uno: `COLUMNS` e `VALUES` in `src/legacy.py`.

## 5. Registro del refactoring (2026-12-09)

I nomi dei file in questa sezione sono quelli in uso il 2026-12-09; la
corrispondenza con i nomi attuali è in §4.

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

## 6. Traduzione in inglese di file e CSV (2026-12-10)

### Che cosa è stato fatto

- `src/legacy.py` raccoglie in un solo punto tutti i nomi vecchi: file
  versionati, modelli e cache locali, colonne, valori, nomi delle feature,
  chiavi di `resnet.npz`.
- `src/pipeline/translate_legacy_results.py` converte una volta i file storici:
  `git mv` dei file versionati, intestazione e celle di testo di ogni CSV in
  `results/` (i numeri si copiano senza toccarli), rinomina dei modelli e delle
  cache locali, chiavi di `resnet.npz`.
- Il codice scrive nomi e valori inglesi; commenti e docstring sono in inglese.
- Nei documenti sono cambiati link, nomi di file e identificatori fra backtick;
  il testo resta in italiano.

### Problemi incontrati

- **L'ordine alfabetico dei nomi decideva due sequenze casuali.** Nel confronto
  controllato fra protocolli di CV (`compare_cv_protocols`) i tipi di coppia si
  scorrevano nell'ordine di `np.unique`, cioè alfabetico: `negativa_abile`,
  `negativa_casuale`, `positiva`. Per ogni tipo si estrae con lo stesso
  generatore un campione di coppie. Con i nomi inglesi l'ordine sarebbe
  diventato `positive`, `random_negative`, `skilled_negative`: estrazioni
  diverse, e numeri diversi in `phase4-controlled-cv.csv`. Lo stesso valeva per
  l'importanza per gruppo (`group_permutation`): i gruppi in ordine alfabetico
  consumano in sequenza le permutazioni dello stesso generatore, e `coppia`,
  `geometria` in inglese diventano `pair`, `geometry`. Trovato rileggendo il
  codice prima di cambiare i nomi. Ora l'ordine è scritto esplicitamente
  (`KIND_ORDER` in `experiments/classic_models.py`, `GROUPS` in
  `features/pair_features.py`) ed è quello storico. La regola che ne viene è in
  `CLAUDE.md`: un risultato non deve dipendere dal nome di un'etichetta.
- **Colonne in ordine alfabetico.** La diagnosi di forma scriveva le colonne in
  ordine alfabetico; tradotte, avrebbero cambiato posizione. Ora l'elenco delle
  colonne è esplicito.
- **Le figure con identificatori cambiano.** Le figure dell'importanza delle
  feature (`phase4-importances.png`, `phase4-full-hog-importances.png`) mostrano
  nomi di gruppi, di feature e di modelli, che ora sono quelli inglesi dei CSV.
  Le altre figure non contengono identificatori.
- **`features.npz` contiene i nomi delle feature**, quindi rigenerato con i nomi
  inglesi ha un'impronta SHA-256 diversa da prima, a parità di array.

### Che cosa è cambiato di proposito

- Nomi di file, colonne e valori (§4); avvisi del preprocessing nel manifest.
- Una condizione ha un solo nome in tutti i CSV (§2).
- `bootstrap.NOT_AFFIRMABLE` è diventato `NOT_SIGNIFICANT`, e la chiave interna
  `p_peggiore` è diventata `p_not_better`.

### Come è stato verificato

Il riferimento non sono più i file storici ma i file storici *convertiti*: per
ogni file versionato, la versione pubblicata prima della traduzione passata per
la stessa tabella di `src/legacy.py`. Riesecuzione completa sul Mac (MPS), dal
preprocessing all'estrazione degli embedding ResNet: 19 passi, tutti terminati
con codice di uscita 0.

- **Identici byte per byte ai file convertiti**: tutti i CSV e le figure
  rigenerati, salvo i casi sotto. Comprendono i conteggi delle coppie, la
  baseline della Fase 3, la diagnosi di forma, i CSV della Fase 4 (compreso il
  confronto controllato fra protocolli e l'importanza per gruppo, dove l'ordine
  ora è fissato esplicitamente), HOG, ResNet, i CSV di validation, bootstrap,
  punteggi e canali morti di entrambi i tentativi della rete siamese, il
  confronto fra piattaforme, e le figure del preprocessing, della Fase 3 e
  delle curve.
- **Array identici** (`numpy.array_equal`): immagini preprocessate, feature
  (con i nomi tradotti uno per uno), embedding ResNet riestratti, maschere
  centrate. Lo split non cambia. Nel manifest cambia solo il testo degli
  avvisi (`1 edge line(s) removed` al posto di `1 linea/e di bordo rimossa/e`).
- **Diversi solo in tempo e ambiente**, e quindi rimessi alla versione
  pubblicata convertita: `fit_time_s` in `phase4-grid-search.csv`, `seconds`
  nelle curve, il tempo del pilota nei controlli, commit e impronte in
  `phase5-environment.csv`. Le impronte registrate dal run confermano che
  maschere centrate e Random Forest sono gli stessi file del 2026-12-09
  (`13884e999b4c74ca`, `e829d528e3a5db8a`); quella di `features.npz` cambia
  perché il file contiene i nomi delle feature.
- **Diverse di proposito**: `phase4-importances.png` e
  `phase4-full-hog-importances.png`, per le etichette inglesi. Confrontate a
  vista con quelle pubblicate: stesse barre, stessi valori, stesso ordine.
- **`classic_models --hog full`**, che non era stato rieseguito nemmeno dopo il
  refactoring: `phase4-full-hog-validation.csv`, `-ablation.csv` e
  `-importances.csv` identici ai convertiti, `-grid-search.csv` diverso solo nei
  tempi (rimesso al pubblicato), la figura diversa solo nelle etichette. Il
  comando ora scrive anche `phase4-full-hog-bootstrap.csv` e
  `phase4-full-hog-controlled-cv.csv`, che il run originale del 27 novembre non
  produceva: non sono stati aggiunti al repository, perché sarebbero risultati
  nuovi e non una verifica.
- I 23 test passano, compresi i 4 nuovi su `src/legacy.py`.

*Osservato sui tempi.* Questa volta il run è stato lanciato con `caffeinate`,
che impedisce al Mac di andare in stop: `classic_models` ha impiegato 391
secondi contro 2.801 il 2026-12-09, `hog_ablations` 15 contro 1.700,
`extract_resnet` 18 contro 5.698. È coerente con l'ipotesi del §5 che i tempi
lunghi di allora, comprese le epoche da 16.000 secondi, venissero dallo stop
del Mac e non dal codice. I tempi di un run sul Mac vanno misurati con il Mac
sveglio.

## 7. Problemi noti, segnalati durante il refactoring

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

*Corretto il 2026-12-17.* Le soglie candidate si calcolano ora in `float64`,
qualunque sia il tipo dei punteggi; per punteggi già `float64` il calcolo è
identico a prima. I tre test di regressione in `tests/test_metrics.py` sono stati
scritti prima della correzione, e con il codice vecchio fallivano tutti e tre:

- tre punteggi `float32` adiacenti e separabili devono dare EER 0: davano 0,25;
- le soglie estreme devono accettare e rifiutare tutto anche in `float32`: la più
  alta coincideva con il punteggio massimo, e lasciava un FRR di 0,5 invece di 1;
- gli stessi punteggi in `float32` e in `float64` devono dare lo stesso EER e la
  stessa soglia: la soglia differiva all'ottava cifra decimale.

*Verificato se cambia qualche numero pubblicato.* Tutti gli esperimenti sono stati
rieseguiti sul Mac con la correzione, compresi `classic_models --hog full` e i due
addestramenti della CNN, registrando il tipo dei punteggi che arrivano alle soglie.
Punteggi `float32` arrivano in sei punti del codice:

- le soglie senza apprendimento in `classic_models`, anche con `--hog full`;
- il bootstrap contro il coseno di HOG, sempre in `classic_models`;
- il riferimento e il bootstrap della CNN in `siamese_cnn`;
- il confronto appaiato di `hog_ablations`, che calcola un suo coseno in `float32`;
- il livello 1 di `resnet_comparison`;
- il bootstrap del coseno, sempre in `resnet_comparison`.

In tutto oltre 300.000 calcoli di soglia (conteggio di una verifica una tantum,
fatta con uno script non incluso nel repository). **Nessun numero pubblicato
cambia**: tutti i CSV e le figure sono identici byte per byte, salvo tempi e
ambiente come in ogni riesecuzione, e modelli e checkpoint sono identici. La
baseline della Fase 3, l'unica misurata sul test, riceve solo punteggi `float64`.
*Osservato, non indagato oltre*: la condizione che fa scattare il bug, due
punteggi a un'unità di arrotondamento con le etichette divise proprio lì, nei
nostri dati non si è presentata, o non ha spostato l'EER alla quarta cifra a cui
lo riportiamo.

**(b) Le cache sono valide solo in base all'esistenza del file.**
`data/processed/features.npz` e `centered_masks.npy` si riusano se esistono,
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
*Osservato* su `phase5-scores.csv`: 149 delle 473 query distinte di validation
compaiono con più di un firmatario dichiarato. Una query autentica di S è una
decisione positiva per S e una negativa casuale per un altro firmatario.
Coinvolge 149 decisioni positive e tutte le 264 negative casuali. Ricampionare
per firmatario dichiarato tiene conto dei riferimenti condivisi, ma la stessa
query può finire in due gruppi diversi, quindi i gruppi non sono del tutto
indipendenti. Riguarda le condizioni che contengono le negative casuali
(combinata, pulita, densità appaiata), non quella delle abili, dove ogni query
compare una volta sola. *Verso ed entità dell'effetto sugli intervalli non sono
stati misurati*: va dichiarato come limite.

## 8. Candidati alla rimozione, da decidere insieme

Niente di questo è stato eliminato. Per ciascuno: chi lo usa e che valore ha per la relazione.

| Elemento | Chi lo usa | Valore per la relazione | Proposta |
|---|---|---|---|
| `classic_models --hog full` e i file `phase4-full-hog-*` (4 CSV, 1 figura, 4 modelli locali) | notebook 03 (confronto delle grid search), [`phase4-svm.md`](../results/phase4-svm.md), risultati consolidati | alto: è il primo tentativo che motiva la PCA di HOG, cioè il percorso | tenere |
| `siamese_cnn --attempt 1` e i file `phase5-attempt1-*` | [`phase5-cnn.md`](../results/phase5-cnn.md), confronto fra piattaforme | alto: è la prova del difetto delle ReLU morte e della correzione | tenere |
| `platform_comparison` e i file `phase5-cuda-*` (16 file) | [`platform-comparison.md`](../results/platform-comparison.md) | medio: mostra la variabilità dovuta alla macchina | tenere |
| `data.pairs.leaky_pairs` | solo il notebook 02 | medio: mostra che lo split sbagliato condivide immagini; l'esperimento E1 della Fase 6 non si fa (2026-12-23) | tenere |
| aggregazioni `min` e `median` | `min` solo dalla baseline della Fase 3; `median` da nessuno | basso; `median` potrebbe servire all'esperimento E4 | tenere `min`; `median` da decidere |
| opzione `--n-pairs` di `pipeline.count_pairs` | nessuno | nullo | eliminabile |
| ramo locale `pr1-new` e remoto `pr1/revisione` | nessuno: residui della pull request #1, già unita | nullo | eliminabili |

Un'incoerenza segnalata qui il 2026-12-09, e risolta dalla traduzione: la
stessa condizione si chiamava `solo_casuali` nella baseline della Fase 3,
`pulita (pos vs casuali)` nella diagnosi di forma e `pulita` dalla Fase 4 in poi.
Ora ha un nome solo, `clean` (§2).

## 9. Revisione del collega e correzioni (2026-12-10)

Dopo l'apertura della pull request un collega ha rivisto il codice. Ha
confrontato in modo indipendente 50 CSV tradotti con quelli del branch `main`,
usando la tabella di `src/legacy.py`, e ha trovato le stesse righe. Ha anche
controllato i link relativi e compilato tutto con `compileall`. Non ha potuto
eseguire i test perché nel suo ambiente mancavano PyTorch e scikit-image. Ha
fatto tre osservazioni; le abbiamo verificate qui e accolte tutte.

### Che cosa ha segnalato e che cosa ha trovato la verifica

1. **Nomi generici.** *Segnalato*: `augment(x)` e `a`/`b` per i due lati della
   coppia, contro la regola di `CLAUDE.md` che cita `x` e `y` fra i nomi da
   evitare. *Verificato*: la regola era violata ben oltre l'esempio. `a`/`b`
   comparivano in circa 170 righe di `src/`, compresi i campi di `Pair` e di
   `PairData` (`train_a`, `val_a`, `train_signer_a`); `X` per le matrici di
   vettori in sei file; `x` e `y` in diversi moduli. *Deciso*: rinominare
   tutto, `X` compreso. Si era valutato di tenere `X` e `forward(self, x)` come
   convenzioni di scikit-learn e PyTorch; si è scelta la regola senza
   eccezioni. Nomi usati:
   - `left`/`right` per i due lati. Sono indici di immagini, non immagini: il
     nome proposto nella revisione, `left_images`, sarebbe stato fuorviante.
   - `train_vectors`/`val_vectors` per le matrici dei vettori di coppia;
     `image_vectors` per le statistiche di una singola immagine.
   - `labels` per le etichette e `n_components` per il numero di componenti
     della PCA.

   In `CLAUDE.md` la regola ora dice anche che cosa può restare di una
   lettera: gli indici e la variabile di un ciclo breve su una collezione dal
   nome chiaro.
2. **Docstring con contesto storico.** *Segnalato*: la docstring di
   `phase4_references`. *Verificato*: lo stesso accadeva in altri quattro
   punti:
   - `resnet_comparison`, nell'intestazione e in `check_hog_reference`;
   - `models/siamese.py`: "used in the first attempt";
   - `features/resnet.py`: "the published embeddings";
   - `hog_ablations`: "configurations fixed before the run".

   *Corretto*: le docstring dicono che cosa fa la funzione e che cosa
   controlla. Il nome del file che la funzione legge resta, perché è
   comportamento (scelta rivista nel secondo giro, sotto).
   `phase4_references` è diventata `reference_model_scores`.
   *Non cambiati, di proposito*: le etichette scritte nei CSV
   (`rf phase 4 (both, max)`, `hog (phase 4)`, la chiave `rf_phase4`
   nell'ambiente) e l'opzione `--attempt`. Cambiarli avrebbe cambiato
   risultati pubblicati o nomi di file.
3. **Un esperimento ne importava un altro.** `platform_comparison` importava
   `file_prefix` da `siamese_cnn` e quindi caricava PyTorch, anche se legge
   solo CSV. Era l'eccezione dichiarata in §1. Ora la funzione si chiama
   `siamese_prefix` e sta in `config.py`. La regola è in `CLAUDE.md`.

### Trovato in più durante la correzione

- **Chiavi del bootstrap ancora in italiano.** `bootstrap_eer_diff` restituiva
  `EER_ic95` e `diff_ic95` ("intervallo di confidenza"). Alla traduzione erano
  sfuggite perché non arrivano nei CSV con quel nome: ogni chiamante le copia
  in una colonna `..._ci95`. Ora sono `EER_ci95` e `diff_ci95`. I parametri
  `scores_a`, `scores_b` sono diventati `scores`, `reference_scores`.
- **Due rimandi sbagliati** in `docs/project-context.md`: i problemi (a) ed (e)
  rimandavano al §6, ma sono nel §7. Lo sfasamento risale a quando la
  traduzione ha aggiunto il §6.

### Seconda passata sui nomi

Dopo la prima riesecuzione completa, con tutti i risultati identici (sotto),
il notebook `02-pairs.ipynb` si è fermato con `NameError: name 'imgs_of' is not
defined`. La prima passata aveva rinominato `imgs_of` in `images_in` nella
cella che la definisce, ma non in quella, più avanti, che la usa; il notebook
non era ancora stato rieseguito. L'errore mostrava che cercare i nomi per
elenchi di casi noti poteva lasciarne indietro altri.

Abbiamo quindi elencato in modo sistematico, con il modulo `ast` di Python,
ogni nome di al massimo tre caratteri assegnato in `src/`, nei test e nelle
celle di codice dei notebook. Erano ancora generici, e sono stati rinominati:

- `c1`, `c2`, `c3` per i canali della rete siamese (`channels_1`, ...);
- `n` usato come conteggio in otto punti (`n_signers`, `n_images`,
  `n_components`, `n_held_out`, `n_distinct_angles`, `n_angles`);
- `got`/`exp` (`enumerated`/`formula`), `agg` (`aggregator`), `nu`
  (`normalized`), `ys`/`xs` (`stroke_rows`/`stroke_columns`), `im` (`opened`),
  e `g`, `m`, `o` fuori da un ciclo breve;
- nei notebook: `ltr`/`lte` (`leaky_train`/`leaky_test`); `g_p`/`g_c`, che non
  dicevano quale griglia fosse quale (`full_grid`/`compressed_grid`); `m, t`
  in un ciclo; `col` e `cols`; `ax` usato per un array di assi, mentre `src/`
  usa `ax` per un asse solo e `axes` per un array;
- la docstring di `score_decisions`, che diceva ancora `pair_score(a, b)`.

*Restano, di proposito*: le abbreviazioni tecniche con un significato preciso
(`eer`, `far`, `frr`, `tp`, `iou`, `pca`, `dx`/`dy`, `cx`/`cy`, `rng`, `fig`,
`ax` per un asse solo) e il campo `n` di `Metrics`, che corrisponde alla
colonna `n` dei CSV.

Anche questa passata ha avuto un errore: il terzo blocco convolutivo di
`SiameseNet` era rimasto con `c2, c3`. Lo hanno trovato subito quattro test
della rete (`NameError`), prima di qualunque riesecuzione.

### Il vincolo: gli stessi numeri

Rinominare può cambiare un risultato in due modi, e li abbiamo controllati
entrambi:

- **L'ordine in cui si consumano i numeri casuali.** `augment` si applica
  ancora prima al lato sinistro e poi al destro. Nel bootstrap l'estrazione dei
  gruppi è stata spostata in una variabile, ma è la stessa chiamata con gli
  stessi argomenti.
- **Le chiavi che finiscono nei CSV.** Non ne è stata rinominata nessuna.
- **Due punti della seconda passata.** In `hold_out_signers` anche l'estrazione
  dei firmatari è stata spostata in una variabile, con la stessa chiamata: i
  firmatari tenuti da parte per scegliere l'epoca sono ancora
  `[8, 27, 33, 40, 48, 52, 55]`, gli stessi salvati nei due checkpoint. In
  `_moments` i sette momenti si leggono da una tupla di ordini, nello stesso
  ordine di prima.

### Come è stato verificato

Il riferimento sono i file pubblicati nel commit `f18e72d`. Due riesecuzioni
complete sul Mac (MPS), con `caffeinate`, dal preprocessing all'estrazione
degli embedding ResNet, compreso `classic_models --hog full`: 20 passi.

**Prima riesecuzione**, dopo la prima passata sui nomi: 20 passi con codice di
uscita 0, 4.746 secondi in tutto (79 minuti).

- **Diversi solo in tempo e ambiente**, e rimessi alla versione pubblicata: 8
  file. Sono `fit_time_s` nelle due griglie della Fase 4, `seconds` nelle
  curve, il tempo del pilota nei controlli e commit e impronte nei due file
  d'ambiente della Fase 5. Nessun'altra colonna e nessuna figura differiscono.
- **Identici** alle copie prese prima della riesecuzione: immagini
  preprocessate, manifest, maschere centrate, `features.npz` e `resnet.npz`
  (array per array), i nove modelli `.joblib` (byte per byte) e i due
  checkpoint della rete siamese (pesi e metadati).
- `phase4-full-hog-bootstrap.csv` e `phase4-full-hog-controlled-cv.csv`, non
  versionati (§6), sono identici a quelli prodotti dalla riesecuzione della
  traduzione.
- Notebook: `03` e `04` rieseguiti senza errori; `02` fermo sul `NameError`
  descritto sopra, da cui la seconda passata.

**Seconda riesecuzione**, sul codice finale, dopo la seconda passata: 20 passi
con codice di uscita 0, 4.620 secondi (77 minuti). Stesso esito della prima:
gli stessi 8 file diversi solo in tempo e ambiente, rimessi alla versione
pubblicata; immagini, manifest, maschere, feature, embedding, modelli e
checkpoint identici; i due CSV non versionati identici.

- **Notebook**: i tre notebook rieseguiti senza errori (8, 14 e 9 celle di
  codice). Le loro asserzioni passano: controllo indipendente dello split,
  modelli salvati e checkpoint che riproducono i CSV di validation.
  `media/pair-examples.png`, che il notebook `02` riscrive, è identica. Le
  uscite di testo coincidono con quelle pubblicate salvo due punti: l'etichetta
  `|f(left) - f(right)|` al posto di `|f_a - f_b|`, voluta, e i secondi per
  epoca del pilota.
- **Test**: i 23 test passano nell'ambiente del progetto, con PyTorch e
  scikit-image, che al collega mancavano.

*Osservato sui tempi, di nuovo.* La prima esecuzione dei notebook dopo la
seconda passata è stata lanciata senza `caffeinate`: un'epoca del pilota nel
notebook `04` ha impiegato 943,9 secondi invece dei soliti 7, con la stessa
loss fino alla quinta cifra. È compatibile con lo stop del Mac già descritto
nel §6. Il notebook `04` è stato rieseguito con `caffeinate`: 122 secondi in
tutto, epoche fra 7,2 e 7,5 secondi contro 7,4–7,7 nella versione pubblicata.

### Secondo giro (2026-12-11)

Il collega ha ricontrollato il commit `7d4aaea`: nomi e import sono a posto.
Ha segnalato ancora sei docstring che nominavano file con la fase nel nome
(`phase5-*`, `phase4-validation.csv`, `phase4-full-hog-*`): in `config.py`
(`siamese_prefix`), in `siamese_cnn.py` (il modulo e `reference_model_scores`),
in `platform_comparison.py`, in `resnet_comparison.py` e nell'esempio d'uso di
`classic_models.py`.

*Verificato*: erano tutti nomi di file che il codice legge o scrive, non
contesto sulle fasi; tenerli era una scelta dichiarata nel punto 2 sopra.
*Deciso*: toglierli comunque dalle docstring, per due ragioni:

- le docstring del modulo `siamese_cnn` e di `platform_comparison` ripetevano
  il formato dei nomi che `siamese_prefix` definisce, e avrebbero potuto
  smettere di coincidere con il codice;
- una docstring descrive il compito; il nome del file sta già nel codice che
  lo usa.

Ora la docstring del modulo `siamese_cnn` rimanda a `siamese_prefix`, e la
regola in `CLAUDE.md` lo dice esplicitamente. *Non cambiati, di proposito*:
`src/legacy.py`, che esiste per convertire i nomi storici, e le etichette
scritte nei CSV, per la ragione del punto 2.

*Verificato senza rieseguire*: la modifica tocca solo docstring. L'albero
sintattico (modulo `ast`) dei cinque file, con le docstring tolte, è identico
a quello di `7d4aaea`; `compileall` e i 23 test passano. Il collega non ha
potuto eseguire i test, perché nel suo ambiente mancano PyTorch e
scikit-image: il loro esito è verificato solo sul Mac.
