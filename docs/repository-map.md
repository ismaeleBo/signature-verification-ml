# Mappa del repository — dove sta ogni cosa

Aggiornato al 2026-12-04. A che serve: trovare il file giusto senza aprirne dieci, e
sapere **che cosa contiene ogni colonna** dei risultati quando si cita un numero in
relazione.

---

## 1. L'albero, commentato

```
.
├── CLAUDE.md                     regole operative del repository
├── README.md                     installazione, comandi, stato
├── environment.yml               ambiente Conda ricreabile
├── .gitignore                    cosa non va versionato, e perché
│
├── data/                         NON versionato, tranne gli split
│   ├── raw/cedar/                il dataset scaricato ed estratto
│   ├── processed/                array preprocessati e feature
│   └── splits/split_seed42.json  VERSIONATO: l'artefatto di riproducibilità
│
├── docs/
│   ├── project-context.md      punto d'ingresso: formulazione, decisioni, stato
│   ├── glossary.md              tutti i termini e gli acronimi
│   ├── repository-map.md   questo file
│   ├── code-architecture.md  struttura di src/, scelte nel codice, registro del refactoring
│   ├── implementation-plan.md  le dieci fasi, cosa resta da fare
│   ├── finetuned-resnet-protocol.md  la ResNet fine-tunata: scelte fissate prima di addestrare
│   ├── two-stage-resnet-protocol.md  variante esplorativa: prima la sola testa, poi il fine-tuning con learning rate più bassi
│   ├── phase6-test-protocol.md  apertura del test: modelli, soglie, confronti ed esperimenti, fissati prima
│   ├── analysis-and-proposal.md     perché il progetto è impostato così
│   └── report-template.md        il template fornito dal corso
│
├── media/                        figure per la relazione
├── notebooks/                    verifiche eseguite, con output salvato
├── results/                      documenti di fase + tabelle CSV
├── src/                          il codice: data, features, evaluation, models, training,
│                                 pipeline (preparazione dei dati), experiments (risultati)
└── tests/                        controlli di protocollo, non di numeri
```

---

## 2. Il codice: cosa fa, cosa scrive, dove è commentato

`src/` è diviso per responsabilità: codice riutilizzabile in cinque pacchetti, script
in `src/pipeline/` (preparano i dati) e `src/experiments/` (producono i risultati).
Struttura, scelte e corrispondenza con i nomi usati prima del refactoring (2026-12-09) e
della traduzione in inglese di file e CSV (2026-12-10) sono in
[`code-architecture.md`](code-architecture.md). Le docstring sono brevi:
le motivazioni stanno nei documenti.

### Codice riutilizzabile

| Pacchetto | Moduli | Che cosa contiene |
|---|---|---|
| [`src/data/`](../src/data) | `preprocessing`, `manifest`, `splits`, `pairs`, `pair_data`, `masks` | catena per-immagine; split per firmatario con le sue asserzioni; coppie e decisioni con le asserzioni del protocollo (`verify`) e lo split sbagliato per E1 (`leaky_pairs`); `PairData`, coppie e decisioni come array; cache delle maschere centrate |
| [`src/features/`](../src/features) | `alignment`, `handcrafted`, `pair_features`, `resnet` | centraggio sul centroide; feature nei due blocchi, cache, PCA di HOG; vettore di coppia e somiglianze dirette; embedding della ResNet congelata |
| [`src/evaluation/`](../src/evaluation) | `metrics`, `bootstrap`, `run_files`, `plots` | punteggi per decisione, **le condizioni di valutazione in un solo punto** (`condition_masks`), soglie, FAR/FRR/EER, AUC; bootstrap appaiato per firmatario; lettura e controllo dei file di una corsa siamese (epoca scelta, metriche ricalcolate dai punteggi, stesse decisioni); figure |
| [`src/models/`](../src/models) | `classic`, `siamese` | SVM, Random Forest, fold per firmatario, grid search; reti siamesi (CNN da zero e ResNet-18 fine-tunata) e checkpoint, anche quelli salvati prima del refactoring |
| [`src/training/`](../src/training) | `siamese` | dispositivo, seed, augmentation, epoche, arresto anticipato, controlli preliminari |
| [`src/`](../src) | `config`, `tables`, `environment`, `legacy` | percorsi e seed; lettura e scrittura dei CSV; macchina, versioni, commit e impronta degli ingressi di un run; i nomi in uso prima della traduzione in inglese, per leggere file e cache vecchi |

### Script

Si eseguono con `conda run -n signature-verification python -m src.<pacchetto>.<nome>`.

| Script | Fase | Cosa fa | Cosa scrive | Documento |
|---|---|---|---|---|
| [`src/pipeline/preprocess.py`](../src/pipeline/preprocess.py) | 1 | la catena per-immagine: grigio, Otsu, pulizia, ritaglio, resize 128×256, normalizzazione | `data/processed/images_{gray,bin,skel}.npy`, `manifest.csv` | [`phase1-preprocessing.md`](../results/phase1-preprocessing.md) |
| [`src/pipeline/make_split.py`](../src/pipeline/make_split.py) | 1 | divide i 55 firmatari in 33/11/11 e sceglie i 5 riferimenti, con le asserzioni del protocollo | `data/splits/split_seed42.json` | idem |
| [`src/pipeline/count_pairs.py`](../src/pipeline/count_pairs.py) | 2 | genera le coppie **dentro** ciascun insieme ed esegue le asserzioni | `results/pair-counts.csv` | [`02-pairs.ipynb`](../notebooks/02-pairs.ipynb) |
| [`src/pipeline/build_features.py`](../src/pipeline/build_features.py) | 4 | le feature per singola firma nei due blocchi | `data/processed/features.npz` | [`phase4-svm.md`](../results/phase4-svm.md) |
| [`src/pipeline/extract_resnet.py`](../src/pipeline/extract_resnet.py) | 4 (proposta 1) | l'embedding di una ResNet-18 **congelata**, pre-addestrata su ImageNet, in quattro varianti di ingresso | `data/processed/resnet.npz` (non versionato) | [`frozen-resnet.md`](../results/frozen-resnet.md) |
| [`src/pipeline/translate_legacy_results.py`](../src/pipeline/translate_legacy_results.py) | — | conversione **una tantum** dei file scritti prima del 2026-12-10: rinomina i file, traduce intestazioni e valori dei CSV (i numeri restano quelli), rinomina modelli e cache locali. Già eseguita sui file versionati; serve su una macchina con modelli e cache locali dal nome vecchio | i file in `results/`, `results/models/`, `data/processed/` | [`code-architecture.md`](code-architecture.md) §6 |
| [`src/experiments/acquisition_artifact.py`](../src/experiments/acquisition_artifact.py) | 1 (esp. E6) | misura l'artefatto di acquisizione con feature cieche alla forma, e lo scompone per sottoinsieme di feature sulle originali | `results/acquisition-artifact.csv`, `results/acquisition-artifact-subsets.csv` | [`phase1-preprocessing.md`](../results/phase1-preprocessing.md) |
| [`src/experiments/preprocessing_figures.py`](../src/experiments/preprocessing_figures.py) | 1 | le tre figure del preprocessing | `media/preprocessing-before-after.png`, `artifact-histograms.png`, `original-sizes.png` | idem |
| [`src/experiments/threshold_baselines.py`](../src/experiments/threshold_baselines.py) | 3 | le 15 combinazioni distanza × variante × aggregazione, soglia da validation, **su test** | `results/phase3-baseline.csv`, `media/phase3-far-frr.png` | [`phase3-baseline.md`](../results/phase3-baseline.md) |
| [`src/experiments/shape_diagnostics.py`](../src/experiments/shape_diagnostics.py) | 3 (studio) | i tre esperimenti su forma, spessore e densità | `results/phase3-shape-diagnostics.csv` | [`phase3-shape-diagnostics.md`](../results/phase3-shape-diagnostics.md) |
| [`src/experiments/classic_models.py`](../src/experiments/classic_models.py) | 4 | grid search in GroupKFold sui firmatari, 3 SVM + 3 Random Forest (entrambi i blocchi; solo forma, aggiunta il 2026-12-17; senza le due colonne di pressione, aggiunta il 2026-12-18; le ultime due solo con HOG compresso), ablation, importanze, bootstrap, confronto controllato fra protocolli di CV. `--hog full` riproduce il primo tentativo con HOG non compresso | i sei CSV `phase4-*`, `media/phase4-importances.png`, modelli in `results/models/` (non versionati) | [`phase4-svm.md`](../results/phase4-svm.md) |
| [`src/experiments/cv_protocol_composition.py`](../src/experiments/cv_protocol_composition.py) | 4 (correzione) | numerosità e composizione dei fold nei due protocolli di CV; non addestra niente | `results/phase4-protocol-composition.csv` | [`consolidated-results.md`](../results/consolidated-results.md) §7 |
| [`src/experiments/hog_orientations.py`](../src/experiments/hog_orientations.py) | 4 (verifica) | orientazioni di HOG che ricevono voti sulle maschere binarie, causa, e rimedio sul solo descrittore | `results/hog-orientations.csv`, `results/hog-blur.csv` | [`hog-orientations.md`](../results/hog-orientations.md) |
| [`src/experiments/hog_ablations.py`](../src/experiments/hog_ablations.py) | 4 (verifica) | due confronti appaiati su validation: HOG fine con e senza sfocatura, coseno contro differenze assolute sullo stesso HOG compresso | `results/hog-ablations-validation.csv` | idem |
| [`src/experiments/resnet_comparison.py`](../src/experiments/resnet_comparison.py) | 4 (proposta 1) | HOG contro ResNet congelata **a parità di tutto il resto**, su quattro livelli; `--level4-only` riesegue solo il quarto | `results/frozen-resnet.csv`, `frozen-resnet-bootstrap.csv`, `resnet-label-prediction.csv` | [`frozen-resnet.md`](../results/frozen-resnet.md) |
| [`src/experiments/siamese_cnn.py`](../src/experiments/siamese_cnn.py) | 5 | `--checks`: pilota, overfitting di un batch, simmetria. Senza opzioni: sceglie l'epoca su 7 firmatari di training, riaddestra su tutti i 33, valuta su validation con bootstrap contro la Fase 4. `--attempt 1` è la rete senza BatchNorm; `--eval-batch` cambia le coppie per passaggio in valutazione, e con esse i punteggi per arrotondamento; `--seed` cambia il seed di addestramento (`TRAINING_SEEDS` in `src/config.py`: 42, 1042, 2042). `--architecture finetuned-resnet` addestra e valuta la ResNet-18 fine-tunata con la stessa procedura, batch di valutazione 32; i suoi `--checks` aggiungono la parità con la ResNet congelata. `--architecture two-stage-resnet` addestra la stessa rete in due fasi (prima la sola testa, poi il fine-tuning con learning rate più bassi), valuta anche il modello alla fine della prima fase, e i suoi `--checks` verificano che la prima fase non tocchi il ramo. `--redraw-curves PREFIX` ridisegna `media/<PREFIX>curves.png` da `results/<PREFIX>curves.csv`, senza addestrare: le figure della CNN ridisegnate così sono identiche byte per byte a quelle pubblicate | sul Mac `results/phase5-{curves,dead-channels,validation,bootstrap,scores,checks,environment}.csv`, `media/phase5-curves.png`, `results/models/siamese_cnn.pt` (non versionato); con `--attempt 1` il prefisso `phase5-attempt1-`; sulla 3070 `phase5-cuda-`; con un seed diverso da 42 `phase5-[cuda-]seed<N>-` e il checkpoint `siamese_cnn[_cuda]_seed<N>.pt`. La ResNet fine-tunata scrive gli stessi file, senza i canali spenti, con il prefisso `finetuned-resnet-[cuda-][seed<N>-]` e il checkpoint `finetuned_resnet[_cuda][_seed<N>].pt`; quella in due fasi con `two-stage-resnet-[cuda-][seed<N>-]` e `two_stage_resnet[_cuda][_seed<N>].pt` | [`phase5-cnn.md`](../results/phase5-cnn.md) |
| [`src/experiments/eval_batch.py`](../src/experiments/eval_batch.py) | 5 (verifica) | le reti finali valutate con due batch di valutazione (32 e 128; `--batches 16 32` sulla 3070): logit, loss della rete finale sulle coppie di selezione, EER e AUC; controlla i metadati dei checkpoint e che il batch dei file pubblicati ridia le metriche pubblicate; non dice se il batch potesse cambiare l'epoca scelta; non addestra | `results/phase5-eval-batch.csv` (`phase5-cuda-eval-batch.csv` sulla 3070) | [`platform-comparison.md`](../results/platform-comparison.md) |
| [`src/experiments/platform_comparison.py`](../src/experiments/platform_comparison.py) | 5 | la stessa rete su Mac e 3070: controlli, epoca scelta, canali spenti, EER e bootstrap appaiato sulle stesse 737 decisioni; con tre seed per macchina, quanto si sposta l'EER cambiando solo il seed o solo la macchina, e quanto distano i punteggi (differenza massima e correlazione di Spearman); controlla le metriche contro i punteggi e si ferma se mancano file dei seed (`--skip-seeds` per il solo confronto con il seed 42); non addestra | `results/platform-comparison.csv`, `results/phase5-seeds.csv`, `results/phase5-seed-spread.csv`, `results/phase5-seed-score-agreement.csv` | [`platform-comparison.md`](../results/platform-comparison.md) |
| [`src/experiments/finetuned_resnet_seeds.py`](../src/experiments/finetuned_resnet_seeds.py) | 5 | la ResNet fine-tunata sui seed di `TRAINING_SEEDS`: EER per seed; per una macchina con tutti i seed, media, deviazione standard e in quanti seed sta sotto, alla pari o sopra il coseno; in quanti seed ciascun esito del bootstrap. Controlla le metriche contro i punteggi, le decisioni contro quelle della CNN e la durata dell'addestramento finale contro le epoche scelte; non addestra. `--architecture two-stage-resnet` fa lo stesso per la variante in due fasi, con la sola testa fra i modelli confrontati con il coseno | `results/finetuned-resnet-seeds.csv`, `results/finetuned-resnet-seed-spread.csv`, `results/finetuned-resnet-seed-bootstrap.csv`; con `--architecture two-stage-resnet` gli stessi con il prefisso `two-stage-resnet-` | [`finetuned-resnet.md`](../results/finetuned-resnet.md) |
| [`src/experiments/test_evaluation.py`](../src/experiments/test_evaluation.py) | 6 | i modelli salvati sul test, una volta. Ogni macchina valuta i suoi: il Mac il coseno di HOG, la ResNet pre-addestrata, i tre modelli classici e la CNN come controllo; la 3070 le reti con i tre seed e la ResNet pre-addestrata. Prima ricalcola su validation i risultati pubblicati di ogni modello e si ferma se uno non torna; `--checks` fa solo questo. Poi soglia da validation, metriche sul test e numero di riferimenti (E4); non apre il test se i file della macchina esistono già. `--compare` legge i file delle due macchine: bootstrap dei confronti, dispersione sui seed, parità della ResNet fra le macchine. Non addestra | `results/phase6-[cuda-]{checks,environment}.csv`; all'apertura `phase6-[cuda-]{scores,test,references,references-bootstrap}.csv`; con `--compare` `phase6-{comparisons,seed-summary,resnet-parity}.csv` | [`phase6-test.md`](../results/phase6-test.md) |

### I controlli automatici

Si eseguono con `conda run -n signature-verification python -m unittest discover -s tests`.
Girano sulla CPU e non richiedono le immagini di CEDAR.

| File | Che cosa garantisce |
|---|---|
| [`tests/test_cv_protocol.py`](../tests/test_cv_protocol.py) | che la PCA di HOG sia stimata **dentro** il fold: perturba le firme escluse e verifica che la rappresentazione delle coppie di addestramento non si muova; che le condizioni di valutazione siano quelle dichiarate |
| [`tests/test_hog_and_resnet.py`](../tests/test_hog_and_resnet.py) | che il conteggio degli angoli di HOG usi tutto il campione, che il filtro delle colonne costanti del livello 4 sia stimato dentro il fold, e che le righe HOG del confronto col ResNet coincidano con la Fase 4 |
| [`tests/test_siamese.py`](../tests/test_siamese.py) | che la rete siamese sia simmetrica e abbia un solo ramo, che la ResNet fine-tunata abbia i parametri congelati e addestrati del protocollo, sia simmetrica, non cambi gli strati congelati addestrando, dia ad Adam i due learning rate e salvi e ricarichi il checkpoint, che la media globale dia gli stessi bit del pooling che sostituisce, che i checkpoint con i vecchi nomi si carichino, che la data augmentation lasci la maschera binaria e dipenda solo dal seed, che i firmatari usati per scegliere l'epoca siano di training e non producano coppie fuori dal loro gruppo, i prefissi dei file per piattaforma e seed, e che il confronto fra piattaforme rifiuti decisioni non allineate, metriche diverse da quelle dei punteggi e addestramenti mancanti o duplicati, e calcoli bene medie e differenze fra seed e macchine e la correlazione di rango con i pari merito |

Verificano il **protocollo**, non i numeri: un test che fissasse un EER si romperebbe a
ogni cambio di libreria senza dire niente di utile.

Moduli previsti e non ancora scritti: la demo della Fase 8.

### Notebook

Tutti e tre rieseguiti senza errori il 2026-12-10, con il codice tradotto in inglese:
le asserzioni interne (modelli salvati e checkpoint che riproducono i CSV) passano.

| Notebook | Contenuto |
|---|---|
| [`notebooks/02-pairs.ipynb`](../notebooks/02-pairs.ipynb) | verifica della generazione delle coppie: conteggi contro le formule, asserzioni, una verifica indipendente calcolata dal manifest invece che dallo split |
| [`notebooks/03-features-svm.ipynb`](../notebooks/03-features-svm.ipynb) | 24 celle eseguite senza errori: simmetria della rappresentazione, assenza di colonne che codificano il firmatario, correttezza dei fold, confronto HOG pieno contro PCA, grid search, risultati, bootstrap, verifica che i modelli salvati riproducano i CSV |
| [`notebooks/04-cnn.ipynb`](../notebooks/04-cnn.ipynb) | eseguito senza errori: l'ingresso con la data augmentation, i tre controlli del piano in celle permanenti (pilota ripetuto due volte, overfitting di un batch, simmetria), i canali spenti dei due tentativi, le curve, la verifica che il checkpoint riproduca `phase5-validation.csv`, il bootstrap. Non riaddestra |

---

## 3. I dati (non versionati)

| File | Forma | Contenuto |
|---|---|---|
| `data/raw/cedar/signatures/` | 2.640 PNG | il dataset originale: `full_org/original_<firmatario>_<n>.png`, `full_forg/forgeries_<firmatario>_<n>.png` |
| `data/processed/images_gray.npy` | (2640, 128, 256) uint8 | grigio normalizzato per-immagine |
| `data/processed/images_bin.npy` | idem | binarizzate con Otsu per-immagine — **la rappresentazione principale** |
| `data/processed/images_skel.npy` | idem | scheletro a 1 px, usato come controllo |
| `data/processed/features.npz` | vedi sotto | le feature di Fase 4, in cache |
| `data/processed/centered_masks.npy` | (2640, 192, 384) uint8 in {0, 1} | le maschere binarie centrate sul centroide, ingresso della CNN; si rigenera da `images_bin.npy` |
| `data/processed/resnet.npz` | 4 × (2640, 512) | gli embedding del ResNet congelato |
| `data/processed/manifest.csv` | 2.640 righe | una riga per immagine |

**Colonne di `manifest.csv`**: `index`, `path`, `signer`, `label`, `orig_w`, `orig_h`,
`otsu` (la soglia trovata), `ink_frac` (frazione di pixel di inchiostro), `crop_w`,
`crop_h` (dimensioni del ritaglio), `n_blobs_kept`, `n_edge_lines` (righe di scansione
rimosse), `warning`.

**Chiavi di `features.npz`**: `shape` (2640 × 706: 58 colonne di geometria più 648 di
HOG grossolano **prima** della PCA), `ink` (2640 × 6: il blocco spessore/pressione),
`hog_fine` (2640 × 9108: HOG fine, usato solo per il coseno di coppia), `shifts` (di
quanto ogni immagine è stata traslata per centrare il centroide), più i nomi delle
colonne.

**Struttura di `split_seed42.json`** (versionato): `seed`, `n_signers`,
`n_references_per_signer`, `signers` (le tre liste di firmatari), `train_images`,
e per validation e test gli indici di riferimenti e query.

---

## 4. Le tabelle dei risultati, colonna per colonna

Tutti i numeri raccolti e commentati in [`../results/consolidated-results.md`](../results/consolidated-results.md).
Qui c'è solo cosa contiene ogni file.

| File | Righe | Contenuto |
|---|---|---|
| [`acquisition-artifact.csv`](../results/acquisition-artifact.csv) | 3 | uno stadio per riga (raw, gray, bin). Colonne: `stage`, `accuracy`, `auc`, `n_features`, `top_features` (le 5 più usate con la loro importanza) |
| [`acquisition-artifact-subsets.csv`](../results/acquisition-artifact-subsets.csv) | 5 | un sottoinsieme di feature per riga, **solo sulle immagini originali**: dice quale statistica porta l'artefatto, non solo quanto è grande. Stesse colonne del file sopra, con `subset` al posto di `stage`. La riga da citare è `pixel mean only` |
| [`pair-counts.csv`](../results/pair-counts.csv) | 2 | val e test. Colonne: `decisions`, `comparisons`, `positive`, `skilled_negative`, `random_negative` |
| [`phase3-baseline.csv`](../results/phase3-baseline.csv) | 15 | **su test**. Una riga per distanza × variante × aggregazione. Per ciascuna delle 4 condizioni (`combined`, `skilled`, `clean`, `density_matched`): `accuracy`, `f1`, `FAR`, `FRR`, `EER`, `AUC`. Più `threshold` |
| [`phase3-shape-diagnostics.csv`](../results/phase3-shape-diagnostics.csv) | 14 | **su validation**, aggregazione per massimo. Una riga per comparatore, raggruppate in tre esperimenti (A: comparatori di forma; B: le stesse misure sullo scheletro; C: spessore e pressione da soli). Colonne `EER_*` e `AUC_*` per condizione. `density_shift` è di quanto peggiora passando alla densità appaiata |
| [`phase4-validation.csv`](../results/phase4-validation.csv) | 18 | **su validation**. Una riga per modello × aggregazione. `AUC_pairs` è la metrica per coppia, le altre per query nelle 4 condizioni. `params` contiene gli iperparametri scelti dalla grid search |
| [`phase4-grid-search.csv`](../results/phase4-grid-search.csv) | 57 | tutte le combinazioni provate. Colonne: `model`, `params`, `AUC_cv_mean`, `AUC_cv_sd`, `rank`, `fit_time_s`. La CV è **sui firmatari di training** |
| [`phase4-bootstrap.csv`](../results/phase4-bootstrap.csv) | 48 | una riga per modello × aggregazione × condizione. `diff_vs_baseline` è negativa se il modello è migliore; `diff_ci95` è l'intervallo al 95%; `share_not_better` è la frazione delle 2000 repliche in cui il modello **non** è migliore del pavimento |
| [`phase4-ablation.csv`](../results/phase4-ablation.csv) | 10 | sottoinsiemi del blocco forma, stesse colonne di `phase4-validation.csv` |
| [`phase4-importances.csv`](../results/phase4-importances.csv) | 8 | per modello e gruppo di colonne: `n_columns`, `AUC_drop`, `AUC_drop_sd`. Si permuta il **gruppo intero**, non una colonna alla volta |
| [`phase4-controlled-cv.csv`](../results/phase4-controlled-cv.csv) | 10 | una riga per protocollo × fold. AUC combinata, sulle abili e sulle casuali; `n_train` e i conteggi `train_*` / `val_*` per tipo di coppia, pareggiati per costruzione; `shared_images` è la sovrapposizione fra addestramento e valutazione, 0 per i fold per firmatario. La differenza appaiata fra le due righe di ogni fold è la stima del leakage |
| [`frozen-resnet.csv`](../results/frozen-resnet.csv) | 22 | il confronto fra descrittori. `level` distingue `no learning` (solo il coseno, nessun apprendimento) da `trained`; `descriptor` è `hog (phase 4)` o `resnet <variante>`. Le righe `hog (phase 4)` sono il **controllo di parità**: devono coincidere con `phase4-validation.csv` |
| [`hog-orientations.csv`](../results/hog-orientations.csv) | 9 | una riga per orientazione di HOG. `pixel_share` conta i pixel e `magnitude_share` pesa i gradienti per la loro norma; `constant_share_coarse_hog` e `constant_share_fine_hog` sono le frazioni di posizioni sempre nulle; `never_populated` vale `yes` per le cinque classi vuote |
| [`hog-blur.csv`](../results/hog-blur.csv) | 4 | una riga per valore di σ della sfocatura (0 = Fase 4). Orientazioni vive, angoli al millesimo di grado, quote di pixel e magnitudine nelle 4 classi di Fase 4, colonne vive del HOG grossolano. Su 300 maschere, seed 42 |
| [`hog-ablations-validation.csv`](../results/hog-ablations-validation.csv) | 8 | Due ablation su validation: sfocatura a σ=0,5 e confronto fra funzioni di coppia sullo stesso HOG. EER e differenze con IC appaiati per firmatario |
| [`resnet-label-prediction.csv`](../results/resnet-label-prediction.csv) | 19 | una riga per descrittore × riduzione (`none`, `PCA 32`, `PCA 6`). Accuratezza e AUC nel predire autentica/falsificata da **una** firma, Random Forest in GroupKFold, caso 0,500; `used_dims_min` e `used_dims_max` nei cinque fold, `signers` (44: training e validation, test escluso), `images`. **Non è una misura dell'artefatto per i descrittori di forma**: in CEDAR non separa lo scanner dai tratti della falsificazione. L'unico confronto pulito è binaria contro grigio a parità di descrittore e dimensioni |
| [`frozen-resnet-bootstrap.csv`](../results/frozen-resnet-bootstrap.csv) | 64 | bootstrap appaiato ResNet contro HOG a parità di livello, classificatore e aggregazione. `level` è `no learning` o `trained`; `diff_vs_hog` è negativa se il ResNet è migliore; `outcome` vale `resnet better`, `hog better` o `not significant` |
| [`phase4-protocol-composition.csv`](../results/phase4-protocol-composition.csv) | 10 | una riga per protocollo × fold. Numerosità di addestramento e valutazione, quota di positive e quota di negative casuali fra le negative in ciascuna delle due parti. Spiega che cosa i due protocolli muovono oltre al leakage |
| `phase4-full-hog-*.csv` | — | gli stessi quattro file per il primo tentativo con HOG non compresso. Si rigenerano con `--hog full` |
| [`phase5-curves.csv`](../results/phase5-curves.csv) | una per epoca | le curve dei due addestramenti della CNN. `run` vale `A selection` (26 firmatari, `loss_selection` e `auc_selection` sui 7 tenuti fuori, che decidono l'epoca) o `B final` (33 firmatari; `loss_validation`, `EER_validation_max` ed `EER_clean_max` registrati **solo per la curva**, non scelgono niente); `seconds` per epoca |
| [`phase5-validation.csv`](../results/phase5-validation.csv) | 4 | **su validation**, stesse colonne di `phase4-validation.csv`. La CNN con aggregazione media e massimo, e il controllo: la stessa rete prima dell'addestramento, usata come coseno fra gli embedding del ramo |
| [`phase5-bootstrap.csv`](../results/phase5-bootstrap.csv) | 16 | bootstrap appaiato sugli 11 firmatari di validation: CNN (media o massimo) contro la Random Forest della Fase 4 e contro la soglia sul coseno di HOG, nelle 4 condizioni. `diff` è CNN meno riferimento, negativa se la CNN è migliore; `outcome` vale `cnn better`, `cnn worse` o `not significant` |
| [`phase5-dead-channels.csv`](../results/phase5-dead-channels.csv) | 6 | per rete (`initial`, `trained`) e strato: `channels`, `never_active` (canali che dopo la ReLU escono zero su ogni posizione di ogni immagine), `images` (le 1.584 di training). È la misura che ha motivato la BatchNorm |
| [`phase5-scores.csv`](../results/phase5-scores.csv) | 737 | una riga per decisione di validation: `query`, `claimed_signer`, `kind`, `label`, `ink_gap`, e i punteggi `cnn_mean`, `cnn_max`, `initial_mean`, `initial_max` a precisione piena. Servono al bootstrap appaiato fra piattaforme |
| [`phase5-checks.csv`](../results/phase5-checks.csv) | 11 | i tre controlli del piano: loss del pilota nelle due esecuzioni e la loro differenza, secondi per epoca, overfitting di un batch, simmetria. Scritto da `--checks` |
| [`phase5-environment.csv`](../results/phase5-environment.csv) | 12 | su che cosa ha girato: piattaforma, GPU, sistema, versioni di Python, torch, CUDA, cuDNN, NumPy e scikit-learn, batch di valutazione, commit del codice (`+modified` se il codice non era committato); nei file scritti dal codice attuale anche l'impronta degli ingressi e, negli addestramenti successivi al 2026-12-18, il seed (`training_seed`) |
| `phase5-attempt1-*.csv` | — | gli stessi file per il primo tentativo, la rete del piano senza normalizzazione. Si rigenerano con `python -m src.experiments.siamese_cnn --attempt 1` |
| `phase5-cuda-*.csv`, `phase5-cuda-attempt1-*.csv` | — | gli stessi file prodotti sulla RTX 3070, con lo stesso codice |
| `phase5-seed<N>-*.csv`, `phase5-cuda-seed<N>-*.csv` | — | gli stessi file della rete adottata con i seed di addestramento 1042 e 2042, sul Mac e sulla 3070 (2026-12-18) |
| [`phase5-seeds.csv`](../results/phase5-seeds.csv) | 24 | una riga per macchina × seed × modello × aggregazione: epoca scelta, EER nelle quattro condizioni, AUC combinata. Modelli: la CNN e la stessa rete con pesi casuali. Scritto da `src.experiments.platform_comparison` |
| [`phase5-seed-spread.csv`](../results/phase5-seed-spread.csv) | 16 | per modello × aggregazione × condizione: media e deviazione standard campionaria sui tre seed per macchina (`mean_mac`, `sd_mac`, `mean_3070`, `sd_3070`), minimo e massimo sui sei addestramenti, la differenza assoluta media fra due addestramenti che differiscono solo per il seed (`abs_diff_between_seeds`) o solo per la macchina (`abs_diff_between_machines`), e la differenza con segno 3070 meno Mac mediata sui seed (`mean_diff_3070_minus_mac`) con il numero di seed in cui vince ciascuna macchina (`seeds_3070_lower`, `seeds_mac_lower`) |
| [`phase5-seed-score-agreement.csv`](../results/phase5-seed-score-agreement.csv) | 12 | per seed × colonna di punteggio: se i punteggi delle 737 decisioni sono identici sulle due macchine, la differenza massima e la correlazione di rango |
| [`phase5-eval-batch.csv`](../results/phase5-eval-batch.csv) | 6 | per seed × coppie (validation, selezione), sul Mac: se i logit delle reti finali con batch di valutazione 32 e 128 sono identici, la differenza massima, la differenza della loss della rete finale sulle coppie di selezione, la differenza massima di EER e AUC alla precisione pubblicata, il batch dei file pubblicati e se ridà le metriche pubblicate. Scritto da `src.experiments.eval_batch` |
| [`phase5-cuda-eval-batch.csv`](../results/phase5-cuda-eval-batch.csv) | 6 | le stesse colonne sulla 3070, con batch 16 e 32. Eseguito dal collega il 2026-12-21 e trascritto dal suo output, nello stesso formato che scrive `src.experiments.eval_batch` |
| [`platform-comparison.csv`](../results/platform-comparison.csv) | 32 | una riga per tentativo × punteggio × condizione: EER sul Mac e sulla 3070, differenza 3070 meno Mac con IC appaiato sui firmatari, `outcome`, `identical_scores`, `max_score_difference`, `rank_correlation` fra le due macchine, epoca scelta sulle due. Scritto da `src.experiments.platform_comparison`; documento [`platform-comparison.md`](../results/platform-comparison.md) |
| [`finetuned-resnet-checks.csv`](../results/finetuned-resnet-checks.csv) | 12 | i controlli della ResNet fine-tunata sul Mac: quelli della CNN più la parità con la ResNet congelata (differenza massima di EER o AUC con `frozen-resnet.csv`, differenza massima degli embedding con `resnet.npz`). Su CUDA (`finetuned-resnet-cuda-checks.csv`) anche la parità con il TF32 disattivato nelle convoluzioni. Scritto da `siamese_cnn --architecture finetuned-resnet --checks`; documento [`finetuned-resnet.md`](../results/finetuned-resnet.md) |
| [`finetuned-resnet-environment.csv`](../results/finetuned-resnet-environment.csv) | 18 | come `phase5-environment.csv`, più l'impronta dei pesi di ImageNet (`sha256_resnet_weights`) e, su CUDA, se convoluzioni e prodotti fra matrici possono usare il TF32 (`cudnn_allow_tf32`, `matmul_allow_tf32`; la seconda riga c'è nei file scritti dal 2026-12-21, che ne hanno 19) |
| [`finetuned-resnet-seeds.csv`](../results/finetuned-resnet-seeds.csv) | 12 | una riga per macchina × seed × modello × aggregazione: epoca scelta, EER nelle quattro condizioni, AUC combinata. Modelli: la ResNet fine-tunata e la stessa rete prima del fine-tuning, con il coseno. Scritto da `src.experiments.finetuned_resnet_seeds`; documento [`finetuned-resnet.md`](../results/finetuned-resnet.md) |
| [`finetuned-resnet-seed-spread.csv`](../results/finetuned-resnet-seed-spread.csv) | 16 | per macchina con tutti i seed × modello × aggregazione × condizione: media, deviazione standard (con `ddof=1`), minimo e massimo dell'EER; per la rete fine-tunata, in quanti seed sta sotto, alla pari o sopra il coseno con la stessa aggregazione |
| [`finetuned-resnet-seed-bootstrap.csv`](../results/finetuned-resnet-seed-bootstrap.csv) | 16 | per macchina × aggregazione × riferimento × condizione: in quanti seed il bootstrap dà `resnet worse`, `not significant`, `resnet better` |
| [`two-stage-resnet-cuda-checks.csv`](../results/two-stage-resnet-cuda-checks.csv) | 20 | i controlli della variante in due fasi sulla 3070: quelli della v1, con il pilota diviso fra le due fasi, più la verifica che un'epoca della prima fase lasci identico il ramo (tensori cambiati, differenza massima di pesi ed embedding) e cambi la testa. Scritto da `siamese_cnn --architecture two-stage-resnet --checks` |
| [`two-stage-resnet-seeds.csv`](../results/two-stage-resnet-seeds.csv) | 18 | come `finetuned-resnet-seeds.csv`, per la variante in due fasi: al posto dell'epoca scelta, `head_epochs` e `finetune_epochs`; modelli: il finale, la sola testa e la rete prima dell'addestramento con il coseno. Scritto da `finetuned_resnet_seeds --architecture two-stage-resnet`; documento [`finetuned-resnet.md`](../results/finetuned-resnet.md), sezione *Variante in due fasi* |
| [`two-stage-resnet-seed-spread.csv`](../results/two-stage-resnet-seed-spread.csv) | 24 | come `finetuned-resnet-seed-spread.csv`, per la variante; il confronto con il coseno c'è per il modello finale e per la sola testa |
| [`two-stage-resnet-seed-bootstrap.csv`](../results/two-stage-resnet-seed-bootstrap.csv) | 16 | come `finetuned-resnet-seed-bootstrap.csv`, per il modello finale della variante |
| [`phase6-checks.csv`](../results/phase6-checks.csv) | 8 | prima dell'apertura del test, per ogni modello del Mac: se ricalcolato su validation riproduce i risultati pubblicati (metriche mai diverse; per le reti anche la differenza massima dei punteggi), con il file di riferimento e il batch di valutazione. Sulla 3070 `phase6-cuda-checks.csv`, 13 righe. Scritto da `test_evaluation --checks` e prima di ogni apertura; documento [`phase6-test.md`](../results/phase6-test.md) |
| [`phase6-environment.csv`](../results/phase6-environment.csv) | 25 | macchina, versioni, commit e impronte di split, maschere, feature, pesi di ImageNet e di ogni modello salvato; sulla 3070 `phase6-cuda-environment.csv` |

---

## 5. Le figure

| Figura | Cosa mostra | Sezione della relazione |
|---|---|---|
| [`media/preprocessing-before-after.png`](../media/preprocessing-before-after.png) | 12 firme originali e la loro uscita normalizzata | Dataset — preprocessing |
| [`media/artifact-histograms.png`](../media/artifact-histograms.png) | distribuzione delle intensità per classe, prima e dopo: il picco della carta a 240 contro 255 | Dataset — preprocessing |
| [`media/original-sizes.png`](../media/original-sizes.png) | i 1.937 formati originali distinti | Dataset — statistiche |
| [`media/pair-examples.png`](../media/pair-examples.png) | esempi dei tre tipi di coppia | Metodologia |
| [`media/experimental-pipeline.png`](../media/experimental-pipeline.png) | lo schema del protocollo | Metodologia |
| [`media/phase3-far-frr.png`](../media/phase3-far-frr.png) | FAR e FRR al variare della soglia, con la soglia scelta su validation che cade sul punto di EER del test | Esperimenti |
| [`media/phase4-importances.png`](../media/phase4-importances.png) | calo di AUC per gruppo di feature, SVM e Random Forest | Esperimenti |
| `media/phase4-full-hog-importances.png` | la stessa figura per il tentativo con HOG non compresso | Appendici |
| [`media/phase5-curves.png`](../media/phase5-curves.png) | le loss della CNN adottata per epoca: a sinistra la scelta dell'epoca sui 7 firmatari di training tenuti fuori, a destra l'addestramento finale con la loss di validation solo come curva | Metodologia |
| [`media/phase5-attempt1-curves.png`](../media/phase5-attempt1-curves.png) | la stessa figura per il primo tentativo, con la loss di training che si ferma a 0,42 | Metodologia |

Figure ancora da produrre: ROC e matrici di confusione
finali, selezione commentata di errori con l'immagine accanto (Fase 6), screenshot della
demo (Fase 8).

---

## 6. Dalla relazione al materiale già pronto

Il template è in [`report-template.md`](report-template.md). Per ogni sua sezione, che
cosa esiste già e dove.

| Sezione del template | Materiale pronto | Ancora da fare |
|---|---|---|
| **Abstract** | — | si scrive per ultimo, 150–200 parole |
| **Introduzione** | `analysis-and-proposal.md` §1–2; `project-context.md` §1 per la formulazione | testo nuovo, non un taglia-e-cuci |
| **Dataset** — descrizione e fonte | `cedar-inventory.md` per intero, numeri osservati | dichiarare provenienza e assenza di licenza esplicita |
| **Dataset** — acquisizione del gruppo | protocollo nel piano, Fase 7 | **tutta la Fase 7** |
| **Dataset** — preprocessing | `phase1-preprocessing.md`, con le 3 figure | — |
| **Dataset** — statistiche e split | `consolidated-results.md` §9 | — |
| **Metodologia** | `phase4-svm.md` (feature, dichotomy transform, griglie); `phase5-cnn.md` (architettura della CNN, scelta dell'epoca, i due tentativi); `project-context.md` §3 per le decisioni e il loro perché; `glossary.md` per spiegare HOG, EER e il resto | — |
| **Esperimenti** — metriche | `glossary.md`, sezione metriche; mezza pagina su FAR/FRR/EER come chiede il piano | — |
| **Esperimenti** — risultati | `consolidated-results.md` tabelle 1–8 | la tabella finale **su test** (Fase 6) |
| **Esperimenti** — l'esperimento in evidenza | `consolidated-results.md` §7, il leakage misurato | E1 sullo split principale |
| **Esperimenti** — onestà statistica | `consolidated-results.md` §5, il bootstrap | E5 con tre seed |
| **Demo** | — | **tutta la Fase 8** |
| **Conclusioni** | i limiti dichiarati in ogni documento di fase; i debiti aperti in `project-context.md` §6 | — |
| **Appendici** | griglie complete (`phase4-grid-search.csv`), ablation estese, i file `phase4-full-hog-*` | metriche per coppia |
| **Riferimenti** | bibliografia in `analysis-and-proposal.md` | — |

> **Attenzione al conteggio delle parole.** La relazione ha un limite di 5.000–6.000
> parole. `analysis-and-proposal.md` da solo ne ha 6.528, il piano 5.301, i documenti di
> fase circa 6.000 in tutto. **La relazione non è questo materiale accorciato**: è un
> testo nuovo che ne usa le conclusioni. Questi documenti restano nel repository come
> traccia del lavoro, non come consegna.

---

## 7. Ordine di esecuzione

Ogni comando presuppone che i precedenti siano stati eseguiti.

```bash
conda run -n signature-verification python -m src.pipeline.preprocess
```

```bash
conda run -n signature-verification python -m src.pipeline.make_split --seed 42
```

```bash
conda run -n signature-verification python -m src.pipeline.count_pairs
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
conda run -n signature-verification python -m src.experiments.hog_ablations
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
conda run -n signature-verification python -m src.experiments.siamese_cnn --architecture finetuned-resnet --checks
```

```bash
conda run -n signature-verification python -m src.experiments.platform_comparison
```

```bash
conda run -n signature-verification python -m src.experiments.finetuned_resnet_seeds
```

```bash
conda run -n signature-verification python -m src.experiments.finetuned_resnet_seeds --architecture two-stage-resnet
```

```bash
conda run -n signature-verification python -m src.experiments.test_evaluation --checks
```

```bash
conda run -n signature-verification python -m unittest discover -s tests
```

Tempi misurati sul Mac (MPS) il 2026-12-10, con il Mac tenuto sveglio da
`caffeinate`: preprocessing 16 secondi, feature 9, `classic_models` 391 (circa 6 minuti
e mezzo; 575 dal 2026-12-18, con le due Random Forest di controllo), `resnet_comparison` 507, gli altri meno di un minuto. I due comandi della
Fase 5: `--checks` 87-105 secondi, l'addestramento completo 839 secondi con BatchNorm e
967 senza. `classic_models --hog full` richiede 1.833 secondi (circa 30 minuti) e serve
solo a riprodurre il primo tentativo. Se il Mac va in stop i tempi si moltiplicano
(vedi [`code-architecture.md`](code-architecture.md) §6). Tutti i seed sono fissati: i
file si rigenerano identici.
