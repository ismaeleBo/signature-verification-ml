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
│   ├── contesto-progetto.md      punto d'ingresso: formulazione, decisioni, stato
│   ├── glossario.md              tutti i termini e gli acronimi
│   ├── mappa-del-repository.md   questo file
│   ├── piano-di-implementazione.md  le dieci fasi, cosa resta da fare
│   ├── analisi-e-proposta.md     perché il progetto è impostato così
│   └── report-template.md        il template fornito dal corso
│
├── media/                        figure per la relazione
├── notebooks/                    verifiche eseguite, con output salvato
├── results/                      documenti di fase + tabelle CSV
├── src/                          il codice
└── tests/                        controlli di protocollo, non di numeri
```

---

## 2. Il codice: cosa fa, cosa scrive, dove è commentato

Ogni modulo si esegue con `conda run -n signature-verification python -m src.<nome>`.
**Ogni modulo ha una docstring iniziale che spiega a cosa serve e quali scelte
incorpora**: è la prima cosa da leggere prima di modificarlo.

| Modulo | Fase | Cosa fa | Cosa scrive | Documento |
|---|---|---|---|---|
| [`src/preprocessing.py`](../src/preprocessing.py) | 1 | la catena di 6 operazioni per-immagine: grigio, Otsu, pulizia, ritaglio, resize 128×256, normalizzazione | `data/processed/images_{gray,bin,skel}.npy`, `manifest.csv` | [`preprocessing-fase1.md`](../results/preprocessing-fase1.md) |
| [`src/splits.py`](../src/splits.py) | 1 | divide i 55 firmatari in 33/11/11 e sceglie i 5 riferimenti; contiene le asserzioni del protocollo | `data/splits/split_seed42.json` | idem |
| [`src/artifact_check.py`](../src/artifact_check.py) | 1 (esp. E6) | misura l'artefatto di acquisizione con feature cieche alla forma, e lo scompone per sottoinsieme di feature sulle immagini originali | `results/artefatto-acquisizione.csv`, `results/artefatto-sottoinsiemi.csv` | idem |
| [`src/figures.py`](../src/figures.py) | 1 | le tre figure del preprocessing | `media/preprocessing-prima-dopo.png`, `artefatto-istogrammi.png`, `dimensioni-originali.png` | idem |
| [`src/pairs.py`](../src/pairs.py) | 2 | genera le coppie **dentro** ciascun insieme; `verify()` contiene le asserzioni; `leaky_pairs()` prepara l'esperimento E1 | `results/conteggi-coppie.csv` | [`02-coppie.ipynb`](../notebooks/02-coppie.ipynb) |
| [`src/evaluation.py`](../src/evaluation.py) | 3+ | punteggi, aggregazione, soglia, FAR/FRR/EER/AUC, bootstrap appaiato. **Scritto una volta e riusato da tutte le fasi**, così i modelli si confrontano con metriche identiche | — | tutti |
| [`src/baseline.py`](../src/baseline.py) | 3 | le 15 combinazioni distanza × variante × aggregazione, soglia da validation | `results/fase3-baseline.csv`, `media/fase3-far-frr.png` | [`fase3-baseline.md`](../results/fase3-baseline.md) |
| [`src/shape_check.py`](../src/shape_check.py) | 3 (studio) | i tre esperimenti su forma, spessore e densità | `results/fase3-diagnosi-forma.csv` | [`fase3-diagnosi-forma.md`](../results/fase3-diagnosi-forma.md) |
| [`src/features.py`](../src/features.py) | 4 | le feature per singola firma nei due blocchi, il centraggio sul centroide, la PCA di HOG, le misure di coppia | `data/processed/features.npz` | [`fase4-svm.md`](../results/fase4-svm.md) |
| [`src/models_classic.py`](../src/models_classic.py) | 4 | grid search in GroupKFold sui firmatari, 3 SVM + Random Forest, ablation, importanze, bootstrap | i sei CSV `fase4-*`, `media/fase4-importanze.png`, modelli in `results/models/` (non versionati) | idem |
| [`src/resnet_features.py`](../src/resnet_features.py) | 4 (proposta 1) | estrae l'embedding di un ResNet-18 **congelato**, pre-addestrato su ImageNet, in quattro varianti di ingresso. Non addestra niente | `data/processed/resnet.npz` (non versionato) | [`resnet-congelato.md`](../results/resnet-congelato.md) |
| [`src/resnet_check.py`](../src/resnet_check.py) | 4 (proposta 1) | confronta HOG scritto a mano e ResNet congelato **a parità di tutto il resto**, su quattro livelli: coseno senza apprendimento, SVM e RF sul blocco `entrambe`, bootstrap appaiato su entrambi, e un test "una firma predice l'etichetta?" a parità di dimensioni. Rivisto il 2026-12-05: vedi il documento per il percorso | `results/resnet-congelato.csv`, `results/resnet-congelato-bootstrap.csv`, `results/resnet-artefatto.csv` | [`resnet-congelato.md`](../results/resnet-congelato.md) |
| [`src/hog_check.py`](../src/hog_check.py) | 4 (verifica) | conta le orientazioni di HOG che ricevono voti sulle maschere binarie, ne mostra la causa e prova il rimedio sul solo descrittore. Non riesegue la Fase 4 | `results/hog-orientazioni.csv`, `results/hog-sfocatura.csv` | [`hog-orientazioni.md`](../results/hog-orientazioni.md) |
| [`src/hog_confronti.py`](../src/hog_confronti.py) | 4 (verifica) | due confronti appaiati su validation: HOG fine con e senza sfocatura sul coseno, e coseno contro differenze assolute sullo stesso HOG ridotto a 32 componenti | `results/hog-confronti-validation.csv` | [`hog-orientazioni.md`](../results/hog-orientazioni.md) |
| [`src/dataset.py`](../src/dataset.py) | 5 | le maschere binarie centrate su tela 192×384, le stesse della Fase 4, in cache; restringe lo split a un gruppo di firmatari di training per la scelta dell'epoca | `data/processed/maschere_centrate.npy` (non versionato) | [`fase5-cnn.md`](../results/fase5-cnn.md) |
| [`src/model_cnn.py`](../src/model_cnn.py) | 5 | la rete a due rami del piano: tre blocchi convolutivi a pesi condivisi, `\|f_a − f_b\|`, testa con dropout | — | idem |
| [`src/train.py`](../src/train.py) | 5 | `--controlli`: pilota, overfitting di un batch, simmetria. Senza opzioni: sceglie l'epoca su 7 firmatari di training, riaddestra su tutti i 33, valuta su validation con bootstrap contro la Fase 4. Stesso codice sul Mac e sulla 3070; su CUDA attiva le impostazioni di ripetibilità. `--batch-valutazione` riduce la memoria senza cambiare i risultati | sul Mac `results/fase5-curve.csv`, `fase5-canali-morti.csv`, `fase5-validation.csv`, `fase5-bootstrap.csv`, `fase5-punteggi.csv`, `fase5-controlli.csv`, `fase5-ambiente.csv`, `media/fase5-curve.png`, `results/models/cnn_due_rami.pt` (non versionato); con `--tentativo 1` il prefisso `fase5-tentativo1-`; sulla 3070 `fase5-cuda-` e `fase5-cuda-tentativo1-` | idem |
| [`src/confronto_piattaforme.py`](../src/confronto_piattaforme.py) | 5 | confronta le due strade, Mac e 3070: controlli, epoca scelta, canali spenti, EER e bootstrap appaiato sulle stesse 737 decisioni. Non addestra: legge i file delle due piattaforme | `results/piattaforme-confronto.csv` | [`piattaforme-confronto.md`](../results/piattaforme-confronto.md) |
| [`src/protocol_check.py`](../src/protocol_check.py) | 4 (correzione) | conta numerosità e composizione dei fold nei due protocolli di CV. Non addestra niente: serve a mostrare che il divario di AUC fra i protocolli non è la misura del leakage | `results/fase4-composizione-protocolli.csv` | [`risultati-consolidati.md`](../results/risultati-consolidati.md) §7 |

### I controlli automatici

Si eseguono con `conda run -n signature-verification python -m unittest discover -s tests`.

| File | Che cosa garantisce |
|---|---|
| [`tests/test_protocollo_cv.py`](../tests/test_protocollo_cv.py) | che la PCA di HOG sia stimata **dentro** il fold: perturba le firme escluse e verifica che la rappresentazione delle coppie di addestramento non si muova. Usa dati sintetici, quindi gira senza il dataset |
| [`tests/test_revisione_hog.py`](../tests/test_revisione_hog.py) | che il conteggio degli angoli di HOG usi tutto il campione, che il filtro delle colonne costanti del livello 4 sia stimato dentro il fold, e che le righe HOG del confronto col ResNet coincidano con la Fase 4 |
| [`tests/test_cnn.py`](../tests/test_cnn.py) | che la rete a due rami sia simmetrica e abbia un solo ramo, che la data augmentation lasci la maschera binaria e dipenda solo dal seed, che i firmatari usati per scegliere l'epoca siano di training e non producano coppie fuori dal loro gruppo, che la media globale dia gli stessi bit del pooling che sostituisce, i prefissi dei file per piattaforma, e che il confronto fra piattaforme rifiuti decisioni non allineate. Gira sulla CPU, senza il dataset |

Verificano il **protocollo**, non i numeri: un test che fissasse un EER si romperebbe a
ogni cambio di libreria senza dire niente di utile.

Moduli previsti e non ancora scritti: `src/demo.py` (Fase 8).

### Notebook

| Notebook | Contenuto |
|---|---|
| [`notebooks/02-coppie.ipynb`](../notebooks/02-coppie.ipynb) | verifica della generazione delle coppie: conteggi contro le formule, asserzioni, una verifica indipendente calcolata dal manifest invece che dallo split |
| [`notebooks/03-feature-svm.ipynb`](../notebooks/03-feature-svm.ipynb) | 24 celle eseguite senza errori: simmetria della rappresentazione, assenza di colonne che codificano il firmatario, correttezza dei fold, confronto HOG pieno contro PCA, grid search, risultati, bootstrap, verifica che i modelli salvati riproducano i CSV |
| [`notebooks/04-cnn.ipynb`](../notebooks/04-cnn.ipynb) | eseguito senza errori: l'ingresso con la data augmentation, i tre controlli del piano in celle permanenti (pilota ripetuto due volte, overfitting di un batch, simmetria), i canali spenti dei due tentativi, le curve, la verifica che il checkpoint riproduca `fase5-validation.csv`, il bootstrap. Non riaddestra |

---

## 3. I dati (non versionati)

| File | Forma | Contenuto |
|---|---|---|
| `data/raw/cedar/signatures/` | 2.640 PNG | il dataset originale: `full_org/original_<firmatario>_<n>.png`, `full_forg/forgeries_<firmatario>_<n>.png` |
| `data/processed/images_gray.npy` | (2640, 128, 256) uint8 | grigio normalizzato per-immagine |
| `data/processed/images_bin.npy` | idem | binarizzate con Otsu per-immagine — **la rappresentazione principale** |
| `data/processed/images_skel.npy` | idem | scheletro a 1 px, usato come controllo |
| `data/processed/features.npz` | vedi sotto | le feature di Fase 4, in cache |
| `data/processed/maschere_centrate.npy` | (2640, 192, 384) uint8 in {0, 1} | le maschere binarie centrate sul centroide, ingresso della CNN; si rigenera da `images_bin.npy` |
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

Tutti i numeri raccolti e commentati in [`../results/risultati-consolidati.md`](../results/risultati-consolidati.md).
Qui c'è solo cosa contiene ogni file.

| File | Righe | Contenuto |
|---|---|---|
| [`artefatto-acquisizione.csv`](../results/artefatto-acquisizione.csv) | 3 | uno stadio per riga (raw, gray, bin). Colonne: `stadio`, `accuratezza`, `auc`, `n_feature`, `feature_principali` (le 5 più usate con la loro importanza) |
| [`artefatto-sottoinsiemi.csv`](../results/artefatto-sottoinsiemi.csv) | 5 | un sottoinsieme di feature per riga, **solo sulle immagini originali**: dice quale statistica porta l'artefatto, non solo quanto è grande. Stesse colonne del file sopra, con `sottoinsieme` al posto di `stadio`. La riga da citare è *solo la media dei pixel* |
| [`conteggi-coppie.csv`](../results/conteggi-coppie.csv) | 2 | val e test. Colonne: `decisioni`, `confronti`, `positiva`, `negativa_abile`, `negativa_casuale` |
| [`fase3-baseline.csv`](../results/fase3-baseline.csv) | 15 | **su test**. Una riga per distanza × variante × aggregazione. Per ciascuna delle 4 condizioni (combinata, solo_abili, solo_casuali, densita_appaiata): `accuracy`, `f1`, `FAR`, `FRR`, `EER`, `AUC`. Più `soglia` |
| [`fase3-diagnosi-forma.csv`](../results/fase3-diagnosi-forma.csv) | 14 | **su validation**, aggregazione per massimo. Una riga per comparatore, raggruppate in tre esperimenti (A: comparatori di forma; B: le stesse misure sullo scheletro; C: spessore e pressione da soli). Attenzione ai nomi: *contaminata* = condizione abili, *pulita* = positive contro casuali. `scarto densita` è di quanto peggiora passando alla densità appaiata |
| [`fase4-validation.csv`](../results/fase4-validation.csv) | 14 | **su validation**. Una riga per modello × aggregazione. `AUC_coppie` è la metrica per coppia, le altre per query nelle 4 condizioni. `parametri` contiene gli iperparametri scelti dalla grid search |
| [`fase4-grid-search.csv`](../results/fase4-grid-search.csv) | 49 | tutte le combinazioni provate. Colonne: `modello`, `parametri`, `AUC_cv_media`, `AUC_cv_sd`, `rango`, `tempo_fit_s`. La CV è **sui firmatari di training** |
| [`fase4-bootstrap.csv`](../results/fase4-bootstrap.csv) | 32 | una riga per modello × aggregazione × condizione. `diff_vs_pavimento` è negativa se il modello è migliore; `diff_ic95` è l'intervallo al 95%; `frazione_repliche_non_migliore` è la frazione delle 2000 repliche in cui il modello **non** è migliore del pavimento |
| [`fase4-ablation.csv`](../results/fase4-ablation.csv) | 10 | sottoinsiemi del blocco forma, stesse colonne di `fase4-validation.csv` |
| [`fase4-importanze.csv`](../results/fase4-importanze.csv) | 8 | per modello e gruppo di colonne: `n_colonne`, `calo_AUC`, `calo_AUC_sd`. Si permuta il **gruppo intero**, non una colonna alla volta |
| [`fase4-cv-controllata.csv`](../results/fase4-cv-controllata.csv) | 10 | una riga per protocollo × fold. AUC combinata, sulle abili e sulle casuali; `n_train` e i conteggi `train_*` / `val_*` per tipo di coppia, pareggiati per costruzione; `immagini_in_comune` è la sovrapposizione fra addestramento e valutazione, 0 per i fold per firmatario. La differenza appaiata fra le due righe di ogni fold è la stima del leakage |
| [`resnet-congelato.csv`](../results/resnet-congelato.csv) | 22 | il confronto fra descrittori. `livello` distingue `pavimento` (solo il coseno, nessun apprendimento) da `addestrato`; `descrittore` è `hog (Fase 4)` o `resnet <variante>`. Le righe `hog (Fase 4)` sono il **controllo di parità**: devono coincidere con `fase4-validation.csv` |
| [`hog-orientazioni.csv`](../results/hog-orientazioni.csv) | 9 | una riga per orientazione di HOG. `quota_pixel_con_gradiente` conta i pixel e `quota_magnitudine` pesa i gradienti per la loro norma; `quota_costante_hog_grossolano` e `quota_costante_hog_fine` sono le frazioni di posizioni sempre nulle; `mai_popolata` vale `sì` per le cinque classi vuote |
| [`hog-sfocatura.csv`](../results/hog-sfocatura.csv) | 4 | una riga per valore di σ della sfocatura (0 = Fase 4). Orientazioni vive, angoli al millesimo di grado, quote di pixel e magnitudine nelle 4 classi di Fase 4, colonne vive del HOG grossolano. Su 300 maschere, seed 42 |
| [`hog-confronti-validation.csv`](../results/hog-confronti-validation.csv) | 8 | Due ablation su validation: sfocatura a σ=0,5 e confronto fra funzioni di coppia sullo stesso HOG. EER e differenze con IC appaiati per firmatario |
| [`resnet-artefatto.csv`](../results/resnet-artefatto.csv) | 19 | una riga per descrittore × riduzione (`nessuna`, `PCA a 32`, `PCA a 6`). Accuratezza e AUC nel predire autentica/falsificata da **una** firma, Random Forest in GroupKFold, caso 0,500; `dimensioni_usate_min` e `dimensioni_usate_max` nei cinque fold, `firmatari` (44: training e validation, test escluso), `immagini`. **Non è una misura dell'artefatto per i descrittori di forma**: in CEDAR non separa lo scanner dai tratti della falsificazione. L'unico confronto pulito è binaria contro grigio a parità di descrittore e dimensioni |
| [`resnet-congelato-bootstrap.csv`](../results/resnet-congelato-bootstrap.csv) | 64 | bootstrap appaiato ResNet contro HOG a parità di livello, classificatore e aggregazione. `livello` è `pavimento` o `addestrato`; `diff_vs_hog` è negativa se il ResNet è migliore; `esito` vale `resnet migliore`, `hog migliore` o `non affermabile` |
| [`fase4-composizione-protocolli.csv`](../results/fase4-composizione-protocolli.csv) | 10 | una riga per protocollo × fold. Numerosità di addestramento e valutazione, quota di positive e quota di negative casuali fra le negative in ciascuna delle due parti. Spiega che cosa i due protocolli muovono oltre al leakage |
| `fase4-hog-pieno-*.csv` | — | gli stessi quattro file per il primo tentativo con HOG non compresso. Si rigenerano con `--hog pieno` |
| [`fase5-curve.csv`](../results/fase5-curve.csv) | una per epoca | le curve dei due addestramenti della CNN. `addestramento` vale `A selezione` (26 firmatari, `loss_selezione` e `auc_selezione` sui 7 tenuti fuori, che decidono l'epoca) o `B finale` (33 firmatari; `loss_validation`, `EER_validation_max` ed `EER_pulita_max` registrati **solo per la curva**, non scelgono niente); `secondi` per epoca |
| [`fase5-validation.csv`](../results/fase5-validation.csv) | 4 | **su validation**, stesse colonne di `fase4-validation.csv`. La CNN con aggregazione media e massimo, e il controllo: la stessa rete prima dell'addestramento, usata come coseno fra gli embedding del ramo |
| [`fase5-bootstrap.csv`](../results/fase5-bootstrap.csv) | 16 | bootstrap appaiato sugli 11 firmatari di validation: CNN (media o massimo) contro la Random Forest della Fase 4 e contro la soglia sul coseno di HOG, nelle 4 condizioni. `diff` è CNN meno riferimento, negativa se la CNN è migliore; `esito` vale `cnn migliore`, `cnn peggiore` o `non affermabile` |
| [`fase5-canali-morti.csv`](../results/fase5-canali-morti.csv) | 6 | per rete (`iniziale`, `addestrata`) e strato: `canali`, `mai_attivi` (canali che dopo la ReLU escono zero su ogni posizione di ogni immagine), `immagini` (le 1.584 di training). È la misura che ha motivato la BatchNorm |
| [`fase5-punteggi.csv`](../results/fase5-punteggi.csv) | 737 | una riga per decisione di validation: `query`, `firmatario_dichiarato`, `tipo`, `etichetta`, `divario_inchiostro`, e i punteggi `cnn_media`, `cnn_max`, `iniziale_media`, `iniziale_max` a precisione piena. Servono al bootstrap appaiato fra piattaforme |
| [`fase5-controlli.csv`](../results/fase5-controlli.csv) | 11 | i tre controlli del piano: loss del pilota nelle due esecuzioni e la loro differenza, secondi per epoca, overfitting di un batch, simmetria. Scritto da `--controlli` |
| [`fase5-ambiente.csv`](../results/fase5-ambiente.csv) | 12 | su che cosa ha girato: piattaforma, GPU, sistema, versioni di Python, torch, CUDA, cuDNN, NumPy e scikit-learn, batch di valutazione, commit del codice (`+modifiche` se il codice non era committato) |
| `fase5-tentativo1-*.csv` | — | gli stessi file per il primo tentativo, la rete del piano senza normalizzazione. Si rigenerano con `python -m src.train --tentativo 1` |
| `fase5-cuda-*.csv`, `fase5-cuda-tentativo1-*.csv` | — | gli stessi file prodotti sulla RTX 3070, con lo stesso codice |
| [`piattaforme-confronto.csv`](../results/piattaforme-confronto.csv) | 32 | una riga per tentativo × punteggio × condizione: EER sul Mac e sulla 3070, differenza 3070 meno Mac con IC appaiato sui firmatari, `esito`, `punteggi_identici`, `massima_differenza_punteggi`, `correlazione_di_rango` fra le due macchine, epoca scelta sulle due. Scritto da `src.confronto_piattaforme`; documento [`piattaforme-confronto.md`](../results/piattaforme-confronto.md) |

---

## 5. Le figure

| Figura | Cosa mostra | Sezione della relazione |
|---|---|---|
| [`media/preprocessing-prima-dopo.png`](../media/preprocessing-prima-dopo.png) | 12 firme originali e la loro uscita normalizzata | Dataset — preprocessing |
| [`media/artefatto-istogrammi.png`](../media/artefatto-istogrammi.png) | distribuzione delle intensità per classe, prima e dopo: il picco della carta a 240 contro 255 | Dataset — preprocessing |
| [`media/dimensioni-originali.png`](../media/dimensioni-originali.png) | i 1.937 formati originali distinti | Dataset — statistiche |
| [`media/coppie-esempio.png`](../media/coppie-esempio.png) | esempi dei tre tipi di coppia | Metodologia |
| [`media/pipeline-sperimentale.png`](../media/pipeline-sperimentale.png) | lo schema del protocollo | Metodologia |
| [`media/fase3-far-frr.png`](../media/fase3-far-frr.png) | FAR e FRR al variare della soglia, con la soglia scelta su validation che cade sul punto di EER del test | Esperimenti |
| [`media/fase4-importanze.png`](../media/fase4-importanze.png) | calo di AUC per gruppo di feature, SVM e Random Forest | Esperimenti |
| `media/fase4-hog-pieno-importanze.png` | la stessa figura per il tentativo con HOG non compresso | Appendici |
| [`media/fase5-curve.png`](../media/fase5-curve.png) | le loss della CNN adottata per epoca: a sinistra la scelta dell'epoca sui 7 firmatari di training tenuti fuori, a destra l'addestramento finale con la loss di validation solo come curva | Metodologia |
| [`media/fase5-tentativo1-curve.png`](../media/fase5-tentativo1-curve.png) | la stessa figura per il primo tentativo, con la loss di training che si ferma a 0,42 | Metodologia |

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
| **Introduzione** | `analisi-e-proposta.md` §1–2; `contesto-progetto.md` §1 per la formulazione | testo nuovo, non un taglia-e-cuci |
| **Dataset** — descrizione e fonte | `inventario-cedar.md` per intero, numeri osservati | dichiarare provenienza e assenza di licenza esplicita |
| **Dataset** — acquisizione del gruppo | protocollo nel piano, Fase 7 | **tutta la Fase 7** |
| **Dataset** — preprocessing | `preprocessing-fase1.md`, con le 3 figure | — |
| **Dataset** — statistiche e split | `risultati-consolidati.md` §9 | — |
| **Metodologia** | `fase4-svm.md` (feature, dichotomy transform, griglie); `fase5-cnn.md` (architettura della CNN, scelta dell'epoca, i due tentativi); `contesto-progetto.md` §3 per le decisioni e il loro perché; `glossario.md` per spiegare HOG, EER e il resto | — |
| **Esperimenti** — metriche | `glossario.md`, sezione metriche; mezza pagina su FAR/FRR/EER come chiede il piano | — |
| **Esperimenti** — risultati | `risultati-consolidati.md` tabelle 1–8 | la tabella finale **su test** (Fase 6) |
| **Esperimenti** — l'esperimento in evidenza | `risultati-consolidati.md` §7, il leakage misurato | E1 sullo split principale |
| **Esperimenti** — onestà statistica | `risultati-consolidati.md` §5, il bootstrap | E5 con tre seed |
| **Demo** | — | **tutta la Fase 8** |
| **Conclusioni** | i limiti dichiarati in ogni documento di fase; i debiti aperti in `contesto-progetto.md` §6 | — |
| **Appendici** | griglie complete (`fase4-grid-search.csv`), ablation estese, i file `hog-pieno` | metriche per coppia |
| **Riferimenti** | bibliografia in `analisi-e-proposta.md` | — |

> **Attenzione al conteggio delle parole.** La relazione ha un limite di 5.000–6.000
> parole. `analisi-e-proposta.md` da solo ne ha 6.528, il piano 5.301, i documenti di
> fase circa 6.000 in tutto. **La relazione non è questo materiale accorciato**: è un
> testo nuovo che ne usa le conclusioni. Questi documenti restano nel repository come
> traccia del lavoro, non come consegna.

---

## 7. Ordine di esecuzione

Ogni comando presuppone che i precedenti siano stati eseguiti.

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

```bash
conda run -n signature-verification python -m src.baseline
```

```bash
conda run -n signature-verification python -m src.shape_check
```

```bash
conda run -n signature-verification python -m src.features
```

```bash
conda run -n signature-verification python -m src.models_classic
```

```bash
conda run -n signature-verification python -m src.protocol_check
```

```bash
conda run -n signature-verification python -m src.train --controlli
```

```bash
conda run -n signature-verification python -m src.train
```

```bash
conda run -n signature-verification python -m src.train --tentativo 1
```

```bash
conda run -n signature-verification python -m src.confronto_piattaforme
```

```bash
conda run -n signature-verification python -m unittest discover -s tests
```

Tempi indicativi: preprocessing circa 2 minuti, feature circa 15 secondi,
`models_classic` circa 5 minuti, gli altri meno di un minuto. Fanno eccezione i due
comandi della Fase 5: `--controlli` circa 2 minuti, l'addestramento completo della CNN
fra 14 e 17 minuti per tentativo sul Mac con GPU (MPS) libera.
`models_classic --hog pieno` richiede circa 25 minuti e serve solo a riprodurre il primo
tentativo. Tutti i seed sono fissati: i file si rigenerano identici.
