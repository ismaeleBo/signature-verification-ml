# Piano di implementazione — verifica di firme autografe

Documento di pianificazione. Presuppone le scelte argomentate in `analysis-and-proposal.md`: dataset **CEDAR**, formulazione come **verifica writer-independent a coppie**, split **per firmatario**. Qui non si ridiscutono quelle scelte: si organizza il lavoro in fasi ordinate, ciascuna con obiettivo, deliverable, criterio di completamento e rischi.

Le stime di impegno sono stime, non impegni, e sono espresse in mezze giornate di lavoro di una persona. Nessun numero di prestazione (accuracy, EER) compare in questo documento: i risultati si misurano, non si pianificano.

Tutti i percorsi sono relativi alla radice del repository e seguono la struttura richiesta dal corso: `data/`, `docs/`, `media/`, `notebooks/`, `results/`, `src/`.

> **Questo è il documento di ciò che resta da fare.** Per lo stato aggiornato, la
> formulazione del problema e le decisioni già prese: [`project-context.md`](project-context.md).
> Per i risultati misurati: [`../results/consolidated-results.md`](../results/consolidated-results.md).
> Per i termini: [`glossary.md`](glossary.md).

---

## Fase 0 — Repository, ambiente, verifica di CEDAR

> **Stato: inventario eseguito il 2026-11-25.** Esito completo in [`../results/cedar-inventory.md`](../results/cedar-inventory.md). L'ipotesi è confermata su tutti i punti verificabili — 55 firmatari, 24+24, identità nei nomi dei file, zero duplicati, zero file corrotti — quindi il punto di decisione si chiude a favore di CEDAR. È emerso però un rischio metodologico non previsto, descritto sotto e trattato in Fase 1 e nell'esperimento E6. Repository, `.gitignore` e ambiente Conda sono a posto.

Fase bloccante. È l'unica fase che può cambiare tutte le altre, perché finché nessuno ha guardato i file veri di CEDAR, tutto ciò che sappiamo su quel dataset viene da data card e letteratura.

**Risultato rilevante dell'inventario, da tenere presente in tutte le fasi successive**: le 1.320 autentiche sono datate dicembre 2003 e le 1.320 falsificate gennaio 2004, senza una sola eccezione. Le due classi vengono da **due sessioni di digitalizzazione distinte**, e la sessione è correlata al 100% con l'etichetta. Qualunque differenza sistematica fra le due sessioni predice l'etichetta senza avere a che fare con la scrittura.

**Cosa si fa**

1. Repository privato del gruppo, con il docente fra i collaboratori.
2. Compilare il `README.md`: anno, numero del gruppo, nomi e matricole.
3. Popolare `.gitignore`: `data/`, `results/*.pt`, `results/*.pth`, `__pycache__/`, `.ipynb_checkpoints/`, `.DS_Store`, `*.egg-info`. Tenere i `.gitkeep` e versionare `data/splits/*.json`, che è l'artefatto di riproducibilità del progetto.
4. Creare l'ambiente Conda con Python 3.10 e il solo stack del corso: NumPy, SciPy, Matplotlib, Pandas, PyTorch, torchvision, scikit-learn, scikit-image, Jupyter. Congelarlo in `environment.yml` alla radice. Ogni dipendenza aggiunta dopo questo momento va giustificata in relazione.
5. Scaricare CEDAR in `data/raw/cedar/` e **inventariarlo davvero**.

**L'inventario, voce per voce.** Questo è il contenuto del primo notebook, e la tabella che produce finisce diretta nella sezione *Dataset* della relazione:

| Da verificare | Perché conta |
|---|---|
| Numero di immagini totali e per firmatario | Le 24+24 per 55 firmatari sono l'ipotesi su cui poggia tutto il conteggio delle coppie |
| Struttura delle cartelle e schema dei nomi file | Determina come si estrae l'identità del firmatario; è il punto in cui un errore silenzioso invalida tutto |
| Formato, profondità di colore, risoluzione, distribuzione delle dimensioni | Decide il target di ridimensionamento della Fase 1 |
| Presenza di duplicati | Due copie della stessa immagine divise fra train e test sono leakage puro. Verificare con hash del contenuto |
| Immagini corrotte, vuote o anomale | Un paio di file rotti bloccano un training a metà |
| Licenza e termini d'uso effettivi del mirror usato | Va citata in relazione |
| Che le falsificazioni siano effettivamente *abili* | Se fossero casuali, il problema è molto più facile e va detto |

**Punto di decisione.** Se l'inventario non conferma l'ipotesi — mancano identità, i conteggi non tornano, le immagini sono inutilizzabili — **ci si ferma e si cambia dataset** prima di investire in codice. Le alternative, già valutate in `analysis-and-proposal.md`, sono ICDAR SigComp 2011 (che ha uno split ufficiale di competizione) e BHSig260 (molti più firmatari, ma scrittura non latina). La formulazione a coppie e tutte le fasi successive restano identiche: cambia solo il caricatore.

**Deliverable**: repository del gruppo funzionante · `environment.yml` · `.gitignore` · `notebooks/00-esplorazione-dataset.ipynb` · una figura con un campione di firme autentiche e falsificate affiancate, in `media/`

**Fatta quando**: la tabella dell'inventario è compilata con numeri osservati e il notebook rigira da zero senza errori.

**Stima**: 2 mezze giornate. **Rischi**: il mirror scelto differisce da quello della letteratura; un dataset da 2 GB con rete lenta; i duplicati si trovano solo cercandoli.

---

## Fase 1 — Preprocessing e split per firmatario

> **Stato: eseguita il 2026-11-25.** Risultati in [`../results/phase1-preprocessing.md`](../results/phase1-preprocessing.md). Catena implementata in `src/data/preprocessing.py`, split in `src/data/splits.py` con tutte le asserzioni passate. **Decisione presa: la variante binaria è la rappresentazione principale**, perché è l'unica in cui l'artefatto di acquisizione scende al caso (0,501 contro 0,729 della grigia e 1,000 delle originali).

**Cosa si fa**

Il preprocessing si decide **una volta sola** e vale identico per tutti i modelli, altrimenti il confronto fra modelli non misura i modelli. La catena proposta:

1. conversione in scala di grigi
2. binarizzazione con soglia di Otsu
3. ritaglio al bounding box dell'inchiostro, che rimuove il margine bianco variabile
4. ridimensionamento a **128 × 256** conservando le proporzioni, con padding
5. inversione e normalizzazione (inchiostro alto, carta bassa)

Il punto 3 è quello che fa più lavoro: senza di esso il modello può distinguere le firme dalla quantità di bianco attorno, che è un artefatto di acquisizione e non un tratto della mano.

Il punto 2 ha ora una **seconda motivazione**, emersa dall'inventario: la binarizzazione scarta l'intensità assoluta, che è il canale più probabile dell'artefatto di sessione fra autentiche e falsificate. Vale la pena scriverlo in relazione, perché trasforma una scelta di routine in una difesa motivata.

**Controllo visivo obbligatorio.** La binarizzazione di Otsu su tratti sottili o scansioni chiare può cancellare pezzi di firma. Prima di andare avanti, si guarda una griglia di 20 immagini prima/dopo. È un controllo da dieci minuti che evita di addestrare per giorni su dati rovinati.

**Lo split.** 55 firmatari divisi **33 / 11 / 11** (train / validation / test), con seed fissato e **salvato su file** in `data/splits/split_seed42.json`. La regola non negoziabile: nessun firmatario compare in due insiemi.

**Lo split di secondo livello.** Dentro ciascun firmatario di validation e di test, le 24 autentiche vanno divise in **riferimenti** (le firme "registrate", come in un sistema reale) e **query** (le firme da verificare). Proposta: 5 riferimenti, 19 query autentiche, e tutte le 24 falsificazioni come query falsificate. Su 11 firmatari di test sono **209 decisioni su firme autentiche e 264 su falsificazioni abili**. Questa è una decisione di progetto nuova rispetto alla formulazione a immagine singola, e il numero di riferimenti diventa un piccolo esperimento gratuito nella Fase 6.

**Deliverable**: `src/data/preprocessing.py` · `src/data/splits.py` · `data/splits/split_seed42.json` · `notebooks/01-preprocessing-e-split.ipynb` · figura prima/dopo in `media/`

**Fatta quando**: lo split è su file e rigenerabile dal seed; la figura prima/dopo è stata guardata da almeno due persone del gruppo.

**Stima**: 2 mezze giornate. **Rischi**: Otsu troppo aggressivo; firme che toccano il bordo e quindi un bounding box sbagliato; proporzioni molto diverse fra firmatari che il padding gestisce male.

---

## Fase 2 — Generazione delle coppie

> **Stato: eseguita il 2026-11-25.** Codice in `src/data/pairs.py`, verifica in [`../notebooks/02-pairs.ipynb`](../notebooks/02-pairs.ipynb), conteggi in [`../results/pair-counts.csv`](../results/pair-counts.csv). Enumerazione coincidente con le formule, tutte le asserzioni passate, più una verifica indipendente calcolata dal manifest invece che dallo split. Training: **18.216 coppie bilanciate 1:1**. Validation e test: **737 decisioni ciascuno** (209 positive, 264 negative abili, 264 negative casuali), 3.685 confronti query-riferimento. Il controllo `leaky_pairs()` per l'esperimento E1 è pronto e condivide 1.986 immagini fra i due insiemi, come deve.

La fase più corta e la più importante. Qui si decide se il progetto è valido.

**Cosa si fa**

Una funzione che, **dato un insieme di firmatari già separato**, produce coppie etichettate. Mai il contrario. Tre tipi:

| Tipo | Composizione | Etichetta |
|---|---|---|
| Positiva | due autentiche dello stesso firmatario | stessa mano |
| Negativa abile | un'autentica e una falsificazione dello stesso firmatario | mano diversa |
| Negativa casuale | autentiche di due firmatari diversi | mano diversa |

**Conteggi attesi sul training set** (33 firmatari, 24+24 ciascuno): positive `C(24,2) = 276` per firmatario, cioè **9.108**; negative abili `24 × 24 = 576` per firmatario, cioè **19.008**; negative casuali fino a oltre 300.000 combinazioni possibili, da campionare. Si **sottocampiona** per bilanciare invece di generare tutto: il numero di coppie per epoca è l'iperparametro che controlla direttamente il costo di addestramento.

**Le asserzioni che valgono il doppio del codice che le contiene.** Una cella del notebook che verifica e stampa:

- nessuna immagine appare in due insiemi diversi
- nessuna coppia ha i due membri in insiemi diversi
- l'insieme dei firmatari di train, val e test sono disgiunti a tre a tre
- i conteggi per tipo di coppia corrispondono alle formule attese

Queste asserzioni restano nel codice consegnato. Sono la prova, leggibile dal docente in dieci secondi, che il protocollo è corretto.

**Deliverable**: `src/data/pairs.py` · `notebooks/02-pairs.ipynb` con la cella di verifica · tabella dei conteggi per `results/`

**Fatta quando**: tutte le asserzioni passano e i conteggi stampati coincidono con le formule.

**Stima**: 1 mezza giornata. **Rischi**: uno solo, ma fatale — costruire le coppie prima dello split. Le asserzioni esistono per intercettarlo.

---

## Fase 3 — Baseline a soglia

> **Stato: eseguita il 2026-11-25.** Risultati in [`../results/phase3-baseline.md`](../results/phase3-baseline.md), con lo studio di approfondimento in [`../results/phase3-shape-diagnostics.md`](../results/phase3-shape-diagnostics.md), che ha cambiato le scelte della Fase 4 e il protocollo della Fase 7. Migliore: **IoU sulle binarie con aggregazione per massimo**, EER **0,219** combinata, **0,140** sulle casuali, **0,296** sulle abili. È il pavimento che le Fasi 4 e 5 devono battere. Metriche riusabili in `src/evaluation/metrics.py`.

**Cosa si fa**

Nessun apprendimento. Si calcola una distanza fra le due immagini preprocessate della coppia e si sceglie una soglia sul **validation set**. Due righe di tabella quasi gratuite:

- distanza media assoluta fra i pixel delle due immagini
- distanza euclidea fra i vettori di feature della Fase 4, senza classificatore

**A cosa serve.** Stabilisce il pavimento. Un modello che non batte una soglia su una distanza non ha imparato niente, e saperlo *prima* di presentare una CNN è ciò che distingue una relazione con un metro di giudizio da una che riporta numeri senza riferimento.

**Deliverable**: `src/experiments/threshold_baselines.py` · prime righe della tabella di confronto in `results/`

**Fatta quando**: la soglia è scelta su validation e il test non è ancora stato toccato.

**Stima**: 1 mezza giornata. **Rischi**: nessuno rilevante. È la fase che conviene fare per prima proprio perché è a rischio zero e chiude l'intera catena dati → metrica.

---

## Fase 4 — Feature esplicite + SVM

> **Stato: eseguita il 2026-11-27 su validation, rieseguita il 2026-12-04** con la PCA stimata dentro ciascun fold. Risultati in [`../results/phase4-svm.md`](../results/phase4-svm.md). Migliore: **Random Forest su entrambi i blocchi, aggregazione per massimo**, EER **0,086** combinata, **0,009** pulita, **0,133** sulle abili, **0,126** a densità appaiata. Il pavimento su validation, a parità di immagini centrate, è la soglia sul coseno di HOG (0,109). Il guadagno di 2,3 punti **non è affermabile** su 11 firmatari: l'unico dimostrato dal bootstrap è nella condizione pulita. Due scostamenti dal piano: HOG è **ridotto a 32 componenti PCA**, perché le 648 colonne annegavano il blocco spessore/pressione nel kernel; e oltre alla SVM va al test anche la Random Forest. Per la Fase 6: E5 diventa necessario, e il pavimento da riportare è il coseno di HOG. La PCA per fold non ha spostato nessuno di questi numeri — ha abbassato solo le stime di cross validation, di 2–9 millesimi di AUC.

È il modello che esercita più direttamente il programma del corso, ed è il più difendibile all'esame.

**Cosa si fa**

> **Rivisto dopo lo studio di Fase 3** ([`../results/phase3-shape-diagnostics.md`](../results/phase3-shape-diagnostics.md)): il vettore va diviso in due blocchi e si addestrano tre SVM, perché spessore e pressione valgono da soli AUC 0,862 dove l'artefatto non può agire, e vanno dichiarati invece che nascosti o rimossi.

Per ogni **singola firma**, un vettore di feature diviso in due blocchi:

| Blocco | Contenuto |
|---|---|
| **forma** | HOG, chamfer, profili di proiezione orizzontale e verticale, momenti centrali normalizzati, rapporto d'aspetto, centroide |
| **spessore, pressione e densità** | frazione di inchiostro, spessore medio del tratto, intensità media e deviazione standard **dentro** il tratto, numero di componenti connesse |

Si addestrano **tre SVM**: solo forma, solo spessore/pressione, entrambe. La seconda è il pavimento onesto, la prima il risultato di forma, la terza il modello pratico.

Le immagini vanno **allineate sui centroidi prima del confronto**: costa tre righe e vale due punti sulle falsificazioni abili, misurato in Fase 3.

Per ogni **coppia**, la rappresentazione è il valore assoluto della differenza, `|f_a − f_b|`: la *dichotomy transformation*. Due proprietà che vanno dette in relazione: è **simmetrica per costruzione**, quindi la decisione non dipende dall'ordine; e **non contiene l'identità del firmatario**, quindi questo modello non può barare nemmeno volendo. È per questo che è il controllo della Fase 6.

Classificatori sulla stessa rappresentazione, per avere un confronto a parità di feature:

- **SVM**, con grid search su kernel, `C` e `gamma`
- **Random Forest**, che costa un'ora in più e dà una riga di tabella e un grafico di importanza delle feature

**Il dettaglio che vale un punto all'esame.** La k-fold cross validation della grid search va fatta **sui firmatari del training set**, non sulle coppie. Le coppie non sono campioni indipendenti — la stessa immagine ne compone molte — e un k-fold sulle coppie mette la stessa firma in train e in validation dentro ogni fold. È la stessa logica dello split principale, applicata un livello più in basso, e va scritta esplicitamente in relazione.

**Lo scaler si stima solo sulle coppie di training** e si applica alle altre due. Stimarlo su tutto il dataset è leakage che non produce nessun errore visibile.

**Deliverable**: `src/features/handcrafted.py` · `src/experiments/classic_models.py` · `notebooks/03-features-svm.ipynb` · righe della tabella · grafico di importanza delle feature · un'ablation su sottoinsiemi di feature (solo geometriche, solo HOG, tutte)

**Fatta quando**: la grid search è documentata con la griglia provata, i parametri scelti e la metrica di validation.

**Stima**: 3 mezze giornate. **Rischi**: HOG con parametri sbagliati produce vettori enormi e lenti — fissare dimensione della cella e numero di orientazioni e documentarli; il tempo della grid search cresce in fretta, conviene limitare la griglia e dirlo.

---

## Fase 5 — CNN a due rami

> **Stato: eseguita il 2026-12-05 su validation**, sul Mac. Risultati e percorso in
> [`../results/phase5-cnn.md`](../results/phase5-cnn.md). Adottata la rete del piano **con
> BatchNorm**: EER **0,114** combinata, **0,044** pulita, **0,171** sulle abili
> (aggregazione per massimo). **Non batte la Random Forest della Fase 4**, ed è
> affermabilmente peggiore nella condizione pulita; contro il coseno di HOG nessuna
> differenza affermabile. Tre scostamenti dal piano, tutti motivati nel documento:
> l'ingresso è la maschera centrata 192×384 della Fase 4; l'epoca si sceglie su 7
> firmatari di training e non su validation; la BatchNorm è stata aggiunta dopo che il
> primo tentativo, la rete esatta del piano, aveva perso 59 canali su 128 dell'ultimo
> strato ("ReLU morte") ed era peggiore della stessa rete non addestrata. I tre controlli
> preliminari passano per entrambi i tentativi, e l'addestramento si riproduce bit per bit
> dal seed. **Da qui la CNN gira su due piattaforme in parallelo**, il Mac e una RTX 3070,
> con lo stesso codice; `src/experiments/platform_comparison.py` misura quanto si spostano i numeri
> cambiando solo la macchina (decisione 18 del contesto).
>
> **Aggiornamento del 2026-12-23.** Dal 2026-12-18 la CNN ha tre seed di addestramento per
> macchina: cambiare seed sposta i numeri quanto cambiare macchina
> ([`../results/platform-comparison.md`](../results/platform-comparison.md)). Dal 2026-12-21
> al 2026-12-22 si sono addestrate due ResNet-18 pre-addestrate e fine-tunate (decisione
> 20): la v1 e una variante esplorativa in due fasi, tre seed ciascuna sulla 3070. Su
> validation, ciascuna è peggiore della stessa ResNet usata senza addestrarla, con il coseno,
> in 23 confronti su 24 ([`../results/finetuned-resnet.md`](../results/finetuned-resnet.md)).
> Con questo la Fase 5 è chiusa: nessun altro modello prima del test.

**Cosa si fa**

Un ramo convolutivo a **pesi condivisi**, applicato alle due immagini della coppia:

| Componente | Scelta iniziale |
|---|---|
| Ingresso | 1 × 128 × 256, output della catena di Fase 1 |
| Ramo | tre blocchi convolutivi 3×3 con 32, 64, 128 canali, ReLU, max pooling dopo i primi due, `AdaptiveAvgPool2d(1)` |
| Testa | `\|f_a − f_b\|` → `Linear(128, 128)` → ReLU → dropout → `Linear(128, 1)` |
| Loss | `BCEWithLogitsLoss` sui logit grezzi, sigmoide solo in predizione |
| Ottimizzatore | Adam, learning rate iniziale `1e-3`, batch 32 |
| Selezione | checkpoint sulla loss di validation minima |

La differenza rispetto a una rete a immagine singola è di tre righe nel `forward`: si applica lo stesso ramo due volte e si passa alla testa il valore assoluto della differenza.

> **Tre indicazioni dal confronto col ResNet congelato**, eseguito il 2026-12-04 e rivisto
> il 2026-12-05 ([`../results/frozen-resnet.md`](../results/frozen-resnet.md)).
> **Primo: la rete va addestrata sulla binaria, non sul grigio.** A parità di descrittore e
> dimensioni il grigio aggiunge da 7 a 14 punti di capacità di predire l'etichetta da una
> firma sola. Nel confronto a coppie i quattro IC nominali che escludono zero riguardano
> la SVM sul grigio nelle condizioni con falsificazioni. La variante è stata scelta su validation.
> **Secondo: la Fase 5 non si giustifica con "ci serve una rappresentazione migliore".**
> Quell'ipotesi è stata provata a parità di tutto il resto e non ha dato un vantaggio
> affermabile in nessuna direzione. La capacità di imparare il confronto resta una domanda aperta.
> L'importanza dei due usi di HOG cambia anche con risoluzione e PCA.
> **Terzo: il controllo sull'artefatto è la condizione pulita.** La versione del
> 2026-12-04 raccomandava di chiedere se l'embedding della CNN predice la sessione da una
> firma sola. Per una rete che vede la forma quel test non separa lo scanner dai tratti
> della falsificazione, quindi non vale. Il controllo che regge è riportare come numero
> principale la condizione **pulita**, dove la sessione non può agire, accanto alle altre.

**La disciplina di sviluppo, in quest'ordine e senza salti**

1. **Pilota su 5 firmatari.** Serve a verificare etichette, caricamento, simmetria e forma dei tensori su un giro veloce. Avvertenza: la difficoltà del problema cresce col numero di firmatari, quindi **i numeri del pilota non anticipano niente** del run completo. Servono solo a far funzionare la macchina.
2. **Far overfittare un singolo batch fisso.** Se la loss non scende quasi a zero su 32 coppie, c'è un bug nelle etichette o nel ciclo di training. È il controllo più economico che esista e va messo in una cella permanente del notebook.
3. **Verifica di simmetria.** Passare `(a, b)` e `(b, a)` e controllare che l'uscita sia identica. Con `|f_a − f_b|` deve esserlo per costruzione: se non lo è, c'è un bug.
4. Solo adesso, il training completo sui 33 firmatari.

**Data augmentation: il laboratorio 7-8 non si copia, si adatta.** Le trasformazioni usate a lezione sulle scene sono in parte **sbagliate** qui, ed è un bel punto da argomentare in relazione:

- `RandomVerticalFlip` / `RandomHorizontalFlip`: **no**. Una firma specchiata non è una firma, e nessun falsario produce quell'artefatto.
- `ColorJitter`: **no**. Le immagini sono in scala di grigi e il contrasto inchiostro/carta porta informazione.
- `RandomCrop`: **no** se taglia il tratto, che è esattamente ciò che il bounding box della Fase 1 ha appena normalizzato.
- Piccole trasformazioni affini — rotazione entro ±5°, traslazione e scala entro il 5% — **sì**: corrispondono a variabilità reale di acquisizione.
- Scambio casuale dell'ordine della coppia: inutile con `|f_a − f_b|`, necessario se si provasse la concatenazione.

**Costo di addestramento.** Due rami significano due passaggi forward per coppia. Per ricampionare a ogni epoca, costruire i pool una volta con `all_training_pairs(split)` e usare `sample_from_pools(pools, seed=seed + epoca, n_pairs=8000)`. Con 8.000 coppie campionate per epoca sono circa 16.000 passaggi, contro i 1.760 di un classificatore a immagine singola sulle stesse 2.640 immagini: circa nove volte. È l'unico costo reale della formulazione a coppie, e si controlla con tre leve — numero di coppie per epoca, risoluzione, GPU Colab invece di CPU.

**Deliverable**: `src/data/masks.py` · `src/models/siamese.py` · `src/experiments/siamese_cnn.py` · `notebooks/04-cnn.ipynb` · curve di loss e metrica per epoca in `media/` · checkpoint in `results/` (non committato)

**Fatta quando**: le curve di training e validation sono salvate, il checkpoint migliore è riproducibile dal seed, e i tre controlli preliminari sono documentati nel notebook.

**Stima**: 4 mezze giornate. **Rischi**: tempo di addestramento; overfitting su 33 firmatari, da contrastare con dropout, augmentation ed early stopping; la tentazione di provare venti architetture invece di analizzarne bene una.

---

## Fase 6 — Apertura del test ed esperimenti di metodo

> **Stato: protocollo approvato il 2026-12-23. Il test è ancora chiuso.** Lo script
> dell'apertura è scritto e i controlli su validation passano sul Mac; mancano quelli della
> 3070 ([`../results/phase6-test.md`](../results/phase6-test.md)).
>
> - Le regole esatte (modelli, soglie, confronti, disegno degli esperimenti) sono in
>   [`phase6-test-protocol.md`](phase6-test-protocol.md). Questa sezione dice che cosa si fa
>   e perché. Dove i due documenti non coincidono, vale il protocollo.
> - Sezione riscritta il 2026-12-23. La versione iniziale era scritta prima delle Fasi 4 e
>   5: prevedeva tre modelli, E1 nella forma ingenua ed E3 separato.
> - **Da qui non si addestra più niente** (decisione del 2026-12-23): al test vanno i
>   modelli che esistono, e gli esperimenti usano solo quelli o metodi che non imparano.

**Questa è la fase che determina il voto**, ed è l'unica in cui si apre il test.

Fin qui ogni scelta è stata fatta su validation: quale modello, quale aggregazione, quante
epoche. Il test è l'esame finale: si guarda una volta sola, con tutto già deciso, e il
risultato si riporta com'è. Se cambiassimo qualcosa dopo averlo visto, il test diventerebbe
un secondo validation, e nessun numero finale sarebbe più una stima onesta.

### Che cosa è cambiato rispetto alla versione iniziale

| Nel piano iniziale | Oggi | Perché |
|---|---|---|
| Tre modelli: baseline, SVM, CNN | Dieci righe in quattro famiglie, con la Random Forest come modello principale | Fase 4: la Random Forest è la migliore su validation. Decisione 19: serve un controllo alla pari con le reti. Decisione 20: le ResNet |
| Una rete, un addestramento | Ogni rete con tre seed, riportata con media e deviazione standard. Nella tabella principale le reti sono quelle della 3070 | Fase 5: cambiare seed sposta l'EER di qualche punto. Solo sulla 3070 tutte le reti hanno tre seed |
| E1, il leakage sul test | Non si fa | Richiederebbe modelli nuovi, e la differenza fra un modello con e senza leakage non è una domanda che ci interessa. Resta il confronto controllato della Fase 4 sui fold ([`consolidated-results.md`](../results/consolidated-results.md) §7) |
| E3, firmatari visti contro non visti | Non si fa | È la stessa domanda di E1 |
| E5 su tutti i modelli, riaddestrati | Solo sui due metodi senza apprendimento | Da qui non si addestra più niente. Per i modelli che imparano restano il bootstrap sui firmatari e, per le reti, i tre seed |
| E6 da fare | Fatto in Fase 1 | — |
| Il test aperto solo qui | Già aperto una volta, in Fase 3, per i metodi senza apprendimento | Era la regola di allora. Si dichiara fra i limiti |

### I passi, in ordine

**Passo 1 — Fissare tutto prima di guardare.** Il protocollo elenca:
- i modelli che vanno al test;
- la soglia di ciascuno;
- i confronti che contano;
- il disegno degli esperimenti.

Si approva e si committa prima di scrivere il codice dell'apertura.

**Passo 2 — Lo script dell'apertura, con un controllo di sicurezza.** Prima di leggere il
test, lo script ricalcola i punteggi di validation di ogni modello salvato e li confronta
con quelli pubblicati. Se non coincidono, il modello caricato non è quello che abbiamo
studiato, e lo script si ferma senza toccare il test.

**Passo 3 — I controlli sulle due macchine**, solo su validation:
- sul Mac, i modelli classici e la CNN del Mac;
- sulla 3070, le reti.

**Passo 4 — L'apertura.** Ogni modello dà un punteggio a ciascuna delle 737 decisioni di
test, e la soglia è quella scelta su validation. Si riportano:
- EER e AUC, che non dipendono dalla soglia;
- alla soglia scelta: FAR, FRR, accuratezza, precisione, richiamo, F1 e matrice di
  confusione;
- tutto nelle quattro condizioni: combinata, pulita, abili e densità appaiata. Le
  condizioni coprono E2 ed E7;
- accanto a ogni riga, la riga di validation dello stesso modello;
- il bootstrap sui firmatari per i quattro confronti primari del protocollo.

Nella stessa esecuzione si misura E4.

**Passo 5 — E5, tre split.** Sul Mac, con i due metodi senza apprendimento: il coseno di
HOG e quello della ResNet pre-addestrata. Su due split nuovi si sceglie la soglia sulla loro
validation e si misura sul loro test. Dice quanto si sposta lo stesso metodo cambiando solo
le persone finite nel test.

**Passo 6 — Errori, figure e documento**, cioè:
- la selezione degli errori, con la regola fissata nel protocollo;
- le curve FAR/FRR e ROC;
- `results/phase6-test.md`;
- la tabella su test in `consolidated-results.md`.

**Se il tempo stringe**, l'ordine di priorità è:
1. l'apertura (passo 4 senza E4);
2. E5;
3. E4.

Il livello *minimale* del piano chiedeva anche E1: l'abbiamo tolto il 2026-12-23.

### Gli esperimenti, in breve

| # | Domanda | Come | Dove |
|---|---|---|---|
| E2 | Le falsificazioni abili e le firme di altre persone sono lo stesso problema? | Le condizioni abili e pulita | test, nell'apertura |
| E4 | Il sistema registra 5 firme per persona: quanto migliorerebbe con più firme, e quanto perderebbe con meno? Conta la regola con cui si combinano i confronti? | 1, 3, 5, 7 o 10 riferimenti, con media, massimo e minimo; solo EER e AUC; bootstrap della differenza fra 7 o 10 e 5; non si sceglie niente | test, nell'apertura |
| E5 | Quanto dipendono i numeri da chi è finito per caso nel test? | Due split nuovi, solo con i due metodi senza apprendimento: soglia sulla loro validation, misura sul loro test | i due test nuovi, Mac |
| E7 | Il modello si appoggia alla sessione di scansione o alla quantità d'inchiostro? | Le condizioni pulita e a densità appaiata | test, nell'apertura |

> **Che cosa resta sul leakage, senza E1.** Lo split per firmatario è verificato dalle
> asserzioni della Fase 2. In Fase 4 il confronto è stato fatto due volte, sui fold della
> cross validation:
> - **la versione ingenua è sbagliata**: confronta il k-fold sulle coppie con quello sui
>   firmatari e legge il divario come leakage, ma i due protocolli valutano insiemi di
>   composizione diversa. Nella parte valutata, le negative casuali (il caso facile) pesano
>   il 14,4% nei fold per firmatario e il 50,0% nel k-fold sulle coppie
>   ([`../results/phase4-protocol-composition.csv`](../results/phase4-protocol-composition.csv));
> - **la versione controllata** ha dato un effetto piccolo: +0,0072 di AUC in combinata, con
>   t appaiato 2,17 su 4 gradi di libertà; sulle sole abili t 1,86, che non esclude lo zero
>   ([`../results/phase4-controlled-cv.csv`](../results/phase4-controlled-cv.csv)).
>
> In relazione si cita questo, con il suo limite: è misurato sui fold, non sul test.

### Metriche e unità di decisione

**Metriche.** Le principali sono quelle standard: accuracy, precision, recall, F1 e matrice
di confusione. Una sezione è dedicata a FAR, FRR ed EER, con la curva al variare della
soglia. Qui la formulazione a coppie paga: c'è **un solo parametro operativo**, quindi
l'EER è ben definito senza congelare niente di arbitrario, e i numeri sono confrontabili
con la letteratura su CEDAR. Mezza pagina di relazione spiega che cosa sono e perché in
questo dominio accettare una falsificazione costa più che rifiutare una firma vera.

**La soglia.** Ogni modello, e ogni seed di una rete, ha la soglia che su validation rende
minimo (FAR + FRR) / 2. Si applica invariata a tutte le condizioni del test, perché un
sistema reale non sa se ha davanti una falsificazione abile o una firma di un'altra persona.
I modelli **non** si riaddestrano su training più validation: la soglia verrebbe da
firmatari già visti.

**L'unità di decisione è la query, non la coppia.** Una decisione su una firma aggrega i
punteggi contro i riferimenti registrati di quel firmatario. Si riportano le metriche per
query: 737 decisioni sul test, cioè 209 autentiche, 264 falsificazioni abili e 264 firme di
altri firmatari. Le metriche per coppia, se servono, vanno in appendice.

**Deliverable** (il notebook `05-esperimenti` del piano iniziale non serve più: i risultati
escono dagli script, come nelle Fasi 4 e 5):
- lo script `src/experiments/test_evaluation.py`, più quello di E5;
- i CSV in `results/`;
- `results/phase6-test.md`;
- le curve FAR/FRR e ROC e le matrici di confusione in `media/`;
- la selezione commentata degli errori, con l'immagine accanto.

**Fatta quando** valgono tutte e quattro le condizioni:
- la tabella su test è completa;
- ogni numero è riproducibile con un comando;
- le deviazioni dal protocollo sono scritte;
- il gruppo sa spiegare a voce che cosa dicono i quattro confronti, e che cosa non possono
  dire con 11 firmatari.

**Stima**: circa 5 mezze giornate:
- codice e controlli: 2;
- apertura ed E4: 1;
- E5: 1;
- errori, figure e documento: 1.

---

## Fase 7 — Acquisizione delle firme del gruppo

Il template chiede esplicitamente, nella sezione *Dataset*, di descrivere **"la parte di dati che il gruppo ha acquisito direttamente"**: come sono stati raccolti, con quali strumenti, quanti esempi, quali difficoltà. Non è un'estensione opzionale, è un campo della relazione.

**Ed è anche la dimostrazione più convincente possibile della formulazione scelta**: firmatari che il modello non ha mai visto, acquisiti da voi, riconosciuti senza un solo riaddestramento.

> **La Fase 7 è diventata un esperimento, non solo una raccolta dati.** Lo studio di Fase 3 ha lasciato una domanda che CEDAR non può chiudere: sulle falsificazioni abili, spessore e pressione aiutano perché sono la mano del falsario, o perché autentiche e falsificazioni sono state scansionate in due sessioni diverse? Se le firme del gruppo vengono acquisite **tutte in una sola sessione**, quel dataset non ha alcun confondimento e risponde. È il motivo per cui il punto 3 qui sotto non è un dettaglio.

**Protocollo**

1. Ogni membro del gruppo produce un numero fissato di firme autentiche — 20 è un buon numero — in una sola sessione, con la stessa penna.
2. **Falsificazioni mutue**: ciascuno imita le firme degli altri, avendo l'originale sotto gli occhi. Sono falsificazioni abili vere, non casuali.
3. **Tutto in una sola sessione, autentiche e falsificazioni insieme.** Stessa penna, stessa carta, stessa scansione, stesse impostazioni, stesso giorno. È la condizione che elimina il confondimento che CEDAR ha, e che rende questo piccolo dataset capace di rispondere a una domanda su cui il benchmark è muto.
4. **Scansione, non fotografia.** Il modello è addestrato su scansioni uniformi: ombre, prospettiva e messa a fuoco di una foto da telefono lo portano fuori distribuzione, e il calo sarebbe un artefatto di acquisizione scambiato per un limite del metodo. Se si usa il telefono, va usata un'app di scansione con raddrizzamento, e va detto in relazione.
5. Stessa risoluzione e stesso formato di CEDAR, foglio bianco, firme ben separate.
6. Stessa catena di preprocessing della Fase 1, senza eccezioni.

**Nota sui dati personali**: le firme sono dei membri del gruppo, che sono gli autori della relazione, e questo è il caso più semplice. Non raccogliete firme di terzi senza il loro consenso esplicito, e non committate firme di persone esterne al gruppo in un repository, anche privato.

**Deliverable**: `data/raw/gruppo/` (non committato) · sottosezione *Acquisizione del dataset* della relazione · valutazione del modello finale su questo insieme, come riga separata della tabella · le immagini per gli screenshot della demo

**Fatta quando**: le immagini sono acquisite, preprocessate con la stessa pipeline, e valutate con il modello già congelato.

**Stima**: 2 mezze giornate, di cui una di sola acquisizione. Si può fare in parallelo a qualunque fase dalla 1 in poi.

---

## Fase 8 — Demo con interfaccia grafica

Il template è esplicito: *"descrivere brevemente l'interfaccia grafica, gli strumenti/librerie utilizzati"* e *"includere immagini significative dell'interfaccia"*. Serve una GUI, non una cella di notebook.

**Cosa deve fare, al minimo**

Prendere una firma in questione e un'identità dichiarata fra quelle registrate; mostrare affiancate la firma in questione e i riferimenti; mostrare il punteggio e l'esito con la soglia scelta in Fase 6. Il caso d'uso reale è questo: l'identità è un *input*, non qualcosa da indovinare.

Opzionale e di grande effetto: un secondo modo "confronto libero" che prende due immagini qualsiasi e risponde *stessa mano / mano diversa*, senza nessuna registrazione. È la capacità che la formulazione a coppie regala e che un classificatore a classi fisse non può avere, e si dimostra in trenta secondi con le firme della Fase 7.

**Decisione da prendere, e la segnalerei al docente.** Lo stack del corso è NumPy/SciPy/Matplotlib/Pandas/SymPy più PyTorch: non contiene librerie di interfaccia. Due strade:

- **ipywidgets** dentro Jupyter: zero dipendenze nuove oltre a Jupyter, massima aderenza allo stack, screenshot meno convincenti
- **Gradio** o **Streamlit**: una dipendenza in più, un'interfaccia che negli screenshot si vede bene, una ventina di righe di codice

Propenderei per Gradio, dichiarandolo fra gli strumenti nella sezione Demo, con ipywidgets come ripiego se il gruppo preferisce non aggiungere nulla.

**Deliverable**: `src/demo.py` o `notebooks/06-demo.ipynb` · screenshot in `media/` · eventuale GIF o video breve

**Fatta quando**: la demo gira su una macchina diversa da quella di chi l'ha scritta, partendo dal checkpoint salvato.

**Stima**: 2 mezze giornate. **Rischi**: la demo scritta all'ultimo momento è la parte che più spesso non funziona il giorno della consegna. Va fatta appena esiste un modello congelato, non alla fine.

---

## Fase 9 — Relazione

Massimo **5000–6000 parole**, in `docs/report.md` oppure `docs/report.pdf`, con tutti i file multimediali in `media/`.

**Non si scrive alla fine.** Si apre `docs/report.md` alla Fase 0 con l'indice del template già dentro, e ogni fase ci versa il proprio pezzo appena è conclusa. L'abstract si scrive per ultimo, in 150–200 parole.

**Mappa fase → sezione**

| Sezione del template | Da quale fase arriva |
|---|---|
| Abstract | ultima cosa che si scrive |
| Introduzione | `analysis-and-proposal.md`, sezioni 1–2 (contesto, formulazione del problema) |
| Dataset — descrizione, fonte, statistiche, split | Fase 0 (inventario) e Fase 1 (split) |
| Dataset — acquisizione | Fase 7 |
| Dataset — preprocessing | Fase 1, con la figura prima/dopo |
| Metodologia | Fasi 3, 4, 5: feature, `\|f_a − f_b\|`, architetture, iperparametri, grid search |
| Esperimenti | Fase 6 per intero, più il confronto controllato della Fase 4 sul leakage |
| Demo | Fase 8 |
| Conclusioni | Fase 6 più i limiti noti: pochi firmatari, varianza, scrittura latina |
| Appendici | metriche per coppia, griglie complete di grid search, ablation estese |
| Riferimenti | la bibliografia già in `analysis-and-proposal.md` |

**Attenzione al conteggio**: il documento di analisi è già circa 6.500 parole, cioè da solo sopra il limite della relazione. La relazione **non è** quel documento accorciato: è un testo nuovo che ne usa le conclusioni. Il documento di analisi resta nel repository come traccia del lavoro di progettazione, non come consegna.

**Deliverable**: `docs/report.md` · `media/` popolata · `README.md` aggiornato

**Stima**: 6 mezze giornate distribuite su tutto il progetto, non concentrate.

---

## Dipendenze e lavoro in parallelo

```
Fase 0 ──► Fase 1 ──► Fase 2 ──┬──► Fase 3 ──┐
                               ├──► Fase 4 ──┼──► Fase 6 ──► Fase 8
                               └──► Fase 5 ──┘
Fase 7 ──────────(da Fase 1 in poi, in parallelo)──────────────┘
Fase 9 ───────────────(continua, dall'inizio alla fine)────────┘
```

Le Fasi 0, 1 e 2 sono **strettamente sequenziali e condivise**: vanno fatte insieme, o almeno riviste da tutti, perché un errore lì invalida il lavoro di chiunque venga dopo. Dalla Fase 2 in poi il lavoro si divide bene fra tre persone:

| Persona | Fasi principali |
|---|---|
| A | Fase 3 e Fase 4 — baseline, feature, SVM, Random Forest, grid search |
| B | Fase 5 — CNN, training, curve |
| C | Fase 7 e Fase 8 — acquisizione firme, demo, media |
| tutti | Fase 6 insieme, Fase 9 a sezioni |

In due persone, C si distribuisce fra A e B e la Fase 8 slitta dopo la Fase 6.

---

## Tre livelli di ambizione

**Minimale** — Fasi 0, 1, 2, 3, 4, 7, 8, 9, più E1, E2 ed E5 della Fase 6 (E1 tolto ed E5 ridotto il 2026-12-23: vedi la Fase 6). Nessuna rete neurale. CEDAR, coppie, split per firmatario, baseline a soglia e SVM con grid search, metriche complete con FAR/FRR/EER, l'esperimento sul leakage, le firme del gruppo, la demo, la relazione. **È già un progetto completo e difendibile**, e tocca SVM, kernel, regolarizzazione, k-fold, grid search e bias-variance, cioè il cuore del programma.

**Raccomandato** — tutto il minimale più la Fase 5 e gli esperimenti E3 ed E4 (E3 tolto il 2026-12-23: vedi la Fase 6). Tre modelli in tabella, la CNN confrontata con una baseline che per costruzione non può barare, la generalizzazione misurata, il costo di registrazione quantificato.

**Estensioni, solo se c'è tempo dopo che la relazione è scritta** — un terzo insieme di test su un dataset diverso (BHSig260) per misurare il transfer fra scritture; un ResNet-18 pre-addestrato e congelato come estrattore di feature al posto del ramo scritto a mano, nello stile dell'Appendice A delle dispense (*fatto*: [`../results/frozen-resnet.md`](../results/frozen-resnet.md), poi la ResNet fine-tunata della Fase 5); una mappa di salienza che mostri *dove* la rete guarda quando rifiuta una firma. Nessuna di queste è necessaria, e nessuna vale quanto un'analisi fatta bene di ciò che c'è già.

---

## Regole non negoziabili

1. Lo split è **per firmatario**, e viene **prima** della costruzione delle coppie.
2. Le coppie si costruiscono **dentro** ciascun insieme, mai attraverso i confini.
3. Lo scaler e ogni statistica di normalizzazione si stimano **solo** sulle coppie di training.
4. Il k-fold della grid search si fa **sui firmatari**, non sulle coppie.
5. Il **test set si apre una volta**, nella Fase 6. Le soglie si scelgono su validation.
6. Il preprocessing è **identico** per tutti i modelli.
7. Seed fissati e split salvati su file. Ogni numero in relazione deve essere riproducibile.
8. Nessuna performance scritta in relazione prima di averla misurata.

---

## Decisioni ancora aperte

Da chiarire col docente, meglio presto che tardi:

1. **Metriche e descrittori fuori programma.** FAR, FRR, EER e HOG non compaiono nei materiali del corso. Vanno introdotti spiegandoli in relazione, o è preferibile restare alle metriche viste a lezione?
2. **La demo richiede una GUI vera** o una cella di notebook interattiva è accettabile? E una dipendenza in più (Gradio) è ammessa?
3. **Quante firme proprie** il gruppo deve acquisire perché la sezione *Acquisizione del dataset* sia considerata soddisfatta?
4. **Colab è ammesso** per il training della CNN, o tutto deve girare sull'ambiente Conda locale?

Da decidere dentro il gruppo:

5. Il numero di riferimenti registrati e la regola di aggregazione — si può rimandare, diventa E4.
6. Se fare anche il Random Forest o fermarsi alla SVM — costa poco, aggiunge una riga.
7. Chi fa cosa, secondo lo schema di parallelizzazione sopra.

---

## Rischi, in ordine di probabilità

| Rischio | Contromisura |
|---|---|
| **Finire il tempo sull'implementazione e non averne per l'analisi e la relazione**, che sono la parte valutata | Il livello minimale è progettato per essere consegnabile da solo. La Fase 9 parte alla Fase 0 |
| **Leakage non rilevato** | Le asserzioni della Fase 2 restano nel codice consegnato |
| **CEDAR diverso dalle aspettative** | Punto di decisione nella Fase 0, prima di investire in codice |
| **Differenze fra modelli non significative** su 11 firmatari di test | Il bootstrap sui firmatari, i tre seed delle reti ed E5 sui metodi senza apprendimento. E dirlo in relazione, invece di presentare due punti percentuali come un risultato |
| **Demo rotta il giorno della consegna** | Fase 8 appena esiste un checkpoint, non alla fine; prova su una seconda macchina |
| **Preprocessing che distrugge i tratti sottili** | Controllo visivo obbligatorio nella Fase 1 |
| **Training troppo lento su CPU** | Numero di coppie per epoca, risoluzione, Colab |
| **Artefatto di sessione confuso con il segnale** | Binarizzazione in Fase 1, esperimento E6 per quantificarlo, e dichiararlo in relazione |
