# Contesto del progetto — stato, formulazione, decisioni

Aggiornato al 2026-12-09, dopo la Fase 5 e il confronto fra Mac e RTX 3070.

Questo è il **punto d'ingresso** del repository. Se si legge un solo file, è questo.
Risponde a tre domande: *che problema stiamo risolvendo e in che forma esatta*, *quali
decisioni sono già prese e perché*, *dove sta ogni cosa*. I documenti delle singole fasi
in `results/` contengono i dettagli e le misure; il
[piano](implementation-plan.md) contiene ciò che resta da fare.

I termini tecnici e gli acronimi sono spiegati in [`glossary.md`](glossary.md). Tutti
i numeri citati qui sono ripresi da [`../results/consolidated-results.md`](../results/consolidated-results.md),
che dice per ciascuno su quale insieme è misurato e quale file lo contiene.

---

## 1. Il problema, nella forma esatta in cui lo stiamo risolvendo

### Che cosa entra e che cosa esce

Il sistema riceve **una firma da verificare** e **l'identità che quella firma dichiara**
di appartenere. Risponde **autentica** oppure **falsificazione**.

L'identità è un *ingresso*, non qualcosa da indovinare: è il caso d'uso reale. Su un
assegno o un contratto il nome c'è scritto; la domanda non è "di chi è questa firma?" ma
"questa firma è davvero di chi dice di essere?".

### Come ci arriva la risposta

1. Nell'archivio ci sono **5 firme di riferimento** per ogni persona registrata
   (`n_references_per_signer` in `data/splits/split_seed42.json`).
2. La firma in questione viene confrontata **una per una** con le 5 di riferimento. Il
   modello viene quindi eseguito **5 volte**, e restituisce 5 punteggi di somiglianza.
3. I 5 punteggi vengono **aggregati** in uno solo. Le regole provate sono media, massimo
   e minimo; vince il **massimo** (per accettare una firma basta che somigli molto a
   *uno* dei riferimenti).
4. Il punteggio aggregato si confronta con una **soglia**, scelta su validation. Sopra:
   autentica. Sotto: falsificazione.

L'unità di decisione è quindi la **query** (una firma da verificare), non la coppia.
Validation e test hanno **737 decisioni** ciascuno, che corrispondono a **3.685
confronti a coppie** (737 × 5).

### Perché a coppie, e perché generalizza

Il modello **non impara come è fatta la firma di una persona**. Impara a misurare la
*discrepanza fra due firme*: riceve una coppia e dice quanto sono compatibili con la
stessa mano. È la formulazione detta **writer-independent** (indipendente dallo
scrivente).

La conseguenza pratica è la più importante del progetto:

> **Registrare una persona nuova non richiede alcun riaddestramento.** Basta mettere 5
> sue firme nell'archivio. Il modello non ha mai visto quella persona e non ne ha
> bisogno: sa confrontare, non sa riconoscere individui.

**L'errore da non fare**, perché genera confusione ogni volta:

| | A che serve | Chi c'è dentro |
|---|---|---|
| **Insieme di addestramento** | insegnare al modello *come si confrontano* due firme | 33 firmatari di CEDAR |
| **Archivio di registrazione** | contenere le 5 firme di riferimento delle persone da verificare | chiunque, anche mai visto in addestramento |

Sono due cose distinte. Il sistema funziona su **identità che non stanno nel dataset di
addestramento**: per lo split per firmatario, ogni numero di validation e di test è già
misurato su persone mai viste, e la Fase 7 lo dimostra sulle firme del gruppo.
L'esperimento E3 della Fase 6, firmatari visti contro non visti, è stato tolto il
2026-12-23.

Un classificatore a 55 classi, cioè "una classe per firmatario", non avrebbe questa
proprietà: aggiungere una persona vorrebbe dire aggiungere una classe e riaddestrare.
È il motivo per cui quella strada è stata scartata in
[`analysis-and-proposal.md`](analysis-and-proposal.md), sezione 2.

---

## 2. Il dataset, e il fatto che condiziona tutto il progetto

**CEDAR**: 55 firmatari, 24 firme autentiche e 24 falsificazioni abili ciascuno, 2.640
immagini PNG in scala di grigi. Verificato sui file reali in
[`../results/cedar-inventory.md`](../results/cedar-inventory.md): tutto confermato,
nessun duplicato, nessun file corrotto, identità del firmatario nel nome del file.

Ma l'inventario ha trovato una cosa che non era nel piano:

> **Le 1.320 autentiche sono state digitalizzate a dicembre 2003, le 1.320 falsificate a
> gennaio 2004. Senza eccezioni. La sessione di scansione è correlata al 100% con
> l'etichetta.**

Quindi qualunque differenza sistematica fra le due scansioni — impostazioni dello
scanner, carta, penna, luce — è un indizio che **predice l'etichetta senza avere niente
a che fare con la scrittura**. Quanto pesava, misurato: sulle immagini originali, la
**sola luminosità media** dell'immagine separa autentiche da falsificate con accuratezza
0,973, e un insieme di statistiche cieche alla forma arriva a 1,000. Su CEDAR grezzo si
può "risolvere" il problema senza guardare la firma.

**Come ci siamo difesi** (dettagli in [`../results/phase1-preprocessing.md`](../results/phase1-preprocessing.md)):

- preprocessing calcolato **sulla singola immagine**, mai su statistiche del dataset;
- soglia di **Otsu per-immagine**, che scarta l'intensità assoluta;
- la **variante binaria** come rappresentazione principale: è l'unica in cui l'artefatto
  scende al caso (accuratezza 0,501 contro 0,729 della grigia e 1,000 delle originali).

**Quello che resta, e va dichiarato in relazione**: sulle falsificazioni abili la query è
di dicembre e il riferimento è di gennaio, quindi una differenza di spessore o di
pressione può essere una differenza di mano *oppure* una differenza di scanner. Con
CEDAR **non si può separare**. È la domanda a cui risponde la Fase 7, acquisendo le
firme del gruppo in una sola sessione.

### Le quattro condizioni di valutazione

Ogni modello viene valutato su quattro insiemi di decisioni diversi, perché un numero
unico nasconderebbe quale dei problemi il sistema sta risolvendo:

| Condizione | Che cosa contiene | A cosa serve |
|---|---|---|
| **combinata** | 209 positive, 264 negative abili, 264 negative casuali | il numero complessivo, confrontabile con la letteratura |
| **pulita** | positive contro negative **casuali** | tutte le immagini sono autentiche, quindi di dicembre 2003: **l'artefatto di sessione non può agire**. È l'unica condizione interpretabile senza riserve |
| **abili** | positive contro negative **abili** | il problema difficile e quello vero, ma contaminato dall'artefatto |
| **densità appaiata** | sottoinsieme in cui le due firme hanno quantità d'inchiostro simile | dice se il modello si sta appoggiando alla quantità d'inchiostro invece che alla forma |

Le negative **casuali** sono due firme autentiche di persone diverse (falsificazione
"per caso": nessuno ha provato a imitare). Le negative **abili** sono una firma autentica
contro una falsificazione dello stesso firmatario, fatta da qualcuno che aveva
l'originale sotto gli occhi.

---

## 3. Le decisioni già prese

Ogni riga è una decisione **chiusa**: va rispettata, e se si vuole riaprirla va fatto
sapendo perché era stata presa. La colonna *dove* indica il documento che la argomenta
con i numeri.

| # | Decisione | Perché | Dove |
|---|---|---|---|
| 1 | Dataset **CEDAR**, non il dataset Kaggle individuato all'inizio | quello Kaggle ha etichette inaffidabili e provenienza non tracciabile | `analysis-and-proposal.md` §3–4 |
| 2 | **Verifica writer-independent a coppie**, non classificazione a 55 classi | generalizza a firmatari nuovi senza riaddestramento | `analysis-and-proposal.md` §2 |
| 3 | Split **per firmatario**, prima di costruire le coppie | altrimenti la stessa persona sta in train e in test: è leakage | `analysis-and-proposal.md` §6 |
| 4 | Preprocessing **per-immagine** con Otsu, ritaglio al bounding box, 128×256 | neutralizza l'artefatto di sessione e le 1.937 dimensioni originali distinte | `results/phase1-preprocessing.md` |
| 5 | La variante **binaria** è la rappresentazione principale | è l'unica in cui l'artefatto scende al caso (0,501) | `results/phase1-preprocessing.md` |
| 6 | **5 riferimenti** per firmatario, aggregazione per **massimo** | il massimo batte media e minimo su validation; il numero 5 è una scelta, misurata in E4 | `results/phase3-baseline.md`, `results/phase4-svm.md` |
| 7 | **Centraggio sul centroide** dell'inchiostro, su tela 192×384 | centrare ogni immagine equivale ad allineare ogni coppia; la tela più grande evita di tagliare inchiostro (fino al 13,6% nel primo tentativo) | `results/phase4-svm.md` |
| 8 | Feature in **due blocchi separati**: forma, e spessore/pressione | tenerli separati rende leggibile quanto contribuisce ciascuno; le feature di forma sono normalizzate per l'inchiostro totale | `results/phase3-shape-diagnostics.md` |
| 9 | **HOG ridotto a 32 componenti** con PCA | 648 colonne di HOG annegavano le 6 di spessore/pressione nel kernel RBF; scelto sulla CV di training, non su validation | `results/phase4-svm.md` |
| 10 | Rappresentazione della coppia: **\|f_a − f_b\|** più 3 misure calcolate sulla coppia | la differenza per dimensione funziona per feature interpretabili, non per descrittori densi: quelli entrano come somiglianza globale | `results/phase4-svm.md` |
| 11 | Cross validation **sui firmatari** (5 gruppi), non sulle coppie | sulle coppie la stessa immagine e lo stesso firmatario stanno in addestramento e in valutazione, e la dispersione fra fold (0,002 contro 0,042) descrive una stabilità che non c'è. **Il divario di AUC fra i due protocolli non va letto come la misura del leakage**: vedi la correzione in `results/consolidated-results.md` §7 | `results/consolidated-results.md` §7 |
| 12 | Al test vanno **due** modelli: Random Forest ed SVM, entrambi su entrambi i blocchi | la RF è migliore in tutte le condizioni; la SVM è il modello richiesto dal programma del corso | `results/phase4-svm.md` |
| 13 | Lo **scheletro** resta un controllo, non la rappresentazione principale | spessore e pressione sono segnale vero sullo scrivente: ridurre tutto a 1 px butterebbe informazione | `results/phase3-shape-diagnostics.md` |
| 14 | Le firme del gruppo si acquisiscono **tutte in una sola sessione** | è la condizione che elimina il confondimento di CEDAR e rende quel piccolo dataset capace di rispondere | `docs/implementation-plan.md` Fase 7 |
| 15 | La CNN vede la **maschera binaria centrata, 192×384**, la stessa immagine di HOG e della Fase 4, non l'uscita 128×256 della Fase 1 indicata nel piano | il confronto con la Random Forest deve cambiare il modello, non l'ingresso; il grigio porta ancora la sessione, lo scheletro butta lo spessore | `results/phase5-cnn.md` |
| 16 | L'epoca della CNN si sceglie su **7 firmatari di training** tenuti fuori, poi si riaddestra su tutti i 33; **non** su validation come diceva il piano | se l'epoca si sceglie sugli 11 firmatari di validation, l'EER della CNN su quegli stessi firmatari è ottimistico e il confronto con la Fase 4, i cui iperparametri vengono dalla CV sul training, non è alla pari | `results/phase5-cnn.md` |
| 17 | Il ramo della CNN ha una **BatchNorm** dopo ogni convoluzione, l'unica modifica alla rete del piano | senza, 59 canali su 128 dell'ultimo strato si spengono durante l'addestramento ("ReLU morte", misurato sulle immagini di training); la regola di adozione è stata fissata prima di vedere i numeri del secondo tentativo su validation | `results/phase5-cnn.md` |
| 18 | La CNN si addestra su **due piattaforme in parallelo**, il Mac (MPS) e una RTX 3070 (CUDA), **con lo stesso codice**, e le due strade si confrontano | la 3070 è circa tre volte più veloce; tenere anche il Mac permette di misurare quanto si spostano i numeri cambiando solo la macchina. Funzioni diverse per piattaforma renderebbero impossibile attribuire una differenza; ogni numero della CNN dichiara la macchina | `results/phase5-cnn.md` |
| 19 | Le reti, la CNN da zero e la ResNet-18 fine-tunata, vedono **solo la maschera binaria**, ed entrambe vanno al test. Il confronto a parità d'informazione si fa con una **Random Forest senza le due colonne di pressione**, che vede tutto ciò che si calcola dalla maschera. La Random Forest su entrambi i blocchi resta il modello principale | la Random Forest riceve anche due colonne di pressione calcolate sul grigio, la CNN no: il confronto CNN–RF cambiava insieme modello e informazione. Dare quelle colonne alla rete creerebbe un ibrido che mescola due domande e porta dentro la rete il dubbio sulla sessione di scansione. Su validation, a parità d'informazione, la CNN e la Random Forest sono vicine in combinata (EER 0,114 e 0,109): osservato, non testato. *Decisa il 2026-12-17, corretta il 2026-12-18*: la prima versione indicava come controllo la SVM e una Random Forest sul solo blocco forma, che vedono meno della CNN, perché quattro delle sei colonne del secondo blocco si calcolano dalla maschera | `results/phase5-cnn.md`, *Limiti*; `results/phase4-svm.md` |
| 20 | Si addestra una **ResNet-18 pre-addestrata su ImageNet e fine-tunata** sulle coppie di training, come rete siamese completa, senza SVM o Random Forest sopra, solo su CEDAR. È l'ultimo modello prima di aprire il test, con il protocollo fissato prima di addestrarla, in [`finetuned-resnet-protocol.md`](finetuned-resnet-protocol.md) (approvato il 2026-12-21) | risponde alla domanda lasciata dalla Fase 5: la CNN perde perché 33 firmatari non bastano a imparare le feature da zero? Una SVM o RF addestrata sulle feature della rete, sulle stesse coppie su cui la rete ha imparato, imparerebbe da feature ottimistiche; altri dataset renderebbero il confronto con la Random Forest non alla pari. *Decisa il 2026-12-17* | §5, proposta 2 |
| 21 | **Il test si apre con i modelli che esistono, e da qui non si addestra più niente.** Al test vanno dieci righe fissate prima, con la soglia scelta su validation e quattro confronti primari; E1 ed E3 non si fanno, E5 si limita ai due metodi senza apprendimento, E4 misura quanto aiutano più firme registrate. Protocollo in [`phase6-test-protocol.md`](phase6-test-protocol.md), approvato il 2026-12-23 | riaddestrare su training e validation insieme toglierebbe una soglia scelta su firmatari nuovi; la differenza fra un modello con e senza leakage non è una domanda che ci interessa. *Decisa il 2026-12-23* | piano, Fase 6 |

### Una sola eccezione alla regola del test set

Il test è stato aperto **una volta in Fase 3**, per produrre la tabella della baseline:
era la regola del piano in quel momento. Dalla Fase 4 in poi il test è chiuso e si
riapre in Fase 6, per tutti i modelli insieme. **Conseguenza pratica da non dimenticare
mai**: i numeri della Fase 3 sono su test, quelli della Fase 4 su validation, e
**non si confrontano fra loro**. Il confronto corretto è nella tabella della Fase 4, che
rimisura i comparatori senza apprendimento su validation.

---

## 4. Stato delle fasi

| Fase | Stato | Eseguita | Documento |
|---|---|---|---|
| 0 — Verifica del dataset | **fatta** | 2026-11-25 | [`cedar-inventory.md`](../results/cedar-inventory.md) |
| 1 — Preprocessing e split | **fatta** | 2026-11-25 | [`phase1-preprocessing.md`](../results/phase1-preprocessing.md) |
| 2 — Generazione delle coppie | **fatta** | 2026-11-25 | [`02-pairs.ipynb`](../notebooks/02-pairs.ipynb), [`pair-counts.csv`](../results/pair-counts.csv) |
| 3 — Baseline a soglia | **fatta**, su test | 2026-11-25 | [`phase3-baseline.md`](../results/phase3-baseline.md) + [`phase3-shape-diagnostics.md`](../results/phase3-shape-diagnostics.md) |
| 4 — Feature esplicite, SVM, Random Forest | **fatta**, su validation | 2026-11-27, rieseguita 2026-12-04 | [`phase4-svm.md`](../results/phase4-svm.md) |
| 5 — CNN a due rami | **fatta**, su validation | 2026-12-05 | [`phase5-cnn.md`](../results/phase5-cnn.md), [`04-cnn.ipynb`](../notebooks/04-cnn.ipynb) |
| 6 — Apertura del test ed esperimenti di metodo | protocollo approvato; controlli del Mac passati, test ancora chiuso | — | [`phase6-test-protocol.md`](phase6-test-protocol.md), [`phase6-test.md`](../results/phase6-test.md) |
| 7 — Acquisizione delle firme del gruppo | da fare | — | piano, Fase 7 |
| 8 — Demo con interfaccia grafica | da fare | — | piano, Fase 8 |
| 9 — Relazione | da fare | — | piano, Fase 9 |

### Dove siamo, in una frase

Il meglio che abbiamo, misurato **su validation**, è una Random Forest sui due blocchi di
feature con aggregazione per massimo: EER 0,086 combinata, 0,009 nella condizione pulita.
Il margine sul miglior metodo *senza* apprendimento è di 2,3 punti e su 11 firmatari
**non è statisticamente affermabile** tranne che nella condizione pulita. La CNN a due
rami della Fase 5 non la batte: 0,114 combinata e 0,044 pulita, affermabilmente peggiore
nella condizione pulita, e non distinguibile dal coseno di HOG. La stessa rete addestrata
su una RTX 3070 conferma queste conclusioni, ma sposta i singoli EER fino a 4,5 punti: per la
CNN un addestramento solo non basta. Con tre seed per macchina (2026-12-18) la combinata va
da 0,105 a 0,133, media 0,124 sul Mac e 0,116 sulla 3070, e cambiare seed e cambiare
macchina spostano i numeri dello stesso ordine di grandezza. Il confronto vero avviene in
Fase 6, sul test.

---

## 5. Proposte in valutazione, non ancora decise

Emerse dall'esame di due repository GitHub e di un video divulgativo sullo stesso
problema (ResNet50 pre-addestrato + PCA + SVM su 19.148 immagini, 96,4% dichiarato sul
test). **Nessuna di queste è approvata**: sono sul tavolo.

| # | Proposta | Costo | Argomento a favore | Argomento contro |
|---|---|---|---|---|
| 1 ✅ | *Eseguita il 2026-12-04, rivista il 2026-12-05*, [`frozen-resnet.md`](../results/frozen-resnet.md). Su maschera nativa tutti i 24 IC includono zero, come gli altri 8 con resize. I 4 IC nominali su 64 che escludono zero sono della SVM sul grigio, che aggiunge il canale dell'intensità ed è stata scelta sugli stessi firmatari. La rilettura ha trovato sette problemi nella prima versione e ritirato tre conclusioni sull'artefatto: il test usato, su descrittori di forma, non separa lo scanner dai tratti della falsificazione | fatta | — | — |
| 2 ✅ | *Approvata il 2026-12-17, da eseguire prima del test*: è la decisione 20, nella forma fine-tunata. In Fase 5, confrontare la **CNN scritta da noi** con una **ResNet-18 pre-addestrata** | medio | il confronto fra apprendimento da zero su 33 firmatari e transfer learning è un contenuto da relazione | raddoppia il lavoro della fase più costosa |
| 3 | Riprodurre il metodo del video (**immagine singola**, non coppie) su CEDAR, come Fase 6 aggiuntiva | medio | mostra *perché* i numeri altissimi che si leggono in rete su CEDAR sono gonfiati: quel metodo sfrutta l'artefatto di sessione e il leakage | rischia di sembrare una critica a terzi invece di un esperimento |
| 4 | Aggiungere un esito **"non so"** (astensione) alla demo di Fase 8 | basso | un sistema biometrico serio ha una zona di rifiuto; si vede bene negli screenshot | aggiunge un secondo parametro operativo da giustificare |
| 5 ✗ | *Non eseguita, decisa il 2026-12-17*: si tiene σ = 0 e il limite si dichiara in relazione. Il controllo sul coseno a σ = 0,5 non dà un guadagno affermabile (confermato dopo la correzione delle soglie `float32`), HOG dentro il vettore pesa poco (calo di AUC 0,004 per la RF), e rifare la Fase 4 non è proporzionato al progetto. **HOG su maschera sfocata**: ricalcolare HOG grossolano e fine dopo una sfocatura gaussiana leggera e rieseguire la Fase 4. Nasce da una misura del 2026-12-05: sulle maschere binarie HOG usa **4 orientazioni su 9** ([`hog-orientations.md`](../results/hog-orientations.md)) | medio: cambia le feature di tutta la Fase 4, σ va prefissato o scelto nella CV sul training | il controllo sul coseno a σ = 0,5 popola nove orientazioni; i quattro IC della differenza di EER includono zero | la sfocatura arrotonda i dettagli del tratto, e non è detto che migliori: il confronto va letto anche nella condizione pulita, dove la sessione non può agire |

La proposta 3 è la più interessante dal punto di vista della relazione, perché è un
esperimento di metodo e non un modello in più. La 1 è la più economica.

---

## 6. Debiti aperti

Cose note che non sono a posto. Vanno chiuse prima della relazione.

| # | Debito | Dove | Gravità |
|---|---|---|---|
| 1 | ✅ *Chiuso il 2026-12-04.* La tabella per sottoinsiemi di feature dell'artefatto, compresa la riga **"solo la media dei pixel: 0,973"**, è prodotta da `src.experiments.acquisition_artifact` in `results/acquisition-artifact-subsets.csv`. I cinque valori dell'esecuzione esplorativa si ritrovano identici alla terza cifra | `results/phase1-preprocessing.md` | chiuso |
| 2 | Dati del gruppo (anno, numero, nomi, matricole) ancora segnaposto | `README.md`, `docs/report-template.md` | media: serve alla consegna |
| 3 | La licenza d'uso di CEDAR non è dichiarata da nessuna parte nell'archivio: va dichiarata in relazione come provenienza + assenza di termini espliciti | `results/cedar-inventory.md` | media |
| 4 | Quattro domande aperte per il docente (metriche fuori programma, GUI e dipendenze, quante firme proprie, Colab ammesso) | piano, *Decisioni ancora aperte* | media: alcune cambiano la Fase 8 |
| 5 | La metrica della grid search è l'AUC **sulle coppie**, mentre il sistema decide **per query**: correlate ma non identiche | `results/phase4-svm.md`, *Limiti* | bassa: dichiarata |
| 6 | L'ablation di Fase 4 riusa gli iperparametri di `svm_shape` invece di rifare la griglia per ogni sottoinsieme | `results/phase4-svm.md`, *Limiti* | bassa: dichiarata |
| 7 | **Il confronto controllato fra protocolli non ha potenza sulle falsificazioni abili.** Eseguito nel nostro ambiente il 2026-12-04: +0,0072 di AUC con deviazione standard fra fold 0,0074, e sulle sole abili il t appaiato è 1,86, che non esclude lo zero. Il numero c'è, la sua stabilità no: cinque fold non bastano | `results/consolidated-results.md` §7 | media: va dichiarato, non serve rieseguirlo |
| 8 | ✅ *Chiuso il 2026-12-04 dalla pull request #1.* La PCA di HOG è stimata dentro ciascun fold. L'ottimismo valeva fra 0,0018 e 0,0093 di AUC sulle stime di CV, 0,0000 sul blocco senza HOG; prestazioni su validation e iperparametri scelti invariati | `src/experiments/classic_models.py`, `tests/test_cv_protocol.py` | chiuso |
| 9 | La colonna `share_not_better` di `phase4-bootstrap.csv` non è stabile fra esecuzioni: conta repliche a differenza esattamente nulla. EER e intervalli restano identici | `results/phase4-svm.md`, *Limiti* | bassa: dichiarata, non va citata |
| 10 | ✅ *Chiuso il 2026-12-17.* **Soglie e punteggi `float32`**: il calcolo delle soglie candidate lavorava nel tipo dei punteggi, e in `float32` poteva saltare la soglia giusta (EER 0,25 invece di 0 su tre punteggi separabili). Ora lavora in `float64`, con tre test di regressione. Rieseguiti tutti gli esperimenti: nessun numero pubblicato cambia | `src/evaluation/metrics.py`, `tests/test_metrics.py`; [`code-architecture.md`](code-architecture.md) §7 | chiuso |
| 11 | **Cache valide solo di nome**: `features.npz` e `centered_masks.npy` si riusano se il file esiste, anche se il preprocessing è stato rigenerato | `src/features/handcrafted.py`, `src/data/masks.py` | media: non ha toccato i risultati pubblicati; va legata all'impronta degli ingressi |
| 12 | **Dipendenza fra gruppi nel bootstrap**: 149 query di validation compaiono con più di un firmatario dichiarato (positive di un firmatario, negative casuali di un altro), quindi i gruppi ricampionati non sono del tutto indipendenti nelle condizioni con negative casuali | [`code-architecture.md`](code-architecture.md) §7 | media: da dichiarare come limite degli intervalli; effetto non misurato |

---

## 7. Come orientarsi fra i documenti

```
CLAUDE.md                        regole operative, per assistenti e per noi
README.md                        installazione, comandi, stato in due righe
docs/
├── project-context.md         QUESTO FILE — formulazione, decisioni, stato
├── glossary.md                 tutti i termini e gli acronimi
├── repository-map.md      quale file produce cosa, colonne dei CSV
├── implementation-plan.md  le dieci fasi: cosa resta da fare
├── analysis-and-proposal.md        perché il progetto è impostato così (6.500 parole)
└── report-template.md           il template della relazione fornito dal corso
results/
├── consolidated-results.md     TUTTI i numeri, con l'insieme su cui sono misurati
└── <una relazione per fase>     metodo e misure, fase per fase
```

**Ordine di lettura consigliato per chi arriva adesso**: questo file, poi
`consolidated-results.md`, poi il documento della fase che interessa. `analysis-and-proposal.md`
serve solo se bisogna capire *perché* una scelta di impostazione è stata fatta: è un
documento di progettazione, scritto prima del codice, e alcune sue previsioni sono state
corrette dai fatti (è detto dove).
