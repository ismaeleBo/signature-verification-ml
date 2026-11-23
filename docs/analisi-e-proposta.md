# Verifica di firme autografe — analisi e proposta progettuale

Nov 23, 2026 · @Ismaele

Raccomandazione: non usare il dataset Kaggle individuato, perche non contiene identita verificate dei firmatari e la sua stessa data card dichiara che un classificatore su singolo ritaglio va vicino al caso; costruire invece il progetto su CEDAR (55 firmatari, 24 autentiche e 24 falsificate ciascuno), formulato come verifica writer-independent a coppie, con baseline a feature esplicite + SVM confrontata con una CNN.

## 1. Il programma del corso e i vincoli del progetto

Il corso è tenuto da Giovanni Maria Farinella e Rosario Leonardi (DMI, Università di Catania) e il suo centro di gravità è il percorso regressione → classificazione → reti neurali → CNN, non il machine learning "classico". Lo stack dichiarato è Python 3.10 con Conda, Jupyter, NumPy/SciPy/Matplotlib/Pandas/SymPy e **PyTorch**; scikit-learn non è nello stack dichiarato ma viene usato nei laboratori per metriche e dataset di esempio (`sklearn.metrics`, `sklearn.datasets`).

### Vincoli espliciti del progetto

Da `Laboratorio fino a 23 Nov/Introduzione ai Laboratori di Machine Learning.pdf` e dal repository template indicato in quelle slide:

- Gruppi da 2–3 persone; il progetto **pesa il 50% del voto finale**; +2 punti bonus sul voto di laboratorio con almeno l'80% di presenze.
- Si parte dal template GitHub `leonardirosario97/unict-ml-year-x-group-x`, creando un repository **privato** rinominato `unict-ml-year-XX-group-XX` e aggiungendo il docente come collaboratore. Struttura prevista: `data/`, `docs/`, `media/`, `notebooks/`, `results/`, `src/`.
- Relazione in `docs/` (Markdown o PDF), **massimo 5000–6000 parole**, file multimediali in `media/`.
- Il template della relazione prevede, in ordine: Abstract, Introduzione, Dataset, Metodologia, Esperimenti, **Demo**, Conclusioni, Appendici, Riferimenti.

Due punti del template sono rilevanti per le scelte progettuali, e vanno letti come segnali di ciò che il docente si aspetta:

1. La sezione Dataset chiede esplicitamente di descrivere **"la parte di dati che il gruppo ha acquisito direttamente"**: come sono stati raccolti, con quali strumenti, quanti esempi, quali difficoltà. L'idea di aggiungere firme proprie non è un extra: è una voce del report.
2. La sezione Demo chiede di descrivere **l'interfaccia grafica** e di includere screenshot. Una demo minima sembra attesa, non opzionale. Il progetto di esempio riportato nelle dispense (classificatore di risonanze magnetiche) include infatti una demo con GUI.

### Argomenti: documentati, probabili, estensioni

| Argomento | Dove risulta | Stato |
| --- | --- | --- |
| Regressione lineare, logistica, polinomiale; discesa del gradiente, momentum, SGD | `Teoria/.../16102026`, `23102026`; lab1–lab3 | Documentato e svolto |
| Softmax, cross-entropy, entropia; classificazione multiclasse, OvA/OvO | `Teoria/.../26102026/Softmax.pdf`; lab3 | Documentato e svolto |
| Overfitting/underfitting, bias-variance, regolarizzazione, learning curves | `Teoria/.../26102026`; dispense cap. 5 e 1.11 | Documentato e svolto |
| k-fold cross validation + grid search per gli iperparametri | Dispense cap. 1.10.1 e 5.3.1 | Documentato (teoria), non visto nei lab |
| MLP, backpropagation, funzioni di attivazione | `Teoria/.../13112026/Neural Network.pdf`; lab4 | Documentato e svolto |
| Decision tree, pruning, Random Forest, Random Ferns | `Teoria/.../13112026`; dispense cap. 7–8 | Documentato (lezione del 13/11), nessun lab |
| SVM: margine, soft margin, duale, kernel trick | Dispense cap. 9; `Risorse Esterne/svm mit.pdf` | Documentato nelle dispense, **non** nelle slide che abbiamo |
| Ensemble: bagging, boosting, AdaBoost, stacking | Dispense cap. 10 | Documentato nelle dispense |
| CNN: convoluzione, pooling, dropout, data augmentation, transfer learning e fine-tuning | `Laboratorio/7-8 - cnn.pdf` (serie dell'anno precedente) | **Molto probabile ma non ancora svolto** quest'anno |
| LSTM/RNN | `Laboratorio/9 - LAB-LSTM.pdf`, `LSTM.pdf` | Probabile, non pertinente al nostro problema |
| Precision, recall, F1, matrice di confusione | Codice dei lab (`confusion_matrix` in lab5, `sklearn.metrics` in lab6 e 7-8) e report del progetto di esempio | Usato in pratica, non nelle slide teoriche disponibili |
| ROC/AUC | Nessuna occorrenza nei materiali | Estensione (la "REC curve" al cap. 3.8.1 riguarda la regressione) |
| FAR, FRR, EER | Nessuna occorrenza | Estensione |
| HOG, LBP, descrittori di texture | Nessuna occorrenza didattica | Estensione |
| k-NN, PCA | Nessuna occorrenza | Estensione |
| Reti siamesi, contrastive/triplet loss | Nessuna occorrenza | Estensione significativa |

La serie di laboratori di quest'anno si ferma a lab4 (MLP) alla data del 23 novembre. La serie dell'anno precedente, presente nella stessa cartella, arriva a CNN (lab 7–8) e LSTM (lab 9), e nella cartella `8scenes` sono già presenti le etichette del dataset di scene usato per costruire un `Dataset` PyTorch personalizzato. È quindi ragionevole assumere che CNN e caricamento di dataset di immagini propri saranno coperti; va però assunto come ipotesi, non come fatto.

Le tracce d'esame in `Esami/scritto_2020_2021.txt` confermano la direzione: backpropagation con pseudocodice, CNN (filtri, attivazioni, pooling, fine tuning), overfitting nella regressione logistica e nelle CNN, MLP/softmax/cross-entropy.

Un avvertimento sulle fonti: `Machine-Learning.pdf` sono appunti di studenti (Galiano e Trovato, CC BY-SA, A.A. 2025/2026) e si dichiarano riferiti al corso di laurea **triennale** L-31, mentre questo è un corso di LM al terzo semestre. I docenti coincidono con quelli delle slide di laboratorio, quindi l'insegnamento è lo stesso, ma il programma esatto va confermato. Inoltre `MachineLearning-2025.pdf` e `Machine Learning 2023.pdf` non sono stati estraibili in modo affidabile (font senza mappatura Unicode): il loro contenuto non è stato usato in questa analisi.

## 2. Che problema stiamo risolvendo

La scelta decisiva del progetto non è l'algoritmo: è la formulazione. "Riconoscere una firma falsificata" ammette almeno quattro problemi diversi, con dati, addestramento e valutazione non interscambiabili.

**A — Classificazione binaria su immagine singola.** Input: una firma. Output: autentica o falsa. È la formulazione più semplice da implementare ed è anche quella **mal posta**: senza sapere di chi dovrebbe essere la firma, "falsa" non è una proprietà dell'immagine. La mia firma è autentica; la stessa immagine presentata come firma di un'altra persona è una falsificazione. Un modello addestrato così non può imparare la falsificazione: impara al massimo artefatti correlati (tratto più lento e incerto nei falsi abili, inchiostro, pressione, condizioni di acquisizione). Un'accuracy alta qui è un sintomo, non un risultato.

**B — Verifica a coppie.** Input: una firma in questione **più una o più firme di riferimento** dello stesso presunto firmatario. Output: stessa mano o no. È il problema reale: è così che funziona un controllo in banca, e corrisponde a come la letteratura definisce *offline signature verification*. Il modello riceve un confronto, non un'immagine isolata.

**C — Writer-dependent (WD).** Un modello per ogni firmatario, addestrato sulle sue firme autentiche (e, se disponibili, sulle falsificazioni mirate). Realistico in un contesto bancario, ma con pochi campioni per persona (24 in CEDAR) e tanti modelli da addestrare e valutare. Didatticamente insegna poco sulla generalizzazione.

**D — Writer-independent (WI).** Un unico modello che decide "stessa mano / mani diverse" su una coppia, addestrato su un insieme di firmatari e **valutato su firmatari mai visti**. È la formulazione più interessante dal punto di vista metodologico, perché la domanda sperimentale diventa esplicitamente *generalizza a persone nuove?*.

### La formulazione che propongo

**Verifica writer-independent a coppie (B + D).** Il dataset di firme per firmatario viene trasformato in un dataset di coppie etichettate:

- coppia **positiva**: due firme autentiche dello stesso firmatario → etichetta "stessa mano";
- coppia **negativa — falsificazione abile**: una firma autentica e una falsificazione mirata dello stesso firmatario → "mani diverse";
- coppia **negativa — falsificazione casuale**: una firma autentica e una firma autentica di un *altro* firmatario → "mani diverse".

Questa struttura ha tre vantaggi concreti. Primo, elimina il problema concettuale di A. Secondo, permette di valutare separatamente il caso facile (falsificazione casuale) e quello difficile (falsificazione abile), che è esattamente la distinzione usata in letteratura e rende i risultati raccontabili. Terzo, trasforma 2.640 immagini in decine di migliaia di coppie, cosa che aiuta con dataset piccoli.

### Le difficoltà metodologiche da cui difendersi

- **Identità del firmatario come scorciatoia.** Se lo stesso firmatario appare in training e in test, il modello può memorizzare "com'è fatta" la sua firma invece di imparare a confrontare. Lo split va fatto **per firmatario**, non per immagine.
- **Artefatti di acquisizione.** Se autentiche e falsificazioni fossero state raccolte, scansionate o fotografate in condizioni diverse, il modello può classificare la condizione invece del contenuto. In CEDAR autentiche e falsificazioni sono state raccolte nello stesso protocollo, il che riduce il rischio; in dataset raccolti via crowdsourcing il rischio è alto.
- **Il modello che impara l'identità invece della differenza.** Una CNN che riceve le due immagini concatenate può risolvere molte coppie riconoscendo lo stile del firmatario più che misurando la discrepanza. Il controllo è valutare su firmatari nuovi e confrontare con una baseline che, per costruzione, può solo misurare una differenza.
- **Simmetria delle coppie.** La decisione deve essere invariante all'ordine: se `(a, b)` è "stessa mano", lo è anche `(b, a)`. Rappresentazioni come il valore assoluto della differenza delle feature lo garantiscono per costruzione; una concatenazione no, e va gestita con data augmentation sull'ordine.
- **Coppie e indipendenza statistica.** Le coppie non sono campioni indipendenti: la stessa immagine compare in molte coppie. Non è un errore in sé, ma significa che l'unità su cui si fa lo split è il firmatario, e che gli intervalli di confidenza calcolati sulle coppie sono ottimistici.

## 3. Il dataset Kaggle individuato: non è adatto

Parliamo di [tienen/handwritten-signature-verification](https://www.kaggle.com/datasets/tienen/handwritten-signature-verification). Ho letto la data card, non ho scaricato i dati (2 GB): tutto ciò che segue è quanto la pagina **dichiara**, non quanto ho verificato sui file.

### Cosa dichiara la pagina

| Proprietà | Valore dichiarato |
| --- | --- |
| Origine | Raccolta COMPTECH2022 / Toloka.ai, team "WhoSigned?"; caricata da Zack Pashkin, aggiornata 5 anni fa |
| Ritagli di firme | 5.648 totali: 2.913 `real`, 2.735 `forged` |
| Gruppi di provenienza | 524 "source sheet" (fogli fotografati): 272 sotto `real`, 252 sotto `forged` |
| Firmatari | **Non noti.** La pagina dice esplicitamente che un source sheet non va assunto come identità verificata di un firmatario |
| Etichette | Solo a livello di cartella: `real` / `forged` |
| Metadati | `assignments_07-02-2022.tsv`, export della piattaforma di crowdsourcing: URL di riferimento, id di task e di assignment, verdetto di accettazione. La pagina avverte che i task id **non sono** id di firmatari e che il verdetto di accettazione non stabilisce l'autenticità |
| Formato | Fotografie di fogli + ritagli individuali, JPEG, risoluzione non dichiarata, qualità eterogenea |
| Split ufficiale | Nessuno |
| Bilanciamento | Sostanzialmente bilanciato (52% / 48%) |
| Licenza | CC0-1.0, pubblico dominio |

### Perché va scartato

Il problema non è la dimensione né la licenza, che sono buone. È che **mancano le identità dei firmatari**, e senza di esse la formulazione corretta del problema (sezione 2) è impossibile: non si possono costruire coppie di riferimento, non si può fare uno split per firmatario, non si può parlare di writer-independent. Resta solo la formulazione A, quella mal posta.

E su quella formulazione la data card stessa è esplicita. Due affermazioni, entrambe dell'autore della pagina:

- "Un classificatore che predice real o forged per un singolo ritaglio è un compito diagnostico diverso. Non riportatene il punteggio come un risultato di verifica di firme."
- Il notebook di riferimento, con split che tengono insieme i ritagli dello stesso foglio, ottiene prestazioni **vicine al caso** su fogli non visti.

Tradotto: su questo dataset un classificatore binario su immagine singola, valutato correttamente, non funziona. Qualunque accuracy alta che ottenessimo sarebbe prodotta da leakage — ritagli dello stesso foglio divisi tra train e test — e ce ne accorgeremmo (o peggio, non ce ne accorgeremmo) solo in sede d'esame. Non ho verificato indipendentemente questa affermazione, ma è un avvertimento dell'autore contro il proprio dataset: trattarlo come attendibile è la scelta prudente.

Un ulteriore problema: non è dichiarato il **tipo di falsificazione**. In una raccolta via crowdsourcing è plausibile che molte "forged" siano imitazioni rapide, di qualità variabile e senza un protocollo uniforme. Senza quella informazione non si può nemmeno impostare l'esperimento interessante (falsificazione casuale contro abile).

**Verdetto.** Il dataset è utilizzabile, al massimo, come insieme aggiuntivo per un test di robustezza fuori distribuzione, ed è un ottimo esempio da citare nella relazione per mostrare che il gruppo ha valutato criticamente i dati prima di usarli. Come dataset principale, no.

## 4. Dataset alternativi

Il requisito da cui dipende tutto: le immagini devono essere **organizzate per firmatario**, con autentiche e falsificazioni mirate separate. Tutte le alternative sotto lo sono. Anche qui ho letto le data card e la letteratura, non ho scaricato i dati.

| Dataset | Firmatari | Per firmatario | Dimensione | Licenza | Nota |
| --- | --- | --- | --- | --- | --- |
| **CEDAR** (Univ. at Buffalo) | 55, scrittura latina | 24 autentiche + 24 falsificate | 2.640 immagini, \~250 MB | Da verificare (vedi sotto) | Lo standard della letteratura; falsificazioni prodotte con protocollo esplicito |
| **BHSig260-Bengali** | 100 | 24 autentiche + 30 falsificate | 5.400 immagini | Da verificare | Scrittura bengalese |
| **BHSig260-Hindi** | 160 | 24 autentiche + 30 falsificate | 8.640 immagini | Da verificare | Scrittura hindi |
| **ICDAR SigComp 2011** (olandese) | \~10 train / \~54 test | variabile | \~315 MB nel mirror Kaggle | Mirror dichiarato CC0, originale con termini propri | Ha uno **split ufficiale** della competizione |
| **GPDS-960 / GPDS Synthetic** | 881 / 4.000 | 24 + 30 | grande | Richiede accordo di licenza firmato con l'università | Il più usato in letteratura, ma i tempi di autorizzazione non sono compatibili con un progetto di corso |

### Da dove prenderli

- CEDAR, BHSig260-Bengali e BHSig260-Hindi sono tutti e tre in [ishanikathuria/handwritten-signature-datasets](https://www.kaggle.com/datasets/ishanikathuria/handwritten-signature-datasets), con struttura a cartelle per firmatario. Il pacchetto completo è però 4,17 GB: se serve solo CEDAR conviene cercare una copia più contenuta (esiste un mirror su Hugging Face sotto il nome `individuality-of-handwriting`, \~252 MB per 2.640 esempi) oppure scaricare il pacchetto una volta e tenere solo la cartella CEDAR.
- ICDAR SigComp 2011 è in [robinreni/signature-verification-dataset](https://www.kaggle.com/datasets/robinreni/signature-verification-dataset), con cartelle `NNN` (autentiche) e `NNN_forg` (falsificate) e file CSV di coppie pre-costruite.
- È da evitare [akashgundu/signature-verification-dataset](https://www.kaggle.com/datasets/akashgundu/signature-verification-dataset): struttura adeguata (686 firmatari × 10 + 10, 103 MB) ma licenza dichiarata "Unknown" e provenienza non documentata.

### Sulle licenze, da chiarire prima di iniziare

Questo è un punto su cui non posso dare una risposta definitiva e che vale la pena verificare, anche perché il corso include un seminario su *Data and AI Law*. I mirror Kaggle di CEDAR e BHSig260 dichiarano "Other (specified in description)" e la descrizione rimanda solo ai lavori originali; il mirror di ICDAR 2011 dichiara CC0, ma chi carica un mirror non può cambiare la licenza dell'originale. Per un uso didattico interno, con citazione delle fonti originali nella relazione, il rischio è basso; è comunque corretto citare i lavori originali (CEDAR: Kalera, Srihari, Xu; BHSig260: Pal et al.; SigComp 2011: Liwicki et al.) e non ridistribuire i dati nel repository del gruppo. Il `.gitignore` del template serve anche a questo: i dati stanno in `data/`, non su GitHub.

### La scelta

**CEDAR come dataset principale.** È piccolo (si addestra su CPU o su una GPU Colab in minuti), è scrittura latina come le firme che il gruppo può raccogliere, ha 55 firmatari — abbastanza per uno split per firmatario con tre insiemi, non tanti da rendere pesante la gestione — ed è il benchmark più citato, quindi i risultati sono confrontabili con la letteratura.

**BHSig260-Hindi come secondo dataset, opzionale ma di grande valore didattico.** Permette un esperimento che rende il progetto interessante senza aumentare la complessità del modello: addestrare su CEDAR (latino) e testare su Hindi. Se il modello regge, ha imparato a confrontare tratti; se crolla, ha imparato caratteristiche della scrittura latina. È un risultato pubblicabile nella relazione in entrambi i casi, e si spiega in due frasi all'esame.

Una cautela su CEDAR che va detta: in letteratura molti lavori riportano risultati molto alti su CEDAR, e parte di questo è attribuito alla relativa facilità del dataset. Non è un problema per noi — l'obiettivo è la correttezza metodologica, non battere lo stato dell'arte — ma significa che vale la pena non vantare numeri assoluti, e confrontarli con il test cross-script.

## 5. Gli approcci possibili

### Preprocessing (comune a tutti gli approcci)

Questa parte è identica per ogni modello e va decisa una volta sola, perché è anche la principale fonte di leakage involontario (sezione 6):

1. Conversione in scala di grigi.
2. Binarizzazione con soglia di Otsu, per separare tratto e fondo.
3. Ritaglio al bounding box del tratto, così che la posizione della firma sul foglio non conti.
4. Ridimensionamento a una dimensione fissa (es. 150×220 o 96×192) con conservazione delle proporzioni e padding.
5. Inversione, se serve, perché il tratto sia il segnale e il fondo lo zero.

Il punto 3 è piccolo ma importante: senza ritaglio, parte della discriminazione può venire da dove la persona ha appoggiato la penna, che non è una proprietà della firma.

### Gli approcci, confrontati

| Approccio | Come funziona nel nostro caso | Argomenti del corso che applica | Cosa richiede in più | Costo computazionale | Interpretabilità |
| --- | --- | --- | --- | --- | --- |
| **Baseline banale** | Soglia su una sola distanza (es. distanza euclidea tra immagini binarizzate allineate) | Nessuno, è il riferimento "senza apprendimento" | Niente | Trascurabile | Massima |
| **Feature esplicite + SVM a coppie** | Per ogni firma un vettore di feature (geometriche + HOG); per ogni coppia il vettore differenza in valore assoluto; una SVM decide | SVM (margine, soft margin, kernel), regolarizzazione, grid search con k-fold, bias-variance | HOG (estensione contenuta: una funzione di `skimage`, concetto spiegabile in tre righe) | Minuti su CPU | Alta: si possono mostrare i pesi, confrontare sottoinsiemi di feature, fare ablation |
| **Feature esplicite + Random Forest** | Stesso input, Random Forest al posto della SVM | Decision tree, impurità, bagging, Random Forest (lezione 13/11) | Niente | Minuti su CPU | Alta: feature importance direttamente interpretabile |
| **Feature esplicite + k-NN** | Classifica la coppia in base alle coppie più simili | Nessuno documentato | k-NN | Minuti | Media |
| **MLP sul vettore differenza** | Lo stesso vettore differenza dato a un MLP invece che a una SVM | MLP, backpropagation, cross-entropy, dropout, overfitting — tutto il nucleo del corso | Niente | Minuti su CPU | Media |
| **CNN a due rami (siamese) con pesi condivisi** | Le due immagini passano per la stessa CNN, si confrontano i due embedding, un classificatore decide | CNN, convoluzione, pooling, dropout, data augmentation, transfer learning | Il concetto di pesi condivisi; con `BCELoss` sulla differenza degli embedding **non** serve la contrastive loss | Decine di minuti su GPU Colab | Bassa, mitigabile con Grad-CAM o visualizzazione degli embedding |
| **CNN pre-addestrata come feature extractor** | ResNet-18 congelata estrae feature da ogni firma, poi differenza assoluta e SVM/MLP | Transfer learning (lab 7-8), lo stesso schema del progetto di esempio nelle dispense | Niente oltre al lab | Pochi minuti (estrazione una volta sola, poi CPU) | Media |
| **Contrastive/triplet loss, reti siamesi "da paper"** | Embedding addestrato con margine, decisione per distanza | CNN | Contrastive o triplet loss, strategie di mining dei campioni | Alto | Bassa |

### Cosa consiglio e cosa lascerei fuori

**Tre modelli, non otto.** La baseline banale (per avere un pavimento), feature esplicite + SVM (il modello "classico", massimamente interpretabile, che usa SVM e grid search), e una CNN a due rami con pesi condivisi (il modello "moderno", che usa il nucleo del corso). Opzionalmente, sostituire o affiancare la SVM con Random Forest costa quasi nulla e permette di applicare la lezione del 13/11 e di mostrare la feature importance.

**Perché la CNN è giustificata e non è complessità gratuita.** Non è solo che "va meglio": il corso è costruito intorno a reti neurali e CNN, le tracce d'esame sono su backpropagation e CNN, il laboratorio arriverà lì. Un progetto di questo corso senza una rete neurale sarebbe un progetto fuori programma. La parte da contenere è l'architettura: una CNN piccola scritta a mano, nello stile di `MiniAlexNet` del lab 7-8, è più difendibile all'esame di una ResNet importata.

**Cosa lascerei fuori.** Contrastive e triplet loss: aggiungono un concetto nuovo (il margine nello spazio degli embedding, le strategie di mining) senza cambiare la natura del risultato, e sono difficili da difendere se non studiati bene. k-NN e PCA: non sono nel programma documentato e non aggiungono nulla di raccontabile qui. Ensemble e boosting: interessanti come estensione tardiva (sommare i punteggi di SVM e CNN è uno stacking banale e applica il capitolo 10), non come obiettivo.

### Dettaglio: le feature esplicite

Per la baseline interpretabile userei due blocchi, da valutare anche separatamente in un'ablation:

- **Geometriche e statistiche**, calcolabili con NumPy in poche righe: rapporto d'aspetto del bounding box, densità di tratto (frazione di pixel di inchiostro), centroide normalizzato, momenti centrali del secondo ordine, numero di componenti connesse, spessore medio del tratto, profili di proiezione orizzontale e verticale.
- **HOG** (istogrammi di gradienti orientati) su griglia fissa, che cattura la distribuzione locale delle direzioni del tratto. È un'estensione del programma, ma piccola e spiegabile: un istogramma delle direzioni dei bordi per ogni cella dell'immagine.

Il passaggio chiave è la rappresentazione della coppia: dati i vettori `f_a` e `f_b`, si usa `|f_a − f_b|`. È la *dichotomy transformation* usata nella letteratura writer-independent, è simmetrica per costruzione, e trasforma un problema con molte classi (una per firmatario) in un problema binario, che è esattamente ciò che il corso insegna a risolvere.

## 6. Strategia sperimentale

Questa è la parte del progetto che vale più di qualunque modello. Un'accuracy del 99% ottenuta con uno split sbagliato è un errore; un'accuracy dell'85% con un protocollo pulito è un risultato.

### Lo split: per firmatario, e in quest'ordine

Con i 55 firmatari di CEDAR, una divisione ragionevole è 33 / 11 / 11 (60/20/20), fissata con un seed e **salvata su file** in `data/splits/`:

| Insieme | Firmatari | Serve a |
| --- | --- | --- |
| Train | 33 | Addestrare i modelli |
| Validation | 11 | Scegliere iperparametri, soglia di decisione, early stopping |
| Test | 11 | Una sola valutazione finale, a scelte congelate |

La regola non negoziabile: **nessun firmatario appare in due insiemi**. Ne segue che nessuna coppia può attraversare il confine: le coppie si costruiscono *dentro* ciascun insieme, dopo lo split, mai prima.

Il numero di coppie che ne risulta: per un firmatario con 24 autentiche e 24 falsificazioni, le coppie positive sono C(24,2) = 276 e le negative con falsificazione abile 24×24 = 576. Su 33 firmatari sono circa 9.100 positive e 19.000 negative abili, più quante negative casuali si vuole campionare. È più che sufficiente, e conviene **sottocampionare** per bilanciare invece di generare tutto.

### Prevenire il data leakage

I punti in cui si infiltra, in ordine di probabilità:

1. **Statistiche di normalizzazione calcolate su tutto il dataset.** Media e deviazione standard dei pixel, o lo scaler delle feature, vanno stimati **solo sul training set** e poi applicati a validation e test. È l'errore più comune e il più facile da evitare: un oggetto scaler addestrato una volta e riusato.
2. **Selezione delle feature o della soglia sul test set.** La soglia di decisione, cioè il punto in cui il punteggio diventa "falsa", è un iperparametro: si scegli sul validation set, mai sul test.
3. **Coppie costruite prima dello split.** Se si generano tutte le coppie e poi si divide casualmente, la stessa immagine finisce in train e in test. Questo da solo porta l'accuracy vicino al 100% e rende il risultato privo di significato.
4. **Duplicati.** Vale la pena un controllo di hash sulle immagini prima di tutto il resto, per escludere che la stessa immagine compaia due volte con nomi diversi.
5. **Il test set guardato troppe volte.** Se si valuta sul test a ogni iterazione, lo si trasforma in un validation set. Una regola semplice: il test si tocca una volta, alla fine, e si riporta anche quante volte lo si è toccato.

### Gestire lo sbilanciamento

In questa formulazione lo sbilanciamento è una scelta, non un dato: decidiamo noi quante coppie positive e negative generare. Propongo di tenere il training set bilanciato 1:1 per sottocampionamento, e di valutare su tre insiemi di test separati invece di uno solo:

- coppie positive contro negative **casuali** (il caso facile);
- coppie positive contro negative con **falsificazione abile** (il caso difficile);
- un insieme misto con proporzione dichiarata.

Riportare i tre separatamente è più informativo di qualunque metrica aggregata e mostra esplicitamente dove il sistema fallisce.

### Selezione del modello

- Per SVM e Random Forest: **grid search con k-fold cross validation**, esattamente la procedura del capitolo 5.3.1 delle dispense — ma con il k-fold applicato **sui firmatari del training set**, non sulle coppie. È un dettaglio che vale la pena far notare nella relazione, perché mostra di aver capito la differenza tra l'unità statistica e il campione.
- Per la CNN: k-fold è troppo costoso. Un singolo validation set, curve di loss e accuracy per epoca (come nei lab), early stopping sul validation, e una tabella degli iperparametri provati.

### Metriche

Sempre: **accuracy, precision, recall, F1 e matrice di confusione**, che sono le metriche usate nei laboratori e nel progetto di esempio delle dispense. Con la convenzione dichiarata di quale classe è positiva, perché "recall" cambia significato a seconda della scelta.

In più, e qui c'è una decisione da prendere: nella verifica biometrica si usano **FAR** (falsi accettati: falsificazioni accettate come autentiche), **FRR** (falsi respinti: firme autentiche rifiutate) ed **EER** (il punto in cui FAR = FRR). Sono una ridenominazione di 1−precision e 1−recall nel linguaggio del dominio, richiedono zero matematica nuova, e rendono il progetto riconoscibile come lavoro di verifica di firme. Nessuna di queste metriche compare nei materiali del corso. La mia proposta: riportare le metriche standard come metriche principali, e **aggiungere FAR/FRR/EER con la curva al variare della soglia** come sezione dedicata, spiegando in tre righe cosa sono e perché in questo dominio FAR e FRR hanno costi diversi (accettare una firma falsa in banca costa più che rifiutare una vera). È il contributo che distingue il progetto da un classificatore di immagini generico, al costo di mezza pagina di relazione.

ROC e AUC: utili perché il modello produce un punteggio continuo e la soglia è libera, ma non documentati nel corso. Se si riporta la curva FAR/FRR, la ROC è ridondante; la terrei come eventuale grafico in appendice.

### Gli esperimenti che rendono il progetto interessante

In ordine di rapporto tra valore didattico e costo:

1. **Baseline banale → feature+SVM → CNN.** Tre righe in una tabella che mostrano che ogni passo di complessità è giustificato da un guadagno misurato. Se la CNN non batte la SVM, è un risultato onesto e interessante da discutere, non un fallimento.
2. **Il confronto split corretto / split sbagliato.** Addestrare una volta con split per firmatario e una volta con split casuale sulle coppie, e mostrare il salto di accuracy. È l'esperimento che dimostra all'esame di aver capito il leakage, costa un'ora di lavoro, e vale più di qualunque modello aggiuntivo. Lo metterei nella relazione in evidenza.
3. **Falsificazione casuale contro abile.** Quanto si degrada passando dal caso facile al difficile.
4. **Generalizzazione cross-script.** Addestrare su CEDAR, testare su BHSig260-Hindi.
5. **Ablation sulle feature.** Solo geometriche, solo HOG, entrambe.
6. **Numero di firme di riferimento.** Decidere su una singola firma di riferimento contro la media del punteggio su 3 o 5 riferimenti. È la configurazione realistica di un sistema bancario e di solito migliora sensibilmente i risultati.
7. **Le nostre firme come test finale.** Raccogliere firme del gruppo (autentiche e falsificazioni reciproche) e testare il modello addestrato su CEDAR, senza riaddestrare. Copre la voce "Acquisizione del dataset" del template, è l'esperimento più onesto sulla generalizzazione, e produce gli screenshot più convincenti per la demo.

## 7. La pipeline, in ordine

![Pipeline sperimentale: lo split per firmatario viene prima di tutto il resto](../media/pipeline-sperimentale.png)

*Pipeline sperimentale — 4 stadi, 3 insiemi.*

L'ordine delle colonne è il contenuto del diagramma: si divide prima per firmatario, si costruiscono le coppie solo dopo e solo dentro ciascun insieme, e lo scaler viene stimato unicamente sulle coppie di training e poi applicato alle altre due. Invertire due di questi passaggi produce leakage senza che nulla nel codice segnali un errore.

La colonna di destra chiarisce a cosa serve ciascun insieme: il training fa le curve di loss, il validation decide iperparametri e soglia, il test si usa una volta sola a scelte congelate.

## 8. Proposta: minima, consigliata, estensioni

### Versione minima (sufficiente per un esame, se fatta bene)

CEDAR, verifica writer-independent a coppie, split per firmatario 33/11/11. Due modelli: baseline a soglia e feature esplicite + SVM con grid search. Metriche: accuracy, precision, recall, F1, matrice di confusione, valutate separatamente su falsificazioni casuali e abili. Un notebook, codice in `src/`, relazione secondo il template, demo minima da riga di comando o notebook che prende due immagini e risponde.

Questa versione è già difendibile perché la formulazione è corretta e il protocollo è pulito. Il suo limite: non usa reti neurali, che sono il cuore del corso.

### Versione consigliata

La minima, più:

1. **Una CNN a due rami con pesi condivisi**, architettura piccola scritta a mano nello stile del lab 7-8, addestrata sulle stesse coppie. Terzo modello nella tabella di confronto.
2. **L'esperimento sul leakage**: la stessa CNN addestrata con split casuale sulle coppie, per mostrare il divario. È il pezzo che rende la relazione una relazione di metodo e non un resoconto di addestramento.
3. **FAR, FRR, EER** con la curva al variare della soglia, e una frase sul perché in questo dominio i due errori non hanno lo stesso costo.
4. **Firme raccolte dal gruppo** (3 persone × circa 10 autentiche, più falsificazioni reciproche) usate come test set aggiuntivo, senza riaddestramento. Copre la voce "Acquisizione del dataset" del template.
5. **Una demo** con interfaccia minima: due immagini caricate, il punteggio di somiglianza, la decisione rispetto alla soglia scelta sul validation. Gradio o Streamlit bastano, ma anche un notebook con widget va bene; l'importante sono gli screenshot in `media/`.
6. **Confronto con il numero di riferimenti**: decisione su una firma di riferimento contro la media su 3 o 5.

### Estensioni facoltative, solo dopo che il resto funziona

- **Test cross-script** su BHSig260-Hindi: la più interessante del gruppo e la più economica (nessun nuovo addestramento, solo una valutazione su dati diversi).
- **Random Forest** al posto della SVM, con la feature importance come analisi.
- **CNN pre-addestrata congelata** (ResNet-18 da torchvision) come estrattore di feature, confrontata con la CNN addestrata da zero. Replica lo schema del progetto di esempio nelle dispense.
- **Grad-CAM** o visualizzazione t-SNE degli embedding, per mostrare su cosa guarda il modello.
- **Stacking** dei punteggi di SVM e CNN, che applica il capitolo 10 delle dispense con poche righe di codice.

Quello che **non** proporrei nemmeno come estensione: contrastive o triplet loss, architetture profonde importate, tuning estensivo. Il rapporto tra lavoro e punti guadagnati all'esame è sfavorevole, e nessuna di queste cose risponde a una domanda che la relazione si sta ponendo.

## 9. Piano di realizzazione

Otto fasi in ordine di dipendenza. Nessuna stima numerica di prestazioni: i risultati attesi sono descritti come forma, non come valore.

| Fase | Obiettivo | Output in repository | Rischio principale |
| --- | --- | --- | --- |
| 1. Verifica dei dati | Scaricare CEDAR, contare immagini e firmatari, controllare duplicati per hash, guardare un campione a occhio | Notebook di audit, tabella di statistiche | Il mirror scelto non corrisponde alla descrizione; si verifica prima di scrivere codice |
| 2. Split e protocollo | Fissare lo split per firmatario con un seed, salvarlo su file, scrivere la funzione che genera le coppie **dentro** un insieme | `data/splits/*.json`, modulo `src/pairs.py` | Costruire le coppie prima dello split; è l'errore che invalida tutto |
| 3. Preprocessing | Grigi, Otsu, ritaglio al bounding box, resize con padding; visualizzare prima e dopo | Modulo di preprocessing, figure per la relazione | Parametri diversi tra train e test; va parametrizzato una volta sola |
| 4. Baseline a soglia | Distanza su immagini allineate, soglia scelta sul validation | Prima riga della tabella dei risultati | Nessuno; serve proprio come pavimento |
| 5. Feature + SVM | Feature geometriche e HOG, vettore `\|f_a − f_b\|`, grid search con k-fold sui firmatari | Seconda riga della tabella, ablation sulle feature | Scaler stimato su tutto il dataset |
| 6. CNN a due rami | Rete piccola, pesi condivisi, curve di loss per epoca, early stopping sul validation | Terza riga, curve di addestramento | Tempo di addestramento; si contiene riducendo risoluzione e numero di coppie |
| 7. Analisi | Metriche complete, matrici di confusione, FAR/FRR/EER, esperimento sul leakage, casuale contro abile | Tabelle e grafici in `results/` | Toccare il test set più di una volta |
| 8. Firme proprie, demo, relazione | Raccolta delle firme del gruppo, test senza riaddestramento, demo con screenshot, stesura | `media/`, `docs/report.md` | Lasciare la relazione all'ultimo: è il 50% del voto ed è lunga 5000–6000 parole |

### Risultati attesi, come forma

- La baseline a soglia dovrebbe distinguere bene le falsificazioni **casuali** e male quelle **abili**: è esattamente ciò che rende leggibile la differenza tra i due casi.
- I modelli appresi dovrebbero migliorare soprattutto sul caso abile. Se non lo fanno, il risultato è che le feature scelte non catturano ciò che distingue una buona imitazione, ed è una conclusione da scrivere, non da nascondere.
- Lo split casuale sulle coppie dovrebbe produrre metriche vistosamente migliori di quello per firmatario. Quel divario è il risultato più importante del progetto.
- Sulle firme raccolte dal gruppo le prestazioni saranno plausibilmente peggiori che su CEDAR, per differenze di acquisizione (telefono invece di scanner, carta diversa, penna diversa). Anche questo è un risultato, e la relazione può discuterne le cause.

### Divisione del lavoro in un gruppo da tre

Le fasi 1–3 sono condivise e vanno fatte insieme, perché da lì dipende tutto. Poi: una persona sulla pipeline a feature esplicite e SVM, una sulla CNN, una sulla valutazione, la demo e la raccolta delle firme. La relazione si scrive a tre, una sezione a testa, con una revisione incrociata.

## 10. Criticità e decisioni ancora aperte

### Da verificare prima di scrivere codice

1. **Il contenuto reale di CEDAR nel mirror scelto.** Numero di immagini, struttura delle cartelle, formato, risoluzione, presenza di duplicati. Tutto ciò che ho scritto su CEDAR viene da data card e letteratura, non dai file.
2. **Le licenze dei mirror.** Vedi sezione 4. Vale una verifica, e nel dubbio si cita l'originale e non si ridistribuisce.
3. **Se il laboratorio coprirà davvero le CNN.** La versione consigliata ci conta. Se il programma dovesse cambiare, la versione minima resta valida e la CNN diventa un'estensione autodidatta.
4. **Se le dispense comunitarie corrispondono a questo corso.** Si dichiarano riferite al triennale L-31; SVM ed ensemble, su cui poggia parte della proposta, compaiono lì e non nelle slide che abbiamo.

### Da chiedere al docente

- La demo è obbligatoria, o la sezione del template è compilabile anche descrivendo un'interfaccia minima o un notebook?
- Quanto conta la parte di dati raccolta dal gruppo? La sezione "Acquisizione del dataset" è un requisito o un'opzione?
- È accettabile un progetto costruito su un benchmark di ricerca (CEDAR) invece che su uno dei dataset Kaggle elencati in `project_ideas.md`? La nota dice che ogni gruppo può cercare dataset autonomamente, ma vale la pena confermarlo.
- È ben visto introdurre metriche non viste a lezione (FAR/FRR/EER) e descrittori non visti (HOG), spiegandoli nella relazione?

### Decisioni che restano nostre

- **Un solo dataset o due.** CEDAR da solo basta. BHSig260 aggiunge l'esperimento più interessante al costo di un download grande e di qualche ora.
- **SVM o Random Forest** come modello classico, o entrambi. Entrambi costano poco; se si sceglie uno solo, la SVM copre un capitolo più corposo delle dispense.
- **Quanto grande la CNN.** Suggerisco: piccola, spiegabile strato per strato all'esame.
- **Quante firme raccogliere.** Più di 3 persone × 10 firme non serve per un test; se però si volesse addestrare anche su di esse, servirebbe molto di più e non lo consiglio.

### Dove potremmo sbagliare, onestamente

Il rischio più concreto non è tecnico: è di costruire tre modelli e poi non avere tempo per l'analisi e la relazione, che sono la parte valutata. Il secondo rischio è l'opposto del leakage: con uno split per firmatario su 11 firmatari di test, le metriche hanno una varianza non trascurabile, e due modelli che differiscono di un paio di punti percentuali non sono distinguibili. Conviene dirlo nella relazione invece di presentare differenze piccole come significative — oppure ripetere la valutazione con qualche split diverso e riportare media e dispersione, che è un lavoro di mezza giornata e rende i confronti molto più solidi.

## Riferimenti

### Materiali del corso consultati

Tutti in `Appunti e dispense/Terzo Semestre/Machine Learning/`:

- `Laboratorio fino a 23 Nov/Introduzione ai Laboratori di Machine Learning.pdf` — regole del progetto, stack software, link al template.
- `Laboratorio fino a 23 Nov/lab0` … `lab4` — serie di laboratori dell'anno in corso, fino al MLP.
- `Laboratorio/5 - Softmax.pdf`, `6 - MLP.pdf`, `7-8 - cnn.pdf` — serie dell'anno precedente: `Dataset` PyTorch personalizzato, LeNet e MiniAlexNet, dropout, data augmentation, transfer learning.
- `Teoria/Teoria/` — slide per data: `done/05102026`, `done/12102026` (Basic Concepts), `done/16102026` (regressione), `23102026` (classificazione, regressione logistica, cross-entropy), `26102026` (multiclasse, overfitting, valutazione, softmax), `13112026` (decision tree, random forest, reti neurali).
- `Machine-Learning.pdf` — appunti di E. Galiano e D. Trovato, UniCT DMI, A.A. 2025/2026, CC BY-SA 4.0: capitoli 5 (valutazione), 7 (decision tree), 8 (random forest), 9 (SVM), 10 (ensemble) e appendice A (progetto di esempio).
- `Esami/scritto_2020_2021.txt` — tracce d'esame.
- [leonardirosario97/unict-ml-year-x-group-x](https://github.com/leonardirosario97/unict-ml-year-x-group-x) — template del progetto, con `docs/report-template.md` e `project_ideas/project_ideas.md`.

Non utilizzabili: `MachineLearning-2025.pdf` e `Machine Learning 2023.pdf` non sono stati estratti in modo leggibile. I PDF in `Teoria/Teoria/.../* - Apri con Google Crome.pdf` sono in buona parte immagini e ne ho letto solo i titoli e i frammenti di testo estraibili.

### Dataset

- [Handwritten signature verification (tienen)](https://www.kaggle.com/datasets/tienen/handwritten-signature-verification) — il dataset valutato e scartato.
- [Handwritten Signature Datasets (ishanikathuria)](https://www.kaggle.com/datasets/ishanikathuria/handwritten-signature-datasets) — CEDAR, BHSig260-Bengali, BHSig260-Hindi.
- [Signature\_Verification\_Dataset (robinreni)](https://www.kaggle.com/datasets/robinreni/signature-verification-dataset) — ICDAR 2011, firme olandesi.
- [Signature Verification Dataset (akashgundu)](https://www.kaggle.com/datasets/akashgundu/signature-verification-dataset) — citato come da evitare, licenza non dichiarata.

### Letteratura

- Hafemann, Sabourin, Oliveira, [*Offline Handwritten Signature Verification — Literature Review*](https://arxiv.org/pdf/1507.07909) — la rassegna di riferimento per writer-dependent contro writer-independent, tipi di falsificazione e metriche FAR/FRR/EER.
- Dey et al., [*SigNet: Convolutional Siamese Network for Writer Independent Offline Signature Verification*](https://arxiv.org/pdf/1707.02131) — descrizione di CEDAR e protocollo writer-independent.
- Souza et al., [*A writer-independent approach for offline signature verification using deep convolutional neural networks features*](https://arxiv.org/pdf/1807.10755) — la *dichotomy transformation* (vettore differenza + SVM writer-independent) su cui poggia la baseline proposta.
- Liwicki et al., [*Signature Verification Competition for On- and Offline Skilled Forgeries (SigComp2011)*](https://www.xyzmo.com/downloads/documents/en/Signature_Verification_Competition_2011_en.pdf) — protocollo e split ufficiale di ICDAR 2011.
