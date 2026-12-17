# Glossario

Ogni termine, acronimo e libreria che compare nei documenti e nel codice di questo
progetto, spiegato in italiano. Nell'ordine: prima i concetti del problema, poi le
metriche, poi le rappresentazioni delle immagini, poi i metodi, poi il protocollo
sperimentale, poi gli strumenti.

Dove serve, la voce dice **dove** la cosa è usata nel repository.

---

## Il problema

**Verifica di firme offline** — stabilire se una firma è autentica o falsificata
partendo dall'**immagine** della firma già scritta. *Offline* significa appunto che si
ha solo l'immagine. *Online* sarebbe avere la dinamica della scrittura — velocità,
pressione istante per istante, ordine dei tratti — che si ottiene solo con una tavoletta
grafica. Noi facciamo offline: più difficile, perché l'informazione temporale è persa.

**Firmatario** (*writer*, *signer*) — la persona che firma. CEDAR ne ha 55, numerati da
1 a 55.

**Falsificazione casuale** (*random forgery*) — la firma autentica di **un'altra
persona**, usata come se fosse un tentativo di falsificazione. Nessuno ha provato a
imitare niente: è il caso facile, e corrisponde a chi usa un documento rubato senza
curarsi della firma.

**Falsificazione abile** (*skilled forgery*) — una firma scritta **imitando
deliberatamente** quella di un'altra persona, avendo l'originale sotto gli occhi. È il
caso difficile e il problema vero. CEDAR ne contiene 24 per firmatario.

**Verifica writer-independent** (indipendente dallo scrivente) — il modello non impara
l'aspetto della firma di una persona specifica: impara a **confrontare due firme** e a
dire se sono compatibili con la stessa mano. Conseguenza: funziona su persone mai viste
in addestramento, e registrarne una nuova non richiede riaddestramento. È la
formulazione di questo progetto. Il contrario è *writer-dependent*: un modello per ogni
firmatario, o una classe per ogni firmatario.

**Query** — la firma da verificare, quella su cui il sistema deve decidere. È l'**unità
di decisione**: le metriche si riportano per query, non per coppia.

**Riferimenti registrati** (*reference*, *enrollment*) — le firme autentiche che
l'archivio conserva per ogni persona registrata. Noi usiamo **5 riferimenti**. La query
viene confrontata con tutti e 5, quindi il modello gira 5 volte per decisione.

**Aggregazione** — la regola che riduce i 5 punteggi a uno. Provate: **media**,
**massimo**, **minimo**. Vince il massimo: per accettare una firma basta che somigli
molto a *uno* dei riferimenti, non discretamente a tutti.

**Coppia positiva / negativa** — una coppia di immagini etichettata. *Positiva*: due
autentiche dello stesso firmatario. *Negativa abile*: un'autentica contro una
falsificazione dello stesso firmatario. *Negativa casuale*: due autentiche di firmatari
diversi. Nei CSV: `positive`, `skilled_negative`, `random_negative`.

**Condizione pulita** — le decisioni in cui entrambe le immagini sono autentiche
(positive contro negative casuali). Siccome in CEDAR tutte le autentiche vengono dalla
stessa sessione di scansione, è l'**unica condizione in cui l'artefatto di acquisizione
non può agire**, e quindi l'unica interpretabile senza riserve. Nei CSV le quattro
condizioni si chiamano `combined` (tutte le decisioni), `clean` (questa), `skilled`
(positive contro falsificazioni) e `density_matched` (sotto).

**Artefatto di acquisizione** (o *di sessione*) — una differenza sistematica fra le due
scansioni di CEDAR (dicembre 2003 per le autentiche, gennaio 2004 per le falsificate)
che permette di indovinare l'etichetta senza guardare la scrittura. Misurato: sulle
immagini originali la sola luminosità media separa le classi al 97,3%. Vedi
[`../results/phase1-preprocessing.md`](../results/phase1-preprocessing.md).

**Densità appaiata** — una condizione di controllo che tiene solo le decisioni in cui le
due firme hanno quantità d'inchiostro simile. Serve a scoprire se un modello si sta
appoggiando alla quantità d'inchiostro invece che alla forma: se sì, su questo
sottoinsieme crolla.

---

## Le metriche

**FAR** — *False Acceptance Rate*, tasso di falsi accettati. La frazione di
falsificazioni che il sistema accetta come autentiche. In un sistema biometrico è
l'errore che costa di più.

**FRR** — *False Rejection Rate*, tasso di veri rifiutati. La frazione di firme
autentiche che il sistema rifiuta. Dà fastidio all'utente onesto.

FAR e FRR dipendono entrambi dalla **soglia**: alzandola si rifiuta di più, quindi FAR
scende e FRR sale. Non si possono migliorare insieme spostando la soglia.

**EER** — *Equal Error Rate*, tasso di errore al punto di equilibrio. Il valore comune
di FAR e FRR nel punto in cui si incontrano. Serve a riassumere un sistema **con un solo
numero che non dipende da dove abbiamo messo la soglia**. È la metrica principale di
questo progetto. **Più basso è meglio**: EER 0,086 significa che al punto di equilibrio
il sistema sbaglia l'8,6% delle volte.

**HTER** — *Half Total Error Rate*, media di FAR e FRR a una soglia **fissata**. A
differenza dell'EER, risponde alla domanda "quanto sbaglia con la soglia che abbiamo
davvero scelto".

**AUC** — *Area Under the Curve*, area sotto la curva ROC. La probabilità che una coppia
positiva presa a caso riceva un punteggio più alto di una negativa presa a caso. 0,5 è
il caso, 1,0 è la perfezione. **Più alto è meglio.** Non dipende dalla soglia, ed è la
metrica usata per scegliere gli iperparametri.

**ROC** — *Receiver Operating Characteristic*. La curva che si ottiene facendo variare
la soglia e tracciando quanti veri accettati contro quanti falsi accettati.

**Accuratezza** — la frazione di decisioni corrette. Riportata perché la chiede il
template, ma è ingannevole con classi sbilanciate: qui le negative sono 528 contro 209
positive, quindi rifiutare sempre dà già 0,717.

**Precision, recall, F1** — precisione: fra le firme accettate, quante erano davvero
autentiche. Recall (richiamo): fra le autentiche, quante sono state accettate. F1: la
loro media armonica, un compromesso fra le due.

**Matrice di confusione** — la tabella 2×2 che incrocia verità e predizione: veri
accettati, veri rifiutati, falsi accettati, falsi rifiutati.

**Il caso** — il valore che una metrica assume se il modello indovina a caso: 0,5 di AUC,
0,5 di EER. Serve da riferimento: in questo repository "scende al caso" significa "non
contiene più informazione".

---

## Le rappresentazioni dell'immagine

**Soglia di Otsu** — un metodo automatico (Nobuyuki Otsu, 1979) per scegliere il valore
di grigio che separa meglio inchiostro e carta in una singola immagine, cercando quello
che rende i due gruppi più compatti. Lo usiamo **per-immagine**, mai calcolato sul
dataset: è ciò che butta via la luminosità assoluta dello scanner, cioè il canale
principale dell'artefatto. In `src/data/preprocessing.py`.

**Binarizzazione** — ridurre l'immagine a due soli valori, inchiostro e carta, usando la
soglia. Variante `images_bin.npy`, ed è la **rappresentazione principale** del progetto.

**Grigio normalizzato** — l'immagine in scala di grigi dopo una normalizzazione
per-immagine fra il livello della carta e il cuore del tratto. Variante
`images_gray.npy`. Conserva la texture del tratto, ma lascia un residuo di artefatto
(accuratezza 0,729 contro 0,501 della binaria): si riporta come confronto, non come
riferimento.

**Scheletro** (*skeleton*) — l'immagine ridotta a linee di **1 pixel di spessore**,
l'ossatura del tratto. Variante `images_skel.npy`. Serve come **controllo**: siccome
elimina per costruzione lo spessore, confrontare i risultati su scheletro e su binaria
dice quanta parte del risultato veniva dallo spessore. Non è la rappresentazione
principale, perché lo spessore è segnale vero.

**Bounding box** — il rettangolo più piccolo che contiene tutto l'inchiostro. Ritagliare
lì butta via il margine di carta, che in CEDAR è molto variabile (1.937 dimensioni
originali distinte su 2.640 immagini).

**Componenti connesse** — i gruppi di pixel di inchiostro attaccati fra loro. Contarle dà
un'idea di quanto la firma è spezzata; servono anche a eliminare granelli e righe di
scansione.

**Centroide** — il baricentro dell'inchiostro. Traslare ogni immagine perché il centroide
cada al centro è il nostro **allineamento**: centrare ogni immagine su un punto canonico
equivale ad allineare ogni coppia, senza dover scegliere quale delle due muovere.

---

## Le misure di somiglianza fra due immagini

**MAD** — *Mean Absolute Difference*, differenza media assoluta fra i pixel. Si
sovrappongono le due immagini e si misura di quanto differiscono, pixel per pixel. È
molto rigida: basta un piccolo spostamento perché due firme identiche sembrino diverse.
Su CEDAR è quasi al caso (EER 0,43).

**IoU** — *Intersection over Union*, intersezione su unione, detto anche **indice di
Jaccard**. Fra tutti i pixel che sono inchiostro in almeno una delle due immagini,
quanti lo sono in **entrambe**? 1 = identiche, 0 = nessun punto in comune. Migliore di
MAD perché normalizza sull'unione, ma soffre ancora del disallineamento.

**Distanza di chamfer** — per ogni pixel di inchiostro della prima immagine, quanto è
lontano il pixel di inchiostro **più vicino** della seconda; poi si fa la media. È
tollerante al disallineamento, perché un tratto spostato di poco resta vicino. Si calcola
con la **trasformata di distanza euclidea (EDT)**: un'immagine in cui ogni pixel contiene
la sua distanza dall'inchiostro più vicino.

**HOG** — *Histogram of Oriented Gradients*, istogramma dei gradienti orientati
(Dalal e Triggs, 2005). L'immagine si divide in celle; in ogni cella si guarda **in che
direzione vanno i bordi** e si conta quanti ne vanno in ciascuna direzione. Il risultato
è un vettore che descrive la forma come distribuzione locale di orientamenti, senza
dipendere dall'intensità assoluta. Nel progetto in due versioni: **fine** (celle 16×16,
usata solo per il coseno di coppia) e **grossolana** (celle 32×32, ridotta con PCA ed
entrata nel vettore). In `src/features/handcrafted.py`. **Limite misurato**: sulle nostre maschere
binarie il gradiente prende solo quattro direzioni, quindi delle 9 orientazioni ne vivono
4 e più di metà delle colonne è sempre zero. Vedi
[`../results/hog-orientations.md`](../results/hog-orientations.md).

**Similarità coseno** — il coseno dell'angolo fra due vettori. Vale 1 se puntano nella
stessa direzione, 0 se sono perpendicolari. È il modo in cui confrontiamo due HOG: una
somiglianza **globale** fra i due descrittori, che funziona meglio della loro differenza
dimensione per dimensione.

**Spessore del tratto** — quanto è grosso il segno della penna. Misurato come rapporto
fra l'inchiostro totale e la lunghezza dello scheletro.

**Pressione** — qui significa l'intensità di grigio **dentro** il tratto: un tratto
premuto è più scuro e più uniforme. Media e deviazione standard dell'intensità interna
sono due delle sei feature del blocco spessore/pressione.

---

## I metodi di apprendimento

**SVM** — *Support Vector Machine*, macchina a vettori di supporto. Cerca il confine che
separa le due classi lasciando **il margine più ampio possibile** fra sé e i punti più
vicini. Quei punti più vicini sono i *vettori di supporto*, e sono i soli che contano.
È il modello richiesto dal programma del corso.

**Kernel** — il trucco che permette a una SVM di tracciare confini curvi: invece di
cercare una retta nello spazio delle feature, si calcolano le somiglianze fra i punti in
uno spazio più ricco, senza costruirlo mai. *Lineare*: confine piatto. **RBF** (*Radial
Basis Function*, base radiale): confine curvo, ogni punto influenza il suo intorno, e
quanto largo sia quell'intorno è deciso da `gamma`.

**C** — l'iperparametro di regolarizzazione della SVM: quanto costa sbagliare un punto di
addestramento. `C` basso = confine più liscio, tollera errori, generalizza di più.
`C` alto = confine che si contorce per prendere tutti i punti, rischia overfitting.

**Random Forest** (foresta casuale) — molti **alberi di decisione** addestrati ciascuno
su una parte casuale dei dati e delle feature; la predizione finale è la loro media. Ogni
albero è una sequenza di domande del tipo "questa feature supera questo valore?".
**Proprietà importante qui**: un albero guarda una feature alla volta, quindi non soffre
del problema di scala che ha affondato le 6 colonne di spessore/pressione nel kernel RBF
in mezzo a 648 colonne di HOG.

**PCA** — *Principal Component Analysis*, analisi delle componenti principali. Trova le
direzioni lungo cui i dati variano di più e riscrive ogni punto usando solo quelle,
riducendo il numero di colonne e perdendo il minimo di informazione. Noi comprimiamo HOG
da 648 a **32 componenti**, che spiegano il 68% della varianza. **Stimata sulle sole
immagini di training**, senza etichette.

**Dichotomy transform** (trasformazione a dicotomia) — il modo in cui una coppia di
firme diventa un singolo vettore da dare al modello: si prende il **valore assoluto della
differenza** fra i due vettori di feature, `|f_a − f_b|`. Ha due proprietà utili: è
**simmetrica** (la coppia (a,b) dà lo stesso risultato di (b,a)) e trasforma un problema
su molti firmatari in un problema a due classi: "stessa mano" o "mano diversa".

**CNN** — *Convolutional Neural Network*, rete neurale convoluzionale. Una rete che
impara da sé dei filtri locali da far scorrere sull'immagine, invece di usare
descrittori scritti a mano come HOG. È la Fase 5.

**Rete a due rami a pesi condivisi** (*siamese*) — due copie **dello stesso** ramo
convoluzionale, applicate alle due immagini della coppia; le due uscite si confrontano
con `|f_a − f_b|` e una testa decide. "Pesi condivisi" significa che è letteralmente la
stessa rete usata due volte: è ciò che rende il confronto simmetrico e indipendente dal
firmatario.

**Loss** (funzione di perdita) e **BCE** — il numero che l'addestramento cerca di far
scendere: quanto le previsioni della rete sono lontane dalle etichette. La nostra è la
*binary cross entropy*, l'entropia incrociata binaria, adatta a una risposta sì/no
("stessa mano?"). È più bassa quanto più la rete è sicura e ha ragione; un valore di
0,69 corrisponde a tirare a indovinare.

**Epoca** — un giro completo di addestramento sui dati. Da noi non è un giro su tutte le
coppie possibili, che sono troppe: a ogni epoca si estraggono **8.000 coppie nuove** dai
33 firmatari di training, metà positive, un quarto abili e un quarto casuali.

**Data augmentation** (aumento dei dati) — durante l'addestramento si mostra alla rete
ogni immagine leggermente trasformata, ogni volta in modo diverso, così impara a non
dipendere da dettagli irrilevanti. Le trasformazioni vanno scelte per il dominio: da noi
piccole rotazioni, traslazioni e cambi di scala, che corrispondono a come una persona
firma davvero; **non** il ribaltamento, perché una firma specchiata non è una firma.

**Dropout** — durante l'addestramento si spegne a caso una parte dei neuroni, da noi metà
di quelli della testa, a ogni passo. Costringe la rete a non affidarsi a pochi neuroni ed
è una difesa contro l'overfitting. In predizione è disattivato.

**Arresto anticipato** (*early stopping*) — si interrompe l'addestramento quando la loss
su dati **non** usati per addestrare smette di scendere, e si tiene l'epoca migliore. Da
noi quei dati sono 7 firmatari di training tenuti da parte, non validation: vedi
[`../results/phase5-cnn.md`](../results/phase5-cnn.md).

**Transfer learning** — usare una rete già addestrata su un altro problema (tipicamente
**ImageNet**, un dataset da milioni di foto) come estrattore di feature, invece di
addestrarne una da zero. **ResNet-18 / ResNet-50** sono due di queste reti. *Congelata*
significa che i suoi pesi non si toccano: si usa solo come descrittore. Noi l'abbiamo
provata in [`../results/frozen-resnet.md`](../results/frozen-resnet.md).

**Embedding** (rappresentazione, o *descrittore appreso*) — il vettore di numeri in cui
una rete riassume un'immagine. Non è scelto da noi come lo sono le 58 colonne di
geometria: è quello che la rete ha imparato a estrarre addestrandosi su un altro
problema. Nel nostro caso sono **512 valori** per firma, presi all'uscita del *global
average pooling*. La differenza fra un embedding e le nostre feature non è la qualità, è
che di un embedding **non sappiamo cosa significhi ciascuna dimensione**: si può misurare
se funziona, non spiegare perché, e in relazione va detto.

**Global average pooling** — l'ultimo strato di una rete convoluzionale prima della
classificazione: di ogni canale prende la media su tutta l'immagine, riducendo una mappa
larghezza × altezza a un solo numero per canale. Con 512 canali si ottengono 512 valori
indipendenti dalle dimensioni dell'ingresso, ed è il motivo per cui la stessa rete accetta
una tela 192 × 384 e una 224 × 224.

**Pre-addestrato** — addestrato in precedenza su un altro dataset, i cui pesi si
scaricano già pronti. Per ResNet-18 sono quelli di ImageNet, circa 45 MB, scaricati da
`download.pytorch.org` e tenuti nella cache locale: non sono nel repository e non sono
nostri.

---

## Il protocollo sperimentale

**Split per firmatario** — dividere i **firmatari**, non le immagini né le coppie, fra
training (33), validation (11) e test (11). Così nessuna persona appare in due insiemi.
È la regola numero uno del progetto, e `src/data/splits.py` contiene le asserzioni che la
verificano.

**Data leakage** (fuga di informazione) — quando informazione che non dovrebbe essere
disponibile filtra dall'insieme di valutazione a quello di addestramento, gonfiando i
risultati. Il caso tipico qui: dividere le **coppie** a caso, così che la stessa persona,
e perfino la stessa immagine, stia in entrambi. Misurato: fa salire l'AUC stimata di 6
punti (0,966 contro 0,905) e riduce l'incertezza apparente di venti volte.

**Cross validation** (validazione incrociata, *k-fold*) — per scegliere gli iperparametri
senza toccare validation: si divide il training in *k* parti, si addestra su *k*−1 e si
valuta sulla parte rimasta, ruotando. La media dei *k* risultati è la stima.

**GroupKFold** — la variante di k-fold in cui si dichiara un **gruppo** per ogni esempio
e si garantisce che un gruppo non sia diviso fra addestramento e valutazione. Qui il
gruppo è il **firmatario**: 33 firmatari in 5 gruppi. È l'unico k-fold corretto per
questo problema.

**Grid search** (ricerca a griglia) — provare tutte le combinazioni di una lista di
iperparametri e tenere la migliore secondo una metrica, qui l'AUC in GroupKFold.
Risultati completi in `results/phase4-grid-search.csv`.

**Iperparametro** — un valore che non si impara dai dati ma si sceglie prima
(`C`, `gamma`, il numero di alberi, il numero di componenti PCA). Si scelgono in cross
validation sul training, **mai** su test.

**Overfitting** (sovradattamento) — quando il modello impara i dettagli specifici degli
esempi di addestramento invece delle regolarità, e funziona bene lì e male altrove.

**Baseline** (linea di base) — un metodo semplice e senza apprendimento, misurato prima
dei modelli, per sapere **quanto si ottiene senza imparare niente**. È il *pavimento*: un
modello che non lo batte non ha imparato nulla di utile. Qui: una distanza fra immagini
più una soglia, in `src/experiments/threshold_baselines.py`.

**Ablation** (ablazione) — togliere pezzi dal modello, uno alla volta, e misurare quanto
si perde. Dice quali pezzi servono davvero. In `results/phase4-ablation.csv`.

**Permutation importance** (importanza per permutazione) — per sapere quanto conta un
gruppo di feature: si mescolano a caso i suoi valori fra gli esempi e si guarda di quanto
cala l'AUC. Noi permutiamo **gruppi interi** di colonne, perché le colonne di HOG sono
molto correlate e una alla volta sembrerebbero tutte inutili anche quando il gruppo conta.

**Bootstrap appaiato** — un modo di mettere un intervallo di incertezza intorno a una
differenza fra due modelli: si ricampionano con rimpiazzo gli **11 firmatari** di
validation 2000 volte e si guarda come si distribuisce la differenza. "Appaiato" perché i
due modelli vengono valutati sempre sugli stessi firmatari ricampionati. Si ricampionano
i **firmatari** e non le decisioni, perché le decisioni della stessa persona condividono i
riferimenti e non sono indipendenti. Se l'intervallo al 95% contiene lo zero, **la
differenza non è affermabile**.

**Test t appaiato** — serve quando si confrontano due metodi su un numero piccolo di
prove accoppiate: in Fase 4, i due protocolli di cross validation sui **5 fold**. Si
guarda la differenza dentro ogni fold, poi si chiede se la sua media è grande rispetto a
quanto le cinque differenze oscillano fra loro. Il rapporto fra le due cose si chiama
**t**. Come regola spiccia, con 5 prove serve un t intorno a 2,8 per poter dire che
l'effetto non è un caso; sotto, la media esiste ma non è distinguibile da zero. I **gradi
di libertà** sono il numero di prove meno uno: con 5 fold, 4. Pochi gradi di libertà
significano poca capacità di distinguere, ed è il motivo per cui in Fase 4 il leakage di
0,0072 non è affermabile sulle falsificazioni abili (t 1,86) pur essendo misurato.
Diversamente dal **bootstrap appaiato**, che ricampiona i firmatari, qui le prove sono i
fold e non si ricampiona niente.

**Seed** — il numero che inizializza il generatore casuale. Fissarlo rende tutto
riproducibile. Il nostro è **42**, e lo split è salvato in `data/splits/split_seed42.json`.

**Riproducibile sulla stessa macchina, non fra macchine** — con lo stesso seed, due
esecuzioni sulla stessa macchina danno gli stessi numeri: sul Mac lo abbiamo verificato
fino ai pesi della CNN. Fra macchine diverse no. Le GPU Apple e NVIDIA hanno generatori
casuali diversi, quindi il dropout spegne neuroni diversi, e arrotondano in modo diverso.
Per questo ogni numero della CNN dichiara la macchina su cui è stato misurato, e il
confronto fra Mac e RTX 3070 è una misura a sé.

---

## Strumenti e librerie

| Nome | Che cos'è | Dove lo usiamo |
|---|---|---|
| **Python 3.10** | il linguaggio | tutto |
| **NumPy** | array numerici e algebra lineare, la base di tutto il resto | tutto |
| **SciPy** | algoritmi scientifici | trasformata di distanza euclidea per il chamfer |
| **scikit-learn** | la libreria standard di machine learning classico in Python | SVM, Random Forest, PCA, GroupKFold, grid search, metriche |
| **scikit-image** | elaborazione di immagini | soglia di Otsu, HOG, scheletro, componenti connesse |
| **Pillow (PIL)** | lettura e scrittura di immagini | apertura dei PNG di CEDAR nei tre tipi presenti |
| **Matplotlib** | grafici | tutte le figure in `media/` |
| **pandas** | tabelle | manipolazione dei risultati |
| **PyTorch** | reti neurali | Fase 5 |
| **Pipeline** (scikit-learn) | incatena preprocessing e modello in un unico oggetto | garantisce che lo `StandardScaler` sia stimato **dentro** ogni fold, non prima |
| **StandardScaler** | porta ogni colonna a media 0 e deviazione standard 1 | necessario per la SVM, che è sensibile alla scala; inutile per gli alberi |
| **Conda / Miniforge** | gestore di ambienti. Miniforge è la variante con licenza BSD-3 e canale conda-forge, scelta per non vincolarsi ai termini di Anaconda | `environment.yml` |
| **MPS** | *Metal Performance Shaders*, l'acceleratore grafico dei Mac Apple Silicon, l'equivalente di CUDA per le GPU NVIDIA | la CNN della Fase 5 sul Mac |
| **CUDA / cuDNN** | la piattaforma di calcolo delle GPU NVIDIA e la sua libreria per le reti neurali. Per default cuDNN sceglie l'algoritmo più veloce, che può cambiare fra un'esecuzione e l'altra: per avere risultati ripetibili va chiesto esplicitamente | la CNN della Fase 5 sulla RTX 3070 |
| **Jupyter / JupyterLab** | notebook: celle di codice e testo eseguibili, con l'output salvato dentro il file | `notebooks/`, dove stanno le verifiche |
| **Gradio / Streamlit / ipywidgets** | librerie per costruire una piccola interfaccia grafica | candidate per la demo di Fase 8, non ancora scelte |

---

## Il dataset e le fonti

**CEDAR** — *Center of Excellence for Document Analysis and Recognition*, University at
Buffalo. Il dataset di firme usato in questo progetto: 55 firmatari, 24 autentiche e 24
falsificazioni abili ciascuno.

**NIJ** — *National Institute of Justice*, l'agenzia di ricerca del dipartimento di
giustizia statunitense, che ha finanziato il progetto da cui nasce CEDAR.

**SigNet** — un articolo noto che propone una rete siamese per la verifica di firme ed è
valutato anche su CEDAR. Citato come precedente di uso accademico del dataset.

**ICDAR SigComp 2011, BHSig260** — altri due dataset pubblici di firme, considerati come
alternative in fase di analisi e non usati. BHSig260 (scritture bengali e hindi) resta
candidato per un eventuale esperimento di transfer fra scritture.
