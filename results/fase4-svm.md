# Fase 4 — Feature esplicite, SVM e Random Forest

Eseguita il 2026-11-27. Codice: [`src/features.py`](../src/features.py),
[`src/models_classic.py`](../src/models_classic.py); notebook eseguito:
[`notebooks/03-feature-svm.ipynb`](../notebooks/03-feature-svm.ipynb). Tabelle:
[`fase4-validation.csv`](fase4-validation.csv), [`fase4-grid-search.csv`](fase4-grid-search.csv),
[`fase4-bootstrap.csv`](fase4-bootstrap.csv), [`fase4-ablation.csv`](fase4-ablation.csv),
[`fase4-importanze.csv`](fase4-importanze.csv), [`fase4-cv-controllata.csv`](fase4-cv-controllata.csv).

**Tutto è misurato su validation.** Il piano apre il test set una volta, in Fase 6, per
tutti i modelli insieme. I numeri di questa fase quindi **non si confrontano** con quelli
di test della Fase 3: si confrontano con i comparatori senza apprendimento rimisurati
su validation, sulle stesse immagini centrate.

## Prima esecuzione del 27 novembre

Le tabelle storiche qui sotto riportano i risultati della prima esecuzione.
I risultati della riesecuzione con PCA per fold e le istruzioni per riprodurli seguono nella sezione [Riesecuzione del 3 dicembre](#riesecuzione-del-3-dicembre).

### In sintesi

1. Il miglior modello è la **Random Forest su entrambi i blocchi**, aggregazione per
   massimo: EER **0,086** combinata, **0,009** pulita, **0,133** sulle abili, **0,126** a
   densità appaiata. È il migliore in tutte e quattro le condizioni.
2. Il guadagno sul miglior comparatore senza apprendimento è di **2,3 punti**, e su 11
   firmatari di validation **non si può affermare**: l'intervallo bootstrap va da −5,1 a
   +0,8. L'unico guadagno con intervallo tutto sotto zero è nella **condizione pulita**,
   dove l'artefatto di sessione non può agire.
3. **La sola forma, imparata, non batte la soglia sul coseno di HOG.** Il guadagno arriva
   combinando forma e spessore/pressione, ed è massimo proprio dove il risultato è
   interpretabile senza riserve.
4. Il primo tentativo, con le 648 colonne di HOG così com'erano, **peggiorava** aggiungendo
   la forma. La causa è una scelta di rappresentazione, ed è documentata sotto.
5. Il confronto storico fra protocolli cambiava la composizione delle coppie di valutazione. Il confronto controllato misura le due SVM sulle stesse coppie.

## Che cosa è stato costruito

**Feature per singola firma**, in due blocchi, come stabilito dallo studio di Fase 3:

| Blocco | Gruppo | Colonne | Contenuto |
|---|---|---|---|
| forma | geometria | 58 | profili di proiezione orizzontale (16 fasce) e verticale (32), normalizzati per l'inchiostro totale; 7 momenti centrali normalizzati; rapporto d'aspetto; posizione del centroide nel riquadro |
| forma | hog | 32 | HOG a celle 32×32, 9 orientazioni, ridotto con PCA |
| forma | coppia | 3 | chamfer, IoU e coseno di HOG fine, calcolati direttamente sulla coppia |
| spessore e pressione | — | 6 | frazione d'inchiostro, lunghezza dello scheletro, spessore medio, media e deviazione standard dell'intensità **dentro** il tratto, componenti connesse |

Le feature di forma sono normalizzate per la quantità d'inchiostro, così che la
quantità stia tutta nel secondo blocco. È ciò che rende leggibile il confronto fra i
modelli.

**Allineamento.** Ogni immagine è traslata in modo che il centroide dell'inchiostro
cada al centro, prima di qualsiasi misura. Centrare ogni immagine su un punto canonico
equivale ad allineare ogni coppia. Il primo tentativo centrava dentro il riquadro
128×256 e tagliava fino al **13,6%** dell'inchiostro delle firme più larghe, che dopo il
preprocessing toccano i bordi. Il centraggio avviene ora su una tela 192×384. Lo
spostamento massimo osservato, 32 px in verticale e 56 in orizzontale, ci sta per
intero, e `compute_all` verifica che nessuna firma perda inchiostro.

**Rappresentazione della coppia.** `|f_a − f_b|` più le tre misure di coppia. Il notebook
verifica che sia simmetrica e che nessuna colonna codifichi il firmatario.

**Cross validation sui firmatari.** I 33 firmatari di training sono divisi in 5 gruppi. In
ogni fold si addestra sulle coppie i cui firmatari stanno tutti fuori dal gruppo e si
valuta su quelle i cui firmatari stanno tutti dentro. Le negative casuali a cavallo
vengono scartate per quel fold. `signer_folds` e il notebook verificano che fra le due
parti non ci siano firmatari né immagini in comune.

**Scaler e PCA stimati sul solo training.** Lo scaler sta dentro la `Pipeline`, quindi in
ogni fold è stimato sulle sole coppie di addestramento. Nella prima esecuzione la PCA usava tutte le 1.584 firme di training anche per la CV interna. Nella revisione la PCA viene stimata sulle firme distinte delle sole coppie di training del fold e applicata alle singole firme prima della differenza assoluta di coppia. Il fit finale usa tutti i 33 firmatari di training. Il [test di regressione](../tests/test_protocollo_cv.py) verifica l’invarianza delle rappresentazioni di training quando si perturbano le firme escluse dal fold.

**Griglia.** Kernel lineare con `C` ∈ {0,01; 0,1; 1}. RBF con `C` ∈ {0,1; 1; 10; 100} e
`gamma` ∈ {scale; 0,1; 0,01}. Random Forest da 300 alberi con `max_features` ∈ {sqrt; 0,2}
e `min_samples_leaf` ∈ {1; 5}. Metrica di scelta: AUC sulle coppie dei firmatari tenuti
fuori. La griglia è volutamente piccola: con l'intera rappresentazione finale gira in
circa 5 minuti.

## Il primo tentativo, e perché non funzionava

Con le 648 colonne di HOG nel vettore, la grid search ha dato:

| Modello | AUC in CV, HOG pieno | AUC in CV, HOG a 32 componenti |
|---|---|---|
| solo spessore/pressione | 0,893 | 0,893 |
| solo forma | 0,822 | 0,851 |
| entrambe | **0,878** | **0,905** |
| Random Forest, entrambe | 0,911 | 0,913 |

Con HOG pieno, **aggiungere la forma allo spessore abbassava l'AUC**, e la griglia
ripiegava su un kernel lineare con `C` = 0,01. Su validation `svm_entrambe` peggiorava a
densità appaiata (0,232) rispetto alla sola forma.

La spiegazione è aritmetica. Dopo la standardizzazione ogni colonna pesa uguale nella
distanza del kernel RBF. 648 colonne di HOG contro 6 di spessore e pressione significano
che il secondo blocco conta per meno dell'1% della distanza, ed è annegato. La Random
Forest non ne soffre — un albero sceglie una colonna alla volta — ed è infatti
l'unico modello che con HOG pieno andava già bene.

Comprimere HOG in 32 componenti principali risolve il problema. Il rimedio è stato
**scelto guardando la CV sui firmatari di training, non validation**, per non consumare
validation in una scelta di rappresentazione. 16 e 32 componenti danno AUC 0,905 e 0,903,
indistinguibili con una deviazione standard fra fold di 0,04; si tiene 32, che spiega il
68% della varianza. Il tentativo a HOG pieno resta riproducibile con
`python -m src.models_classic --hog pieno`, e i suoi file hanno il prefisso
`fase4-hog-pieno-`.

## Risultati su validation

Il pavimento è il miglior comparatore senza apprendimento sulle stesse immagini centrate:
la soglia sul **coseno di HOG con aggregazione per massimo**.

| Modello | Aggr. | EER comb. | EER pulita | EER abili | EER dens. app. | AUC comb. |
|---|---|---|---|---|---|---|
| **Random Forest, entrambe** | **max** | **0,086** | **0,009** | **0,133** | **0,126** | **0,971** |
| Random Forest, entrambe | media | 0,092 | 0,011 | 0,144 | 0,159 | 0,963 |
| SVM entrambe (lineare, C = 1) | media | 0,096 | 0,011 | 0,159 | 0,159 | 0,958 |
| SVM entrambe | max | 0,106 | 0,019 | 0,144 | 0,150 | 0,959 |
| *soglia su coseno di HOG* | *max* | *0,109* | *0,023* | *0,154* | *0,162* | *0,950* |
| *soglia su chamfer* | *max* | *0,110* | *0,034* | *0,186* | *0,171* | *0,946* |
| SVM forma (lineare, C = 1) | max | 0,111 | 0,029 | 0,177 | 0,162 | 0,950 |
| *soglia su IoU* | *max* | *0,148* | *0,076* | *0,186* | *0,142* | *0,933* |
| SVM spessore/pressione (RBF) | max | 0,152 | 0,095 | 0,186 | 0,207 | 0,927 |

Le righe in corsivo non imparano niente. "Pulita" è la condizione positive contro negative
casuali: entrambe le immagini sono autentiche, quindi di dicembre 2003, e l'artefatto di
sessione non può agire.

Per confronto, l'IoU senza centraggio, migliore della Fase 3, vale su validation 0,171
combinata. **Il solo centraggio sui centroidi porta l'IoU a 0,148**, e i comparatori
migliori a 0,109: buona parte del salto rispetto alla Fase 3 non viene dall'apprendimento,
ma dall'allineamento e da comparatori migliori.

## Quanto di questo si può affermare

Validation ha 11 firmatari. Due modelli distanti un punto non sono distinguibili, e
il piano lo prevedeva (esperimento E5). Per sapere quali differenze reggono, ogni modello
è stato confrontato col pavimento con un **bootstrap appaiato sui firmatari**: 2000
repliche, ricampionando firmatari e non decisioni, perché le decisioni di uno stesso
firmatario condividono i riferimenti.

| Modello | Condizione | Differenza di EER col pavimento | IC 95% |
|---|---|---|---|
| Random Forest, max | combinata | −0,023 | [−0,051; +0,008] |
| Random Forest, max | **pulita** | **−0,015** | **[−0,035; −0,002]** |
| Random Forest, max | abili | −0,021 | [−0,074; +0,019] |
| Random Forest, max | densità appaiata | −0,036 | [−0,127; +0,029] |
| SVM entrambe, media | pulita | −0,013 | [−0,030; 0,000] |
| SVM forma, max | combinata | +0,002 | [−0,014; +0,028] |
| SVM spessore/pressione, max | pulita | +0,072 | [+0,036; +0,104] |

Tre letture.

- Nella condizione pulita la RF ha una differenza osservata di circa −1,5 punti di EER. L’intervallo al 95% esclude lo zero. È un confronto esplorativo: modello e aggregazione sono stati selezionati sulla stessa validation. Il bootstrap raggruppa per identità dichiarata, mentre una query casuale può comparire contro più identità.
- **La sola forma non aggiunge niente** al coseno di HOG: differenza +0,002.
- **Il solo spessore/pressione è chiaramente peggiore** del pavimento. È un segnale vero,
  ma da solo non basta. Funziona in aggiunta alla forma, non al suo posto.

## Che cosa usano i modelli

A sinistra il calo di AUC su validation permutando **insieme** tutte le colonne di un
gruppo. Le colonne di HOG sono molto correlate fra loro, e permutarle una alla volta
darebbe a ciascuna un'importanza quasi nulla anche quando il gruppo conta.

- **Spessore e pressione sono il gruppo più importante per entrambi i modelli**: calo di
  0,160 per la SVM e di 0,106 per la RF. Le sei colonne contano più delle altre 93
  messe insieme.
- **HOG nel vettore conta quasi nulla**: 0,017 per la SVM, 0,004 per la RF. L'informazione
  di HOG arriva al modello attraverso il **coseno di coppia**, che per la RF è la feature
  singola più usata.
- L'ablation sul blocco forma lo conferma: HOG da solo fa 0,191, **la sola geometria
  0,096**, la forma completa 0,111. Nel vettore, la differenza fra due HOG è una
  rappresentazione peggiore del loro coseno.

La lezione vale oltre questo modello. Confrontare due firme **dimensione per dimensione**
(`|f_a − f_b|`) funziona per poche feature con un significato, come spessore, momenti o
profili. Per descrittori densi come HOG funziona meglio una misura di somiglianza
globale. È un argomento in più per la CNN della Fase 5, che impara da sé come
confrontare.

## Spessore e pressione: dove aiutano, e dove non si può dire

Nella condizione **pulita**, aggiungere spessore e pressione alla forma porta la SVM da
0,029 a 0,011 e la RF a 0,009. Qui l'artefatto di sessione non può agire, quindi è un
guadagno di informazione sullo scrivente: conferma su un modello vero ciò che lo studio di
Fase 3 aveva visto su una singola misura.

Sulle **abili** il guadagno c'è (SVM da 0,177 a 0,144) ma **non è attribuibile**: query e
riferimenti vengono da sessioni di scansione diverse, e una differenza di pressione può
essere una differenza di scanner. Con CEDAR non si può separare. È la domanda a cui
risponde la Fase 7, con le firme del gruppo acquisite in una sola sessione.

## La densità appaiata

Il blocco spessore/pressione contiene la frazione d'inchiostro. C'era quindi da
aspettarsi che i modelli combinati si appoggiassero alla densità. Non succede. Il
peggioramento passando alla densità appaiata è di +0,040 per la RF (max), +0,044 per la
SVM entrambe (max) e +0,053 per il pavimento. Il miglior modello è anche il migliore a
densità appaiata. La regola di scelta fissata in Fase 3 e il risultato combinato
indicano lo stesso modello.

## Riesecuzione del 3 dicembre

La composizione dei fold storici è riproducibile con [`src/protocol_check.py`](../src/protocol_check.py).
La percentuale è calcolata **fra le sole negative**. Nella parte valutata l’aumento del peso delle casuali, generalmente più facili delle abili, cambia il significato dell’AUC combinata.

| Quantità nel confronto storico | Fold per firmatario | K-fold sulle coppie |
|---|---:|---:|
| Negative casuali nella parte **valutata** | 14,4% (12,4–17,0%) | 50,0% (49,5–50,6%) |
| Negative casuali in **addestramento** | 44,2% (43,2–44,9%) | 50,0% |
| Coppie di addestramento, media | 13.817 | 14.573 |

I 6,1 punti osservati comprendevano differenze di composizione, numerosità e sovrapposizione. La tabella per fold è in [`fase4-composizione-protocolli.csv`](fase4-composizione-protocolli.csv).

Nel confronto controllato entrambe le SVM valutano le **stesse coppie** in ciascun fold. L’addestramento per coppie esclude quelle esatte coppie e pareggia i conteggi di positive, negative abili e negative casuali dell’addestramento per firmatario. Le PCA e gli scaler usano il rispettivo training. Gli iperparametri della SVM sono identici.

Su Linux x86-64 abbiamo rigenerato le 2.640 immagini e le feature con Python 3.10.22 e le versioni conda-forge documentate in [`preprocessing-fase1.md`](preprocessing-fase1.md). Lo split è quello versionato, seed 42. Prima della grid search abbiamo verificato la riga del coseno di HOG con aggregazione per massimo. Tutte le nove metriche coincidono con il 27 novembre alla precisione del CSV, inclusa l’EER pulita di **0,0233**.

| Training nel confronto controllato | AUC combinata | AUC abili | AUC casuali | Immagini condivise per fold |
|---|---:|---:|---:|---:|
| coppie | 0,9071 | 0,8948 | 0,9812 | 144–168 |
| firmatari | 0,8999 | 0,8876 | 0,9737 | 0 |

La media delle cinque differenze appaiate (coppie meno firmatari) è **0,0072**: **0,72 punti percentuali di AUC** in questo split. I valori per singolo fold sono in [`fase4-cv-controllata.csv`](fase4-cv-controllata.csv).

### Selezione interna e validation esterna

| Modello | Migliore AUC in CV, 27 novembre | Migliore AUC con PCA per fold | EER combinata su validation | EER pulita | EER abili | EER a densità appaiata |
|---|---:|---:|---:|---:|---:|---:|
| soglia su hog_coseno (max) | — | — | 0,1090 | 0,0233 | 0,1542 | 0,1624 |
| svm_forma (max) | 0,8507 | 0,8414 | 0,1109 | 0,0295 | 0,1775 | 0,1624 |
| svm_spessore_pressione (max) | 0,8932 | 0,8932 | 0,1523 | 0,0952 | 0,1861 | 0,2072 |
| svm_entrambe (mean) | 0,9047 | 0,8999 | 0,0961 | 0,0105 | 0,1585 | 0,1587 |
| rf_entrambe (max) | 0,9127 | 0,9107 | 0,0857 | 0,0086 | 0,1395 | 0,1140 |

Un controllo separato sulla stessa macchina ha riutilizzato il codice del 27 novembre e gli stessi array rigenerati. Per la SVM lineare con entrambi i blocchi e C=1, sui cinque fold per firmatario, l’AUC media con PCA globale era 0,90475. Con PCA interna ai fold è 0,89991. Le differenze di validation tra piattaforme richiedono una lettura distinta: la RF ha scelto gli stessi iperparametri e il fit finale usa ancora la PCA su tutti i firmatari di training. Le variazioni della sua EER sulle abili (0,1333 nel run storico, 0,1395 qui) non sono quindi attribuibili alla sola PCA interna.

Nella condizione pulita la differenza di EER fra RF e coseno di HOG è -0,0148 (IC bootstrap appaiato al 95% da -0,0367 a -0,0037). La selezione di modello e aggregazione ha usato gli stessi 11 firmatari di validation. Tutti gli intervalli sono in [`fase4-bootstrap.csv`](fase4-bootstrap.csv).

![Importanza delle feature nella riesecuzione](../media/fase4-importanze.png)

## Che cosa porta alla Fase 6

- **Al test vanno due modelli**: la Random Forest su entrambi i blocchi con aggregazione
  per massimo, il migliore in ogni condizione, e la SVM su entrambi i blocchi, il modello
  richiesto dal programma. La SVM si porta con l'aggregazione per **media**, migliore
  in combinata e nella condizione pulita; la scelta va dichiarata come fatta su
  validation.
- Il **pavimento da riportare accanto** è la soglia sul coseno di HOG con le immagini
  centrate, non solo l'IoU della Fase 3.
- **L'esperimento E5** (tre seed di split) non è più un'aggiunta: senza, nessuna
  differenza fra questi modelli è affermabile.

## Limiti

- Validation ha scelto l'aggregazione e confrontato i modelli: i numeri qui sopra sono
  leggermente ottimistici per costruzione. La Fase 6 valuterà i modelli già fissati.
- L'ablation riusa gli iperparametri di `svm_forma` invece di rifare la griglia per ogni
  sottoinsieme. Confronta i sottoinsiemi a parità di modello, non ciascuno al suo meglio.
- La metrica della grid search è l'AUC sulle **coppie**, mentre il sistema decide per
  **query** aggregando 5 confronti. Le due misure sono correlate ma non identiche.
- Il blocco spessore/pressione si porta dietro il limite di CEDAR descritto sopra.

## Riproduzione

Per replicare la riesecuzione su Linux x86-64, creare un ambiente dedicato con le versioni numeriche registrate in [`preprocessing-fase1.md`](preprocessing-fase1.md). Il file di ambiente generale del corso lascia libere varie versioni. Per la sola Fase 4 sono sufficienti queste dipendenze:

```bash
conda create -n fase4-replica -c conda-forge python=3.10.22 numpy=2.2.6 scipy=1.15.2 pandas=2.3.3 scikit-learn=1.7.2 scikit-image=0.25.2 pillow=12.0.0 matplotlib-base=3.10.9 ipykernel nbformat
conda activate fase4-replica
python -m src.preprocessing
python -m src.features
python -m src.models_classic
python -m unittest discover -s tests
```

La sequenza rigenera le immagini dai PNG e sostituisce la cache delle feature prima del fit. Nel normale ambiente del progetto, i comandi equivalenti per le feature e i modelli sono:

```bash
conda run -n signature-verification python -m src.features
```

```bash
conda run -n signature-verification python -m src.models_classic
```

```bash
conda run -n signature-verification python -m src.models_classic --hog pieno
```

Il primo comando calcola le feature in circa 15 secondi. Il secondo esegue grid search,
modelli, ablation, importanze e bootstrap in circa 5 minuti. Il terzo riproduce il primo
tentativo, in circa 25 minuti. I modelli addestrati finiscono in `results/models/`, fuori
da git: si rigenerano identici col seed.
