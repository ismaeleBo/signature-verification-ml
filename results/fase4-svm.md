# Fase 4 — Feature esplicite, SVM e Random Forest

Prima esecuzione il 27 novembre e revisione il 2 dicembre 2026. Codice: [`src/features.py`](../src/features.py),
[`src/models_classic.py`](../src/models_classic.py); notebook eseguito:
[`notebooks/03-feature-svm.ipynb`](../notebooks/03-feature-svm.ipynb). Tabelle:
[`fase4-validation.csv`](fase4-validation.csv), [`fase4-grid-search.csv`](fase4-grid-search.csv),
[`fase4-bootstrap.csv`](fase4-bootstrap.csv), [`fase4-ablation.csv`](fase4-ablation.csv),
[`fase4-importanze.csv`](fase4-importanze.csv), [`fase4-cv-coppie-vs-firmatari.csv`](fase4-cv-coppie-vs-firmatari.csv).

La baseline ha usato il test in Fase 3 con soglie scelte su validation. La Fase 4 usa training e validation. Per la CNN si fisseranno architettura, checkpoint e aggregazione prima del confronto finale in Fase 6.

Le sezioni sul primo esperimento descrivono i risultati del 27 novembre, disponibili nel [commit originale](https://github.com/ismaeleBo/signature-verification-ml/tree/b5e1e84/results). La revisione del protocollo è riportata nella sezione sul confronto controllato.

## Risultati della revisione del 2 dicembre

Riesecuzione su CEDAR, split seed 42 rigenerato identico al JSON versionato. Ambiente usato: Python 3.12.16, NumPy 2.3.5, scikit-learn 1.8.0, SciPy 1.17.0, scikit-image 0.26.0. Il preprocessing è stato rigenerato dall’archivio con SHA-256 verificato. La selezione degli iperparametri usa la media delle AUC nei cinque fold per firmatario. Le EER sotto sono misurate per query su validation.

| Modello | Parametri selezionati | AUC CV | Aggregazione | EER combinata | EER pulita | EER abili | EER a densità appaiata |
|---|---|---:|---|---:|---:|---:|---:|
| svm_forma | C=1.0, kernel=linear | 0,8402 | max | 0,1152 | 0,0295 | 0,1671 | 0,1621 |
| svm_spessore_pressione | C=10.0, gamma=0.01, kernel=rbf | 0,8930 | max | 0,1523 | 0,0952 | 0,1904 | 0,2186 |
| svm_entrambe | C=1.0, kernel=linear | 0,8993 | mean | 0,0961 | 0,0148 | 0,1585 | 0,1621 |
| rf_entrambe | max_features=0.2, min_samples_leaf=5 | 0,9109 | max | 0,0909 | 0,0086 | 0,1333 | 0,1375 |
| soglia su hog_coseno | — | — | max | 0,1090 | 0,0295 | 0,1585 | 0,1658 |

### AUC nel confronto controllato

Media non pesata delle cinque AUC. Le due righe usano esattamente le stesse coppie di valutazione in ogni fold.

| Training | AUC combinata | AUC abili | AUC casuali | Immagini condivise per fold (min–max) |
|---|---:|---:|---:|---:|
| coppie | 0,9072 | 0,8950 | 0,9808 | 144–168 |
| firmatari | 0,8993 | 0,8870 | 0,9731 | 0–0 |

La differenza appaiata media di AUC combinata è 0,0079. I fold condividono parte del training. Per il confronto finale fra modelli resta valido lo split per firmatario.

### Bootstrap su validation

Differenza di EER fra RF (massimo) e coseno di HOG (massimo), in punti percentuali:

- combinata: -1,81, IC 95% [-4,83, +1,04].
- pulita: -2,09, IC 95% [-3,77, -0,24].
- abili: -2,52, IC 95% [-7,62, +2,39].
- densita_appaiata: -2,82, IC 95% [-11,95, +4,06].

Gli intervalli ricampionano gli 11 firmatari dichiarati. Restano esplorativi per il riuso della validation nella selezione e delle query fra identità dichiarate diverse.

Il coseno di HOG, che non usa PCA, presenta anch’esso piccole differenze rispetto alla prima esecuzione (EER pulita 0,0295 contro 0,0233). Poiché sono state rigenerate le feature, la differenza fra i due run non isola l’effetto della PCA. Il confronto controllato fra protocolli usa invece le stesse feature di partenza.

## Risultati storici del 27 novembre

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
5. Nel confronto storico l'AUC media differisce di 6,1 punti fra protocolli. Nei fold cambiano anche la numerosità e la composizione delle coppie.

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
ogni fold è stimato sulle sole coppie di addestramento. Nel primo esperimento la PCA di HOG usava le immagini di tutti i 33 firmatari di training. Nella revisione ogni fold stima la propria PCA sulle immagini distinte delle coppie di addestramento. La trasformazione è applicata alle singole firme prima della differenza assoluta di coppia. Per il fit finale si usa la PCA stimata sulle 1.584 immagini di training.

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

- Nella condizione pulita, il primo esperimento osserva per RF un calo di circa 1,5 punti di EER, IC bootstrap [−3,5; −0,2] punti. Modello e aggregazione sono stati selezionati sulla stessa validation. Il bootstrap raggruppa per identità dichiarata e una query casuale può comparire contro più identità. L’intervallo è esplorativo e non comprende tutte le dipendenze fra decisioni.
- **La sola forma non aggiunge niente** al coseno di HOG: differenza +0,002.
- **Il solo spessore/pressione è chiaramente peggiore** del pavimento. È un segnale vero,
  ma da solo non basta. Funziona in aggiunta alla forma, non al suo posto.

## Che cosa usano i modelli

![Importanza delle feature nel primo esperimento](https://raw.githubusercontent.com/ismaeleBo/signature-verification-ml/b5e1e84/media/fase4-importanze.png)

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

## Un k-fold sulle coppie avrebbe falsato la grid search

La stessa SVM, con gli stessi iperparametri, valutata con i due protocolli:

| Protocollo | AUC media | Deviazione standard fra fold |
|---|---|---|
| k-fold sulle coppie (sbagliato) | 0,966 | 0,002 |
| k-fold sui firmatari (corretto) | 0,905 | 0,042 |

Nel confronto storico il campionamento per coppie mantiene circa il 50% di negative casuali fra le negative. Nei cinque fold per firmatario questa quota varia dal 12,4% al 17,0% perché si scartano le coppie a cavallo. Cambia anche il numero di coppie di training. Il divario di 0,0612 combina questi effetti con la sovrapposizione di immagini e firmatari. Le deviazioni standard descrivono la dispersione fra i cinque fold.

## Confronto controllato

La SVM usa gli stessi iperparametri nei due protocolli. Ogni fold valuta entrambi i modelli sulle stesse coppie. Il training per coppie esclude quelle esatte coppie di valutazione e campiona dal resto del training originale, pareggiando i conteggi di positive, negative abili e casuali del training per firmatari. Le due PCA e i due scaler usano solo il rispettivo training. Il [CSV per fold](fase4-cv-controllata.csv) indica numerosità, immagini condivise e AUC combinata e per tipo di negativa. Il confronto misura il vantaggio osservato quando il training può includere firme e firmatari già rappresentati nel fold di valutazione.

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
