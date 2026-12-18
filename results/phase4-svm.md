# Fase 4 — Feature esplicite, SVM e Random Forest

Eseguita il 2026-11-27, **rieseguita il 2026-12-04** con la PCA stimata dentro ciascun
fold (pull request #1). Codice: [`src/features/handcrafted.py`](../src/features/handcrafted.py),
[`src/experiments/classic_models.py`](../src/experiments/classic_models.py); notebook eseguito:
[`notebooks/03-features-svm.ipynb`](../notebooks/03-features-svm.ipynb). Tabelle:
[`phase4-validation.csv`](phase4-validation.csv), [`phase4-grid-search.csv`](phase4-grid-search.csv),
[`phase4-bootstrap.csv`](phase4-bootstrap.csv), [`phase4-ablation.csv`](phase4-ablation.csv),
[`phase4-importances.csv`](phase4-importances.csv), [`phase4-controlled-cv.csv`](phase4-controlled-cv.csv).
Controllo di protocollo: [`tests/test_cv_protocol.py`](../tests/test_cv_protocol.py).

**Tutto è misurato su validation.** Il piano apre il test set una volta, in Fase 6, per
tutti i modelli insieme. I numeri di questa fase quindi **non si confrontano** con quelli
di test della Fase 3: si confrontano con i comparatori senza apprendimento rimisurati
su validation, sulle stesse immagini centrate.

> **Riesecuzione del 2026-12-04.** La grid search ora stima la PCA di HOG dentro ciascun
> fold, e non più una volta per tutte. Le tabelle di prestazione di questa pagina **non
> cambiano**: `phase4-validation.csv`, `phase4-ablation.csv` e `phase4-importances.csv`
> coincidono byte per byte con la prima esecuzione, e gli iperparametri scelti sono gli
> stessi. Cambiano solo le stime di cross validation, di 2–9 millesimi di AUC. La misura è
> nella sezione [La PCA per fold](#la-pca-per-fold-e-quanto-valeva-la-sua-assenza).

## In sintesi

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
5. Fare la cross validation sulle coppie invece che sui firmatari porta l'AUC stimata da
   0,905 a 0,966 e ne riduce la dispersione fra fold di venti volte. **Quel divario non è
   la misura del leakage**: i due protocolli valutano insiemi di composizione diversa. A
   parità di coppie valutate la sovrapposizione vale **0,0072 di AUC**, e sulle sole
   falsificazioni abili non è distinguibile da zero con cinque fold.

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
ogni fold è stimato sulle sole coppie di addestramento. Nella prima esecuzione la PCA usava tutte le 1.584 firme di training anche per la CV interna. Nella revisione la PCA viene stimata sulle firme distinte delle sole coppie di training del fold e applicata alle singole firme prima della differenza assoluta di coppia. Il fit finale usa tutti i 33 firmatari di training. Il [test di regressione](../tests/test_cv_protocol.py) verifica l’invarianza delle rappresentazioni di training quando si perturbano le firme escluse dal fold.

**Griglia.** Kernel lineare con `C` ∈ {0,01; 0,1; 1}. RBF con `C` ∈ {0,1; 1; 10; 100} e
`gamma` ∈ {scale; 0,1; 0,01}. Random Forest da 300 alberi con `max_features` ∈ {sqrt; 0,2}
e `min_samples_leaf` ∈ {1; 5}. Metrica di scelta: AUC sulle coppie dei firmatari tenuti
fuori. La griglia è volutamente piccola: con l'intera rappresentazione finale l'intero
script gira in circa 7 minuti sul Mac (391 secondi, misurati il 2026-12-10).

## Il primo tentativo, e perché non funzionava

Con le 648 colonne di HOG nel vettore, la grid search ha dato:

| Modello | AUC in CV, HOG pieno | AUC in CV, HOG a 32 componenti |
|---|---|---|
| solo spessore/pressione | 0,893 | 0,893 |
| solo forma | 0,822 | 0,851 |
| entrambe | **0,878** | **0,905** |
| Random Forest, entrambe | 0,911 | 0,913 |

Con HOG pieno, **aggiungere la forma allo spessore abbassava l'AUC**, e la griglia
ripiegava su un kernel lineare con `C` = 0,01. Su validation `svm_both` peggiorava a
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
`python -m src.experiments.classic_models --hog full`, e i suoi file hanno il prefisso
`phase4-full-hog-`.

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

- **L'unico miglioramento dimostrato è quello della Random Forest nella condizione
  pulita**: differenza −0,015, intervallo [−0,035; −0,002], che esclude lo zero. Nelle
  altre tre condizioni la RF è avanti, ma l'intervallo contiene lo zero. Ed è comunque un
  confronto **esplorativo**: modello e aggregazione sono stati scelti sugli stessi 11
  firmatari di validation, e il bootstrap raggruppa per identità dichiarata mentre una
  query casuale può comparire contro più identità.
- **La sola forma non aggiunge niente** al coseno di HOG: differenza +0,002.
- **Il solo spessore/pressione è chiaramente peggiore** del pavimento. È un segnale vero,
  ma da solo non basta. Funziona in aggiunta alla forma, non al suo posto.

## Che cosa usano i modelli

![Importanza delle feature](../media/phase4-importances.png)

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

## La PCA per fold, e quanto valeva la sua assenza

La prima esecuzione stimava la PCA di HOG **una volta**, sulle 1.584 immagini dei firmatari
di training, e la riusava in tutti i fold della grid search: nella cross validation interna
le immagini del gruppo tenuto fuori avevano quindi contribuito alla rappresentazione. Era
un ottimismo che avevamo dichiarato noi stessi nella docstring di `compact` (oggi `compress_hog`), senza però
misurarlo. La pull request #1 lo ha chiuso — ora la PCA è stimata sulle sole firme che
compaiono nelle coppie di addestramento del fold — e ha permesso di misurarlo.

| Modello | AUC in CV, PCA globale | AUC in CV, PCA per fold | Differenza |
|---|---:|---:|---:|
| `svm_shape` | 0,8507 | 0,8414 | **−0,0093** |
| `svm_both` | 0,9047 | 0,8999 | **−0,0048** |
| `rf_both` | 0,9127 | 0,9109 | **−0,0018** |
| `svm_thickness_pressure` | 0,8932 | 0,8932 | **0,0000** |

L'ultima riga è il controllo interno dell'esperimento: il blocco spessore/pressione non
contiene HOG, quindi non passa dalla PCA, e la sua stima non si muove di un millesimo.
Nelle altre tre righe la differenza viene dalla PCA e da nient'altro.

**Due cose non cambiano.** Gli iperparametri scelti sono gli stessi per tutti e quattro i
modelli: la correzione non sposta la selezione. E le prestazioni su validation sono
identiche a quelle del 27 novembre, perché il fit finale usa legittimamente la PCA stimata
su tutti i 33 firmatari di training. L'ottimismo stava solo nel numero che guidava la grid
search, come avevamo scritto; ora sappiamo che valeva **fra 2 e 9 millesimi di AUC**.

Il controllo di non regressione è [`tests/test_cv_protocol.py`](../tests/test_cv_protocol.py):
perturba le firme escluse dal fold e verifica che la rappresentazione delle coppie di
addestramento non si muova.

## Un k-fold sulle coppie avrebbe falsato la grid search

La stessa SVM, con gli stessi iperparametri, valutata con i due protocolli:

| Protocollo | AUC media | Deviazione standard fra fold |
|---|---|---|
| k-fold sulle coppie | 0,966 | 0,002 |
| k-fold sui firmatari | 0,905 | 0,042 |

> **I due numeri sono misurati bene; la loro differenza non si legge come leakage.**
> Questa sezione concludeva che i 6,1 punti *sono* la dimensione del leakage, e la stessa
> lettura stava nell'esperimento E1 del piano. Era sbagliata. La segnalazione viene dalla
> pull request #1, la verifica è nostra con
> [`src/experiments/cv_protocol_composition.py`](../src/experiments/cv_protocol_composition.py). La tabella qui sopra conserva i
> valori del 27 novembre e **nessuno script la rigenera più**: la funzione che la produceva
> è stata sostituita dal confronto controllato descritto sotto.

I due protocolli non valutano insiemi comparabili. Le quote sono calcolate **fra le sole
negative**, fold per fold, e in parentesi c'è l'intervallo fra i cinque fold:

| | k-fold sui firmatari | k-fold sulle coppie |
|---|---|---|
| negative casuali, **nella parte valutata** | **14,4%** (12,4–17,0%) | **50,0%** (49,5–50,6%) |
| negative casuali, nell'addestramento | 44,2% (43,2–44,9%) | 50,0% |
| coppie di addestramento | 13.817 | 14.573 (1,05×) |

La causa è nel protocollo stesso: nei fold per firmatario si scartano le coppie a cavallo
fra i gruppi, e una negativa casuale — che ha due firmatari diversi — sopravvive alla
valutazione solo se *entrambi* cadono nel gruppo tenuto fuori. Siccome le negative casuali
sono il caso facile (EER 0,009 contro 0,133 sulle abili), il k-fold sulle coppie è valutato
su un insieme in cui il caso facile pesa **3,5 volte tanto**. Dati completi in
[`phase4-protocol-composition.csv`](phase4-protocol-composition.csv).

### Il confronto controllato

Il disegno che isola la sovrapposizione tiene **identiche le coppie di valutazione** in
ogni fold e pareggia i conteggi di addestramento per tipo di coppia; PCA e scaler usano
ciascuno il proprio training, e gli iperparametri sono gli stessi. Viene dalla pull request
#1 e lo abbiamo eseguito nel nostro ambiente:

| Addestramento | AUC combinata | AUC abili | AUC casuali | Immagini in comune con la valutazione |
|---|---:|---:|---:|---:|
| per coppie | 0,9071 | 0,8948 | 0,9812 | 144–168 |
| per firmatario | 0,8999 | 0,8876 | 0,9737 | 0 |

| Condizione | Differenza media | Dev. standard fra fold | Fold concordi | t appaiato, 4 gdl |
|---|---:|---:|---:|---:|
| combinata | **+0,0072** | 0,0074 | 4 su 5 | 2,17 |
| solo abili | **+0,0072** | 0,0086 | 4 su 5 | 1,86 |
| solo casuali | **+0,0075** | 0,0034 | 5 su 5 | 5,01 |

**A parità di coppie valutate la sovrapposizione vale sette millesimi di AUC, non
sessanta.** La media va però letta con la sua dispersione, che è dello stesso ordine: su
cinque fold uno va nella direzione opposta, e nelle due condizioni che contengono le
falsificazioni abili il t appaiato non esclude lo zero. L'effetto è consistente solo sulle
negative casuali, dove tutti e cinque i fold concordano. Detto per esteso: **sulle
falsificazioni abili non abbiamo la potenza per misurare il leakage con cinque fold**, e
affermare 0,0072 come se fosse una stima stabile ripeterebbe in piccolo l'errore dei 6,1
punti.

Resta però vero, e misurato, il motivo per cui la cross validation di questa fase è sui
firmatari: non la dimensione del divario, ma che il k-fold sulle coppie ha una deviazione
fra fold di 0,002 contro 0,042. Una grid search guidata da quel numero sceglierebbe con una
sicurezza che non ha.

Valori per fold in [`phase4-controlled-cv.csv`](phase4-controlled-cv.csv).

## La Random Forest sul solo blocco forma (aggiunta il 2026-12-17)

> *Corretta il 2026-12-18.* La prima versione di questa sezione presentava la Random
> Forest forma come il controllo a parità d'informazione con la CNN, e attribuiva alla
> pressione la sua distanza dalla Random Forest su entrambi i blocchi. Nessuna delle due
> cose era esatta: la correzione e la misura giusta sono nella
> [sezione successiva](#la-random-forest-senza-le-due-colonne-di-pressione-aggiunta-il-2026-12-18).

Aggiunta come controllo per la Fase 6 (decisione 19 di
[`project-context.md`](../docs/project-context.md)). La CNN della Fase 5 vede solo la
maschera binaria, mentre la Random Forest su entrambi i blocchi riceve anche le due
colonne di pressione calcolate sul grigio. La SVM sul solo blocco forma c'era già, la
Random Forest no. Stessa griglia, stessi fold per firmatario, stessa PCA di HOG stimata
dentro ciascun fold; la CV sceglie `max_features` 0,2 e `min_samples_leaf` 5, come per la
Random Forest su entrambi i blocchi. Le righe già pubblicate dei CSV non cambiano: le nuove
sono in fondo a `phase4-validation.csv`, `phase4-grid-search.csv` e `phase4-bootstrap.csv`.

Su validation, aggregazione per massimo:

| Modello | Informazione | EER comb. | EER pulita | EER abili | EER dens. app. | AUC comb. |
|---|---|---|---|---|---|---|
| SVM forma | maschera | 0,111 | 0,029 | 0,177 | 0,162 | 0,950 |
| **Random Forest forma** | maschera | **0,106** | **0,019** | **0,152** | **0,150** | **0,958** |
| Random Forest entrambi | maschera, spessore e pressione | 0,086 | 0,009 | 0,133 | 0,126 | 0,971 |
| CNN, Fase 5, Mac | maschera | 0,114 | 0,044 | 0,171 | 0,162 | 0,954 |

Che cosa si osserva, tutto su validation:

- **A parità d'informazione la Random Forest va meglio della SVM** in tutte e quattro le
  condizioni, da 0,5 punti di EER in combinata a 2,5 sulle abili.
- **Spessore e pressione aggiungono** alla Random Forest 2,0 punti in combinata, 1,0 nella
  pulita, 1,9 sulle abili e 2,5 a densità appaiata. È l'intero blocco di sei colonne, non
  la sola pressione.
- **Contro il pavimento**, la soglia sul coseno di HOG, la Random Forest forma non è
  affermabilmente diversa in nessuna condizione: combinata −0,003 [−0,031; +0,024], pulita
  −0,004 [−0,014; +0,013], abili −0,002 [−0,056; +0,031], densità appaiata −0,012
  [−0,090; +0,048]. Conferma che la sola forma, imparata, non batte il coseno.
- **Contro la CNN** la Random Forest forma ha l'EER più basso in tutte le condizioni: 0,85
  punti in combinata, 2,5 nella pulita, 1,9 sulle abili, pur vedendo meno informazione
  della CNN. Nella prima versione questo punto diceva che la CNN "vede la stessa
  informazione" e ne deduceva che il vantaggio della Random Forest su entrambi i blocchi
  venisse "in parte dal modello e in parte dalla pressione".

*Osservato, non testato*: fra la Random Forest forma e la SVM forma, e fra la Random
Forest forma e la CNN, non è stato fatto un bootstrap.

## La Random Forest senza le due colonne di pressione (aggiunta il 2026-12-18)

**Perché.** Rispondendo alla domanda "come si confrontano modelli che vedono feature
diverse?" abbiamo riletto da dove viene ciascuna colonna (`ink_vector` in
[`src/features/handcrafted.py`](../src/features/handcrafted.py)). Delle sei colonne del
blocco spessore e pressione, **quattro si calcolano dalla maschera binaria**: quantità
d'inchiostro, lunghezza dello scheletro, spessore medio del tratto, componenti connesse.
**Solo `pressure` e `pressure_sd`**, media e deviazione standard del grigio dentro il
tratto, vengono dal grigio. Ne seguono due errori nella sezione precedente:

- la Random Forest forma non vede la stessa informazione della CNN, ne vede **meno**: le
  mancano le quattro colonne calcolate dalla maschera, che la CNN, guardando la maschera,
  può ricavare da sola;
- la distanza fra la Random Forest forma e quella su entrambi i blocchi misura **l'intero
  blocco**, non la pressione. Attribuirla alla pressione era un'ipotesi scritta come se
  fosse una misura.

**Che cosa.** Una Random Forest su entrambi i blocchi **senza le due colonne calcolate sul
grigio**: vede tutto ciò che si ricava dalla maschera, la stessa informazione della CNN, e
differisce dalla Random Forest su entrambi i blocchi solo per quelle due colonne. Stessa
griglia, stessi fold per firmatario, stessa PCA di HOG dentro ciascun fold; la CV sceglie
ancora `max_features` 0,2 e `min_samples_leaf` 5. Nei CSV è `rf_no_pressure`, blocco
`both_no_pressure`; le colonne escluse sono `GRAY_LEVEL_NAMES` in `handcrafted.py`, e lo
script si ferma con un errore se non le trova. Le righe già pubblicate non cambiano, e i
modelli già salvati sono identici byte per byte.

Su validation, aggregazione per massimo:

| Modello | Che cosa vede | EER comb. | EER pulita | EER abili | EER dens. app. | AUC comb. |
|---|---|---|---|---|---|---|
| CNN, Fase 5, Mac | la maschera | 0,114 | 0,044 | 0,171 | 0,162 | 0,954 |
| Random Forest forma | il blocco forma, dalla maschera | 0,106 | 0,019 | 0,152 | 0,150 | 0,958 |
| **Random Forest senza pressione** | tutto ciò che si calcola dalla maschera | **0,109** | **0,015** | **0,167** | **0,150** | **0,958** |
| Random Forest entrambi | la maschera e due colonne dal grigio | 0,086 | 0,009 | 0,133 | 0,126 | 0,971 |

Scomposizione, in punti di EER guadagnati a ogni passo (negativo = peggiora):

| Passo | Che cosa cambia | Combinata | Pulita | Abili | Dens. app. |
|---|---|---|---|---|---|
| CNN → Random Forest senza pressione | solo il modello | 0,52 | 2,95 | 0,43 | 1,19 |
| Random Forest senza pressione → entrambi | solo le due colonne dal grigio | 2,33 | 0,62 | 3,38 | 2,46 |
| Random Forest forma → senza pressione | le quattro colonne dalla maschera | −0,33 | +0,42 | −1,48 | 0,00 |

Che cosa si osserva, tutto su validation:

- **A parità esatta d'informazione la CNN è vicina alla Random Forest** in combinata (0,5
  punti) e sulle abili (0,4). Il modello conta nella condizione pulita, 3,0 punti.
- **Il vantaggio della Random Forest completa sulla CNN viene soprattutto dalle due colonne
  di pressione** in combinata (2,3 punti su 2,85), sulle abili (3,4 su 3,8) e a densità
  appaiata (2,5 su 3,65); nella pulita viene soprattutto dal modello (3,0 su 3,6). La frase
  del 2026-12-17 indicava la direzione giusta, ma solo ora è una misura.
- **Su validation le quattro colonne dalla maschera non portano niente di leggibile**:
  aggiunte al blocco forma spostano l'EER di meno di 1,5 punti, con segno diverso a seconda
  della condizione. Nella CV sui firmatari di training invece aiutano: l'AUC media sale da
  0,858 a 0,879, e con le due colonne di pressione a 0,911
  ([`phase4-grid-search.csv`](phase4-grid-search.csv), configurazione scelta). Due insiemi,
  due metriche diverse (AUC sulle coppie contro EER per query): non si contraddicono, ma
  l'effetto delle quattro colonne su firmatari nuovi resta incerto.
- **Dove aiuta la pressione.** Aiuta meno nella pulita (0,6 punti), dove le negative sono
  firme autentiche della stessa sessione e lo scanner non può agire; aiuta di più sulle
  abili (3,4) e a densità appaiata (2,5), dove entrano le falsificazioni, scansionate in
  un'altra sessione. È compatibile con due spiegazioni che su CEDAR non si separano: la
  traccia dello scanner, oppure una pressione davvero diversa di chi falsifica. Nella
  pulita inoltre l'EER senza pressione è già 0,015, e lo spazio per migliorare è poco.
  *Ipotesi, non conclusione*: il posto per separarle è la Fase 7, con le firme del gruppo
  acquisite in una sola sessione.
- **Contro il pavimento**, la soglia sul coseno di HOG, nessun intervallo esclude lo zero:
  combinata 0,000 [−0,028; +0,028], pulita −0,009 [−0,026; +0,002], abili +0,013
  [−0,042; +0,059], densità appaiata −0,012 [−0,084; +0,061]
  ([`phase4-bootstrap.csv`](phase4-bootstrap.csv)). Sulle abili la stima è peggiore del
  coseno.

*Osservato, non testato*: le scomposizioni sono differenze fra EER misurati su 11
firmatari, senza bootstrap fra i modelli. Il confronto fra la CNN e la Random Forest senza
pressione, e fra le due Random Forest, si fa al test, in Fase 6.

## Che cosa porta alla Fase 6

- **Il controllo a parità d'informazione con le reti è la Random Forest senza le due
  colonne di pressione** (decisione 19, corretta il 2026-12-18), con aggregazione per
  massimo come la Random Forest su entrambi i blocchi. Sul test, la differenza fra le due
  misura il contributo della pressione. La prima versione indicava la Random Forest sul
  solo blocco forma, che vede meno delle reti; se porti anche quella al test lo decide il
  protocollo della Fase 6.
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
  leggermente ottimistici per costruzione. Il numero non distorto sarà quello del test,
  e la Fase 6 valuterà i modelli già fissati.
- L'ablation riusa gli iperparametri di `svm_shape` invece di rifare la griglia per ogni
  sottoinsieme. Confronta i sottoinsiemi a parità di modello, non ciascuno al suo meglio.
- La metrica della grid search è l'AUC sulle **coppie**, mentre il sistema decide per
  **query** aggregando 5 confronti. Le due misure sono correlate ma non identiche.
- Il blocco spessore/pressione si porta dietro il limite di CEDAR descritto sopra.
- **HOG, su queste maschere binarie, usa 4 orientazioni su 9.** Il gradiente di una
  maschera binaria prende solo le direzioni 0°, 45°, 90° e 135°, quindi cinque canali di
  orientazione sono sempre vuoti: 399 colonne su 648 nel HOG grossolano, 5.734 su 9.108
  nel fine. I numeri di questa pagina restano veri, ma il pavimento della soglia sul
  coseno di HOG è ottenuto con un descrittore a quattro orientazioni. Misura in
  [`hog-orientations.md`](hog-orientations.md). Il rimedio, la proposta 5 del contesto,
  non è stato eseguito: decisione del 2026-12-17, il limite si dichiara.
- La colonna `share_not_better` del bootstrap **non è stabile fra
  esecuzioni**: fra il 27 novembre e il 4 dicembre EER, intervalli dell'EER e differenze
  osservate coincidono tutti, mentre quella frazione si muove di qualche millesimo in 30
  righe su 32. Conta repliche in cui la differenza è esattamente zero, quindi è sensibile
  agli ultimi bit dei punteggi. Non va citata: gli intervalli sì.

## Riproduzione

```bash
conda run -n signature-verification python -m src.pipeline.build_features
```

```bash
conda run -n signature-verification python -m src.experiments.classic_models
```

```bash
conda run -n signature-verification python -m src.experiments.classic_models --hog full
```

```bash
conda run -n signature-verification python -m unittest discover -s tests
```

Il primo comando calcola le feature in circa 10 secondi. Il secondo esegue grid search,
modelli, confronto controllato, ablation, importanze e bootstrap in circa 7 minuti. Il
terzo riproduce il primo tentativo, in circa 30 minuti (tempi misurati sul Mac il 2026-12-10). Il quarto esegue il controllo di
protocollo. I modelli addestrati finiscono in `results/models/`, fuori da git.

**Dove la riproduzione è esatta e dove no.** I CSV di questa pagina sono stati rigenerati
il 4 dicembre su macOS con l'ambiente di [`environment.yml`](../environment.yml), e
`phase4-validation.csv`, `phase4-ablation.csv` e `phase4-importances.csv` coincidono byte per
byte col 27 novembre. La pull request #1 aveva rigenerato gli stessi file su Linux x86-64:
lì l'AUC coincide — per esempio 0,9422 sulle abili per la RF — ma l'EER si sposta, 0,1395
invece di 0,1333. Non è un disaccordo sui modelli: su 473 decisioni l'EER avanza a scatti
di circa 0,002, e quella differenza sono tre scatti di soglia prodotti da scarti al quarto
decimale nei punteggi. **In repository stanno i numeri del nostro ambiente**, che sono
anche quelli citati in [`consolidated-results.md`](consolidated-results.md). È un dato
utile per la relazione: su 11 firmatari l'EER è una statistica a scatti, l'AUC no.
