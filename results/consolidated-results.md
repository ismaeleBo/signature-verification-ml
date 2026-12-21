# Risultati consolidati — tutti i numeri in un posto

Aggiornato al 2026-12-09, dopo la Fase 5 e il confronto fra Mac e RTX 3070. Questo documento **non aggiunge misure**:
raccoglie quelle già prodotte dalle fasi, dice per ognuna **su quale insieme** è
misurata e **quale file** la contiene. Serve a scrivere la relazione senza andare a
ripescare i numeri in sei documenti diversi, e a non confonderli fra loro.

> ## ⚠️ Leggere prima di citare qualunque numero
>
> **I numeri della Fase 3 sono su test. Quelli della Fase 4 sono su validation. Non si
> confrontano fra loro.**
>
> Il test set è stato aperto una volta, in Fase 3, perché la regola del piano in quel
> momento lo prevedeva. Dalla Fase 4 in poi è chiuso e si riapre in Fase 6 per tutti i
> modelli insieme. Il confronto corretto fra modelli addestrati e metodi senza
> apprendimento è **solo** quello della tabella 4, dove i metodi senza apprendimento
> sono stati rimisurati su validation sulle stesse immagini.
>
> Validation e test hanno **11 firmatari ciascuno**: differenze di uno o due punti fra
> due righe non sono distinguibili. La tabella 5 dice quali differenze reggono.

Promemoria di lettura: **EER più basso è meglio** (è un tasso di errore), **AUC più alta
è meglio**. Il caso vale 0,5 per entrambe.

---

## 1. Il pavimento senza apprendimento — Fase 3, su **test**

Distanza fra due immagini più una soglia. Nessun apprendimento. Soglia scelta su
validation. Aggregazione dei 5 confronti indicata in colonna.
Fonte: [`phase3-baseline.csv`](phase3-baseline.csv) · documento: [`phase3-baseline.md`](phase3-baseline.md)

| Distanza | Aggr. | EER combinata | EER abili | EER casuali | EER dens. app. | AUC comb. |
|---|---|---|---|---|---|---|
| **IoU su binarie** | **max** | **0,219** | **0,296** | **0,140** | **0,231** | **0,856** |
| IoU su binarie | media | 0,272 | 0,315 | 0,186 | 0,231 | 0,831 |
| IoU su binarie | min | 0,325 | 0,374 | 0,249 | 0,332 | 0,765 |
| ink su binarie | media | 0,297 | 0,326 | 0,268 | 0,429 | 0,763 |
| ink su binarie | max | 0,333 | 0,370 | 0,296 | 0,502 | 0,728 |
| ink su grigie | media | 0,316 | 0,349 | 0,273 | 0,356 | 0,765 |
| MAD su grigie | max | 0,397 | 0,446 | 0,349 | 0,324 | 0,635 |
| MAD su binarie | mean | 0,430 | 0,465 | 0,393 | 0,364 | 0,603 |

**Il pavimento ufficiale della Fase 3**, cioè i numeri che le fasi successive dovevano
battere: EER **0,219** combinata, **0,140** sulle casuali, **0,296** sulle abili,
**0,231** a densità appaiata.

Alla soglia scelta (0,0804), sulla condizione combinata: accuratezza **0,784**,
F1 **0,677**, FAR 0,222, FRR 0,201, AUC 0,856.

| | predetto autentica | predetto falsificazione |
|---|---|---|
| **autentica** (209) | 167 | 42 |
| **falsificazione** (528) | 117 | 411 |

Tre cose che questa tabella dice da sola: **MAD è quasi al caso** (confrontare pixel uno
per uno è troppo rigido); **il massimo batte media e minimo**; **le abili costano più del
doppio delle casuali** (0,296 contro 0,140), quindi un numero unico nasconderebbe quale
problema il sistema sta risolvendo.

---

## 2. Comparatori di forma a confronto — Fase 3, su **validation**

Studio nato dal dubbio che i modelli potessero cavarsela contando l'inchiostro invece di
confrontare la forma. Tutti con aggregazione per **massimo**, tutti su validation.
Fonte: [`phase3-shape-diagnostics.csv`](phase3-shape-diagnostics.csv) · documento: [`phase3-shape-diagnostics.md`](phase3-shape-diagnostics.md)

| Comparatore | EER comb. | EER abili | EER pulita | EER dens. app. | AUC comb. |
|---|---|---|---|---|---|
| ink (nessuna forma) | 0,336 | 0,404 | 0,243 | **0,471** | 0,737 |
| IoU, immagine piena | 0,171 | 0,220 | 0,091 | 0,162 | 0,909 |
| IoU, centroidi allineati | 0,144 | 0,201 | 0,080 | 0,134 | 0,932 |
| chamfer | 0,130 | 0,186 | 0,049 | 0,187 | 0,933 |
| **coseno di HOG** | **0,125** | 0,192 | **0,038** | 0,195 | **0,939** |
| coseno di HOG su grigio | 0,115 | 0,178 | 0,028 | 0,171 | 0,951 |
| chamfer su scheletro | 0,145 | 0,201 | 0,049 | 0,179 | 0,923 |
| coseno di HOG su scheletro | 0,144 | 0,211 | 0,042 | 0,179 | 0,928 |

**Il controllo decisivo è la colonna a densità appaiata.** `ink`, che guarda solo la
quantità d'inchiostro, lì crolla a 0,471, cioè al caso: tutto il suo risultato veniva
dalla quantità. IoU invece tiene (0,162 contro 0,171 in combinata). **La forma è
segnale vero, e il sospetto era infondato.**

Era infondato anche perché nasceva da un confronto sbagliato: `ink` veniva messo con la
*sua* aggregazione migliore contro IoU con la *sua*. **A parità di aggregazione** il
divario è di 7,4 punti su test e **18,4 su validation**.

**Il solo allineamento sui centroidi vale 2,7 punti** (0,171 → 0,144) senza imparare
niente. Chamfer e coseno di HOG scendono ancora, ma **peggiorano a densità appaiata**: è
il motivo per cui la regola di scelta non guarda solo la condizione combinata.

> Le differenze fra questa tabella e la tabella 4 per lo stesso comparatore vengono dal
> **centraggio**: qui l'esperimento A è su immagine piena non centrata, e l'unica riga
> centrata usa uno spostamento dentro il riquadro 128×256; in Fase 4 il centraggio è su
> tela 192×384 e non perde inchiostro.

---

## 3. Spessore e pressione da soli — Fase 3, su **validation**

La domanda era se spessore e pressione fossero segnale sullo scrivente o solo un residuo
dell'artefatto di scanner. La risposta si legge nella **condizione pulita**, dove
entrambe le immagini sono autentiche e l'artefatto non può agire.
Fonte: [`phase3-shape-diagnostics.csv`](phase3-shape-diagnostics.csv)

| Misura, da sola | AUC pulita | EER pulita | AUC comb. |
|---|---|---|---|
| solo spessore del tratto | **0,862** | 0,230 | 0,781 |
| solo pressione (intensità dentro il tratto) | **0,832** | 0,258 | 0,770 |
| solo variabilità della pressione | 0,740 | 0,334 | 0,721 |

Il caso vale 0,5. Una sola misura di spessore distingue due scriventi con AUC 0,862 **in
una condizione in cui l'artefatto di sessione non può agire**: è segnale vero sullo
scrivente, e per questo lo scheletro — che azzera lo spessore per costruzione — è rimasto
un controllo e non la rappresentazione principale.

---

## 4. Modelli addestrati — Fase 4, su **validation**

Questa è **la tabella da cui si confrontano i modelli**, perché i metodi senza
apprendimento (righe in corsivo) sono rimisurati su validation sulle stesse immagini
centrate. Fonte: [`phase4-validation.csv`](phase4-validation.csv) · documento: [`phase4-svm.md`](phase4-svm.md)

| Modello | Aggr. | EER comb. | EER pulita | EER abili | EER dens. app. | AUC comb. |
|---|---|---|---|---|---|---|
| **Random Forest, entrambi i blocchi** | **max** | **0,086** | **0,009** | **0,133** | **0,126** | **0,971** |
| Random Forest, entrambi | media | 0,092 | 0,011 | 0,144 | 0,159 | 0,963 |
| SVM entrambi (lineare, C = 1) | media | 0,096 | 0,011 | 0,159 | 0,159 | 0,958 |
| SVM entrambi (lineare, C = 1) | max | 0,106 | 0,019 | 0,144 | 0,150 | 0,959 |
| Random Forest, solo forma ¹ | max | 0,106 | 0,019 | 0,152 | 0,150 | 0,958 |
| *soglia su coseno di HOG* | *max* | *0,109* | *0,023* | *0,154* | *0,162* | *0,950* |
| Random Forest, senza pressione ² | max | 0,109 | 0,015 | 0,167 | 0,150 | 0,958 |
| *soglia su chamfer* | *max* | *0,110* | *0,034* | *0,186* | *0,171* | *0,946* |
| SVM forma (lineare, C = 1) | max | 0,111 | 0,029 | 0,177 | 0,162 | 0,950 |
| Random Forest, senza pressione ² | media | 0,118 | 0,019 | 0,173 | 0,171 | 0,954 |
| SVM forma (lineare, C = 1) | media | 0,125 | 0,029 | 0,192 | 0,207 | 0,943 |
| Random Forest, solo forma ¹ | media | 0,125 | 0,034 | 0,177 | 0,207 | 0,950 |
| *soglia su IoU* | *max* | *0,148* | *0,076* | *0,186* | *0,142* | *0,933* |
| SVM spessore/pressione (RBF, C = 10, γ = 0,01) | max | 0,152 | 0,095 | 0,186 | 0,207 | 0,927 |
| SVM spessore/pressione (RBF) | media | 0,158 | 0,087 | 0,201 | 0,215 | 0,918 |

¹ Aggiunta il 2026-12-17 come controllo per la Fase 6 (decisione 19 di
[`project-context.md`](../docs/project-context.md)). Vede il solo blocco forma. La prima
versione di questa nota diceva "la stessa informazione della CNN": ne vede meno, perché
quattro colonne del secondo blocco si calcolano dalla maschera (corretto il 2026-12-18).

² Aggiunta il 2026-12-18: entrambi i blocchi senza `pressure` e `pressure_sd`, le due
colonne calcolate sul grigio. Vede tutto ciò che si calcola dalla maschera, ed è il
controllo a parità d'informazione con le reti. Lettura in [`phase4-svm.md`](phase4-svm.md).

**Il pavimento su validation** è la soglia sul **coseno di HOG con aggregazione per
massimo**: 0,109 combinata. Il miglior modello addestrato lo batte di **2,3 punti**.

Tre letture, tutte importanti per la relazione:

1. **La sola forma, imparata, non batte la soglia sul coseno di HOG** (SVM 0,111,
   Random Forest 0,106, contro 0,109; per la Random Forest la differenza non è
   affermabile, §5). Neanche tutto ciò che si calcola dalla maschera basta: la Random
   Forest senza le due colonne di pressione dà 0,109, quanto il pavimento. Il guadagno
   arriva aggiungendo `pressure` e `pressure_sd`, calcolate sul grigio, e se venga dalla
   mano o dallo scanner su CEDAR non si può separare.
2. **Il solo spessore/pressione è chiaramente peggiore del pavimento** (0,152). È
   segnale vero, ma funziona *in aggiunta* alla forma, non al suo posto.
3. L'IoU senza centraggio, il migliore della Fase 3, vale su validation 0,171. **Il solo
   centraggio lo porta a 0,148 e i comparatori migliori a 0,109**: buona parte del salto
   rispetto alla Fase 3 non viene dall'apprendimento, ma dall'allineamento e da
   comparatori migliori. Da dire in relazione, perché è esattamente il tipo di merito che
   si attribuisce per sbaglio al modello.

---

## 5. Quanto di tutto questo si può affermare — bootstrap appaiato sui firmatari

2000 repliche, ricampionando gli **11 firmatari** di validation (non le decisioni: quelle
di una stessa persona condividono i riferimenti). Confronto col pavimento, cioè la soglia
sul coseno di HOG. **Differenza negativa = il modello è meglio.** Se l'intervallo al 95%
contiene lo zero, **la differenza non è affermabile**.
Fonte: [`phase4-bootstrap.csv`](phase4-bootstrap.csv)

| Modello | Condizione | Differenza di EER | IC 95% | Affermabile? |
|---|---|---|---|---|
| Random Forest, max | combinata | −0,023 | [−0,051; +0,008] | no |
| Random Forest, max | **pulita** | **−0,015** | **[−0,035; −0,002]** | **sì** |
| Random Forest, max | abili | −0,021 | [−0,074; +0,019] | no |
| Random Forest, max | densità appaiata | −0,036 | [−0,127; +0,029] | no |
| SVM entrambi, media | pulita | −0,013 | [−0,030; 0,000] | al limite |
| SVM forma, max | combinata | +0,002 | [−0,014; +0,028] | no, ed è peggiore |
| Random Forest forma, max ¹ | combinata | −0,003 | [−0,031; +0,024] | no |
| Random Forest forma, max ¹ | pulita | −0,004 | [−0,014; +0,013] | no |
| Random Forest senza pressione, max ² | combinata | 0,000 | [−0,028; +0,028] | no |
| Random Forest senza pressione, max ² | pulita | −0,009 | [−0,026; +0,002] | no |
| SVM spessore/pressione, max | pulita | +0,072 | [+0,036; +0,104] | sì, **peggiore** |

**L'unico miglioramento dimostrato è quello della Random Forest nella condizione
pulita.** Nelle altre condizioni la Random Forest è avanti nell'81–93% delle repliche, ma
l'intervallo contiene lo zero: con 11 firmatari non si può affermare. **Questa riga da
sola rende l'esperimento E5 della Fase 6 — tre seed di split — non più un'aggiunta ma una
necessità.**

---

## 6. Che cosa usano i modelli — importanze e ablation

### Importanza per gruppo di colonne

Calo di AUC su validation permutando **insieme** tutte le colonne di un gruppo.
Fonte: [`phase4-importances.csv`](phase4-importances.csv) · figura: [`../media/phase4-importances.png`](../media/phase4-importances.png)

| Gruppo | Colonne | Calo AUC, SVM | Calo AUC, Random Forest |
|---|---|---|---|
| **spessore e pressione** | 6 | **0,160** | **0,106** |
| geometria | 58 | 0,052 | 0,036 |
| misure di coppia | 3 | 0,033 | 0,052 |
| HOG (dopo PCA) | 32 | 0,017 | 0,004 |

**Sei colonne contano più delle altre 93 messe insieme.** E **HOG dentro il vettore non
conta quasi nulla**: l'informazione di HOG arriva al modello attraverso il **coseno di
coppia**, che per la Random Forest è la feature singola più usata.

### Ablation sul blocco forma

Stesso modello, sottoinsiemi diversi di colonne, aggregazione per massimo.
Fonte: [`phase4-ablation.csv`](phase4-ablation.csv)

| Sottoinsieme | Colonne | EER comb. | AUC comb. |
|---|---|---|---|
| **solo geometria** | 58 | **0,096** | 0,949 |
| solo misure di coppia | 3 | 0,106 | 0,952 |
| forma completa | 93 | 0,111 | 0,950 |
| forma senza misure di coppia | 90 | 0,133 | 0,940 |
| solo HOG | 32 | 0,191 | 0,886 |

**La sola geometria (0,096) batte la forma completa (0,111).** Mettere HOG nel vettore
peggiora. La lezione vale oltre questo modello: confrontare due firme **dimensione per
dimensione** (`|f_a − f_b|`) funziona per poche feature con un significato — spessore,
momenti, profili — ma per descrittori densi come HOG funziona meglio una **misura di
somiglianza globale**. È un argomento in più per la CNN della Fase 5, che impara da sé
come confrontare.

---

## 7. I due protocolli di cross validation — e perché il divario non è la misura del leakage

> **Corretto il 2026-12-03.** Questa sezione affermava che il divario fra i due
> protocolli *è* la misura del data leakage, e lo definiva il numero più istruttivo del
> progetto. **L'affermazione era sbagliata**, perché il confronto non isolava il leakage.
> La segnalazione viene dalla pull request #1; la verifica qui sotto è nostra, eseguita
> sul nostro codice.

La stessa SVM, gli stessi iperparametri, due protocolli di cross validation diversi.
La tabella conserva i valori del 27 novembre e **nessuno script la rigenera più**: la
funzione che la produceva è stata sostituita dal confronto controllato, e il CSV che la
conteneva è stato rimosso. I numeri restano citabili come misura storica, non come numero
riproducibile con un comando.

| Protocollo | AUC media | Dev. standard fra fold |
|---|---|---|
| k-fold sulle **coppie** | 0,966 | 0,002 |
| k-fold sui **firmatari** | 0,905 | 0,042 |

I due numeri sono misurati correttamente. **Quello che non si può dire è che la loro
differenza sia il leakage**, perché i due protocolli non differiscono solo per la
sovrapposizione di immagini: differiscono anche per **che cosa viene valutato**.

Nei fold per firmatario si scartano le coppie a cavallo fra i gruppi. Una negativa
casuale ha due firmatari diversi, quindi sopravvive alla *valutazione* solo se entrambi
cadono nel gruppo tenuto fuori: è un evento raro. Misurato con
[`src/experiments/cv_protocol_composition.py`](../src/experiments/cv_protocol_composition.py), dati in
[`phase4-protocol-composition.csv`](phase4-protocol-composition.csv):

| | k-fold sui firmatari | k-fold sulle coppie |
|---|---|---|
| negative casuali fra le negative, **nella parte valutata** | **14,4%** (12,4–17,0%) | **50,0%** (49,5–50,6%) |
| negative casuali fra le negative, nell'addestramento | 44,2% (43,2–44,9%) | 50,0% |
| coppie di addestramento | 13.817 | 14.573 (1,05×) |

E le negative casuali sono il **caso facile**: la stessa Random Forest dà EER 0,009 nella
condizione pulita e 0,133 sulle abili (tabella 4). Il k-fold sulle coppie calcola quindi
l'AUC su un insieme di valutazione in cui il caso facile pesa **3,5 volte tanto**.

**Conclusione corretta**: i 6,1 punti mescolano almeno tre effetti — sovrapposizione di
immagini e firmatari, composizione della parte valutata, e in misura minore la dimensione
dell'addestramento (1,05×). La parte attribuibile al leakage è molto più piccola.

### Il numero controllato

Il disegno che isola la sovrapposizione tiene **identiche le coppie di valutazione** in
ogni fold e pareggia i conteggi di addestramento per tipo di coppia. Viene dalla pull
request #1, ed è stato **eseguito nel nostro ambiente** il 4 dicembre: codice in
[`src/experiments/classic_models.py`](../src/experiments/classic_models.py), funzione `compare_cv_protocols` (prima `cv_pairs_vs_signers`), dati
in [`phase4-controlled-cv.csv`](phase4-controlled-cv.csv).

| Condizione | Differenza media di AUC | Dev. standard fra fold | Fold concordi | t appaiato, 4 gdl |
|---|---:|---:|---:|---:|
| combinata | **+0,0072** | 0,0074 | 4 su 5 | 2,17 |
| solo abili | **+0,0072** | 0,0086 | 4 su 5 | 1,86 |
| solo casuali | **+0,0075** | 0,0034 | 5 su 5 | 5,01 |

Sette millesimi di AUC, non sessanta. Ma la dispersione è dello stesso ordine della media:
un fold su cinque va nella direzione opposta, e nelle due condizioni che contengono le
falsificazioni abili il t appaiato **non esclude lo zero**. L'effetto è consistente solo
sulle negative casuali. Da citare così: a parità di coppie valutate il leakage è piccolo,
e **sulle falsificazioni abili cinque fold non bastano a misurarlo**.

**Quello che resta vero, e non dipende da questa correzione**: il k-fold sulle coppie
mette la stessa immagine e lo stesso firmatario in addestramento e in valutazione, e la
sua deviazione standard fra fold (0,002 contro 0,042) descrive una stabilità che non ha —
una grid search guidata da quel numero sceglierebbe con una sicurezza che non ha. Lo
split e la cross validation **per firmatario** restano la scelta corretta.

**Per la relazione**: non presentare il divario come la misura del leakage. Presentarlo
come l'esempio di un confronto apparentemente pulito che in realtà muove tre cose insieme,
e il confronto controllato come il modo di isolarne una — con la sua dispersione, non con
la sola media. È un contenuto migliore di quello di prima.

---

## 8. L'artefatto di acquisizione, misurato

Random Forest addestrata su feature **deliberatamente cieche alla forma** — statistiche
globali di intensità, geometria, dimensione del file — validata in GroupKFold sui
firmatari. Il compito è distinguere autentiche da falsificate. Il caso vale 0,500.
Fonte: [`acquisition-artifact.csv`](acquisition-artifact.csv) · documento: [`phase1-preprocessing.md`](phase1-preprocessing.md)

| Stadio | Feature | Accuratezza | AUC | Lettura |
|---|---|---|---|---|
| **raw** — immagini originali | 15 | **1,000** | 1,000 | il problema, per intero |
| **gray** — preprocessate, grigio normalizzato | 9 | 0,729 | 0,792 | gran parte eliminata, resta un canale |
| **bin** — preprocessate, binarizzate | 3 | **0,501** | 0,494 | **esattamente il caso: artefatto eliminato** |

Le feature più usate allo stadio raw sono i percentili di intensità e la media: nessuna
descrive la scrittura.

### Quale statistica porta l'artefatto

Lo stesso test, sulle sole immagini **originali**, ristretto a sottoinsiemi di feature.
Fonte: [`acquisition-artifact-subsets.csv`](acquisition-artifact-subsets.csv)

| Sottoinsieme | Feature | Accuratezza | AUC |
|---|---|---|---|
| tutte | 15 | **1,000** | 1,000 |
| solo intensità | 10 | **1,000** | 1,000 |
| solo geometria e byte del file | 5 | 0,760 | 0,836 |
| **solo la media dei pixel** | **1** | **0,973** | **0,990** |
| solo i livelli di grigio distinti | 1 | 0,833 | 0,877 |

**La sola luminosità media dell'immagine separa le classi al 97,3%.** È il numero più
efficace che abbiamo per spiegare perché CEDAR grezzo non si può usare così com'è, ed era
il debito aperto numero 1 perché nessuno script lo rigenerava: chiuso il 2026-12-04, i
cinque valori si ritrovano identici alla terza cifra.

È il risultato che giustifica due decisioni: il preprocessing **per-immagine**, e la
**variante binaria come rappresentazione principale**.

### Lo stesso test sui descrittori: che cosa misura e che cosa no

> **Questa sezione è stata riscritta il 2026-12-05.** Il 2026-12-04 applicava il test
> della tabella 8 ai descrittori di forma e ne traeva tre conclusioni: che la
> binarizzazione non elimina l'artefatto, che i nostri descrittori sono più robusti di un
> ResNet, che spessore e pressione non sono il blocco più contaminato. **Sono ritirate
> tutte e tre.** Il test della tabella 8 è valido perché le sue feature sono cieche alla
> forma; un descrittore di forma che predice l'etichetta da una firma sola può vedere i
> tratti della falsificazione invece dello scanner, e in CEDAR, dove l'etichetta coincide
> con la sessione, le due cause non si separano. Percorso completo in
> [`frozen-resnet.md`](frozen-resnet.md).

Fonte: [`resnet-label-prediction.csv`](resnet-label-prediction.csv). Training e validation, 44 firmatari,
test escluso. Accuratezza nel predire autentica/falsificata da **una** firma; il caso vale
0,500. Riduzione a 32 e 6 componenti dentro la pipeline, per confrontare a parità di
dimensioni.

| Descrittore | Tutte | A 32 | A 6 |
|---|---|---|---|
| nostro: geometria | 0,6056 | 0,5677 | 0,5331 |
| nostro: hog | 0,6075 | 0,6122 | 0,5710 |
| nostro: spessore e pressione | 0,5914 | — | 0,5914 |
| ResNet, maschera binaria | 0,6695 | 0,6615 | 0,6193 |
| ResNet, grigio | 0,8049 | 0,7732 | 0,6927 |

**L'unica lettura pulita è il contributo dell'intensità**: stesso descrittore, stesse
dimensioni, stessa forma, e passare dalla binaria al grigio aggiunge **da 7 a 14 punti**.
È coerente con la tabella 8 (0,729 sul grigio con feature cieche alla forma), ed è il motivo
per tenere la pipeline binaria.

Nel confronto a sei dimensioni, lo scarto tra spessore e pressione e HOG è
dello stesso ordine della variabilità osservata tra Mac e Linux (circa due
punti di accuratezza). L'ordinamento descrive questa configurazione.

---

## 8bis. HOG scritto a mano contro ResNet-18 congelato

Proposta 1 del contesto, eseguita il 2026-12-04 e **rivista il 2026-12-05**, per decidere
se la nostra rappresentazione è il collo di bottiglia della Fase 4, **prima** di spendere la
Fase 5. Il descrittore è
sostituito dentro la stessa catena: stesse immagini, stesso split, stessi fold, stesso
classificatore, stessa griglia. Documento: [`frozen-resnet.md`](frozen-resnet.md) ·
dati: [`frozen-resnet.csv`](frozen-resnet.csv),
[`frozen-resnet-bootstrap.csv`](frozen-resnet-bootstrap.csv)

| Ingresso | EER abili, coseno/max | EER abili, SVM/media |
|---|---:|---:|
| HOG | 0,1542 | 0,1585 |
| ResNet binario nativo | 0,1966 | 0,1142 |
| ResNet grigio nativo | 0,1628 | 0,0909 |

I 24 confronti sulla stessa maschera nativa hanno IC appaiati che includono zero.
Lo stesso accade negli 8 confronti aggiuntivi con resize. Dei 64 intervalli nominali
quattro escludono lo zero, tutti con la SVM sul grigio. Sulle abili la stima arriva a
−0,0676 con IC [−0,1057; −0,0166]. La selezione della variante sugli stessi 11
firmatari rende esplorativo il risultato. Il dataset lascia indeterminato quanto
del segnale sul grigio dipenda dalla scrittura e quanto dalla sessione di acquisizione.

---

## 8ter. Il nostro HOG usa quattro orientazioni su nove

Una proprietà del descrittore, non una prestazione: nessun numero di Fase 4 cambia, cambia
come si leggono. Documento: [`hog-orientations.md`](hog-orientations.md) · dati:
[`hog-orientations.csv`](hog-orientations.csv), [`hog-blur.csv`](hog-blur.csv)

Su una maschera binaria il gradiente a differenze centrali ha componenti in {−1, 0, 1} e
prende **solo quattro direzioni**: 0°, 45°, 90°, 135°. Misurato su tutte le 2.640 maschere:
esattamente 4 angoli distinti. Delle 9 orientazioni di HOG ne vivono 4.

| | Colonne sempre nulle |
|---|---|
| HOG grossolano (nel vettore) | 399 su 648 |
| HOG fine (coseno di coppia, la feature più usata dalla RF) | **5.734 su 9.108** |

Una sfocatura gaussiana di mezzo pixel prima di HOG riporta le orientazioni vive a 9 e le
colonne vive del HOG grossolano da 233 a 530 (su 300 maschere). Sul coseno/max gli IC della differenza di EER includono zero in tutte e quattro le condizioni esaminate. [Confronti appaiati](hog-ablations-validation.csv).

---

## 8quater. La CNN a due rami — Fase 5, su **validation**

Stesse decisioni e stesse immagini centrate della tabella 4, quindi le righe si
confrontano con quelle. Documento: [`phase5-cnn.md`](phase5-cnn.md) · dati:
[`phase5-validation.csv`](phase5-validation.csv), [`phase5-bootstrap.csv`](phase5-bootstrap.csv),
e i file `phase5-attempt1-*` per il primo tentativo

| Modello | Aggr. | EER comb. | EER pulita | EER abili | EER dens. app. |
|---|---|---|---|---|---|
| Random Forest, Fase 4 (tabella 4) | max | **0,0857** | **0,0086** | **0,1333** | **0,1259** |
| *soglia sul coseno di HOG (tabella 4)* | *max* | *0,1090* | *0,0233* | *0,1542* | *0,1624* |
| CNN con BatchNorm, adottata | max | 0,1142 | 0,0443 | 0,1714 | 0,1624 |
| CNN con BatchNorm, adottata | media | 0,1152 | 0,0528 | 0,1628 | 0,1505 |
| *baseline con embedding a pesi casuali, coseno* | *media* | *0,1195* | *0,0424* | *0,1732* | *0,1505* |
| CNN del piano, senza normalizzazione | max | 0,1913 | 0,1057 | 0,2389 | 0,1870 |

Bootstrap appaiato sui firmatari, CNN adottata contro i due riferimenti: **"CNN peggiore"
in 3 confronti su 16, tutti nella condizione pulita** — contro la Random Forest +0,0357
[+0,0125; +0,0589] con aggregazione per massimo — e "non affermabile" negli altri 13.
Mai "CNN migliore".

Da citare così: **una CNN piccola addestrata da zero su 33 firmatari non supera le feature
scritte a mano con la Random Forest**, e i suoi numeri sono vicini a quelli di una
baseline con embedding a pesi casuali (la stessa rete non addestrata, coseno fra
embedding). Le due configurazioni differiscono per pesi e funzione di confronto: la
vicinanza non isola il contributo dell'addestramento. La rete del piano, senza normalizzazione, era
peggio ancora: durante l'addestramento si spegnevano 59 canali su 128 dell'ultimo strato.

---

## 8quinquies. La stessa CNN su due macchine — Mac contro RTX 3070, su **validation**

Stesso codice, seed, split e ingressi; cambia solo la macchina. Documento:
[`platform-comparison.md`](platform-comparison.md) · dati:
[`platform-comparison.csv`](platform-comparison.csv) e i file `phase5-cuda-*`

| Rete adottata, EER | Mac | 3070 | Differenza 3070 − Mac [IC 95%] |
|---|---|---|---|
| media, combinata | 0,1152 | 0,1395 | +0,0243 [+0,0010; +0,0401] |
| media, densità appaiata | 0,1505 | 0,1952 | +0,0447 [−0,0287; +0,0677] |
| massimo, combinata | 0,1142 | 0,1047 | −0,0095 [−0,0272; +0,0196] |
| massimo, pulita | 0,0443 | 0,0528 | +0,0086 [−0,0102; +0,0223] |

Le righe sono quattro delle otto: tutte nel CSV. Ogni macchina ripete sé stessa con
differenza zero, la rete non addestrata dà EER identici sulle due (i punteggi differiscono
alla sesta cifra), ma le reti addestrate
sono diverse: epoca scelta 3 contro 2, EER che si spostano fino a 4,5 punti in una cella.
Su entrambe la CNN non batte mai la Random Forest né il coseno di HOG, ed è peggiore della
Random Forest nella condizione pulita.

Da citare così: **cambiare soltanto la macchina sposta l'EER della CNN quanto le
differenze fra modelli che stavamo leggendo**. Il bootstrap sui firmatari non contiene
questa variabilità: per la CNN servono più addestramenti con seed diversi.

**Tre seed per macchina (2026-12-18).** Seed 42, 1042 e 2042 su entrambe le macchine. Dati:
[`phase5-seeds.csv`](phase5-seeds.csv), [`phase5-seed-spread.csv`](phase5-seed-spread.csv),
[`phase5-seed-score-agreement.csv`](phase5-seed-score-agreement.csv) ·
documenti: [`phase5-cnn.md`](phase5-cnn.md), [`platform-comparison.md`](platform-comparison.md)

| Rete adottata, massimo, EER | Mac, media ± dev. std. | 3070, media ± dev. std. | Cambia solo il seed | Cambia solo la macchina | 3070 − Mac |
|---|---|---|---|---|---|
| combinata | 0,124 ± 0,010 | 0,116 ± 0,012 | 1,41 punti | 0,78 punti | −0,78 punti, 3070 più bassa in 3 seed su 3 |
| pulita | 0,048 ± 0,008 | 0,046 ± 0,008 | 0,98 punti | 0,71 punti | −0,15 punti, 2 seed su 3 |

Sui sei addestramenti la combinata va da 0,105 a 0,133; lo 0,114 del Mac è il migliore dei
tre seed del Mac, ma il seed 42 era fissato prima: non è una selezione. Da citare così:
**nei tre seed, cambiare macchina sposta l'EER della CNN dello stesso ordine di grandezza
che cambiare seed**; la macchina sposta di più in tre celle su otto. Descrizione su tre
seed per macchina, non un test. *Corretto dopo la revisione della PR #8*: la frase da
citare diceva «quanto cambiare seed, non di più».

---

## 9. Conteggi del dataset, degli split e delle coppie

| | Valore | Fonte |
|---|---|---|
| Immagini totali | 2.640 | [`cedar-inventory.md`](cedar-inventory.md) |
| Firmatari | 55 | idem |
| Autentiche / falsificate per firmatario | 24 / 24 | idem |
| Dimensioni originali distinte | 1.937 | idem |
| Duplicati per contenuto, file corrotti | 0, 0 | idem |
| Immagini con righe di scansione rimosse | 10, di cui 8 falsificate | [`phase1-preprocessing.md`](phase1-preprocessing.md) |
| Dimensione dopo il preprocessing | 128 × 256 | idem |
| Riferimenti registrati per firmatario | 5 | `data/splits/split_seed42.json` |

| Insieme | Firmatari | Immagini | Decisioni | Confronti a coppie |
|---|---|---|---|---|
| train | 33 | 1.584 | — | 18.216 coppie bilanciate 1:1 |
| validation | 11 | 528 | **737** | 3.685 |
| test | 11 | 528 | **737** | 3.685 |

Le 737 decisioni di validation e test si scompongono in **209 positive, 264 negative
abili, 264 negative casuali**. Fonte: [`pair-counts.csv`](pair-counts.csv).

Coppie generabili dentro il training, prima del bilanciamento: 9.108 positive, 19.008
negative abili, 304.128 negative casuali.

---

## 10. Il numero da citare, per affermazione

Scorciatoia per la relazione: per ogni cosa che vogliamo affermare, il numero e la fonte.

| Affermazione | Numero | Insieme | Fonte |
|---|---|---|---|
| Su CEDAR grezzo si può barare guardando solo l'intensità | accuratezza 1,000 | tutte le 2.640 immagini | tabella 8 |
| Il preprocessing elimina l'artefatto | 1,000 → 0,501 | idem | tabella 8 |
| Basta **una** feature: la luminosità media | accuratezza 0,973, AUC 0,990 | tutte le 2.640 immagini | sezione 8 |
| Il metodo più semplice sbaglia 1 volta su 5 | EER 0,219 | **test** | tabella 1 |
| Le falsificazioni abili costano il doppio delle casuali | 0,296 contro 0,140 | **test** | tabella 1 |
| La forma è segnale vero, non densità mascherata | ink crolla a 0,471 a densità appaiata, IoU tiene a 0,162 | validation | tabella 2 |
| L'allineamento da solo vale 2,7 punti | 0,171 → 0,144 | validation | tabella 2 |
| Spessore e pressione sono segnale sullo scrivente | AUC 0,862 nella condizione pulita | validation | tabella 3 |
| Il miglior modello | EER 0,086 comb., 0,009 pulita | validation | tabella 4 |
| Il margine sul pavimento | 2,3 punti | validation | tabella 4 |
| …ma non è affermabile tranne nella condizione pulita | IC [−0,051; +0,008] contro [−0,035; −0,002] | validation | tabella 5 |
| Sei feature contano più delle altre 93 | calo AUC 0,160 contro 0,102 in totale | validation | tabella 6 |
| Il k-fold sulle coppie dà una stima irrealisticamente stabile | dev. standard fra fold 0,002 contro 0,042 | training | tabella 7 |
| Il divario di 6,1 punti **non** è la misura del leakage | nella parte valutata le negative facili pesano 3,5 volte tanto | training | tabella 7 |
| A parità di coppie valutate il leakage è piccolo | +0,0072 di AUC, dev. standard 0,0074 | training | sezione 7 |
| …e sulle abili cinque fold non bastano a misurarlo | t appaiato 1,86 su 4 gradi di libertà | training | sezione 7 |
| La PCA stimata una volta sola gonfiava la stima di CV | fra 0,0018 e 0,0093 di AUC, 0,0000 sul blocco senza HOG | training | `phase4-grid-search.csv` |
| Un descrittore appreso non batte il nostro, a parità di tutto | tutti gli IC bootstrap contengono lo zero | validation | sezione 8bis |
| Sulle maschere binarie HOG usa 4 orientazioni su 9 | 4 angoli distinti su 2.640 maschere; 5.734 colonne su 9.108 sempre nulle nel HOG del coseno | tutte le 2.640 immagini | sezione 8ter |
| Il grigio aggiunge capacità di predire l'etichetta da una firma sola | da +0,073 a +0,135 di accuratezza, stesso descrittore e dimensioni | training e validation | sezione 8 |
| Un test sull'artefatto è valido solo con feature cieche alla forma | in CEDAR etichetta e sessione coincidono | — | sezione 8 |
| Una CNN addestrata da zero non supera la Random Forest | 0,114 contro 0,086 comb.; nella pulita peggiore, IC [+0,0125; +0,0589] | validation | sezione 8quater |
| Una baseline con embedding a pesi casuali ottiene EER vicini alla CNN (non isola l'effetto dell'addestramento: cambia anche la funzione di confronto) | 0,1152 contro 0,1195 comb., aggregazione media, senza bootstrap fra le due | validation | sezione 8quater |
| Senza normalizzazione la rete del piano perde metà dell'ultimo strato | 59 canali su 128 mai attivi dopo l'addestramento, 6 all'inizio | training | sezione 8quater |
| L'addestramento della CNN si riproduce dal seed, sulla stessa macchina | rieseguito: stessi CSV, pesi identici bit per bit; pilota con differenza zero sul Mac e sulla 3070; il 2026-12-18 anche l'addestramento completo sulla 3070 | — | `phase5-cnn.md`, `platform-comparison.md` |
| Cambiare macchina sposta l'EER della CNN di alcuni punti | fino a +0,0447 in una cella; epoca scelta 3 contro 2 | validation | sezione 8quinquies |
| …ma non le conclusioni della Fase 5 | su entrambe la CNN non batte mai un riferimento ed è peggiore della RF nella pulita | validation | sezione 8quinquies |
| Cambiare seed e cambiare macchina spostano l'EER della CNN dello stesso ordine di grandezza | massimo, combinata: 1,41 punti cambiando solo il seed, 0,78 solo la macchina; la macchina sposta di più in 3 celle su 8; sei addestramenti da 0,105 a 0,133 | validation | sezione 8quinquies |

---

## Come si rigenera ogni tabella

```bash
conda run -n signature-verification python -m src.experiments.acquisition_artifact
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
conda run -n signature-verification python -m src.pipeline.extract_resnet
```

```bash
conda run -n signature-verification python -m src.experiments.resnet_comparison
```

```bash
conda run -n signature-verification python -m src.experiments.siamese_cnn
```

```bash
conda run -n signature-verification python -m src.experiments.siamese_cnn --attempt 1
```

```bash
conda run -n signature-verification python -m src.experiments.platform_comparison
```

```bash
conda run -n signature-verification python -m unittest discover -s tests
```

Nell'ordine: tabella 8, tabella 1, tabelle 2 e 3, le feature, tabelle 4–7, la tabella di
composizione della sezione 7, l'orientazione di HOG della sezione 8ter, l'embedding del
ResNet, le tabelle delle sezioni 8bis e dei descrittori, i due tentativi della CNN della
sezione 8quater, il confronto fra macchine della sezione 8quinquies (che richiede anche i
file `phase5-cuda-*` della 3070), e i controlli di protocollo. I primi quattro comandi
richiedono che `src.pipeline.preprocess` e `src.pipeline.make_split` siano già stati eseguiti.

Tutti i seed sono fissati e i file si rigenerano identici, con **una eccezione misurata**:
la colonna `share_not_better` di `phase4-bootstrap.csv` si muove di qualche
millesimo fra esecuzioni, perché conta repliche in cui la differenza di EER è esattamente
zero. EER, intervalli dell'EER e differenze osservate restano identici. Quella colonna non
va citata; gli intervalli sì.
