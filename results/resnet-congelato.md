# HOG scritto a mano contro ResNet-18 congelato

Eseguito il 2026-12-04. È la **proposta 1** di
[`../docs/contesto-progetto.md`](../docs/contesto-progetto.md) §5. Codice:
[`src/resnet_features.py`](../src/resnet_features.py) (estrazione),
[`src/resnet_check.py`](../src/resnet_check.py) (confronto). Tabelle:
[`resnet-congelato.csv`](resnet-congelato.csv),
[`resnet-congelato-bootstrap.csv`](resnet-congelato-bootstrap.csv),
[`resnet-artefatto.csv`](resnet-artefatto.csv).

**Tutto su validation.** Il test resta chiuso fino alla Fase 6.

## La domanda

L'analisi delle importanze di Fase 4 aveva misurato una cosa strana: HOG **dentro** il
vettore di coppia conta quasi niente (calo di AUC 0,017 per la SVM, 0,004 per la Random
Forest), mentre il **coseno** di HOG è la feature singola più usata dalla RF. Lo stesso
descrittore, passato al modello in due modi diversi, una volta è inutile e una volta è la
cosa più importante.

Da lì due ipotesi, che portano a lavori diversi:

- **A** — il limite è il *modo di confrontare*: `|f_a − f_b|` componente per componente
  è adatto a poche feature interpretabili e distrugge un descrittore denso. Si risolve
  facendo imparare al modello anche il confronto, cioè con la CNN della Fase 5.
- **B** — il limite è il *descrittore*: HOG, scritto a mano, non descrive bene queste
  firme. Si risolve con una rappresentazione migliore.

Questo esperimento prova **B**, perché costa mezza giornata invece di una fase intera: si
sostituisce HOG con un descrittore appreso — l'embedding di un ResNet-18 pre-addestrato su
ImageNet, pesi congelati — e si guarda se qualcosa migliora, **a parità di tutto il
resto**.

## In sintesi

1. **A parità stretta la risposta è no.** Con la maschera binaria, cioè la stessa immagine
   che vede HOG, le differenze stimate vanno tutte nella direzione del ResNet, ma
   **nessun intervallo bootstrap esclude lo zero**. L'ipotesi B non è dimostrata.
2. **Sul grigio il ResNet vince in modo affermabile** — fino a 6,8 punti di EER sulle
   abili con la SVM — ma il livello 4 mostra che quel vantaggio **è lo scanner**: dal solo
   embedding sul grigio di **una** firma si indovina la sessione di scansione nell'80% dei
   casi. Ramo chiuso.
3. **La binarizzazione non elimina l'artefatto come credevamo.** In Fase 1 le statistiche
   globali di intensità sulle immagini binarizzate davano 0,501, il caso esatto, e lo
   avevamo letto come "artefatto eliminato". Un descrittore da 512 dimensioni sulle
   *stesse* maschere risale a **0,657**. La binarizzazione lo elimina **per quanto possano
   vederlo quelle dieci statistiche**, non in assoluto.
4. **Anche i nostri descrittori ne portano un po'**, fra 0,577 e 0,602 di accuratezza
   contro 0,500 del caso — ma **tutti meno del ResNet**, in ogni variante. Sull'asse della
   robustezza all'artefatto le nostre feature scritte a mano sono migliori di un
   descrittore appreso su fotografie.
5. **Spessore e pressione non sono il punto debole che temevamo.** Sono il gruppo più
   importante della Fase 4 e sono statistiche sull'inchiostro, cioè la famiglia di
   quantità su cui l'artefatto vive; portano però 0,599, **quanto la geometria** (0,601).
   Il sospetto che il nostro miglior modello si appoggi al gruppo più contaminato non è
   confermato.
6. **La riduzione di HOG a 32 componenti principali riduce anche l'esposizione
   all'artefatto**: 0,577 contro 0,602 delle 648 colonne, il valore più basso di tutta la
   tabella. Era una scelta fatta per un altro motivo — le 648 colonne annegavano il blocco
   spessore/pressione nel kernel — e si è rivelata utile due volte.

**Per la Fase 5**: la CNN non si può giustificare con "ci serve una rappresentazione
migliore", perché l'abbiamo provato e non è dimostrato. Resta in piedi l'ipotesi A, che
questo esperimento non ha toccato. E ne esce un vincolo di progetto misurato: va
addestrata sulla **binaria**, non sul grigio.

## Come si ottiene la parità

Non è stata riscritta la Fase 4: è stato sostituito il descrittore **dentro** la stessa
catena. Dal dizionario di feature di [`src/features.py`](../src/features.py) si fa una
copia in cui:

- le 648 colonne di HOG del blocco forma diventano le 512 dimensioni dell'embedding, con
  nomi `hog_*`, così che `compact` le riduca a 32 componenti principali esattamente come
  faceva con HOG, e `grid_search` le ristimi **dentro ciascun fold**;
- `hog_fine`, che serve solo al coseno di coppia, diventa l'embedding, quindi
  `hog_coseno` diventa il coseno del ResNet.

Resta invariato e condiviso tutto il resto: le 58 colonne di geometria, le 6 di spessore e
pressione, chamfer e IoU sulle **stesse** maschere centrate, lo split versionato con seed
42, i fold per firmatario, la griglia di iperparametri, le regole di aggregazione, le
quattro condizioni di valutazione.

> **Il controllo di parità.** La riga `hog (Fase 4)` non è copiata da
> `fase4-validation.csv`: è **ricalcolata nello stesso run**. Coincide — EER 0,0857 /
> 0,0086 / 0,1333 / 0,1259 per la RF con aggregazione massimo, AUC in cross validation
> 0,8999 per la SVM e 0,9109 per la RF. Se non coincidesse, il confronto non sarebbe a
> parità e nessuna delle tabelle sotto si potrebbe leggere.

## Le quattro varianti di ingresso

La scelta dell'ingresso non è ovvia e non volevamo deciderla a intuito, quindi sono state
provate tutte e quattro:

| Variante | Ingresso | A parità con HOG? |
|---|---|---|
| `bin_nativo` | maschera binaria centrata, tela 192 × 384 | **sì**: la stessa immagine |
| `bin_224` | la stessa, riscalata a 224 × 224, la scala di ImageNet | sì, a meno della scala |
| `gray_nativo` | grigio normalizzato, centrato con lo **stesso** spostamento | no: più informazione |
| `gray_224` | lo stesso, riscalato | no |

Le due varianti sul grigio danno alla rete l'intensità dell'inchiostro, che HOG non ha:
un loro vantaggio **non è attribuibile al descrittore**. Vanno lette come "quanto si perde
binarizzando", ed è per questo che il livello 4 esiste.

Il centraggio è quello di Fase 1, con lo **stesso** spostamento per le due
rappresentazioni, così la geometria è identica a quella di HOG e il confronto non mescola
l'allineamento.

## Livello 1 — il coseno, senza apprendimento

Il confronto più pulito fra descrittori: nessun classificatore in mezzo, solo una soglia
sulla somiglianza. Fonte: righe `pavimento` di
[`resnet-congelato.csv`](resnet-congelato.csv).

| Descrittore | Agg. | EER comb. | EER pulita | EER abili | EER dens. app. | AUC comb. |
|---|---|---|---|---|---|---|
| **hog (Fase 4)** | mean | 0,1142 | 0,0295 | 0,1732 | 0,1952 | 0,9434 |
| **hog (Fase 4)** | max | **0,1090** | 0,0233 | **0,1542** | 0,1624 | 0,9504 |
| resnet `bin_nativo` | mean | 0,1195 | 0,0148 | 0,1923 | 0,1423 | 0,9513 |
| resnet `bin_nativo` | max | 0,1299 | 0,0105 | **0,1966** | 0,1505 | 0,9500 |
| resnet `bin_224` | mean | 0,1152 | 0,0190 | 0,1714 | 0,1341 | 0,9513 |
| resnet `bin_224` | max | 0,1195 | 0,0148 | 0,1775 | 0,1341 | 0,9543 |
| resnet `gray_nativo` | mean | **0,0961** | 0,0105 | **0,1204** | 0,1177 | **0,9703** |
| resnet `gray_nativo` | max | 0,1057 | 0,0148 | 0,1628 | **0,0976** | 0,9619 |
| resnet `gray_224` | mean | 0,1195 | 0,0190 | 0,1523 | 0,1587 | 0,9617 |
| resnet `gray_224` | max | 0,0961 | 0,0148 | 0,1333 | 0,1177 | 0,9697 |

**A parità stretta il coseno del ResNet è peggiore**, e non di poco: 0,1966 contro 0,1542
sulle abili, che è il numero del problema vero. Come distanza fra due firme, un descrittore
appreso su ImageNet è meno adatto del nostro HOG.

Le varianti sul grigio sono migliori, ma vedi sopra: non è un confronto fra descrittori.

## Livello 2 — dentro il modello addestrato

SVM e Random Forest sul blocco `entrambe`, la configurazione migliore della Fase 4, con la
PCA stimata dentro ciascun fold. Fonte: righe `addestrato` di
[`resnet-congelato.csv`](resnet-congelato.csv).

| Descrittore | Mod. | Agg. | EER comb. | EER pulita | EER abili | EER dens. app. | AUC comb. |
|---|---|---|---|---|---|---|---|
| hog (Fase 4) | svm | mean | 0,0961 | 0,0105 | 0,1585 | 0,1587 | 0,9582 |
| hog (Fase 4) | svm | max | 0,1057 | 0,0190 | 0,1437 | 0,1505 | 0,9592 |
| hog (Fase 4) | rf | mean | 0,0919 | 0,0105 | 0,1437 | 0,1587 | 0,9627 |
| **hog (Fase 4)** | rf | max | **0,0857** | 0,0086 | **0,1333** | 0,1259 | 0,9710 |
| resnet `bin_nativo` | svm | mean | **0,0719** | 0,0043 | **0,1142** | 0,1177 | 0,9766 |
| resnet `bin_nativo` | svm | max | 0,0804 | 0,0043 | 0,1204 | 0,1140 | 0,9760 |
| resnet `bin_nativo` | rf | mean | 0,0762 | 0,0000 | 0,1247 | 0,1140 | 0,9745 |
| resnet `bin_nativo` | rf | max | 0,0814 | 0,0000 | 0,1185 | 0,1058 | 0,9776 |
| resnet `gray_nativo` | svm | mean | **0,0571** | 0,0000 | **0,0909** | 0,1058 | **0,9832** |
| resnet `gray_nativo` | svm | max | 0,0709 | 0,0000 | 0,0995 | 0,1058 | 0,9808 |
| resnet `gray_nativo` | rf | mean | 0,0823 | 0,0000 | 0,1185 | 0,1177 | 0,9794 |
| resnet `gray_nativo` | rf | max | 0,0857 | 0,0000 | 0,1333 | 0,1058 | 0,9786 |

**Qui si inverte.** Il descrittore che perdeva come distanza vince come feature: 0,1142
contro 0,1333 sulle abili, 0,0719 contro 0,0857 in combinata. È lo stesso fenomeno della
Fase 4 letto al rovescio, e di per sé è un argomento *a favore* dell'ipotesi A: quello che
cambia fra livello 1 e livello 2 non è il descrittore, è cosa ci si fa.

Le AUC stimate in cross validation salgono nello stesso ordine: 0,8999 → 0,9048 →
0,9189 per la SVM, 0,9109 → 0,9135 → 0,9223 per la RF. Da notare che con il ResNet la grid
search sceglie una regolarizzazione molto più forte, `C = 0,01` contro `C = 1,0`: 512
dimensioni compresse a 32 chiedono più vincolo di 648.

## Livello 3 — la differenza è affermabile?

Bootstrap appaiato sugli 11 firmatari di validation, 2000 repliche, **ResNet contro HOG a
parità di classificatore e aggregazione**: l'unica cosa che cambia è il descrittore. Era
il controllo indispensabile, perché in Fase 4 abbiamo misurato che su 11 firmatari due
punti di EER non si distinguono. Fonte:
[`resnet-congelato-bootstrap.csv`](resnet-congelato-bootstrap.csv).

Negativo = il ResNet è migliore.

| Descrittore | Mod. | Agg. | Condizione | Diff. di EER | IC 95% | Esclude lo zero |
|---|---|---|---|---|---|---|
| `bin_nativo` | svm | mean | combinata | −0,0243 | [−0,0583; +0,0043] | no |
| `bin_nativo` | svm | mean | pulita | −0,0062 | [−0,0229; +0,0060] | no |
| `bin_nativo` | svm | mean | abili | −0,0443 | [−0,0885; +0,0024] | no |
| `bin_nativo` | svm | mean | dens. app. | −0,0410 | [−0,1023; +0,0176] | no |
| `bin_nativo` | svm | max | abili | −0,0233 | [−0,0762; +0,0081] | no |
| `bin_nativo` | rf | mean | abili | −0,0190 | [−0,0676; +0,0171] | no |
| `bin_nativo` | rf | max | combinata | −0,0043 | [−0,0296; +0,0154] | no |
| `bin_nativo` | rf | max | abili | −0,0148 | [−0,0509; +0,0110] | no |
| `gray_nativo` | svm | mean | combinata | **−0,0390** | [−0,0713; −0,0059] | **sì** |
| `gray_nativo` | svm | mean | pulita | −0,0105 | [−0,0281; 0,0000] | no |
| `gray_nativo` | svm | mean | abili | **−0,0676** | [−0,1057; −0,0166] | **sì** |
| `gray_nativo` | svm | mean | dens. app. | −0,0529 | [−0,1160; +0,0049] | no |
| `gray_nativo` | svm | max | combinata | **−0,0347** | [−0,0593; −0,0118] | **sì** |
| `gray_nativo` | svm | max | abili | **−0,0443** | [−0,0804; −0,0171] | **sì** |
| `gray_nativo` | rf | max | combinata | 0,0000 | [−0,0283; +0,0262] | no |
| `gray_nativo` | rf | max | abili | 0,0000 | [−0,0485; +0,0438] | no |

Tabella completa, 32 righe, nel CSV.

**A parità stretta, nessuna differenza è affermabile.** Tutte le differenze osservate
favoriscono il ResNet, il che è un indizio, ma su 11 firmatari non basta: il caso migliore
— SVM con aggregazione media sulle abili — ha l'estremo superiore a +0,0024, cioè sfiora
lo zero senza escluderlo.

**Sul grigio con la SVM sì**, in quattro combinazioni su quattro fra combinata e abili. Con
la Random Forest invece no, e con aggregazione massimo la differenza è esattamente 0,0000:
il guadagno del grigio è specifico della SVM lineare, non una proprietà della
rappresentazione. Era già un segnale che qualcosa non andasse.

Si noti che nella condizione **pulita** il guadagno del grigio non è affermabile. Da
questa tabella da sola la cosa è ambigua, perché lì c'è un **effetto soffitto**: HOG fa
0,0086 e il ResNet 0,0000, cioè quattro errori contro zero su 473 decisioni, e non c'è
spazio per mostrare una differenza. Artefatto o soffitto, **da questi dati non si
separano**: serve il livello 4.

## Livello 4 — quanto artefatto porta ciascun descrittore

Il test di [`src/artifact_check.py`](../src/artifact_check.py) applicato ai descrittori:
Random Forest in GroupKFold sui firmatari, nessuna coppia, si chiede se da **una** firma si
indovina autentica/falsificata — che in CEDAR equivale a indovinare dicembre 2003 contro
gennaio 2004. Il caso vale **0,500**. Fonte:
[`resnet-artefatto.csv`](resnet-artefatto.csv).

Misurato su entrambi i lati, perché "il ResNet porta l'artefatto" senza sapere quanto ne
porti HOG non è un confronto.

| Descrittore | Dimensioni usate | Accuratezza | AUC |
|---|---|---|---|
| nostro: hog PCA (32) | 32 | **0,5765** | 0,6072 |
| nostro: spessore_pressione (6) | 6 | 0,5989 | 0,6581 |
| nostro: geometria (58) | 55 | 0,6008 | 0,6659 |
| nostro: hog (648) | 249 | 0,6015 | 0,6563 |
| resnet `bin_224` (512) | 512 | 0,6466 | 0,7201 |
| resnet `bin_nativo` (512) | 512 | **0,6568** | 0,7280 |
| resnet `gray_224` (512) | 512 | 0,7496 | 0,8412 |
| resnet `gray_nativo` (512) | 512 | **0,8038** | 0,8867 |

*Le "dimensioni usate" sono quelle non costanti su tutto il dataset: delle 648 colonne di
HOG, 399 sono sempre nulle perché cadono in celle della tela dove non passa mai inchiostro.*

Quattro letture, in ordine di importanza.

**1. Il vantaggio del grigio è lo scanner.** 0,8038 di accuratezza da una sola firma: la
rete sul grigio legge la sessione di scansione, non la scrittura. Questo risolve
l'ambiguità del livello 3 e chiude il ramo. Non va usato, e in relazione va raccontato,
perché è un esempio pulito di un miglioramento che sembra reale, esclude lo zero nel
bootstrap, e viene da un difetto del dataset.

**2. La binarizzazione non elimina l'artefatto, lo rende invisibile a quelle dieci
statistiche.** In [`preprocessing-fase1.md`](preprocessing-fase1.md) la riga `bin` dà
0,501, il caso esatto, e l'avevamo commentata come "artefatto eliminato". Qui, sulle
*stesse* maschere binarie, un descrittore da 512 dimensioni arriva a **0,6568**.
L'affermazione di Fase 1 va qualificata, non ritirata: resta vero che le statistiche
globali di intensità non lo vedono più, e la decisione di usare la binaria come
rappresentazione principale resta corretta — anzi, questa tabella la rafforza, perché il
grigio sta a 0,8038. Un'ipotesi plausibile ma **non misurata**: la soglia di Otsu dipende
dal contrasto della scansione, quindi bordo e spessore del tratto binarizzato conservano
una traccia della sessione.

**3. I nostri descrittori sono più robusti di quello appreso.** Tutti e quattro stanno fra
0,577 e 0,602, sotto ogni variante del ResNet. È un argomento a favore del nostro impianto
che prima non avevamo: feature poche e interpretabili espongono meno al difetto del
dataset di un embedding da 512 dimensioni, che prende tutto quello che trova.

**4. Spessore e pressione non sono il punto debole che temevamo.** Sono il gruppo più
importante per entrambi i modelli di Fase 4 — calo di AUC 0,160 per la SVM, più delle
altre 93 colonne messe insieme — e sono statistiche sull'inchiostro, quindi il sospetto
naturale era che il nostro miglior modello si appoggiasse al gruppo più contaminato.
Misurato: 0,5989, **quanto la geometria** (0,6008) e meno delle 648 colonne di HOG
(0,6015). Il sospetto non è confermato.

E un effetto collaterale gradito: la riduzione di HOG a **32 componenti principali** è il
descrittore meno contaminato di tutta la tabella (0,5765 contro 0,6015 delle 648 colonne).
La compressione butta via, insieme al resto, anche parte del segnale di sessione. Era una
scelta fatta per un altro motivo.

## Che cosa cambia per la Fase 5

- **L'ipotesi B è provata e respinta.** Un descrittore appreso, a parità di immagine,
  classificatore, fold e aggregazione, non batte in modo affermabile il nostro HOG. La CNN
  non si può più giustificare con "ci serve una rappresentazione migliore": sarebbe un
  argomento che abbiamo misurato essere falso.
- **L'ipotesi A resta in piedi, e questo esperimento la rafforza indirettamente.** Il
  ResNet perde come distanza (livello 1) e vince come feature (livello 2): quello che
  cambia non è il descrittore ma il modo di usarlo. È la stessa lezione della Fase 4, e
  resta l'unico argomento misurato in favore di una rete che impari *anche* il confronto.
- **Un vincolo di progetto, misurato**: la CNN va addestrata sulla **binaria**. Sul grigio
  imparerebbe lo scanner — 0,8038 — e lo imparerebbe meglio di qualunque cosa abbiamo
  provato finora, perché ha più capacità.
- **Un controllo da aggiungere alla Fase 5**: passare l'embedding della nostra CNN per il
  livello 4 di questo esperimento, cioè chiedere se da una sola firma predice la sessione.
  Se lo fa, i suoi numeri non valgono. Costa un minuto e va messo nel notebook accanto al
  controllo di simmetria.

## Limiti, e cosa non si può concludere

- **Un solo split, un solo seed.** Come tutta la Fase 4. Vale l'esperimento E5.
- **"Non affermabile" non significa "non c'è".** A parità stretta tutte le differenze
  osservate favoriscono il ResNet. Con più firmatari potrebbero diventare affermabili:
  quello che possiamo dire è che **con 11 firmatari non le distinguiamo**, non che siano
  nulle.
- **Una sola architettura, una sola sorgente di pre-addestramento.** ResNet-18 su ImageNet.
  Un ResNet-50, o una rete pre-addestrata su documenti scritti invece che su fotografie di
  oggetti, potrebbero dare altro. Non è stato provato e non si può escludere.
- **L'embedding non è interpretabile.** Delle 512 dimensioni non sappiamo cosa significhi
  nessuna, quindi di questo confronto possiamo dire se funziona, non perché. Delle nostre
  feature possiamo dire entrambe le cose, e in relazione è un argomento a sé.
- **La spiegazione della riga binaria a 0,6568 è un'ipotesi.** Che sia il bordo del tratto
  binarizzato a conservare la sessione è plausibile e non misurato. Si verificherebbe
  ripetendo il livello 4 su descrittori di solo contorno contro descrittori di sola area:
  non l'abbiamo fatto.
- **Il livello 4 non è stato applicato a chamfer, IoU e ai coseni**, che sono misure di
  coppia e non descrittori di singola firma: il test, che parte da una firma sola, non si
  applica a loro così com'è.

## Riproduzione

```bash
conda run -n signature-verification python -m src.resnet_features
```

```bash
conda run -n signature-verification python -m src.resnet_check
```

Il primo scarica i pesi di ImageNet (circa 45 MB da `download.pytorch.org`, nella cache
locale, non nel repository) ed estrae le quattro varianti in meno di un minuto su MPS,
scrivendo `data/processed/resnet.npz` — non versionato, come tutti gli array
preprocessati. Il secondo esegue i quattro livelli in circa 8 minuti e scrive i tre CSV.

I seed sono quelli del progetto. Vale l'eccezione già dichiarata in
[`fase4-svm.md`](fase4-svm.md): la colonna `frazione_repliche_non_migliore` del bootstrap
non è stabile fra esecuzioni, mentre EER, intervalli e differenze osservate lo sono.
