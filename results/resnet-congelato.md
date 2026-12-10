# HOG scritto a mano contro ResNet-18 congelato

Prima versione il 2026-12-04, **rivista il 2026-12-05** dopo una rilettura che ha trovato
sette problemi, uno dei quali ha rovesciato una conclusione. Questo documento racconta
anche il percorso, non solo l'esito: la sezione
[Il percorso](#il-percorso) dice cosa affermava la prima
versione, cosa era sbagliato e come ce ne siamo accorti.

È la **proposta 1** di [`../docs/contesto-progetto.md`](../docs/contesto-progetto.md) §5.
Codice: [`src/pipeline/extract_resnet.py`](../src/pipeline/extract_resnet.py) (estrazione),
[`src/experiments/resnet_comparison.py`](../src/experiments/resnet_comparison.py) (confronto). Tabelle:
[`resnet-congelato.csv`](resnet-congelato.csv),
[`resnet-congelato-bootstrap.csv`](resnet-congelato-bootstrap.csv),
[`resnet-artefatto.csv`](resnet-artefatto.csv).

**Insiemi.** I livelli 1, 2 e 3 sono su **validation**. Il livello 4 usa le immagini dei
firmatari di **training e validation**, 44 firmatari e 2.112 immagini, perché caratterizza
i descrittori invece di valutare un sistema; i firmatari di **test sono esclusi**. Nella
prima versione il livello 4 usava anche il test: è uno dei problemi corretti.

## La domanda

L'analisi delle importanze di Fase 4 aveva misurato una cosa strana: HOG **dentro** il
vettore di coppia conta quasi niente (calo di AUC 0,017 per la SVM, 0,004 per la Random
Forest), mentre il **coseno** di HOG è la feature singola più usata dalla RF. Il coseno usa il HOG fine (9.108 colonne); le differenze assolute usano il HOG
grossolano (648 colonne) ridotto a 32 componenti. Il confronto della Fase 4 cambia
insieme risoluzione, compressione e funzione di coppia.

Da lì due ipotesi, che portano a lavori diversi:

- **A** — un confronto appreso potrebbe sfruttare meglio le relazioni fra le due firme.
- **B** — una rappresentazione diversa potrebbe migliorare la verifica anche mantenendo
  la stessa famiglia di classificatori.

L'esperimento affronta B sostituendo HOG con una ResNet-18 congelata su ImageNet.
Il controllo separato sulla funzione di coppia usa lo [stesso HOG per entrambi i modelli](hog-orientazioni.md#confronti-appaiati-su-validation).

## In sintesi

1. Sulla maschera nativa tutti i **24 intervalli** della differenza di EER includono
   lo zero. Lo stesso accade negli 8 confronti aggiuntivi con il coseno su `bin_224`.
   Sulle abili, per la SVM/media nativa, la stima è −4,43 punti di EER con IC 95%
   da −8,85 a +0,24. Con 11 firmatari resta compatibile anche un vantaggio rilevante.
2. Quattro intervalli nominali al 95% su 64 escludono lo zero, tutti per la SVM
   su grigio. La variante è stata selezionata sugli stessi firmatari. Il risultato è
   esplorativo e il dataset lascia indeterminata l'origine del segnale aggiuntivo.
3. **Il test "una firma predice la sessione?" non misura l'artefatto per i descrittori di
   forma.** In CEDAR l'etichetta coincide con la sessione di scansione, quindi una feature
   di forma che predice autentica/falsificata può vedere lo scanner **oppure** i tratti
   della falsificazione — esitazioni, proporzioni sbagliate — e i due non si separano. Il
   test di Fase 1 distingue i due casi. Negli originali i percentili cadono sullo sfondo
   e indicano un effetto di acquisizione. Nel grigio preprocessato l'intensità del tratto
   può riflettere sia l'acquisizione sia il modo di scrivere.
4. **Una misura pulita il livello 4 la dà comunque**: a parità di descrittore e di
   dimensioni, passare dalla maschera binaria al grigio aggiunge **da 7 a 14 punti** di
   accuratezza nel predire l'etichetta. È il contributo dell'intensità, ed è coerente con la
   Fase 1.
5. **Il HOG di questo confronto usa 4 orientazioni su 9**, perché sulle maschere binarie il
   gradiente prende solo quattro direzioni. Lo abbiamo scoperto rileggendo questo
   esperimento: [`hog-orientazioni.md`](hog-orientazioni.md).

**Per la Fase 5** manteniamo la binaria come ingresso. La CNN permetterà di verificare
se una rappresentazione e una funzione di confronto apprese insieme migliorino la
verifica, usando le stesse decisioni delle baseline.

## Il percorso

### Prima versione, 4 dicembre

Tre livelli in un primo run: il coseno come unico punteggio, SVM e Random Forest
addestrate, e il bootstrap appaiato **solo sui modelli addestrati**. Il risultato sembrava
interessante — il ResNet "perde come distanza e vince come feature" — ma le differenze a
parità stretta non escludevano lo zero.

Sul grigio la SVM vinceva in modo affermabile. Per capire se era scrittura o scanner abbiamo
aggiunto un **livello 4**: chiedere se l'embedding di una singola firma predice la sessione
di scansione. Il grigio dava 0,804, e da lì la prima versione concludeva che il vantaggio
del grigio è lo scanner.

Poi, per non scrivere un'accusa in una direzione sola, abbiamo esteso il livello 4 ai
nostri descrittori. Ne uscivano altre tre conclusioni: che la binarizzazione non elimina
l'artefatto come credevamo in Fase 1 (il ResNet sulla binaria arrivava a 0,657), che i
nostri descrittori sono più robusti di quello appreso, e che spessore e pressione non sono
il gruppo più contaminato (0,599, quanto la geometria). La prima di queste ha modificato
anche [`preprocessing-fase1.md`](preprocessing-fase1.md).

### La rilettura del 5 dicembre

Prima di chiedere la revisione a un collega abbiamo riletto codice e documento come
l'avrebbe riletto lui. Sono emersi sette problemi.

| # | Problema | Perché era sbagliato | Correzione |
|---|---|---|---|
| 1 | **Confondimento di dimensionalità** nel livello 4 | si confrontavano descrittori da 6, 55, 249 e 512 dimensioni con la stessa Random Forest: con 512 colonne ci sono più occasioni di trovare la sessione, indipendentemente dal descrittore | ogni descrittore ridotto anche a **32 e a 6 componenti**, con la riduzione dentro la pipeline |
| 2 | **Il livello 4 usava i firmatari di test** | il documento dichiarava "tutto su validation", ed era falso; le sue conclusioni orientano la Fase 5, quindi il test non va toccato | livello 4 ristretto a training e validation, 44 firmatari |
| 3 | **Il livello 1 non aveva il bootstrap** | la differenza che favoriva il ResNet era verificata con rigore, quella che lo sfavoriva ("il coseno del ResNet è peggiore, e non di poco") era affermata senza verifica: un'asimmetria che spingeva verso una conclusione | bootstrap anche sui pavimenti. Esito: **nessuna** differenza affermabile, quella frase era falsa |
| 4 | **L'"inversione" fra livello 1 e livello 2** usata come argomento per l'ipotesi A | poggiava su due differenze di cui nessuna è affermabile: è un'osservazione, non un'evidenza. Era scritta anche nel piano | ritirata qui e nel piano |
| 5 | **Una spiegazione inventata** della regolarizzazione più forte (`C = 0,01`): "512 dimensioni compresse a 32 chiedono più vincolo di 648" | entrambe finiscono a 32 componenti: la frase non aveva senso | tolta; il perché resta non spiegato |
| 6 | **"Quattro errori contro zero su 473 decisioni"** per spiegare un EER di 0,0086 | l'EER non è errori diviso decisioni: è il tasso al punto in cui falsi accettati e falsi rifiutati si eguagliano | riformulato |
| 7 | **Effetto di selezione sul grigio, non dichiarato** | la variante sul grigio è andata al livello 2 perché era la migliore su validation, ed è poi stata misurata sugli stessi firmatari | dichiarato |

E rileggendo il livello 4 è emersa anche una spiegazione sbagliata delle colonne costanti di
HOG, che ha portato a una scoperta a sé: [`hog-orientazioni.md`](hog-orientazioni.md).

### Il problema che la correzione ha fatto emergere

Corretto il confondimento, il livello 4 ha dato numeri nuovi, e guardandoli è emerso un
problema più profondo dei sette, che nessuna correzione del codice poteva sistemare: **il
test, per i descrittori di forma, non misura quello che credevamo**.

In Fase 1 le statistiche d'intensità ignorano la disposizione dei pixel.
Negli **originali**, la sola media raggiunge 0,9731 di accuratezza. Tra le feature
più importanti ci sono p25, p50, p75 e p95. L'inchiostro occupa al massimo il 10,4%
dei pixel (mediana 3,3%), perciò quei percentili cadono nello sfondo, salvo eventuali
aloni attorno al tratto che non abbiamo misurato. Il segnale dello sfondo sostiene
l'attribuzione all'acquisizione. I dati lasciano aperto il contributo relativo di
scanner e carta. Fonte: [diagnosi sugli originali](artefatto-sottoinsiemi.csv).

Nel **grigio preprocessato**, il fondo è rimosso e le statistiche d'intensità
raggiungono 0,729. Qui anche il modo di tracciare la firma, per esempio la pressione,
può contribuire alla predizione. Fonte: [diagnosi per stadio](artefatto-acquisizione.csv).

Il livello 4 ha applicato lo stesso test a HOG, alla geometria e a un ResNet, che la forma
la descrivono eccome. E in CEDAR, dove l'etichetta coincide con la sessione, una feature di
forma che predice autentica/falsificata da una firma sola può farlo perché vede la traccia
dello scanner **oppure** perché vede i tratti della falsificazione: un falsario scrive più
lentamente, esita, sbaglia le proporzioni. È esattamente il segnale che un classificatore a
immagine singola sfrutta — la proposta 3 del contesto. **In CEDAR non c'è modo di separare
le due cause con un test su una firma sola.**

### Che cosa è sopravvissuto alla revisione

| Affermazione della prima versione | Dopo la revisione |
|---|---|
| a parità stretta il ResNet non batte HOG in modo affermabile | **confermata**, e rafforzata: ora vale anche come distanza |
| il coseno del ResNet è peggiore di quello di HOG, "e non di poco" | **ritirata**: non affermabile |
| il ResNet perde come distanza e vince come feature, e questo rafforza l'ipotesi A | **ritirata**: entrambe le metà non sono affermabili |
| il vantaggio del grigio non è una descrizione migliore della scrittura, quindi il grigio non va usato | **attribuzione ritirata**; resta la scelta della binaria perché l'origine del segnale è ambigua |
| la binarizzazione non elimina l'artefatto come credevamo in Fase 1 | **ritirata**: il test non separa scanner e tratti della falsificazione |
| i nostri descrittori sono più robusti di quello appreso | **ritirata**: non è una misura di robustezza |
| spessore e pressione non sono il gruppo più contaminato | **rovesciata e poi ritirata**: nella prima revisione, a parità di dimensioni, risultavano il nostro blocco più predittivo dell'etichetta, ma per lo stesso motivo non si può dire che sia contaminazione. Nella seconda revisione anche l'ordinamento è solo descrittivo: lo scarto con HOG, circa 2 punti, è dello stesso ordine della variabilità fra Mac e Linux |
| la riduzione di HOG a 32 componenti riduce l'esposizione all'artefatto | **ritirata**: era il confondimento; a parità di trattamento, 0,612 contro 0,609 nella prima revisione, 0,6122 contro 0,6075 con il filtro delle colonne costanti stimato dentro ogni fold |

### Seconda revisione, 5 dicembre

1. **Angoli di HOG.** Il conteggio pubblicato per le maschere sfocate si fermava
   dopo le prime immagini, appena l'insieme raggiungeva almeno 1.000 valori.
   Il nuovo conteggio include tutte le 300 maschere.
2. **Peso dei gradienti.** La «quota dei voti» assegnava peso uno a ogni pixel.
   In HOG la magnitudine contribuisce al voto: ora il CSV indica entrambe le quote.
3. **Confronto sulle abili.** I consolidati confrontavano SVM/media con RF/massimo,
   e usavano due aggregazioni per il coseno. Ora ogni colonna usa la stessa
   configurazione per tutti i descrittori.
4. **Ipotesi sul confronto.** Coseno e differenze assolute sembravano due usi
   dello stesso HOG. Cambiavano anche risoluzione e PCA. Abbiamo quindi aggiunto
   [un confronto sullo stesso HOG PCA32](hog-orientazioni.md#confronti-appaiati-su-validation).
5. **Parità binaria.** I 32 confronti includevano il resize a 224 × 224, che altera
   proporzioni e valori ai bordi. Ora riportiamo 24 confronti nativi e 8 con resize.

Il filtro delle colonne costanti viene stimato dentro ogni fold. Ripetendo il livello 4
su Mac con gli stessi embedding MPS, le righe ResNet e spessore/pressione conservano le
accuratezze originali. HOG e geometria senza PCA variano rispettivamente di −0,19 e
+0,24 punti percentuali. Con lo stesso codice e le stesse versioni delle librerie,
Linux/CPU e Mac/MPS differiscono fino a circa 2 punti (0,7415 contro 0,7614 per
`gray_224` senza PCA). Questi due ambienti differiscono per piattaforma e backend.

## Come si ottiene la parità

Non è stata riscritta la Fase 4: è stato sostituito il descrittore **dentro** la stessa
catena. Dal dizionario di feature di [`src/features/handcrafted.py`](../src/features/handcrafted.py) si fa una
copia in cui:

- le 648 colonne di HOG del blocco forma diventano le 512 dimensioni dell'embedding, con
  nomi `hog_*`, così che `compact` (oggi `compress_hog`) le riduca a 32 componenti principali esattamente come
  faceva con HOG, e `grid_search` le ristimi **dentro ciascun fold**;
- `hog_fine`, che serve solo al coseno di coppia, diventa l'embedding, quindi
  `hog_coseno` diventa il coseno del ResNet.

Resta invariato e condiviso tutto il resto: le 58 colonne di geometria, le 6 di spessore e
pressione, chamfer e IoU sulle **stesse** maschere centrate, lo split versionato con seed
42, i fold per firmatario, la griglia di iperparametri, le regole di aggregazione, le
quattro condizioni di valutazione.

> **Il controllo di parità.** La riga `hog (Fase 4)` non è copiata da
> `fase4-validation.csv`: è **ricalcolata nello stesso run**, e coincide su tutte le
> metriche — EER 0,0857 / 0,0086 / 0,1333 / 0,1259 per la RF con aggregazione massimo, AUC
> in cross validation 0,8999 per la SVM e 0,9109 per la RF. Lo script controlla ora le nove metriche di validation per ciascuna delle sei righe HOG
> (coseno, SVM, RF con media e massimo) prima di pubblicare i CSV del confronto.

## Le quattro varianti di ingresso

La scelta dell'ingresso non è ovvia e non volevamo deciderla a intuito:

| Variante | Ingresso | A parità con HOG? |
|---|---|---|
| `bin_nativo` | maschera binaria centrata, tela 192 × 384 | **sì**: la stessa immagine |
| `bin_224` | la stessa, riscalata a 224 × 224, la scala di ImageNet | ingresso diverso: cambia il rapporto di aspetto e l'interpolazione introduce livelli intermedi |
| `gray_nativo` | grigio normalizzato, centrato con lo **stesso** spostamento | no: più informazione |
| `gray_224` | lo stesso, riscalato | no |

Le varianti sul grigio danno alla rete l'intensità dell'inchiostro, che HOG non ha: un loro
vantaggio **non è attribuibile al descrittore**. Abbiamo verificato che la polarità sia la
stessa della binaria — inchiostro chiaro su carta scura, carta a 2,9 su 255 in media —
quindi il riempimento a zero della tela allargata non crea una cornice artificiale.

Al livello 2 vanno `bin_nativo`, **fissata in anticipo** perché è quella a parità, e la
migliore del livello 1 per AUC combinata, che è risultata `gray_nativo`. La prima è un
confronto pulito; la seconda porta un **effetto di selezione**, perché è scelta e misurata
sugli stessi 11 firmatari.

## Livello 1 — il coseno, senza apprendimento

Il confronto più pulito fra descrittori: nessun classificatore in mezzo, solo una soglia
sulla somiglianza. Fonte: righe `pavimento` di
[`resnet-congelato.csv`](resnet-congelato.csv).

| Descrittore | Agg. | EER comb. | EER pulita | EER abili | EER dens. app. | AUC comb. |
|---|---|---|---|---|---|---|
| hog (Fase 4) | mean | 0,1142 | 0,0295 | 0,1732 | 0,1952 | 0,9434 |
| hog (Fase 4) | max | 0,1090 | 0,0233 | 0,1542 | 0,1624 | 0,9504 |
| resnet `bin_nativo` | mean | 0,1195 | 0,0148 | 0,1923 | 0,1423 | 0,9513 |
| resnet `bin_nativo` | max | 0,1299 | 0,0105 | 0,1966 | 0,1505 | 0,9500 |
| resnet `bin_224` | mean | 0,1152 | 0,0190 | 0,1714 | 0,1341 | 0,9513 |
| resnet `bin_224` | max | 0,1195 | 0,0148 | 0,1775 | 0,1341 | 0,9543 |
| resnet `gray_nativo` | mean | 0,0961 | 0,0105 | 0,1204 | 0,1177 | 0,9703 |
| resnet `gray_nativo` | max | 0,1057 | 0,0148 | 0,1628 | 0,0976 | 0,9619 |
| resnet `gray_224` | mean | 0,1195 | 0,0190 | 0,1523 | 0,1587 | 0,9617 |
| resnet `gray_224` | max | 0,0961 | 0,0148 | 0,1333 | 0,1177 | 0,9697 |

Sulle abili, a parità stretta, il coseno del ResNet sta sopra quello di HOG (0,1966 contro
0,1542 con aggregazione massimo). **Il bootstrap dice che non è affermabile**: differenza
+0,0424, intervallo [−0,0547; +0,0891]. Nella prima versione questa riga era commentata
"peggiore, e non di poco", senza verifica.

## Livello 2 — dentro il modello addestrato

SVM e Random Forest sul blocco `entrambe`, la configurazione migliore della Fase 4, con la
PCA stimata dentro ciascun fold. Fonte: righe `addestrato` di
[`resnet-congelato.csv`](resnet-congelato.csv).

| Descrittore | Mod. | Agg. | EER comb. | EER pulita | EER abili | EER dens. app. | AUC comb. |
|---|---|---|---|---|---|---|---|
| hog (Fase 4) | svm | mean | 0,0961 | 0,0105 | 0,1585 | 0,1587 | 0,9582 |
| hog (Fase 4) | svm | max | 0,1057 | 0,0190 | 0,1437 | 0,1505 | 0,9592 |
| hog (Fase 4) | rf | mean | 0,0919 | 0,0105 | 0,1437 | 0,1587 | 0,9627 |
| hog (Fase 4) | rf | max | 0,0857 | 0,0086 | 0,1333 | 0,1259 | 0,9710 |
| resnet `bin_nativo` | svm | mean | 0,0719 | 0,0043 | 0,1142 | 0,1177 | 0,9766 |
| resnet `bin_nativo` | svm | max | 0,0804 | 0,0043 | 0,1204 | 0,1140 | 0,9760 |
| resnet `bin_nativo` | rf | mean | 0,0762 | 0,0000 | 0,1247 | 0,1140 | 0,9745 |
| resnet `bin_nativo` | rf | max | 0,0814 | 0,0000 | 0,1185 | 0,1058 | 0,9776 |
| resnet `gray_nativo` | svm | mean | 0,0571 | 0,0000 | 0,0909 | 0,1058 | 0,9832 |
| resnet `gray_nativo` | svm | max | 0,0709 | 0,0000 | 0,0995 | 0,1058 | 0,9808 |
| resnet `gray_nativo` | rf | mean | 0,0823 | 0,0000 | 0,1185 | 0,1177 | 0,9794 |
| resnet `gray_nativo` | rf | max | 0,0857 | 0,0000 | 0,1333 | 0,1058 | 0,9786 |

Per SVM/media, ResNet binario nativo e HOG danno rispettivamente 0,1142 e 0,1585 sulle
abili, 0,0719 e 0,0961 in combinata. **Non sono affermabili** (livello 3). Le AUC
stimate in cross validation salgono nello stesso ordine — 0,8999 → 0,9048 → 0,9189 per la
SVM, 0,9109 → 0,9135 → 0,9223 per la RF — e con il ResNet la grid search sceglie una
regolarizzazione più forte, `C = 0,01` sulla binaria e `C = 0,1` sul grigio contro `C = 1,0`
con HOG. **Perché, non lo sappiamo**: tutte e tre le varianti arrivano al modello come 32
componenti principali.

Con il livello 1 si vede un andamento curioso — come distanza il ResNet sta sopra HOG, come
feature sta sotto — che la prima versione presentava come argomento per l'ipotesi A. Poggia
su due differenze non affermabili: resta un'osservazione.

## Livello 3 — la differenza è affermabile?

Bootstrap appaiato sugli 11 firmatari di validation, 2000 repliche, **ResNet contro HOG a
parità di livello, classificatore e aggregazione**: l'unica cosa che cambia è il
descrittore. Fonte: [`resnet-congelato-bootstrap.csv`](resnet-congelato-bootstrap.csv), 64
righe. Negativo = il ResNet è migliore.

**Conteggio degli esiti**: 60 "non affermabile", 4 "ResNet migliore", **0 "HOG migliore"**.

A parità stretta, `bin_nativo`, le righe sulle abili:

| Livello | Mod. | Agg. | Diff. di EER | IC 95% | Esito |
|---|---|---|---|---|---|
| pavimento | coseno | mean | +0,0190 | [−0,0804; +0,0785] | non affermabile |
| pavimento | coseno | max | +0,0424 | [−0,0547; +0,0891] | non affermabile |
| addestrato | svm | mean | −0,0443 | [−0,0885; +0,0024] | non affermabile |
| addestrato | svm | max | −0,0233 | [−0,0762; +0,0081] | non affermabile |
| addestrato | rf | mean | −0,0190 | [−0,0676; +0,0171] | non affermabile |
| addestrato | rf | max | −0,0148 | [−0,0509; +0,0110] | non affermabile |

Le quattro righe con IC nominale che esclude lo zero sono tutte SVM sul grigio:

| Agg. | Condizione | Diff. di EER | IC 95% |
|---|---|---|---|
| mean | combinata | −0,0390 | [−0,0713; −0,0059] |
| mean | **abili** | **−0,0676** | [−0,1057; −0,0166] |
| max | combinata | −0,0347 | [−0,0593; −0,0118] |
| max | **abili** | **−0,0443** | [−0,0804; −0,0171] |

Nelle altre due condizioni — pulita e densità appaiata — la stessa SVM sul grigio non è
affermabile, e con la Random Forest sul grigio non lo è in nessuna: con aggregazione
massimo la differenza è esattamente 0,0000.

**Un dettaglio della condizione pulita.** Molti intervalli lì hanno l'estremo superiore
esattamente a 0,0000: il ResNet arriva a EER nullo, cioè separa perfettamente positive e
negative casuali, e in nessuna replica può fare peggio di HOG. È un **effetto soffitto**:
entrambi sono vicini alla perfezione e la condizione non ha spazio per mostrare una
differenza. Il fatto che il vantaggio del grigio "manchi" proprio lì quindi non basta, da
solo, a dire che è artefatto.

## Livello 4 — una firma sola predice l'etichetta?

Riesecuzione su Mac arm64 con gli embedding estratti via MPS, usando le versioni
delle librerie del progetto. Il filtro delle colonne costanti viene stimato in
ciascun training fold prima della riduzione. Per replicare questa tabella, dopo
l'estrazione degli embedding, eseguire `python -m src.experiments.resnet_comparison --level4-only`.

Il test di [`src/experiments/acquisition_artifact.py`](../src/experiments/acquisition_artifact.py) — Random Forest da 300
alberi in GroupKFold a 5 sui firmatari, il caso vale **0,500** — applicato ai descrittori
invece che alle statistiche di intensità. Nessuna coppia: da **una** firma si deve indovinare
autentica o falsificata. Training e validation, 44 firmatari, 2.112 immagini. Ogni
descrittore è misurato **anche ridotto a 32 e a 6 componenti principali**, con scaler e
PCA dentro la pipeline, così da confrontarli a parità di dimensioni. Fonte:
[`resnet-artefatto.csv`](resnet-artefatto.csv).

| Descrittore | Tutte le dimensioni | A 32 componenti | A 6 componenti |
|---|---|---|---|
| nostro: geometria | 0,6056 (53–55) | 0,5677 | 0,5331 |
| nostro: hog | 0,6075 (247–249) | 0,6122 | 0,5710 |
| nostro: spessore e pressione | 0,5914 (6) | — | 0,5914 |
| resnet `bin_224` | 0,6567 (512) | 0,6373 | 0,5767 |
| resnet `bin_nativo` | 0,6695 (512) | 0,6615 | 0,6193 |
| resnet `gray_224` | 0,7614 (512) | 0,7188 | 0,5900 |
| resnet `gray_nativo` | 0,8049 (512) | 0,7732 | 0,6927 |

*Accuratezza. Fra parentesi le dimensioni effettivamente usate nei cinque training fold. Le AUC sono nel CSV.*

**Tutti i descrittori predicono l'etichetta sopra il caso**, da 0,533 a 0,805.

### Che cosa si può leggere

**Il contributo dell'intensità.** È l'unico confronto in questa tabella in cui cambia una
cosa sola: stesso descrittore, stesse dimensioni, maschera binaria contro grigio, e la
forma è identica perché la geometria del centraggio è la stessa.

| Dimensioni | `bin_nativo` | `gray_nativo` | Differenza |
|---|---|---|---|
| 512 | 0,6695 | 0,8049 | **+0,1354** |
| 32 | 0,6615 | 0,7732 | **+0,1117** |
| 6 | 0,6193 | 0,6927 | **+0,0734** |

L'intensità dentro il tratto aggiunge da 7 a 14 punti. È coerente con la Fase 1, dove
statistiche di intensità cieche alla forma predicevano l'etichetta allo 0,729 sulle immagini
in grigio preprocessate. Che cosa porti quell'intensità — traccia dello scanner, pressione
diversa dei falsari, o entrambe — **non si separa**; si sa che è il canale che la pipeline
binaria esclude di proposito, ed è il motivo per non usare il grigio.

### Che cosa non si può leggere

**Che un descrittore di forma "porti l'artefatto".** Per le ragioni spiegate sopra: in
CEDAR un descrittore di forma può predire l'etichetta vedendo i tratti della falsificazione.
Quindi questa tabella **non dice** che la binarizzazione lascia passare lo scanner, **non
dice** che i nostri descrittori sono più robusti del ResNet, e **non dice** che spessore e
pressione siano contaminati. Sono le tre conclusioni della prima versione, ritirate.

**Nemmeno il confronto a parità di dimensioni è perfetto.** La PCA conserva le direzioni di
massima varianza, non quelle più legate all'etichetta: "geometria a 6 componenti" sono le 6
direzioni più variabili della geometria, non le 6 più informative. Un'altra riduzione
potrebbe dare un altro ordinamento.

A sei dimensioni sul Mac, spessore e pressione raggiungono 0,5914 e HOG 0,5710.
Lo scarto di circa due punti è dello stesso ordine della variabilità osservata
tra piattaforme nel livello 4. Riportiamo quindi l'ordinamento come descrittivo
di questo run e di questa riduzione.

## Che cosa cambia per la Fase 5

- **Descrittore.** I 24 IC sulla binaria nativa includono zero. Il risultato riguarda
  la ResNet-18 congelata su ImageNet e lo split 42.
- **Funzione di coppia.** Il confronto a rappresentazione fissa è riportato in
  [HOG e funzioni di coppia](hog-orientazioni.md#confronti-appaiati-su-validation).
- **Ingresso della CNN.** Manteniamo la binaria. Il grigio è predittivo dell'etichetta
  da una singola firma e l'origine del segnale rimane ambigua.
- **Il controllo valido non è "l'embedding predice la sessione?".** La prima versione lo
  raccomandava per la CNN: per una rete che vede la forma non distingue scanner e
  falsificazione. Il controllo che regge è riportare come numero principale la **condizione
  pulita**, dove entrambe le immagini sono autentiche e la sessione non può agire, accanto
  alle altre.
- **Sfocatura prima di HOG.** Il controllo sul coseno a σ=0,5 lascia aperto il vantaggio in EER.
  La baseline della Fase 4 conserva σ=0.

## Limiti, e cosa non si può concludere

- **Un solo split, un solo seed.** Come tutta la Fase 4. Vale l'esperimento E5.
- **"Non affermabile" non significa "non c'è".** A parità stretta, dentro il modello
  addestrato, tutte le differenze stimate favoriscono il ResNet. Con più firmatari
  potrebbero diventare affermabili: quello che possiamo dire è che **con 11 firmatari non
  le distinguiamo**.
- **Il HOG del confronto usa 4 orientazioni su 9.** Il ResNet è stato confrontato con un HOG
  che spreca più di metà delle sue dimensioni. Un HOG corretto potrebbe allargare o
  restringere il divario: non è misurato.
- **Una sola architettura, una sola sorgente di pre-addestramento.** ResNet-18 su ImageNet.
  Un ResNet-50, o una rete pre-addestrata su documenti scritti invece che su fotografie di
  oggetti, potrebbero dare altro.
- **L'embedding non è interpretabile.** Delle 512 dimensioni non sappiamo cosa significhi
  nessuna: di questo confronto possiamo dire se funziona, non perché.
- **Il livello 4 non separa scanner e tratti della falsificazione**, e in CEDAR nessun test
  su una firma sola può farlo, perché l'etichetta coincide con la sessione. Servirebbe un
  dataset in cui autentiche e falsificate siano state digitalizzate insieme.

## Riproduzione

```bash
conda run -n signature-verification python -m src.pipeline.extract_resnet
```

```bash
conda run -n signature-verification python -m src.experiments.resnet_comparison
```

Il primo scarica i pesi di ImageNet (circa 45 MB da `download.pytorch.org`, nella cache
locale, non nel repository) ed estrae le quattro varianti in meno di un minuto su MPS,
scrivendo `data/processed/resnet.npz` — non versionato, come tutti gli array
preprocessati. Il secondo esegue i quattro livelli in circa 9 minuti e scrive i tre CSV.

I seed sono quelli del progetto. Vale l'eccezione già dichiarata in
[`fase4-svm.md`](fase4-svm.md): la colonna `frazione_repliche_non_migliore` del bootstrap
non è stabile fra esecuzioni; questo script non la scrive.
