# Fase 5 — CNN a due rami

Eseguita il 2026-12-05 sul Mac (arm64, GPU via MPS, torch 2.13.0); tre seed di
addestramento per macchina il 2026-12-18, [sezione dedicata](#tre-seed-di-addestramento-per-macchina-2026-12-18),
corretta dopo la revisione della PR #8 (in [`platform-comparison.md`](platform-comparison.md#revisione-della-pr-8-2026-12-18)).
**Tutto su validation**: il test resta chiuso fino alla Fase 6.

Codice: [`src/data/masks.py`](../src/data/masks.py), [`src/models/siamese.py`](../src/models/siamese.py),
[`src/experiments/siamese_cnn.py`](../src/experiments/siamese_cnn.py). Controlli e verifica dei numeri:
[`notebooks/04-cnn.ipynb`](../notebooks/04-cnn.ipynb), eseguito senza errori; test in
[`tests/test_siamese.py`](../tests/test_siamese.py). Dati completi:
[`phase5-validation.csv`](phase5-validation.csv), [`phase5-bootstrap.csv`](phase5-bootstrap.csv),
[`phase5-curves.csv`](phase5-curves.csv), [`phase5-dead-channels.csv`](phase5-dead-channels.csv),
[`phase5-scores.csv`](phase5-scores.csv), [`phase5-checks.csv`](phase5-checks.csv),
[`phase5-environment.csv`](phase5-environment.csv), e gli stessi file con il prefisso
`phase5-attempt1-` per il primo tentativo. Sono tutti del Mac; quelli della RTX 3070
avranno il prefisso `phase5-cuda-`.

## In sintesi

1. **La CNN adottata non batte la Random Forest della Fase 4, e nella condizione pulita è
   affermabilmente peggiore.** EER su validation, aggregazione per massimo: **0,114**
   combinata, **0,044** pulita, **0,171** abili, contro 0,086, 0,009 e 0,133 della Random
   Forest. Il bootstrap appaiato sugli 11 firmatari dice "CNN peggiore" in 3 confronti su
   16, tutti nella condizione pulita, e "non affermabile" negli altri 13. In nessuno la
   CNN è migliore.
2. **Contro il pavimento senza apprendimento, il coseno di HOG, non c'è differenza
   affermabile** (0,114 contro 0,109 in combinata), salvo un confronto nella condizione
   pulita in cui la CNN è peggiore.
3. **Una baseline con embedding a pesi casuali ottiene EER vicini.** La stessa rete
   prima dell'addestramento, usata come distanza (coseno fra gli embedding del ramo),
   dà 0,1195 combinata, 0,0424 pulita e 0,1732 abili con aggregazione per media, contro
   0,1152, 0,0528 e 0,1628 della CNN addestrata. Non c'è un bootstrap fra le due, e i due
   sistemi differiscono **sia per i pesi sia per la funzione di confronto** (coseno
   contro testa di classificazione): la vicinanza descrive le due configurazioni, **non
   isola il contributo dell'addestramento**. *Correzione del 2026-12-09*: la prima
   versione di questo punto diceva "l'addestramento aggiunge poco", vedi sotto.
4. **Il primo tentativo, la rete esattamente come nel piano, aveva un difetto misurato:**
   59 dei 128 canali dell'ultimo strato non si attivavano più su nessuna delle 1.584
   immagini di training. Senza normalizzazione la rete perdeva metà della capacità, e
   valeva 0,191 combinata. La BatchNorm, unica modifica, ha portato i canali spenti a
   zero e l'EER combinato da 0,191 a 0,114.
5. **Sul Mac l'addestramento si riproduce bit per bit dal seed.** Il primo tentativo,
   rieseguito con il codice modificato, ha dato gli stessi CSV e gli stessi pesi.

**Per il progetto**: con 33 firmatari, una CNN piccola addestrata da zero non supera
feature scritte a mano e Random Forest. È coerente con il confronto col ResNet congelato,
dove nemmeno un descrittore appreso su ImageNet batteva HOG. *Ipotesi, non verificata*:
che una buona parte di quello che la CNN fa venga dall'architettura più che
dall'addestramento. Per verificarla servirebbe il coseno fra embedding anche sulla rete
addestrata, così che cambino solo i pesi.

## I risultati

Fonti: [`phase5-validation.csv`](phase5-validation.csv),
[`phase5-attempt1-validation.csv`](phase5-attempt1-validation.csv), e per le righe di
riferimento [`phase4-validation.csv`](phase4-validation.csv). EER per decisione, 737
decisioni sugli 11 firmatari di validation.

| Modello | Aggr. | EER comb. | EER pulita | EER abili | EER dens. app. | AUC comb. |
|---|---|---|---|---|---|---|
| Random Forest, Fase 4 | max | **0,0857** | **0,0086** | **0,1333** | **0,1259** | 0,9710 |
| *soglia sul coseno di HOG, Fase 4* | *max* | *0,1090* | *0,0233* | *0,1542* | *0,1624* | *0,9504* |
| **CNN, tentativo 2 (con BatchNorm, adottato)** | **max** | **0,1142** | **0,0443** | **0,1714** | **0,1624** | **0,9535** |
| CNN, tentativo 2 | media | 0,1152 | 0,0528 | 0,1628 | 0,1505 | 0,9499 |
| *baseline con embedding a pesi casuali, coseno* | *media* | *0,1195* | *0,0424* | *0,1732* | *0,1505* | *0,9442* |
| *baseline con embedding a pesi casuali, coseno* | *max* | *0,1428* | *0,0338* | *0,2051* | *0,1341* | *0,9316* |
| CNN, tentativo 1 (rete del piano) | max | 0,1913 | 0,1057 | 0,2389 | 0,1870 | 0,9027 |
| CNN, tentativo 1 | media | 0,1913 | 0,1099 | 0,2642 | 0,2519 | 0,8863 |
| *baseline a pesi casuali del tentativo 1, coseno* | *max* | *0,1723* | *0,0952* | *0,2623* | *0,1870* | *0,8969* |

*In corsivo i metodi senza apprendimento. Le due reti non addestrate sono diverse fra
loro: senza BatchNorm le convoluzioni hanno un bias, inizializzato a caso, che cambia
anche i pesi estratti dopo.*

### Quanto si può affermare

Bootstrap appaiato, 2.000 repliche sui firmatari. Differenza di EER **CNN meno
riferimento**: positiva se la CNN è peggiore. Fonte: [`phase5-bootstrap.csv`](phase5-bootstrap.csv).

| CNN | Contro | Combinata | Pulita | Abili | Dens. app. |
|---|---|---|---|---|---|
| max | Random Forest | +0,0286 [−0,0208; +0,0786] | **+0,0357 [+0,0125; +0,0589]** | +0,0381 [−0,0338; +0,1062] | +0,0365 [−0,0419; +0,1345] |
| media | Random Forest | +0,0295 [−0,0146; +0,0679] | **+0,0443 [+0,0244; +0,0772]** | +0,0295 [−0,0338; +0,0971] | +0,0246 [−0,0465; +0,1269] |
| max | coseno di HOG | +0,0052 [−0,0538; +0,0717] | +0,0209 [−0,0017; +0,0427] | +0,0171 [−0,0909; +0,1033] | 0,0000 [−0,1448; +0,1352] |
| media | coseno di HOG | +0,0062 [−0,0479; +0,0581] | **+0,0295 [+0,0087; +0,0606]** | +0,0086 [−0,0866; +0,0952] | −0,0119 [−0,1492; +0,1352] |

*In grassetto gli intervalli che escludono lo zero: tutti dalla parte della CNN peggiore.*

Due letture:

- **Il divario con la Random Forest si vede solo nella condizione pulita**, che è anche
  quella dove gli intervalli sono più stretti, perché le casuali sono il caso facile e
  gli errori sono pochi. Sulle abili il punto stimato è 3,8 punti peggiore, ma
  l'intervallo va da −3,4 a +10,6: con 11 firmatari non si distingue.
- **Il primo tentativo era peggiore in modo netto**: 12 confronti su 16 "CNN peggiore"
  ([`phase5-attempt1-bootstrap.csv`](phase5-attempt1-bootstrap.csv)), 7 su 8 contro la
  Random Forest e 5 su 8 contro il coseno di HOG.

## Il percorso

### Le scelte fatte prima di addestrare

Il piano fissava l'architettura, la loss, l'ottimizzatore e la disciplina di sviluppo.
Le abbiamo tenute tutte, tranne due punti, decisi **prima** di vedere un numero e
registrati come decisioni 15 e 16 in [`../docs/project-context.md`](../docs/project-context.md):

- **L'ingresso è la maschera binaria centrata 192 × 384, non la 128 × 256 della Fase 1.**
  È la stessa immagine che vedono HOG e la Random Forest, prodotta dalla stessa funzione
  `center_on_centroid` (oggi in `src/features/alignment.py`), così il confronto cambia il modello e non l'ingresso.
  Binaria e non grigio, perché il grigio porta ancora la sessione di scansione; non lo
  scheletro, perché butta lo spessore del tratto.
- **L'epoca si sceglie su 7 firmatari di training, non su validation.** Il piano diceva
  "checkpoint sulla loss di validation minima". Ma se l'epoca si sceglie sugli 11
  firmatari di validation, l'EER della CNN su quegli stessi firmatari è ottimistico, e il
  confronto con la Random Forest, i cui iperparametri vengono dalla cross validation sul
  training, non è alla pari. È il difetto che la revisione del 2026-12-05 aveva trovato
  nel confronto col ResNet. Quindi due addestramenti con lo stesso seed: **A**, su 26
  firmatari, sceglie l'epoca con la loss minima sui 7 tenuti fuori (arresto dopo 6 epoche
  senza miglioramento); **B**, su tutti i 33, addestra per quel numero di epoche. In B la
  loss di validation è registrata solo per disegnare la curva.

Le altre scelte non scritte nel piano: padding 1, dropout 0,5, 8.000 coppie ricampionate a
ogni epoca (metà positive, un quarto abili, un quarto casuali), data augmentation con
rotazione entro ±5°, traslazione e scala entro il 5%, e **interpolazione al pixel più
vicino**, così la maschera resta binaria. Una bilineare avrebbe introdotto livelli di
grigio intermedi, il difetto trovato nella variante `bin_224` del ResNet.

### Il controllo aggiunto: la stessa rete senza addestramento

Provando a vuoto il codice di valutazione, con la rete del primo tentativo appena
inizializzata, testa compresa, è venuto fuori un EER combinato di 0,197 (esecuzione
esplorativa, non registrata in un CSV): una rete con pesi casuali separa già le firme
molto meglio del caso. Ne abbiamo fatto un controllo fisso. Non con la testa, però, che da non
addestrata ha un verso casuale e con un altro seed potrebbe dare l'opposto: con il
**coseno fra gli embedding del ramo**, che ha un verso definito, sulla stessa
inizializzazione da cui parte l'addestramento: una **baseline con embedding a pesi
casuali**. Convoluzioni, pooling e media globale estraggono già statistiche locali del
tratto, anche con pesi casuali.

*Correzione del 2026-12-09, dopo una revisione esterna del codice.* La prima versione di
questo paragrafo diceva che il controllo "dice quanto della prestazione viene
dall'addestramento e quanto dall'architettura". Non è così: fra la CNN addestrata e
questa baseline cambiano insieme due cose, i pesi e la funzione di confronto (la testa
di classificazione contro il coseno). La vicinanza degli EER descrive le due
configurazioni ma non attribuisce la differenza all'una o all'altra. Per isolare
l'effetto dell'addestramento sugli embedding andrebbe usato il coseno anche sulla rete
addestrata: non è stato misurato.

### I tre controlli del piano

Eseguiti per entrambi i tentativi con `python -m src.experiments.siamese_cnn --checks`; le celle
permanenti del notebook rieseguono quelli del tentativo adottato.

| Controllo | Tentativo 1 | Tentativo 2 |
|---|---|---|
| Pilota su 5 firmatari, due volte con lo stesso seed: differenza di loss | 0 | 0 |
| Batch fisso di 32 coppie, 300 passi: loss finale senza dropout | 0,00493 | 0,00009 |
| …accuratezza sul batch | 1,0 | 1,0 |
| Simmetria, rete inizializzata e addestrata: massima differenza fra rete(a, b) e rete(b, a) | 0,0 | 0,0 |

I controlli dicono che la macchina funziona: etichette, ciclo di addestramento e
simmetria sono corretti. Non dicono che la rete generalizzi, ed è quello che il primo
tentativo ha mostrato.

### Primo tentativo: la rete del piano, e il suo difetto

Tre blocchi convolutivi da 32, 64 e 128 canali con ReLU, senza normalizzazione, Adam con
learning rate 10⁻³. L'addestramento A ha scelto l'**epoca 5**; il B, su 33 firmatari, ha
un andamento anomalo: la loss di training scende a 0,437 alla seconda epoca e poi si
ferma, 0,418, 0,422, 0,420. Il risultato su validation è nella tabella: 0,191 combinata,
peggio della stessa rete non addestrata usata come distanza (0,172).

Una loss che si ferma così presto e una rete che non fa meglio dei propri pesi casuali
fanno pensare a capacità persa. Abbiamo contato i canali che, dopo la ReLU, escono zero su
**ogni** posizione di **ogni** immagine. Fonte:
[`phase5-attempt1-dead-channels.csv`](phase5-attempt1-dead-channels.csv), sulle 1.584
immagini dei 33 firmatari di training.

| Strato | Canali | Spenti all'inizio | Spenti dopo l'addestramento |
|---|---|---|---|
| 1 | 32 | 2 | 2 |
| 2 | 64 | 2 | 10 |
| 3 | 128 | 6 | **59** |

**Quasi metà dell'ultimo strato è morta durante l'addestramento.** È un difetto noto delle
reti con ReLU senza normalizzazione: se un aggiornamento spinge un canale a dare valori
negativi su tutti gli ingressi, la ReLU lo azzera, il gradiente che lo attraversa è zero
e il canale non torna più in vita. Il ramo produce un embedding di 128 numeri di cui 59
sono sempre zero.

*Come ce ne siamo accorti, per correttezza*: il primo conteggio, esplorativo, l'abbiamo
fatto sulle immagini di validation e dava 60 canali su 128. È una proprietà della rete che
non usa etichette, ma per non far dipendere da validation la decisione successiva il
conteggio registrato è quello sulle immagini di training, fatto dal codice committato.

### Secondo tentativo: una sola modifica

La correzione standard è una **BatchNorm** fra ogni convoluzione e la sua ReLU: tiene
centrata e scalata la distribuzione dei valori in ingresso alla ReLU, e un canale non può
più scivolare tutto sotto lo zero. La convoluzione perde il bias, che la BatchNorm rende
ridondante. Nient'altro cambia: stesse coppie, stesso seed, stessa procedura di scelta
dell'epoca.

**La regola di adozione è stata fissata prima di vedere i numeri del secondo tentativo su
validation**: si adotta se corregge il difetto misurato sul training, qualunque sia l'EER.
Lo corregge: zero canali spenti in tutti e tre gli strati, all'inizio e dopo
l'addestramento ([`phase5-dead-channels.csv`](phase5-dead-channels.csv)).

*Una riserva che va detta*: abbiamo cercato un difetto **perché** il primo tentativo era
andato male su validation. La diagnosi e la regola non usano validation, ma la decisione
di guardare non è indipendente da validation. È una selezione debole, e la protegge il
test della Fase 6, dove la CNN arriva con questa architettura fissata.

L'addestramento A del secondo tentativo ha scelto l'**epoca 3**. Il segnale per sceglierla
è rumoroso: la loss sui 7 firmatari tenuti fuori oscilla fra 0,470 e 0,544 senza una
tendenza, mentre quella di training scende da 0,472 a 0,208, e il minimo all'epoca 3
(0,46973) è sotto quello dell'epoca 1 (0,47020) di meno di un millesimo. Con 26 firmatari
la rete impara presto quello che generalizza, poi comincia a memorizzare.

![Curve del secondo tentativo](../media/phase5-curves.png)

*A sinistra la scelta dell'epoca; a destra l'addestramento finale. La curva del primo
tentativo è in [`../media/phase5-attempt1-curves.png`](../media/phase5-attempt1-curves.png).*

Nell'addestramento B la loss di validation scende ancora alla terza e ultima epoca: 0,451,
0,367, 0,347. **Non l'abbiamo usata**: scegliere più epoche guardando quella curva sarebbe
proprio la selezione su validation che la procedura evita. Lo registriamo come limite: con
7 firmatari la scelta dell'epoca può fermarsi presto.

### Riproducibilità, e un incidente che la conferma

- **Il pilota**, eseguito due volte con lo stesso seed, dà loss identiche in entrambi i
  tentativi.
- **Il primo tentativo è stato rieseguito per intero** dopo l'aggiunta dell'opzione
  `--attempt`: stessa epoca scelta, stesse loss a ogni epoca, stessi CSV di validation e
  di bootstrap, **pesi identici bit per bit** al checkpoint del primo run.
- **I tempi del primo run non sono rappresentativi.** Dall'epoca 5 della scelta le epoche
  passano da circa 58 a circa 114 secondi. In quel momento una seconda sessione di lavoro,
  avviata per errore sullo stesso ramo, stava addestrando la stessa rete sulla stessa GPU.
  Quel run ha ridato lo stesso risultato: lo ha verificato la sessione che l'ha lanciato,
  non un file del repository, quindi lo citiamo solo come conferma. A GPU libera
  un'epoca da 8.000 coppie dura circa 60 secondi senza BatchNorm e circa 70 con.

## Due piattaforme in parallelo: Mac e RTX 3070

Decisione del 2026-12-05, dopo i risultati sopra: gli addestramenti della CNN si spostano
su una **RTX 3070** (CUDA), più veloce, ma **la strada del Mac non si abbandona**. Le due
vanno avanti in parallelo e si confrontano, perché la differenza fra macchine è essa
stessa una misura.

### Perché lo stesso codice, e non funzioni diverse per piattaforma

Se le due macchine eseguissero logiche diverse, una differenza fra i loro numeri potrebbe
venire dal codice o dalla macchina, e non si saprebbe quale. Con lo stesso codice cambia
solo la piattaforma. Da quella dipendono soltanto tre cose:

- **il dispositivo**: MPS sul Mac, CUDA sulla 3070;
- **le impostazioni di ripetibilità**, attive solo su CUDA, vedi sotto;
- **il batch di valutazione** (`--eval-batch`): in valutazione la rete non cambia stato e
  ogni coppia ha il suo punteggio, quindi il numero di coppie per passaggio può cambiare i
  punteggi solo per arrotondamento. Le esecuzioni pubblicate hanno usato 128 sul Mac e 32
  sulla 3070, come registrano i file dell'ambiente. Sul Mac, fra 32 e 128, EER e AUC delle
  reti finali coincidono alla precisione pubblicata; se il batch potesse cambiare l'epoca
  scelta non è dimostrato. Sulla 3070, fra 16 e 32, EER e AUC coincidono allo stesso
  modo (misurato il 2026-12-21; [`platform-comparison.md`](platform-comparison.md), sezione
  dei tre seed). *Corretto il
  2026-12-21*: qui c'era scritto che il batch «serve solo alla memoria» e «non cambia i
  risultati», senza averlo misurato, e che sulla 3070 si usava 64.

I file del Mac tengono il prefisso `phase5-`, già pubblicato; quelli della 3070 hanno
`phase5-cuda-`. Ogni esecuzione scrive anche `environment.csv` (macchina, GPU, versioni,
commit del codice), `checks.csv` e `scores.csv`, con i punteggi delle 737 decisioni.

### La prima prova sulla 3070, e che cosa ha mostrato

Il collega ha eseguito `--checks` sulla 3070 **con il codice del primo tentativo**, il
commit `init cnn`, senza BatchNorm, prima che il resto fosse pubblicato. *I numeri che
seguono vengono dall'uscita del comando che ci ha mandato, non da un file del
repository*: la prova va ripetuta con il codice nuovo, e il suo `phase5-cuda-checks.csv`
la sostituirà.

| | Mac | 3070 |
|---|---|---|
| Secondi per epoca del pilota, 1.000 coppie | 6,6–6,8 | 2,1 |
| Due esecuzioni con lo stesso seed: differenza di loss | 0 | 1,7·10⁻⁴ |
| Overfitting di un batch: loss finale, accuratezza | 0,0049; 1,0 | 0,0113; 1,0 |
| Simmetria | 0,0 | 0,0 |

La 3070 è **circa tre volte più veloce**, ma due esecuzioni con lo stesso seed **non
coincidevano**. Su CUDA alcune operazioni sommano in un ordine che cambia da
un'esecuzione all'altra. Con quel codice la Fase 5 sulla 3070 non sarebbe stata
riproducibile, e la regola 7 non lo permette.

### La correzione, e perché non tocca i numeri del Mac

- **La media globale al posto di `AdaptiveAvgPool2d(1)`.** Fanno lo stesso calcolo, ma su
  CUDA il gradiente del secondo non è ripetibile. Verificato prima di cambiarlo: sul Mac
  (MPS) e sulla CPU i due danno **gli stessi bit**, in avanti e all'indietro, e c'è un
  test che lo controlla (`tests/test_siamese.py`). Nessuno dei due ha parametri, quindi i
  checkpoint già salvati si caricano.
- **Su CUDA**: cuDNN deterministico, `torch.use_deterministic_algorithms(True)` e la
  variabile `CUBLAS_WORKSPACE_CONFIG`. La seconda fa una cosa utile: se un'operazione non
  ha una versione ripetibile **solleva un errore** con il suo nome, invece di passare
  inosservata.

**Verificato sul Mac il 2026-12-05**: con il codice corretto, commit `773c2b1`, i due
tentativi sono stati rieseguiti per intero. Validation, bootstrap e canali spenti sono
**identici** ai file già pubblicati, e le curve anche, salvo la colonna dei secondi. I
controlli danno differenza zero fra le due esecuzioni del pilota
([`phase5-checks.csv`](phase5-checks.csv),
[`phase5-attempt1-checks.csv`](phase5-attempt1-checks.csv)). A GPU libera il pilota
dura 8,0 secondi per 1.000 coppie con BatchNorm e 6,8 senza.

*Una nota sul campo `commit` di [`phase5-environment.csv`](phase5-environment.csv)*: dice
`773c2b1+modified` (prima della traduzione `+modifiche`) perché durante il run c'erano documenti non committati; il codice in
`src/` era quello del commit. Da allora il controllo guarda solo `src/`.

### Il confronto, eseguito il 2026-12-09

Documento completo: [`platform-comparison.md`](platform-comparison.md). In breve:

- **Gli ingressi erano gli stessi**: la rete non addestrata dà sulle due macchine punteggi
  uguali fino alla sesta cifra e EER identici.
- **Ogni macchina ripete sé stessa**, ma le due addestrano **reti diverse**: epoca scelta 3
  sul Mac e 2 sulla 3070, EER che si spostano fino a 4,5 punti in una cella, con il verso
  che dipende dall'aggregazione. Un confronto su otto esclude lo zero, al limite.
- **Le conclusioni di questo documento reggono su entrambe**: la CNN non batte mai la
  Random Forest né il coseno di HOG ed è peggiore della Random Forest nella condizione
  pulita. Il segno della piccola differenza col coseno di HOG invece cambia con la macchina.
- **La conseguenza per la Fase 6**: il bootstrap sui firmatari non contiene la variabilità
  dell'addestramento. La CNN va addestrata con più seed e riportata con la dispersione.

I numeri di questo documento restano quelli del Mac; quelli della 3070 sono nei file
`phase5-cuda-*`.

### Istruzioni per la 3070

1. Scaricare il ramo `phase5-cnn` aggiornato.
2. Copiare dal Mac, nelle stesse cartelle: `data/processed/images_bin.npy`,
   `data/processed/features.npz` e `results/models/rf_both.joblib`. Gli ingressi devono
   essere identici, altrimenti si confronterebbero due cose diverse; e senza il modello del
   Mac il controllo di parità con la Fase 4 può fallire.
3. Eseguire, nell'ordine. *Corretto il 2026-12-21*: i comandi dicevano `--eval-batch 64`,
   ma i file pubblicati della 3070 sono stati prodotti con 32 (`eval_batch` nei file
   dell'ambiente).

```bash
python -m src.experiments.siamese_cnn --checks --eval-batch 32
```

```bash
python -m src.experiments.siamese_cnn --checks --attempt 1 --eval-batch 32
```

   La riga "differenza massima di loss" deve essere **0**. Se invece compare un errore che
   nomina un'operazione "does not have a deterministic implementation", va riportato così
   com'è: è l'operazione da sostituire.

```bash
python -m src.experiments.siamese_cnn --eval-batch 32
```

```bash
python -m src.experiments.siamese_cnn --attempt 1 --eval-batch 32
```

4. Committare sul ramo i file `results/phase5-cuda-*.csv` e `media/phase5-cuda-*.png`. I
   checkpoint restano fuori da git.

## Tre seed di addestramento per macchina (2026-12-18)

Il confronto fra le due macchine aveva lasciato aperta una domanda: quanto si sposta l'EER
della CNN cambiando solo il seed? Il 2026-12-18 la rete adottata è stata addestrata con tre
seed, 42, 1042 e 2042, sul Mac e sulla 3070 (`TRAINING_SEEDS` in
[`src/config.py`](../src/config.py), opzione `--seed` di `siamese_cnn`). Il seed decide
inizializzazione, estrazione delle coppie, augmentation e dropout. Lo split, i 7 firmatari
su cui si sceglie l'epoca e le loro coppie restano fissi. I seed sono distanziati perché
l'epoca *e* estrae le coppie con *seed + e*: con 42 e 43 due addestramenti avrebbero visto
quasi la stessa sequenza di coppie.

Prima dei seed nuovi, il codice con l'opzione `--seed` è stato rieseguito con il seed 42 su
entrambe le macchine. Ciascuna ha ridato i propri file pubblicati: sul Mac il checkpoint è
identico byte per byte, sulla 3070 cambiano solo i secondi per epoca e il file
dell'ambiente.

Fonti: [`phase5-seeds.csv`](phase5-seeds.csv), una riga per addestramento, e
[`phase5-seed-spread.csv`](phase5-seed-spread.csv), medie e dispersione, scritti da
[`src/experiments/platform_comparison.py`](../src/experiments/platform_comparison.py). I
file dei singoli addestramenti sono `phase5-seed<N>-*` sul Mac e `phase5-cuda-seed<N>-*`
sulla 3070.

EER su validation, aggregazione per massimo:

| Macchina | Seed | Epoca scelta | Combinata | Pulita | Abili | Dens. app. |
|---|---|---|---|---|---|---|
| Mac | 42 | 3 | 0,114 | 0,044 | 0,171 | 0,162 |
| Mac | 1042 | 5 | 0,124 | 0,042 | 0,177 | 0,171 |
| Mac | 2042 | 2 | 0,133 | 0,057 | 0,190 | 0,171 |
| 3070 | 42 | 2 | 0,105 | 0,053 | 0,163 | 0,159 |
| 3070 | 1042 | 2 | 0,115 | 0,038 | 0,163 | 0,171 |
| 3070 | 2042 | 5 | 0,128 | 0,049 | 0,177 | 0,150 |
| **Mac, media ± dev. std.** | | | 0,124 ± 0,010 | 0,048 ± 0,008 | 0,180 ± 0,010 | 0,168 ± 0,005 |
| **3070, media ± dev. std.** | | | 0,116 ± 0,012 | 0,046 ± 0,008 | 0,168 ± 0,009 | 0,160 ± 0,010 |

Che cosa si osserva, tutto su validation:

- **Il numero pubblicato del Mac, 0,114, è il migliore dei tre seed del Mac.** Sui sei
  addestramenti la combinata va da 0,105 a 0,133: quasi 3 punti fra il migliore e il
  peggiore, con la stessa architettura, gli stessi dati e la stessa procedura. Il seed 42
  era fissato prima di vedere qualunque risultato, quindi 0,114 non viene da una
  selezione: un addestramento solo è capitato sul lato favorevole.
- **Cambiare seed e cambiare macchina spostano l'EER dello stesso ordine di grandezza.**
  Con il massimo, due addestramenti che differiscono solo per il seed distano in media da
  0,9 a 1,4 punti a seconda della condizione, due che differiscono solo per la macchina da
  0,7 a 1,2; con la media, da 1,8 a 3,0 punti in entrambi i casi. Nessuna delle due fonti
  domina: la macchina sposta di più in tre celle su otto. Con il massimo, nella combinata
  e con le abili la 3070 ha l'EER più basso in tutti e tre i seed. Con tre seed è una
  descrizione, non un test; tabella completa, con il verso delle differenze, in
  [`platform-comparison.md`](platform-comparison.md#tre-seed-per-macchina-2026-12-18).
  *Corretto dopo la revisione della PR #8*: la prima versione diceva «cambiare macchina
  sposta l'EER quanto cambiare seed, non di più», e le tre celle la contraddicono.
- **Le distanze dai modelli classici sono dello stesso ordine della dispersione fra seed.**
  Sulla combinata, con il massimo, la Fase 4 dà 0,109 alla Random Forest senza le due
  colonne di pressione, il controllo a parità d'informazione (decisione 19), 0,109 anche al
  coseno di HOG e 0,086 alla Random Forest su entrambi i blocchi, che vede anche la
  pressione. La media della CNN, 0,124 sul Mac e 0,116 sulla 3070, sta sopra tutti; il suo
  addestramento migliore, 0,105, sta sotto la Random Forest senza pressione e il coseno. Con
  un addestramento solo queste distanze non si potevano leggere. La variabilità dei modelli
  classici fra seed non l'abbiamo misurata. *Aggiornato dopo l'unione con la PR #7*: la
  prima versione confrontava con la Random Forest e la SVM sul solo blocco forma, 0,106 e
  0,111, che vedono meno della CNN.
- **Media o massimo.** In media sui tre seed il massimo resta migliore in combinata su
  entrambe le macchine (Mac 0,124 contro 0,128, 3070 0,116 contro 0,121), ma non in ogni
  addestramento: sulla 3070, con i seed 1042 e 2042, vince la media. La decisione 6 regge
  in media; per la CNN la scelta è meno stabile.
- **La rete non addestrata dà gli stessi EER e AUC sulle due macchine, alla precisione
  pubblicata, con tutti e tre i seed.** I punteggi differiscono per arrotondamento, al più
  di 4,6·10⁻⁶ ([`phase5-seed-score-agreement.csv`](phase5-seed-score-agreement.csv)). È
  coerente con pesi iniziali uguali, perché l'inizializzazione avviene sulla CPU, e con
  ingressi uguali; che le maschere siano le stesse lo verifica a parte la loro impronta nei
  file dell'ambiente. *Corretto dopo la revisione della PR #8*: la prima versione diceva
  «identica, differenza zero in ogni cella», vero per gli EER, non per i punteggi. Nella
  condizione pulita, la rete non addestrata confrontata con il coseno
  fa meglio della CNN addestrata in tutti e sei gli addestramenti: con il massimo, da 0,029
  a 0,034 contro da 0,038 a 0,057. Resta la riserva di sopra: cambia anche la funzione di
  confronto.

*Osservato su validation*: con tre seed per macchina le dispersioni sono descrittive, non
un test.

## Che cosa cambia per la Fase 6

- **Va al test la CNN del secondo tentativo**, con questa architettura e questa procedura,
  insieme alla Random Forest e alla SVM. Non si modifica più guardando validation.
- **La CNN va al test con tutti e tre i seed**, riportando media e dispersione. Nessun seed
  si sceglie guardando validation: scegliere adesso il migliore dei tre darebbe una stima
  ottimistica. 0,114 non lo era per selezione, perché il seed 42 era fissato prima; era
  solo il più favorevole dei tre. *Corretto dopo la revisione della PR #8*: la prima
  versione lo diceva «ottimistico» come se fosse stato scelto. Quali macchine portare al
  test lo fissa il protocollo della Fase 6. La ResNet fine-tunata usa gli stessi tre seed.
- **Il numero da leggere per primo è la condizione pulita**, ed è proprio quella in cui la
  CNN è affermabilmente dietro la Random Forest.
- **La baseline con embedding a pesi casuali** va riportata al test accanto alla CNN.
  Per chiedersi che cosa aggiunga l'addestramento agli embedding serve anche il coseno
  sulla rete addestrata, a parità di funzione di confronto.
- **Ogni numero della CNN dichiara la macchina su cui è stato misurato.** Le due strade
  vanno avanti in parallelo, e nessuna tabella mette insieme numeri di Mac e 3070 senza
  dirlo.
- **Il confronto si fa anche a parità d'informazione** (decisione 19 di
  [`project-context.md`](../docs/project-context.md), 2026-12-17). La CNN resta sulla sola
  maschera; accanto alla Random Forest su entrambi i blocchi, che resta il modello
  principale, va al test una Random Forest senza le due colonne di pressione, che vede
  tutto ciò che si calcola dalla maschera: la stessa informazione della CNN. *Corretto il
  2026-12-18*: la prima versione indicava la SVM e la Random Forest sul solo blocco forma,
  che vedono meno della CNN (vedi *Limiti*). Si aggiunge una ResNet-18 pre-addestrata e
  fine-tunata (decisione 20).

## Limiti

- **Un'architettura e un seed di split.** Il piano chiede di analizzarne una bene invece
  di provarne venti, e lo abbiamo rispettato, con l'eccezione dichiarata della BatchNorm.
  I seed di addestramento sono tre per macchina dal 2026-12-18 (sezione sopra); quanto
  varierebbe l'EER con un altro split resta E5.
- **11 firmatari di validation**: gli intervalli sulle abili sono larghi 14 punti.
- **La scelta dell'epoca su 7 firmatari è rumorosa**, vedi sopra.
- **Il confronto con la baseline a pesi casuali non ha un bootstrap** e cambia anche la
  funzione di confronto: non affermiamo né che l'addestramento aiuti né che non aiuti.
- **Piattaforma**: i numeri di questo documento sono del Mac, arm64 con MPS. Quelli della
  3070 non coincideranno, ed è il confronto fra le due strade a dire di quanto.
- **La CNN e la Random Forest non vedono la stessa informazione.** *Osservato il
  2026-12-17.* La scelta dell'ingresso, sopra, dice che la maschera è "la stessa immagine
  che vedono HOG e la Random Forest". Vale per il blocco forma, non per l'altro: la Random
  Forest riceve anche due colonne di pressione, media e deviazione standard
  dell'intensità del grigio dentro il tratto, che la CNN non vede. Il confronto CNN–RF
  cambia quindi insieme il modello e l'informazione.

  *Prima lettura, 2026-12-17.* Come termine di paragone a parità d'informazione avevamo
  preso il solo blocco forma. Su validation, aggregazione per massimo, la SVM solo forma ha
  EER combinata 0,1109, pulita 0,0295 e abili 0,1775
  ([`phase4-validation.csv`](phase4-validation.csv)), la CNN 0,1142, 0,0443 e 0,1714
  ([`phase5-validation.csv`](phase5-validation.csv)). Una Random Forest sul solo blocco
  forma dava 0,1057, 0,019 e 0,1523, e ne avevamo concluso che il vantaggio della Random
  Forest venisse in parte dal modello e in parte dalla pressione (in combinata 0,85 punti
  contro 2,0).

  *Corretta il 2026-12-18.* Quattro delle sei colonne del secondo blocco si calcolano
  dalla maschera: quantità d'inchiostro, lunghezza dello scheletro, spessore del tratto,
  componenti connesse. Solo due, `pressure` e `pressure_sd`, vengono dal grigio. Il solo
  blocco forma vede quindi meno della CNN, e i 2,0 punti erano dell'intero blocco, non
  della pressione. Il termine di paragone esatto è una Random Forest senza quelle due
  colonne ([`phase4-svm.md`](phase4-svm.md)): 0,1090, 0,0148 e 0,1671. A parità
  d'informazione la CNN è vicina alla Random Forest in combinata (0,5 punti) e sulle abili
  (0,4), lontana nella pulita (3,0). Il resto del vantaggio della Random Forest completa
  viene dalle due colonne di pressione: 2,3 punti in combinata, 0,6 nella pulita, 3,4
  sulle abili. *Osservato su validation, non testato*: fra la CNN e le Random Forest non è
  stato fatto un bootstrap; il confronto si fa al test.

## Riproduzione

```bash
conda run -n signature-verification python -m src.experiments.siamese_cnn --checks
```

```bash
conda run -n signature-verification python -m src.experiments.siamese_cnn
```

```bash
conda run -n signature-verification python -m src.experiments.siamese_cnn --attempt 1
```

I controlli durano circa due minuti; ciascun addestramento completo fra 14 e 17 minuti
sul Mac a GPU libera. Richiedono `data/processed/images_bin.npy` e
`data/processed/features.npz`; la valutazione richiede anche il modello della Fase 4,
`results/models/rf_both.joblib`, e verifica che ridia esattamente i numeri di
`phase4-validation.csv` prima di usarlo nel bootstrap.
