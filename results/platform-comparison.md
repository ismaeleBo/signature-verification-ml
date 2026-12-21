# La stessa CNN su due macchine: Mac contro RTX 3070

Misurato il 2026-12-09, **su validation**; tre seed per macchina il 2026-12-18, nella
[sezione dedicata](#tre-seed-per-macchina-2026-12-18), corretta dopo la
[revisione della PR #8](#revisione-della-pr-8-2026-12-18), in due giri. Codice: [`src/experiments/siamese_cnn.py`](../src/experiments/siamese_cnn.py), lo
stesso sulle due macchine, e [`src/experiments/platform_comparison.py`](../src/experiments/platform_comparison.py).
Tabella completa: [`platform-comparison.csv`](platform-comparison.csv). File delle due
strade: `phase5-*` per il Mac, `phase5-cuda-*` per la 3070. Il contesto della decisione è in
[`phase5-cnn.md`](phase5-cnn.md), sezione *Due piattaforme in parallelo*.

## La domanda

Quanto si spostano i numeri della CNN cambiando **solo** la macchina? Codice, split, seed,
immagini e modello della Fase 4 sono gli stessi. Cambiano l'hardware, le librerie di
calcolo della GPU e il generatore casuale da cui pesca il dropout, che è diverso fra GPU
Apple e NVIDIA anche con lo stesso seed.

## In sintesi

1. **Gli ingressi erano gli stessi.** La rete **non addestrata** parte dagli stessi pesi
   sulle due macchine, perché l'inizializzazione avviene sulla CPU. I suoi punteggi
   differiscono al massimo di 1,5·10⁻⁶, cioè solo per arrotondamento; l'ordine delle 737
   decisioni è identico (correlazione di rango 1,0000) e gli EER coincidono alla quarta
   cifra. Con immagini diverse non succederebbe. Anche il controllo di parità con la
   Fase 4 è passato sulla 3070. *Precisato il 2026-12-18*: punteggi così vicini sono un
   indizio forte, non una prova. La prova indipendente è l'impronta SHA-256 delle
   maschere, registrata dagli addestramenti del 2026-12-18 e uguale sulle due macchine.
2. **Ognuna delle due macchine è ripetibile con sé stessa**: due esecuzioni del pilota con
   lo stesso seed danno la stessa loss, sul Mac e sulla 3070.
3. **Ma le due macchine addestrano reti diverse.** Con la rete adottata la scelta
   dell'epoca cade sulla 3 sul Mac e sulla 2 sulla 3070. I punteggi delle decisioni
   differiscono fino a 0,45 in probabilità, e l'ordine delle decisioni coincide solo in
   parte (correlazione di rango 0,97).
4. **L'EER si sposta fino a 4,5 punti in una singola cella**, e il verso dipende
   dall'aggregazione: con la media il Mac è più basso, con il massimo lo è la 3070. Uno
   solo degli 8 confronti della rete adottata esclude lo zero, e al limite.
5. **Le conclusioni della Fase 5 reggono su entrambe le macchine**: la CNN non è mai
   migliore della Random Forest né del coseno di HOG, ed è affermabilmente peggiore della
   Random Forest nella condizione pulita. Ma la **differenza col coseno di HOG cambia
   segno** a seconda della macchina: +0,005 sul Mac, −0,004 sulla 3070.
6. **Il difetto del primo tentativo si riproduce**: senza normalizzazione si spengono 51
   canali su 128 dell'ultimo strato sulla 3070, 59 sul Mac.

**La lezione, che va oltre questo confronto.** Il bootstrap sui firmatari misura
l'incertezza dovuta a *quali* firmatari stanno in validation, **per un modello fissato**.
Non contiene la variabilità dell'addestramento della rete. Qui cambiare soltanto la
macchina ha spostato una cella di 4,5 punti: è la stessa grandezza delle differenze fra
CNN e Random Forest che stavamo leggendo. Quindi **un solo addestramento non basta per
confrontare la CNN con gli altri modelli a livello di pochi punti**: in Fase 6
l'addestramento va ripetuto con più seed, riportando la dispersione.

## Che cosa era uguale e che cosa no

Fonti: [`phase5-environment.csv`](phase5-environment.csv), [`phase5-cuda-environment.csv`](phase5-cuda-environment.csv).

| | Mac | 3070 |
|---|---|---|
| Hardware | Apple, arm64, GPU via MPS | NVIDIA GeForce RTX 3070, x86-64, CUDA 13.0, cuDNN 9.29 |
| Sistema | macOS 27 | Linux (Arch) |
| Python, torch, NumPy, scikit-learn | 3.10.22, 2.13.0, 2.2.6, 1.7.2 | gli stessi |
| Codice | lo stesso: `src/train.py` (oggi diviso fra `src/training/siamese.py` e `src/experiments/siamese_cnn.py`) è identico fra i commit dei due run, salvo il controllo dei file modificati in `ambiente()` (oggi `environment_rows()`) | |
| Batch di valutazione | 128 | 32, per la memoria. *Corretto il 2026-12-18*: qui c'era scritto «non cambia i risultati», senza averlo misurato; la misura è nella [sezione dei tre seed](#tre-seed-per-macchina-2026-12-18) |

Gli ingressi, cioè maschere centrate, feature e modello della Fase 4, sono stati copiati
dal Mac. La prova che erano davvero gli stessi è il punto 1 della sintesi; da ora
`environment.csv` registra anche l'impronta SHA-256 dei tre file.

## Ripetibilità dentro ciascuna macchina

Fonti: [`phase5-checks.csv`](phase5-checks.csv), [`phase5-cuda-checks.csv`](phase5-cuda-checks.csv).
Rete adottata, con BatchNorm.

| Controllo | Mac | 3070 |
|---|---|---|
| Pilota, loss all'epoca 1 e 2 | 0,65212; 0,56706 | 0,65533; 0,57366 |
| Due esecuzioni con lo stesso seed: differenza | **0** | **0** |
| Overfitting di un batch: loss finale, accuratezza | 0,00009; 1,0 | 0,00016; 1,0 |
| Simmetria | 0,0 | 0,0 |

La loss del pilota è diversa fra le due macchine già alla prima epoca, ma ciascuna ripete
la propria esattamente. Sulla 3070 è così solo dopo la correzione per CUDA: con il codice
precedente due esecuzioni differivano di 1,7·10⁻⁴ (vedi `phase5-cnn.md`).

*I controlli del primo tentativo sulla 3070 non sono stati eseguiti*, e abbiamo deciso di
non chiederli: il primo tentativo è quello scartato, e la ripetibilità sulla 3070 è già
mostrata dal tentativo adottato. Allo stesso modo, sulla 3070 la ripetibilità è
verificata sul pilota, non rieseguendo l'addestramento completo come sul Mac.

## Le due reti

Fonti: [`phase5-curves.csv`](phase5-curves.csv), [`phase5-cuda-curves.csv`](phase5-cuda-curves.csv).

| Epoca | Loss di training, Mac | 3070 | Loss di selezione, Mac | 3070 |
|---|---|---|---|---|
| 1 | 0,472 | 0,470 | 0,470 | 0,486 |
| 2 | 0,329 | 0,325 | 0,520 | **0,482** |
| 3 | 0,289 | 0,285 | **0,470** | 0,484 |
| 4 | 0,277 | 0,274 | 0,544 | 0,545 |
| 5 | 0,258 | 0,261 | 0,482 | 0,507 |

*Addestramento A, sui 26 firmatari; in grassetto il minimo, cioè l'epoca scelta.*

La loss di training è quasi la stessa: le due macchine imparano allo stesso ritmo. Quella
sui 7 firmatari tenuti fuori, che decide l'epoca, prende strade diverse già alla prima
epoca, e porta a scegliere 3 epoche sul Mac e 2 sulla 3070. Le due reti finali differiscono
quindi sia per la traiettoria sia per la durata dell'addestramento.

## Quanto si spostano gli EER, e se si può affermare

Fonte: [`platform-comparison.csv`](platform-comparison.csv). Differenza **3070 meno Mac**,
bootstrap appaiato sugli 11 firmatari, 2.000 repliche, sulle stesse 737 decisioni.

| Rete adottata | Condizione | Mac | 3070 | Differenza [IC 95%] |
|---|---|---|---|---|
| media | combinata | 0,1152 | 0,1395 | **+0,0243 [+0,0010; +0,0401]** |
| media | pulita | 0,0528 | 0,0719 | +0,0190 [−0,0194; +0,0354] |
| media | abili | 0,1628 | 0,1966 | +0,0338 [−0,0048; +0,0552] |
| media | densità appaiata | 0,1505 | 0,1952 | +0,0447 [−0,0287; +0,0677] |
| massimo | combinata | 0,1142 | 0,1047 | −0,0095 [−0,0272; +0,0196] |
| massimo | pulita | 0,0443 | 0,0528 | +0,0086 [−0,0102; +0,0223] |
| massimo | abili | 0,1714 | 0,1628 | −0,0086 [−0,0357; +0,0233] |
| massimo | densità appaiata | 0,1624 | 0,1587 | −0,0037 [−0,0418; +0,0216] |

Tre letture:

- **Un solo confronto su otto esclude lo zero**, e di un millesimo. Con otto confronti al
  95%, trovarne uno al limite non è un segnale forte.
- **Il verso dipende dall'aggregazione.** Sul Mac media e massimo danno quasi lo stesso
  EER, 0,1152 e 0,1142. Sulla 3070 no: 0,1395 contro 0,1047. Un'interpretazione
  possibile, **non verificata**: la rete della 3070, addestrata un'epoca in meno, separa
  bene quando basta un riferimento molto simile, ma la media sui 5 riferimenti le riesce
  peggio. È un'osservazione su una sola coppia di reti, da non generalizzare.
- **La grandezza conta più del verso**: fino a 4,5 punti in una cella e più di 2 punti in
  tre celle su otto, solo cambiando macchina.

Primo tentativo, senza normalizzazione: nessuno degli otto confronti esclude lo zero, e
la 3070 è più bassa in sette celle su otto, fino a 2,9 punti con il massimo in combinata.

## Le conclusioni della Fase 5 sulle due macchine

Fonti: [`phase5-bootstrap.csv`](phase5-bootstrap.csv), [`phase5-cuda-bootstrap.csv`](phase5-cuda-bootstrap.csv),
e i file `attempt1` corrispondenti. Esiti del bootstrap della CNN contro i due
riferimenti della Fase 4, su 8 confronti ciascuno: 2 aggregazioni per 4 condizioni.

| | Mac | 3070 |
|---|---|---|
| Rete adottata contro la Random Forest: "CNN peggiore" | 2 su 8, nella pulita | 3 su 8, nella pulita e in combinata con la media |
| Rete adottata contro il coseno di HOG: "CNN peggiore" | 1 su 8, nella pulita | 2 su 8, nella pulita |
| Rete adottata: "CNN migliore", contro l'uno o l'altro | 0 | 0 |
| Primo tentativo contro la Random Forest: "CNN peggiore" | 7 su 8 | 7 su 8 |
| Primo tentativo contro il coseno di HOG: "CNN peggiore" | 5 su 8 | 3 su 8 |

**Le conclusioni reggono**: su nessuna delle due macchine la CNN batte un riferimento, e su
entrambe è affermabilmente peggiore della Random Forest nella condizione pulita. Quello che
**non** regge è il segno dei punti stimati piccoli. Contro il coseno di HOG, in combinata
con il massimo, la differenza è +0,0052 sul Mac e −0,0043 sulla 3070: una frase come "la
CNN è leggermente peggio del coseno di HOG" sarebbe stata vera su una macchina e falsa
sull'altra.

## La rete non addestrata, cioè la prova che gli ingressi erano gli stessi

| | Massima differenza fra i punteggi | Correlazione di rango | EER |
|---|---|---|---|
| Rete adottata, non addestrata | 1,5·10⁻⁶ | 1,0000 | identici in tutte le condizioni |
| Rete adottata, addestrata | 0,45 | 0,97 | vedi sopra |
| Primo tentativo, non addestrato | 5,2·10⁻⁷ | 1,0000 | identici |
| Primo tentativo, addestrato | 0,41 | 0,98–0,99 | vedi sopra |

La rete non addestrata è la stessa funzione sulle due macchine: stessi pesi, nessun
dropout in valutazione. Se le maschere fossero state diverse, i suoi punteggi
differirebbero molto più che alla sesta cifra. È anche la misura di quanto pesa il solo
arrotondamento delle due GPU: niente, a livello di EER. **Tutta la differenza fra le reti
addestrate viene dall'addestramento.**

*Precisato il 2026-12-18.* "Identici" vale per gli EER, non per i punteggi, che
differiscono alla sesta cifra. Quella differenza contiene anche il batch di valutazione,
128 sul Mac e 32 sulla 3070. Che gli ingressi siano gli stessi è un'ipotesi coerente con
questi numeri; la verifica indipendente è l'impronta delle maschere, uguale sulle due
macchine nei file dell'ambiente dei seed 1042 e 2042.

## Velocità

Fonti: la colonna `seconds` di [`phase5-curves.csv`](phase5-curves.csv) e
[`phase5-cuda-curves.csv`](phase5-cuda-curves.csv) e dei file `attempt1`, più i controlli.

| | Mac | 3070 | Rapporto |
|---|---|---|---|
| Rete adottata, secondi per epoca da 8.000 coppie | 70,2 | 27,5 | 2,6 |
| Primo tentativo, secondi per epoca | 59,5 | 21,9 | 2,7 |
| Pilota con BatchNorm, secondi per 1.000 coppie | 8,0 | 3,15 | 2,5 |
| Addestramento completo della rete adottata | 14,0 minuti, 12 epoche | 4,6 minuti, 10 epoche | — |

*I secondi per epoca comprendono la valutazione di fine epoca. I tempi totali non si
confrontano direttamente, perché le due macchine hanno scelto un numero di epoche diverso.*

La 3070 è circa **2,6 volte più veloce**. Per la Fase 6 vuol dire, come stima, una
ventina di minuti invece di più di un'ora per cinque addestramenti della rete adottata con
seed diversi.

## Il percorso

1. **Prima prova sulla 3070**, con il codice del primo tentativo: tre volte più veloce, ma
   non ripetibile, con 1,7·10⁻⁴ di differenza fra due esecuzioni. Documentata in
   `phase5-cnn.md`.
2. **Correzione** per CUDA: media globale al posto di `AdaptiveAvgPool2d(1)`, cuDNN
   deterministico, `use_deterministic_algorithms`. Verificato prima che non cambiasse un
   bit sul Mac.
3. **Run sulla 3070** (commit `4d2631c`): ripetibile, differenza zero nel pilota.
4. **Un file di troppo nello stesso commit**: `acquisition-artifact.csv`, un risultato
   della Fase 1, era stato rigenerato sulla 3070, con grigio 0,7193 e binario 0,4898
   contro 0,7292 e 0,5008 del Mac. Il file è tornato alla versione del Mac (commit
   `ddc6730`), perché i documenti citano quei numeri. *Non usiamo quella esecuzione come
   misura*: non sappiamo con quali immagini grigie sia stata fatta, perché il grigio non
   era fra i file copiati.
5. **Un file mancante**: i controlli del primo tentativo sulla 3070. Il confronto è stato
   reso capace di procedere senza, segnalandolo.
6. **Un controllo che mancava**: non avevamo modo di dimostrare da un file che gli
   ingressi fossero gli stessi. La rete non addestrata lo ha dimostrato a posteriori; da
   ora `environment.csv` registra l'impronta dei tre file di ingresso.
7. **Che cosa non abbiamo rifatto, e perché.** Avevamo pensato di chiedere un altro giro
   sulla 3070: i controlli mancanti, e la ripetizione dei due addestramenti per registrare
   le impronte e verificare la ripetibilità del run completo. Abbiamo rinunciato: le
   conclusioni non dipendono da nessuna delle tre cose, perché la rete non addestrata
   dimostra già che gli ingressi coincidevano. Le impronte saranno registrate dai run
   della Fase 6.

## Tre seed per macchina (2026-12-18)

La domanda lasciata aperta qui sotto, nei *Limiti*, era se cambiare macchina sposti i
numeri più o meno che cambiare seed. Il 2026-12-18 la rete adottata è stata addestrata con
i seed 42, 1042 e 2042 su entrambe le macchine: sei addestramenti, valutati sulle stesse
737 decisioni. La tabella per addestramento è in [`phase5-cnn.md`](phase5-cnn.md); qui il
confronto fra le due fonti di variabilità. Fonte:
[`phase5-seed-spread.csv`](phase5-seed-spread.csv).

**Prima, la ripetibilità dell'addestramento completo.** Con il codice nuovo e il seed 42
ciascuna macchina ha ridato i propri file pubblicati. Sul Mac il checkpoint è identico byte
per byte. Sulla 3070, dove nel 2026-12-09 la ripetibilità era verificata solo sul pilota,
cambiano solo i secondi per epoca e il file dell'ambiente: le loss di tutte le epoche, la
scelta dell'epoca e gli EER coincidono. I numeri pubblicati della 3070 venivano da un codice
precedente alla traduzione, al refactoring e alla correzione delle soglie `float32`: nessuna
di queste modifiche li ha cambiati.

EER della CNN su validation, per aggregazione e condizione; le ultime tre colonne in punti
percentuali:

| Aggregazione | Condizione | Mac, media ± dev. std. | 3070, media ± dev. std. | Cambia solo il seed | Cambia solo la macchina | 3070 − Mac |
|---|---|---|---|---|---|---|
| massimo | combinata | 0,124 ± 0,010 | 0,116 ± 0,012 | 1,41 | 0,78 | −0,78 |
| massimo | pulita | 0,048 ± 0,008 | 0,046 ± 0,008 | 0,98 | 0,71 | −0,15 |
| massimo | abili | 0,180 ± 0,010 | 0,168 ± 0,009 | 1,12 | 1,21 | −1,21 |
| massimo | densità appaiata | 0,168 ± 0,005 | 0,160 ± 0,010 | 0,94 | 0,79 | −0,79 |
| media | combinata | 0,128 ± 0,015 | 0,121 ± 0,016 | 1,97 | 2,29 | −0,67 |
| media | pulita | 0,061 ± 0,017 | 0,058 ± 0,013 | 1,84 | 1,84 | −0,28 |
| media | abili | 0,180 ± 0,019 | 0,177 ± 0,018 | 2,40 | 2,60 | −0,35 |
| media | densità appaiata | 0,175 ± 0,023 | 0,175 ± 0,023 | 2,98 | 2,98 | 0,00 |

*Cambia solo il seed* e *cambia solo la macchina* sono la differenza assoluta media fra
due addestramenti che differiscono **solo** per il seed (sei coppie, sulla stessa
macchina) o **solo** per la macchina (tre coppie, con lo stesso seed). *3070 − Mac* è la
stessa differenza con il segno, mediata sui tre seed: negativa se la 3070 ha l'EER più
basso. La deviazione standard è campionaria, su tre valori. Le colonne
`seeds_3070_lower` e `seeds_mac_lower` del CSV dicono in quanti seed vince ciascuna
macchina.

- **Cambiare seed e cambiare macchina spostano l'EER dello stesso ordine di grandezza.**
  Con il massimo da 0,7 a 1,4 punti, con la media da 1,8 a 3,0. Nessuna delle due fonti
  domina l'altra: cambiare macchina sposta di più in tre celle su otto (le abili con il
  massimo, combinata e abili con la media), quanto il seed in due, di meno in tre. Con tre
  seed e differenze a coppie non indipendenti è una descrizione: non dimostra che le due
  fonti siano equivalenti e non esclude un effetto sistematico della macchina. *Corretto
  dopo la revisione*: la prima versione diceva «cambiare macchina sposta l'EER quanto
  cambiare seed, non di più», e le tre celle in cui la macchina sposta di più la
  contraddicono.
- **Con il massimo, nella combinata e con le abili la 3070 ha l'EER più basso in tutti e
  tre i seed**: in media 0,8 e 1,2 punti. Nella densità appaiata è più bassa in due seed e
  pari nel terzo; nella pulita, e con la media in ogni condizione, il verso cambia da seed
  a seed. Tre seed su tre non bastano per dire che la 3070 addestri reti migliori: è una
  descrizione, non un test. Lo riportiamo perché gli addestramenti della Fase 6 si fanno
  sulla 3070. La differenza con segno l'ha chiesta la revisione: la sola differenza
  assoluta la nascondeva. *Corretto il 2026-12-21*: qui c'era scritto che, con il verso a
  caso, tre seed nello stesso verso «capiterebbero una volta su quattro». Vale solo se i
  tre segni sono indipendenti, equiprobabili e senza pareggi, ipotesi che non abbiamo
  verificato, e non tiene conto che le celle guardate sono otto.
- **I 4,5 punti del 2026-12-09 stanno nella cella più variabile.** Erano nella densità
  appaiata con la media: sui sei addestramenti quella cella va da 0,150 a 0,195, e cambiare
  seed la sposta in media di 3,0 punti, quanto cambiare macchina. I tre seed mettono quei
  4,5 punti in contesto, ma non dimostrano che non dipendessero dalla macchina. *Corretto
  dopo la revisione*: la prima versione diceva che «non erano un'anomalia della
  piattaforma», più di quanto i dati sostengano.
- **La rete non addestrata dà gli stessi EER e AUC sulle due macchine, alla precisione
  pubblicata, con tutti e tre i seed.** I punteggi però non sono identici: differiscono al
  più di 1,5·10⁻⁶ con il seed 42 e di 4,6·10⁻⁶ con il 2042, con correlazione di rango
  1,0000 ([`phase5-seed-score-agreement.csv`](phase5-seed-score-agreement.csv)). È
  arrotondamento, delle due GPU e dei due batch di valutazione. *Corretto dopo la
  revisione*: la prima versione diceva «identica sulle due macchine, differenza zero in
  ogni cella», vero per gli EER, non per i punteggi.
- **La scelta dell'epoca si scambia**: sul Mac 3, 5 e 2 per i tre seed, sulla 3070 2, 2 e
  5.

**Il batch di valutazione non era lo stesso**: 128 sul Mac, 32 sulla 3070, che con 8 GB
richiede 32. In valutazione la rete non cambia stato e ogni coppia ha il suo punteggio,
quindi il batch può cambiare solo l'arrotondamento; ma entra anche nella scelta
dell'epoca, attraverso la loss sui 7 firmatari tenuti fuori. Misurato sul Mac, sulle tre
reti finali, da [`src/experiments/eval_batch.py`](../src/experiments/eval_batch.py) in
[`phase5-eval-batch.csv`](phase5-eval-batch.csv): con 32 invece di 128 i logit delle coppie
di validation cambiano al più di 4,8·10⁻⁷, quelli delle coppie di selezione per niente, e
EER e AUC coincidono alla precisione pubblicata, quattro decimali. Con il batch dei file
pubblicati, 128, le tre reti ridanno le metriche pubblicate.

**Questa misura non dice se il batch potesse cambiare l'epoca scelta.** Le reti finali
sono riaddestrate su tutti i 33 firmatari, compresi i 7 tenuti fuori: la loss sulle coppie
di selezione che misuriamo è quella della rete finale, non quella delle reti della corsa
A, addestrate su 26 firmatari, che hanno scelto l'epoca e non sono salvate. Nei sei
addestramenti la loss di selezione migliore stacca la seconda di almeno 4,7·10⁻⁴ (colonna
`loss_selection` dei file `curves`, arrotondata a cinque decimali): suggerisce che la
scelta sia stabile, ma non lo dimostra, perché nessuna misura limita la perturbazione dei
logit nelle reti della corsa A. Per dimostrarlo bisognerebbe ripetere la sola corsa A con
i due batch, early stopping compreso; non l'abbiamo fatto. *Corretto il 2026-12-21, dopo
il secondo giro della revisione*: la prima versione concludeva che «l'arrotondamento non
poteva cambiare l'epoca scelta». I file pubblicati della CNN restano con 128 sul Mac,
perché si riproducano identici; i modelli nuovi usano 32 su entrambe le macchine.

**Sulla 3070**, misurato il 2026-12-21 dal collega con 16 e 32 coppie per passaggio
([`phase5-cuda-eval-batch.csv`](phase5-cuda-eval-batch.csv), trascritto dal suo output
con lo stesso formato che scrive lo script): i logit cambiano al più di 1,9·10⁻⁶, e qui
cambiano anche quelli delle coppie di selezione, che sul Mac restavano identici; la loss
della rete finale su quelle coppie cambia al più di 1,1·10⁻⁹. EER e AUC coincidono alla
precisione pubblicata, e con 32, il batch dei file pubblicati, le tre reti ridanno le
metriche pubblicate. È un confronto 16/32, distinto dal 32/128 del Mac: dice che sulla
3070 il batch sposta i punteggi solo per arrotondamento, non che cosa darebbe 128, che la
3070 non usa. Valgono le stesse riserve sulle reti finali.

**Un'impronta diversa, senza effetto sui numeri.** I file dell'ambiente registrano ora
l'impronta degli ingressi. Maschere e Random Forest della Fase 4 sono identiche sulle due
macchine; `features.npz` no (`fa10ba928397bd6f` sulla 3070, `73da391deec5385a` sul Mac).
Quello che la CNN ne usa coincide: la differenza d'inchiostro di ogni decisione è uguale
nei sei file di punteggi, e `platform_comparison` si ferma se non lo è; il controllo di
parità con la Fase 4, che ricalcola Random Forest e coseno di HOG dalle feature, è passato
su entrambe. L'ipotesi è che il file della 3070 sia stato scritto prima della traduzione,
con i nomi delle feature in italiano che `load_features` traduce al caricamento.
*Verificato il 2026-12-21*: l'impronta del contenuto (comando in *Riproduzione*), calcolata
dopo che `load_features` ha tradotto i nomi, vale `803ec212fa91f9a6` sul Mac e, eseguita
dal collega, anche sulla 3070. Le feature sono le stesse: la differenza sta nel file, non
nei valori. Che venga proprio dai nomi in italiano resta l'ipotesi più semplice, non
verificata; per i numeri non cambia niente. Gli addestramenti
nuovi registrano nel file dell'ambiente anche il seed (`training_seed`); quelli del
2026-12-18 lo hanno solo nel nome del file.

*Osservato su validation, con tre seed per macchina*: descrizione, non test.

## Revisione della PR #8 (2026-12-18)

Il collega ha rivisto la PR dei tre seed
([commento](https://github.com/ismaeleBo/signature-verification-ml/pull/8#issuecomment-7848394587)). Ha ricalcolato
dai punteggi versionati 96 EER, 96 AUC e le statistiche riassuntive senza trovare
differenze; non ha rieseguito gli addestramenti né i test. Abbiamo ricontrollato ogni
punto sui CSV prima di cambiare qualcosa. Che cosa ha osservato e che cosa abbiamo fatto:

| Punto | Osservazione | Che cosa abbiamo fatto | Stato |
|---|---|---|---|
| 1 | «Cambiare macchina sposta l'EER quanto cambiare seed, non di più» non regge: in tre celle su otto la macchina sposta di più | frase corretta in «dello stesso ordine di grandezza», con la tabella completa; corretta anche la frase sui 4,5 punti | fatto |
| 2 | Le differenze assolute nascondono il verso | colonne `mean_diff_3070_minus_mac`, `seeds_3070_lower` e `seeds_mac_lower` in `phase5-seed-spread.csv`; il verso è nella tabella sopra | fatto |
| 3 | La rete non addestrata non è identica: i punteggi differiscono fino a 4,6·10⁻⁶ | frasi corrette qui e in `phase5-cnn.md`; nuovo `phase5-seed-score-agreement.csv`; distinte la vicinanza dei punteggi e l'impronta delle maschere | fatto |
| 4 | Batch di valutazione 128 sul Mac, 32 sulla 3070, e la frase «non cambia i risultati» non era verificata | misurato sul Mac (`eval_batch`, sopra): nessun effetto su loss di selezione, EER e AUC; batch 32 su entrambe le macchine per i modelli nuovi | fatto sul Mac; *ridimensionato nel secondo giro*; sulla 3070 misurato il 2026-12-21, con 16 e 32 |
| 5 | `seed_runs` legge le metriche senza confrontarle con i punteggi; duplicati sovrascritti in silenzio; file mancanti saltati | `check_metrics` ricalcola EER e AUC dai punteggi e si ferma se differiscono; `seed_spread` si ferma se la griglia macchina × seed × modello è incompleta o ha duplicati; senza i file dei seed lo script si ferma, salvo `--skip-seeds`; tre test nuovi, accanto a quello già esistente sull'allineamento | fatto |
| 6 | Impronta di `features.npz`; seed nel file dell'ambiente; metadati dei run di riproduzione | seed registrato (`training_seed`) negli addestramenti futuri. I file dell'ambiente e i secondi dei run di riproduzione del seed 42 non sono stati conservati: dopo il confronto si sono rimessi i file pubblicati | fatto; impronta del contenuto uguale sulle due macchine, verificata il 2026-12-21 |
| 7 | 0,114 non è una stima scelta a posteriori: il seed 42 era fissato prima | frase corretta in `phase5-cnn.md`, *Che cosa cambia per la Fase 6* | fatto |

Nessun numero pubblicato cambia: `platform-comparison.csv` e `phase5-seeds.csv` si
rigenerano identici; `phase5-seed-spread.csv` ha tre colonne in più.

### Secondo giro (2026-12-21)

Il collega ha rivisto il commit `7892c87`
([commento](https://github.com/ismaeleBo/signature-verification-ml/pull/8#issuecomment-7921172467)).
Ha rigenerato dai file versionati `phase5-seeds.csv`, `phase5-seed-spread.csv`,
`phase5-seed-score-agreement.csv` e `platform-comparison.csv` senza discrepanze,
ricontrollato il margine minimo fra le due migliori loss di selezione (0,00047, Mac, seed
42) e le epoche dei riaddestramenti finali, e fatto girare gli 8 test della classe
`TestPlatforms`; non ha eseguito la suite PyTorch né gli addestramenti. Le correzioni del
primo giro le considera recepite. Tre osservazioni nuove, tutte verificate prima di
cambiare qualcosa:

| Punto | Osservazione | Che cosa abbiamo fatto | Stato |
|---|---|---|---|
| 1 | `eval_batch` carica la rete finale, che ha visto anche i 7 firmatari della selezione: non misura le reti della corsa A, che hanno scelto l'epoca | conclusione ridimensionata qui sopra, in `phase5-cnn.md`, `code-architecture.md` e nella mappa del repository; colonna rinominata `final_model_selection_loss_difference`; lo script controlla seed, BatchNorm e firmatari di selezione del checkpoint, usa la configurazione deterministica di `seed_everything` e verifica che il batch dei file pubblicati ridia le metriche pubblicate (sì, per i tre seed sul Mac); corretto l'aiuto di `--eval-batch`, che diceva «memory only» | fatto; la corsa A con i due batch non è ripetuta |
| 2 | `argsort(argsort(...))` dà ranghi distinti ai pari merito, quindi non è la correlazione di Spearman | `scipy.stats.spearmanr`, con ranghi medi; cella vuota se un vettore è costante; test con pari merito (0,5, dove il codice precedente dava 0,8). Nessuno dei 32 vettori di punteggi confrontati, storici e dei seed, ha pari merito, e i valori pubblicati non cambiano | fatto |
| 3 | «Una volta su quattro» vale solo con segni indipendenti, equiprobabili e senza pareggi | probabilità tolta; resta la descrizione tre su tre, con le ipotesi dette nella nota di correzione | fatto |

Rileggendo le frasi sul batch abbiamo trovato un'altra incoerenza: le istruzioni per la
3070 in `phase5-cnn.md` indicavano `--eval-batch 64`, mentre i file pubblicati della 3070
sono stati prodotti con 32, come registrano i file dell'ambiente. Corrette.

Nessun numero pubblicato cambia: `platform-comparison.csv`, `phase5-seeds.csv`,
`phase5-seed-spread.csv` e `phase5-seed-score-agreement.csv` si rigenerano identici;
`phase5-eval-batch.csv` ha gli stessi valori, con una colonna rinominata e due nuove.

### I due controlli rimasti sulla 3070 (2026-12-21)

Dopo l'unione della PR il collega ha eseguito sulla 3070 i due controlli lasciati aperti,
entrambi descritti sopra: l'impronta del contenuto di `features.npz` coincide con quella
del Mac, e il batch di valutazione, fra 16 e 32, sposta i punteggi solo per
arrotondamento e ridà le metriche pubblicate. Non resta niente di aperto da questa
revisione.

## Che cosa cambia per la Fase 6

- **La CNN va addestrata più volte, con seed diversi, e riportata con la sua
  dispersione.** Il bootstrap sui firmatari da solo sottostima l'incertezza di una rete
  neurale. Sulla 3070 un addestramento completo dura pochi minuti, quindi è fattibile.
  *Fatto su validation il 2026-12-18*: tre seed per macchina, sezione sopra.
- **Gli addestramenti della Fase 6 si fanno sulla 3070**, con il Mac come controllo.
- **Nessuna tabella mette insieme numeri di due macchine senza dirlo**, come già previsto.
- **Il batch di valutazione è lo stesso, 32, su entrambe le macchine** per i modelli
  nuovi, a cominciare dalla ResNet fine-tunata.
- **L'aggregazione della CNN va fissata prima del test.** Nella Fase 4 vince il massimo su
  validation (decisione 6 del contesto), e lo teniamo; questo confronto mostra che per la
  CNN la scelta pesa più che per la Random Forest.

## Limiti

- **Una sola rete per macchina.** Non sappiamo se la differenza fra Mac e 3070 sia più
  grande o più piccola di quella fra due seed sulla stessa macchina: per dirlo servono più
  seed per macchina. L'ipotesi più semplice è che cambiare macchina equivalga a cambiare
  seed, **da verificare**. *Superato il 2026-12-18*: con tre seed per macchina le due fonti
  risultano dello stesso ordine di grandezza (sezione sopra). Tre seed restano pochi per
  un test, e non escludono un effetto sistematico della macchina.
- **11 firmatari di validation**, intervalli larghi.
- **16 confronti fra le due reti addestrate**, uno al limite della significatività: nessuna
  correzione per confronti multipli.
- **Sulla 3070 la ripetibilità è verificata sul pilota**, non sull'addestramento completo,
  e i controlli del primo tentativo non sono stati eseguiti. *Il 2026-12-18 è verificata
  anche sull'addestramento completo della rete adottata*; i controlli del primo tentativo
  restano non eseguiti.
- **Sulla 3070 le convoluzioni potevano usare il TF32**, un formato a precisione ridotta che
  PyTorch permette per impostazione predefinita sulle GPU Ampere. L'abbiamo scoperto il
  2026-12-21 con i controlli della ResNet fine-tunata, dove spostava gli embedding fino a
  0,00694 ([`finetuned-resnet.md`](finetuned-resnet.md)). Se cuDNN lo abbia usato per la
  CNN, e quanto pesi nella differenza fra le due macchine, **non è misurato**: la rete non
  addestrata della CNN differisce fra le macchine solo di 10⁻⁶. È un candidato concreto
  per una parte della differenza, non una spiegazione.

## Riproduzione

Su ciascuna macchina, con gli stessi ingressi:

```bash
python -m src.experiments.siamese_cnn --checks
```

```bash
python -m src.experiments.siamese_cnn --checks --attempt 1
```

```bash
python -m src.experiments.siamese_cnn
```

```bash
python -m src.experiments.siamese_cnn --attempt 1
```

Sulla 3070 si aggiunge `--eval-batch 32`. I seed 1042 e 2042, su ciascuna macchina:

```bash
python -m src.experiments.siamese_cnn --seed 1042
```

```bash
python -m src.experiments.siamese_cnn --seed 2042
```

Poi, dove ci sono i file di entrambe:

```bash
conda run -n signature-verification python -m src.experiments.platform_comparison
```

Senza i file dei seed lo script si ferma; per il solo confronto delle due macchine con il
seed 42 si aggiunge `--skip-seeds`. Il batch di valutazione, sui modelli già addestrati
della macchina su cui si esegue:

```bash
conda run -n signature-verification python -m src.experiments.eval_batch
```

Sulla 3070 si aggiunge `--batches 16 32`. Lo script controlla i metadati di ciascun
checkpoint e che il batch registrato nel file dell'ambiente ridia le metriche pubblicate
(colonna `published_metrics_reproduced`).

L'impronta del contenuto delle feature, uguale se le feature sono le stesse anche quando il
file è stato scritto con i nomi in italiano:

```bash
conda run -n signature-verification python -c "import hashlib, numpy as np; from src.features.handcrafted import load_features; f = load_features(); h = hashlib.sha256(); [h.update(k.encode() + np.ascontiguousarray(f[k]).tobytes()) for k in sorted(f)]; print(h.hexdigest()[:16])"
```
