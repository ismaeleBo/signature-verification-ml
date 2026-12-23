# ResNet-18 fine-tunata

Stato al 2026-12-22: **tre addestramenti su tre sulla 3070** (seed 42, 1042 e 2042),
valutati su validation. Lo scarto della parità sulla 3070 veniva dal TF32, ora disattivato
per la ResNet: è la prima deviazione dal protocollo (sezione *Controlli sulla 3070*).
Manca il seed 42 di controllo sul Mac. La variante esplorativa in due fasi ha tre
addestramenti su tre sulla 3070 e non va meglio (sezione *Variante in due fasi*); la
*Conclusione sulla ResNet* chiude il capitolo. Le scelte sono quelle del
[protocollo](../docs/finetuned-resnet-protocol.md), approvato il 2026-12-21 prima di
scrivere il codice; ciò che cambia rispetto al protocollo va nella sua sezione
*Deviazioni*.

Codice: [`src/models/siamese.py`](../src/models/siamese.py) (`FinetunedResNet`,
`ResNetBranch`), [`src/training/siamese.py`](../src/training/siamese.py) (ottimizzatore
con due learning rate) e [`src/experiments/siamese_cnn.py`](../src/experiments/siamese_cnn.py)
con `--architecture finetuned-resnet`; il riepilogo sui seed è di
[`src/experiments/finetuned_resnet_seeds.py`](../src/experiments/finetuned_resnet_seeds.py).
Le scelte nel codice sono in
[`code-architecture.md`](../docs/code-architecture.md), sezione *Rete siamese*.

## La domanda

La CNN della Fase 5 impara da zero su 33 firmatari e su validation non batte i modelli
classici. La ResNet-18 parte dai pesi imparati su ImageNet e li adatta alle firme. Le due
domande del protocollo: il pre-addestramento aiuta, rispetto alla CNN da zero? Il
fine-tuning aiuta, rispetto alla stessa ResNet usata senza addestramento?

## Come entra la ResNet nel codice

La ResNet usa lo script, le coppie, l'augmentation, la scelta dell'epoca e la valutazione
della CNN. Cambiano solo il ramo e l'ottimizzatore:

- il ramo riceve la maschera binaria centrata 192×384, la ripete su 3 canali e la
  normalizza come le immagini di ImageNet; la media globale sostituisce `avgpool`, `fc` è
  tolto, l'embedding ha 512 valori;
- la testa ha la forma di quella della CNN, larga 512;
- `conv1`, `bn1` e `layer1` sono congelati: niente gradiente, BatchNorm sempre in
  modalità di valutazione;
- Adam con 1·10⁻⁴ sugli strati pre-addestrati che si addestrano e 1·10⁻³ sulla testa.

I test in [`tests/test_siamese.py`](../tests/test_siamese.py), classe
`TestFinetunedResNet`, controllano i conteggi dei parametri del protocollo (157.504
congelati, 11.019.008 addestrati nel ramo, 263.169 nella testa), la simmetria, che gli
strati congelati non cambino addestrando, i due gruppi dell'ottimizzatore e il
checkpoint. Girano con pesi casuali, senza scaricare quelli di ImageNet.

## Verifica che la CNN non sia cambiata

Per far entrare la ResNet, la classe della coppia è diventata comune (`PairNet`) e
l'ottimizzatore si costruisce in `TrainingSetup`. È un refactoring per la CNN: deve dare
gli stessi file.

Riaddestrata la CNN con il seed 42 sul Mac il 2026-12-21, con il codice nuovo (14,4
minuti): il checkpoint e la figura delle curve sono identici byte per byte a quelli
pubblicati; validation, bootstrap, punteggi, canali spenti e curve, tranne i secondi,
sono identici. Cambiano solo i secondi e il file dell'ambiente, rimessi com'erano.

## Controlli sul Mac

Eseguiti il 2026-12-21, in [`finetuned-resnet-checks.csv`](finetuned-resnet-checks.csv) e
[`finetuned-resnet-environment.csv`](finetuned-resnet-environment.csv):

- **parametri**: 11.439.681, di cui 11.282.177 addestrabili, come nel protocollo;
- **pilota**: le due esecuzioni con lo stesso seed danno la stessa loss alla quinta cifra
  (0,59954 e 0,24351), 8,03 secondi per epoca da 1.000 coppie (8,55 in una prima
  esecuzione, prima del commit: i secondi variano da un'esecuzione all'altra). La CNN ne
  impiegava 8,0 ([`phase5-checks.csv`](phase5-checks.csv)): la ResNet riduce presto la
  risoluzione, quindi a parità di immagine costa circa quanto la CNN;
- **overfitting di un batch fisso**: loss a zero già al passo 50, accuratezza 1,0. Con i
  pesi pre-addestrati 32 coppie si memorizzano in fretta: il controllo dice che il
  gradiente arriva, non che la rete generalizzi;
- **simmetria**: differenza zero scambiando le due firme;
- **parità con la ResNet congelata**: esatta. EER e AUC coincidono con le righe
  `resnet bin_native` di [`frozen-resnet.csv`](frozen-resnet.csv), e gli embedding delle
  2.640 immagini coincidono bit per bit con quelli salvati in `resnet.npz`. Ingresso e
  pesi sono quelli della ResNet congelata.

**Costo stimato**, non misurato: un'epoca da 8.000 coppie dovrebbe durare poco più di un
minuto, come per la CNN (70 secondi in media sul Mac, [`phase5-curves.csv`](phase5-curves.csv)).
Un'ora basta per una cinquantina di epoche fra le due corse; il massimo previsto dal
protocollo è 30 più 30, la CNN ne ha usate 12. Se l'arresto anticipato si comporta come
per la CNN, il seed 42 sul Mac sta sotto l'ora e si fa come controllo, come dice il
protocollo.

## Controlli sulla 3070

Eseguiti dal collega il 2026-12-21. I numeri di questa prima esecuzione, con il TF32
permesso, vengono dal suo output; il file
[`finetuned-resnet-cuda-checks.csv`](finetuned-resnet-cuda-checks.csv) è quello
dell'esecuzione con il TF32 disattivato, più sotto, che ripete anche la misura con il TF32
permesso.

- **pilota**: stessa loss nelle due esecuzioni (0,59672 e 0,23149), circa 3 secondi per
  epoca da 1.000 coppie. Nessun errore di memoria e nessuna operazione senza versione
  deterministica: la ResNet entra negli 8 GB e si ripete dal seed. La loss è diversa da
  quella del Mac, come per la CNN: le due macchine non fanno gli stessi conti;
- **overfitting**, **simmetria**: come sul Mac;
- **parità con la ResNet congelata**: la differenza massima di EER o AUC è **0,0009**,
  nove unità nell'ultima cifra pubblicata. Il protocollo si aspettava solo arrotondamento,
  come per la rete non addestrata della CNN, e sul Mac la parità è esatta. Quindi
  ingresso e pesi sono giusti, e lo scarto nasce da come la 3070 calcola.

**L'ipotesi: il TF32.** Sulle GPU Ampere, come la 3070, PyTorch lascia che cuDNN faccia le
convoluzioni in TF32, un formato con la mantissa ridotta a 10 bit, più veloce del float32;
`torch.backends.cudnn.allow_tf32` vale `True` anche nella versione che usiamo. La ResNet ha
molte convoluzioni con 64–512 canali, dove TF32 conviene. Per la CNN l'impostazione era la
stessa, ma con pochi canali in ingresso cuDNN potrebbe non averlo usato: la rete non
addestrata della CNN differiva fra le macchine solo di 10⁻⁶. **Da verificare**: i
controlli, su CUDA, misurano ora la stessa parità con il TF32 disattivato, e quanto il
TF32 sposta gli embedding.

**Verificato il 2026-12-21**, con i controlli rieseguiti dal collega (stesso output per i
punti 1–4; il punto 5 è nuovo):

| Convoluzioni cuDNN | Differenza massima di EER o AUC da `frozen-resnet.csv` |
|---|---|
| TF32 permesso, l'impostazione predefinita | 0,0009 |
| TF32 disattivato | 0,0 |

Fra le due impostazioni gli embedding delle immagini di validation cambiano al più di
0,00694, su valori che arrivano a circa 7,8 (sul Mac, nella cache `resnet.npz`): un errore
relativo dell'ordine di 10⁻³, quanto ci si aspetta da una mantissa di 10 bit. Il TF32
spiega tutto lo scarto.

**Che cosa abbiamo deciso.** Il protocollo fissava il float32 senza precisione ridotta,
quindi la ResNet si esegue con il TF32 disattivato, nelle convoluzioni e nei prodotti fra
matrici, su tutte le macchine e per tutti i seed (`configure_precision`). È dichiarato nel
protocollo, sezione *Deviazioni*. La CNN resta com'è.

**I controlli con il TF32 disattivato**, rieseguiti dal collega il 2026-12-21 dal commit
`1cdaf62`, passano tutti ([`finetuned-resnet-cuda-checks.csv`](finetuned-resnet-cuda-checks.csv),
[`finetuned-resnet-cuda-environment.csv`](finetuned-resnet-cuda-environment.csv)): pilota ripetibile (0,59742 e 0,237 in entrambe le esecuzioni), overfitting e
simmetria come prima, **parità esatta** al punto 4. Il pilota impiega circa 3 secondi per
epoca da 1.000 coppie (3,1; 3,1; 2,9; 2,8), quanto con il TF32 permesso (3,3; 3,1; 3,1;
3,1 nell'esecuzione precedente): sulla 3070 il TF32 non faceva risparmiare tempo. Non è
una misura controllata, sono due esecuzioni diverse, ma il costo temuto non c'è. La loss
del pilota cambia rispetto a prima (0,59672 con il TF32): cambiare la precisione cambia
i conti, come ci si aspetta.

**Discusso prima di addestrare**: tenere il TF32 acceso avrebbe lasciato la ResNet alle
stesse impostazioni della CNN sulla 3070, e un errore relativo di 10⁻³ non cambia
l'accuratezza. Lo teniamo spento perché il protocollo fissava il float32, perché così la
parità resta esatta senza scegliere una tolleranza a posteriori, e perché non costa
tempo. La differenza di impostazioni con la CNN è molto più piccola della variabilità fra
seed, ed è scritta fra i limiti.

**Che cosa vuol dire per la CNN, da verificare.** I file pubblicati della CNN sulla 3070
sono stati prodotti con il TF32 permesso. Se cuDNN lo abbia usato, e quanto pesi nella
differenza fra le due macchine, non lo sappiamo: la rete non addestrata della CNN
differiva fra le macchine solo di 10⁻⁶, molto meno degli embedding della ResNet. Lo
annotiamo fra i limiti del confronto fra piattaforme.

## Tre addestramenti sulla 3070

Eseguiti dal collega con il TF32 disattivato: il seed 42 il 2026-12-21 dal commit
`1cdaf62`, i seed 1042 e 2042 il 2026-12-22 dal commit `6a373d4`. Fra i due commit
cambiano solo la figura delle curve e l'opzione `--redraw-curves`, non l'addestramento.
Durata, dall'output del collega: 4,0 minuti per il seed 42, 5,8 per il 1042, 3,8 per il
2042.

File di ciascun seed, con il prefisso `finetuned-resnet-cuda-` più `seed1042-` o
`seed2042-`: curve, validation, bootstrap, punteggi per decisione e ambiente in
`results/`, la figura delle curve in `media/`. Il riepilogo sui tre seed lo scrive
[`src/experiments/finetuned_resnet_seeds.py`](../src/experiments/finetuned_resnet_seeds.py):

- [`finetuned-resnet-seeds.csv`](finetuned-resnet-seeds.csv): una riga per seed, modello e
  aggregazione;
- [`finetuned-resnet-seed-spread.csv`](finetuned-resnet-seed-spread.csv): media, deviazione
  standard, minimo e massimo sui seed, e in quanti seed la rete fine-tunata sta sotto,
  alla pari o sopra il coseno;
- [`finetuned-resnet-seed-bootstrap.csv`](finetuned-resnet-seed-bootstrap.csv): in quanti
  seed ciascun esito del bootstrap.

**Controllato prima di leggere i numeri**, per i tre seed:

- i file dell'ambiente registrano commit senza modifiche locali, TF32 disattivato, batch di
  valutazione 32, il seed giusto e le stesse impronte per maschere, feature e pesi di
  ImageNet;
- lo script di riepilogo ricalcola le metriche di validation dai punteggi e le trova uguali
  ai file, verifica che le 737 decisioni siano quelle della CNN e che l'addestramento
  finale sia durato le epoche scelte;
- la rete prima del fine-tuning dà gli stessi numeri nei tre seed, come deve, perché non
  dipende dal seed; sono le righe `resnet bin_native` di `frozen-resnet.csv`.

La figura del seed 42 è stata ridisegnata dal CSV con `--redraw-curves`: quella prodotta
sulla 3070 lasciava vuoto il pannello dell'addestramento finale, durato un'epoca sola.

### La scelta dell'epoca

Sui firmatari di training, senza validation:

| Seed | Epoche della corsa di scelta | Epoca scelta | Loss di selezione all'epoca scelta | Loss di selezione massima | AUC di selezione | Loss di training all'ultima epoca |
|---|---|---|---|---|---|---|
| 42 | 7 | 1 | 0,635 | 0,949 | 0,82–0,86 | 0,024 |
| 1042 | 9 | 3 | 0,714 | 1,256 | 0,79–0,87 | 0,015 |
| 2042 | 7 | 1 | 0,716 | 1,442 | 0,80–0,84 | 0,014 |

- **Osservato: in tutti e tre i seed la rete impara a memoria i firmatari di training.** La
  loss di training scende da circa 0,24 dopo la prima epoca a 0,014–0,024. La loss sui 7
  firmatari tenuti fuori ha il minimo nelle prime tre epoche, alla prima in due seed su
  tre, e poi sale fino a 0,95–1,44. La CNN, sulla stessa macchina, sceglieva 2, 2 e 5
  epoche ([`phase5-seeds.csv`](phase5-seeds.csv)).
- **Osservato: anche all'epoca scelta la loss sui firmatari tenuti fuori è quella di chi
  tira a caso.** Una previsione costante di 0,5 dà ln 2 ≈ 0,693; la ResNet sta fra 0,635 e
  0,716, e in due seed la supera, mentre l'AUC sugli stessi firmatari è fra 0,82 e 0,86.
  Per la CNN del seed 42 sulla stessa macchina la loss di selezione stava fra 0,48 e 0,54,
  con un'AUC fra 0,86 e 0,88 ([`phase5-cuda-curves.csv`](phase5-cuda-curves.csv)). **Ipotesi**: la ResNet ordina le coppie meglio del caso, ma dà probabilità vicine
  a 0 o a 1 anche quando sbaglia; la loss punisce entrambe le cose, l'EER solo l'ordine.

### Su validation

EER, media ± deviazione standard sui tre seed, sulla 3070:

| Modello | Aggregazione | Combinata | Pulita | Abili | Densità appaiata |
|---|---|---|---|---|---|
| ResNet fine-tunata | media | 0,173 ± 0,019 | 0,101 ± 0,016 | 0,232 ± 0,043 | 0,179 ± 0,014 |
| ResNet fine-tunata | massimo | 0,213 ± 0,032 | 0,119 ± 0,025 | 0,282 ± 0,044 | 0,233 ± 0,062 |
| la stessa ResNet prima del fine-tuning, coseno | media | 0,119 | 0,015 | 0,192 | 0,142 |
| la stessa ResNet prima del fine-tuning, coseno | massimo | 0,130 | 0,011 | 0,197 | 0,150 |
| CNN da zero | media | 0,121 ± 0,016 | 0,058 ± 0,013 | 0,177 ± 0,018 | 0,175 ± 0,023 |
| CNN da zero | massimo | 0,116 ± 0,012 | 0,046 ± 0,008 | 0,168 ± 0,009 | 0,160 ± 0,010 |

Le righe della CNN vengono da [`phase5-seed-spread.csv`](phase5-seed-spread.csv), colonne
`mean_3070` e `sd_3070`. Per riferimento, con il massimo: coseno di HOG 0,109 in combinata
e 0,023 nella pulita, Random Forest senza pressione 0,109 e 0,015
([`phase4-validation.csv`](phase4-validation.csv)).

Seed per seed, la ResNet fine-tunata (AUC della condizione combinata nell'ultima colonna):

| Seed | Aggregazione | Epoca scelta | Combinata | Pulita | Abili | Densità appaiata | AUC |
|---|---|---|---|---|---|---|---|
| 42 | media | 1 | 0,172 | 0,110 | 0,226 | 0,187 | 0,895 |
| 42 | massimo | 1 | 0,229 | 0,148 | 0,273 | 0,260 | 0,865 |
| 1042 | media | 3 | 0,153 | 0,082 | 0,192 | 0,162 | 0,916 |
| 1042 | massimo | 3 | 0,177 | 0,100 | 0,243 | 0,162 | 0,901 |
| 2042 | media | 1 | 0,192 | 0,110 | 0,277 | 0,187 | 0,879 |
| 2042 | massimo | 1 | 0,235 | 0,110 | 0,330 | 0,277 | 0,846 |

- **Osservato: il fine-tuning peggiora la rete pre-addestrata in tutti e tre i seed.** Su 24
  confronti (tre seed, quattro condizioni, due aggregazioni) la ResNet fine-tunata ha
  l'EER più alto della stessa rete con il coseno in 23; nell'ultimo, abili con la media
  nel seed 1042, è alla pari (0,192). Con il massimo, in media sui tre seed, la combinata
  passa da 0,130 a 0,213 e la pulita da 0,011 a 0,119.
- **Osservato: in media è peggiore anche della CNN da zero**, in tutte le condizioni e con
  entrambe le aggregazioni; con la media, nella densità appaiata, di poco (0,179 contro
  0,175). Fra ResNet e CNN non c'è un bootstrap: è un confronto descrittivo.
- **Osservato: è instabile.** La deviazione standard fra seed va da 0,014 a 0,062, contro
  0,008–0,023 della CNN sulla stessa macchina. Con il massimo, l'EER nelle abili va da
  0,243 a 0,330 cambiando solo il seed.
- **Bootstrap appaiato sui firmatari**, in quanti seed su tre la ResNet fine-tunata è
  affermabilmente peggiore; negli altri l'intervallo include lo zero, e in nessun seed è
  migliore ([`finetuned-resnet-seed-bootstrap.csv`](finetuned-resnet-seed-bootstrap.csv)):

| Condizione | contro la RF, media | contro HOG, media | contro la RF, massimo | contro HOG, massimo |
|---|---|---|---|---|
| Combinata | 3 | 2 | 3 | 3 |
| Pulita | 3 | 3 | 3 | 3 |
| Abili | 2 | 1 | 3 | 2 |
| Densità appaiata | 1 | 0 | 2 | 2 |

### Che cosa risponde il protocollo, su validation

1. **Il fine-tuning aiuta, rispetto alla stessa ResNet usata senza addestramento?** No: con
   questa configurazione la peggiora, in tutti e tre i seed. È il caso che il protocollo
   prevedeva («il fine-tuning può anche peggiorare le cose»): un risultato da riportare,
   non un motivo per cambiare la v1.
2. **Il pre-addestramento aiuta, rispetto alla CNN da zero?** La ResNet fine-tunata no: è
   peggiore della CNN. La ResNet usata senza addestramento, con il coseno, sta vicino
   alla CNN: con il massimo 0,130 contro 0,116 in combinata, meglio nella pulita (0,011
   contro 0,046), peggio nelle abili (0,197 contro 0,168). Anche questo è descrittivo,
   senza bootstrap fra le due.

Sono risposte su validation; il test si apre in Fase 6.

**Ipotesi, non verificate**, per il peggioramento:

1. *troppi parametri per pochi firmatari*: 11 milioni di parametri addestrabili
   memorizzano le coppie di 26 firmatari in poche epoche, come mostrano le curve;
2. *la testa casuale deforma le feature*: nella prima epoca i gradienti passano da una
   testa appena inizializzata e modificano gli strati pre-addestrati prima che la testa
   sia utile. È un effetto descritto in letteratura per i dati diversi da quelli di
   addestramento (Kumar et al., *Fine-Tuning can Distort Pretrained Features and
   Underperform Out-of-Distribution*, ICLR 2022), e qui i firmatari di validation sono
   persone nuove; il rimedio proposto lì è addestrare prima la sola testa;
3. *il learning rate degli strati pre-addestrati è troppo alto*: con Adam a 1·10⁻⁴ i pesi
   di ImageNet potrebbero spostarsi troppo già nella prima epoca, che in due seed su tre
   è la migliore;
4. *un'epoca è un'unità troppo grossa*: 8.000 coppie; il punto migliore potrebbe stare
   dentro la prima epoca, e la procedura non lo vede.

Tutte e quattro prevedono curve come quelle osservate, e la v1 da sola non le separa.
Nessuna si verifica senza cambiare la configurazione: la v1 resta com'è, e un cambio va in
una variante esplorativa, con un protocollo suo scritto prima di addestrarla. La variante
scelta il 2026-12-22, [in due fasi](../docs/two-stage-resnet-protocol.md), mette alla prova
le ipotesi 2 e 3 insieme: prima la sola testa sulla ResNet ferma, poi il fine-tuning con
learning rate dieci volte più bassi. Non le separa: se va meglio, non sappiamo quale delle
due cautele abbia aiutato.

## Variante in due fasi (esplorativa)

Protocollo: [`two-stage-resnet-protocol.md`](../docs/two-stage-resnet-protocol.md),
approvato il 2026-12-22 prima di scrivere il codice. Codice: `--architecture
two-stage-resnet` in [`src/experiments/siamese_cnn.py`](../src/experiments/siamese_cnn.py);
le scelte nel codice sono in [`code-architecture.md`](../docs/code-architecture.md),
sezione *Rete siamese*. Stato al 2026-12-22: **tre addestramenti su tre sulla 3070**,
valutati su validation; mancano i controlli e il seed 42 di controllo sul Mac.

**Verifiche fatte sul Mac il 2026-12-22, prima della 3070:**

- **test**: 46 in [`tests/test_siamese.py`](../tests/test_siamese.py); quelli della
  variante sono nella classe `TestTwoStageResNet`:
  - nella prima fase si addestra la sola testa (263.169 parametri, a 1·10⁻³), e tutte
    le BatchNorm del ramo restano in modalità di valutazione;
  - nella seconda fase i gruppi sono 11.019.008 parametri a 1·10⁻⁵ e 263.169 a 1·10⁻⁴;
  - tre passi della prima fase lasciano identico il ramo, statistiche delle BatchNorm
    comprese, e cambiano la testa;
  - la seconda fase sceglie zero epoche se non batte la loss della prima, anche a pari
    loss;
- **la CNN e la v1 non sono cambiate**: rieseguiti i loro `--checks` sul Mac, i file
  coincidono con quelli pubblicati (pilota, overfitting, simmetria e parità), tranne i
  secondi del pilota e il file dell'ambiente, rimessi com'erano;
- **una corsa intera della variante in miniatura**: epoche da 300 coppie, al massimo due
  per fase, pazienza 1, con uno script temporaneo e le uscite fuori dal repository.
  Scelta delle epoche, addestramento finale con entrambe le fasi, valutazione dei tre
  modelli, bootstrap, checkpoint e figura arrivano in fondo senza errori. È un controllo
  del codice: i suoi numeri non dicono niente sul modello e non si riportano.

**I controlli della variante sul Mac sono rinviati.** Si va direttamente sulla 3070, che
esegue gli stessi controlli prima di addestrare. Il protocollo chiede i controlli e il
seed 42 di controllo sul Mac, non che vengano prima: si fanno dopo, come per la v1.

### Controlli sulla 3070

Eseguiti dal collega il 2026-12-22 dal commit `443ead7`
([`two-stage-resnet-cuda-checks.csv`](two-stage-resnet-cuda-checks.csv),
[`two-stage-resnet-cuda-environment.csv`](two-stage-resnet-cuda-environment.csv)); passano
tutti:

- **pilota**: le due esecuzioni danno la stessa loss (0,67855 nella prima fase, 0,67565
  nella seconda); un'epoca da 1.000 coppie dura 1,6–1,7 secondi nella prima fase e 2,9
  nella seconda, quanto un'epoca della v1. La prima fase costa circa la metà, come il
  protocollo si aspettava;
- **overfitting**, **simmetria**, **parità** con la ResNet congelata e **TF32**: gli stessi
  valori della v1, come deve, perché la rete di partenza è la stessa;
- **la prima fase non tocca il ramo**: dopo un'epoca, nessuno dei 120 tensori del ramo
  (pesi e statistiche delle BatchNorm) è cambiato, gli embedding delle immagini di
  validation coincidono, la testa è cambiata.

### Tre addestramenti sulla 3070

Eseguiti dal collega il 2026-12-22 dal commit `443ead7`, con il TF32 disattivato. Durata,
dall'output del collega: 6,0 minuti per il seed 42, 14,0 per il 1042, 13,1 per il 2042. Un'
epoca della sola testa dura circa 17,5 secondi, una di fine-tuning circa 28; la differenza
fra i seed viene dal numero di epoche, che l'arresto anticipato fa durare di più.

File di ciascun seed, con il prefisso `two-stage-resnet-cuda-` più `seed1042-` o
`seed2042-`: curve, validation (modello finale, sola testa, ResNet prima
dell'addestramento), bootstrap, punteggi per decisione e ambiente in `results/`, la figura
delle curve in `media/`. Il riepilogo sui tre seed è di
[`finetuned_resnet_seeds.py`](../src/experiments/finetuned_resnet_seeds.py) con
`--architecture two-stage-resnet`:
[`two-stage-resnet-seeds.csv`](two-stage-resnet-seeds.csv),
[`two-stage-resnet-seed-spread.csv`](two-stage-resnet-seed-spread.csv) e
[`two-stage-resnet-seed-bootstrap.csv`](two-stage-resnet-seed-bootstrap.csv).

**Controllato prima di leggere i numeri**, per i tre seed: commit senza modifiche locali,
TF32 disattivato, batch di valutazione 32, il seed giusto e le stesse impronte di
maschere, feature e pesi di ImageNet; le metriche di validation ricalcolate dai punteggi
coincidono con i file; le 737 decisioni sono quelle della CNN; le due fasi
dell'addestramento finale durano esattamente le epoche scelte. Con zero epoche di
fine-tuning le righe del modello finale e della sola testa coincidono, come devono; il
coseno dà gli stessi numeri della v1.

#### La scelta delle epoche

Sui firmatari di training, senza validation:

| Seed | Epoche della prima fase, corse / scelte | Loss di selezione all'epoca scelta | Epoche della seconda fase, corse / scelte | Loss di selezione più bassa della seconda fase | Loss di training: fine della prima fase → prima epoca della seconda |
|---|---|---|---|---|---|
| 42 | 8 / 2 | 0,573 | 6 / **0** | 0,582 | 0,423 → 0,767 |
| 1042 | 15 / 9 | 0,552 | 10 / **4** | 0,522 | 0,323 → 0,758 |
| 2042 | 20 / 14 | 0,536 | 6 / **0** | 0,551 | 0,278 → 0,766 |

- **Osservato: la sola testa impara piano e non memorizza.** All'epoca scelta la loss di
  training è fra 0,28 e 0,42; nella v1, a fine corsa, era fra 0,014 e 0,024.
- **Osservato: il fine-tuning viene scelto in un seed su tre.** Nei seed 42 e 2042 non
  batte mai la loss della prima fase, e la procedura sceglie zero epoche, come il
  protocollo prevedeva.
- **Osservato: alla prima epoca di fine-tuning la loss di training salta**, in tutti e tre
  i seed, da 0,28–0,42 a 0,76–0,77: sopra ln 2 ≈ 0,693, cioè peggio di una previsione
  costante. Succede anche nell'addestramento finale del seed 1042 (da 0,364 a 0,777). La
  seconda fase usa learning rate dieci volte più bassi di quelli della v1, quindi in
  un'epoca i pesi si spostano poco. **Ipotesi**: sono le BatchNorm di `layer2`–`layer4`.
  Nella prima fase sono in modalità di valutazione e usano le statistiche di ImageNet;
  nella seconda passano alle statistiche dei batch di maschere, e la testa riceve feature
  diverse da quelle su cui ha imparato. Il protocollo le lascia così, come nella v1; si
  verificherebbe senza addestrare, calcolando la loss di training del modello della prima
  fase con le BatchNorm nei due modi. Non è stato fatto.
- **Osservato: con 7 firmatari la loss di selezione è rumorosa.** Nella prima fase, dove
  il ramo non cambia, da un'epoca alla successiva si sposta fino a 0,024, 0,077 e 0,069
  nei tre seed (mediana 0,008, 0,021 e 0,019). Nel seed 1042 il fine-tuning ha battuto la
  prima fase di 0,030 (0,552 contro 0,522), meno degli spostamenti più grandi visti con il
  ramo fermo. **Ipotesi**: quella scelta sta dentro il rumore della procedura.
- **Osservato, come nella v1: loss e AUC di selezione non vanno d'accordo.** Durante il
  fine-tuning l'AUC sui 7 firmatari arriva a 0,85, 0,89 e 0,86, sopra il massimo della
  prima fase (0,82, 0,84 e 0,84), mentre la loss non migliora. Il criterio fissato è la
  loss, e resta quello.

#### Su validation

EER, media ± deviazione standard sui tre seed, sulla 3070:

| Modello | Aggregazione | Combinata | Pulita | Abili | Densità appaiata |
|---|---|---|---|---|---|
| variante, finale | media | 0,176 ± 0,048 | 0,072 ± 0,060 | 0,243 ± 0,046 | 0,226 ± 0,049 |
| variante, sola testa | media | 0,145 ± 0,032 | 0,035 ± 0,016 | 0,216 ± 0,040 | 0,199 ± 0,023 |
| v1 | media | 0,173 ± 0,019 | 0,101 ± 0,016 | 0,232 ± 0,043 | 0,179 ± 0,014 |
| ResNet ferma, coseno | media | 0,119 | 0,015 | 0,192 | 0,142 |
| CNN da zero | media | 0,121 ± 0,016 | 0,058 ± 0,013 | 0,177 ± 0,018 | 0,175 ± 0,023 |
| variante, finale | massimo | 0,199 ± 0,048 | 0,104 ± 0,055 | 0,266 ± 0,046 | 0,249 ± 0,051 |
| variante, sola testa | massimo | 0,167 ± 0,025 | 0,066 ± 0,015 | 0,239 ± 0,033 | 0,220 ± 0,019 |
| v1 | massimo | 0,213 ± 0,032 | 0,119 ± 0,025 | 0,282 ± 0,044 | 0,233 ± 0,062 |
| ResNet ferma, coseno | massimo | 0,130 | 0,011 | 0,197 | 0,150 |
| CNN da zero | massimo | 0,116 ± 0,012 | 0,046 ± 0,008 | 0,168 ± 0,009 | 0,160 ± 0,010 |

Le righe della v1 vengono da [`finetuned-resnet-seed-spread.csv`](finetuned-resnet-seed-spread.csv),
quelle della CNN da [`phase5-seed-spread.csv`](phase5-seed-spread.csv) (colonne
`mean_3070` e `sd_3070`).

Seed per seed, con il massimo (AUC della condizione combinata nell'ultima colonna):

| Seed | Epoche, testa + fine-tuning | Modello | Combinata | Pulita | Abili | Densità appaiata | AUC |
|---|---|---|---|---|---|---|---|
| 42 | 2 + 0 | finale = sola testa | 0,196 | 0,082 | 0,277 | 0,240 | 0,884 |
| 1042 | 9 + 4 | finale | 0,248 | 0,167 | 0,306 | 0,305 | 0,844 |
| 1042 | 9 + 4 | sola testa | 0,152 | 0,053 | 0,224 | 0,215 | 0,926 |
| 2042 | 14 + 0 | finale = sola testa | 0,152 | 0,063 | 0,216 | 0,203 | 0,928 |

Bootstrap appaiato sui firmatari, modello finale: in quanti seed su tre è affermabilmente
peggiore; negli altri l'intervallo include lo zero, e in nessun seed è migliore
([`two-stage-resnet-seed-bootstrap.csv`](two-stage-resnet-seed-bootstrap.csv)):

| Condizione | contro la RF, media | contro HOG, media | contro la RF, massimo | contro HOG, massimo |
|---|---|---|---|---|
| Combinata | 3 | 2 | 3 | 2 |
| Pulita | 2 | 2 | 3 | 2 |
| Abili | 3 | 2 | 3 | 2 |
| Densità appaiata | 2 | 2 | 3 | 2 |

#### Che cosa risponde il protocollo della variante, su validation

1. **Un fine-tuning più delicato evita il peggioramento? No.** Rispetto alla v1, seed per
   seed, la variante ha l'EER più basso in 12 confronti su 24 (tre seed, quattro
   condizioni, due aggregazioni): in tutti gli 8 del seed 2042, in 4 del seed 42, in
   nessuno del seed 1042. In media con il massimo sta un po' sotto (0,199 contro 0,213 in
   combinata), con la media è alla pari (0,176 contro 0,173). Ma la variante va meglio
   proprio dove **non** ha fatto fine-tuning; nell'unico seed in cui l'ha fatto è peggiore
   della v1 in tutti gli 8 confronti.
2. **Una testa imparata sopra la ResNet ferma aiuta, rispetto al coseno? No.** In 23
   confronti su 24 la sola testa ha l'EER più alto del coseno sulle stesse feature;
   nell'ultimo, abili con la media nel seed 2042, è più bassa di due millesimi (0,190
   contro 0,192). Con il massimo, in media: 0,167 contro 0,130 in combinata, 0,066 contro
   0,011 nella pulita.
3. **Il fine-tuning, fatto così, aiuta rispetto alla sola testa? No.** È stato scelto in un
   seed solo, e lì ha peggiorato tutti gli 8 confronti: con il massimo la combinata passa
   da 0,152 a 0,248.

Sono risposte su validation, su tre seed di una macchina sola; tra la variante e la v1, e
fra la sola testa e il coseno, non c'è un bootstrap: sono confronti descrittivi.

### Conclusione sulla ResNet

Con 33 firmatari di training, il modo migliore di usare la ResNet pre-addestrata, fra
quelli provati, è **non addestrarla**: il coseno fra i suoi embedding. Ogni parte imparata
peggiora su firmatari nuovi: adattare la rete (v1), anche con learning rate dieci volte
più bassi (variante), e anche solo imparare la testa sopra la rete ferma. È la stessa
direzione della CNN da zero, che con le stesse maschere arriva alla pari con i modelli
classici che usano solo la forma ma non li supera
([`phase4-svm.md`](phase4-svm.md), sezione sulla Random Forest senza pressione).

**Ipotesi, non verificate:**

- *pochi firmatari*: con 33 mani diverse, tutto ciò che si impara si adatta a quelle mani;
  una somiglianza fissa non ha niente da adattare;
- *le BatchNorm* spiegano il salto all'inizio del fine-tuning, e forse una parte del danno
  della v1;
- *la scelta delle epoche su 7 firmatari è rumorosa*, e può scegliere un fine-tuning che
  non aiuta.

Come da protocollo, dopo questa variante non se ne provano altre. Restano da fare, sul
Mac, i controlli della variante e il seed 42 di controllo, della variante e della v1.

### Istruzioni per la 3070, variante

Eseguite: i controlli e i tre addestramenti il 2026-12-22.

1. Scaricare il ramo `resnet-fine-tunata` (`git pull`).
2. Eseguire i controlli:

```bash
conda run -n signature-verification python -m src.experiments.siamese_cnn --architecture two-stage-resnet --checks
```

   In `results/two-stage-resnet-cuda-checks.csv` deve venire:
   - pilota: "max loss difference" **0**. Ogni esecuzione del pilota ha due righe,
     un'epoca della prima fase e una della seconda;
   - parità con `frozen-resnet.csv`, con il TF32 disattivato: **0,0**, come per la v1;
   - prima fase: "branch tensors changed" **0**, "max branch difference" **0**, "max
     validation embedding difference" **0**, "head changed" **True**.

   Se uno di questi non torna, ci si ferma e si riporta l'output così com'è.
3. Se i controlli tornano, i tre addestramenti, uno dopo l'altro:

```bash
conda run -n signature-verification python -m src.experiments.siamese_cnn --architecture two-stage-resnet
```

```bash
conda run -n signature-verification python -m src.experiments.siamese_cnn --architecture two-stage-resnet --seed 1042
```

```bash
conda run -n signature-verification python -m src.experiments.siamese_cnn --architecture two-stage-resnet --seed 2042
```

4. Committare sul ramo `results/two-stage-resnet-cuda-*.csv` e
   `media/two-stage-resnet-cuda-*.png`. I checkpoint restano fuori da git.

## Istruzioni per la 3070

Eseguite: i controlli il 2026-12-21, i tre addestramenti il 2026-12-21 e il 2026-12-22.

**Prima i controlli, gli addestramenti dopo.** Sul Mac la parità è passata. Sulla 3070 i
controlli vanno ripetuti con il TF32 disattivato, cioè con il codice del commit che lo
disattiva; poi partono gli addestramenti.

1. Scaricare il ramo `resnet-fine-tunata`.
2. Eseguire i controlli:

```bash
conda run -n signature-verification python -m src.experiments.siamese_cnn --architecture finetuned-resnet --checks
```

   Al primo avvio torchvision scarica i pesi di ImageNet (`resnet18-f37072fd.pth`, 47 MB,
   da download.pytorch.org). Nel file dell'ambiente la riga `sha256_resnet_weights` deve
   valere `f37072fd47e89c5e`, come sul Mac. La riga del pilota "max loss difference" deve
   essere **0**. Un errore di memoria, o uno che nomina un'operazione che "does not have a
   deterministic implementation", va riportato così com'è. La parità con
   `frozen-resnet.csv` sulla 3070 si riporta e basta: quegli embedding sono stati estratti
   sul Mac. Su CUDA i controlli aggiungono un punto 5: la stessa parità con il TF32
   permesso e disattivato, e quanto il TF32 sposta gli embedding. Con il TF32 disattivato
   (dal 2026-12-21) nel file dell'ambiente `cudnn_allow_tf32` e `matmul_allow_tf32` valgono
   `False`, e la parità del punto 4 deve valere **0,0**.
3. Se pilota e parità valgono 0, si fanno i tre addestramenti, uno dopo l'altro:

```bash
conda run -n signature-verification python -m src.experiments.siamese_cnn --architecture finetuned-resnet
```

```bash
conda run -n signature-verification python -m src.experiments.siamese_cnn --architecture finetuned-resnet --seed 1042
```

```bash
conda run -n signature-verification python -m src.experiments.siamese_cnn --architecture finetuned-resnet --seed 2042
```

4. Committare sul ramo `results/finetuned-resnet-cuda-*.csv` e
   `media/finetuned-resnet-cuda-*.png`. I checkpoint restano fuori da git.

## Riproduzione

```bash
conda run -n signature-verification python -m src.experiments.siamese_cnn --architecture finetuned-resnet --checks
```

```bash
conda run -n signature-verification python -m src.experiments.siamese_cnn --architecture finetuned-resnet
```

```bash
conda run -n signature-verification python -m src.experiments.siamese_cnn --architecture finetuned-resnet --seed 1042
```

```bash
conda run -n signature-verification python -m src.experiments.siamese_cnn --architecture finetuned-resnet --seed 2042
```

```bash
conda run -n signature-verification python -m src.experiments.finetuned_resnet_seeds
```

```bash
conda run -n signature-verification python -m src.experiments.finetuned_resnet_seeds --architecture two-stage-resnet
```
