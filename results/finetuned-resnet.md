# ResNet-18 fine-tunata

Stato al 2026-12-21: **codice scritto e controllato su entrambe le macchine, nessun
addestramento.** Nessun numero di validation della rete fine-tunata è stato visto. Lo
scarto della parità sulla 3070 veniva dal TF32, ora disattivato per la ResNet: è la prima
deviazione dal protocollo (sezione *Controlli sulla 3070*). Con il TF32 disattivato i
controlli passano su entrambe le macchine; i tre addestramenti sulla 3070 sono il passo
successivo, il seed 42 sul Mac viene dopo. Le scelte sono quelle del
[protocollo](../docs/finetuned-resnet-protocol.md), approvato il 2026-12-21 prima di
scrivere il codice; ciò che cambia rispetto al protocollo va nella sua sezione
*Deviazioni*.

Codice: [`src/models/siamese.py`](../src/models/siamese.py) (`FinetunedResNet`,
`ResNetBranch`), [`src/training/siamese.py`](../src/training/siamese.py) (ottimizzatore
con due learning rate) e [`src/experiments/siamese_cnn.py`](../src/experiments/siamese_cnn.py)
con `--architecture finetuned-resnet`. Le scelte nel codice sono in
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

Eseguiti dal collega il 2026-12-21. I numeri qui sotto vengono dal suo output; i file
`finetuned-resnet-cuda-checks.csv` e `finetuned-resnet-cuda-environment.csv` sono da
committare.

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
`1cdaf62`, passano tutti (numeri dal suo output; i file `finetuned-resnet-cuda-*` sono da
committare): pilota ripetibile (0,59742 e 0,237 in entrambe le esecuzioni), overfitting e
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

## Istruzioni per la 3070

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
