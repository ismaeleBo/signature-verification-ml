# ResNet-18 fine-tunata

Stato al 2026-12-21: **codice scritto, controlli sul Mac, nessun addestramento.** Nessun
numero di validation della rete fine-tunata è stato visto. Le scelte sono quelle del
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

*Da completare con la verifica in corso.*

## Controlli sul Mac

*Da completare con i controlli.*

## Istruzioni per la 3070

**Prima i controlli, gli addestramenti dopo.** Gli addestramenti aspettano che sul Mac passi
la parità con la ResNet congelata: se fallisse, ingresso o pesi non sarebbero quelli
giusti.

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
   sul Mac.
3. Committare sul ramo `results/finetuned-resnet-cuda-checks.csv` e
   `results/finetuned-resnet-cuda-environment.csv`.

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
