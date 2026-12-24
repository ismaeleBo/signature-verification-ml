# Fase 6 — apertura del test

**Stato al 2026-12-24: il test è ancora chiuso.** Lo script dell'apertura è nel commit
ba35843, e sul Mac i controlli su validation passano tutti. Mancano quelli sulla 3070.

Le regole sono nel [protocollo](../docs/phase6-test-protocol.md), approvato il
2026-12-23. Il codice è [`src/experiments/test_evaluation.py`](../src/experiments/test_evaluation.py).

## Che cosa fa lo script

Ogni macchina valuta i modelli che ha:
- **il Mac**:
  - il coseno di HOG;
  - il coseno della ResNet pre-addestrata;
  - i tre modelli classici;
  - le tre CNN del Mac, come controllo di piattaforma;
- **la 3070**:
  - il coseno della ResNet pre-addestrata;
  - per ciascuno dei tre seed, la CNN, la stessa CNN a pesi casuali, la ResNet v1 e la
    variante in due fasi.

Lo script lavora in tre passi, e non addestra niente:

1. **Controllo su validation.** Per ogni modello salvato ricalcola i risultati di
   validation e li confronta con quelli pubblicati:
   - le metriche (EER e AUC in ogni condizione) devono essere identiche alla quarta cifra;
   - per le reti, anche i punteggi di ogni decisione devono coincidere, entro 10⁻⁶.

   Se un modello non torna, lo script si ferma prima di costruire le decisioni di test.
   Con `--checks` fa solo questo passo.
2. **Apertura.** Per ogni modello:
   - sceglie la soglia su validation;
   - misura il test nelle quattro condizioni;
   - per il coseno di HOG, la Random Forest e la CNN della 3070, misura anche il numero di
     riferimenti (E4).

   Si rifiuta di ripartire se i file di test della macchina esistono già.
3. **Confronti** (`--compare`, sul Mac, quando ci sono i file di entrambe le macchine):
   - il bootstrap dei confronti primari e secondari;
   - media e deviazione standard sui seed;
   - la parità della ResNet pre-addestrata fra le due macchine.

Due precisazioni sono state fissate prima dell'apertura, e sono scritte nel protocollo,
sezione *Deviazioni*:
- come si controllano i modelli senza punteggi pubblicati;
- quale condizione a densità appaiata usa il bootstrap di E4.

## I controlli sul Mac

Eseguiti con `--checks`, su validation, due volte:
- il 2026-12-23, sul codice non ancora committato (801ce10 più le modifiche);
- il 2026-12-24, sul commit del codice, ba35843. Il file dei controlli è uscito identico byte
  per byte; nel file dell'ambiente è cambiato solo il commit.

I dati completi sono in [`phase6-checks.csv`](phase6-checks.csv) e
[`phase6-environment.csv`](phase6-environment.csv).

| Modello | Riferimento | Esito |
|---|---|---|
| coseno di HOG | [`phase4-validation.csv`](phase4-validation.csv) | metriche identiche |
| coseno della ResNet pre-addestrata | [`frozen-resnet.csv`](frozen-resnet.csv) | metriche identiche |
| Random Forest, SVM, Random Forest senza pressione | [`phase4-validation.csv`](phase4-validation.csv) | metriche identiche |
| CNN, seed 42, 1042, 2042 | `phase5[-seedN]-scores.csv` e `-validation.csv` | punteggi con differenza 0,0, metriche identiche (batch 128) |

**La funzione spostata della rete a pesi casuali.** Il punteggio della rete a pesi casuali è
passato dall'esperimento delle reti a un modulo condiviso (vedi
[`code-architecture.md`](../docs/code-architecture.md)). Sul Mac la funzione riproduce con
differenza 0,0 i punteggi pubblicati delle tre CNN.
- Questa verifica è stata fatta una volta con uno script temporaneo, che non è nel
  repository.
- Sulla 3070 lo stesso confronto fa parte dei controlli: sono le righe `random_cnn`.

## Istruzioni per la 3070

1. Scaricare il ramo `resnet-fine-tunata` (`git pull`).
2. Eseguire i controlli:

```bash
conda run -n signature-verification python -m src.experiments.test_evaluation --checks
```

   Lo script controlla da solo che ci siano i nove checkpoint delle reti: tre famiglie per
   tre seed. Se ne manca uno si ferma: si riporta l'output e non si riaddestra niente.

   In `results/phase6-cuda-checks.csv` devono esserci 13 righe:
   - tutte con `passed` **True**;
   - per le reti, `max_score_difference` **0,0**, o al più 10⁻⁶.
3. Fare il commit e il push dei soli `results/phase6-cuda-checks.csv` e
   `results/phase6-cuda-environment.csv`.
4. **Non eseguire il comando senza `--checks`**: apre il test, e si fa solo dopo che abbiamo
   guardato i controlli di entrambe le macchine.

Se un controllo non passa, ci si ferma e si riporta l'output così com'è.

## Che cosa manca prima di aprire

1. I controlli della 3070.
2. Il confronto delle impronte fra le due macchine: split, maschere, feature e pesi di
   ImageNet, dai due file `environment`.
3. L'apertura, una volta per macchina, poi `--compare` sul Mac.
