# ResNet-18 fine-tunata — protocollo fissato prima di addestrare

Scritto il 2026-12-18 e approvato il 2026-12-21, **prima di scrivere il codice e di vedere
qualunque numero** della rete fine-tunata. È la decisione 20 di [`project-context.md`](project-context.md): l'ultimo
modello prima di aprire il test. Il protocollo si fissa adesso perché nessuna scelta
possa venire dal risultato su validation; ciò che si cambia dopo va dichiarato qui sotto,
nella sezione *Deviazioni*, con la data e il motivo.

## La domanda

La CNN della Fase 5 impara tutto da zero su 33 firmatari, e su validation non batte i
modelli classici ([`phase5-cnn.md`](../results/phase5-cnn.md)). Una spiegazione possibile
è che 33 firmatari non bastino a imparare buone feature da zero. La ResNet-18
pre-addestrata su ImageNet parte da feature già imparate su milioni di immagini, e qui le
si adatta alle firme. Due domande:

1. **Il pre-addestramento aiuta?** Confronto con la CNN da zero: stesso ingresso, stessa
   procedura di addestramento, stessi tre seed. Cambiano architettura e punto di partenza.
2. **Il fine-tuning aiuta?** Confronto con la stessa ResNet **prima** del fine-tuning, con
   la soglia sul coseno fra gli embedding. È il livello 1 di
   [`frozen-resnet.md`](../results/frozen-resnet.md) sulla variante `bin_native`, che su
   validation è già forte nella condizione pulita. **Il fine-tuning può anche peggiorare le
   cose**: per la CNN la rete a pesi casuali fa meglio di quella addestrata nella
   condizione pulita in tutti e sei gli addestramenti. Se succede anche qui, è un risultato
   da riportare, non un motivo per cambiare la configurazione.

## Che cosa è fissato

| Elemento | Scelta | Perché |
|---|---|---|
| Rete | ResNet-18 con i pesi `IMAGENET1K_V1` di torchvision, gli stessi della ResNet congelata | il confronto con la rete prima del fine-tuning deve partire dagli stessi pesi |
| Ingresso | la maschera binaria centrata 192×384 della CNN, ripetuta su 3 canali e normalizzata con media e deviazione standard di ImageNet | è l'ingresso di `bin_native` e della CNN (decisioni 15 e 19); niente ridimensionamento a 224. È l'ingresso in ogni fase che facciamo noi: fine-tuning, scelta dell'epoca, validation e test. Il pre-addestramento su ImageNet, su fotografie, non si rifà: se ne scaricano i pesi |
| Uscita del ramo | i 512 valori dopo la media globale; `fc` tolto | la media globale al posto di `AdaptiveAvgPool2d` dà gli stessi numeri ed è riproducibile su CUDA, come per la CNN |
| Testa | `\|left − right\|` → Linear(512, 512) → ReLU → Dropout(0,5) → Linear(512, 1) | la stessa forma della testa della CNN, con la larghezza dell'embedding; la rete resta simmetrica per costruzione. Ramo e testa si addestrano insieme, nello stesso addestramento e sulle stesse coppie: non c'è un passo separato per le feature |
| Strati congelati | `conv1`, `bn1` e `layer1`: 157.504 parametri, con le BatchNorm in modalità di valutazione | i primi filtri riconoscono bordi e tratti, generici anche per le firme; addestrati 11.019.008 parametri del ramo più 263.169 della testa |
| Ottimizzatore | Adam, learning rate 1·10⁻⁴ per `layer2`–`layer4`, 1·10⁻³ per la testa | dieci volte più basso sulla parte pre-addestrata, per non cancellare ciò che sa; la testa parte da zero e usa il learning rate della CNN |
| Coppie, batch, augmentation | come la CNN: 8.000 coppie per epoca riestratte con *seed + epoca*, batch di 32 coppie, rotazione fino a 5°, traslazione e scala fino al 5%, interpolazione al pixel più vicino | cambiare la procedura confonderebbe il confronto con la CNN |
| Scelta dell'epoca | come la CNN: addestramento su 26 firmatari di training, epoca con la loss più bassa sui 7 tenuti fuori, al massimo 30 epoche, pazienza 6; poi riaddestramento su tutti i 33 per quel numero di epoche | validation non sceglie niente (decisione 16) |
| Seed | 42, 1042 e 2042 (`TRAINING_SEEDS`) | gli stessi della CNN; il seed cambia testa iniziale, coppie, augmentation e dropout, non i pesi pre-addestrati |
| Precisione | float32, algoritmi deterministici su CUDA | come la CNN: ogni addestramento si deve ripetere dal seed |
| Batch di valutazione | 32 coppie su entrambe le macchine | per la CNN era 128 sul Mac e 32 sulla 3070; sul Mac 32 e 128 cambiano i punteggi delle reti finali solo per arrotondamento ([`phase5-eval-batch.csv`](../results/phase5-eval-batch.csv)), ma dopo la revisione della PR #8 i confronti nuovi usano lo stesso batch |

**Che cosa non facciamo**, per restare proporzionati al progetto: nessuna ricerca di
iperparametri, nessuna altra architettura, nessun altro dataset (decisione 20), nessuna
precisione ridotta.

## Controlli prima di addestrare

Gli stessi della CNN (`--checks`), con la ResNet, più uno nuovo:

1. **Pilota** su 5 firmatari, due volte con lo stesso seed: loss identiche, e il tempo per
   1.000 coppie, che stima il costo.
2. **Overfitting di un batch fisso** di 32 coppie: la loss deve scendere quasi a zero.
3. **Simmetria**: lo stesso punteggio scambiando le due firme.
4. **Parità con la ResNet congelata**, nuovo: la rete prima del fine-tuning, con il coseno
   fra gli embedding, deve ridare le righe `resnet bin_native` del livello 1 di
   [`frozen-resnet.csv`](../results/frozen-resnet.csv). Il controllo vale sul Mac, dove
   quegli embedding sono stati estratti: se differiscono oltre l'arrotondamento ci si
   ferma e si cerca la causa, perché vorrebbe dire che ingresso o pesi non sono quelli
   della ResNet congelata. Sulla 3070 si riporta la differenza: ci aspettiamo che sia solo
   di arrotondamento, come per la rete non addestrata della CNN.

## Che cosa si misura

Su validation, per ogni seed, come per la CNN: EER e AUC nelle quattro condizioni, con
aggregazione per media e per massimo, e il bootstrap appaiato sui firmatari contro la
Random Forest della Fase 4 e contro il coseno di HOG. Accanto, la rete prima del
fine-tuning come riferimento. Per ogni macchina si riportano media e deviazione standard
sui tre seed.

I confronti da leggere, tutti con la sola maschera come informazione (decisione 19):

- con la **CNN da zero**, tre seed contro tre seed sulla stessa macchina: la domanda 1;
- con la **ResNet prima del fine-tuning**: la domanda 2;
- con la **Random Forest senza le due colonne di pressione**, il controllo classico a
  parità d'informazione;
- con il **coseno di HOG**, il pavimento.

Il confronto con la Random Forest su entrambi i blocchi si riporta, ma non è alla pari: lei
vede anche la pressione.

## Regole fissate adesso

- **La configurazione non si cambia guardando validation.** Qualunque sia il risultato,
  la ResNet fine-tunata va al test con tutti e tre i seed, come la CNN (decisione 19), e
  nessun seed si sceglie su validation.
- **Si corregge solo un difetto tecnico visto sul training o nei controlli**: loss che
  diverge o diventa NaN, memoria insufficiente, un controllo che fallisce. La correzione
  si decide guardando solo il training, si dichiara in *Deviazioni* e si applica a tutti i
  seed. È la stessa regola che ha portato la BatchNorm nella CNN.
- **Il batch di valutazione resta 32.** Si riduce solo se la memoria non basta, e la
  riduzione si dichiara in *Deviazioni*.

## Macchine e costo

Si addestra sulla **RTX 3070**, tre seed. Sul **Mac** si fanno i controlli e, se il pilota
stima meno di un'ora per addestramento, anche il seed 42 come controllo. Altrimenti il Mac
si ferma ai controlli e lo si dichiara. Il costo non lo stimiamo a priori: lo misura il
pilota, e va riportato.

## File che produrrà

Con il prefisso `finetuned-resnet-`, più `cuda-` sulla 3070 e `seed<N>-` per i seed diversi
da 42, come per la CNN: curve, validation, bootstrap, punteggi per decisione, controlli e
ambiente in `results/`, la figura delle curve in `media/`, il checkpoint in
`results/models/`, non versionato. Il risultato si scrive in
`results/finetuned-resnet.md`.

## Deviazioni

**2026-12-21 — sulla 3070 niente TF32.** Visto nei controlli, prima di qualunque
addestramento e senza nessun numero di validation della rete fine-tunata. Sulla 3070 la
parità con la ResNet congelata differiva di 0,0009 in EER o AUC, mentre sul Mac era
esatta, embedding compresi. Con il TF32 disattivato nelle convoluzioni di cuDNN la
differenza è zero; il TF32 sposta gli embedding di validation fino a 0,00694
([`finetuned-resnet.md`](../results/finetuned-resnet.md), *Controlli sulla 3070*). Il TF32
è un formato con la mantissa ridotta che PyTorch lascia usare a cuDNN sulle GPU Ampere,
come la 3070, per impostazione predefinita: la riga *Precisione* qui sopra chiedeva il
float32 senza precisione ridotta, e non avevamo previsto che sulla 3070 non lo fosse. La
ResNet si esegue quindi con il TF32 disattivato nelle convoluzioni e nei prodotti fra
matrici (`configure_precision` in `src/training/siamese.py`), su tutte le macchine e per
tutti i seed; il file dell'ambiente lo registra (`cudnn_allow_tf32`, `matmul_allow_tf32`).
Il costo in tempo lo misura il pilota. La CNN della Fase 5 resta com'è: i suoi file
pubblicati sulla 3070 sono stati prodotti con il TF32 permesso. Abbiamo discusso se
tenerlo acceso, per lasciare la ResNet alle stesse impostazioni della CNN sulla 3070:
l'abbiamo tenuto spento perché il protocollo fissava il float32 e la parità così resta
esatta. Rieseguiti senza TF32, i controlli passano e il pilota impiega sulla 3070 circa
quanto prima.
