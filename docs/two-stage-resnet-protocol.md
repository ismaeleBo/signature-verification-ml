# ResNet-18 fine-tunata in due fasi — protocollo della variante esplorativa

Scritto il 2026-12-21, rivisto e approvato il 2026-12-22, **prima di scrivere il codice e
di addestrare la variante**, ma **dopo** aver visto i risultati di validation della ResNet
fine-tunata del [primo protocollo](finetuned-resnet-protocol.md) (d'ora in poi *v1*): il
primo seed alla prima stesura, tutti e tre alla revisione. Per questo la variante è
**esplorativa**, e lo resta qualunque sia il risultato: la v1 è il modello fissato prima di
vedere i numeri, la variante è una scelta fatta dopo. Le due si riportano una accanto
all'altra.

Ciò che cambia rispetto a questo protocollo dopo l'approvazione va nella sezione
*Deviazioni*, con la data e il motivo.

## Come è cambiato prima dell'approvazione

La prima stesura, del 2026-12-21, cambiava una cosa sola rispetto alla v1: la testa
addestrata prima del fine-tuning, con i learning rate della v1 nella seconda fase. La
scelta era fatta per attribuire un'eventuale differenza a quell'unico cambiamento.

Il 2026-12-22, visti i tre seed della v1 e discutendo se il learning rate fosse troppo
alto, abbiamo diviso per dieci i learning rate della seconda fase. Il motivo: abbiamo
deciso di fare **una variante sola**. Se quella variante avesse tenuto il learning rate
della v1 e fosse fallita, non avremmo saputo se il problema era il learning rate, che dopo
i tre seed è il sospetto più diretto. Con le due cautele insieme, un fallimento dice di più:
anche un fine-tuning delicato non aiuta. Il prezzo è che un successo non si attribuisce a
una sola delle due.

Abbiamo considerato anche un disegno 2×2: testa casuale o addestrata, learning rate della
v1 o un decimo, cioè tre configurazioni nuove e nove addestramenti. Separerebbe le due
cause, ma costa più codice e una sezione più lunga nella relazione, per una domanda che
non è quella principale del progetto. L'abbiamo scartato.

## Perché una variante, e perché questa

Nei tre addestramenti della v1 (3070, seed 42, 1042 e 2042) il fine-tuning ha peggiorato
la ResNet pre-addestrata in 23 confronti su 24 e pareggiato nell'ultimo
([`finetuned-resnet.md`](../results/finetuned-resnet.md)). La scelta della variante si
appoggia su cose che **non vengono da validation**:

- **le curve sui firmatari di training**: la loss di training crolla, da circa 0,24 dopo la
  prima epoca a 0,014–0,024, mentre quella sui 7 firmatari tenuti fuori ha il minimo nelle
  prime tre epoche, alla prima in due seed su tre, e poi sale fino a 0,95–1,44. Il danno
  arriva presto;
- **la letteratura sulla testa casuale**: nella prima epoca i gradienti passano da una
  testa appena inizializzata, quindi casuale, e modificano gli strati pre-addestrati prima
  che la testa sia utile. Kumar et al., *Fine-Tuning can Distort Pretrained Features and
  Underperform Out-of-Distribution* (ICLR 2022), descrivono questo effetto, che pesa
  soprattutto su dati diversi da quelli di addestramento, come i nostri firmatari nuovi.
  Il rimedio che propongono è addestrare **prima la sola testa**, con la rete
  pre-addestrata ferma, e **poi** tutta la rete (*LP-FT*: linear probing, poi
  fine-tuning);
- **il learning rate**: con Adam a 1·10⁻⁴ gli strati pre-addestrati possono spostarsi
  molto già nella prima epoca. Nel fine-tuning di una rete pre-addestrata è prassi comune
  usare per i pesi pre-addestrati un learning rate più basso di quello di una rete
  addestrata da zero.

La variante cambia **due cose, nella stessa direzione**: il fine-tuning parte da una testa
già addestrata invece che da una testa casuale, e usa un learning rate dieci volte più
basso. Entrambe limitano quanto le feature pre-addestrate si deformano. Tutto il resto è
come nella v1.

## La domanda

1. **Un fine-tuning più delicato evita il peggioramento?** Confronto con la v1, tre seed
   contro tre seed sulla stessa macchina. Se la variante va meglio, non sappiamo quale
   delle due cautele abbia aiutato; se va come la v1 o peggio, nessuna delle due basta.
2. **Una testa imparata sopra la ResNet ferma aiuta, rispetto al coseno?** Confronto fra il
   modello alla fine della prima fase e la ResNet prima del fine-tuning con il coseno.
3. **Il fine-tuning, fatto così, aiuta?** Confronto fra il modello finale e quello alla
   fine della prima fase.

## Che cosa è fissato

Tutto come nel [primo protocollo](finetuned-resnet-protocol.md), *Che cosa è fissato*:
rete, pesi di ImageNet, ingresso, uscita del ramo, forma della testa, coppie, batch,
augmentation, seed, float32 senza TF32 (sua *Deviazione* del 2026-12-21), batch di
valutazione 32. Cambia solo la procedura di addestramento:

| Elemento | Scelta | Perché |
|---|---|---|
| Prima fase: la sola testa | tutta la ResNet ferma, nessun parametro del ramo addestrato, tutte le BatchNorm del ramo in modalità di valutazione; Adam sulla sola testa con learning rate 1·10⁻³, quello della testa nella v1 | il ramo resta esattamente la ResNet pre-addestrata: la testa impara a decidere su feature che non cambiano |
| Seconda fase: il fine-tuning | parte dal modello alla fine della prima fase; ramo e testa come nella v1: `conv1`, `bn1` e `layer1` fermi, `layer2`–`layer4` addestrati; Adam ripartito da zero, **1·10⁻⁵** sugli strati pre-addestrati e **1·10⁻⁴** sulla testa | un decimo dei valori della v1, con lo stesso rapporto fra i due gruppi: i pesi di ImageNet si spostano di meno a ogni passo. Il fattore dieci è fissato adesso, senza cercarlo |
| Quante epoche, prima fase | sui 26 firmatari di training, il numero di epoche con la loss più bassa sui 7 tenuti fuori; al massimo 30, pazienza 6 | come nella v1 e nella CNN: validation non sceglie niente (decisione 16) |
| Quante epoche, seconda fase | sugli stessi 26 firmatari, partendo dalla prima fase all'epoca scelta: il numero di epoche con la loss più bassa sui 7 tenuti fuori, **zero compreso**; al massimo 30, pazienza 6 | se già dopo la prima epoca di fine-tuning la loss sui firmatari tenuti fuori è più alta che alla fine della prima fase, la procedura sceglie zero epoche: sui dati di training il fine-tuning non aiuta, e il modello finale è quello della sola testa |
| Modello finale | sui 33 firmatari: prima fase per le epoche scelte, poi seconda fase per le epoche scelte | la stessa logica della v1: le epoche si scelgono su 26 firmatari e si riaddestra su tutti |
| Seed della seconda fase | coppie, augmentation e dropout della seconda fase ripartono da *seed + 500* | così non dipendono da quanto è durata la prima fase nella corsa di scelta, che continua oltre l'epoca scelta per l'arresto anticipato; i seed di `TRAINING_SEEDS` distano 1.000, quindi non si sovrappongono |

**Che cosa non facciamo**: nessun'altra variante dopo questa, qualunque sia il risultato,
neanche con un altro learning rate; nessuna ricerca di learning rate; nessun cambio della
grandezza dell'epoca o della loss.

## Controlli prima di addestrare

Gli stessi della v1 (`--checks`), con due differenze:

1. **Pilota** su 5 firmatari, due volte con lo stesso seed, con le due fasi di un'epoca
   ciascuna: loss identiche, e il tempo.
2. **La prima fase non tocca il ramo**: dopo un'epoca della prima fase gli embedding delle
   immagini devono essere ancora quelli della ResNet congelata (sul Mac, confronto con
   `resnet.npz`; sulla 3070, con quelli calcolati prima dell'epoca), e i parametri del
   ramo identici a quelli di partenza.

Overfitting di un batch, simmetria e parità con la ResNet congelata sono già verificati
dalla v1 sulla stessa rete e restano nei controlli. I learning rate dei gruppi
dell'ottimizzatore, nelle due fasi, li controllano i test.

## Che cosa si misura

Su validation, per ogni seed, come nella v1: EER e AUC nelle quattro condizioni, con
aggregazione per media e per massimo, e il bootstrap appaiato sui firmatari contro la
Random Forest della Fase 4 e contro il coseno di HOG. Accanto al modello finale si
valutano **il modello alla fine della prima fase** (la sola testa sulla ResNet ferma) e la
ResNet prima di qualunque addestramento, con il coseno. Per ogni macchina, media e
deviazione standard sui tre seed.

I confronti da leggere: con la v1 (domanda 1), fra prima fase e coseno (domanda 2), fra
modello finale e prima fase (domanda 3); poi, come nella v1, con la CNN da zero, con la
Random Forest senza pressione e con il coseno di HOG.

## Regole fissate adesso

- **La configurazione non si cambia guardando validation**, come nella v1.
- **La variante non sostituisce la v1.** Nella relazione la v1 resta il risultato del
  protocollo fissato prima; la variante si riporta come esplorativa, con la data e il
  motivo per cui è nata. Se e come vada al test lo decide il protocollo della Fase 6,
  prima di aprirlo; la v1 al test ci va comunque.
- **Si corregge solo un difetto tecnico** visto sul training o nei controlli, come nella
  v1, e si dichiara in *Deviazioni*.

## Macchine e costo

Si addestra sulla **RTX 3070**, tre seed, come la v1. Sul **Mac** si fanno i controlli e,
come per la v1, il seed 42 di controllo. Il costo lo misura il pilota. Ci aspettiamo che
la prima fase costi meno di un'epoca della v1, perché non calcola i gradienti del ramo;
con il learning rate più basso la seconda fase potrebbe invece durare più epoche della v1.

## File che produrrà

Con il prefisso `two-stage-resnet-`, più `cuda-` sulla 3070 e `seed<N>-` per i seed
diversi da 42: curve delle due fasi, validation (modello finale, prima fase, ResNet prima
dell'addestramento), bootstrap, punteggi per decisione, controlli e ambiente in
`results/`, la figura delle curve in `media/`, il checkpoint in `results/models/`, non
versionato. Il risultato si scrive in `results/finetuned-resnet.md`, accanto alla v1.

## Deviazioni

Nessuna, al momento della scrittura.
