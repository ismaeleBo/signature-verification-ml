# Il nostro HOG usa quattro orientazioni su nove

Trovato il 2026-12-05, rileggendo il confronto col ResNet congelato prima di chiederne la
revisione. Codice: [`src/experiments/hog_orientations.py`](../src/experiments/hog_orientations.py). Tabelle:
[`hog-orientazioni.csv`](hog-orientazioni.csv), [`hog-sfocatura.csv`](hog-sfocatura.csv).

La diagnosi del descrittore usa tutte le 2.640 maschere senza etichette. I due confronti
di prestazione usano validation; la PCA e le SVM sono stimate sul solo training.
**Nessun numero di Fase 4 cambia.**

## Come è venuto fuori

Il livello 4 del [confronto col ResNet](resnet-congelato.md) scarta le colonne costanti
prima di addestrare, e per HOG ne scartava **399 su 648**. Nella prima versione di quel
documento le avevamo attribuite a "celle della tela dove non passa mai inchiostro". Era
una spiegazione plausibile e **non verificata**, ed era sbagliata: verificandola, le celle
vuote sono una decina. Le altre colonne costanti sono interi **canali di orientazione** che
non ricevono mai un voto, in nessuna cella e in nessuna immagine.

## Il fatto

Fonte: [`hog-orientazioni.csv`](hog-orientazioni.csv).

| Orientazione | Gradi | Quota dei pixel con gradiente | Costante nel HOG grossolano | Costante nel HOG fine |
|---|---|---|---|---|
| 0 | 0–20 | 0,355 | 12,5% delle celle | 14,6% |
| **1** | 20–40 | **0** | **100%** | **100%** |
| 2 | 40–60 | 0,302 | 13,9% | 17,0% |
| **3** | 60–80 | **0** | **100%** | **100%** |
| 4 | 80–100 | 0,244 | 12,5% | 15,2% |
| **5** | 100–120 | **0** | **100%** | **100%** |
| 6 | 120–140 | 0,098 | 15,3% | 19,8% |
| **7** | 140–160 | **0** | **100%** | **100%** |
| **8** | 160–180 | **0** | **100%** | **100%** |

**Cinque orientazioni su nove sono vuote ovunque.** Nel HOG grossolano, che entra nel
vettore delle feature, le colonne costanti sono 399 su 648; nel HOG fine, quello del
coseno di coppia, **5.734 su 9.108**, il 63%. E il coseno di HOG è la feature singola più
usata dalla Random Forest di Fase 4, oltre che il pavimento senza apprendimento.

## La causa, che è aritmetica

Su **tutte** le 2.640 maschere il gradiente prende **esattamente quattro** angoli distinti.

Il motivo non è un'ipotesi. `skimage` calcola il gradiente con differenze centrali,
`g = I[x+1] − I[x−1]`. Su una maschera binaria `I` vale 0 o 1, quindi ciascuna delle due
componenti del gradiente vale −1, 0 o +1. La direzione `atan2(g_riga, g_colonna)`, presa
modulo 180° perché HOG non distingue il verso del bordo, può valere solo **0°, 45°, 90°
o 135°**. Con 9 classi da 20° cadono nelle classi 0, 2, 4 e 6; le altre cinque restano
vuote per costruzione.

**Il nostro HOG sulle maschere binarie è un descrittore a quattro orientazioni**, che
spreca più di metà delle sue dimensioni. HOG è stato progettato per immagini in grigio,
dove il gradiente prende angoli continui; sulle maschere binarie la sua risoluzione
angolare collassa sulla griglia dei pixel.

Una nota a margine, **da verificare**: i pixel con gradiente si distribuiscono fra le quattro
orientazioni vive. La diagonale a 45° ne prende 0,302, quella a 135° solo 0,098, tre
volte di meno. Un'asimmetria fra le due diagonali è quello che ci si aspetta dall'
inclinazione della scrittura, ma non l'abbiamo misurata direttamente.

## Il rimedio, provato solo sul descrittore

Una sfocatura gaussiana leggera **prima** di HOG rende la maschera continua ai bordi, e il
gradiente torna a prendere angoli continui. Su 300 maschere centrate scelte a caso, con
seed 42. Fonte: [`hog-sfocatura.csv`](hog-sfocatura.csv).

| σ | Orientazioni vive | Angoli al millesimo di grado | Pixel nelle 4 classi | Magnitudine nelle 4 classi | Colonne vive su 648 |
|---:|---:|---:|---:|---:|---:|
| 0 | 4 | 4 | 100% | 100% | 233 |
| 0,5 | 9 | 42.182 | 76,72% | 73,13% | 530 |
| 1,0 | 9 | 178.526 | 58,41% | 47,23% | 551 |
| 2,0 | 9 | 179.998 | 50,53% | 45,50% | 554 |

Il conteggio include tutte le 300 immagini, arrotonda al millesimo modulo 180° e ha
quindi un massimo di 180.000 valori. La quota per pixel pesa ogni gradiente una volta;
quella per magnitudine somma le norme prima della normalizzazione dei blocchi HOG.

Già con σ = 0,5 — mezzo pixel — tutte e nove le orientazioni si popolano e le colonne vive
passano da 233 a 530. *Il 233 è sul campione di 300 immagini; sull'intero dataset le
colonne vive sono 249.*

### Seconda revisione, 5 dicembre

Il primo conteggio della sfocatura riportava 1.857, 7.452 e 13.508 angoli per i tre
σ positivi. L'insieme smetteva di aggiornarsi appena raggiungeva almeno 1.000 valori
dopo un'immagine, quindi i numeri dipendevano dall'inizio del campione. Ora contiamo
su tutte le 300 maschere. La vecchia «quota dei voti» contava i pixel con gradiente:
abbiamo precisato il nome e aggiunto la quota pesata per magnitudine. Tra Linux e Mac
a σ=0,5 si osserva uno scarto di un angolo e di 0,0001 nella quota per magnitudine.
I CSV pubblicati sono quelli del Mac, come tutti gli altri numeri del repository.

## Confronti appaiati su validation

Due controlli con configurazioni fissate prima del run, split 42, stessi 11 firmatari
e stesse decisioni. Gli IC nominali al 95% usano 2.000 repliche appaiate per firmatario.
Il segno della differenza è alternativa meno riferimento. Fonte: [CSV](hog-confronti-validation.csv).

| Confronto | Condizione | EER riferimento | EER alternativa | Differenza [IC 95%] |
|---|---|---:|---:|---:|
| Sfocatura σ=0,5 contro σ=0 | combinata | 0,1090 | 0,1057 | −0,0033 [−0,0150; +0,0140] |
| | abili | 0,1542 | 0,1671 | +0,0129 [−0,0186; +0,0233] |
| | pulita | 0,0233 | 0,0233 | 0,0000 [−0,0149; +0,0065] |
| | densità appaiata | 0,1624 | 0,1706 | +0,0082 [−0,0440; +0,0271] |
| Differenze assolute contro coseno | combinata | 0,1523 | 0,1904 | +0,0381 [−0,0076; +0,0638] |
| | abili | 0,2432 | 0,2832 | +0,0400 [−0,0048; +0,0914] |
| | pulita | 0,0381 | 0,0676 | +0,0295 [+0,0043; +0,0504] |
| | densità appaiata | 0,2601 | 0,3294 | +0,0693 [−0,0401; +0,1258] |

Nel primo controllo cambia solo la sfocatura prima del HOG fine. Il coseno e
l'aggregazione per massimo sono quelli della baseline. A σ=0,5 si popolano nove
orientazioni, ma tutti e quattro gli intervalli includono zero. Si mantiene σ=0.

Nel secondo controllo entrambe le SVM lineari (C=1, aggregazione media) ricevono
funzioni dello stesso HOG grossolano: identica PCA a 32 componenti stimata sul training.
Una riceve il coseno, l'altra le 32 differenze assolute; sono escluse le altre feature.
Le stime favoriscono il coseno, con IC che esclude zero solo nella condizione pulita,
dove le negative sono casuali. Questi risultati riguardano il confronto lineare e
lasciano aperta la domanda su che cosa possa apprendere la rete a due rami.

## Estensione ai modelli completi della Fase 4

Ricalcolare HOG grossolano e fine su maschere sfocate, rieseguire la Fase 4 e confrontare,
con tre accortezze già note:

1. **σ è un iperparametro** da prefissare o scegliere nella CV interna sui firmatari di training.
2. **La sfocatura può anche togliere informazione**: arrotonda i dettagli del tratto che
   distinguono una falsificazione abile. Non è detto che migliori.
3. **Va letto anche nella condizione pulita.** La sfocatura non reintroduce l'intensità —
   è una funzione della sola maschera — ma un HOG più risoluto potrebbe distinguere meglio
   autentiche e falsificate per ragioni che non sono la scrittura. La prima versione di
   questo punto raccomandava il test "una firma predice la sessione?", che per un
   descrittore di forma non vale: vedi [`resnet-congelato.md`](resnet-congelato.md). Il
   controllo che regge è la condizione pulita, dove entrambe le immagini sono autentiche.

È registrato come **proposta 5** in
[`../docs/contesto-progetto.md`](../docs/contesto-progetto.md) §5. Non è stato eseguito
perché cambierebbe le feature di tutta la Fase 4: è una decisione di progetto, non una
correzione.

## Riproduzione

```bash
conda run -n signature-verification python -m src.experiments.hog_orientations
```

Per riprodurre i due confronti: `python -m src.experiments.hog_ablations`. Richiede la cache delle feature di Fase 4, `data/processed/features.npz`,
e le maschere di Fase 1.
