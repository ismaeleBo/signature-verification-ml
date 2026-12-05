# Il nostro HOG usa quattro orientazioni su nove

Trovato il 2026-12-05, rileggendo il confronto col ResNet congelato prima di chiederne la
revisione. Codice: [`src/hog_check.py`](../src/hog_check.py). Tabelle:
[`hog-orientazioni.csv`](hog-orientazioni.csv), [`hog-sfocatura.csv`](hog-sfocatura.csv).

Misura una proprietà del **descrittore**, non le prestazioni di un sistema: usa tutte le
2.640 immagini, non stima niente e non usa etichette, come l'inventario di Fase 0.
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

| Orientazione | Gradi | Quota dei voti | Costante nel HOG grossolano | Costante nel HOG fine |
|---|---|---|---|---|
| 0 | 0–20 | 0,356 | 12,5% delle celle | 14,6% |
| **1** | 20–40 | **0** | **100%** | **100%** |
| 2 | 40–60 | 0,303 | 13,9% | 17,0% |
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

Una nota a margine, **da verificare**: i voti non sono equidistribuiti fra le quattro
orientazioni vive. La diagonale a 45° ne prende 0,303, quella a 135° solo 0,098, tre
volte di meno. Un'asimmetria fra le due diagonali è quello che ci si aspetta dall'
inclinazione della scrittura, ma non l'abbiamo misurata direttamente.

## Il rimedio, provato solo sul descrittore

Una sfocatura gaussiana leggera **prima** di HOG rende la maschera continua ai bordi, e il
gradiente torna a prendere angoli continui. Su 300 maschere centrate scelte a caso, con
seed 42. Fonte: [`hog-sfocatura.csv`](hog-sfocatura.csv).

| Sfocatura σ | Orientazioni vive | Angoli distinti | Voti nelle 4 classi di Fase 4 | Colonne del HOG grossolano vive |
|---|---|---|---|---|
| **0** (Fase 4) | **4** | **4** | **1,000** | 233 su 648 |
| 0,5 | 9 | 1.857 | 0,767 | 530 su 648 |
| 1,0 | 9 | 7.452 | 0,584 | 551 su 648 |
| 2,0 | 9 | 13.508 | 0,505 | 554 su 648 |

Già con σ = 0,5 — mezzo pixel — tutte e nove le orientazioni si popolano e le colonne vive
passano da 233 a 530. *Il 233 è sul campione di 300 immagini; sull'intero dataset le
colonne vive sono 249.*

**Questa tabella dice che il rimedio agisce sulla causa. Non dice che migliori le
prestazioni.** Sono due cose diverse, e la seconda non è stata misurata.

## Che cosa significa, e che cosa no

- **Nessun risultato di Fase 4 è invalidato.** I numeri sono stati misurati con questo HOG
  e restano veri per questo HOG. Cambia la loro lettura: il "pavimento" della soglia sul
  coseno di HOG è un pavimento ottenuto con un descrittore a quattro orientazioni.
- **Il confronto col ResNet congelato era contro un HOG azzoppato.** Lì nessuna
  differenza è risultata affermabile in nessuna direzione. Un HOG a nove orientazioni
  potrebbe allargare o restringere il divario — la sfocatura può anche togliere dettaglio
  — e non è misurato.
- **Il nostro descrittore scritto a mano ha un margine di miglioramento mai provato.** È
  un'informazione importante per la Fase 5, perché cambia il confronto di partenza: prima
  di chiedere a una CNN di imparare una rappresentazione migliore, c'è un difetto noto e
  correggibile in quella che abbiamo.

## L'esperimento che ne segue, non ancora fatto

Ricalcolare HOG grossolano e fine su maschere sfocate, rieseguire la Fase 4 e confrontare,
con tre accortezze già note:

1. **σ è un iperparametro** e va scelto su validation, non guardando la tabella sopra.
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
conda run -n signature-verification python -m src.hog_check
```

Pochi secondi. Richiede la cache delle feature di Fase 4, `data/processed/features.npz`,
e le maschere di Fase 1.
