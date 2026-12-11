# Che cosa distingue due firme: forma, spessore o densità?

Studio di Fase 3, eseguito il 2026-11-25.
Codice: [`src/experiments/shape_diagnostics.py`](../src/experiments/shape_diagnostics.py) · Dati: [`phase3-shape-diagnostics.csv`](phase3-shape-diagnostics.csv)

**Tutto su validation.** Il test set è stato aperto una volta in Fase 3 e non si riapre
per una diagnosi: sarebbe esattamente il riuso ripetuto del test che il piano elenca fra
le fonti di leakage.

---

## La domanda

Nella baseline, `ink` — che confronta solo la densità di inchiostro, senza sapere nulla
di come i pixel sono distribuiti — arrivava vicino a IoU sulle falsificazioni abili. Da
lì il sospetto: **i modelli rischiano di cavarsela contando pixel invece di confrontare
forme?**

La domanda si scompone in tre, e ognuna ha una risposta misurata.

---

## 1. Il sospetto nasceva da un confronto sbagliato

`ink` veniva messo con la *sua* aggregazione migliore (media) contro IoU con la *sua*
(massimo). Due righe diverse della tabella, non lo stesso esperimento. A parità di
aggregazione:

| Insieme | `ink` | `iou` | Divario |
|---|---|---|---|
| test, aggregazione massimo | 0,370 | 0,296 | 7,4 punti |
| validation, aggregazione massimo | 0,404 | 0,220 | **18,4 punti** |

La forma stava già aggiungendo parecchio.

---

## 2. Il controllo a densità appaiata

Si valuta sul solo terzile di decisioni in cui le due immagini hanno **densità di
inchiostro quasi identica**. Lì contare quanto inchiostro c'è non può aiutare nessuno:
chi regge sta usando come l'inchiostro è distribuito.

Sul test set:

| Comparatore | EER combinata | EER a densità appaiata | |
|---|---|---|---|
| `ink` (massimo) | 0,333 | **0,502** | crolla al caso, come deve |
| `ink` (media) | 0,297 | **0,429** | crolla |
| `iou` (massimo) | 0,219 | **0,231** | regge |

IoU non si appoggiava alla densità. Il controllo funziona ed è ora una **condizione
standard** di [`src/evaluation/metrics.py`](../src/evaluation/metrics.py): ogni modello dalla Fase 4 in
poi lo riporta senza che nessuno debba ricordarsene.

---

## 3. IoU però è un cattivo metro di forma

IoU pretende sovrapposizione **pixel-esatta** fra tratti spessi pochi pixel, che una mano
non riproduce mai identici. Due autentiche della stessa persona, dopo ritaglio e
ridimensionamento, restano disallineate di qualche pixel, e IoU le punisce come se fossero
di mani diverse.

Esperimento A, validation, aggregazione per massimo:

| Comparatore | EER comb | EER abili | EER casuali | EER dens. appaiata | Scarto |
|---|---|---|---|---|---|
| `ink` — nessuna forma | 0,336 | 0,404 | 0,243 | 0,471 | +0,135 |
| `iou` | 0,171 | 0,220 | 0,091 | 0,162 | −0,009 |
| `iou` con centroidi allineati | 0,144 | 0,201 | 0,080 | **0,134** | −0,010 |
| `chamfer` | **0,130** | **0,186** | 0,049 | 0,187 | +0,057 |
| HOG coseno | **0,125** | 0,192 | **0,038** | 0,195 | +0,071 |

- **Allineare i centroidi** costa tre righe e vale 2 punti sulle abili.
- **Chamfer** dà credito parziale ai quasi-centri invece di azzerarli.
- **HOG** è il migliore in aggregato e domina sulle casuali.

### Il risultato inatteso

Guardando l'ultima colonna, **la classifica si rovescia**. I due comparatori migliori in
aggregato sono i due che peggiorano quando la densità non può più aiutare: chamfer
+0,057, HOG +0,071. IoU, invece, *migliora*.

Ha una spiegazione meccanica: chamfer media sui pixel di inchiostro, quindi quanto
inchiostro c'è entra nel punteggio; e il coseno fra HOG normalizza la lunghezza
complessiva del vettore ma non quanto tratto c'è in ciascuna cella.

**Cautela nella lettura.** Il sottoinsieme a densità appaiata non è solo "senza densità":
è anche intrinsecamente **più difficile**, perché fra le negative trattiene quelle che si
somigliano di più. Parte del peggioramento è cambio di popolazione. Che IoU migliori su un
sottoinsieme più difficile mentre gli altri due peggiorano resta però un segnale.

---

## 4. Quanto di ciò che misuriamo è spessore del tratto

La densità di inchiostro in una firma binaria è *lunghezza del tratto × spessore*. Lo
spessore misurato su CEDAR ha mediana **2,08 px** e varia da 1,17 a 5,03: quattro volte
fra un'immagine e l'altra.

Scheletrizzando, lo spessore diventa 1 px ovunque e resta la sola geometria
(esperimento B):

| Variante | Comparatore | EER comb | EER dens. appaiata | Scarto |
|---|---|---|---|---|
| piena | chamfer | 0,130 | 0,187 | +0,057 |
| **scheletro** | chamfer | 0,145 | **0,179** | **+0,034** |
| piena | HOG | 0,125 | 0,195 | +0,071 |
| **scheletro** | HOG | 0,144 | **0,179** | **+0,035** |

Lo scheletro **dimezza la dipendenza** e migliora l'EER a densità appaiata, al costo di
1,5–2 punti in aggregato.

Quel costo è la domanda successiva: è segnale buttato via, o solo rumore rimosso?

---

## 5. La risposta: spessore e pressione sono segnale vero

Qui serve un'idea, perché finora ogni misura sulle falsificazioni abili era sospetta.

L'artefatto documentato in [`cedar-inventory.md`](cedar-inventory.md) è un effetto di
**sessione**: tutte le autentiche sono di dicembre 2003, tutte le falsificate di gennaio
2004. Ne segue:

| Condizione | Composizione | Sessioni | Stato |
|---|---|---|---|
| positive | autentica–autentica | dic vs dic | **pulita** |
| negative casuali | autentica–autentica | dic vs dic | **pulita** |
| negative abili | autentica–falsificazione | dic vs gen | contaminata |

La condizione *positive contro negative casuali* è **libera dall'artefatto per
costruzione**: entrambe le immagini di ogni coppia vengono sempre dalla stessa sessione.
Ciò che aiuta lì è informazione sullo scrivente, non sullo scanner.

Esperimento C, colonna pulita:

| Comparatore | EER pulita | **AUC pulita** | EER contaminata |
|---|---|---|---|
| HOG su grigio | 0,028 | 0,995 | 0,177 |
| HOG su binaria | 0,038 | 0,995 | 0,192 |
| HOG su scheletro | 0,042 | 0,987 | 0,211 |
| **solo spessore del tratto** | **0,230** | **0,862** | 0,353 |
| **solo pressione** (intensità media nel tratto) | **0,258** | **0,832** | 0,368 |
| solo variabilità della pressione | 0,334 | 0,740 | 0,355 |

**Lo spessore da solo, senza nessuna informazione di forma, in una condizione dove
l'artefatto non può agire, vale AUC 0,862.** La pressione 0,832. Sono lontanissimi dal
caso.

Sono informazione reale sullo scrivente — quanto preme, che penna usa, quanto è fitto il
suo tratto — e le grandezze variano in modo sostanziale: spessore da 1,17 a 5,03 px,
intensità nel tratto da 0,518 a 0,827.

### Conseguenza

**Lo scheletro non sostituisce niente.** Resta come terza variante e come **controllo**:
la differenza fra piena e scheletro *misura* quanto una prestazione dipende dallo
spessore. Usarlo come rappresentazione principale butterebbe via un canale che vale, da
solo, AUC 0,862.

---

## Il limite che resta, e va dichiarato in relazione

Sulla condizione pulita possiamo fidarci di spessore e pressione. Ma quella condizione è
anche il caso **facile** — HOG ci arriva a 0,028, siamo al soffitto.

Sulle **falsificazioni abili**, cioè sul problema che conta, le due immagini vengono da
sessioni diverse. Lì un guadagno dovuto a spessore o intensità **non è attribuibile**:
può essere la mano del falsario che preme diversamente, o può essere lo scanner. Con
CEDAR non si separa.

**Esiste un esperimento che lo separa, ed è la Fase 7.** Se le firme del gruppo —
autentiche e falsificazioni reciproche — vengono acquisite in **una sola sessione**, con
la stessa penna, la stessa carta e la stessa scansione, quel dataset non ha alcun
confondimento. Diventa il test pulito di quanto spessore e pressione aiutino sulle
falsificazioni abili, cosa che CEDAR non può dire.

Da "esperimento bello da avere", la Fase 7 diventa il pezzo che chiude una domanda
aperta. Il protocollo di acquisizione va progettato con questo obiettivo esplicito.

---

## Che cosa cambia per le Fasi 4 e 5

**1. Tre varianti, nessuna scartata.** `images_gray.npy`, `images_bin.npy`,
`images_skel.npy`. Lo scheletro è un controllo, non la rappresentazione preferita.

**2. Vettore di feature diviso in blocchi**, con tre SVM separate:

| Blocco | Contenuto |
|---|---|
| forma | HOG, chamfer, profili di proiezione, momenti normalizzati |
| spessore, pressione e densità | frazione di inchiostro, spessore medio del tratto, intensità media e deviazione standard dentro il tratto, numero di componenti connesse |

Solo forma, solo spessore/pressione, entrambe. Il secondo blocco **va incluso**: vale da
solo AUC 0,862 dove l'artefatto non agisce. Non è un trucco da rimuovere, è una famiglia
di feature da dichiarare.

**3. La regola di scelta.** Fra due modelli si guarda l'**EER a densità appaiata**, non
solo quello aggregato. Un modello che vince in aggregato e perde lì non viene preferito.
È la regola che impedisce la scelta sbagliata: senza il controllo avremmo preso HOG per
il suo 0,125 aggregato senza accorgerci che un settimo di quel vantaggio svanisce quando
la densità non aiuta più.

**4. Allineare prima di confrontare.** Tre righe, due punti sulle abili. Per la CNN
corrisponde a un'augmentation di traslazione contenuta.

**5. Riportare sempre la colonna "pulita"** accanto a quella contaminata. È l'unica in
cui i numeri sono interpretabili senza riserve.

---

## Cosa è stato scartato

**Normalizzare le immagini a densità costante** (dilatazione o erosione verso uno spessore
target): distruggerebbe lo spessore invece di isolarlo. Lo scheletro fa la stessa cosa in
modo pulito e reversibile, perché la variante piena resta disponibile accanto.

---

## Nota di metodo: due conclusioni corrette strada facendo

Questo studio ha corretto sé stesso due volte, e vale la pena lasciarne traccia.

1. L'allarme iniziale — "la forma non aggiunge quasi nulla" — nasceva da un confronto fra
   aggregazioni diverse. A parità di aggregazione il divario era tre volte più grande.
2. La prima soluzione proposta — scheletrizzare per rimuovere la dipendenza dalla densità
   — avrebbe eliminato un canale che vale AUC 0,862. L'esperimento C l'ha ribaltata.

In entrambi i casi la correzione è arrivata da una misura, non da un ragionamento. È il
motivo per cui i controlli vanno integrati nel codice invece che eseguiti una volta: il
controllo a densità appaiata è in `evaluate()`, e i tre esperimenti sono in
`src/experiments/shape_diagnostics.py`, rieseguibili con un comando.

## Nota sulla varianza

IoU dà EER 0,220 sulle abili in validation e 0,296 in test. Su insiemi da 11 firmatari
scarti di questa entità sono normali: è la ragione per cui l'esperimento E5 ripeterà tutto
con tre seed diversi, e per cui due modelli distanti due o tre punti non vanno presentati
come distinguibili.
