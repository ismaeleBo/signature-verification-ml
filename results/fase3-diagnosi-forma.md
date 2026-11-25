# La forma non serve, o IoU la misura male?

Approfondimento della Fase 3, eseguito il 2026-11-25.
Codice: [`src/shape_check.py`](../src/shape_check.py). Dati: [`fase3-diagnosi-forma.csv`](fase3-diagnosi-forma.csv).

**Tutto su validation.** Il test set è stato aperto una volta in Fase 3 e non si riapre
per una diagnosi: sarebbe esattamente il riuso ripetuto del test che il piano elenca
fra le fonti di leakage.

## Prima di tutto: una correzione

Nel riassunto della Fase 3 avevo scritto che sulle falsificazioni abili `ink` arriva a
EER 0,326 contro lo 0,296 di IoU, "tre punti", concludendo che il confronto di forma
non stesse aggiungendo molto.

**Il confronto era sbagliato.** Mettevo `ink` con la *sua* aggregazione migliore (media)
contro IoU con la *sua* (massimo). A parità di aggregazione il quadro cambia:

| Confronto | `ink` | `iou` | Divario |
|---|---|---|---|
| test, aggregazione massimo | 0,370 | 0,296 | 7,4 punti |
| validation, aggregazione massimo | 0,404 | 0,220 | **18,4 punti** |

La forma sta aggiungendo parecchio. Il "rischio che il modello guardi solo la densità
globale" era la domanda giusta da porsi, ma i tre punti non erano la prova che quel
rischio si fosse realizzato.

## Il controllo che risolve la questione

Si valuta sul solo terzile di decisioni in cui le due immagini hanno **densità di
inchiostro quasi identica** (differenza ≤ 0,0068). Lì confrontare quanto inchiostro c'è
non può aiutare nessuno: chi regge sta usando come l'inchiostro è distribuito.

Sul test set, con il controllo ora integrato in `evaluate()`:

| Comparatore | EER combinata | EER a densità appaiata | Lettura |
|---|---|---|---|
| `ink` (massimo) | 0,333 | **0,502** | il caso: crolla, come deve |
| `ink` (media) | 0,297 | **0,429** | crolla |
| `iou` (massimo) | 0,219 | **0,231** | **regge**: un punto di differenza |

IoU non si stava appoggiando alla densità. Il controllo è ora una **condizione standard**
di `src/evaluation.py`: ogni modello dalla Fase 4 in poi la riporta senza che nessuno
debba ricordarsene.

## Ma IoU resta un cattivo strumento

Il problema vero è un altro: IoU pretende sovrapposizione **pixel-esatta** fra tratti
spessi pochi pixel, che una mano non riproduce mai identici. Due firme autentiche della
stessa persona, dopo ritaglio e ridimensionamento, restano disallineate di qualche pixel,
e IoU le punisce come se fossero diverse.

Comparatori più tolleranti, tutti su validation con aggregazione per massimo:

| Comparatore | EER comb | EER abili | EER casuali | AUC | **EER a densità appaiata** |
|---|---|---|---|---|---|
| `ink` — nessuna forma | 0,336 | 0,404 | 0,243 | 0,737 | 0,471 |
| `iou` | 0,171 | 0,220 | 0,091 | 0,909 | 0,162 |
| `iou` con centroidi allineati | 0,144 | 0,201 | 0,080 | 0,932 | **0,134** |
| `chamfer` | **0,130** | **0,186** | 0,049 | 0,933 | 0,187 |
| HOG, similarità coseno | **0,125** | 0,192 | **0,038** | **0,939** | 0,195 |

- **Allineare i centroidi** costa tre righe e guadagna 2 punti sulle abili. Il
  disallineamento era un costo reale, non un dettaglio.
- **Chamfer** dà credito parziale ai quasi-centri invece di azzerarli: 0,186 sulle abili,
  il migliore.
- **HOG** domina sulle casuali (0,038) ed è il migliore in aggregato. È anche
  l'anteprima della Fase 4, dove entra nel vettore di feature.

## Il risultato più interessante, e inatteso

Guardando l'ultima colonna, **la classifica si rovescia**. I due comparatori migliori in
aggregato sono i due che peggiorano di più quando la densità non può più aiutare:

| Comparatore | EER comb | EER dens. appaiata | Variazione |
|---|---|---|---|
| `iou` allineato | 0,144 | 0,134 | **migliora** |
| `iou` | 0,171 | 0,162 | **migliora** |
| `chamfer` | 0,130 | 0,187 | peggiora di 5,7 punti |
| HOG coseno | 0,125 | 0,195 | peggiora di 7,0 punti |

Ha una spiegazione meccanica: la distanza di chamfer è una media sui pixel di inchiostro,
quindi quanto inchiostro c'è entra nel punteggio; e il coseno fra HOG normalizza la
lunghezza complessiva ma non la quantità di tratto in ciascuna cella.

**Una cautela sulla lettura.** Il sottoinsieme a densità appaiata non è solo "senza
densità": è anche intrinsecamente **più difficile**, perché fra le negative trattiene
quelle che si somigliano di più. Parte del peggioramento è cambio di popolazione, non
dipendenza dalla densità. Il fatto che IoU *migliori* su un sottoinsieme più difficile,
mentre chamfer e HOG peggiorano, resta però un segnale: i due si appoggiano a qualcosa
che lì viene a mancare.

## Cosa cambia per le Fasi 4 e 5

1. **Il controllo a densità appaiata è ora standard** in `evaluate()`. Ogni modello lo
   riporta, e se un modello va forte in aggregato e male lì, lo sappiamo subito invece
   di scoprirlo all'esame.
2. **Allineare prima di confrontare.** Tre righe, due punti. Vale anche per la CNN, dove
   corrisponde a una augmentation di traslazione contenuta.
3. **`ink` resta in tabella** come pavimento senza forma. È il termine di paragone che
   rende leggibile ogni altro numero.
4. **Nel vettore di feature della Fase 4**, le feature di densità vanno tenute — sono
   segnale legittimo, non un trucco — ma servirà un'**ablation** che le rimuove, per
   dichiarare quanta parte del risultato dipende da loro.
5. **HOG e chamfer entrano come feature**, non come modello: già da soli battono IoU in
   aggregato, e una SVM che li combina con le feature geometriche dovrebbe fare di più.

## Nota sulla varianza

IoU dà EER 0,220 sulle abili in validation e 0,296 in test. Cinquanta decisioni di
differenza su insiemi da 11 firmatari producono scarti di questa entità: è la ragione
per cui l'esperimento E5 ripeterà tutto con tre seed diversi, e per cui due modelli
distanti due o tre punti non andranno presentati come distinguibili.

---

# La soluzione

Il controllo a densità appaiata *rileva* il problema. Non lo risolve. Quello che segue
è il rimedio, con i numeri che lo giustificano.

## Primo: qual è esattamente l'obiettivo

Non eliminare la dipendenza dalla densità. Sarebbe sbagliato, perché **la densità non è
un trucco**: l'artefatto di acquisizione è già stato rimosso in Fase 1 (un classificatore
cieco alla forma, su immagini binarie, sta a 0,501, cioè al caso). Quello che resta è
informazione legittima sullo scrivente — quanto preme, che penna usa, quanto è fitto il
suo tratto.

L'obiettivo è: **sapere quanta parte del risultato viene dalla densità, e assicurarsi che
il modello non sia solo quella.**

## Correzione: lo spessore è segnale vero, non va rimosso

> Scritto dopo una verifica successiva, che ha ribaltato la conclusione di questa sezione.
> Quanto segue sullo scheletro resta valido come **misura**; non va letto come un invito
> a sostituire la rappresentazione.

L'artefatto di acquisizione è un effetto di **sessione**: tutte le autentiche sono di
dicembre 2003, tutte le falsificate di gennaio 2004. Ne segue una proprietà utile:

| Condizione | Composizione | Sessioni | Stato |
|---|---|---|---|
| positive | autentica–autentica | dic vs dic | **pulita** |
| negative casuali | autentica–autentica | dic vs dic | **pulita** |
| negative abili | autentica–falsificazione | dic vs gen | contaminata |

La condizione *positive contro negative casuali* è quindi **libera dall'artefatto per
costruzione**: entrambe le immagini di ogni coppia vengono sempre dalla stessa sessione.
Lì si può misurare onestamente se spessore e pressione portano informazione sullo
scrivente.

Su validation, con aggregazione per massimo:

| Comparatore | EER condizione pulita | AUC pulita | EER condizione contaminata |
|---|---|---|---|
| HOG su grigio | **0,028** | 0,995 | 0,178 |
| HOG su binaria | 0,038 | 0,995 | 0,192 |
| HOG su scheletro | 0,042 | 0,987 | 0,211 |
| **solo spessore del tratto** | **0,230** | **0,862** | 0,353 |
| **solo pressione** (intensità media dentro il tratto) | **0,258** | **0,832** | 0,368 |
| solo variabilità della pressione | 0,334 | 0,740 | 0,355 |

Lo spessore **da solo**, senza nessuna informazione di forma e dove l'artefatto non può
agire, raggiunge EER 0,230 e AUC 0,862. La pressione da sola 0,258 e 0,832. Sono lontani
dal caso: **sono informazione reale sullo scrivente**, non scanner.

Spessore e pressione variano in modo sostanziale fra le immagini — spessore da 1,17 a
5,03 px, intensità media nel tratto da 0,518 a 0,827 — e quella variazione è in buona
parte la mano, non la macchina.

**Conseguenza: lo scheletro non sostituisce niente.** Resta come terza variante e come
controllo: la differenza fra piena e scheletro *misura* quanto una prestazione dipende
dallo spessore. Usarlo come rappresentazione principale butterebbe via un canale che
vale, da solo, AUC 0,862.

### Il limite che resta, e che va dichiarato

Sulla condizione pulita possiamo fidarci di spessore e pressione. Sulle **falsificazioni
abili** — cioè sul problema che conta — le due immagini vengono da sessioni diverse, e
lì un guadagno dovuto a spessore o intensità **non è attribuibile**: può essere la mano
o può essere lo scanner. Con CEDAR non si separa.

Esiste però un esperimento che lo separa, ed è già in programma: la **Fase 7**, le firme
raccolte dal gruppo. Se autentiche e falsificazioni reciproche vengono acquisite **in una
sola sessione**, quel piccolo dataset non ha alcun confondimento, e diventa il test pulito
di quanto spessore e pressione aiutino sulle falsificazioni abili. Vale la pena progettare
l'acquisizione con questo obiettivo esplicito: stessa penna, stessa carta, stessa
scansione, tutto in una volta.

## La scheletrizzazione come misura

La densità di inchiostro in una firma binaria è *lunghezza del tratto × spessore del
tratto*. Lo spessore misurato su CEDAR ha mediana **2,08 px** e varia da 1,17 a 5,03:
quattro volte fra un'immagine e l'altra. È il canale fisico su cui chamfer e HOG si
appoggiano.

Scheletrizzando, lo spessore diventa 1 px ovunque e resta solo la geometria.

| Variante | Comparatore | EER combinata | EER abili | EER a densità appaiata | Scarto |
|---|---|---|---|---|---|
| piena | chamfer | **0,130** | 0,186 | 0,187 | +0,057 |
| piena | HOG coseno | **0,125** | 0,192 | 0,195 | +0,071 |
| **scheletro** | chamfer | 0,145 | 0,201 | **0,179** | **+0,034** |
| **scheletro** | HOG coseno | 0,144 | 0,211 | **0,179** | **+0,035** |

Lo scheletro **dimezza la dipendenza** (+0,071 → +0,035) e **migliora l'EER a densità
appaiata** (0,195 → 0,179), che è la misura onesta della capacità di confrontare forme.

Costa 1,5–2 punti in aggregato. Non è un difetto del metodo: è la prova che lo spessore
*conteneva* informazione vera sullo scrivente, non solo rumore. Togliendolo si perde
qualcosa di reale.

## La ricetta per le Fasi 4 e 5

**1. Tre varianti, nessuna scartata.** `images_gray.npy`, `images_bin.npy`,
`images_skel.npy` sono tutte prodotte dal preprocessing. Lo scheletro è un **controllo**,
non la rappresentazione preferita: la differenza fra piena e scheletro quantifica quanta
prestazione viene dallo spessore, che è un canale legittimo da AUC 0,862 e non va
eliminato.

**2. Vettore di feature diviso in blocchi.** In Fase 4 le feature si separano in:

| Blocco | Contenuto |
|---|---|
| forma | HOG, chamfer, profili di proiezione, momenti normalizzati |
| densità, spessore e pressione | frazione di inchiostro, spessore medio del tratto, intensità media e deviazione standard dentro il tratto, numero di componenti |

Il secondo blocco **va incluso**: misurato dove l'artefatto non può agire, vale da solo
EER 0,230. Non è un trucco da rimuovere, è una famiglia di feature da dichiarare.

Si addestrano **tre SVM**: solo forma, solo densità, entrambe. Quella su sola densità è
il pavimento onesto; quella su sola forma è il risultato di forma; quella completa è il
modello pratico. Tre righe di tabella invece di una, e il contributo diventa esplicito
invece che nascosto.

**3. La regola di scelta, che è la parte che risolve davvero.** Fra due modelli candidati
si sceglie guardando **l'EER a densità appaiata**, non quello aggregato. Un modello che
vince in aggregato e perde lì non viene preferito.

Senza questa regola, i punti 1 e 2 producono solo informazione. È il punto 3 che impedisce
la scelta sbagliata — e senza il controllo avrei scelto HOG per il suo 0,125 aggregato
senza accorgermi che un settimo di quel vantaggio svanisce quando la densità non aiuta più.

**4. Allineare prima di confrontare.** Tre righe, due punti sulle abili. Per la CNN
corrisponde a un'augmentation di traslazione contenuta.

## Cosa NON faccio, e perché

**Non normalizzo le immagini a densità costante** (dilatazione o erosione verso uno
spessore target). Distruggerebbe lo spessore come segnale invece di isolarlo, e lo
spessore è informazione reale sullo scrivente. Lo scheletro fa la stessa cosa in modo
pulito e reversibile: la variante piena resta disponibile accanto.
