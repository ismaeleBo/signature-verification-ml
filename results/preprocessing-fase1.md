# Fase 1 — preprocessing e split

Eseguita il 2026-11-25. Codice: [`src/data/preprocessing.py`](../src/data/preprocessing.py),
[`src/data/splits.py`](../src/data/splits.py), [`src/experiments/acquisition_artifact.py`](../src/experiments/acquisition_artifact.py),
[`src/experiments/preprocessing_figures.py`](../src/experiments/preprocessing_figures.py).

## Il problema che questa fase doveva risolvere

L'inventario di Fase 0 ha trovato che le 1.320 autentiche sono state digitalizzate a
dicembre 2003 e le 1.320 falsificate a gennaio 2004, senza eccezioni: la sessione di
scansione è correlata al 100% con l'etichetta.

**Quanto pesava.** Un Random Forest addestrato su feature *deliberatamente cieche alla
forma* — solo statistiche globali di intensità, geometria e dimensione del file, niente
che descriva il tratto — validato in GroupKFold sui firmatari:

| Insieme di feature | Accuratezza | AUC |
|---|---|---|
| Tutte (15 feature) | **1,000** | 1,000 |
| Solo intensità (10) | **1,000** | 1,000 |
| Solo geometria e byte del file (5) | 0,760 | 0,836 |
| **Solo la media dei pixel (1 feature)** | **0,973** | **0,990** |
| Solo il numero di livelli di grigio distinti (1) | 0,833 | 0,877 |

Il caso vale 0,500. **Un singolo numero — la luminosità media dell'immagine — separa
autentiche da falsificate al 97,3%.** Su CEDAR grezzo si può "risolvere" il problema
senza guardare la scrittura.

> **Una qualificazione aggiunta e poi ritirata.** Il 2026-12-04 avevamo scritto qui che
> la binarizzazione **non** elimina l'artefatto, perché un ResNet sulle *stesse* maschere
> binarie predice l'etichetta da una firma sola al 65,7%. Il 2026-12-05, rileggendo
> l'esperimento, la conclusione è risultata sbagliata: quel ResNet **vede la forma**, e in
> CEDAR una feature di forma può predire autentica/falsificata vedendo i tratti della
> falsificazione, non lo scanner. Il test di questa pagina è valido proprio perché le sue
> feature sono **cieche alla forma per costruzione** — invarianti a ogni permutazione dei
> pixel — e quindi un'accuratezza sopra il caso non può venire dalla scrittura. Il test
> col ResNet non ha quel requisito, e non separa le due cause.
>
> Resta quindi la lettura originale, con la precisione che il requisito impone: **sulle
> immagini binarizzate l'artefatto è invisibile alle statistiche globali di intensità**.
> Se sopravviva nella forma del tratto, con CEDAR non si può sapere. Percorso completo in
> [`resnet-congelato.md`](resnet-congelato.md), sezione *Il percorso*.

Fonte: [`artefatto-sottoinsiemi.csv`](artefatto-sottoinsiemi.csv), prodotto da
[`src/experiments/acquisition_artifact.py`](../src/experiments/acquisition_artifact.py) insieme alla tabella per stadio più
sotto. Tutti e cinque i sottoinsiemi usano lo stesso classificatore, gli stessi fold e lo
stesso seed, quindi le righe si confrontano fra loro.

> **Questa tabella era il debito aperto numero 1**, chiuso il 2026-12-04. Fino a quella
> data i cinque numeri venivano da un'esecuzione esplorativa e nessuno script committato
> li rigenerava: il 97,3% era il numero più efficace del documento e l'unico non
> riproducibile. Rieseguendoli dallo script si ritrovano **identici alla terza cifra**,
> compreso 0,9731 per la sola media e 0,8355 di AUC per la sola geometria. Ora si possono
> citare in relazione senza riserve.

Una lettura in più, dalla colonna delle feature più usate: quando il classificatore ha
tutte e dieci le statistiche di intensità non si appoggia alla media (importanza 0,073) ma
ai **percentili** — `p75` 0,256, `p95` 0,232, `p50` 0,210. La media da sola basta al
97,3%, ma avendo scelta il modello preferisce descrittori più fini della stessa cosa: la
distribuzione di luminosità lasciata dallo scanner.

La causa si vede a occhio in [`media/artefatto-istogrammi.png`](../media/artefatto-istogrammi.png):
il picco della carta sta intorno a 240 per le autentiche e a 255 per le falsificate.
Due impostazioni di scanner diverse.

## La catena di preprocessing

Ogni operazione è calcolata **sulla singola immagine**, mai su statistiche del dataset.
È questa la proprietà che impedisce a una differenza fra le due sessioni di sopravvivere.

| | Operazione | Cosa neutralizza |
|---|---|---|
| 1 | scala di grigi (`convert('L')`) | i tre tipi PNG presenti: grayscale, palette, RGBA |
| 2 | soglia di **Otsu per-immagine** | luminosità e contrasto assoluti dello scanner |
| 3 | rimozione dei blob < 16 px e delle **linee di bordo** | granelli e righe lasciate dallo scanner |
| 4 | ritaglio al bounding box dell'inchiostro | il margine di carta, variabile |
| 5 | ridimensionamento a 128×256 con proporzioni conservate e padding | le 1.937 dimensioni originali distinte |
| 6 | normalizzazione per-immagine fra carta e cuore del tratto | ciò che resta dell'intensità assoluta |

Uscite in `data/processed/`: `images_gray.npy`, `images_bin.npy` e `images_skel.npy`
(scheletro a 1 px, aggiunto dopo la diagnosi di Fase 3), tutti `(2640, 128, 256)` uint8,
più `manifest.csv` con una riga per immagine
(firmatario, etichetta, dimensioni originali, soglia di Otsu, frazione di inchiostro,
dimensioni del ritaglio, componenti connesse, avvisi).

### Linee di bordo

Il controllo visivo ha mostrato righe sottili di scansione contate come inchiostro, che
allargavano il bounding box all'intera immagine. Vengono rimosse le componenti che toccano
il bordo, spesse al massimo 5 px e lunghe almeno l'80% del lato: nessuna penna produce un
segmento rettilineo di quella forma. Il criterio è volutamente stretto per non tagliare
svolazzi lunghi.

Riguarda **10 immagini su 2.640**, di cui **8 falsificate**: poche, ma correlate con
l'etichetta, quindi da togliere.

Il ritaglio trattiene in mediana il 46% dell'area per le autentiche e il 54% per le
falsificate. Le 75 immagini in cui trattiene più del 90% sono state ispezionate una per
una: in quelle la firma riempie davvero il foglio, il bounding box è corretto.

## Risultato: quanto artefatto resta

Stesso esperimento, sulle immagini preprocessate:

| Stadio | Accuratezza | AUC | Lettura |
|---|---|---|---|
| **raw** — originali | 1,000 | 1,000 | il problema, per intero |
| **gray** — preprocessate, grigio normalizzato | 0,729 | 0,792 | la maggior parte è andata, ma resta un canale |
| **bin** — preprocessate, binarizzate | **0,501** | 0,494 | **esattamente il caso: artefatto invisibile a queste feature** |

Dati completi in [`artefatto-acquisizione.csv`](artefatto-acquisizione.csv).

### Decisione progettuale che ne segue

**La variante binaria diventa la rappresentazione principale.** La grigia, pur
normalizzata per-immagine, lascia disponibile una scorciatoia da 0,729 di accuratezza,
e un modello addestrato su quella potrebbe arrivare a buoni numeri senza imparare niente
di scrittura.

Sul residuo della variante grigia serve onestà: le feature che sopravvivono sono i
percentili di intensità e la frazione di inchiostro, e **non possiamo separare** quanta
parte sia artefatto di scanner residuo e quanta sia segnale legittimo — un falsario che
esita e preme di più produce davvero più inchiostro. L'esperimento non distingue le due
cose, quindi la scelta prudente è la binaria come riferimento, con la grigia riportata
come confronto e questo limite dichiarato in relazione.

Costo della scelta: la binaria butta via la texture del tratto, che per le falsificazioni
abili è informazione reale. Il confronto fra le due varianti nella tabella dei modelli
misurerà quanto costa, invece di assumerlo.

## Split per firmatario

Seed 42, salvato in `data/splits/split_seed42.json`.

| | Firmatari | |
|---|---|---|
| train | 33 | 1.584 immagini |
| val | 11 | 528 immagini: 55 riferimenti, 209 query autentiche, 264 falsificate |
| test | 11 | 528 immagini: 55 riferimenti, 209 query autentiche, 264 falsificate |

Coppie generabili nel training, da costruire in Fase 2 **dentro** l'insieme:

| Tipo | Numero |
|---|---|
| positive (autentica-autentica, stesso firmatario) | 9.108 |
| negative abili (autentica-falsificazione, stesso firmatario) | 19.008 |
| negative casuali (autentica-autentica, firmatari diversi) | 304.128 |

Val e test danno **737 decisioni** ciascuno — 209 positive, 264 negative abili, 264
negative casuali — ognuna aggregando 5 confronti con i riferimenti registrati: **3.685
confronti a coppie** per insieme. I conteggi definitivi sono quelli della Fase 2, in
[`conteggi-coppie.csv`](conteggi-coppie.csv).

Le **473** decisioni che compaiono nelle tabelle della Fase 3 non sono in contraddizione:
sono le decisioni di **una singola condizione** (209 positive più 264 negative di un solo
tipo), non il totale.

Tutte le asserzioni del protocollo passano: nessun firmatario in due insiemi, nessuna
immagine in due insiemi, tutti i 55 firmatari coperti, nessun riferimento usato anche
come query. Le asserzioni restano nel codice consegnato.

## Figure prodotte

- [`media/preprocessing-prima-dopo.png`](../media/preprocessing-prima-dopo.png) — 12 firme originali e la loro uscita normalizzata
- [`media/artefatto-istogrammi.png`](../media/artefatto-istogrammi.png) — distribuzione delle intensità per classe, prima e dopo
- [`media/dimensioni-originali.png`](../media/dimensioni-originali.png) — i 1.937 formati distinti

## Ambiente

Miniforge (BSD-3, canale conda-forge) invece di Anaconda, per non vincolarsi ai termini
di servizio di Anaconda. Ambiente `signature-verification` da
[`environment.yml`](../environment.yml): Python 3.10.22, numpy 2.2.6, scipy 1.15.2,
pandas 2.3.3, scikit-learn 1.7.2, scikit-image 0.25.2, pillow 12.0.0, torch 2.13.0,
torchvision 0.28.0. **MPS disponibile**: la CNN della Fase 5 può usare la GPU del Mac.

`conda init` non è stato eseguito, quindi il profilo shell è intatto. Per attivare
l'ambiente: `conda init zsh` una volta, oppure
`conda run -n signature-verification <comando>`.
