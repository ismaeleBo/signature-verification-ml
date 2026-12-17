# Inventario di CEDAR — Fase 0

Verifica eseguita il 2026-11-25 sui file reali, non su data card o letteratura.
Tutti i numeri qui sotto sono **osservati**.

## Provenienza

| | |
|---|---|
| Fonte | `https://cedar.buffalo.edu/NIJ/data/signatures.rar` (sorgente canonica, progetto NIJ, University at Buffalo) |
| Dimensione archivio | 253.587.033 byte (242 MiB) |
| Formato | RAR v2.0 |
| SHA-256 | `f74b859352783b82399c1be48078b79ad637160ba11f16baf92911dd5568f4d6` |
| Estratto in | `data/raw/cedar/` — 248 MB |
| Estrattore | `bsdtar` / libarchive 3.7.4. **`p7zip` 17.05 non funziona**: risponde `Unsupported Method` e produce file vuoti |

## Contenuto

```
data/raw/cedar/signatures/
├── Readme.txt            196 byte, 2 righe di contenuto
├── full_org/   1320 immagini + Thumbs.db
└── full_forg/  1320 immagini + Thumbs.db
```

| Voce | Valore osservato | Atteso dal piano | Esito |
|---|---|---|---|
| Immagini totali | **2.640** | 2.640 | confermato |
| Firmatari distinti | **55** | 55 | confermato |
| Autentiche per firmatario | **24**, per tutti e 55 | 24 | confermato |
| Falsificate per firmatario | **24**, per tutti e 55 | 24 | confermato |
| Formato | PNG, 8 bit | — | — |
| Duplicati per contenuto (SHA-256) | **0** | assenti | confermato |
| File da 0 byte o corrotti | **0** immagini | assenti | confermato |
| File non-immagine | 3: `Readme.txt`, 2 × `Thumbs.db` | — | il loader filtra per estensione |

Schema dei nomi: `full_org/original_<firmatario>_<n>.png` e `full_forg/forgeries_<firmatario>_<n>.png`, con firmatario da 1 a 55 e `n` da 1 a 24. **L'identità del firmatario è nel nome del file**, che è la condizione su cui poggia tutta la formulazione a coppie.

## Dimensioni: molto variabili

1.937 dimensioni distinte su 2.640 immagini. Larghezza 264–888 px, altezza 145–816 px.

Conferma che il ritaglio al bounding box dell'inchiostro più il ridimensionamento con proporzioni conservate (Fase 1) non è un dettaglio ma un requisito: senza di esso la dimensione dell'immagine è un canale informativo spurio.

## Tipi PNG: diversi fra le due classi

| Cartella | Tipo PNG | Immagini |
|---|---|---|
| `full_org` | grayscale 8 bit | 1.248 |
| `full_org` | RGBA 8 bit | 72 |
| `full_forg` | **palette 8 bit** | 1.248 |
| `full_forg` | RGBA 8 bit | 72 |

Le 144 immagini RGBA appartengono a **tre soli firmatari — 29, 39 e 55** — per i quali sono RGBA tutte e 48 le immagini.

**Verificato che non è un artefatto nei pixel**: le palette delle falsificate hanno 256 voci e sono interamente in scala di grigi (`r == g == b`), quindi il palette è solo un contenitore diverso per gli stessi dati. Il canale alpha delle RGBA vale 255 su tutti i pixel di tutte le immagini controllate: **la trasparenza non è usata** e il canale si può scartare.

Conseguenza per il preprocessing: la conversione in scala di grigi deve gestire tre tipi PNG distinti. Con `PIL` basta `Image.open(p).convert('L')`, che li normalizza tutti.

## Il problema vero: le due classi vengono da due sessioni di digitalizzazione diverse

| Cartella | Data di modifica dei file |
|---|---|
| `full_org` (autentiche) | **dicembre 2003**, tutte le 1.320 |
| `full_forg` (falsificate) | **gennaio 2004**, tutte le 1.320 |

La separazione è perfetta: nessuna eccezione su 2.640 file. Autentiche e falsificate sono state acquisite in due sessioni distinte, e **la sessione è correlata al 100% con l'etichetta**.

Qualunque differenza sistematica fra le due sessioni — impostazioni dello scanner, carta, penna, illuminazione — è un indizio che predice l'etichetta senza avere niente a che fare con la scrittura. Su un campione di 12 immagini per classe si vede uno scostamento, con intervalli però largamente sovrapposti:

| | livelli di grigio distinti | % pixel scuri (<128) |
|---|---|---|
| autentiche | 163–188, mediana 174 | 0,62–6,77, mediana 1,22 |
| falsificate | 136–169, mediana 160 | 0,09–4,13, mediana 1,88 |

Il campione è troppo piccolo per concludere qualcosa: serve il controllo sull'intero dataset. Ma l'ipotesi va trattata come viva, non come esclusa.

**Perché riguarda anche la formulazione a coppie.** Le coppie positive sono autentica-autentica, cioè entrambe di dicembre. Le negative abili sono autentica-falsificazione, cioè dicembre contro gennaio. Un modello che imparasse a riconoscere "stessa sessione / sessione diversa" otterrebbe buoni risultati sulle negative abili senza sapere nulla di firme. Le negative casuali, invece, sono autentica-autentica fra firmatari diversi, quindi entrambe di dicembre: il confronto fra le prestazioni sui due tipi di negative aiuta a separare i due effetti.

**Due difese, entrambe già nel piano o da aggiungere**

1. La binarizzazione di Otsu della Fase 1 **scarta l'intensità assoluta**, che è il canale più probabile dell'artefatto. Era già prevista; ora ha una seconda motivazione da scrivere in relazione.
2. Nuovo esperimento di controllo da aggiungere alla Fase 6: addestrare un classificatore sulle **sole statistiche globali di intensità** (media, deviazione standard, numero di livelli distinti, densità di inchiostro), senza nessuna informazione di forma. Se separa autentiche da falsificate meglio del caso, quella è la dimensione dell'artefatto, misurata. Costa mezza giornata e vale una sezione della relazione.

## Licenza: da chiarire

`Readme.txt` dentro l'archivio esiste — 196 byte, datato 2 agosto 2007 — ma dice **solo
che cosa contengono le due cartelle**: 1320 falsificazioni e 1320 autentiche, 24 per
ciascuno dei 55 firmatari. Conferma i conteggi osservati e **non dichiara nessun termine
d'uso**. CEDAR nasce da un progetto finanziato dal NIJ statunitense presso la University at Buffalo, e i mirror che lo ridistribuiscono riportano licenza "unknown" o "other". Il dataset è usato in decine di pubblicazioni, incluso l'articolo di SigNet, il che è un precedente d'uso accademico ma non una licenza.

Da fare: cercare i termini sulla pagina del progetto NIJ e, se non si trovano, dichiarare in relazione la provenienza e l'assenza di una licenza esplicita, citando l'uso accademico consolidato.

## Esito

L'ipotesi su cui è costruito il piano è **confermata in ogni punto verificabile**: 55 firmatari, 24+24, identità nei nomi dei file, nessun duplicato, nessun file corrotto. Il punto di decisione della Fase 0 si chiude a favore di CEDAR: non serve ripiegare su ICDAR SigComp 2011 o BHSig260.

Resta un rischio metodologico nuovo e non previsto — la correlazione fra sessione di acquisizione ed etichetta — che non invalida il dataset ma va misurato e dichiarato.
