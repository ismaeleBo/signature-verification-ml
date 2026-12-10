# Fase 3 — Baseline a soglia

Eseguita il 2026-11-25. Codice: [`src/experiments/threshold_baselines.py`](../src/experiments/threshold_baselines.py),
metriche in [`src/evaluation/metrics.py`](../src/evaluation/metrics.py). Tabella completa:
[`phase3-baseline.csv`](phase3-baseline.csv).

**Nessun apprendimento.** Una distanza fra due immagini preprocessate e una soglia
scelta sul validation set. Serve a stabilire il pavimento: un modello che non batte una
soglia su una distanza non ha imparato niente, e saperlo *prima* di presentare una CNN
è ciò che distingue una relazione con un metro di giudizio da una che riporta numeri
senza riferimento.

È anche la prima volta che la catena gira da un capo all'altro — dati, coppie, punteggi,
soglia, metriche — al costo di mezza giornata invece che dopo aver addestrato una rete.

## Le distanze provate

| Nome | Definizione |
|---|---|
| `iou` | 1 − indice di Jaccard fra le maschere di inchiostro |
| `mad` | differenza media assoluta fra i pixel |
| `ink` | \|differenza di densità di inchiostro\| — una sola cifra per immagine |

`ink` è deliberatamente stupida: guarda **quanto** inchiostro c'è, non **dove**. È il
pavimento del pavimento.

Ogni distanza è stata provata sulle immagini binarie e su quelle in grigio normalizzato,
con tre regole di aggregazione dei 5 confronti query-riferimento (media, massimo, minimo):
15 combinazioni in tutto.

## Risultati

Le prime righe, ordinate per EER sulla condizione combinata:

| Distanza | Aggregazione | EER combinata | EER abili | EER casuali | AUC combinata |
|---|---|---|---|---|---|
| **iou su binarie** | **max** | **0,219** | **0,296** | **0,140** | **0,856** |
| iou su binarie | media | 0,272 | 0,315 | 0,186 | 0,831 |
| ink su binarie | media | 0,297 | 0,326 | 0,268 | 0,763 |
| ink su grigie | media | 0,316 | 0,349 | 0,273 | 0,765 |
| … | | | | | |
| mad su binarie | min | 0,435 | 0,474 | 0,421 | 0,571 |
| mad su grigie | min | 0,460 | 0,493 | 0,412 | 0,581 |

### La baseline migliore

IoU sulle binarie con aggregazione per massimo, soglia 0,0804 scelta su validation:

| Condizione | n | Accuratezza | F1 | FAR | FRR | EER | AUC |
|---|---|---|---|---|---|---|---|
| combinata | 737 | 0,784 | 0,677 | 0,222 | 0,201 | **0,219** | 0,856 |
| solo falsificazioni casuali | 473 | 0,877 | 0,852 | 0,061 | 0,201 | **0,140** | 0,932 |
| solo falsificazioni abili | 473 | 0,698 | 0,700 | 0,383 | 0,201 | **0,296** | 0,780 |

Matrice di confusione, condizione combinata:

| | predetto stessa mano | predetto mano diversa |
|---|---|---|
| **reale stessa mano** | 167 | 42 |
| **reale mano diversa** | 117 | 411 |

## Il pavimento che i modelli successivi devono battere

| Condizione | EER da battere |
|---|---|
| combinata | **0,219** |
| falsificazioni casuali | **0,140** |
| falsificazioni abili | **0,296** |
| a densità appaiata | **0,231** |

Il numero che conta è quello sulle **abili**: è il problema vero.

## Quattro cose che questi numeri dicono già

**1. La distinzione facile/difficile non era teorica.** EER 0,140 sulle casuali contro
0,296 sulle abili: lo stesso identico modello, sugli stessi firmatari, con un divario di
oltre due volte. Riportare un numero solo avrebbe nascosto quale dei due problemi il
sistema sta risolvendo. Giustifica da sola la scelta di valutare su tre condizioni
separate.

**2. L'aggregazione per massimo vince, ed è un risultato gratuito dell'esperimento E4.**
0,219 con il massimo contro 0,272 con la media e 0,325 con il minimo. Ha senso: per
accettare una firma basta che somigli molto a **uno** dei riferimenti registrati, non che
somigli discretamente a tutti. Vale la pena rifare il confronto sui modelli veri, ma la
direzione è chiara.

**3. IoU batte MAD di molto.** MAD è quasi al caso (EER 0,43, AUC 0,60). La differenza
media assoluta fra pixel è dominata da quanto inchiostro c'è e da disallineamenti residui;
IoU normalizza sull'unione e misura davvero una sovrapposizione.

**4. Attenzione a come si leggono queste righe.** A prima vista `ink` con la media
(0,326 sulle abili) sembra vicinissimo a IoU con il massimo (0,296). Il confronto però
mette ciascuno con la propria aggregazione migliore: **a parità di aggregazione** il
divario è di 7,4 punti sul test e di 18,4 su validation. Il confronto di forma sta
aggiungendo parecchio.

Che non si tratti di densità mascherata è verificato: nella colonna a densità appaiata
`ink` crolla a 0,429 e 0,502, cioè al caso, mentre IoU regge a 0,231. L'approfondimento
è in [`phase3-shape-diagnostics.md`](phase3-shape-diagnostics.md), che mostra anche come
comparatori più tolleranti al disallineamento — centroidi allineati, chamfer, HOG —
battano IoU in modo netto.

## Un controllo che è andato bene

La soglia scelta su validation (0,0804) cade praticamente sul punto di EER del test set,
come si vede in [`media/phase3-far-frr.png`](../media/phase3-far-frr.png). Validation e test
si comportano allo stesso modo, il che è un indizio che lo split per firmatario è coerente
e che gli 11 firmatari di validation sono rappresentativi degli 11 di test.

Non era scontato: con insiemi di 11 firmatari la varianza è reale, ed è il motivo per cui
l'esperimento E5 ripeterà tutto con tre seed diversi.

## Il test set

Aperto una volta, per produrre questa tabella. Tutte le soglie vengono da validation.
