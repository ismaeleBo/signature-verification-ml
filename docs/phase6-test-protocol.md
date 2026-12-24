# Fase 6 — protocollo dell'apertura del test

Scritto e approvato il 2026-12-23, **prima di aprire il test**. Il test si apre una volta
sola (regola 5 di [`CLAUDE.md`](../CLAUDE.md)). Questo documento fissa adesso tre cose:
- quali modelli vanno al test, con quali soglie e quali confronti;
- quali esperimenti di metodo si fanno;
- in che ordine si lavora.

Così niente di tutto questo si sceglie dopo aver visto i numeri. Il documento raccoglie le
decisioni che le fasi precedenti hanno rimandato «al protocollo della Fase 6» e chiude
quelle rimaste aperte. Ciò che cambia dopo l'approvazione va in *Deviazioni*, con la data e
il motivo.

**In breve:**
- le 737 decisioni di test si aprono una volta sola, con dieci modelli già fissati e le
  soglie scelte su validation;
- si leggono quattro confronti decisi adesso;
- si fanno due esperimenti: E4 (numero di riferimenti) ed E5 (tre split, solo i metodi
  senza apprendimento);
- non si addestra più niente.

La spiegazione passo per passo, e che cosa è cambiato rispetto al piano iniziale, è nella
[Fase 6 del piano](implementation-plan.md#fase-6--apertura-del-test-ed-esperimenti-di-metodo).
Questo documento contiene le regole esatte.

## Che cosa vuol dire aprire il test una volta

- **Ogni misura sul test è elencata qui prima della prima misura.** Nessun risultato di
  test cambia un modello, una soglia, un'aggregazione, un seed o la lista dei confronti.
- **Una misura non prevista qui si può fare, ma si scrive come *post hoc*.** Va in una
  sezione a parte, e non entra né nella tabella principale né nelle conclusioni.
- **Un errore di codice trovato dopo l'apertura si corregge in un commit separato**, con un
  test di regressione. Si rimisura, e si riportano in *Deviazioni* sia il numero sbagliato
  sia quello corretto.
- **I modelli vanno al test come sono, e da qui non si addestra più niente.** Niente
  riaddestramento su training e validation insieme, e niente modelli nuovi per gli
  esperimenti. Contro il riaddestramento c'è un motivo preciso: le soglie si scelgono su
  validation, e un modello che avesse visto anche validation non avrebbe più una soglia
  scelta su firmatari nuovi. Il prezzo sono 11 firmatari in meno nell'addestramento, e si
  dichiara.
- **Il test non è vergine.** È stato aperto in Fase 3, quando il piano lo prevedeva, per i
  soli metodi senza apprendimento ([`project-context.md`](project-context.md), *Una sola
  eccezione*). Le scelte successive sono state fatte su validation, ma il gruppo conosceva
  quei numeri: va fra i limiti. Anche E6, in Fase 1, ha usato le immagini di tutte le 55
  persone, comprese quelle di test ([`acquisition_artifact.py`](../src/experiments/acquisition_artifact.py),
  cross validation sui firmatari). Non misurava un modello, ma lo scanner; ha però
  contribuito alla scelta delle maschere binarie.

## Che cosa va al test

La lista è chiusa. L'aggregazione è il massimo per tutti tranne la SVM (decisione 6), e
nessuna si riapre. Per le reti la tabella principale usa la **3070**: è l'unica macchina
su cui tutte e tre le famiglie di reti hanno tre seed.

| # | Modello | Aggregazione | Dove, con quali seed | Da dove viene |
|---|---|---|---|---|
| 1 | Soglia sul coseno di HOG, immagini centrate | massimo | Mac, senza addestramento | il pavimento della Fase 4 ([`phase4-svm.md`](../results/phase4-svm.md)) |
| 2 | ResNet-18 pre-addestrata, coseno fra gli embedding | massimo | 3070 e Mac, senza addestramento: devono coincidere | il miglior uso della ResNet su validation ([`finetuned-resnet.md`](../results/finetuned-resnet.md), *Conclusione sulla ResNet*) |
| 3 | CNN a pesi casuali, coseno fra gli embedding | massimo | 3070, seed 42, 1042, 2042 | richiesta in [`phase5-cnn.md`](../results/phase5-cnn.md), *Che cosa cambia per la Fase 6* |
| 4 | **Random Forest su entrambi i blocchi** | massimo | Mac, modello salvato | il modello principale (decisione 12) |
| 5 | SVM su entrambi i blocchi | media | Mac, modello salvato | il modello del programma del corso (decisione 12); aggregazione scelta su validation |
| 6 | Random Forest senza le due colonne di pressione | massimo | Mac, modello salvato | il controllo a parità d'informazione con le reti (decisione 19) |
| 7 | CNN da zero | massimo | 3070, seed 42, 1042, 2042 | tutti e tre i seed, nessuno scelto su validation ([`phase5-cnn.md`](../results/phase5-cnn.md)) |
| 8 | ResNet-18 fine-tunata, v1 | massimo | 3070, tre seed | il suo [protocollo](finetuned-resnet-protocol.md) la manda al test con i tre seed |
| 9 | ResNet-18 in due fasi, modello finale | massimo | 3070, tre seed | esplorativa ([protocollo](two-stage-resnet-protocol.md)): si riporta accanto alla v1, mai al suo posto |
| 10 | CNN da zero, controllo di piattaforma | massimo | Mac, tre seed | in righe separate, mai mescolate a quelle della 3070 |

**Non vanno al test**, e perché:

- **la Random Forest sul solo blocco forma e le SVM su un blocco solo**: sono ablation, e
  la loro domanda è chiusa su validation. La Random Forest sul solo blocco forma, poi, vede
  meno delle reti, quindi non è il controllo alla pari;
- **la sola testa della variante in due fasi**: è un sottoprodotto dell'addestramento, e
  su validation è peggiore del coseno in 23 confronti su 24;
- **il primo tentativo della CNN, senza BatchNorm, e i modelli con HOG completo**: sono
  superati dalle decisioni 17 e 9;
- **le due ResNet fine-tunate sul Mac**: lì non sono state addestrate.

## Soglie e metriche

- **Una soglia per modello e per seed, scelta su validation.** È quella che rende minimo
  (FAR + FRR) / 2 sulle 737 decisioni di validation, nella condizione combinata, con
  l'aggregazione del modello (`pick_threshold` in
  [`metrics.py`](../src/evaluation/metrics.py)). Si applica invariata a tutte le condizioni
  del test, perché un sistema reale non sa se ha davanti una falsificazione abile o la
  firma di un'altra persona.
- **L'unità è la decisione per query.** Una decisione chiede se una firma (la query) è
  della persona dichiarata. La query si confronta con i 5 riferimenti registrati di quella
  persona, e i 5 punteggi diventano uno solo con l'aggregazione. Sul test le decisioni sono
  737, con 3.685 confronti:
  - 209 su firme autentiche;
  - 264 su falsificazioni abili;
  - 264 su firme di altri firmatari.

  I conteggi sono in [`pair-counts.csv`](../results/pair-counts.csv).
- **Le condizioni sono le quattro di validation**: combinata, pulita, abili e a densità
  appaiata, cioè E2 ed E7 del piano. La densità appaiata è il terzo delle decisioni di test
  con il divario d'inchiostro più piccolo. Si calcola sulle decisioni di test, come su
  validation: definisce il sottoinsieme, non stima un parametro.
- **Senza soglia** si riportano EER e AUC per condizione.
- **Alla soglia di validation** si riportano FAR, FRR, HTER, accuratezza, precisione,
  richiamo, F1 e la matrice di confusione. La differenza fra questo HTER e l'EER del test
  misura quanto costa portare la soglia su firmatari nuovi.
- **Accanto a ogni riga di test va la stessa riga di validation.** Per i modelli scelti su
  validation ci aspettiamo un test peggiore: è l'ottimismo della selezione. Con 11
  firmatari diversi per insieme, però, la differenza mescola anche la difficoltà dei
  firmatari, e non la separiamo.
- **Per le reti** si dà un valore per seed, poi la media e la deviazione standard sui tre
  seed.

## Confronti

Si usa il bootstrap appaiato sugli 11 firmatari di test, come nelle Fasi 4 e 5
([`bootstrap.py`](../src/evaluation/bootstrap.py)):
- 2.000 repliche, seed 42;
- l'intervallo al 95% della differenza di EER.

Per le reti si fa un bootstrap per seed, e si contano i seed per esito.

**Confronti primari**, uno per ciascuna domanda della relazione:

| # | Confronto | Domanda |
|---|---|---|
| C1 | Random Forest (4) contro coseno di HOG (1) | imparare dalle feature batte il miglior metodo senza apprendimento? |
| C2 | Random Forest (4) contro Random Forest senza pressione (6) | quanto pesano le due colonne calcolate sul grigio? |
| C3 | CNN (7) contro Random Forest senza pressione (6) | con la stessa informazione, una rete impara meglio delle feature scritte a mano? |
| C4 | CNN (7) contro ResNet pre-addestrata, coseno (2) | con 33 firmatari, conviene imparare da zero o usare una rete pre-addestrata senza addestrarla? |

**La lettura di C2 è fissata adesso.** Nella condizione pulita tutte le immagini vengono
dalla sessione di dicembre 2003. Lì la pressione può aiutare solo distinguendo gli
scriventi:
- **un contributo nella condizione pulita** dice che la pressione è un tratto della mano;
- **un contributo solo sulle abili** è compatibile con due spiegazioni: la mano del
  falsario o la sessione di scansione. CEDAR non le separa: è la domanda della Fase 7.

**Confronti secondari.** Si riportano senza conclusioni proprie:
- SVM contro Random Forest;
- v1 e variante contro la ResNet pre-addestrata;
- CNN contro la stessa rete a pesi casuali;
- CNN sulla 3070 contro la CNN sul Mac.

**Nessuna correzione per confronti multipli.** I confronti primari sono 4 per 4 condizioni,
cioè 16 intervalli. Anche senza nessuna differenza vera, non sarebbe sorprendente che uno
escludesse lo zero per caso. Un solo intervallo al limite non regge una conclusione, e lo
scriviamo.

## Esperimenti di metodo

E2 ed E7 sono già dentro le condizioni, ed E6 è stato fatto in Fase 1. Si fanno E4 ed E5.
E1 ed E3 non si fanno (sezione sotto).

### E4 — Numero di riferimenti e regola di aggregazione

Si fa nella stessa esecuzione dell'apertura, solo con EER e AUC, senza soglia. Riguarda tre
modelli: il coseno di HOG (1), la Random Forest (4) e la CNN (7).

**La domanda.** Il sistema registra 5 firme per persona, e resta così: è un compromesso fra
il costo della registrazione e la qualità. E4 misura quanto migliorerebbe con più firme
registrate, e quanto perderebbe con meno.

- **Riferimenti**: k = 1, 3, 5, 7, 10, annidati. Per ogni firmatario di test c'è una lista
  fissa di 10 autentiche: i 5 riferimenti ufficiali più 5 autentiche estratte con seed 42
  dalle query. Con k riferimenti si usano le prime k. Oltre 10 non si va: ogni persona ha
  24 autentiche, e una firma usata come riferimento non può fare anche da query.
- **Query**: sono le stesse per ogni k:
  - le 14 autentiche che non sono mai riferimento;
  - le 24 falsificazioni;
  - tante firme di altri firmatari quante le falsificazioni, estratte fra le loro 14 query.
- **Aggregazione**: media, massimo e minimo, per ogni k.
- **Quanto aiutano più firme**: bootstrap appaiato sui firmatari, come per i confronti
  principali, della differenza di EER fra k = 7 e k = 5 e fra k = 10 e k = 5, con
  l'aggregazione della tabella principale. Per la CNN, un bootstrap per seed.

**Da E4 non si sceglie niente**: né k né l'aggregazione della tabella principale cambiano.
Con k = 5 le decisioni sono diverse da quelle della tabella principale, perché le autentiche
sono 14 per firmatario invece di 19. I due numeri quindi non coincidono, e non devono.

### E1 ed E3 — non si fanno

Il 2026-12-23 abbiamo deciso di non farli:
- **E1** misurerebbe quanto migliora, falsamente, un modello che ha già visto le persone
  del test. Richiede di addestrare modelli nuovi, e la differenza fra un modello con e senza
  leakage non è una domanda che ci interessa;
- **E3**, firmatari visti contro non visti, era confluito in E1, e cade con lui.

**Che cosa resta sul leakage**, già fatto e citabile in relazione:
- lo split per firmatario, verificato dalle asserzioni della Fase 2;
- il confronto controllato della Fase 4 sui fold della cross validation
  ([`consolidated-results.md`](../results/consolidated-results.md) §7). Ha dato +0,0072 di
  AUC in combinata, con t appaiato 2,17 su 4 gradi di libertà; sulle abili il t era 1,86,
  che non esclude lo zero.

### E5 — Tre split, senza addestrare niente

Da qui non si addestrano modelli nuovi. E5 si limita quindi ai due metodi che non imparano
niente: il coseno di HOG (1) e il coseno della ResNet pre-addestrata (2). Si fanno due
split nuovi, con seed 1042 e 2042; i loro file portano `split1042` e `split2042`, per non
confonderli con i seed di addestramento. Su ciascuno:
- si sceglie la soglia sulla sua validation;
- si misura sul suo test, una volta.

**Che cosa dice.** Quanto si sposta il risultato dello stesso metodo cambiando solo le
persone che finiscono nel test. È la misura diretta di quanto pesa il caso con 11
firmatari, e serve a leggere la tabella principale: due modelli che distano meno di questo
spostamento non si distinguono.

**Che cosa non dice.** Per i modelli che imparano (Random Forest, SVM, reti), cambiare
split vuol dire anche addestrarsi su persone diverse, e senza riaddestrarli questa parte non
si misura. Per loro restano due misure dell'incertezza:
- gli intervalli del bootstrap sui firmatari;
- per le reti, i tre seed.

Va fra i limiti.

- **Che cosa si riporta**: per ogni metodo e condizione, il valore di ogni split, poi la
  media e la deviazione standard fra i tre split.
- **Aggregazione**: il massimo, come nella tabella principale.
- **Costo**: pochi minuti sul Mac.

## Analisi degli errori

La regola si fissa adesso, perché non si scelgano gli esempi più comodi. Riguarda la Random
Forest (4) e la CNN (7, seed 42), alla soglia di validation, sulla condizione combinata del
test. Si mostrano:
- le 3 falsificazioni abili accettate con il punteggio più alto;
- le 3 firme di altri firmatari accettate con il punteggio più alto;
- le 3 autentiche rifiutate con il punteggio più basso.

Se gli errori di un tipo sono meno di 3, si mostrano tutti. Ogni esempio ha accanto la query
e i suoi 5 riferimenti. Le figure vanno in `media/`, insieme alle curve FAR/FRR e ROC della
Random Forest.

## Ordine dei lavori

1. **Approvare questo protocollo** e committarlo.
2. **Scrivere lo script dell'apertura**, `src/experiments/test_evaluation.py`.
   - Prima di toccare il test, per ogni modello rigenera i punteggi di validation dal
     modello salvato e li confronta con quelli pubblicati. Per i modelli classici devono
     essere identici; per le reti, uguali entro l'arrotondamento dei CSV, come fa
     `check_metrics`.
   - Se un modello non li riproduce, lo script si ferma senza leggere il test.
   - Con `--checks` fa solo questo controllo.
   - Ha test automatici su dati finti.
3. **Controlli** sul Mac e sulla 3070, solo su validation. Poi il commit del codice e dei
   controlli.
4. **Apertura**, con E4 nella stessa esecuzione:
   - sul Mac, i modelli 1, 2, 4, 5, 6 e 10;
   - sulla 3070, i modelli 2, 3, 7, 8 e 9.

   Ogni file registra il commit, la macchina e l'ambiente. I risultati si committano così
   come escono, prima di scriverne.
5. **E5** sul Mac.
6. **Documento dei risultati**, `results/phase6-test.md`, e la tabella su test in
   [`consolidated-results.md`](../results/consolidated-results.md).

**Se manca un modello salvato.** Modelli e checkpoint non sono nel repository. Il primo
passo sulla 3070 è controllare che ci siano i nove checkpoint delle reti: tre famiglie per
tre seed. Se ne manca uno, ci si ferma e si decide insieme, prima di aprire il test. Non si
riaddestra niente.

**Precisione numerica.** Ogni rete si valuta con le stesse impostazioni con cui sono stati
prodotti i suoi punteggi di validation (`configure_precision`):
- la CNN con le impostazioni predefinite di PyTorch;
- le ResNet senza TF32.

Il controllo del punto 2 lo verifica.

## Le scelte che questo protocollo propone

Le fasi precedenti avevano lasciato a questo documento sei decisioni.

| Decisione | Proposta | Alternativa scartata, e perché |
|---|---|---|
| Riaddestrare su training + validation? | no | sì: avrebbe 11 firmatari in più, ma le soglie verrebbero da firmatari già visti |
| La variante in due fasi va al test? | sì, solo il modello finale, come riga esplorativa | no: lasciarla fuori dopo il risultato negativo su validation sembrerebbe nasconderlo |
| La CNN del Mac va al test? | sì, come controllo di piattaforma | solo la 3070: ma la Mac costa una sola valutazione, e la differenza fra macchine è già un risultato raccontato |
| E1 ed E3? | non si fanno | farli: E1 richiede modelli nuovi, e la differenza fra un modello con e senza leakage non è una domanda che ci interessa |
| E5: quali modelli? | solo i due metodi senza apprendimento, su due split nuovi | tutti i modelli riaddestrati sugli split nuovi: contro la decisione di non addestrare più niente |
| E4: su quale insieme, e che cosa? | sul test, nell'apertura, senza soglia; k fino a 10, con il bootstrap della differenza rispetto a 5 | su validation: lì l'aggregazione è stata scelta, quindi il confronto non sarebbe alla pari |

## Come è cambiato prima dell'approvazione

La prima stesura è del 2026-12-23 ed è stata discussa lo stesso giorno. Sono cambiate tre
cose.

- **Niente più addestramenti, e quindi E5 ridotto.** La bozza riaddestrava sugli split
  nuovi i modelli classici e la CNN. Abbiamo deciso di non addestrare più niente, quindi E5
  si limita ai due metodi senza apprendimento. La stessa decisione toglie il
  riaddestramento di riserva di una rete il cui checkpoint mancasse.
- **E1 ed E3 non si fanno.** La bozza misurava il leakage con cinque Random Forest nuove;
  la differenza fra un modello con e senza leakage non è una domanda che ci interessa.
- **E4 chiede quanto aiutano più firme.** I 5 riferimenti restano la scelta del sistema.
  Per rispondere alla nuova domanda si aggiunge k = 7, un punto fra 5 e 10, e si misura con
  il bootstrap se il guadagno rispetto a 5 si distingue dal caso.

## Deviazioni

Due precisazioni del 2026-12-23, scritte con il codice dell'apertura, prima di aprire il
test.

- **Il controllo dei modelli senza punteggi pubblicati.** Il protocollo chiede di
  confrontare i punteggi di validation ricalcolati con quelli pubblicati. Per alcuni
  modelli i punteggi per decisione non sono mai stati pubblicati, ma solo le metriche:
  - il coseno di HOG;
  - i modelli classici;
  - sul Mac, il coseno della ResNet pre-addestrata.

  Per questi il controllo confronta EER e AUC in ogni condizione, alla quarta cifra, che
  devono essere identici. Per le reti confronta sia le metriche sia i punteggi.
- **La densità appaiata in E4.** Questa condizione dipende dai riferimenti, quindi cambia
  con k. Nel bootstrap di E4 entrambe le serie usano le decisioni a densità appaiata con 5
  riferimenti, così si confrontano le stesse decisioni. Le tabelle di E4 senza bootstrap
  usano invece la condizione di ciascun k.
