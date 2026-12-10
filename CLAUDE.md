# Istruzioni per assistenti (e promemoria per noi)

Progetto universitario di Machine Learning: **verifica di firme autografe offline**.
Corso di Laurea Magistrale, Università di Catania. La consegna è una **relazione**
di 5.000–6.000 parole più il codice e una demo; il voto dipende più dall'analisi che
dal numero di modelli addestrati.

## Da leggere prima di toccare qualunque cosa

| Se devi… | Leggi |
|---|---|
| capire il progetto da zero | [`docs/contesto-progetto.md`](docs/contesto-progetto.md) — **punto d'ingresso** |
| sapere cosa significa un termine | [`docs/glossario.md`](docs/glossario.md) |
| trovare un file o un numero | [`docs/mappa-del-repository.md`](docs/mappa-del-repository.md) |
| citare un risultato | [`results/risultati-consolidati.md`](results/risultati-consolidati.md) |
| sapere cosa viene dopo | [`docs/piano-di-implementazione.md`](docs/piano-di-implementazione.md) |
| capire o modificare il codice | [`docs/architettura-del-codice.md`](docs/architettura-del-codice.md) |

## Le otto regole che non si violano

Versione integrale e motivata in `docs/piano-di-implementazione.md`, sezione
*Regole non negoziabili*. In breve:

1. Lo split è **per firmatario** e viene **prima** della costruzione delle coppie.
2. Le coppie si costruiscono **dentro** ciascun insieme, mai attraverso i confini.
3. Scaler, PCA e ogni statistica di normalizzazione si stimano **solo** sul training.
4. Il k-fold della grid search si fa **sui firmatari**, non sulle coppie.
5. Il **test set si apre una volta**, in Fase 6. Le soglie si scelgono su validation.
6. Il preprocessing è **identico** per tutti i modelli.
7. Seed fissati, split su file: ogni numero della relazione deve essere riproducibile.
8. **Nessuna prestazione scritta prima di averla misurata.**

## Come si scrive il codice

- **Codice in inglese**: nomi di moduli, classi, funzioni, variabili e costanti, e
  i messaggi che il codice stampa o solleva. Nomi brevi e parlanti
  (`pair_scores`, `validation_labels`), non `x`, `y`, `D`.
- **Commenti e docstring brevi.** I commenti possono essere in italiano.
  Descrivono il comportamento, il significato dei dati o un vincolo tecnico.
  Riferimenti a fasi, prompt, risultati storici e motivazioni sperimentali
  stanno nei documenti Markdown, non nel codice.
- **Restano in italiano, per compatibilità**: i nomi dei file di risultati, le
  colonne e i valori scritti nei CSV, i nomi delle feature e i testi delle
  figure destinate alla relazione. I CSV storici e i checkpoint devono
  restare leggibili dal codice attuale.
- **`src/` è organizzato per responsabilità**: `data`, `features`, `evaluation`,
  `models`, `training` contengono codice riutilizzabile; `pipeline` gli script
  che preparano i dati; `experiments` quelli che producono risultati. Si riusa
  una funzione esistente invece di riscriverla. Struttura e scelte in
  [`docs/architettura-del-codice.md`](docs/architettura-del-codice.md).
- **Un refactoring non cambia il comportamento.** Si verifica rigenerando gli
  output e confrontandoli con quelli pubblicati. Un bug che richiede di cambiare
  i numeri si corregge in un commit separato, con un test di regressione.
- **Prima di eliminare qualcosa si decide insieme**: si segnala chi lo usa e che
  valore ha per la relazione.

## Come si scrivono i documenti

- **Documenti in italiano**, con i termini standard della letteratura di machine
  learning; un termine insolito si definisce in una frase.
- Si documentano decisioni, tentativi, problemi e soluzioni utili alla relazione,
  non solo i risultati.
- **Niente numeri inventati.** Un numero in un documento deve venire da un file in
  `results/` o essere riproducibile con un comando. Se un numero non è riproducibile,
  va detto esplicitamente nel documento che lo riporta.
- **Distinguere sempre osservazioni, ipotesi e conclusioni.** I documenti di questo
  repository lo fanno di proposito: "osservato", "misurato", "da verificare",
  "non possiamo separare". Non appiattire quel linguaggio.
- **Dire su quale insieme è misurato ogni numero**: training, validation o test.
  Fase 3 è su test, Fase 4 è su validation: non sono confrontabili fra loro.
- Ogni documento di risultati cita i file di codice che lo producono e i CSV che
  contengono i dati completi.

## Git

- Il repository è **privato**. L'autore dei commit è `ismaeleBo`.
- **Non riscrivere la storia** dei commit, per nessun motivo.
- Non committare: il dataset, gli array preprocessati, i modelli addestrati, cloni
  di repository di terzi. Vedi `.gitignore`.
- Gli split (`data/splits/*.json`) **sì**: sono l'artefatto di riproducibilità.

## Ambiente

```bash
conda run -n signature-verification python -m src.experiments.<nome>
```

Gli script di preparazione dei dati sono in `src.pipeline.<nome>`; l'ordine di
esecuzione è in [`docs/mappa-del-repository.md`](docs/mappa-del-repository.md).

Conda/Miniforge, canale conda-forge, Python 3.10. `conda init` non è stato eseguito,
quindi `conda activate` non funziona senza averlo fatto: usare `conda run`.
