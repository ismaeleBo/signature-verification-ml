# Istruzioni per assistenti (e promemoria per noi)

Progetto universitario di Machine Learning: **verifica di firme autografe offline**.
Corso di Laurea Magistrale, Università di Catania. La consegna è una **relazione**
di 5.000–6.000 parole più il codice e una demo; il voto dipende più dall'analisi che
dal numero di modelli addestrati.

## Da leggere prima di toccare qualunque cosa

| Se devi… | Leggi |
|---|---|
| capire il progetto da zero | [`docs/project-context.md`](docs/project-context.md) — **punto d'ingresso** |
| sapere cosa significa un termine | [`docs/glossary.md`](docs/glossary.md) |
| trovare un file o un numero | [`docs/repository-map.md`](docs/repository-map.md) |
| citare un risultato | [`results/consolidated-results.md`](results/consolidated-results.md) |
| sapere cosa viene dopo | [`docs/implementation-plan.md`](docs/implementation-plan.md) |
| capire o modificare il codice | [`docs/code-architecture.md`](docs/code-architecture.md) |

## Le otto regole che non si violano

Versione integrale e motivata in `docs/implementation-plan.md`, sezione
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

- **In inglese**: nomi di moduli, classi, funzioni, variabili e costanti; i
  messaggi che il codice stampa o solleva; **commenti e docstring**; i **nomi di
  tutti i file** (risultati, figure, documenti, notebook, modelli, cache); le
  **colonne e i valori dei CSV** e i nomi delle feature.
- **Nomi brevi e parlanti** (`pair_scores`, `validation_labels`), non `x`, `y`,
  `X`, `D`. I due lati di una coppia sono `left` e `right`, non `a` e `b`; una
  matrice di vettori si chiama per quello che contiene (`train_vectors`,
  `val_vectors`). Possono restare di una lettera solo gli indici (`i`, `j`) e
  le variabili di un ciclo breve su una collezione dal nome chiaro
  (`for r in rows`, `k, v` di un dizionario).
- **In italiano**: il contenuto dei documenti Markdown e i testi delle figure
  destinate alla relazione (titoli, assi, legende). Gli identificatori dentro
  le figure seguono i CSV.
- **Commenti e docstring brevi.** Descrivono il comportamento, il significato
  dei dati o un vincolo tecnico. Riferimenti a fasi, prompt, risultati storici e
  motivazioni sperimentali stanno nei documenti Markdown, non nel codice.
  Anche i nomi dei file dei risultati, che contengono la fase, stanno solo nel
  codice che li legge o li scrive, non nelle docstring.
- **I file scritti prima della traduzione restano leggibili.** I nomi vecchi
  stanno in una sola tabella, `src/legacy.py`; checkpoint, modelli e cache con
  i nomi italiani si caricano ancora.
- **Un risultato non dipende dal nome di un'etichetta.** Se l'ordine di
  iterazione decide una sequenza casuale, l'ordine si fissa esplicitamente,
  non si ricava dall'ordine alfabetico dei nomi.
- **`src/` è organizzato per responsabilità**: `data`, `features`, `evaluation`,
  `models`, `training` contengono codice riutilizzabile; `pipeline` gli script
  che preparano i dati; `experiments` quelli che producono risultati. Un
  esperimento non importa un altro esperimento: ciò che serve a entrambi sta
  in un modulo condiviso. Si riusa una funzione esistente invece di
  riscriverla. Struttura e scelte in
  [`docs/code-architecture.md`](docs/code-architecture.md).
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
esecuzione è in [`docs/repository-map.md`](docs/repository-map.md).

Conda/Miniforge, canale conda-forge, Python 3.10. `conda init` non è stato eseguito,
quindi `conda activate` non funziona senza averlo fatto: usare `conda run`.
