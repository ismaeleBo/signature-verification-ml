"""Names used before the English translation of 2026-12-10.

One table for every renamed file, CSV column, CSV value, feature name and
cache key. It converts the historical results once
(`src.pipeline.translate_legacy_results`) and keeps caches, models and
checkpoints written by older code readable on any machine.
"""
from __future__ import annotations

import re
from pathlib import Path

# Tracked files: old path -> new path, relative to the repository root.
FILES = {
    "docs/analisi-e-proposta.md": "docs/analysis-and-proposal.md",
    "docs/architettura-del-codice.md": "docs/code-architecture.md",
    "docs/contesto-progetto.md": "docs/project-context.md",
    "docs/glossario.md": "docs/glossary.md",
    "docs/mappa-del-repository.md": "docs/repository-map.md",
    "docs/piano-di-implementazione.md": "docs/implementation-plan.md",
    "media/artefatto-istogrammi.png": "media/artifact-histograms.png",
    "media/coppie-esempio.png": "media/pair-examples.png",
    "media/dimensioni-originali.png": "media/original-sizes.png",
    "media/fase3-far-frr.png": "media/phase3-far-frr.png",
    "media/fase4-hog-pieno-importanze.png": "media/phase4-full-hog-importances.png",
    "media/fase4-importanze.png": "media/phase4-importances.png",
    "media/fase5-cuda-curve.png": "media/phase5-cuda-curves.png",
    "media/fase5-cuda-tentativo1-curve.png": "media/phase5-cuda-attempt1-curves.png",
    "media/fase5-curve.png": "media/phase5-curves.png",
    "media/fase5-tentativo1-curve.png": "media/phase5-attempt1-curves.png",
    "media/pipeline-sperimentale.png": "media/experimental-pipeline.png",
    "media/preprocessing-prima-dopo.png": "media/preprocessing-before-after.png",
    "notebooks/02-coppie.ipynb": "notebooks/02-pairs.ipynb",
    "notebooks/03-feature-svm.ipynb": "notebooks/03-features-svm.ipynb",
    "results/artefatto-acquisizione.csv": "results/acquisition-artifact.csv",
    "results/artefatto-sottoinsiemi.csv": "results/acquisition-artifact-subsets.csv",
    "results/conteggi-coppie.csv": "results/pair-counts.csv",
    "results/fase3-baseline.csv": "results/phase3-baseline.csv",
    "results/fase3-baseline.md": "results/phase3-baseline.md",
    "results/fase3-diagnosi-forma.csv": "results/phase3-shape-diagnostics.csv",
    "results/fase3-diagnosi-forma.md": "results/phase3-shape-diagnostics.md",
    "results/fase4-ablation.csv": "results/phase4-ablation.csv",
    "results/fase4-bootstrap.csv": "results/phase4-bootstrap.csv",
    "results/fase4-composizione-protocolli.csv": "results/phase4-protocol-composition.csv",
    "results/fase4-cv-controllata.csv": "results/phase4-controlled-cv.csv",
    "results/fase4-grid-search.csv": "results/phase4-grid-search.csv",
    "results/fase4-hog-pieno-ablation.csv": "results/phase4-full-hog-ablation.csv",
    "results/fase4-hog-pieno-grid-search.csv": "results/phase4-full-hog-grid-search.csv",
    "results/fase4-hog-pieno-importanze.csv": "results/phase4-full-hog-importances.csv",
    "results/fase4-hog-pieno-validation.csv": "results/phase4-full-hog-validation.csv",
    "results/fase4-importanze.csv": "results/phase4-importances.csv",
    "results/fase4-svm.md": "results/phase4-svm.md",
    "results/fase4-validation.csv": "results/phase4-validation.csv",
    "results/fase5-cnn.md": "results/phase5-cnn.md",
    "results/hog-confronti-validation.csv": "results/hog-ablations-validation.csv",
    "results/hog-orientazioni.csv": "results/hog-orientations.csv",
    "results/hog-orientazioni.md": "results/hog-orientations.md",
    "results/hog-sfocatura.csv": "results/hog-blur.csv",
    "results/inventario-cedar.md": "results/cedar-inventory.md",
    "results/piattaforme-confronto.csv": "results/platform-comparison.csv",
    "results/piattaforme-confronto.md": "results/platform-comparison.md",
    "results/preprocessing-fase1.md": "results/phase1-preprocessing.md",
    "results/resnet-artefatto.csv": "results/resnet-label-prediction.csv",
    "results/resnet-congelato-bootstrap.csv": "results/frozen-resnet-bootstrap.csv",
    "results/resnet-congelato.csv": "results/frozen-resnet.csv",
    "results/resnet-congelato.md": "results/frozen-resnet.md",
    "results/risultati-consolidati.md": "results/consolidated-results.md",
}
# Siamese-network outputs: fase5-[cuda-][tentativo1-]<kind>.csv
PHASE5_KINDS = {"curve": "curves", "canali-morti": "dead-channels", "validation": "validation",
                "bootstrap": "bootstrap", "punteggi": "scores", "controlli": "checks",
                "ambiente": "environment"}
for _platform in ("", "cuda-"):
    for _attempt_old, _attempt_new in (("", ""), ("tentativo1-", "attempt1-")):
        for _old, _new in PHASE5_KINDS.items():
            FILES[f"results/fase5-{_platform}{_attempt_old}{_old}.csv"] = \
                f"results/phase5-{_platform}{_attempt_new}{_new}.csv"

# Local, untracked artefacts.
MODELS = {
    "svm_forma": "svm_shape", "svm_spessore_pressione": "svm_thickness_pressure",
    "svm_entrambe": "svm_both", "rf_entrambe": "rf_both",
    "cnn_due_rami": "siamese_cnn", "cnn_due_rami_tentativo1": "siamese_cnn_attempt1",
    "cnn_due_rami_cuda": "siamese_cnn_cuda", "cnn_due_rami_cuda_tentativo1": "siamese_cnn_cuda_attempt1",
    "svm_forma_hog_pieno": "svm_shape_full_hog", "svm_spessore_pressione_hog_pieno": "svm_thickness_pressure_full_hog",
    "svm_entrambe_hog_pieno": "svm_both_full_hog", "rf_entrambe_hog_pieno": "rf_both_full_hog",
}
CACHES = {"maschere_centrate.npy": "centered_masks.npy"}
RESNET_VARIANTS = {"bin_nativo": "bin_native", "bin_224": "bin_224",
                   "gray_nativo": "gray_native", "gray_224": "gray_224"}

FEATURES = {
    "aspetto": "aspect_ratio", "centroide_y": "centroid_y", "centroide_x": "centroid_x",
    "frazione_inchiostro": "ink_fraction", "lunghezza_scheletro": "skeleton_length",
    "spessore": "stroke_width", "pressione": "pressure", "pressione_sd": "pressure_sd",
    "componenti": "components", "hog_coseno": "hog_cosine",
    # statistics of the acquisition-artifact experiment
    "media": "mean", "dev_std": "std", "livelli_distinti": "distinct_levels",
    "soglia_otsu": "otsu_threshold", "larghezza": "width", "altezza": "height",
    "proporzioni": "aspect_ratio", "n_pixel": "n_pixels", "byte_file": "file_bytes",
}
_PROFILE = re.compile(r"^prof_(riga|col)_(\d+)$")


def feature_name(name: str) -> str:
    """English name of a feature; unchanged if it has none."""
    match = _PROFILE.match(name)
    if match:
        return f"{'row' if match.group(1) == 'riga' else 'col'}_profile_{match.group(2)}"
    return FEATURES.get(name, name)


_CONDITIONS = {"combinata": "combined", "pulita": "clean", "abili": "skilled",
               "densita_appaiata": "density_matched",
               "solo_casuali": "clean", "solo_abili": "skilled",
               "negativa_abile": "skilled", "negativa_casuale": "clean"}
_KINDS = {"positiva": "positive", "negativa_abile": "skilled_negative", "negativa_casuale": "random_negative"}

COLUMNS = {
    # shared
    "modello": "model", "aggregazione": "aggregation", "parametri": "params", "blocco": "block",
    "condizione": "condition", "esito": "outcome", "descrittore": "descriptor", "livello": "level",
    "immagini": "images", "firmatari": "signers", "accuratezza": "accuracy", "soglia": "threshold",
    "AUC_coppie": "AUC_pairs", "diff_ic95": "diff_ci95", "EER_ic95": "EER_ci95",
    "ic95_inf": "ci95_low", "ic95_sup": "ci95_high", "tentativo": "attempt",
    # acquisition artifact
    "stadio": "stage", "sottoinsieme": "subset", "n_feature": "n_features",
    "feature_principali": "top_features",
    # pair counts
    "insieme": "set", "decisioni": "decisions", "confronti": "comparisons",
    "positiva": "positive", "negativa_abile": "skilled_negative", "negativa_casuale": "random_negative",
    # shape diagnostics
    "comparatore": "comparator", "esperimento": "experiment",
    "AUC combinata": "AUC_combined", "AUC contaminata (pos vs abili)": "AUC_skilled",
    "AUC pulita (pos vs casuali)": "AUC_clean", "EER combinata": "EER_combined",
    "EER contaminata (pos vs abili)": "EER_skilled", "EER densita appaiata": "EER_density_matched",
    "EER pulita (pos vs casuali)": "EER_clean", "scarto densita": "density_shift",
    # phase 4
    "AUC_cv_media": "AUC_cv_mean", "rango": "rank", "tempo_fit_s": "fit_time_s",
    "gruppo": "group", "n_colonne": "n_columns", "calo_AUC": "AUC_drop", "calo_AUC_sd": "AUC_drop_sd",
    "diff_vs_pavimento": "diff_vs_baseline", "frazione_repliche_non_migliore": "share_not_better",
    "protocollo": "protocol", "immagini_in_comune": "shared_images",
    "train_positiva": "train_positive", "train_negativa_abile": "train_skilled_negative",
    "train_negativa_casuale": "train_random_negative", "val_positiva": "val_positive",
    "val_negativa_abile": "val_skilled_negative", "val_negativa_casuale": "val_random_negative",
    "AUC_negativa_abile": "AUC_skilled", "AUC_negativa_casuale": "AUC_clean",
    "n_addestramento": "n_train", "n_valutazione": "n_eval",
    "casuali_fra_negative_addestramento": "random_share_train",
    "quota_positive_addestramento": "positive_share_train",
    "casuali_fra_negative_valutazione": "random_share_eval",
    "quota_positive_valutazione": "positive_share_eval",
    # HOG
    "orientazione": "orientation", "gradi": "degrees", "quota_pixel_con_gradiente": "pixel_share",
    "quota_magnitudine": "magnitude_share", "quota_costante_hog_grossolano": "constant_share_coarse_hog",
    "quota_costante_hog_fine": "constant_share_fine_hog", "mai_popolata": "never_populated",
    "orientazioni_vive": "live_orientations", "angoli_distinti_al_millesimo": "distinct_angles_millidegree",
    "quota_pixel_nelle_4_classi": "pixel_share_in_4_bins",
    "quota_magnitudine_nelle_4_classi": "magnitude_share_in_4_bins",
    "colonne_hog_grossolano_vive": "live_coarse_hog_columns",
    "colonne_hog_grossolano_totali": "coarse_hog_columns",
    "confronto": "comparison", "EER_riferimento": "EER_reference", "EER_alternativa": "EER_alternative",
    # ResNet
    "EER_resnet": "EER_resnet", "diff_vs_hog": "diff_vs_hog",
    "dimensioni_originali": "original_dims", "dimensioni_non_costanti": "non_constant_dims",
    "dimensioni_usate_min": "used_dims_min", "dimensioni_usate_max": "used_dims_max",
    "riduzione": "reduction",
    # siamese network
    "addestramento": "run", "epoca": "epoch", "loss_selezione": "loss_selection",
    "auc_selezione": "auc_selection", "secondi": "seconds", "EER_pulita_max": "EER_clean_max",
    "rete": "network", "strato": "layer", "canali": "channels", "mai_attivi": "never_active",
    "decisione": "decision", "firmatario_dichiarato": "claimed_signer", "firmatario_vero": "true_signer",
    "tipo": "kind", "etichetta": "label", "divario_inchiostro": "ink_gap",
    "cnn_media": "cnn_mean", "iniziale_media": "initial_mean", "iniziale_max": "initial_max",
    "controllo": "check", "valore": "value", "voce": "key",
    "cnn_aggregazione": "cnn_aggregation", "contro": "against", "EER_cnn_ic95": "EER_cnn_ci95",
    # platform comparison
    "punteggio": "score", "diff_3070_meno_mac": "diff_3070_minus_mac",
    "punteggi_identici": "identical_scores", "massima_differenza_punteggi": "max_score_difference",
    "correlazione_di_rango": "rank_correlation", "epoca_mac": "epoch_mac", "epoca_3070": "epoch_3070",
}

VALUES = {
    # conditions, kinds, blocks, groups
    **{k: v for k, v in _CONDITIONS.items() if k in ("combinata", "pulita", "abili", "densita_appaiata")},
    **_KINDS,
    "forma": "shape", "spessore_pressione": "thickness_pressure", "entrambe": "both",
    "geometria": "geometry", "coppia": "pair", "nessun apprendimento": "no learning",
    # models
    "svm_forma": "svm_shape", "svm_spessore_pressione": "svm_thickness_pressure",
    "svm_entrambe": "svm_both", "rf_entrambe": "rf_both",
    "soglia su chamfer": "threshold on chamfer", "soglia su iou": "threshold on iou",
    "soglia su hog_coseno": "threshold on hog_cosine", "soglia sul coseno": "cosine threshold",
    "solo geometria": "geometry only", "solo HOG": "HOG only",
    "solo misure di coppia": "pair measures only",
    "forma senza misure di coppia": "shape without pair measures", "forma completa": "full shape",
    "cnn due rami": "siamese cnn",
    "ramo all'inizializzazione, coseno": "random-weight embedding, cosine",
    "rf Fase 4 (entrambe, max)": "rf phase 4 (both, max)",
    "soglia sul coseno di HOG (max)": "hog cosine threshold (max)",
    # outcomes
    "non affermabile": "not significant", "resnet migliore": "resnet better", "hog migliore": "hog better",
    "cnn migliore": "cnn better", "cnn peggiore": "cnn worse",
    "3070 piu' bassa": "3070 lower", "mac piu' bassa": "mac lower",
    # acquisition artifact
    "raw (originali)": "raw (original)", "gray (preprocessate)": "gray (preprocessed)",
    "bin (binarizzate)": "bin (binarized)", "tutte": "all", "solo intensita'": "intensity only",
    "solo geometria e byte del file": "geometry and file size only",
    "solo la media dei pixel": "pixel mean only",
    "solo i livelli di grigio distinti": "distinct gray levels only",
    # shape diagnostics
    "A. Comparatori di forma, su immagine piena": "A. Shape comparators on the full image",
    "B. Le stesse misure sullo scheletro (spessore = 1 px ovunque)":
        "B. The same measures on the skeleton (stroke width = 1 px everywhere)",
    "C. Spessore e pressione da soli, e le tre varianti a confronto":
        "C. Stroke width and pressure alone, and the three HOG variants",
    "ink (nessuna forma)": "ink (no shape)", "iou con centroidi allineati": "iou with aligned centroids",
    "hog coseno": "hog cosine", "ink su scheletro": "ink on skeleton",
    "chamfer su scheletro": "chamfer on skeleton", "hog coseno su scheletro": "hog cosine on skeleton",
    "solo spessore del tratto": "stroke width only",
    "solo pressione (int. nel tratto)": "pressure only (intensity inside the stroke)",
    "solo variabilita' della pressione": "pressure variability only",
    "hog su grigio": "hog on gray", "hog su binaria": "hog on binary", "hog su scheletro": "hog on skeleton",
    # protocols, HOG, ResNet
    "firmatari": "signers", "coppie": "pairs", "sì": "yes", "no": "no",
    "HOG fine: sigma 0.5 meno 0, coseno/max": "fine HOG: sigma 0.5 minus 0, cosine/max",
    "HOG PCA32: differenze meno coseno, SVM/media": "HOG PCA32: differences minus cosine, SVM/mean",
    "pavimento": "no learning", "addestrato": "trained", "hog (Fase 4)": "hog (phase 4)",
    "nostro: hog": "ours: hog", "nostro: geometria": "ours: geometry",
    "nostro: spessore_pressione": "ours: thickness_pressure",
    **{f"resnet {old}": f"resnet {new}" for old, new in RESNET_VARIANTS.items()},
    "nessuna": "none", "PCA a 32": "PCA 32", "PCA a 6": "PCA 6",
    # siamese network
    "A selezione": "A selection", "B finale": "B final", "iniziale": "initial", "addestrata": "trained",
    "cnn_media": "cnn_mean", "iniziale_media": "initial_mean", "iniziale_max": "initial_max",
    "pilota: differenza massima di loss fra le due esecuzioni": "pilot: max loss difference between the two runs",
    "pilota: secondi per epoca da 1.000 coppie, media": "pilot: seconds per 1,000-pair epoch, mean",
    "overfitting: loss al passo 300": "overfitting: loss at step 300",
    "overfitting: loss finale senza dropout": "overfitting: final loss without dropout",
    "overfitting: accuratezza finale": "overfitting: final accuracy",
    "simmetria: massima differenza, rete inizializzata": "symmetry: max difference, initialized network",
    "piattaforma": "platform", "sistema": "system", "architettura": "architecture",
    "batch_valutazione": "eval_batch", "sha256_maschere_centrate": "sha256_centered_masks",
    "sha256_rf_fase4": "sha256_rf_phase4", "GPU Apple (MPS)": "Apple GPU (MPS)", "assente": "missing",
}
_PILOT = re.compile(r"^pilota, esecuzione (\d), epoca (\d): loss$")
_TOP_FEATURE = re.compile(r"([A-Za-z_]+)=")


def translate_value(column: str, value: str) -> str:
    """English version of one historical CSV cell; `column` is the English column name."""
    if column == "top_features":
        return _TOP_FEATURE.sub(lambda m: f"{feature_name(m.group(1))}=", value)
    if column == "commit":
        return value.replace("+modifiche", "+modified")
    match = _PILOT.match(value)
    if match:
        return f"pilot, run {match.group(1)}, epoch {match.group(2)}: loss"
    if value.endswith("+modifiche"):
        return value.replace("+modifiche", "+modified")
    return VALUES.get(value, value)


_METRIC = re.compile(r"^(EER|AUC|FAR|FRR|accuracy|f1)_(.+)$")


def column_name(name: str) -> str:
    """English name of a CSV column; metric columns keep the prefix and translate the condition."""
    if name in COLUMNS:
        return COLUMNS[name]
    match = _METRIC.match(name)
    if match and match.group(2) in _CONDITIONS:
        return f"{match.group(1)}_{_CONDITIONS[match.group(2)]}"
    return name


def translate_rows(header: list[str], rows: list[list[str]]) -> tuple[list[str], list[list[str]]]:
    english = [column_name(h) for h in header]
    if len(set(english)) != len(english):
        raise ValueError(f"two columns get the same English name: {english}")
    return english, [[translate_value(c, v) for c, v in zip(english, row)] for row in rows]


def legacy_path(path: Path) -> Path | None:
    """Pre-translation name of a model, checkpoint or cache file, if it exists on disk."""
    path = Path(path)
    for old, new in list(MODELS.items()) + [(k.split(".")[0], v.split(".")[0]) for k, v in CACHES.items()]:
        if path.stem == new:
            candidate = path.with_name(old + path.suffix)
            if candidate.exists():
                return candidate
    return None


def existing(path: Path) -> Path:
    """`path` if it exists, otherwise its pre-translation name if that exists, otherwise `path`."""
    path = Path(path)
    if path.exists():
        return path
    return legacy_path(path) or path
