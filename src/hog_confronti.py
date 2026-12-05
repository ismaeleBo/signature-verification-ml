"""Due confronti appaiati HOG su validation, con configurazioni prefissate.

Sigma 0,5 e' il primo livello della diagnosi che popola nove orientazioni.
La SVM lineare con C=1 riprende la configurazione HOG della Fase 4 e resta
fissa per entrambe le rappresentazioni di coppia. Il secondo coseno usa
coordinate centrate dalla PCA del training, a differenza di hog_coseno
della Fase 4, che usa il vettore HOG fine senza PCA.
"""
import json

import numpy as np
from scipy import ndimage
from skimage.feature import hog

from src import features as fe, models_classic as mc
from src.evaluation import bootstrap_eer_diff, eer, validation_masks


def coseni(z, a, b):
    norme = np.linalg.norm(z, axis=1)
    scores = np.zeros(len(a), dtype=np.float32)
    for k, (i, j) in enumerate(zip(a, b)):
        denom = norme[i] * norme[j]
        if denom:
            scores[k] = (z[i] @ z[j]) / denom
    return scores


def confronta(nome, riferimento, alternativa, D):
    gruppi = np.array([d.claimed_signer for d in D["val"]])
    righe = []
    for condizione, mask in validation_masks(D["vk"], D["gap"]).items():
        stima = bootstrap_eer_diff(alternativa, riferimento, D["vy"], gruppi, mask)
        righe.append({"confronto": nome, "condizione": condizione,
                      "EER_riferimento": round(eer(riferimento[mask], D["vy"][mask])[0], 4),
                      "EER_alternativa": stima["EER"], "diff": stima["diff"],
                      "ic95_inf": stima["diff_ic95"][0], "ic95_sup": stima["diff_ic95"][1]})
    return righe


def main():
    split = json.loads(mc.SPLIT.read_text())
    F = fe.load()
    D = mc.load_data(split, F)
    a, b = D["va"], D["vb"]
    n_ref = D["n_ref"]

    # Solo le firme necessarie alle decisioni di validation.
    ids, inverse = np.unique(np.concatenate([a, b]), return_inverse=True)
    va, vb = np.split(inverse, 2)
    masks = np.load(fe.PROC / "images_bin.npy", mmap_mode="r")
    sfocato = []
    for i in ids:
        mask, _ = fe.center_on_centroid(masks[i] > 127)
        sfocato.append(hog(ndimage.gaussian_filter(mask.astype(np.float32), 0.5), **fe.HOG_FINE))
    base = coseni(F["hog_fine"][ids], va, vb).reshape(-1, n_ref).max(axis=1)
    blur = coseni(np.stack(sfocato), va, vb).reshape(-1, n_ref).max(axis=1)
    rows = confronta("HOG fine: sigma 0.5 meno 0, coseno/max", base, blur, D)

    # Una sola PCA, stimata sulle immagini del training. Cambia la funzione di coppia.
    G = fe.compact(F, mc.train_images(split))
    cols = [i for i, n in enumerate(G["shape_names"]) if n.startswith("hog_pc_")]
    z = G["shape"][:, cols]
    def punteggi_svm(X, Xv):
        model = mc.svm_pipeline().set_params(svc__kernel="linear", svc__C=1.0)
        model.fit(X, D["y"])
        return mc.decision_scores(model, Xv, n_ref, "mean")

    ta, tb = D["a"], D["b"]
    coseno = punteggi_svm(coseni(z, ta, tb)[:, None], coseni(z, a, b)[:, None])
    differenze = punteggi_svm(np.abs(z[ta] - z[tb]), np.abs(z[a] - z[b]))
    rows += confronta("HOG PCA32: differenze meno coseno, SVM/media", coseno, differenze, D)
    mc.write_csv(rows, mc.RESULTS / "hog-confronti-validation.csv")


if __name__ == "__main__":
    main()
