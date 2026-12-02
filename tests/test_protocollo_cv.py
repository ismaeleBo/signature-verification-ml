"""Controlli del protocollo indipendenti dalle immagini CEDAR."""
import unittest

import numpy as np

from src import features, models_classic


class TestPCAFold(unittest.TestCase):
    def test_pca_su_immagini_del_fold_prima_della_differenza(self):
        rng = np.random.default_rng(42)
        raw = {
            "shape_names": ["width"] + [f"hog_{i}" for i in range(49)],
            "shape": rng.normal(size=(80, 50)),
        }
        pairs = {"a": np.arange(60), "b": np.arange(1, 61)}
        train = np.arange(40)
        held_out = np.arange(41, 60)
        embedding = models_classic.fold_hog(raw, pairs, train)
        train_images = np.arange(41)
        reference = features.compact(raw, train_images)["shape"][:, 1:]
        hog_columns = list(range(1, 33))
        X = rng.normal(size=(60, 34))
        matrix = models_classic.fold_matrix(X, held_out, pairs, hog_columns, embedding)
        expected = np.abs(reference[pairs["a"][held_out]] - reference[pairs["b"][held_out]])
        np.testing.assert_allclose(matrix[:, hog_columns], expected)
        np.testing.assert_array_equal(matrix[:, [0, -1]], X[held_out][:, [0, -1]])

        raw["shape"][41:] += rng.normal(100, 10, size=raw["shape"][41:].shape)
        perturbed = models_classic.fold_hog(raw, pairs, train)
        np.testing.assert_allclose(embedding[train_images], perturbed[train_images])


if __name__ == "__main__":
    unittest.main()
