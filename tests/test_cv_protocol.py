"""Protocol checks that do not need the CEDAR images."""
import unittest

import numpy as np

from src.evaluation.metrics import condition_masks
from src.features.handcrafted import compress_hog
from src.models.classic import fold_hog_embedding, fold_matrix


class TestFoldPCA(unittest.TestCase):
    def test_pca_fitted_on_fold_images_before_the_difference(self):
        rng = np.random.default_rng(42)
        raw = {"shape_names": ["width"] + [f"hog_{i}" for i in range(49)],
               "shape": rng.normal(size=(80, 50))}
        pair_a, pair_b = np.arange(60), np.arange(1, 61)
        train = np.arange(40)
        held_out = np.arange(41, 60)
        embedding = fold_hog_embedding(raw, pair_a, pair_b, train)
        train_images = np.arange(41)
        reference = compress_hog(raw, train_images)["shape"][:, 1:]
        hog_columns = list(range(1, 33))
        X = rng.normal(size=(60, 34))
        matrix = fold_matrix(X, held_out, pair_a, pair_b, hog_columns, embedding)
        expected = np.abs(reference[pair_a[held_out]] - reference[pair_b[held_out]])
        np.testing.assert_allclose(matrix[:, hog_columns], expected)
        np.testing.assert_array_equal(matrix[:, [0, -1]], X[held_out][:, [0, -1]])

        # perturbing images outside the fold must not move the fold's representation
        raw["shape"][41:] += rng.normal(100, 10, size=raw["shape"][41:].shape)
        perturbed = fold_hog_embedding(raw, pair_a, pair_b, train)
        np.testing.assert_allclose(embedding[train_images], perturbed[train_images])


class TestConditionMasks(unittest.TestCase):
    def test_conditions_and_density_tercile(self):
        kinds = np.array(["positiva", "negativa_abile", "negativa_casuale", "positiva",
                          "negativa_abile", "negativa_casuale"], dtype=object)
        gap = np.array([0.0, 0.5, 0.1, 0.9, 0.2, 0.3])
        masks = condition_masks(kinds, gap)
        self.assertEqual(list(masks), ["combinata", "pulita", "abili", "densita_appaiata"])
        self.assertEqual(masks["pulita"].tolist(), [True, False, True, True, False, True])
        self.assertEqual(masks["abili"].tolist(), [True, True, False, True, True, False])
        self.assertEqual(masks["densita_appaiata"].tolist(), [True, False, True, False, False, False])
        self.assertNotIn("densita_appaiata", condition_masks(kinds))


if __name__ == "__main__":
    unittest.main()
