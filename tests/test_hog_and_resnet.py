"""Checks on the HOG orientation count and on the ResNet comparison."""
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from sklearn.base import clone

from src.experiments.hog_orientations import angle_histogram
from src.experiments.resnet_comparison import check_hog_reference, single_signature_accuracy
from src.tables import read_csv

RESULTS = Path(__file__).resolve().parents[1] / "results"


class TestHogAndResnet(unittest.TestCase):
    def test_angles_counted_on_the_whole_sample(self):
        masks = np.random.default_rng(42).random((3, 80, 80)) > 0.6
        pixels, weights, n_angles = angle_histogram(masks, 0)
        np.testing.assert_array_equal(np.flatnonzero(pixels), [0, 2, 4, 6])
        self.assertEqual(n_angles, 4)
        self.assertAlmostEqual(weights.sum(), 1)
        self.assertFalse(np.allclose(pixels, weights))
        _, _, first = angle_histogram(masks[:1], 1)
        _, _, all_masks = angle_histogram(masks, 1)
        self.assertGreater(first, 1000)
        self.assertGreater(all_masks, first)
        self.assertEqual(all_masks, angle_histogram(masks[::-1], 1)[2])

    def test_constant_column_filter_fitted_inside_the_fold(self):
        groups = np.repeat(np.arange(5), 4)
        labels = np.tile([0, 1, 0, 1], 5)
        image_vectors = np.column_stack([np.arange(len(labels)), (groups == 4).astype(float)])

        def check(model, image_vectors, labels, groups, cv, **kwargs):
            train = next(train for train, held_out in cv.split(image_vectors, labels, groups)
                         if (groups[held_out] == 4).all())
            fitted = clone(model).fit(image_vectors[train], labels[train])
            support = fitted.named_steps["variance"].get_support()
            self.assertEqual(support.tolist(), [True, False])
            return np.column_stack([1 - labels, labels])

        with patch("sklearn.model_selection.cross_val_predict", side_effect=check):
            for n_components in (None, 1):
                single_signature_accuracy(image_vectors, labels, groups, n_components)

    def test_published_hog_reference_and_mismatch(self):
        rows = [r for r in read_csv(RESULTS / "frozen-resnet.csv") if r["descriptor"] == "hog (phase 4)"]
        path = RESULTS / "phase4-validation.csv"
        check_hog_reference(rows, path)
        rows[0]["EER_skilled"] = 0.99
        with self.assertRaisesRegex(ValueError, "EER_skilled"):
            check_hog_reference(rows, path)


if __name__ == "__main__":
    unittest.main()
