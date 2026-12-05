import csv
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from sklearn.base import clone

from src.hog_check import istogramma_angoli
from src.resnet_check import sessione, verifica_riferimento_hog


class TestRevisioneHog(unittest.TestCase):
    def test_angoli_su_tutto_il_campione(self):
        rng = np.random.default_rng(42)
        masks = rng.random((3, 80, 80)) > 0.6
        pixel, pesi, n = istogramma_angoli(masks, 0)
        np.testing.assert_array_equal(np.flatnonzero(pixel), [0, 2, 4, 6])
        self.assertEqual(n, 4)
        self.assertAlmostEqual(pesi.sum(), 1)
        self.assertFalse(np.allclose(pixel, pesi))
        _, _, primo = istogramma_angoli(masks[:1], 1)
        _, _, tutti = istogramma_angoli(masks, 1)
        self.assertGreater(primo, 1000)
        self.assertGreater(tutti, primo)
        self.assertEqual(tutti, istogramma_angoli(masks[::-1], 1)[2])

    def test_colonna_variabile_solo_fuori_fold(self):
        groups = np.repeat(np.arange(5), 4)
        y = np.tile([0, 1, 0, 1], 5)
        X = np.column_stack([np.arange(len(y)), (groups == 4).astype(float)])

        def verifica(model, X, y, groups, cv, **kwargs):
            tr, _ = next((tr, te) for tr, te in cv.split(X, y, groups)
                         if (groups[te] == 4).all())
            self.assertEqual(clone(model).fit(X[tr], y[tr])
                             .named_steps["variabili"].get_support().tolist(), [True, False])
            return np.column_stack([1 - y, y])

        with patch("sklearn.model_selection.cross_val_predict", side_effect=verifica):
            for k in (None, 1):
                sessione(X, y, groups, k)

    def test_riferimento_pubblicato_e_divergenza(self):
        directory = Path(__file__).resolve().parents[1] / "results"
        with (directory / "resnet-congelato.csv").open(newline="") as fh:
            rows = [r for r in csv.DictReader(fh) if r["descrittore"] == "hog (Fase 4)"]
        path = directory / "fase4-validation.csv"
        verifica_riferimento_hog(rows, path)
        rows[0]["EER_abili"] = 0.99
        with self.assertRaisesRegex(ValueError, "EER_abili"):
            verifica_riferimento_hog(rows, path)
