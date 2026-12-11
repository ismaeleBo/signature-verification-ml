"""Pre-translation names: historical CSVs, caches and models stay readable."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.legacy import column_name, existing, feature_name, translate_rows, translate_value
from src.features.pair_features import group_of


class TestTranslation(unittest.TestCase):
    def test_feature_names(self):
        self.assertEqual(feature_name("prof_riga_3"), "row_profile_3")
        self.assertEqual(feature_name("prof_col_31"), "col_profile_31")
        self.assertEqual(feature_name("frazione_inchiostro"), "ink_fraction")
        self.assertEqual(feature_name("hog_17"), "hog_17")
        # the translated names fall in the same groups as before
        for old, group in (("prof_riga_0", "geometry"), ("aspetto", "geometry"), ("nu20", "geometry"),
                           ("hog_coseno", "pair"), ("hog_pc_4", "hog"), ("spessore", "thickness_pressure")):
            self.assertEqual(group_of(feature_name(old)), group, old)

    def test_columns_and_values(self):
        self.assertEqual(column_name("EER_solo_casuali"), "EER_clean")
        self.assertEqual(column_name("AUC_densita_appaiata"), "AUC_density_matched")
        self.assertEqual(column_name("EER_pulita_max"), "EER_clean_max")
        self.assertEqual(translate_value("outcome", "non affermabile"), "not significant")
        self.assertEqual(translate_value("check", "pilota, esecuzione 2, epoca 1: loss"),
                         "pilot, run 2, epoch 1: loss")
        self.assertEqual(translate_value("top_features", "livelli_distinti=0.3; p5=0.1"),
                         "distinct_levels=0.3; p5=0.1")
        self.assertEqual(translate_value("value", "773c2b1+modifiche"), "773c2b1+modified")
        self.assertEqual(translate_value("EER", "0.1234"), "0.1234")

    def test_two_columns_cannot_collapse(self):
        with self.assertRaises(ValueError):
            translate_rows(["EER_pulita", "EER_solo_casuali"], [])

    def test_existing_falls_back_to_the_old_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            old = Path(tmp) / "rf_entrambe.joblib"
            new = Path(tmp) / "rf_both.joblib"
            self.assertEqual(existing(new), new)
            old.write_bytes(b"x")
            self.assertEqual(existing(new), old)
            new.write_bytes(b"y")
            self.assertEqual(existing(new), new)


if __name__ == "__main__":
    unittest.main()
