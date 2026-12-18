"""Threshold sweep, EER and threshold choice."""
import unittest

import numpy as np

from src.data.pairs import DIFF, SAME
from src.evaluation.metrics import eer, pick_threshold, sweep


class TestThresholds(unittest.TestCase):
    def test_separable_float32_scores_give_zero_eer(self):
        # three adjacent float32 values: a threshold must fall between the first two
        labels = np.array([DIFF, SAME, SAME])
        for start in np.linspace(0.1, 0.9, 10, dtype=np.float32):
            middle = np.nextafter(start, np.float32(1))
            scores = np.array([start, middle, np.nextafter(middle, np.float32(1))], dtype=np.float32)
            self.assertEqual(eer(scores, labels)[0], 0.0, start)

    def test_the_score_dtype_does_not_change_the_results(self):
        rng = np.random.default_rng(0)
        labels = rng.integers(0, 2, 200)
        scores = (rng.random(200) + labels * 0.3).astype(np.float32)
        wide = scores.astype(np.float64)
        self.assertEqual(eer(scores, labels), eer(wide, labels))
        self.assertEqual(pick_threshold(scores, labels), pick_threshold(wide, labels))

    def test_the_end_thresholds_accept_and_reject_everything(self):
        labels = np.array([DIFF, SAME, DIFF, SAME])
        for dtype in (np.float32, np.float64):
            curve = sweep(np.array([0.2, 0.4, 0.6, 0.8], dtype=dtype), labels)
            self.assertEqual((curve["far"][0], curve["frr"][0]), (1.0, 0.0), dtype)
            self.assertEqual((curve["far"][-1], curve["frr"][-1]), (0.0, 1.0), dtype)


if __name__ == "__main__":
    unittest.main()
