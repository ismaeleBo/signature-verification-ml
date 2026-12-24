"""Test-set evaluation: decisions, checks against published results, metrics and comparisons.

Runs on the CPU without the CEDAR images: the split file is in the repository,
ink fractions and scores are made up.
"""
import unittest

import numpy as np
import torch

from src.config import TRAINING_SEEDS
from src.data.pair_data import EvalData, eval_data, load_eval_data, load_pair_data
from src.data.pairs import DIFF, POSITIVE, RANDOM, SAME, SKILLED, Decision, reference_sweep_decisions
from src.data.splits import load_split
from src.evaluation.bootstrap import NOT_SIGNIFICANT
from src.evaluation.metrics import validation_report
from src.evaluation.run_files import CONDITIONS
from src.experiments import test_evaluation as opening
from src.models.siamese import SiameseNet
from src.training.siamese import (TrainingSetup, embedding_cosine, evaluation_precision, pair_logits,
                                  pair_probabilities, seed_everything, untrained_cosine)

N_IMAGES = 2640


def made_up_ink() -> np.ndarray:
    return np.random.default_rng(7).random(N_IMAGES)


def made_up_data(n_signers: int = 6, n_references: int = 3, seed: int = 0) -> EvalData:
    """Decisions of a few signers: 4 positives, 4 skilled and 4 random negatives each."""
    rng = np.random.default_rng(seed)
    decisions, image = [], 0
    for s in range(n_signers):
        references = tuple(range(image, image + n_references))
        image += n_references
        for kind, label in ((POSITIVE, SAME), (SKILLED, DIFF), (RANDOM, DIFF)):
            for _ in range(4):
                decisions.append(Decision(image, s, s if kind != RANDOM else (s + 1) % n_signers, references,
                                          label, kind))
                image += 1
    return eval_data(decisions, rng.random(image))


class TestDecisions(unittest.TestCase):
    def test_validation_decisions_as_before(self):
        split, ink = load_split(), made_up_ink()
        val, pair = load_eval_data(split, "val", ink), load_pair_data(split, ink)
        for new, old in ((val.left, pair.val_left), (val.right, pair.val_right), (val.labels, pair.val_labels),
                         (val.ink_gap, pair.ink_gap), (val.groups, pair.val_groups)):
            np.testing.assert_array_equal(new, old)

    def test_test_decisions(self):
        test = load_eval_data(load_split(), "test", made_up_ink())
        self.assertEqual(len(test.decisions), 737)
        self.assertEqual(len(test.left), 737 * 5)
        self.assertEqual(len(set(test.groups)), 11)

    def test_reference_sweep(self):
        split = load_split()
        sweep = reference_sweep_decisions(split, "test", 10)
        self.assertEqual(sweep, reference_sweep_decisions(split, "test", 10))
        enrollment = split["test_enrollment"]
        kinds = [d.kind for d in sweep]
        self.assertEqual(kinds.count(POSITIVE), 11 * 14)
        self.assertEqual(kinds.count(SKILLED), 11 * 24)
        self.assertEqual(kinds.count(RANDOM), kinds.count(SKILLED))
        references = {}
        for d in sweep:
            self.assertEqual(len(d.references), 10)
            self.assertEqual(len(set(d.references)), 10)
            official = tuple(enrollment[str(d.claimed_signer)]["references"])
            self.assertEqual(d.references[:5], official)
            references.setdefault(d.claimed_signer, d.references)
            self.assertEqual(references[d.claimed_signer], d.references)
            self.assertNotIn(d.query, d.references)
        for d in sweep:
            if d.kind == RANDOM:
                self.assertNotEqual(d.true_signer, d.claimed_signer)
                self.assertNotIn(d.query, references[d.true_signer])
            else:
                self.assertEqual(d.true_signer, d.claimed_signer)
        queries = [d.query for d in sweep if d.kind == POSITIVE]
        self.assertEqual(len(queries), len(set(queries)))

    def test_truncated_references(self):
        ink = made_up_ink()
        sweep = eval_data(reference_sweep_decisions(load_split(), "test", 10), ink)
        three = opening.truncated(sweep, 3, ink)
        self.assertEqual(len(three.left), 3 * len(sweep.decisions))
        np.testing.assert_array_equal(three.left.reshape(-1, 3), sweep.left.reshape(-1, 10)[:, :3])
        np.testing.assert_array_equal(three.right.reshape(-1, 3), sweep.right.reshape(-1, 10)[:, :3])
        gaps = [np.mean([abs(ink[d.query] - ink[r]) for r in d.references[:3]]) for d in sweep.decisions]
        np.testing.assert_array_equal(three.ink_gap, gaps)


class TestReproduction(unittest.TestCase):
    def setUp(self):
        self.data = made_up_data()
        self.scores = np.random.default_rng(1).random(len(self.data.labels)) + self.data.labels
        self.published = validation_report(self.scores, self.data.labels, self.data.kinds, self.data.ink_gap)

    def test_identical_results_pass(self):
        self.assertTrue(opening.reproduction(self.scores, self.data, self.published)["passed"])
        check = opening.reproduction(self.scores, self.data, self.published, self.scores.copy())
        self.assertTrue(check["passed"])
        self.assertEqual(check["max_score_difference"], 0.0)

    def test_same_ranking_but_other_scores_fail(self):
        # a shift keeps every EER and AUC, but these are not the published scores
        check = opening.reproduction(self.scores, self.data, self.published, self.scores + 1e-3)
        self.assertEqual(check["metrics_mismatched"], "")
        self.assertFalse(check["passed"])

    def test_other_metrics_fail(self):
        tampered = dict(self.published, EER_clean=self.published["EER_clean"] + 1e-4)
        check = opening.reproduction(self.scores, self.data, tampered)
        self.assertEqual(check["metrics_mismatched"], "EER_clean")
        self.assertFalse(check["passed"])

    def test_published_decisions_must_match(self):
        rows = [{"query": d.query, "claimed_signer": d.claimed_signer, "kind": d.kind, "label": d.label,
                 "ink_gap": float(g)} for d, g in zip(self.data.decisions, self.data.ink_gap)]
        opening.check_published_decisions(rows, self.data)
        for change in ({"query": -1}, {"ink_gap": 0.5}):
            tampered = [dict(r) for r in rows]
            tampered[2].update(change)
            with self.assertRaises(ValueError):
                opening.check_published_decisions(tampered, self.data)


class TestTestMetrics(unittest.TestCase):
    def test_threshold_from_validation(self):
        val, test = made_up_data(seed=1), made_up_data(seed=2)
        model = opening.TestModel("rf_both", "max", "classic", opening.CLASSIC_VALIDATION)
        val_scores = val.labels.astype(float)               # separable: any threshold in (0, 1]
        test_scores = np.where(test.labels == SAME, 0.9, 0.95 * (test.kinds == SKILLED))
        rows = opening.test_rows(model, val_scores, test_scores, val, test)
        self.assertEqual([r["condition"] for r in rows], list(CONDITIONS))
        combined = rows[0]
        self.assertEqual(combined["threshold"], 0.5)
        self.assertEqual(combined["EER_validation"], 0.0)
        # skilled forgeries at 0.95 pass the validation threshold: every one is accepted
        self.assertEqual(combined["FP"], int((test.kinds == SKILLED).sum()))
        self.assertEqual(combined["FN"], 0)
        self.assertEqual(combined["TP"] + combined["FP"] + combined["TN"] + combined["FN"], len(test.labels))
        clean = rows[1]
        self.assertEqual(clean["FAR"], 0.0)

    def test_reference_sweep_rows(self):
        ink = made_up_ink()
        sweep = eval_data(reference_sweep_decisions(load_split(), "test", 10), ink)
        model = opening.TestModel("hog_cosine", "max", "hog", opening.CLASSIC_VALIDATION)
        pair_scores = np.random.default_rng(3).random(len(sweep.left)) + np.repeat(sweep.labels, 10)
        rows, bootstrap_rows = opening.reference_sweep(model, pair_scores, sweep, ink)
        self.assertEqual(len(rows), len(opening.REFERENCE_COUNTS) * len(opening.SWEEP_AGGREGATIONS) * 4)
        self.assertEqual({(r["references"], r["condition"]) for r in bootstrap_rows},
                         {(k, c) for k in (7, 10) for c in CONDITIONS})
        one = [r for r in rows if r["references"] == 1 and r["condition"] == "combined"]
        self.assertEqual(len({r["EER"] for r in one}), 1)   # one reference: mean, max and min coincide


class TestNetworkScores(unittest.TestCase):
    def test_probabilities_are_the_sigmoid_of_the_logits(self):
        seed_everything(0)
        model = SiameseNet()
        images = (torch.rand(6, 48, 96, generator=torch.Generator().manual_seed(1)) > 0.9).float()
        left, right = np.array([0, 1, 2]), np.array([3, 4, 5])
        logits = pair_logits(model, images, left, right, 2)
        np.testing.assert_allclose(pair_probabilities(model, images, left, right, 2), 1 / (1 + np.exp(-logits)))

    def test_untrained_cosine_depends_on_the_seed_only(self):
        images = (torch.rand(6, 48, 96, generator=torch.Generator().manual_seed(2)) > 0.9).float()
        left, right = np.array([0, 1, 2]), np.array([3, 4, 5])
        setup = TrainingSetup()
        first = untrained_cosine(setup, 42, images, left, right, 4)
        seed_everything(42)
        manual = embedding_cosine(setup.new_model(), images, left, right, 4)
        np.testing.assert_array_equal(first, manual)
        np.testing.assert_array_equal(first, untrained_cosine(setup, 42, images, left, right, 4))
        self.assertFalse(np.array_equal(first, untrained_cosine(setup, 1042, images, left, right, 4)))

    def test_precision_restored_after_the_block(self):
        saved = torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32
        try:
            torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = True, True
            with evaluation_precision("finetuned-resnet"):
                self.assertFalse(torch.backends.cudnn.allow_tf32 or torch.backends.cuda.matmul.allow_tf32)
            self.assertTrue(torch.backends.cudnn.allow_tf32 and torch.backends.cuda.matmul.allow_tf32)
            with evaluation_precision("cnn"):
                self.assertTrue(torch.backends.cudnn.allow_tf32)
        finally:
            torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = saved


class TestModelsAndComparisons(unittest.TestCase):
    def test_models_of_each_machine(self):
        mac = [m.column for m in opening.machine_models("mps")]
        self.assertEqual(mac, ["hog_cosine", "resnet_cosine", "rf_both", "svm_both", "rf_no_pressure",
                               "cnn_seed42", "cnn_seed1042", "cnn_seed2042"])
        cuda = opening.machine_models("cuda")
        self.assertEqual(len(cuda), 1 + 4 * len(TRAINING_SEEDS))
        self.assertEqual(len({m.column for m in cuda}), len(cuda))
        self.assertEqual({m.aggregation for m in cuda}, {"max"})
        self.assertEqual({m.eval_batch for m in cuda}, {32})
        svm = [m for m in opening.machine_models("mps") if m.family == "svm_both"]
        self.assertEqual(svm[0].aggregation, "mean")
        for m in cuda:
            if m.family == "random_cnn":
                self.assertIsNone(m.path)
                self.assertEqual(m.scores_column, "initial_max")

    def _test_rows(self, columns: list[str], seed: int = 0) -> list[dict]:
        data = made_up_data(n_signers=8, seed=5)
        rng = np.random.default_rng(seed)
        return [{"set": "test", "decision": str(i), "query": str(d.query), "claimed_signer": str(d.claimed_signer),
                 "kind": d.kind, "label": str(d.label), "ink_gap": str(data.ink_gap[i]),
                 **{c: str(rng.random() + d.label) for c in columns}}
                for i, d in enumerate(data.decisions)]

    def _columns(self, platform_name):
        if platform_name == "mps":
            return ["hog_cosine", "resnet_cosine", "rf_both", "svm_both", "rf_no_pressure"] + [
                f"cnn_seed{s}" for s in TRAINING_SEEDS]
        return ["resnet_cosine"] + [f"{f}_seed{s}" for f in ("cnn", "random_cnn", "finetuned_resnet",
                                                            "two_stage_resnet") for s in TRAINING_SEEDS]

    def test_comparisons(self):
        rows = opening.comparison_rows({p: self._test_rows(self._columns(p), i)
                                        for i, p in enumerate(opening.PLATFORMS)})
        per_comparison = {}
        for r in rows:
            per_comparison[r["comparison"]] = per_comparison.get(r["comparison"], 0) + 1
        self.assertEqual(per_comparison, {"C1": 4, "C2": 4, "C3": 12, "C4": 12,
                                          "S1": 4, "S2": 12, "S3": 12, "S4": 12, "S5": 12})
        self.assertTrue({r["outcome"] for r in rows} <= {"system better", "reference better", NOT_SIGNIFICANT})
        for r in rows:   # EERs are rounded to 4 decimals, the difference separately
            self.assertAlmostEqual(r["EER_system"] - r["EER_reference"], r["diff"], delta=2e-4)

    def test_comparisons_need_the_same_decisions(self):
        test_rows = {p: self._test_rows(self._columns(p)) for p in opening.PLATFORMS}
        test_rows["cuda"][4]["query"] = "-1"
        with self.assertRaises(ValueError):
            opening.comparison_rows(test_rows)

    def test_seed_summary_needs_every_seed(self):
        rows = [{"family": "cnn", "seed": str(s), "condition": c, "EER_test": "0.1", "EER_validation": "0.2"}
                for s in TRAINING_SEEDS for c in CONDITIONS]
        summary = opening.seed_summary({"cuda": rows})
        self.assertEqual(len(summary), len(CONDITIONS))
        self.assertEqual(summary[0]["EER_test_sd"], 0.0)
        with self.assertRaises(ValueError):
            opening.seed_summary({"cuda": rows[len(CONDITIONS):]})


if __name__ == "__main__":
    unittest.main()
