"""Siamese-network checks that run on the CPU without the CEDAR images."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.config import siamese_prefix
from src.data.pairs import POSITIVE, RANDOM, SKILLED, all_training_pairs
from src.data.splits import hold_out_signers, load_split, restrict_to_signers
from src.evaluation.bootstrap import NOT_SIGNIFICANT, outcome
from src.experiments.platform_comparison import compare_scores, SCORE_COLUMNS
from src.models.siamese import GlobalAvgPool, SiameseNet, load_checkpoint
from src.training.siamese import augment


class TestSiameseNet(unittest.TestCase):
    def test_symmetric_by_construction(self):
        left = (torch.rand(6, 1, 48, 96, generator=torch.Generator().manual_seed(1)) > 0.9).float()
        right = (torch.rand(6, 1, 48, 96, generator=torch.Generator().manual_seed(2)) > 0.9).float()
        for batchnorm in (False, True):
            torch.manual_seed(0)
            net = SiameseNet(batchnorm).eval()
            with torch.no_grad():
                self.assertTrue(torch.allclose(net(left, right), net(right, left), atol=1e-6), batchnorm)

    def test_symmetric_in_training_mode_with_batchnorm(self):
        # batch statistics are computed over the 2B images together; dropout off to compare
        torch.manual_seed(0)
        net = SiameseNet(True).train()
        net.head[2].p = 0.0
        left = (torch.rand(6, 1, 48, 96) > 0.9).float()
        right = (torch.rand(6, 1, 48, 96) > 0.9).float()
        with torch.no_grad():
            self.assertTrue(torch.allclose(net(left, right), net(right, left), atol=1e-5))

    def test_identical_pair_and_single_branch(self):
        masks = (torch.rand(3, 1, 48, 96) > 0.9).float()
        # one branch only: 3 weights and 3 biases without BatchNorm; 3 weights and 3 x (weight, bias) with it
        for batchnorm, expected in ((False, 6), (True, 9)):
            torch.manual_seed(0)
            net = SiameseNet(batchnorm).eval()
            with torch.no_grad():
                same = net(masks, masks)
                self.assertTrue(torch.allclose(same, same[0].expand(3)))
            names = [n for n, _ in net.named_parameters() if n.startswith("branch.")]
            self.assertEqual(len(names), expected, names)

    def test_global_average_matches_adaptive_pooling(self):
        feature_maps = torch.randn(4, 8, 12, 24, requires_grad=True)
        upstream = torch.randn(4, 8)
        adaptive = torch.nn.functional.adaptive_avg_pool2d(feature_maps, 1).flatten(1)
        (adaptive * upstream).sum().backward()
        adaptive_grad = feature_maps.grad.clone()
        feature_maps.grad = None
        mean = GlobalAvgPool()(feature_maps)
        (mean * upstream).sum().backward()
        self.assertTrue(torch.equal(adaptive, mean))
        self.assertTrue(torch.equal(adaptive_grad, feature_maps.grad))

    def test_legacy_checkpoint_loads_into_the_renamed_modules(self):
        torch.manual_seed(0)
        net = SiameseNet(True)
        legacy_state = {k.replace("branch.layers.", "ramo.strati.").replace("head.", "testa."): v
                        for k, v in net.state_dict().items()}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "legacy.pt"
            torch.save({"stato": legacy_state, "epoche": 3, "seed": 42, "batchnorm": True,
                        "firmatari_selezione": [8, 27]}, path)
            loaded, info = load_checkpoint(path)
        self.assertEqual(info["epochs"], 3)
        self.assertEqual(info["selection_signers"], [8, 27])
        for key, value in net.state_dict().items():
            self.assertTrue(torch.equal(value, loaded.state_dict()[key]), key)


class TestAugmentation(unittest.TestCase):
    def test_stays_binary_and_keeps_the_shape(self):
        masks = torch.zeros(4, 1, 192, 384)
        masks[:, :, 80:110, 150:240] = 1
        augmented = augment(masks, torch.Generator().manual_seed(1))
        self.assertEqual(augmented.shape, masks.shape)
        self.assertTrue(set(torch.unique(augmented).tolist()) <= {0.0, 1.0})
        ratio = augmented.sum(dim=(1, 2, 3)) / masks.sum(dim=(1, 2, 3))
        self.assertTrue(((ratio > 0.85) & (ratio < 1.15)).all(), ratio)

    def test_depends_only_on_the_seed(self):
        masks = (torch.rand(4, 1, 64, 128) > 0.8).float()
        self.assertTrue(torch.equal(augment(masks, torch.Generator().manual_seed(7)),
                                    augment(masks, torch.Generator().manual_seed(7))))


class TestEpochSelectionSigners(unittest.TestCase):
    def setUp(self):
        self.split = load_split()

    def test_groups_disjoint_and_complete(self):
        kept, held_out = hold_out_signers(self.split, 7, 42)
        self.assertEqual(len(held_out), 7)
        self.assertFalse(set(kept) & set(held_out))
        self.assertEqual(sorted(kept + held_out), sorted(int(s) for s in self.split["train_images"]))

    def test_pairs_stay_inside_their_group(self):
        kept, held_out = hold_out_signers(self.split, 7, 42)
        for group in (kept, held_out):
            pools = all_training_pairs(restrict_to_signers(self.split, group))
            signers = {s for pool in pools.values() for p in pool for s in (p.left_signer, p.right_signer)}
            self.assertEqual(signers, set(group))

    def test_training_signers_only(self):
        with self.assertRaises(AssertionError):
            restrict_to_signers(self.split, [int(s) for s in self.split["val_enrollment"]][:1])


class TestPlatforms(unittest.TestCase):
    def test_file_prefixes(self):
        self.assertEqual(siamese_prefix("mps", 2), "phase5-")
        self.assertEqual(siamese_prefix("mps", 1), "phase5-attempt1-")
        self.assertEqual(siamese_prefix("cuda", 2), "phase5-cuda-")
        self.assertEqual(siamese_prefix("cuda", 1), "phase5-cuda-attempt1-")

    def test_seed_in_file_names(self):
        self.assertEqual(siamese_prefix("mps", 2, 42), "phase5-")
        self.assertEqual(siamese_prefix("mps", 2, 1042), "phase5-seed1042-")
        self.assertEqual(siamese_prefix("cuda", 2, 1042), "phase5-cuda-seed1042-")
        self.assertEqual(siamese_prefix("cuda", 1, 2042), "phase5-cuda-seed2042-attempt1-")

    def _decisions(self, scores):
        rng = np.random.default_rng(0)
        rows = []
        for i in range(60):
            label = int(i % 3 == 0)
            rows.append({"decision": str(i), "query": str(i), "claimed_signer": str(i % 6),
                         "kind": POSITIVE if label else (SKILLED if i % 2 else RANDOM),
                         "label": str(label), "ink_gap": str(rng.random()),
                         **{c: str(scores[i] + label) for c in SCORE_COLUMNS}})
        return rows

    def test_a_platform_compared_with_itself(self):
        rows = self._decisions(np.random.default_rng(1).random(60))
        out = compare_scores(rows, rows, 2)
        self.assertTrue(all(r["diff_3070_minus_mac"] == 0 and r["identical_scores"] for r in out))
        self.assertTrue(all(r["outcome"] == NOT_SIGNIFICANT for r in out))

    def test_rejects_misaligned_decisions(self):
        mac = self._decisions(np.zeros(60))
        cuda = [dict(r) for r in mac]
        cuda[3]["query"] = "999"
        with self.assertRaises(ValueError):
            compare_scores(mac, cuda, 2)

    def test_outcome_labels(self):
        self.assertEqual(outcome([-0.2, -0.1], "system lower", "reference lower"), "system lower")
        self.assertEqual(outcome([0.1, 0.2], "system lower", "reference lower"), "reference lower")
        self.assertEqual(outcome([-0.1, 0.1], "system lower", "reference lower"), NOT_SIGNIFICANT)


if __name__ == "__main__":
    unittest.main()
