"""Siamese-network checks that run on the CPU without the CEDAR images."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.config import (finetuned_resnet_checkpoint, finetuned_resnet_prefix, siamese_prefix,
                        two_stage_resnet_checkpoint, two_stage_resnet_prefix)
from src.data.pairs import POSITIVE, RANDOM, SKILLED, all_training_pairs
from src.data.splits import hold_out_signers, load_split, restrict_to_signers
from src.evaluation.bootstrap import NOT_SIGNIFICANT, outcome
from src.config import TRAINING_SEEDS
from src.evaluation.metrics import validation_report
from src.evaluation.run_files import CONDITIONS, check_metrics
from src.experiments.platform_comparison import (PLATFORMS, SCORE_COLUMNS, VALIDATION_MODELS, compare_scores,
                                                 score_agreement, seed_spread)
from src.experiments import finetuned_resnet_seeds as resnet_seeds
from src.models.siamese import (FINETUNED_RESNET, FROZEN_RESNET_MODULES, RESNET_MODULES, TWO_STAGE_RESNET,
                                FinetunedResNet, GlobalAvgPool, SiameseNet, load_checkpoint, n_parameters,
                                save_checkpoint)
from src.training.siamese import (GENTLE_FINETUNING, HEAD_ONLY, LEARNING_RATE, PRETRAINED_LEARNING_RATE,
                                  TrainingSetup, augment, configure_precision, epochs_improving_on,
                                  train_epoch)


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


class TestFinetunedResNet(unittest.TestCase):
    """Random weights (`pretrained=False`): the tests need neither the download nor the GPU."""

    def setUp(self):
        torch.manual_seed(0)
        self.net = FinetunedResNet(pretrained=False)
        self.left = (torch.rand(3, 1, 64, 128, generator=torch.Generator().manual_seed(1)) > 0.9).float()
        self.right = (torch.rand(3, 1, 64, 128, generator=torch.Generator().manual_seed(2)) > 0.9).float()

    def test_parameter_counts_of_the_protocol(self):
        frozen = sum(p.numel() for name in FROZEN_RESNET_MODULES
                     for p in getattr(self.net.branch.net, name).parameters())
        self.assertEqual(frozen, 157_504)
        self.assertEqual(n_parameters(self.net.branch, trainable_only=True), 11_019_008)
        self.assertEqual(n_parameters(self.net.head), 263_169)
        self.assertEqual(n_parameters(self.net) - n_parameters(self.net, trainable_only=True), frozen)

    def test_symmetric_by_construction(self):
        self.net.head[2].p = 0.0
        for mode in (False, True):
            self.net.train(mode)
            with torch.no_grad():
                self.assertTrue(torch.allclose(self.net(self.left, self.right),
                                               self.net(self.right, self.left), atol=1e-5), mode)

    def test_frozen_layers_stay_fixed_in_training(self):
        frozen_state = {k: v.clone() for k, v in self.net.branch.net.layer1.state_dict().items()}
        first_bn = self.net.branch.net.bn1.running_mean.clone()
        self.net.train()
        frozen_modules = [getattr(self.net.branch.net, name) for name in FROZEN_RESNET_MODULES]
        self.assertTrue(all(not module.training for module in frozen_modules))
        self.assertTrue(self.net.branch.net.layer2.training)
        optimizer = TrainingSetup(architecture=FINETUNED_RESNET).new_optimizer(self.net)
        loss = self.net(self.left, self.right).pow(2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        for key, value in self.net.branch.net.layer1.state_dict().items():
            self.assertTrue(torch.equal(value, frozen_state[key]), key)
        self.assertTrue(torch.equal(self.net.branch.net.bn1.running_mean, first_bn))

    def test_optimizer_groups(self):
        groups = TrainingSetup(architecture=FINETUNED_RESNET).new_optimizer(self.net).param_groups
        self.assertEqual([g["lr"] for g in groups], [PRETRAINED_LEARNING_RATE, LEARNING_RATE])
        in_groups = {id(p) for g in groups for p in g["params"]}
        trainable = {id(p) for p in self.net.parameters() if p.requires_grad}
        self.assertEqual(in_groups, trainable)
        self.assertEqual(sum(p.numel() for p in groups[1]["params"]), 263_169)

    def test_checkpoint_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "resnet.pt"
            save_checkpoint(path, self.net, 4, 1042, True, [8, 27], FINETUNED_RESNET)
            loaded, info = load_checkpoint(path)
        self.assertIsInstance(loaded, FinetunedResNet)
        self.assertEqual((info["architecture"], info["epochs"], info["seed"]), (FINETUNED_RESNET, 4, 1042))
        for key, value in self.net.state_dict().items():
            self.assertTrue(torch.equal(value, loaded.state_dict()[key]), key)

    def test_cnn_checkpoint_has_no_architecture_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cnn.pt"
            save_checkpoint(path, SiameseNet(True), 3, 42, True, [8, 27])
            self.assertNotIn("architecture", torch.load(path))

    def test_no_tf32_for_the_resnet_only(self):
        saved = torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32
        try:
            torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = True
            configure_precision("cnn")
            self.assertTrue(torch.backends.cudnn.allow_tf32 and torch.backends.cuda.matmul.allow_tf32)
            configure_precision(FINETUNED_RESNET)
            self.assertFalse(torch.backends.cudnn.allow_tf32 or torch.backends.cuda.matmul.allow_tf32)
        finally:
            torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = saved

    def test_file_names(self):
        self.assertEqual(finetuned_resnet_prefix("mps"), "finetuned-resnet-")
        self.assertEqual(finetuned_resnet_prefix("cuda", 1042), "finetuned-resnet-cuda-seed1042-")
        self.assertEqual(finetuned_resnet_checkpoint("cuda", 2042).name, "finetuned_resnet_cuda_seed2042.pt")
        self.assertEqual(finetuned_resnet_checkpoint("mps").name, "finetuned_resnet.pt")


class TestTwoStageResNet(unittest.TestCase):
    """The two stages on the same network, with random weights."""

    def setUp(self):
        torch.manual_seed(0)
        self.net = FinetunedResNet(pretrained=False)

    def setup(self, stage):
        return TrainingSetup(architecture=TWO_STAGE_RESNET, stage=stage)

    def test_head_stage_trains_the_head_only(self):
        groups = self.setup(HEAD_ONLY).new_optimizer(self.net).param_groups
        self.assertEqual([g["lr"] for g in groups], [LEARNING_RATE])
        self.assertEqual(sum(p.numel() for p in groups[0]["params"]), 263_169)
        self.assertEqual(n_parameters(self.net.branch, trainable_only=True), 0)
        self.net.train()
        self.assertTrue(all(not getattr(self.net.branch.net, name).training for name in RESNET_MODULES))
        self.assertTrue(self.net.head.training)

    def test_gentle_finetuning_after_the_head(self):
        self.setup(HEAD_ONLY).new_optimizer(self.net)
        groups = self.setup(GENTLE_FINETUNING).new_optimizer(self.net).param_groups
        self.assertEqual([g["lr"] for g in groups], [PRETRAINED_LEARNING_RATE / 10, LEARNING_RATE / 10])
        self.assertEqual([sum(p.numel() for p in g["params"]) for g in groups], [11_019_008, 263_169])
        self.net.train()
        frozen = [getattr(self.net.branch.net, name) for name in FROZEN_RESNET_MODULES]
        self.assertTrue(all(not module.training for module in frozen))
        self.assertTrue(self.net.branch.net.layer2.training)

    def test_head_stage_leaves_the_branch_unchanged(self):
        images = (torch.rand(8, 64, 128, generator=torch.Generator().manual_seed(3)) > 0.9).to(torch.uint8)
        left, right = np.array([0, 1, 2, 3]), np.array([4, 5, 6, 7])
        labels = np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float32)
        branch_before = {k: v.clone() for k, v in self.net.branch.state_dict().items()}
        head_before = [p.clone() for p in self.net.head.parameters()]
        optimizer = self.setup(HEAD_ONLY).new_optimizer(self.net)
        for _ in range(3):
            train_epoch(self.net, optimizer, images, left, right, labels, torch.Generator().manual_seed(0))
        for key, value in self.net.branch.state_dict().items():
            self.assertTrue(torch.equal(value, branch_before[key]), key)   # BatchNorm statistics included
        self.assertFalse(all(torch.equal(p, q) for p, q in zip(self.net.head.parameters(), head_before)))

    def test_finetuning_epochs_can_be_zero(self):
        rows = [{"epoch": 1, "loss_selection": 0.8}, {"epoch": 2, "loss_selection": 0.7},
                {"epoch": 3, "loss_selection": 0.9}]
        self.assertEqual(epochs_improving_on(rows, 0.75), 2)
        self.assertEqual(epochs_improving_on(rows, 0.6), 0)
        self.assertEqual(epochs_improving_on(rows, 0.7), 0)    # a tie does not improve

    def test_checkpoint_and_file_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "two_stage.pt"
            save_checkpoint(path, self.net, 5, 42, True, [8, 27], TWO_STAGE_RESNET,
                            {"head_epochs": 3, "finetune_epochs": 2})
            loaded, info = load_checkpoint(path)
        self.assertIsInstance(loaded, FinetunedResNet)
        self.assertEqual((info["architecture"], info["head_epochs"], info["finetune_epochs"]),
                         (TWO_STAGE_RESNET, 3, 2))
        self.assertEqual(two_stage_resnet_prefix("mps"), "two-stage-resnet-")
        self.assertEqual(two_stage_resnet_prefix("cuda", 1042), "two-stage-resnet-cuda-seed1042-")
        self.assertEqual(two_stage_resnet_checkpoint("cuda", 2042).name, "two_stage_resnet_cuda_seed2042.pt")

    def test_no_tf32(self):
        saved = torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32
        try:
            torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = True
            configure_precision(TWO_STAGE_RESNET)
            self.assertFalse(torch.backends.cudnn.allow_tf32 or torch.backends.cuda.matmul.allow_tf32)
        finally:
            torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = saved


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

    def test_rank_correlation_with_ties(self):
        # average ranks: 0.5; distinct ranks for the tied scores would give 0.8
        agreement = score_agreement(np.array([1.0, 1.0, 2.0, 3.0]), np.array([1.0, 2.0, 1.0, 3.0]))
        self.assertEqual(agreement["rank_correlation"], 0.5)
        self.assertIsNone(score_agreement(np.ones(4), np.arange(4.0))["rank_correlation"])

    def _validation_rows(self, decisions):
        labels = np.array([int(r["label"]) for r in decisions])
        kinds = np.array([r["kind"] for r in decisions], dtype=object)
        gap = np.array([float(r["ink_gap"]) for r in decisions])
        return [{"model": model, "aggregation": aggregation,
                 **{k: str(v) for k, v in validation_report(np.array([float(r[name]) for r in decisions]),
                                                            labels, kinds, gap).items()}}
                for (model, aggregation), name in VALIDATION_MODELS.items()]

    def test_metrics_checked_against_scores(self):
        decisions = self._decisions(np.random.default_rng(2).random(60))
        validation = self._validation_rows(decisions)
        check_metrics(decisions, validation, VALIDATION_MODELS)
        tampered = [dict(r) for r in validation]
        tampered[1]["EER_clean"] = str(float(tampered[1]["EER_clean"]) + 0.0001)
        for wrong in (tampered, validation[:3], validation + validation[:1]):
            with self.assertRaises(ValueError):
                check_metrics(decisions, wrong, VALIDATION_MODELS)

    def _seed_runs(self, eer_by_run):
        return [{"platform": platform_name, "seed": seed, "model": model, "aggregation": aggregation,
                 **{f"EER_{c}": eer_by_run[platform_name, seed] for c in CONDITIONS}}
                for platform_name in PLATFORMS for seed in TRAINING_SEEDS
                for model, aggregation in VALIDATION_MODELS]

    def test_seed_spread(self):
        mac, cuda = (0.10, 0.12, 0.14), (0.09, 0.13, 0.12)
        eer_by_run = {**{("mac", s): v for s, v in zip(TRAINING_SEEDS, mac)},
                      **{("3070", s): v for s, v in zip(TRAINING_SEEDS, cuda)}}
        row = seed_spread(self._seed_runs(eer_by_run))[0]   # rounded to 4 decimals
        self.assertAlmostEqual(row["mean_mac"], 0.12, places=4)
        self.assertAlmostEqual(row["sd_mac"], 0.02, places=4)
        self.assertAlmostEqual(row["abs_diff_between_seeds"],
                               (0.02 + 0.04 + 0.02 + 0.04 + 0.03 + 0.01) / 6, places=4)
        self.assertAlmostEqual(row["abs_diff_between_machines"], (0.01 + 0.01 + 0.02) / 3, places=4)
        self.assertAlmostEqual(row["mean_diff_3070_minus_mac"], (-0.01 + 0.01 - 0.02) / 3, places=4)
        self.assertEqual((row["seeds_3070_lower"], row["seeds_mac_lower"]), (2, 1))

    def test_seed_spread_rejects_missing_or_duplicate_runs(self):
        runs = self._seed_runs({(p, s): 0.1 for p in PLATFORMS for s in TRAINING_SEEDS})
        for wrong in (runs[1:], runs + runs[:1]):
            with self.assertRaises(ValueError):
                seed_spread(wrong)

    def test_outcome_labels(self):
        self.assertEqual(outcome([-0.2, -0.1], "system lower", "reference lower"), "system lower")
        self.assertEqual(outcome([0.1, 0.2], "system lower", "reference lower"), "reference lower")
        self.assertEqual(outcome([-0.1, 0.1], "system lower", "reference lower"), NOT_SIGNIFICANT)


class TestFinetunedResNetSeeds(unittest.TestCase):
    def test_spread_against_the_cosine(self):
        finetuned = dict(zip(TRAINING_SEEDS, (0.20, 0.10, 0.15)))
        runs = [{"platform": platform_name, "seed": seed, "model": model, "aggregation": aggregation,
                 **{f"EER_{c}": finetuned[seed] if model == resnet_seeds.FINETUNED else 0.15
                    for c in CONDITIONS}}
                for platform_name, seeds in (("3070", TRAINING_SEEDS), ("mac", TRAINING_SEEDS[:1]))
                for seed in seeds for model, aggregation in resnet_seeds.VALIDATION_MODELS]
        rows = resnet_seeds.seed_spread(runs)
        self.assertEqual({r["platform"] for r in rows}, {"3070"})   # the Mac has one seed only
        self.assertEqual(len(rows), len(resnet_seeds.VALIDATION_MODELS) * len(CONDITIONS))
        row = next(r for r in rows if r["model"] == resnet_seeds.FINETUNED)
        self.assertAlmostEqual(row["mean"], 0.15, places=4)
        self.assertAlmostEqual(row["sd"], 0.05, places=4)
        self.assertEqual((row["seeds_below_cosine"], row["seeds_equal_cosine"], row["seeds_above_cosine"]),
                         (1, 1, 1))

    def test_two_stage_epochs_from_the_curves(self):
        def curve(head, finetune, final=None):
            rows = ([{"run": "A1 selection, head", "epoch": str(i + 1), "loss_selection": str(v)}
                     for i, v in enumerate(head)]
                    + [{"run": "A2 selection, fine-tuning", "epoch": str(i + 1), "loss_selection": str(v)}
                       for i, v in enumerate(finetune)])
            head_epochs, finetune_epochs = final
            return (rows + [{"run": "B1 final, head"}] * head_epochs
                    + [{"run": "B2 final, fine-tuning"}] * finetune_epochs)
        self.assertEqual(resnet_seeds.two_stage_epochs(curve([0.6, 0.5, 0.55], [0.52, 0.49], (2, 2))),
                         {"head_epochs": 2, "finetune_epochs": 2})
        # a tie with the head does not improve on it: zero epochs of fine-tuning
        self.assertEqual(resnet_seeds.two_stage_epochs(curve([0.6, 0.5], [0.52, 0.5], (2, 0))),
                         {"head_epochs": 2, "finetune_epochs": 0})
        with self.assertRaises(ValueError):
            resnet_seeds.two_stage_epochs(curve([0.6, 0.5], [0.52, 0.49], (2, 0)))


if __name__ == "__main__":
    unittest.main()
