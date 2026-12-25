"""Small scientific/gradient/IO regression tests; no original data is changed."""
from __future__ import annotations

import ast
import copy
import csv
import hashlib
import json
import math
import random
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from data import (Dataset, prepare, split_edges, positive_sets, target_array, semantic_profiles,
                  adjacency, hgb_candidates, strict_candidates, Sampler)
from model import BaseReadout, LayerReadout, Encoder
from train import (auc_score, metrics, edge_loss, backward_edges, tensor_edges, seed_all,
                   run_condition, warm_start, train_stage, Plateau, proximal_penalty)


HERE = Path(__file__).resolve().parent


def assert_tensor_close(actual, expected, rtol=1e-5, atol=1e-6):
    # No dependency on version-specific torch.testing helpers.
    np.testing.assert_allclose(actual.detach().cpu().numpy(), expected.detach().cpu().numpy(), rtol=rtol, atol=atol)


def fixture(root):
    folder = Path(root) / "toy"
    folder.mkdir()
    nodes = ["%d\tn%d\t%d%s\n" % (i, i, int(i >= 8), "\t%d,%d" % (i, i % 3) if i < 8 else "")
             for i in range(12)]
    links = [(i, (i + d) % 8, 0) for i in range(8) for d in (1, 2)]
    links += [(i, 8 + i % 4, 1) for i in range(8)]
    (folder / "node.dat").write_text("".join(nodes), encoding="utf-8")
    (folder / "link.dat").write_text("".join("%d\t%d\t%d\t1\n" % x for x in links), encoding="utf-8")
    (folder / "link.dat.test").write_text("0\t3\t0\t1\n4\t7\t0\t1\n", encoding="utf-8")
    return folder


def options(directory, protocol="strict"):
    return SimpleNamespace(split_seed=123, feature_seed=321, candidate_seed=1, limit=0,
                           protocol=protocol, eval_negatives=2, dim=4, rank=2, dropout=0.0,
                           device="cpu", batch_size=3, bpr_weight=0.5, matrix_penalty=0.0,
                           cross_multiplier=10.0, anchor_strength=0.0, audit_negatives=2,
                           selection_track="benchmark", lr_patience=2, min_delta=0.0001,
                           train_negatives=1, epochs=2, fine_epochs=2, lr=0.01,
                           encoder_lr_ratio=0.1, weight_decay=0.0001, eval_every=1,
                           patience=20, selection="auc", output=directory)


def states(dim=4):
    seed_all(12)
    return {"fused": torch.randn(5, dim),
            "views": {"main": torch.randn(5, dim), "attribute": torch.randn(5, dim)},
            "masks": {"main": torch.ones(5), "attribute": torch.tensor([0., 1., 1., 0., 1.])}}


class DecoderTests(unittest.TestCase):
    def test_zero_increment_and_live_coefficients(self):
        delta = LayerReadout(4, 1, ["main", "attribute"], 2)
        s = states()
        h, t, r = torch.tensor([0, 1]), torch.tensor([1, 2]), torch.tensor([0, 0])
        output = delta(delta.project(s), h, t, r)
        self.assertTrue(torch.equal(output, torch.zeros_like(output)))
        output.sum().backward()
        self.assertGreater(sum(float(c.grad.abs().sum()) for c in delta.coefficients), 0)
        self.assertTrue(all(torch.isfinite(c.grad).all() for c in delta.coefficients))

    def test_mask_after_affine_normalization(self):
        delta = LayerReadout(4, 1, ["main", "attribute"], 2)
        with torch.no_grad():
            delta.norms["attribute"].bias.fill_(5)
        projected = delta.project(states())
        for i, (a, b) in enumerate(delta.blocks):
            if a == "attribute":
                self.assertTrue(torch.equal(projected["l%d" % i][0], torch.zeros(delta.ranks[i])))
            if b == "attribute":
                self.assertTrue(torch.equal(projected["r%d" % i][0], torch.zeros(delta.ranks[i])))

    def test_cross_layer_survives_missing_head_attribute(self):
        delta = LayerReadout(4, 1, ["main", "attribute"], 2)
        s = states()
        index = delta.blocks.index(("main", "attribute"))
        with torch.no_grad():
            delta.left[index][:, 0] = delta.norms["main"](s["views"]["main"])[0]
            delta.right[index][:, 0] = delta.norms["attribute"](s["views"]["attribute"])[1]
            delta.coefficients[index][0, 0] = 1
        h, t, r = torch.tensor([0]), torch.tensor([1]), torch.tensor([0])
        self.assertGreater(float(delta(delta.project(s), h, t, r).detach()), 0)
        diagonal = delta.blocks.index(("attribute", "attribute"))
        with torch.no_grad():
            for coefficient in delta.coefficients:
                coefficient.zero_()
            delta.coefficients[diagonal][0].fill_(1)
        self.assertEqual(float(delta(delta.project(s), h, t, r).detach()), 0)

    def test_explicit_block_matrix_identity(self):
        delta = LayerReadout(4, 2, ["main", "attribute"], 2)
        with torch.no_grad():
            for coefficient in delta.coefficients:
                coefficient.normal_()
        s, h, t, r = states(), torch.tensor([0, 1, 2]), torch.tensor([1, 2, 4]), torch.tensor([0, 1, 0])
        expected = torch.zeros(3)
        for i, (a, b) in enumerate(delta.blocks):
            left = delta.norms[a](s["views"][a]) * s["masks"][a].unsqueeze(-1)
            right = delta.norms[b](s["views"][b]) * s["masks"][b].unsqueeze(-1)
            for j in range(3):
                matrix = (delta.left[i] * delta.coefficients[i][r[j]]).matmul(delta.right[i].t())
                expected[j] += left[h[j]].matmul(matrix).dot(right[t[j]]) / 2
        assert_tensor_close(delta(delta.project(s), h, t, r), expected)

    def test_capacity_controls(self):
        for count in (1, 2, 3, 4):
            names = ["v%d" % i for i in range(count)]
            full = LayerReadout(8, 3, names, 2, "full")
            diag = LayerReadout(8, 3, names, 2, "diag_wide")
            concat = LayerReadout(8, 3, names, 2, "concat")
            self.assertEqual(full.bank_parameters(), diag.bank_parameters())
            self.assertLessEqual(abs(concat.budget_error), (2 * count * 8 + 3) / 2)

    def test_diagonal_capacity_is_preserved_and_full_is_nested(self):
        full = LayerReadout(4, 2, ["main", "attribute"], 2, "full", init_seed=42)
        diag = LayerReadout(4, 2, ["main", "attribute"], 2, "diag", init_seed=42)
        with torch.no_grad():
            for i, pair in enumerate(diag.blocks):
                j = full.blocks.index(pair)
                self.assertEqual(diag.ranks[i], 4)
                assert_tensor_close(diag.left[i], full.left[j])
                assert_tensor_close(diag.right[i], full.right[j])
                diag.coefficients[i].normal_()
                full.coefficients[j].copy_(diag.coefficients[i])
        s, h, t, r = states(), torch.tensor([0, 1]), torch.tensor([1, 2]), torch.tensor([0, 1])
        assert_tensor_close(diag(diag.project(s), h, t, r), full(full.project(s), h, t, r))

    def test_composite_matrix_penalty_identity_and_scale_invariance(self):
        delta = LayerReadout(4, 2, ["main", "attribute"], 2)
        diagonal, cross = [], []
        with torch.no_grad():
            for i, (a, b) in enumerate(delta.blocks):
                delta.coefficients[i].normal_(0, 0.2)
                matrices = [(delta.left[i] * delta.coefficients[i][r]).matmul(delta.right[i].t()) for r in range(2)]
                value = sum(m.pow(2).sum() / 4 for m in matrices) / 2
                (diagonal if a == b else cross).append(value)
        expected = sum(diagonal) / len(diagonal) + 10 * sum(cross) / len(cross)
        assert_tensor_close(delta.penalty(10), expected)
        before = delta.penalty(10).detach().clone()
        with torch.no_grad():
            delta.left[0].mul_(3)
            delta.right[0].div_(3)
        assert_tensor_close(delta.penalty(10), before)
        delta.penalty(10).backward()
        self.assertTrue(all(c.grad is not None and torch.isfinite(c.grad).all() for c in delta.coefficients))

    def test_base_distmult_and_complex_constraints(self):
        base = BaseReadout(4, 1)
        z, h, t, r = states()["fused"], torch.tensor([0]), torch.tensor([1]), torch.tensor([0])
        with torch.no_grad():
            base.coefficients.weight[:] = torch.tensor([[1., 2., 3., 4., 0., 0.]])
        expected = (z[0] * z[1] * torch.tensor([1., 2., 3., 4.])).sum() / 2
        assert_tensor_close(base(z, h, t, r).squeeze(), expected)
        assert_tensor_close(base(z, h, t, r), base(z, t, h, r))
        with torch.no_grad():
            base.coefficients.weight[:] = torch.tensor([[1., 2., 1., 2., 3., 4.]])
        sx, sy, tx, ty = z[0, :2], z[0, 2:], z[1, :2], z[1, 2:]
        expected = ((sx * tx + sy * ty) * torch.tensor([1., 2.]) +
                    (sx * ty - sy * tx) * torch.tensor([3., 4.])).sum() / 2
        assert_tensor_close(base(z, h, t, r).squeeze(), expected)
        self.assertNotEqual(float(base(z, h, t, r).detach()), float(base(z, t, h, r).detach()))

    def test_symmetric_and_skew_matrix_decomposition(self):
        matrix = torch.randn(4, 4)
        symmetric, skew = (matrix + matrix.t()) / 2, (matrix - matrix.t()) / 2
        assert_tensor_close(matrix, symmetric + skew)
        x, y = torch.randn(4), torch.randn(4)
        assert_tensor_close(x.matmul(symmetric).dot(y), y.matmul(symmetric).dot(x))
        assert_tensor_close(x.matmul(skew).dot(y), -y.matmul(skew).dot(x))


class DataTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="hhin_cross_test_")
        self.root = Path(self.tmp.name)
        self.source = fixture(self.root)
        self.ds = Dataset(self.root, "toy")

    def tearDown(self):
        self.tmp.cleanup()

    def test_directional_labels_not_inferred_from_types(self):
        known = positive_sets(np.array([[0, 1, 0]]), self.ds)
        self.assertEqual(known[(0, 0)], {1})
        self.assertNotIn((1, 0), known)
        self.ds.symmetric.add(0)
        self.assertEqual(positive_sets(np.array([[0, 1, 0]]), self.ds)[(1, 0)], {0})

    def test_reciprocal_graph_group_isolation(self):
        self.ds.train = np.vstack([self.ds.train, [1, 0, 0], [3, 0, 0]])
        graph, valid, _, removed = split_edges(self.ds, 123)
        def groups(rows):
            return {(min(h, t), max(h, t)) for h, t, r in rows if r == 0}
        self.assertFalse(groups(graph) & groups(valid))
        self.assertFalse(groups(graph) & groups(self.ds.test))
        self.assertGreater(removed, 0)

    def test_semantic_train_only_and_fixed_seeds(self):
        graph = split_edges(self.ds, 123)[0]
        first = semantic_profiles(self.ds, graph, 321)
        self.ds.test[:] = [1, 7, 0]
        second = semantic_profiles(self.ds, graph, 321)
        np.testing.assert_array_equal(first[0], second[0])
        np.testing.assert_array_equal(first[1], second[1])

    def test_matched_track_has_one_train_topology_and_separate_hashes(self):
        args = options(self.root, "hgb")
        prepared = prepare(self.ds, args, self.root / "prepared")
        for key in ("matched_valid", "matched_test"):
            self.assertEqual(prepared[key]["width"], 3)
            matrix = prepared[key]["labels"].reshape(-1, 3)
            np.testing.assert_array_equal(matrix[:, 0], np.ones(len(matrix)))
            self.assertFalse(matrix[:, 1:].any())
        self.assertFalse(prepared["audit"]["test_topology_encoder_access"])
        self.assertTrue((self.root / "prepared" / "protocol_audit.json").exists())
        self.assertTrue((self.root / "prepared" / "node_features.npz").exists())

    def test_sampler_type_unique_filtered(self):
        graph = split_edges(self.ds, 123)[0]
        query, known = target_array(graph, self.ds), positive_sets(graph, self.ds)
        negative, _ = Sampler(self.ds, graph, 1).negatives(query, 2, known, "train", 42)
        for (h, _, r), tails in zip(query, negative):
            self.assertEqual(len(set(tails)), 2)
            self.assertTrue(all(t not in known[(h, r)] and t != h and self.ds.types[t] == 0 for t in tails))

    def test_hgb_matches_small_dense_reference(self):
        topology = np.concatenate([self.ds.train, self.ds.test])
        binary = np.zeros((self.ds.n, self.ds.n), dtype=np.int64)
        for h, t, _ in topology:
            binary[h, t] = binary[t, h] = 1
        two = (binary.dot(binary) > 0) & (binary == 0) & (~np.eye(self.ds.n, dtype=bool))
        rng, expected, labels = random.Random(1), [], []
        for raw_r in self.ds.targets:
            selected = self.ds.test[self.ds.test[:, 2] == raw_r]
            for h in sorted(set(selected[:, 0])):
                tails = sorted(selected[selected[:, 0] == h, 1])
                pool = np.flatnonzero(two[h] & (self.ds.types == self.ds.schema[raw_r][1])).tolist()
                expected.extend((h, t, self.ds.rindex[raw_r]) for t in tails)
                labels.extend([1] * len(tails))
                sampled = rng.choices(pool, k=len(tails)) if pool else []
                expected.extend((h, t, self.ds.rindex[raw_r]) for t in sampled)
                labels.extend([0] * len(sampled))
        actual = hgb_candidates(self.ds, self.ds.test, topology)
        np.testing.assert_array_equal(actual["edges"], expected)
        np.testing.assert_array_equal(actual["labels"], labels)

    def test_hgb_empty_pool_no_random_fallback(self):
        tiny = SimpleNamespace(n=3, types=np.zeros(3, dtype=np.int64), targets=[0], rindex={0: 0}, schema={0: (0, 0)})
        complete = np.array([[0, 1, 0], [0, 2, 0], [1, 2, 0]])
        actual = hgb_candidates(tiny, complete[:1], complete)
        self.assertEqual(actual["empty_negative_heads"], 1)
        np.testing.assert_array_equal(actual["labels"], [1])

    def test_prepare_refuses_undefined_relation_auc(self):
        self.ds.train = np.array([[i, j, 0] for i in range(8) for j in range(8) if i != j])
        args = options(self.root, "hgb")
        with self.assertRaises(ValueError):
            prepare(self.ds, args, self.root / "undefined")

    def test_zip_read_without_extract_and_directory_precedence(self):
        archive = self.root / "ziptoy.zip"
        with zipfile.ZipFile(str(archive), "w") as z:
            for p in self.source.iterdir():
                z.write(str(p), "ziptoy/" + p.name)
        before = set(self.root.iterdir())
        zipped = Dataset(self.root, "ziptoy")
        self.assertEqual(before, set(self.root.iterdir()))
        np.testing.assert_array_equal(zipped.train, self.ds.train)
        with zipfile.ZipFile(str(self.root / "toy.zip"), "w"):
            pass
        self.assertTrue(Dataset(self.root, "toy").source.is_dir())

    def test_negative_labeled_input_rejected(self):
        with (self.source / "link.dat.test").open("a", encoding="utf-8") as stream:
            stream.write("0\t6\t0\t0\n")
        with self.assertRaises(ValueError):
            Dataset(self.root, "toy")

    def test_joint_chunk_gradients_match_direct_loss(self):
        args = options(self.root)
        prepared = prepare(self.ds, args, self.root / "prepared")
        seed_all(42)
        encoder = Encoder(self.ds, prepared, 4, 0, "cpu")
        base, delta = BaseReadout(4, 1), LayerReadout(4, 1, encoder.names, 2)
        with torch.no_grad():
            for coefficient in delta.coefficients:
                coefficient.normal_(0, 0.1)
        other = copy.deepcopy((encoder, base, delta))
        positives = prepared["train"]
        negatives = prepared["sampler"].negatives(positives, 1, prepared["known"], "train", 42)[0]
        backward_edges(encoder(), base, delta, positives, negatives, args)
        states2 = other[0]()
        tails = np.column_stack([positives[:, 1], negatives])
        edges = np.column_stack([np.repeat(positives[:, 0], 2), tails.ravel(), np.repeat(positives[:, 2], 2)])
        h, t, r = tensor_edges(edges, "cpu")
        score = other[1](states2["fused"], h, t, r) + other[2](other[2].project(states2), h, t, r)
        edge_loss(score.reshape(-1, 2), args.bpr_weight).backward()
        for module, reference in zip((encoder, base, delta), other):
            for p, q in zip(module.parameters(), reference.parameters()):
                self.assertEqual(p.grad is None, q.grad is None)
                if p.grad is not None:
                    assert_tensor_close(p.grad, q.grad, rtol=2e-4, atol=2e-6)
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in encoder.parameters() if p.grad is not None), 0)

    def test_frozen_encoder_has_no_gradient(self):
        args = options(self.root)
        prepared = prepare(self.ds, args, self.root / "prepared")
        encoder = Encoder(self.ds, prepared, 4, 0, "cpu")
        base, delta = BaseReadout(4, 1), LayerReadout(4, 1, encoder.names, 2)
        for p in list(encoder.parameters()) + list(base.parameters()):
            p.requires_grad_(False)
        negatives = prepared["sampler"].negatives(prepared["train"], 1, prepared["known"], "train", 42)[0]
        backward_edges(encoder(), base, delta, prepared["train"], negatives, args)
        self.assertTrue(all(p.grad is None for p in encoder.parameters()))
        self.assertTrue(all(p.grad is None for p in base.parameters()))
        self.assertGreater(sum(float(c.grad.abs().sum()) for c in delta.coefficients), 0)

    def test_warm_training_never_scores_test_candidates(self):
        import train
        args = options(self.root)
        prepared = prepare(self.ds, args, self.root / "prepared")
        original = train.evaluate
        def checked(encoder, base, delta, candidates, *pos, **kw):
            self.assertIsNot(candidates, prepared["test"])
            self.assertIsNot(candidates, prepared["matched_test"])
            return original(encoder, base, delta, candidates, *pos, **kw)
        with mock.patch("train.evaluate", side_effect=checked):
            warm_start(self.ds, prepared, args, 42, False, self.root / "warm")

    def test_resume_optimizer_monitor_and_anchor_match_uninterrupted_cpu(self):
        import train
        args = options(self.root)
        args.matrix_penalty, args.anchor_strength = 0.001, 1.0
        prepared = prepare(self.ds, args, self.root / "prepared")
        warm = warm_start(self.ds, prepared, args, 42, False, self.root / "warm")
        run_condition(self.ds, prepared, args, 42, "full", warm, self.root / "continuous")
        original = train.save_checkpoint
        def interrupt_after_save(path, payload):
            original(path, payload)
            if Path(path).name == "latest.pt" and payload["epoch"] == 1:
                raise KeyboardInterrupt("simulated process interruption")
        with mock.patch("train.save_checkpoint", side_effect=interrupt_after_save):
            with self.assertRaises(KeyboardInterrupt):
                run_condition(self.ds, prepared, args, 42, "full", warm, self.root / "resumed")
        run_condition(self.ds, prepared, args, 42, "full", warm, self.root / "resumed")
        a = torch.load(str(self.root / "continuous" / "checkpoint.pt"), map_location="cpu")
        b = torch.load(str(self.root / "resumed" / "checkpoint.pt"), map_location="cpu")
        self.assertEqual(a["epoch"], b["epoch"])
        for group in ("encoder", "base", "delta"):
            for key in a[group]:
                assert_tensor_close(a[group][key], b[group][key], atol=1e-7)
        # Also compare CURRENT learned states and optimizer moments; a best=0
        # checkpoint alone would make a resume test vacuous.
        a = torch.load(str(self.root / "continuous" / "latest.pt"), map_location="cpu")
        b = torch.load(str(self.root / "resumed" / "latest.pt"), map_location="cpu")
        self.assertEqual(a["monitor"], b["monitor"])
        for group in ("encoder", "base", "delta"):
            for key in a["current"][group]:
                assert_tensor_close(a["current"][group][key], b["current"][group][key], atol=1e-7)
        self.assertTrue(any(not torch.equal(a["current"]["encoder"][k], warm["encoder"][k]) for k in warm["encoder"]))
        for key, state in a["optimizer"]["state"].items():
            for field, value in state.items():
                other = b["optimizer"]["state"][key][field]
                if torch.is_tensor(value):
                    assert_tensor_close(value, other, atol=1e-7)
                else:
                    self.assertEqual(value, other)

    def test_selection_track_is_predeclared_and_not_test_driven(self):
        args = options(self.root)
        args.selection_track = "matched"
        prepared = prepare(self.ds, args, self.root / "prepared")
        encoder = Encoder(self.ds, prepared, 4, 0, "cpu")
        base = BaseReadout(4, 1)
        def report(value):
            return {"auc": value, "mrr": value, "hits10": 1.0, "per_relation": []}
        sequence = [{"benchmark": report(b), "matched": report(m)} for b, m in
                    [(0.9, 0.4), (0.85, 0.7), (0.8, 0.6)]]
        with mock.patch("train.validate", side_effect=sequence):
            record = train_stage(self.ds, prepared, args, 42, "base", encoder, base, None,
                                 self.root / "selection", fine=True)
        self.assertEqual(record["epoch"], 1)
        self.assertEqual(record["valid"]["auc"], 0.7)
        self.assertEqual(record["validation"]["benchmark"]["auc"], 0.85)


class MetricTests(unittest.TestCase):
    def test_metric_rejects_invalid_candidate_labels_and_width(self):
        candidate = strict_candidates(np.array([[0, 1, 0]]), np.array([[2]]))
        candidate["labels"][1] = 2
        with self.assertRaises(ValueError):
            metrics(np.ones(2), candidate, [0], "strict")
        candidate["labels"][1], candidate["width"] = 0, 0
        with self.assertRaises(ValueError):
            metrics(np.ones(2), candidate, [0], "strict")
    def test_anchor_zero_at_warm_and_nonzero_gradient_after_change(self):
        parameter = torch.nn.Parameter(torch.tensor([1., 2.]))
        reference = [parameter.detach().clone()]
        self.assertEqual(float(proximal_penalty([parameter], reference).detach()), 0)
        with torch.no_grad():
            parameter.add_(0.1)
        penalty = proximal_penalty([parameter], reference)
        penalty.backward()
        self.assertGreater(float(penalty.detach()), 0)
        self.assertGreater(float(parameter.grad.abs().sum()), 0)

    def test_lr_plateau_uses_epochs_and_ignores_tiny_progress(self):
        p = torch.nn.Parameter(torch.ones(1))
        optimizer = torch.optim.AdamW([p], lr=0.1)
        args = SimpleNamespace(min_delta=0.01, lr_patience=2)
        monitor = Plateau(optimizer, args, initial=0.8)
        monitor.step(0.800001, 1)
        monitor.step(0.800002, 2)
        self.assertAlmostEqual(optimizer.param_groups[0]["lr"], 0.05)
        self.assertEqual(monitor.stale, 2)
        monitor.step(0.82, 3)
        self.assertEqual(monitor.stale, 0)
        recovered = Plateau(optimizer, args)
        recovered.load_state_dict(monitor.state_dict())
        self.assertEqual(recovered.state_dict(), monitor.state_dict())
    def test_auc_ties(self):
        self.assertEqual(auc_score(np.array([1, 0]), np.array([1., 1.])), 0.5)
        self.assertEqual(auc_score(np.array([1, 0]), np.array([2., 1.])), 1)

    def test_hgb_first_positive_vs_strict_per_positive(self):
        candidate = {"edges": np.array([[0, 1, 0], [0, 2, 0], [0, 3, 0], [0, 4, 0]]),
                     "labels": np.array([1, 1, 0, 0]), "width": 0}
        report = metrics(np.array([0.9, 0.1, 0.5, 0.4]), candidate, [0], "hgb")
        self.assertEqual(report["mrr"], 1)
        strict = strict_candidates(np.array([[0, 1, 0], [0, 2, 0]]), np.array([[3], [4]]))
        report = metrics(np.array([0.9, 0.5, 0.1, 0.4]), strict, [0], "strict")
        self.assertEqual(report["mrr"], 0.75)

    def test_relation_macro_not_pooled(self):
        candidate = strict_candidates(np.array([[0, 1, 0], [1, 2, 0], [2, 3, 1]]), np.array([[4], [4], [4]]))
        report = metrics(np.array([2., 1., 2., 1., 0., 1.]), candidate, [10, 20], "strict")
        self.assertEqual(report["auc"], 0.5)
        self.assertEqual(report["mrr"], 0.75)
        self.assertEqual(report["per_relation"][1]["relation"], 20)

    def test_strict_average_tie_rank(self):
        candidate = strict_candidates(np.array([[0, 1, 0]]), np.array([[2, 3]]))
        self.assertEqual(metrics(np.ones(3), candidate, [0], "strict")["mrr"], 0.5)


class RunnerTests(unittest.TestCase):
    def test_five_files_python37_syntax(self):
        files = sorted(HERE.glob("*.py"))
        self.assertEqual(len(files), 5)
        for path in files:
            source = path.read_text(encoding="utf-8")
            if sys.version_info >= (3, 8):
                ast.parse(source, feature_version=(3, 7))
            else:
                ast.parse(source)

    def test_all_conditions_five_seeds_resume_manifest_and_no_source_mutation(self):
        with tempfile.TemporaryDirectory(prefix="hhin_cross_cli_") as root:
            root = Path(root)
            source = fixture(root)
            hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source.iterdir()}
            output = root / "outputs"
            command = [sys.executable, str(HERE / "run.py"), "paper", "--data-root", str(root),
                       "--datasets", "toy", "--output", str(output), "--protocol", "strict",
                       "--dim", "4", "--rank", "1", "--epochs", "1", "--fine-epochs", "1",
                       "--eval-every", "1", "--eval-negatives", "2", "--threads", "1", "--dropout", "0",
                       "--audit-negatives", "2", "--conditions", "base", "diag", "diag_wide", "full", "flat", "frozen",
                       "--device", "cpu", "--batch-size", "4"]
            plan = subprocess.run(command + ["--plan"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            self.assertEqual(plan.returncode, 0, plan.stdout)
            self.assertFalse(output.exists())
            process = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            self.assertEqual(process.returncode, 0, process.stdout[-12000:])
            with (output / "results.csv").open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 30)
            self.assertEqual({int(r["seed"]) for r in rows}, set(range(42, 47)))
            for key in ("split_hash", "valid_candidates_hash", "test_candidates_hash", "semantic_hash"):
                self.assertEqual(len({r[key] for r in rows}), 1)
            full = {r["seed"]: r for r in rows if r["condition"] == "full"}
            for r in rows:
                if r["condition"] == "frozen":
                    self.assertEqual(r["encoder_trainable"], "0")
                    self.assertEqual(r["initial_val_auc"], full[r["seed"]]["initial_val_auc"])
                    self.assertEqual(r["initial_val_mrr"], full[r["seed"]]["initial_val_mrr"])
            first_summary = (output / "summary.csv").read_bytes()
            process = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            self.assertEqual(process.returncode, 0, process.stdout[-12000:])
            self.assertEqual(first_summary, (output / "summary.csv").read_bytes())
            changed = subprocess.run(command + ["--lr", "0.003"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            self.assertNotEqual(changed.returncode, 0)
            self.assertIn("Manifest differs", changed.stdout)
            self.assertEqual(hashes, {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source.iterdir()})
            # External scoring uses the identical locked edges/labels and rejects
            # reordered predictions instead of silently reporting a fake baseline.
            candidates = output / "toy" / "_data" / "candidates.npz"
            prediction = output / "toy" / "seed_42" / "full" / "predictions.npz"
            score_command = [sys.executable, str(HERE / "run.py"), "score", "--candidate-file", str(candidates),
                             "--prediction-file", str(prediction), "--output", str(root / "external"), "--device", "cpu"]
            scored = subprocess.run(score_command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            self.assertEqual(scored.returncode, 0, scored.stdout)
            report = json.loads((root / "external" / "metrics.json").read_text())
            expected = next(r for r in rows if r["seed"] == "42" and r["condition"] == "full")
            self.assertAlmostEqual(report["auc"], float(expected["test_auc"]))
            with np.load(str(prediction)) as packed:
                np.savez_compressed(str(root / "bad.npz"), edges=packed["edges"][::-1], scores=packed["scores"])
            bad_command = [sys.executable, str(HERE / "run.py"), "score", "--candidate-file", str(candidates),
                           "--prediction-file", str(root / "bad.npz"), "--output", str(root / "bad_result"), "--device", "cpu"]
            rejected = subprocess.run(bad_command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("External edge order/content differs", rejected.stdout)
            self.assertFalse((root / "bad_result").exists())
            audit_command = list(command)
            audit_command[2] = "audit"
            audit_command += ["--output", str(root / "audit")]
            audited = subprocess.run(audit_command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            self.assertEqual(audited.returncode, 0, audited.stdout)
            self.assertTrue((root / "audit" / "toy" / "_data" / "protocol_audit.json").exists())
            self.assertFalse(list((root / "audit").rglob("checkpoint.pt")))
            self.assertFalse((root / "audit" / "results.csv").exists())


class PairStructureTests(unittest.TestCase):
    def setUp(self):
        self.ds = SimpleNamespace(n=7, types=np.array([0,0,0,0,1,1,1]), main_types={0})
        self.graph = np.array([(0,1,0),(1,2,0),(2,3,0),(0,4,1),(4,2,1),(1,5,1),(5,3,1),(2,6,1),(0,0,0)])
        from data import PairFeatures
        self.builder = PairFeatures(self.ds, self.graph, head_chunk=2, query_chunk=2)

    def test_sparse_pair_features_equal_dense_pair_deleted_graph(self):
        queries = np.array([(h,t,0) for h in range(4) for t in range(4)])
        actual = np.expm1(self.builder.raw(queries))
        all_a, main_a = self.builder.all.toarray(), self.builder.main.toarray()
        for i,(h,t,_) in enumerate(queries):
            b, m = all_a.copy(), main_a.copy()
            b[h,t] = b[t,h] = m[h,t] = m[t,h] = 0
            degree = b.sum(1)
            cn, mc = b.dot(b)[h,t], m.dot(m)[h,t]
            w3, mw3 = b.dot(b).dot(b)[h,t], m.dot(m).dot(m)[h,t]
            inv = 1/np.maximum(degree,1)
            ra, mr = (b[h]*b[t]*inv).sum(), (m[h]*m[t]*inv).sum()
            expected = [degree[h],degree[t],cn,w3,ra,mc,cn-mc,mw3,w3-mw3,mr,ra-mr]
            np.testing.assert_allclose(actual[i],expected,rtol=2e-5,atol=2e-5)

    def test_query_edge_cannot_create_training_shortcut(self):
        from data import PairFeatures
        query = np.array([[0,1,0]])
        removed = self.graph[~(((self.graph[:,0]==0)&(self.graph[:,1]==1))|
                              ((self.graph[:,0]==1)&(self.graph[:,1]==0)))]
        np.testing.assert_allclose(self.builder.raw(query),PairFeatures(self.ds,removed).raw(query),rtol=1e-6,atol=1e-6)

    def test_bipartite_three_walk_recovers_signal_missing_from_common_neighbors(self):
        from data import PairFeatures
        ds = SimpleNamespace(n=4,types=np.array([0,1,0,1]),main_types={0,1})
        graph = np.array([[0,1,0],[1,2,0],[2,3,0]])
        values = np.expm1(PairFeatures(ds,graph).raw(np.array([[0,3,0]])))[0]
        self.assertEqual(values[2],0)
        self.assertAlmostEqual(values[3],1)

    def test_pair_head_zero_start_and_capacity_matched_pooled(self):
        from model import PairScorer
        full = PairScorer(2,np.zeros(11,dtype=np.float32),np.ones(11,dtype=np.float32))
        pooled = PairScorer(2,np.zeros(11,dtype=np.float32),np.ones(11,dtype=np.float32),pooled=True)
        a,b = sum(p.numel() for p in full.parameters()),sum(p.numel() for p in pooled.parameters())
        self.assertLessEqual(abs(a-b)/float(a),0.02)
        self.assertEqual(len(pooled.columns),5)
        score = full(torch.randn(6,11),torch.tensor([0,0,0,1,1,1]))
        self.assertTrue(torch.equal(score,torch.zeros_like(score)))
        score.sum().backward()
        self.assertGreater(float(full.linear.weight.grad.abs().sum()),0)
        self.assertGreater(float(full.network[-1].weight.grad.abs().sum()),0)

    def test_pair_gradient_chunking_matches_direct_loss(self):
        from model import HybridReadout
        args = options(Path("."))
        q,n = np.array([[0,1,0],[1,2,0],[2,4,0]]),np.array([[2,3],[3,4],[0,1]])
        seed_all(19)
        s = states()
        s["fused"].requires_grad_(True)
        for value in s["views"].values():
            value.requires_grad_(True)
        s2 = copy.deepcopy(s)
        b = BaseReadout(4,1)
        d = HybridReadout(4,1,["main","attribute"],2,42,np.zeros(11,dtype=np.float32),np.ones(11,dtype=np.float32))
        with torch.no_grad():
            d.pair_head.linear.weight.normal_(std=0.1)
            d.pair_head.network[-1].weight.normal_(std=0.1)
        b2,d2 = copy.deepcopy(b),copy.deepcopy(d)
        values = np.random.RandomState(1).normal(size=(3,3,11)).astype(np.float32)
        args.batch_size = 2
        backward_edges(s,b,d,q,n,args,pair_values=values)
        tails = np.column_stack([q[:,1],n])
        edges = np.column_stack([np.repeat(q[:,0],3),tails.ravel(),np.repeat(q[:,2],3)])
        h,t,r = tensor_edges(edges,"cpu")
        scores = b2(s2["fused"],h,t,r)+d2(d2.project(s2),h,t,r,torch.tensor(values.reshape(-1,11)))
        edge_loss(scores.reshape(3,3),args.bpr_weight).backward()
        for a,z in zip(list(b.parameters())+list(d.parameters()),list(b2.parameters())+list(d2.parameters())):
            if a.grad is None or z.grad is None:
                self.assertIs(a.grad,z.grad)
            else:
                assert_tensor_close(a.grad,z.grad,atol=2e-6)
        assert_tensor_close(s["fused"].grad,s2["fused"].grad,atol=2e-6)

    def test_full_preserves_pooled_and_degenerates_without_auxiliary_paths(self):
        from model import PairScorer
        mean,scale = np.zeros(11,dtype=np.float32),np.ones(11,dtype=np.float32)
        seed_all(9); full = PairScorer(1,mean,scale)
        seed_all(9); pooled = PairScorer(1,mean,scale,pooled=True)
        a,b = dict(full.named_parameters()),dict(pooled.named_parameters())
        for key in b:
            assert_tensor_close(a[key],b[key],atol=0,rtol=0)
        with torch.no_grad():
            pooled.linear.weight.normal_()
            pooled.network[-1].weight.normal_()
            for key in b:
                a[key].copy_(b[key])
        values,r = torch.randn(5,11),torch.zeros(5,dtype=torch.long)
        assert_tensor_close(full(values,r),pooled(values,r),atol=0,rtol=0)
        full(values,r).sum().backward()
        self.assertGreater(float(full.hierarchy.weight.grad.abs().sum()),0)
        values[:,[5,7,9]] = values[:,[2,3,4]]
        with torch.no_grad():
            full.hierarchy.weight.normal_()
        assert_tensor_close(full(values,r),pooled(values,r),atol=0,rtol=0)


class MatchedBackboneTests(unittest.TestCase):
    def test_segment_softmax_values_and_gradients_match_dense(self):
        from model import segment_softmax
        target = torch.tensor([0,0,1,1,1])
        logits = torch.tensor([[10000.,-10000.],[10001.,-10002.],[-10000.,1.],[-10002.,2.],[-9999.,3.]],requires_grad=True)
        expected = torch.zeros_like(logits)
        for node in range(2):
            expected[target==node] = torch.softmax(logits[target==node],dim=0)
        actual = segment_softmax(logits,target,2)
        assert_tensor_close(actual,expected,atol=1e-7)
        weight = torch.arange(10,dtype=torch.float32).reshape(5,2)
        a = torch.autograd.grad((actual*weight).sum(),logits,retain_graph=True)[0]
        b = torch.autograd.grad((expected*weight).sum(),logits)[0]
        assert_tensor_close(a,b,atol=2e-6)

    def test_rgcn_basis_mean_aggregation_matches_dense_reference(self):
        from model import RGCNLayer
        graph = {"r0":(torch.tensor([0,1,2]),torch.tensor([2,2,1])),
                 "rev0":(torch.tensor([2,2,1]),torch.tensor([0,1,2]))}
        layer = RGCNLayer(4,graph,0)
        x = torch.randn(3,4)
        weight = layer.coefficients.matmul(layer.bases.reshape(2,-1)).reshape(2,4,4)
        result = layer.self_map(x)
        for i,key in enumerate(sorted(graph)):
            source,target = graph[key]
            for node in range(3):
                neighbor = source[target==node]
                if len(neighbor):
                    result[node] = result[node]+x[neighbor].matmul(weight[i]).mean(0)
        expected = torch.relu(layer.norm(x+result))
        assert_tensor_close(layer(x,graph),expected,atol=1e-6)

    def test_simplehgn_type_attention_matches_dense_reference(self):
        from model import SimpleHGNLayer
        layer = SimpleHGNLayer(4,3,0,heads=2)
        x = torch.randn(3,4)
        source,target,rel = torch.tensor([0,1,2,0,1,2]),torch.tensor([1,2,0,0,1,2]),torch.tensor([0,1,0,2,2,2])
        z = layer.fc(x).reshape(3,2,2)
        edge = layer.edge_fc(layer.edge(rel)).reshape(6,2,16)
        logits = torch.nn.functional.leaky_relu((z[source]*layer.left).sum(-1)+(z[target]*layer.right).sum(-1)+(edge*layer.edge_attention).sum(-1),0.2)
        weights = torch.zeros_like(logits)
        for node in range(3):
            weights[target==node] = torch.softmax(logits[target==node],dim=0)
        out = torch.zeros_like(z)
        for i in range(6):
            out[target[i]] = out[target[i]]+z[source[i]]*weights[i].unsqueeze(-1)
        expected = torch.relu(layer.norm(layer.residual(x)+out.reshape(3,4)))
        actual,attention = layer(x,source,target,rel)
        assert_tensor_close(actual,expected,atol=1e-6)
        assert_tensor_close(attention,weights,atol=1e-6)

    def test_warm_cosine_has_minimum_budget_and_resume_matches(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); fixture(root)
            args = options(root)
            args.warm_schedule,args.min_warm_epochs,args.warm_patience = "cosine",4,1
            args.epochs,args.eval_every = 4,1
            ds = Dataset(root,"toy")
            p = prepare(ds,args,root/"prepared")
            record = warm_start(ds,p,args,42,False,root/"warm")
            self.assertEqual(record["last_epoch"],4)
            with (root/"warm/history.csv").open() as stream:
                hist = list(csv.DictReader(stream))
            self.assertAlmostEqual(float(hist[-1]["lr_max"]),args.lr*0.05)

    def test_development_uses_validation_only_and_formal_choices_are_locked(self):
        with tempfile.TemporaryDirectory(prefix="hps_development_") as folder:
            root = Path(folder); fixture(root)
            common = [sys.executable,str(HERE/"run.py"),"develop","--data-root",str(root),"--datasets","toy",
                      "--output",str(root/"develop"),"--protocol","strict","--dim","4","--rank","1",
                      "--epochs","1","--fine-epochs","1","--eval-every","1","--eval-negatives","2",
                      "--audit-negatives","2","--batch-size","4","--threads","1","--device","cpu",
                      "--conditions","rgcn","simplehgn","neural","pooled","full","flat"]
            process = subprocess.run(common,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
            self.assertEqual(process.returncode,0,process.stdout[-12000:])
            choice = json.loads((root/"develop/choices.json").read_text())
            self.assertFalse(choice["test_evaluated"])
            self.assertEqual(len(choice["trials"]["toy"]),12)
            self.assertFalse(list((root/"develop").rglob("predictions.npz")))
            self.assertFalse(list((root/"develop").rglob("test_pair.npy")))
            self.assertTrue(all(t["test_evaluated"] is False for t in choice["trials"]["toy"]))
            formal = list(common); formal[2] = "paper"
            formal += ["--seeds","42","--choices",str(root/"develop/choices.json"),"--output",str(root/"paper")]
            process = subprocess.run(formal,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
            self.assertEqual(process.returncode,0,process.stdout[-12000:])
            with (root/"paper/results.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows),6)
            process = subprocess.run(formal,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
            self.assertEqual(process.returncode,0,process.stdout[-12000:])
            rejected = subprocess.run(formal+["--lr","0.003","--output",str(root/"wrong")],
                                      stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
            self.assertNotEqual(rejected.returncode,0)
            self.assertIn("Choices differ",rejected.stdout)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)

