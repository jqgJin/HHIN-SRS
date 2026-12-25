"""Bounded synthetic verification; no real dataset training or downloads."""
import ast
import contextlib
import gzip
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from bridge import adjacency, prepare_bridge, raw_features
from data import atomic_json, negative_tails, prepare
from model import Model
from run import evaluate, parser, run_task, seed_all, summarize, tensor

HERE = Path(__file__).resolve().parent


def fixture(root):
    rows = []
    for i in range(8):
        for j in range(3):
            rows.append(("Compound::"+str(i), "CtD", "Disease::"+str((i+j) % 8)))
        for j in range(2):
            rows.append(("Compound::"+str(i), "CbG", "Gene::"+str((i+j) % 6)))
            rows.append(("Disease::"+str(i), "DaG", "Gene::"+str((i+2*j) % 6)))
    for i in range(6):
        rows.append(("Gene::"+str(i), "GpPW", "Pathway::"+str(i % 3)))
        rows.append(("Gene::"+str(i), "GiG", "Gene::"+str((i+1) % 6)))
    text = "source\tmetaedge\ttarget\n" + "".join("\t".join(row)+"\n" for row in rows)
    with zipfile.ZipFile(str(root / "hetionet-v1.0.0.zip"), "w") as z:
        z.writestr("hetionet-v1.0-edges.sif.gz", gzip.compress(text.encode("utf-8")))


class BridgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.temp = tempfile.TemporaryDirectory(prefix="bridge_test_", dir=str(HERE))
        cls.root = Path(cls.temp.name)
        fixture(cls.root)
        with contextlib.redirect_stdout(io.StringIO()):
            cls.graph = prepare(cls.root, cls.root / "cache", "hetionet", neighbors=3)
            cls.graph.bridge = prepare_bridge(cls.graph, cls.root / "pair_cache")

    @classmethod
    def tearDownClass(cls):
        # PairEvidence references Graph; break the cycle before Windows removes mmap files.
        cls.graph.bridge = None
        for name in ("context", "train", "valid", "test", "heads", "tails", "types", "attr_ids", "attr_rels"):
            value = getattr(cls.graph, name)
            if isinstance(value, np.memmap): value._mmap.close()
        cls.graph = None
        import gc
        gc.collect()
        cls.temp.cleanup()

    def args(self):
        args = parser().parse_args(["all"])
        args.epochs = 2; args.eval_every = 1; args.patience = 10
        args.dim = 8; args.neighbors = 3; args.dropout = .1
        args.batch_size = 8; args.negatives = 2
        args.aux_batch = int(math.ceil(len(self.graph.context)/2.0)); args.aux_batches = 1
        args.aux_negatives = 2; args.eval_negatives = 2
        args.encode_chunk = 8; args.eval_batch = 2; args.candidate_chunk = 3
        args.device = "cpu"; args.threads = 2; args.log_every = 999
        args.output = self.root / "outputs"
        return args

    def test_01_python37(self):
        for path in sorted(HERE.glob("*.py")):
            text = path.read_text(encoding="utf-8")
            import sys
            if sys.version_info >= (3, 8): ast.parse(text, feature_version=7)
            else: ast.parse(text)

    def test_02_exact_query_deletion(self):
        g = self.graph
        A, M = adjacency(g)
        features = raw_features(A, M, g.heads, g.tails)
        d = np.maximum(np.asarray(A.sum(axis=1)).ravel(), 1)
        for hi, h in enumerate(g.heads):
            for ti, t in enumerate(g.tails):
                for X, columns in ((A, [2, 3, 4]), (M, [5, 7, 9])):
                    B = X.toarray(); B[h, t] = B[t, h] = 0
                    expected = [(B @ B)[h, t], (B @ B @ B)[h, t], (B / d[None, :] @ B)[h, t]]
                    np.testing.assert_allclose(features[hi, ti, columns], expected, rtol=1e-10, atol=1e-10)
                self.assertEqual(features[hi, ti, 0], A[h].sum()-A[h, t])
        np.testing.assert_allclose(np.log1p(features), g.bridge.values, rtol=1e-6, atol=1e-6)

    def test_03_train_only_normalization(self):
        g = self.graph
        before = adjacency(g)[0].toarray()
        valid, test = g.valid, g.test
        try:
            g.valid = valid[::-1].copy(); g.test = test[::-1].copy()
            g.valid[:, 0] = g.heads[-1]; g.test[:, 0] = g.heads[-1]
            np.testing.assert_array_equal(before, adjacency(g)[0].toarray())
        finally:
            g.valid, g.test = valid, test
        bank = negative_tails(g, g.train, 16, np.random.RandomState(1847))
        rows = np.concatenate((g.bridge.pairs(g.train[:, 0], g.train[:, 2]),
                               g.bridge.pairs(np.repeat(g.train[:, 0], 16), bank.ravel())))
        np.testing.assert_allclose(g.bridge.mean, rows.mean(axis=0, dtype=np.float64), atol=1e-6)
        cached = prepare_bridge(g, self.root / "pair_cache")
        np.testing.assert_array_equal(cached.values, g.bridge.values)

    def test_04_paired_initialization_and_gradient(self):
        g = self.graph
        seed_all(42); pooled = Model(g, "Pooled", dim=8, dropout=0)
        seed_all(42); full = Model(g, "Full", dim=8, dropout=0)
        for key, value in pooled.state_dict().items():
            self.assertTrue(torch.equal(value, full.state_dict()[key]), key)
        self.assertEqual(sum(p.numel() for p in full.parameters() if p.requires_grad) -
                         sum(p.numel() for p in pooled.parameters() if p.requires_grad), 3)
        f = g.bridge.pairs(g.train[:, 0], g.train[:, 2])
        self.assertTrue(torch.equal(pooled.structural_score(f), full.structural_score(f)))
        full.structural_score(f).sum().backward()
        self.assertGreater(float(full.pair_head.hierarchy.weight.grad.abs().sum()), 0)
        # Same training dropout stream after reset despite the extra Full allocation.
        ids = torch.arange(g.n)
        pooled.dropout.p = .1; full.dropout.p = .1
        seed_all(12387); a = pooled.encode(ids)
        seed_all(12387); b = full.encode(ids)
        self.assertTrue(torch.equal(a, b))

    def test_05_evaluation_includes_structural_score(self):
        g = self.graph; args = self.args(); device = torch.device("cpu")
        seed_all(44); model = Model(g, "Full", dim=8, dropout=0)
        with torch.no_grad(): model.pair_head.hierarchy.weight.fill_(.25)
        metrics, pred = evaluate(model, g, g.test, args, device, "test", classify=True)
        with torch.no_grad():
            z = model.encoded_entities()
            b = tensor(g.test, device)
            expected = model.pair_scores(z[b[:, 0]], model.relation(b[:, 1]), z[b[:, 2]])
            expected += model.structural_score(g.bridge.pairs(g.test[:, 0], g.test[:, 2]))
        np.testing.assert_allclose(pred["positive_score"], expected.numpy(), atol=1e-6)
        scores = np.r_[pred["positive_score"], pred["negative_score"].ravel()]
        labels = np.r_[np.ones(len(g.test)), np.zeros(pred["negative_score"].size)]
        self.assertAlmostEqual(metrics["SampledAUC"], roc_auc_score(labels, scores))
        self.assertAlmostEqual(metrics["MRR"], (1.0/pred["rank"]).mean())
        # Candidate blocking is numerically equivalent.
        args.candidate_chunk = len(g.tails)
        other, _ = evaluate(model, g, g.test, args, device, "test", classify=True)
        self.assertAlmostEqual(metrics["MRR"], other["MRR"])

    def test_06_two_arm_training_early_checkpoint_and_resume(self):
        args = self.args(); g = self.graph
        real_evaluate = evaluate
        results = []
        for variant in ("Pooled", "Full"):
            counter = [0]
            def controlled(*a, **kw):
                metrics, predictions = real_evaluate(*a, **kw)
                if a[5] == "valid":
                    counter[0] += 1
                    metrics["MRR"] = .9 if counter[0] == 1 else .8
                return metrics, predictions
            with contextlib.redirect_stdout(io.StringIO()), patch("run.evaluate", side_effect=controlled):
                result = run_task(args, g, variant, 42, torch.device("cpu"))
            self.assertEqual(result["best_epoch"], 1)
            self.assertLess(result["best_context_passes_trained"], 1)
            self.assertGreaterEqual(result["context_passes_trained"], 1)
            with contextlib.redirect_stdout(io.StringIO()):
                again = run_task(args, g, variant, 42, torch.device("cpu"))
            self.assertEqual(result, again)
            folder = args.output / "hetionet" / variant / "seed_42"
            (folder / "result.json").unlink()
            (folder / "predictions.npz").unlink()
            with contextlib.redirect_stdout(io.StringIO()):
                resumed = run_task(args, g, variant, 42, torch.device("cpu"))
            self.assertEqual(result["test"], resumed["test"])
            results.append(result)
        with np.load(str(args.output / "hetionet/Pooled/seed_42/predictions.npz")) as p:
            with np.load(str(args.output / "hetionet/Full/seed_42/predictions.npz")) as f:
                np.testing.assert_array_equal(p["negative_tails"], f["negative_tails"])
        with contextlib.redirect_stdout(io.StringIO()): summarize(args.output)
        self.assertTrue((args.output / "paired_differences.csv").is_file())


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(BridgeTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    atomic_json(HERE / "validation/tests.json", {"tests": result.testsRun, "passed": result.wasSuccessful(),
        "failures": len(result.failures), "errors": len(result.errors), "torch": torch.__version__,
        "scope": "synthetic tests only; no real benchmark gains or actual legacy CUDA execution"})
    raise SystemExit(0 if result.wasSuccessful() else 1)
