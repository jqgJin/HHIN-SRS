"""Bounded synthetic tests: never launches real full-dataset training."""
import ast
import contextlib
import csv
import gzip
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest
import zipfile

import numpy as np
import torch

from data import (DRKG_TARGETS, atomic_json, contains, encode_keys, negative_tails,
                  prepare, raw_rows)
from model import Model, VARIANTS
from run import (checkpoint_load, evaluate, parser, run_task, summarize)

HERE = Path(__file__).resolve().parent


def fixtures(root):
    """Tiny graphs with real schemas, multiple sources, official splits and alias shortcuts."""
    root = Path(root)
    nodes = [("Compound::{}".format(i), "Compound") for i in range(8)]
    nodes += [("Disease::{}".format(i), "Disease") for i in range(8)]
    nodes += [("Gene::{}".format(i), "Gene") for i in range(6)]
    nodes += [("Pathway::{}".format(i), "Pathway") for i in range(3)]
    target = [("Compound::{}".format(i), "CtD", "Disease::{}".format((i + j) % 8))
              for i in range(8) for j in range(3)]
    context = []
    for i in range(8):
        for j in (0, 1):
            context.append(("Compound::{}".format(i), "CbG", "Gene::{}".format((i + j) % 6)))
            context.append(("Disease::{}".format(i), "DaG", "Gene::{}".format((i + 2 * j) % 6)))
    context += [("Gene::{}".format(i), "GpPW", "Pathway::{}".format(i % 3)) for i in range(6)]
    context += [("Gene::{}".format(i), "GiG", "Gene::{}".format((i + 1) % 6)) for i in range(6)]
    context += [(target[0][0], "CpD", target[0][2])]  # direct non-target shortcut must be removed
    text = "source\tmetaedge\ttarget\n" + "".join("\t".join(row) + "\n" for row in target + context)
    with zipfile.ZipFile(str(root / "hetionet-v1.0.0.zip"), "w") as z:
        z.writestr("fixture/hetnet/tsv/hetionet-v1.0-edges.sif.gz", gzip.compress(text.encode("utf-8")))
    drkg = []
    for i, (h, _, t) in enumerate(target):
        drkg.append((h, "DRUGBANK::treats::Compound:Disease", t))
        if i < 10:
            drkg.append((h, "Hetionet::CtD::Compound:Disease", t))
    drkg += [(h, "context::" + r, t) for h, r, t in context]
    raw = "".join("\t".join(row) + "\n" for row in drkg).encode("utf-8")
    with tarfile.open(str(root / "drkg.tar.gz"), "w:gz") as archive:
        info = tarfile.TarInfo("drkg.tsv"); info.size = len(raw)
        archive.addfile(info, io.BytesIO(raw))
        # This should never be extracted/loaded by the streaming adapter.
        raw_unused = b"unused embedding"
        info = tarfile.TarInfo("embed/DRKG_TransE_l2_entity.npy"); info.size = len(raw_unused)
        archive.addfile(info, io.BytesIO(raw_unused))
    alias = {name: name.replace("Compound::", "C:").replace("Disease::", "D:").replace("Gene::", "G:").replace("Pathway::", "P:")
             for name, _ in nodes}
    inverse_types = {"Compound": "DRUG", "Disease": "DIS", "Gene": "GENE"}
    target_splits = {"train": target[6:], "val": target[:3], "test": target[3:6]}
    with zipfile.ZipFile(str(root / "HQ_DIR.zip"), "w") as z:
        z.writestr("HQ_DIR/graph_files/nodes.csv", "".join(alias[name] + "\t" + inverse_types.get(typ, typ) + "\n" for name, typ in nodes))
        for split in ("train", "val", "test"):
            rows = [(alias[t], "DIS_DRUG", alias[h], "", "1", "DrugCentral")
                    for h, _, t in target_splits[split]]
            rows += [(alias[h], r, alias[t], "", "1", "source") for h, r, t in context] if split == "train" else []
            if split == "test":
                rows.append((alias["Gene::0"], "TEST_ONLY_CONTEXT", alias["Pathway::1"], "", "1", "source"))
            z.writestr("HQ_DIR/train_test_data/{}_sample.csv".format(split), "".join("\t".join(row) + "\n" for row in rows))
    return root


class PackageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.temp = tempfile.TemporaryDirectory(prefix="kg_full_test_")
        cls.root = fixtures(Path(cls.temp.name))
        cls.graphs = {dataset: prepare(cls.root, cls.root / "cache", dataset, neighbors=3)
                      for dataset in ("hetionet", "drkg", "openbiolink")}

    @classmethod
    def tearDownClass(cls):
        cls.graphs.clear()
        cls.temp.cleanup()

    def arguments(self):
        args = parser().parse_args(["all"])
        args.epochs = 2; args.eval_every = 1; args.patience = 2
        args.dim = 8; args.neighbors = 3
        args.batch_size = 8; args.negatives = 2
        args.aux_batch = 16; args.aux_negatives = 2; args.aux_batches = 0
        args.encode_chunk = 8; args.eval_batch = 2; args.candidate_chunk = 3
        args.eval_negatives = 2; args.device = "cpu"; args.threads = 2; args.log_every = 999
        args.output = self.root / "run_outputs"
        return args

    def test_01_python37_syntax(self):
        for name in ("run.py", "data.py", "model.py", "test_code.py"):
            text = (HERE / name).read_text(encoding="utf-8")
            if sys.version_info >= (3, 8):
                ast.parse(text, feature_version=7)
            else:
                ast.parse(text)

    def test_02_stream_schemas(self):
        self.assertEqual(next(raw_rows(self.root / "drkg.tar.gz", "drkg"))[0], "Compound::0")
        self.assertEqual(next(raw_rows(self.root / "HQ_DIR.zip", "openbiolink"))[1], "DIS_DRUG")
        self.assertFalse((self.root / "embed").exists())

    def test_03_split_and_alias_integrity(self):
        for graph in self.graphs.values():
            all_keys = encode_keys(graph.target_all, graph.n, graph.r)
            self.assertEqual(len(np.unique(all_keys)), 24)
            self.assertEqual(len(graph.context), 44)
            self.assertEqual(graph.meta["audit"]["direct_drug_disease_context_removed"], 1)
            for h, r, t in graph.context:
                names = [graph.meta["type_names"][graph.types[int(x)]] for x in (h, t)]
                self.assertNotEqual(set(names), {"Compound", "Disease"})
        graph = self.graphs["openbiolink"]
        self.assertEqual((len(graph.train), len(graph.valid), len(graph.test)), (18, 3, 3))
        self.assertNotIn("TEST_ONLY_CONTEXT", graph.meta["relations"])
        self.assertTrue(all(graph.meta["entities"][int(x)].startswith("C:") for x in graph.target_all[:, 0]))
        self.assertEqual(set(self.graphs["drkg"].meta["audit"]["target_source_counts"]), DRKG_TARGETS)

    def test_04_negative_filters(self):
        for graph in self.graphs.values():
            batch = np.asarray(graph.train[:5])
            neg = negative_tails(graph, batch, 20, np.random.RandomState(3))
            keys = ((batch[:, 0].astype(np.int64) * graph.r + batch[:, 1]) * graph.n)[:, None] + neg
            self.assertFalse(contains(graph.train_keys, keys).any())
            self.assertTrue(np.all(graph.types[neg] == graph.types[batch[:, 2]][:, None]))

    def test_05_path_sparse_exact(self):
        graph = self.graphs["hetionet"]
        dense = np.log1p(10 * (graph.drug_gene @ graph.disease_gene.T).toarray())
        block = graph.path_block(np.asarray(graph.heads[:3]), np.asarray(graph.tails[:4]))
        np.testing.assert_allclose(block, dense[:3, :4], atol=1e-6)
        h, t = np.asarray(graph.target_all[:4])[:, [0, 2]].T
        np.testing.assert_allclose(graph.path_pairs(h, t), dense[graph.head_pos[h], graph.tail_pos[t]], atol=1e-6)

    def test_06_all_models_and_complex_identity(self):
        graph = self.graphs["hetionet"]
        args = self.arguments()
        for variant in VARIANTS:
            model = Model(graph, variant, dim=8)
            batch = np.asarray(graph.train[:4])
            neg = negative_tails(graph, batch, 2, np.random.RandomState(10))
            loss = model.loss(torch.tensor(batch, dtype=torch.long), torch.tensor(neg))
            loss.backward()
            self.assertTrue(torch.isfinite(loss).item())
            for param in model.parameters():
                if param.grad is not None:
                    self.assertTrue(torch.isfinite(param.grad).all().item())
            model.eval()
            vectors = model.encoded_entities(4)
            h, r, t = torch.tensor(batch, dtype=torch.long).t()
            direct = model.pair_scores(vectors[h], model.relation(r), vectors[t])
            via_query = (model.query_vectors(vectors[h], model.relation(r)) * vectors[t]).sum(-1)
            self.assertTrue(torch.allclose(direct, via_query, atol=1e-6))

    def test_07_blocked_ranking_dense_reference(self):
        graph = self.graphs["hetionet"]
        args = self.arguments()
        model = Model(graph, "HHIN", dim=8, dropout=0)
        metrics, predictions = evaluate(model, graph, graph.test, args, torch.device("cpu"), "test", True)
        with torch.no_grad():
            vectors = model.encoded_entities(4)
            known = {}
            for h, r, t in graph.target_all:
                known.setdefault((int(h), int(r)), set()).add(int(t))
            for triple, actual in zip(graph.test, predictions["rank"]):
                h, r, t = map(int, triple)
                scores = (model.query_vectors(vectors[h:h + 1], model.relation(torch.tensor([r]))) @ vectors[torch.tensor(np.array(graph.tails), dtype=torch.long)].t()).numpy()[0]
                scores += args.path_weight * graph.path_block(np.array([h]), np.array(graph.tails))[0]
                true = scores[graph.tail_pos[t]]
                mask = np.array([int(x) not in known[(h, r)] for x in graph.tails])
                expected = 1 + np.sum(scores[mask] > true) + 0.5 * np.sum(scores[mask] == true)
                self.assertEqual(actual, expected)
        self.assertEqual(metrics["Queries"], len(graph.test))
        self.assertEqual(metrics["NegativeRatio"], 2)
        neg = predictions["negative_tails"]
        keys = ((graph.test[:, 0].astype(np.int64) * graph.r + graph.test[:, 1]) * graph.n)[:, None] + neg
        self.assertFalse(contains(np.sort(encode_keys(graph.target_all, graph.n, graph.r)), keys).any())

    def test_08_tie_midrank_and_chunk_invariance(self):
        graph = self.graphs["hetionet"]
        args = self.arguments()
        model = Model(graph, "DistMult", dim=8)
        with torch.no_grad():
            for p in model.parameters():
                p.zero_()
        small, pred = evaluate(model, graph, graph.test, args, torch.device("cpu"), "test", True)
        for triple, rank in zip(graph.test, pred["rank"]):
            count = sum(int(row[0]) == int(triple[0]) for row in graph.target_all)
            self.assertEqual(rank, 1 + 0.5 * (len(graph.tails) - count))
        args.candidate_chunk = 100; args.eval_batch = 100
        large, _ = evaluate(model, graph, graph.test, args, torch.device("cpu"), "test", True)
        self.assertEqual(small, large)

    def test_09_training_resume_and_summary(self):
        args = self.arguments()
        with contextlib.redirect_stdout(io.StringIO()):
            for dataset, graph in self.graphs.items():
                result = run_task(args, graph, "HHIN", 42, torch.device("cpu"))
                self.assertGreaterEqual(result["context_passes_trained"], 1)
                self.assertGreaterEqual(result["best_context_passes_trained"], 1)
                repeat = run_task(args, graph, "HHIN", 42, torch.device("cpu"))
                self.assertEqual(result, repeat)
            summarize(args.output)
        self.assertTrue((args.output / "summary.csv").is_file())
        # Delete only the generated completion marker to exercise the actual saved-epoch resume.
        generated = args.output / "hetionet/HHIN/seed_42/result.json"
        original_metrics = json.loads(generated.read_text(encoding="utf-8"))["test"]
        self.assertTrue(str(generated.resolve()).startswith(str(self.root.resolve()) + os.sep))
        generated.unlink()
        graph = self.graphs["hetionet"]
        with contextlib.redirect_stdout(io.StringIO()):
            resumed = run_task(args, graph, "HHIN", 42, torch.device("cpu"))
        self.assertEqual(resumed["test"], original_metrics)
        args.dim = 9
        with self.assertRaises(ValueError):
            run_task(args, graph, "HHIN", 42, torch.device("cpu"))

    def test_10_partial_epoch_replay_deterministic(self):
        graph = self.graphs["drkg"]
        args = self.arguments()
        args.output = self.root / "resume_reference"
        with contextlib.redirect_stdout(io.StringIO()):
            reference = run_task(args, graph, "NoPath", 43, torch.device("cpu"))
        # Simulate termination immediately before the epoch-2 checkpoint write.
        import run as runner
        original_save = runner.checkpoint_save
        args.output = self.root / "resume_interrupted"

        def interrupt(path, value):
            if Path(path).name == "last.pt" and value["epoch"] == 2:
                raise InterruptedError("synthetic crash")
            return original_save(path, value)

        runner.checkpoint_save = interrupt
        try:
            with self.assertRaises(InterruptedError), contextlib.redirect_stdout(io.StringIO()):
                run_task(args, graph, "NoPath", 43, torch.device("cpu"))
        finally:
            runner.checkpoint_save = original_save
        with contextlib.redirect_stdout(io.StringIO()):
            resumed = run_task(args, graph, "NoPath", 43, torch.device("cpu"))
        self.assertEqual(reference["test"], resumed["test"])

    def test_11_real_cli_all_datasets_and_controls(self):
        output = self.root / "cli_outputs"
        command = [sys.executable, str(HERE / "run.py"), "all", "--data-root", str(self.root),
                   "--cache", str(self.root / "cache"), "--output", str(output),
                   "--device", "cpu", "--threads", "2", "--seeds", "42", "--epochs", "2",
                   "--eval-every", "1", "--dim", "8", "--neighbors", "3", "--batch-size", "8",
                   "--negatives", "2", "--aux-batch", "16", "--aux-negatives", "2", "--aux-batches", "0",
                   "--eval-negatives", "2", "--eval-batch", "2", "--encode-chunk", "8", "--candidate-chunk", "3"]
        result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
        self.assertEqual(result.returncode, 0, result.stdout[-6000:])
        completed = sorted(output.glob("*/*/seed_*/result.json"))
        self.assertEqual(len(completed), 15)
        for path in completed:
            self.assertGreaterEqual(json.loads(path.read_text())["context_passes_trained"], 1)
        again = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
        self.assertEqual(again.returncode, 0, again.stdout[-3000:])
        self.assertEqual(again.stdout.count("SKIP completed"), 15)
        changed = subprocess.run(command + ["--dim", "9"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
        self.assertNotEqual(changed.returncode, 0)
        self.assertIn("NEW --output", changed.stdout)

    def test_12_full_coverage_selection_and_noaux_budget(self):
        graph = self.graphs["hetionet"]
        args = self.arguments()
        args.output = self.root / "coverage_test"
        args.aux_batches = 1; args.epochs = 4; args.patience = 1
        with contextlib.redirect_stdout(io.StringIO()):
            result = run_task(args, graph, "NoAux", 44, torch.device("cpu"))
        self.assertGreaterEqual(result["best_epoch"], 3)
        self.assertEqual(result["context_passes_trained"], 0)
        with (args.output / "hetionet/NoAux/seed_44/history.csv").open(encoding="utf-8-sig") as stream:
            history = list(csv.DictReader(stream))
        self.assertTrue(all(int(row["target_steps"]) == 3 for row in history))
        # NoAux retains the exact scheduled target-update budget while removing auxiliary gradients.
        self.assertTrue(all(int(row["context_edges_visited"]) == 0 for row in history))

    def test_13_fixed_gate_matches_full_initialization(self):
        graph = self.graphs["hetionet"]
        torch.manual_seed(42)
        full = Model(graph, "HHIN", dim=8, dropout=0)
        torch.manual_seed(42)
        fixed = Model(graph, "NoGate", dim=8, dropout=0)
        ids = torch.arange(graph.n)
        self.assertTrue(torch.allclose(full.encode(ids), fixed.encode(ids), atol=1e-7))


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(PackageTests)
    outcome = unittest.TextTestRunner(verbosity=2).run(suite)
    atomic_json(HERE / "validation" / "tests.json", {
        "python": sys.version, "torch": torch.__version__, "device": "cpu",
        "tests": outcome.testsRun, "failures": len(outcome.failures), "errors": len(outcome.errors),
        "scope": "synthetic schema/forward/backward/training/evaluation/epoch-replay tests; not real full training; not actual torch 1.6 execution",
        "passed": outcome.wasSuccessful()})
    sys.exit(0 if outcome.wasSuccessful() else 1)
