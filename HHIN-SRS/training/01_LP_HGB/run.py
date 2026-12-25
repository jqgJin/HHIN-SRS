"""One entry point: check / smoke / paper. Five Python files, legacy dependencies."""
from __future__ import annotations

import argparse
import csv
import copy
import hashlib
import json
import math
import platform
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from data import Dataset, locate, prepare, array_hash
from train import warm_start, run_condition, write_csv, metrics, structural_probe


HERE = Path(__file__).resolve().parent
CONDITIONS = ("base", "diag", "diag_wide", "full", "flat", "frozen", "neural", "pooled", "cross", "rgcn", "simplehgn")
DEFAULT_CONDITIONS = ("rgcn", "simplehgn", "neural", "pooled", "full", "flat")
TRAINING_KEYS = ("protocol", "split_seed", "feature_seed", "candidate_seed", "dim", "rank", "epochs", "fine_epochs",
                 "patience", "warm_patience", "min_warm_epochs", "warm_schedule", "eval_every", "selection", "lr",
                 "encoder_lr_ratio", "weight_decay", "dropout", "matrix_penalty", "bpr_weight", "train_negatives",
                 "bank_negatives", "eval_negatives", "audit_negatives", "batch_size", "limit", "policy",
                 "selection_track", "anchor_strength", "cross_multiplier", "lr_patience", "min_delta", "path_head_chunk", "hierarchy_ridge")



def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "smoke", "audit", "probe", "develop", "paper", "score"), nargs="?", default="paper")
    parser.add_argument("--data-root", type=Path, default=HERE.parent)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--datasets", nargs="+", default=["amazon", "LastFM", "PubMed"])
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(42, 47)))
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=list(DEFAULT_CONDITIONS))
    parser.add_argument("--protocol", choices=("hgb", "strict"), default=None,
                        help="Default: hgb for paper/check, strict for sparse smoke")
    parser.add_argument("--relation-policy", type=Path, help="Optional JSON {dataset: [documented symmetric raw relation IDs]}")
    parser.add_argument("--split-seed", type=int, default=123)
    parser.add_argument("--feature-seed", type=int, default=321)
    parser.add_argument("--candidate-seed", type=int, default=1)
    parser.add_argument("--dim", type=int, default=64, help="Even dimension; same setting for every dataset")
    parser.add_argument("--rank", type=int, default=16, help="Cross rank K; preserved diagonal rank is L*K")
    parser.add_argument("--epochs", type=int, default=800, help="Maximum common warm epochs, NOT forced length")
    parser.add_argument("--fine-epochs", type=int, default=200)
    parser.add_argument("--min-warm-epochs", type=int, default=200)
    parser.add_argument("--warm-patience", type=int, default=160)
    parser.add_argument("--warm-schedule", choices=("cosine", "plateau"), default="cosine")
    parser.add_argument("--bank-negatives", type=int, default=16)
    parser.add_argument("--path-head-chunk", type=int, default=16, help="Bounded SciPy sparse row batch; never dense N by N")
    parser.add_argument("--development-seed", type=int, default=11)
    parser.add_argument("--probe-epochs", type=int, default=40, help="Structural-only diagnostic; never scores test")
    parser.add_argument("--lr-grid", type=float, nargs="+", default=[0.001, 0.002])
    parser.add_argument("--choices", type=Path, help="Validation-only choices.json from develop, never test-ranked choices")
    parser.add_argument("--patience", type=int, default=40, help="Epochs without validation improvement")
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--selection", choices=("auc", "balanced"), default="auc")
    parser.add_argument("--selection-track", choices=("benchmark", "matched"), default="benchmark",
                        help="Predeclare validation track; default preserves HGB-style selection")
    parser.add_argument("--lr-patience", type=int, default=15, help="Validation plateau epochs before halving LR")
    parser.add_argument("--min-delta", type=float, default=0.0001, help="Meaningful plateau progress; does not discard best checkpoints")
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--encoder-lr-ratio", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--matrix-penalty", type=float, default=0.0001)
    parser.add_argument("--cross-multiplier", type=float, default=10.0)
    parser.add_argument("--anchor-strength", type=float, default=1.0, help="Fine-stage equal-tensor quadratic anchor; 0 disables")
    parser.add_argument("--hierarchy-ridge", type=float, default=0.001, help="Zero-centred shrinkage on only 3*R hierarchy contrast weights")
    parser.add_argument("--bpr-weight", type=float, default=0.5)
    parser.add_argument("--train-negatives", type=int, default=4)
    parser.add_argument("--eval-negatives", type=int, default=10, help="Strict only; HGB controls its own count")
    parser.add_argument("--audit-negatives", type=int, default=10, help="Per-positive negatives on the separate matched track")
    parser.add_argument("--batch-size", type=int, default=4096, help="Positive queries per training score chunk")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:0")
    parser.add_argument("--limit", type=int, default=0, help="NON-FORMAL graph/positive cap for diagnostic runs")
    parser.add_argument("--plan", action="store_true", help="Print plan only; do not create output files")
    parser.add_argument("--candidate-file", type=Path, help="score mode: exported candidates.npz")
    parser.add_argument("--prediction-file", type=Path, help="score mode: NPZ with exact-order edges and scores")
    parser.add_argument("--score-track", choices=("benchmark", "matched"), default="benchmark")
    parser.add_argument("--score-split", choices=("valid", "test"), default="test")
    parser.add_argument("--model-name", default="external_unverified")
    args = parser.parse_args(argv)
    args.protocol = args.protocol or ("strict" if args.mode == "smoke" else "hgb")
    if any(not math.isfinite(getattr(args, name)) for name in
           ("lr", "encoder_lr_ratio", "weight_decay", "dropout", "matrix_penalty", "bpr_weight",
            "cross_multiplier", "anchor_strength", "min_delta", "hierarchy_ridge")):
        parser.error("All real-valued hyperparameters must be finite")
    for name in ("dim", "rank", "epochs", "fine_epochs", "patience", "eval_every", "train_negatives",
                 "eval_negatives", "audit_negatives", "batch_size", "threads", "lr_patience", "bank_negatives",
                 "min_warm_epochs", "warm_patience", "path_head_chunk", "probe_epochs"):
        if getattr(args, name) <= 0:
            parser.error("%s must be positive" % name)
    if (args.dim % 2 or args.lr <= 0 or args.encoder_lr_ratio <= 0 or
            not 0 <= args.dropout < 1 or args.limit < 0 or
            min(args.weight_decay, args.matrix_penalty, args.bpr_weight, args.anchor_strength, args.min_delta, args.hierarchy_ridge) < 0 or
            args.cross_multiplier < 1):
        parser.error("Invalid dimension, rate, dropout, limit, or regularizer")
    for name in ("seeds", "split_seed", "feature_seed", "candidate_seed"):
        values = getattr(args, name)
        values = values if isinstance(values, list) else [values]
        if any(not 0 <= seed < 2 ** 32 - 300000 for seed in values):
            parser.error("Seeds must be nonnegative and below 2**32-300000")
    for name in ("datasets", "seeds", "conditions"):
        if len(set(getattr(args, name))) != len(getattr(args, name)):
            parser.error("Duplicate %s" % name)
    if len({s.lower() for s in args.datasets}) != len(args.datasets):
        parser.error("Duplicate dataset names differing only in case")
    if any(Path(name).name != name or name in (".", "..") for name in args.datasets):
        parser.error("Dataset names must not contain paths")
    if (not args.lr_grid or len(set(args.lr_grid)) != len(args.lr_grid) or
            any(not math.isfinite(x) or x <= 0 for x in args.lr_grid)):
        parser.error("Learning-rate grid must have unique, finite positive rates")
    if not 0 <= args.development_seed < 2**32-300000 or args.development_seed in range(42,47):
        parser.error("Development seed must be valid and separate from formal seeds 42-46")
    args.hps = True
    args.choices_data = None
    if args.mode in ("develop", "probe"):
        args.seeds = [args.development_seed]
    args.data_root = args.data_root.resolve()
    if args.mode == "smoke":
        args.seeds, args.dim, args.rank = [42], min(args.dim, 16), min(args.rank, 2)
        args.epochs, args.fine_epochs, args.eval_every = min(args.epochs, 2), min(args.fine_epochs, 2), 1
        args.limit, args.eval_negatives = args.limit or 128, min(args.eval_negatives, 2)
        args.audit_negatives = min(args.audit_negatives, 2)
        args.bank_negatives, args.train_negatives = min(args.bank_negatives, 4), min(args.train_negatives, 2)
    args.output = (args.output or HERE / "outputs" / args.mode / (args.protocol + "_" + args.selection_track)).resolve()
    if args.mode == "score" and (args.candidate_file is None or args.prediction_file is None):
        parser.error("score needs --candidate-file and --prediction-file")
    args.device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable; use --device cpu for a local diagnostic")
    if args.device != "cpu" and not args.device.startswith("cuda"):
        parser.error("Only CPU and CUDA supported")
    args.policy = {}
    if args.relation_policy:
        with args.relation_policy.open("r", encoding="utf-8-sig") as stream:
            policy = json.load(stream)
        if not isinstance(policy, dict) or any(not isinstance(v, list) or
                any(not isinstance(r, int) or isinstance(r, bool) for r in v) for v in policy.values()):
            parser.error("Relation policy must map dataset names to integer lists")
        args.policy = {name.lower(): value for name, value in policy.items()}
    return args


def environment(args):
    import scipy
    return {"scipy": scipy.__version__, "python": platform.python_version(), "torch": str(torch.__version__),
            "numpy": np.__version__, "cuda_build": torch.version.cuda,
            "device": args.device, "threads": args.threads}


def code_hash():
    digest = hashlib.sha256()
    for name in ("data.py", "model.py", "train.py", "run.py", "test_core.py"):
        digest.update(name.encode("ascii"))
        digest.update((HERE / name).read_bytes())
    return digest.hexdigest()


def safe_output(args, datasets):
    output = args.output
    if output.exists() and not output.is_dir():
        raise ValueError("Output must be a new/separate directory, not an existing file")
    if output == args.data_root or output == HERE or output in HERE.parents:
        raise ValueError("Output cannot replace a workspace/code/data root")
    sources = [ds.source for ds in datasets]
    if args.data_root.is_dir():
        sources += [p.resolve() for p in args.data_root.iterdir() if p.is_dir() and (p / "node.dat").is_file()]
    for source in sources:
        if source.is_dir() and (output == source or source in output.parents or output in source.parents):
            raise ValueError("Output must not overlap a dataset source directory")
    if output.exists() and not (output / "manifest.json").exists() and any(output.iterdir()):
        raise ValueError("Nonempty output lacks this runner's manifest; choose a NEW --output")


def lock_manifest(args, datasets):
    safe_output(args, datasets)
    keys = ("mode", "datasets", "seeds", "conditions", "threads", "device", "development_seed", "lr_grid", "probe_epochs") + TRAINING_KEYS
    manifest = {"format_version": 3, "config": {k: getattr(args, k) for k in keys},
                "environment": environment(args), "code_sha256": code_hash(),
                "choices": args.choices_data,
                "data": {ds.name: {"source": str(ds.source), "sha256": ds.source_hash} for ds in datasets},
                "scope": "Internal controls + matched RGCN/SimpleHGN ports; NOT official end-to-end reproduction or SOTA"}
    path = args.output / "manifest.json"
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if old != manifest:
            raise ValueError("Manifest differs (code/data/config/environment). Choose a NEW --output; old results preserved.")
    else:
        args.output.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def aggregate(rows, directory):
    write_csv(directory / "results.csv", rows)
    groups, summary = defaultdict(list), []
    for row in rows:
        groups[(row["dataset"], row["condition"], row["protocol"])].append(row)
    for (dataset, condition, protocol), group in sorted(groups.items()):
        row = {"dataset": dataset, "condition": condition, "protocol": protocol,
               "runs": len(group), "smoke_only": int(group[0]["smoke_only"])}
        for key in ("test_auc", "test_mrr", "test_hits10", "matched_test_auc", "matched_test_mrr", "standalone_seconds"):
            values = np.asarray([float(x[key]) for x in group])
            row[key + "_mean"] = float(values.mean())
            row[key + "_std"] = float(values.std(ddof=1)) if len(values) > 1 else ""
        row["fine_reached_cap_count"] = sum(int(r["fine_reached_cap"]) for r in group)
        row["selected_warm_count"] = sum(int(r["selected_warm_checkpoint"]) for r in group)
        summary.append(row)
    write_csv(directory / "summary.csv", summary)
    # Paired model differences, not p-values; independent candidate/split seeds are fixed.
    pairs, by_seed = [], {(r["dataset"], int(r["seed"]), r["condition"]): r for r in rows}
    for full in rows:
        if full["condition"] != "full":
            continue
        for control in ("base", "diag", "diag_wide", "flat", "frozen", "neural", "pooled", "rgcn", "simplehgn", "cross"):
            other = by_seed.get((full["dataset"], int(full["seed"]), control))
            if other is not None:
                pairs.append({"dataset": full["dataset"], "seed": full["seed"], "protocol": full["protocol"],
                              "comparison": "full-minus-" + control,
                              "auc_difference_pp": 100 * (float(full["test_auc"]) - float(other["test_auc"])),
                              "mrr_difference_pp": 100 * (float(full["test_mrr"]) - float(other["test_mrr"]))})
    write_csv(directory / "paired_differences.csv", pairs)
    write_csv(directory / "validation_gap.csv", [{"dataset": r["dataset"], "seed": r["seed"],
              "condition": r["condition"], "benchmark_gap_pp": 100 * (float(r["test_auc"]) - float(r["benchmark_val_auc"])),
              "matched_gap_pp": 100 * (float(r["matched_test_auc"]) - float(r["matched_val_auc"]))} for r in rows])

    ranks = []
    for dataset in sorted({r["dataset"] for r in summary}):
        group = [r for r in summary if r["dataset"] == dataset]
        full = next((r for r in group if r["condition"] == "full"), None)
        if full is None:
            continue
        others = [r for r in group if r["condition"] != "full"]
        if not others:
            continue
        item = {"dataset": dataset, "compared_conditions": "|".join(r["condition"] for r in group),
                "runs_per_condition": "|".join(str(r["runs"]) for r in group),
                "complete_default_matrix": int(all(any(r["condition"]==c and r["runs"]==5 and not r["smoke_only"] for r in group) for c in DEFAULT_CONDITIONS))}
        for metric in ("auc", "mrr"):
            key = "test_"+metric+"_mean"
            item[metric+"_rank"] = 1 + sum(r[key] > full[key]+1e-12 for r in others)
            item[metric+"_margin_to_best_other_pp"] = 100*(full[key]-max(r[key] for r in others))
        ranks.append(item)
    write_csv(directory / "rankings.csv", ranks)
    status = {"scope": "Ranks within configured controls/ports ONLY; not published SOTA",
              "complete_default_matrix": bool(ranks) and len(ranks)==3 and all(r["complete_default_matrix"] for r in ranks),
              "full_auc_first_count": sum(r["auc_rank"]==1 for r in ranks),
              "full_mrr_first_count": sum(r["mrr_rank"]==1 for r in ranks),
              "warning": "Ranks do not establish significance; no near-tie threshold was invented."}
    (Path(directory)/"comparison_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")


def training_signature(args):
    return {k: getattr(args, k) for k in TRAINING_KEYS}


def encoder_kind(condition):
    return condition if condition in ("flat", "rgcn", "simplehgn") else "hhin"


def warm_key(kind, lr):
    return "_warm_%s_lr_%s" % (kind, format(lr, ".8g"))


def validate_choices(args, datasets):
    if args.choices is None:
        return
    if args.mode != "paper":
        raise ValueError("--choices is only for a separate formal paper run")
    choice = json.loads(args.choices.read_text(encoding="utf-8"))
    if (choice.get("code_sha256") != code_hash() or choice.get("signature") != training_signature(args) or
            choice.get("test_evaluated") is not False):
        raise ValueError("Choices differ from locked code/training protocol, or include test-based selection")
    for ds in datasets:
        if choice.get("sources", {}).get(ds.name) != ds.source_hash:
            raise ValueError("Choices dataset hash mismatch")
        for condition in args.conditions:
            value = choice.get("selected_lr", {}).get(ds.name, {}).get(condition)
            if value not in choice.get("lr_grid", []):
                raise ValueError("Missing/invalid validation-only learning rate")
    args.choices_data = choice


def develop_dataset(ds, prepared, args, choice):
    selected, trials = {}, []
    for lr in sorted(args.lr_grid):
        active, warm = copy.copy(args), {}
        active.lr = lr
        for condition in args.conditions:
            kind = encoder_kind(condition)
            root = args.output / ds.name / ("dev_seed_%d" % args.development_seed)
            if kind not in warm:
                warm[kind] = warm_start(ds, prepared, active, args.development_seed, kind, root / warm_key(kind, lr))
            report = run_condition(ds, prepared, active, args.development_seed, condition, warm[kind],
                                   root / ("trial_lr_%s" % format(lr, ".8g")) / condition, score_test=False)
            trials.append(report)
            # Sorted LR grid breaks exact validation ties in favor of the lower LR.
            if condition not in selected or report["validation_objective"] > selected[condition]["validation_objective"]+1e-12:
                selected[condition] = report
    choice["selected_lr"][ds.name] = {c: r["lr"] for c,r in selected.items()}
    choice["trials"][ds.name] = trials
    choice["preprocessing"][ds.name] = prepared["audit"]


def score_external(args):
    """Real external scores only; this cannot certify their training protocol."""
    candidate_path, prediction_path = args.candidate_file.resolve(), args.prediction_file.resolve()
    for path in (candidate_path, prediction_path):
        if args.output == path.parent or args.output in path.parents:
            raise ValueError("External evaluation output must be separate from both input locations")
    safe_output(args, [])
    with np.load(str(candidate_path), allow_pickle=False) as packed:
        prefix = "matched_" if args.score_track == "matched" else ""
        edges, labels = packed[prefix + args.score_split + "_edges"], packed[prefix + args.score_split + "_labels"]
        width = int(packed["matched_width" if prefix else "width"])
        targets = packed["targets"].tolist()
        protocol = "strict" if prefix else str(packed["protocol"].item())
    with np.load(str(prediction_path), allow_pickle=False) as packed:
        if not np.array_equal(packed["edges"], edges):
            raise ValueError("External edge order/content differs from locked candidates")
        scores = np.asarray(packed["scores"]).reshape(-1)
    report = metrics(scores, {"edges": edges, "labels": labels, "width": width}, targets, protocol)
    manifest = {"kind": "external_score_only", "model": args.model_name, "track": args.score_track,
                "split": args.score_split, "protocol": protocol, "code_sha256": code_hash(),
                "candidate_hash": array_hash(edges, labels), "prediction_hash": array_hash(scores),
                "training_protocol_verified": False}
    path = args.output / "manifest.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != manifest:
        raise ValueError("Different external inputs; use a new output directory")
    args.output.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_csv(args.output / "per_relation.csv", report["per_relation"])
    print(json.dumps({"model": args.model_name, "protocol": protocol, "auc": report["auc"],
                      "mrr": report["mrr"], "warning": "scores evaluated; baseline training not verified"}, indent=2))


def main(argv=None):
    args = arguments(argv)
    torch.set_num_threads(args.threads)
    if args.mode == "score":
        if args.plan:
            print("Score-only plan; inputs=%s,%s; output=%s; writes=False" %
                  (args.candidate_file, args.prediction_file, args.output))
        else:
            score_external(args)
        return
    if args.plan:
        print(json.dumps({"environment": environment(args), "output": str(args.output),
                          "datasets": {name: str(locate(args.data_root, name)) for name in args.datasets},
                          "seeds": args.seeds, "conditions": args.conditions, "protocol": args.protocol,
                          "selection_track": args.selection_track, "separate_matched_audit": True,
                          "result_count": 0 if args.mode in ("audit", "develop", "probe") else len(args.datasets) * len(args.seeds) * len(args.conditions),
                          "validation_trials": len(args.datasets)*len(args.lr_grid)*len(args.conditions) if args.mode == "develop" else 0,
                          "epochs": [args.epochs, args.fine_epochs], "smoke_only": bool(args.limit),
                          "writes": False}, indent=2))
        return
    if args.mode == "check":
        subprocess.check_call([sys.executable, str(HERE / "test_core.py")], cwd=str(HERE))
        print("Environment: " + json.dumps(environment(args)), flush=True)
        for name in args.datasets:
            ds = Dataset(args.data_root, name, args.policy.get(name.lower(), []))
            print("INPUT OK %s nodes=%d relations=%s targets=%s attrs=%d" %
                  (name, ds.n, sorted(ds.schema), ds.targets, ds.attrs.shape[1]), flush=True)
            del ds
        # CUDA/index_add backward probe, without trying to allocate the full PubMed graph.
        x = torch.ones((3, 2), device=args.device, requires_grad=True)
        out = torch.zeros_like(x).index_add(0, torch.tensor([0, 1, 2], device=args.device), x)
        out.sum().backward()
        print("CHECK PASSED. Run smoke on the SERVER next; this is not a full-memory guarantee.", flush=True)
        return
    print("Reading datasets (sources are read-only)...", flush=True)
    datasets = [Dataset(args.data_root, name, args.policy.get(name.lower(), [])) for name in args.datasets]
    validate_choices(args, datasets)
    lock_manifest(args, datasets)
    total = 0 if args.mode in ("audit", "develop", "probe") else len(datasets) * len(args.seeds) * len(args.conditions)
    completed, rows, started = 0, [], time.time()
    print("Device=%s; %d internal results; max epochs=%d+%d; protocol=%s; smoke_only=%s" %
          (args.device, total, args.epochs, args.fine_epochs, args.protocol, bool(args.limit)), flush=True)
    choice = {"code_sha256": code_hash(), "signature": training_signature(args), "lr_grid": sorted(args.lr_grid),
              "development_seed": args.development_seed, "test_evaluated": False,
              "sources": {ds.name:ds.source_hash for ds in datasets}, "selected_lr": {}, "trials": {}, "preprocessing": {}}
    for ds in datasets:
        print("PREPARE %s: fixed split/features/candidates (shared across all seeds)" % ds.name, flush=True)
        prepared = prepare(ds, args, args.output / ds.name / "_data")
        if args.mode == "audit":
            print("AUDIT ONLY %s; candidates/features exported; NO model training" % ds.name, flush=True)
            continue
        if args.mode == "develop":
            develop_dataset(ds, prepared, args, choice)
            (args.output/"choices.json").write_text(json.dumps(choice, indent=2), encoding="utf-8")
            print("DEVELOP %s done: validation only; zero test evaluations" % ds.name, flush=True)
            continue
        if args.mode == "probe":
            reports = structural_probe(ds, prepared, args, args.output/ds.name/"probe")
            (args.output/ds.name/"probe_summary.json").write_text(json.dumps(reports,indent=2),encoding="utf-8")
            continue
        for seed in args.seeds:
            root, warm = args.output / ds.name / ("seed_%d" % seed), {}
            for condition in args.conditions:
                directory = root / condition
                completed += 1
                print("RUN %d/%d %s seed=%d %s" % (completed, total, ds.name, seed, condition), flush=True)
                result = directory / "result.csv"
                if result.exists():
                    with result.open("r", encoding="utf-8", newline="") as stream:
                        saved = list(csv.DictReader(stream))
                    if len(saved) != 1:
                        raise ValueError("Invalid completed result: %s" % result)
                    rows.append(saved[0])
                    print("reuse COMPLETED result", flush=True)
                else:
                    active = copy.copy(args)
                    if args.choices_data is not None:
                        active.lr = args.choices_data["selected_lr"][ds.name][condition]
                    kind = encoder_kind(condition)
                    key = (kind, active.lr)
                    if key not in warm:
                        warm[key] = warm_start(ds, prepared, active, seed, kind, root / warm_key(kind, active.lr))
                    rows.append(run_condition(ds, prepared, active, seed, condition, warm[key], directory))
                aggregate(rows, args.output)
    print("COMPLETE %d/%d results, wall time=%.1fs; %s" % (completed, total, time.time() - started, args.output), flush=True)


if __name__ == "__main__":
    main()

