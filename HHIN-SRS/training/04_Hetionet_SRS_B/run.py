"""Full-graph server runner. Compatible syntax/APIs: Python >=3.7, torch >=1.6."""
import argparse
import csv
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import sys
import time

import numpy as np
import scipy
import sklearn
from sklearn.metrics import average_precision_score, roc_auc_score
import torch

from data import (DATASETS, PROTOCOL, atomic_json, contains, digest_file, encode_keys,
                  locate_source, negative_tails, prepare)
from model import Model, VARIANTS
from bridge import prepare_bridge

HERE = Path(__file__).resolve().parent


def checkpoint_load(path):
    # Only load checkpoints produced by this package, never arbitrary pretrained files.
    try:
        return torch.load(str(path), map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(str(path), map_location="cpu")


def checkpoint_save(path, value):
    temporary = Path(str(path) + ".tmp")
    torch.save(value, str(temporary))
    os.replace(str(temporary), str(path))


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temporary = Path(str(path) + ".tmp")
    with open(str(temporary), "w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)
    os.replace(str(temporary), str(path))


def choose_device(value):
    if value == "auto":
        value = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable. Use the original CUDA-enabled server environment; no CPU fallback.")
    return device


def environment(device):
    result = {"python": platform.python_version(), "torch": torch.__version__,
              "numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__,
              "cuda_build": torch.version.cuda, "device": str(device), "platform": platform.platform()}
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        result.update(gpu=props.name, gpu_memory_bytes=int(props.total_memory))
    return result


def check_environment(args, device):
    version = tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
    if sys.version_info < (3, 7) or version < (1, 6):
        raise RuntimeError("Target minimum is Python 3.7 + torch 1.6; older builds are not supported.")
    print(json.dumps(environment(device), indent=2), flush=True)
    import shutil
    print("Code volume free space: {:.1f} GiB".format(shutil.disk_usage(str(HERE)).free / 2**30), flush=True)
    memory_file = Path("/proc/meminfo")
    if memory_file.is_file():
        memory = {line.split(":", 1)[0]: line.split(":", 1)[1].strip() for line in memory_file.read_text().splitlines()}
        print("Host RAM: total {}; available {}".format(memory.get("MemTotal"), memory.get("MemAvailable")), flush=True)
    # One bounded, synthetic optimizer step validates real device kernels, not training data.
    from types import SimpleNamespace
    tiny = SimpleNamespace(n=6, r=2, types=np.array([0, 0, 1, 1, 2, 2]),
                           type_pools=[np.array([0, 1]), np.array([2, 3]), np.array([4, 5])],
                           attr_ids=np.array([[4, 0], [5, 0], [4, 0], [5, 0], [0, 0], [0, 0]]),
                           attr_rels=np.array([[1, -1], [1, -1], [1, -1], [1, -1], [-1, -1], [-1, -1]]))
    tiny.bridge = SimpleNamespace(mean=np.zeros(11, dtype=np.float32), scale=np.ones(11, dtype=np.float32))
    for variant in VARIANTS:
        model = Model(tiny, variant, dim=8).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        triples = torch.tensor([[0, 0, 2], [1, 0, 3]], dtype=torch.long, device=device)
        negatives = torch.tensor([[3, 3], [2, 2]], dtype=torch.long, device=device)
        probe = np.tile(np.arange(11, dtype=np.float32), (2, 1))
        loss = model.loss(triples, negatives, structural_positive=probe,
                          structural_negative=np.tile(probe[:, None, :], (1, 2, 1)))
        if not torch.isfinite(loss).item():
            raise RuntimeError("Non-finite compatibility probe")
        optimizer.zero_grad(); loss.backward(); optimizer.step()
    print("Device forward/backward/Adam probes: PASS", flush=True)
    for dataset in args.datasets:
        print("{}: {}".format(dataset, locate_source(args.data_root, dataset)), flush=True)


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def tensor(value, device):
    return torch.as_tensor(np.asarray(value, dtype=np.int64), dtype=torch.long, device=device)


def train_loss(model, graph, batch, neg_count, rng, device, args, target):
    negatives = negative_tails(graph, batch, neg_count, rng)
    pp, pn = None, None
    if target and model.use_path:
        pp = torch.from_numpy(graph.path_pairs(batch[:, 0], batch[:, 2])).to(device)
        pn = torch.from_numpy(graph.path_pairs(np.repeat(batch[:, 0], neg_count),
                                              negatives.reshape(-1)).reshape(len(batch), neg_count)).to(device)
    sp, sn = None, None
    if target:
        sp = graph.bridge.pairs(batch[:, 0], batch[:, 2])
        sn = graph.bridge.pairs(np.repeat(batch[:, 0], neg_count), negatives.ravel()).reshape(len(batch), neg_count, 11)
    return model.loss(tensor(batch, device), tensor(negatives, device), pp, pn,
                      path_weight=args.path_weight, l2=args.l2, structural_positive=sp,
                      structural_negative=sn, hierarchy_ridge=args.hierarchy_ridge)


@torch.no_grad()
def evaluate(model, graph, triples, args, device, stage, classify=False):
    """All target positives; exhaustive typed tail candidates; bounded score blocks."""
    model.eval()
    vectors = model.encoded_entities(args.encode_chunk)
    candidates = np.asarray(graph.tails, dtype=np.int64)
    candidate_vectors = vectors[tensor(candidates, device)]
    # Validation does not inspect test positives; test filtering uses all known target facts.
    known_rows = (np.concatenate((graph.train, graph.valid)) if stage == "valid" else graph.target_all)
    known = {}
    for h, r, t in known_rows:
        known.setdefault((int(h), int(r)), set()).add(int(t))
    ranks = []
    positive_scores = []
    for start in range(0, len(triples), args.eval_batch):
        batch = np.asarray(triples[start:start + args.eval_batch], dtype=np.int64)
        h = vectors[tensor(batch[:, 0], device)]
        rel = model.relation(tensor(batch[:, 1], device))
        query = model.query_vectors(h, rel)
        blocks = []
        for col in range(0, len(candidates), args.candidate_chunk):
            tails = candidates[col:col + args.candidate_chunk]
            scores = query @ candidate_vectors[col:col + len(tails)].t()
            scores = scores + model.structural_score(graph.bridge.block(batch[:, 0], tails))
            if model.use_path:
                scores = scores + args.path_weight * torch.from_numpy(graph.path_block(batch[:, 0], tails)).to(device)
            blocks.append(scores.cpu().numpy())
        # At most eval_batch x #disease scores, never #compound x #disease.
        scores = np.concatenate(blocks, axis=1)
        if not np.isfinite(scores).all():
            raise RuntimeError("Non-finite evaluation scores")
        for row, (head, relation, tail) in enumerate(batch):
            pos = int(graph.tail_pos[tail])
            true_score = float(scores[row, pos])
            positive_scores.append(true_score)
            blocked = [int(graph.tail_pos[x]) for x in known.get((int(head), int(relation)), ()) if x != int(tail)]
            scores[row, blocked] = -np.inf
            scores[row, pos] = -np.inf  # exclude self from greater/tie counts
            rank = 1.0 + np.sum(scores[row] > true_score) + 0.5 * np.sum(scores[row] == true_score)
            ranks.append(float(rank))
    ranks = np.asarray(ranks, dtype=np.float64)
    metrics = {"MRR": float(np.mean(1.0 / ranks)), "Hits@1": float(np.mean(ranks <= 1)),
               "Hits@3": float(np.mean(ranks <= 3)), "Hits@10": float(np.mean(ranks <= 10)),
               "MeanRank": float(ranks.mean()), "Queries": len(ranks), "TailCandidates": len(candidates)}
    predictions = {"triples": np.asarray(triples), "rank": ranks,
                   "positive_score": np.asarray(positive_scores, dtype=np.float32)}
    if classify:
        # Fixed RNG independent of model/training seed: matched negatives across all comparisons.
        known_keys = np.unique(encode_keys(graph.target_all, graph.n, graph.r))
        rng = np.random.RandomState(args.split_seed + 104729)
        negatives = negative_tails(graph, triples, args.eval_negatives, rng, known_keys)
        negative_scores = []
        for start in range(0, len(triples), args.eval_batch):
            batch = np.asarray(triples[start:start + args.eval_batch], dtype=np.int64)
            neg = negatives[start:start + len(batch)]
            h = vectors[tensor(batch[:, 0], device)]
            rel = model.relation(tensor(batch[:, 1], device))
            t = vectors[tensor(neg, device)]
            scores = model.pair_scores(h[:, None, :], rel[:, None, :], t)
            feat = graph.bridge.pairs(np.repeat(batch[:, 0], args.eval_negatives), neg.ravel())
            scores = scores + model.structural_score(feat.reshape(len(batch), args.eval_negatives, 11))
            if model.use_path:
                prior = graph.path_pairs(np.repeat(batch[:, 0], args.eval_negatives), neg.reshape(-1))
                scores = scores + args.path_weight * torch.from_numpy(prior.reshape(neg.shape)).to(device)
            negative_scores.extend(scores.cpu().numpy())
        negative_scores = np.asarray(negative_scores, dtype=np.float32)
        all_scores = np.concatenate((predictions["positive_score"], negative_scores.ravel()))
        labels = np.concatenate((np.ones(len(triples)), np.zeros(negative_scores.size)))
        metrics.update(SampledAUC=float(roc_auc_score(labels, all_scores)),
                       SampledAUPR=float(average_precision_score(labels, all_scores)),
                       NegativeRatio=args.eval_negatives,
                       ClassificationPrevalence=float(1.0 / (1 + args.eval_negatives)))
        predictions.update(negative_tails=negatives, negative_score=negative_scores)
    del vectors, candidate_vectors
    return metrics, predictions


def task_identity(args, graph, variant, seed):
    fields = ("dim", "dropout", "attr_weight", "path_weight", "neighbors", "split_seed", "epochs",
              "batch_size", "negatives", "aux_batch", "aux_negatives", "aux_batches", "aux_weight", "lr", "l2",
              "eval_every", "patience", "min_delta", "eval_negatives", "encode_chunk", "eval_batch",
              "candidate_chunk", "threads", "device", "hierarchy_ridge")
    config = {key: getattr(args, key) for key in fields}
    config.update(protocol=PROTOCOL, dataset=graph.meta["dataset"], variant=variant, seed=seed,
                  source_fingerprint=graph.meta["fingerprint"],
                  code={name: digest_file(HERE / name) for name in ("run.py", "data.py", "model.py", "bridge.py")},
                  pair_fingerprint=graph.bridge.fingerprint,
                  environment=environment(choose_device(args.device)))
    raw = json.dumps(config, sort_keys=True).encode("utf-8")
    return config, hashlib.sha256(raw).hexdigest()


def restore_optimizer_device(optimizer, device):
    for state in optimizer.state.values():
        for key, value in state.items():
            if torch.is_tensor(value):
                state[key] = value.to(device)


def run_task(args, graph, variant, seed, device):
    folder = Path(args.output) / graph.meta["dataset"] / variant / ("seed_" + str(seed))
    folder.mkdir(parents=True, exist_ok=True)
    config, identity = task_identity(args, graph, variant, seed)
    config_path = folder / "config.json"
    if config_path.is_file():
        previous = json.loads(config_path.read_text(encoding="utf-8"))
        if previous["identity"] != identity:
            raise ValueError("Run configuration/code/environment changed; choose a new --output: " + str(folder))
    else:
        atomic_json(config_path, {"identity": identity, "config": config})
    result_path = folder / "result.json"
    if result_path.is_file():
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if result["identity"] != identity or not (folder / "predictions.npz").is_file():
            raise ValueError("Incomplete/inconsistent completed task: " + str(folder))
        print("SKIP completed {} {} seed={}".format(graph.meta["dataset"], variant, seed), flush=True)
        return result
    seed_all(seed)
    rng = np.random.RandomState(seed)
    model = Model(graph, variant, args.dim, args.dropout, args.attr_weight).to(device)
    # Full allocates an extra embedding; reset stochastic training RNG after initialization
    # so paired arms still see identical dropout streams and negative samples.
    seed_all((seed + 12345) % 2**32)
    optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=args.lr)
    start_epoch, best, best_epoch, stale, elapsed = 1, -1.0, 0, 0, 0.0
    history = []
    context_cycle, context_cursor, context_scheduled = 0, 0, 0
    last_path = folder / "last.pt"
    best_slot = 0
    if last_path.is_file():
        checkpoint = checkpoint_load(last_path)
        if checkpoint["identity"] != identity:
            raise ValueError("Checkpoint identity mismatch")
        model.load_trainable_state(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        restore_optimizer_device(optimizer, device)
        rng.set_state(checkpoint["numpy_rng"])
        random.setstate(checkpoint["python_rng"])
        torch.set_rng_state(checkpoint["torch_rng"])
        if device.type == "cuda" and checkpoint["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
        start_epoch = checkpoint["epoch"] + 1
        best, best_epoch, stale = checkpoint["best"], checkpoint["best_epoch"], checkpoint["stale"]
        elapsed, history = checkpoint["elapsed"], checkpoint["history"]
        context_cycle, context_cursor = checkpoint["context_cycle"], checkpoint["context_cursor"]
        context_scheduled = checkpoint["context_scheduled"]
        best_slot = checkpoint["best_slot"]
        print("RESUME {} {} seed={} epoch={}".format(graph.meta["dataset"], variant, seed, start_epoch), flush=True)
        del checkpoint
    if device.type == "cuda":
        if hasattr(torch.cuda, "reset_peak_memory_stats"):
            torch.cuda.reset_peak_memory_stats(device)
        elif hasattr(torch.cuda, "reset_max_memory_allocated"):
            torch.cuda.reset_max_memory_allocated(device)
    run_start = time.time()
    full_context_steps = int(math.ceil(len(graph.context) / float(args.aux_batch)))
    context_steps = min(args.aux_batches, full_context_steps) if args.aux_batches else full_context_steps
    coverage_epochs = int(math.ceil(full_context_steps / float(context_steps)))
    if args.epochs < coverage_epochs:
        raise ValueError("Full coverage requires at least {} epochs with this aux schedule; increase --epochs or --aux-batches (0=full pass/epoch).".format(coverage_epochs))

    def context_order_for(cycle):
        return np.random.RandomState((seed + 362436069 + cycle) % 2**32).permutation(len(graph.context))

    context_order = context_order_for(context_cycle)
    if stale < args.patience or context_scheduled < len(graph.context):
        for epoch in range(start_epoch, args.epochs + 1):
            epoch_start = time.time()
            model.train()
            # Persistent permutation cursor visits ALL context edges across epochs, never a fixed capped pool.
            order_rng = np.random.RandomState((seed + epoch * 1009) % 2**32)
            target_order = order_rng.permutation(len(graph.train))
            target_steps = int(math.ceil(len(target_order) / float(args.batch_size)))
            steps = max(context_steps, target_steps)
            target_cursor = 0
            target_sum, aux_sum = 0.0, 0.0
            epoch_context_edges = 0
            for step in range(steps):
                # Cycle target batches to make the specified target/aux multitask weight meaningful.
                if target_cursor >= len(target_order):
                    target_order = order_rng.permutation(len(graph.train)); target_cursor = 0
                target_batch = np.asarray(graph.train[target_order[target_cursor:target_cursor + args.batch_size]])
                target_cursor += len(target_batch)
                optimizer.zero_grad()
                primary = train_loss(model, graph, target_batch, args.negatives, rng, device, args, True)
                if not torch.isfinite(primary).item():
                    raise RuntimeError("Non-finite target loss")
                primary.backward()
                target_sum += float(primary.item())
                del primary
                if step < context_steps:
                    if context_cursor == len(context_order):
                        context_cycle += 1
                        context_order = context_order_for(context_cycle)
                        context_cursor = 0
                    indices = context_order[context_cursor:context_cursor + args.aux_batch]
                    context_cursor += len(indices)
                    context_scheduled += len(indices)
                    if model.use_aux:
                        auxiliary = train_loss(model, graph, graph.context[indices], args.aux_negatives, rng, device, args, False)
                        if not torch.isfinite(auxiliary).item():
                            raise RuntimeError("Non-finite auxiliary loss")
                        (args.aux_weight * auxiliary).backward()
                        aux_sum += float(auxiliary.item())
                        epoch_context_edges += len(indices)
                        del auxiliary
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                if (step + 1) % args.log_every == 0 or step + 1 == steps:
                    seconds = time.time() - epoch_start
                    remaining = seconds / (step + 1) * (steps - step - 1)
                    print("[{} {} s={}] epoch={}/{} step={}/{} target={:.4f} aux={:.4f} epoch_eta={:.1f}min".format(
                        graph.meta["dataset"], variant, seed, epoch, args.epochs, step + 1, steps,
                        target_sum / (step + 1), aux_sum / max(1, min(step + 1, context_steps)), remaining / 60), flush=True)
            row = {"epoch": epoch, "target_loss": target_sum / steps,
                   "aux_loss": aux_sum / max(1, context_steps), "context_edges_visited": epoch_context_edges,
                   "scheduled_context_passes": context_scheduled / float(len(graph.context)),
                   "target_steps": steps, "seconds": time.time() - epoch_start}
            if epoch % args.eval_every == 0 or epoch == args.epochs:
                valid, _ = evaluate(model, graph, graph.valid, args, device, "valid")
                row.update({"valid_" + key: value for key, value in valid.items()})
                eligible = True  # select from first validation; full-coverage stopping guard remains
                if eligible and valid["MRR"] > best + args.min_delta:
                    best, best_epoch, stale = valid["MRR"], epoch, 0
                    # Two slots keep the previous committed best intact if interrupted before last.pt.
                    best_slot = 1 - best_slot
                    checkpoint_save(folder / ("best_{}.pt".format(best_slot)), {
                        "identity": identity, "model": model.trainable_state(), "epoch": epoch,
                        "scheduled_context_passes": context_scheduled / float(len(graph.context))})
                elif eligible:
                    stale += 1
                print("  valid MRR={:.6f}; best={:.6f}@{}; stale={}/{}".format(
                    valid["MRR"], best, best_epoch, stale, args.patience), flush=True)
                if not eligible:
                    print("  warming full-context coverage: {:.1%}; checkpoint selection/early stopping not yet enabled".format(
                        min(1.0, context_scheduled / float(len(graph.context)))), flush=True)
            history.append(row)
            checkpoint_save(last_path, {"identity": identity, "epoch": epoch, "model": model.trainable_state(),
                "optimizer": optimizer.state_dict(), "numpy_rng": rng.get_state(), "python_rng": random.getstate(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
                "best": best, "best_epoch": best_epoch, "stale": stale,
                "context_cycle": context_cycle, "context_cursor": context_cursor, "context_scheduled": context_scheduled,
                "best_slot": best_slot,
                "elapsed": elapsed + time.time() - run_start, "history": history})
            write_csv(folder / "history.csv", history)
            if stale >= args.patience and context_scheduled >= len(graph.context):
                break
    best_path = folder / ("best_{}.pt".format(best_slot))
    if not best_path.is_file():
        raise RuntimeError("No validation-selected checkpoint")
    best_checkpoint = checkpoint_load(best_path)
    if best_checkpoint["identity"] != identity or best_checkpoint["epoch"] != best_epoch:
        raise ValueError("Best-checkpoint identity mismatch")
    model.load_trainable_state(best_checkpoint["model"])
    test_start = time.time()
    metrics, predictions = evaluate(model, graph, graph.test, args, device, "test", classify=True)
    with open(str(folder / "predictions.npz.tmp"), "wb") as stream:
        np.savez_compressed(stream, **predictions)
    os.replace(str(folder / "predictions.npz.tmp"), str(folder / "predictions.npz"))
    result = {"identity": identity, "dataset": graph.meta["dataset"], "variant": variant, "seed": seed,
              "best_epoch": best_epoch, "epochs_completed": history[-1]["epoch"], "valid_MRR": best,
              "best_checkpoint": best_path.name,
              "context_passes_trained": context_scheduled / float(len(graph.context)) if model.use_aux else 0.0,
              "best_context_passes_trained": best_checkpoint["scheduled_context_passes"] if model.use_aux else 0.0,
              "seconds": elapsed + time.time() - run_start, "test_seconds": time.time() - test_start,
              "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
              "peak_cuda_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None,
              "test": metrics, "protocol": PROTOCOL}
    atomic_json(result_path, result)
    print("DONE {} {} seed={} test={}".format(graph.meta["dataset"], variant, seed, metrics), flush=True)
    del model, optimizer, best_checkpoint
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def summarize(output):
    output = Path(output)
    rows = []
    for path in sorted(output.glob("*/*/seed_*/result.json")):
        value = json.loads(path.read_text(encoding="utf-8"))
        rows.append({**{k: value[k] for k in ("dataset", "variant", "seed", "best_epoch", "epochs_completed", "seconds", "trainable_parameters")},
                     **value["test"]})
    if not rows:
        print("No completed results under " + str(output)); return
    write_csv(output / "runs.csv", rows)
    summary = []
    groups = sorted(set((x["dataset"], x["variant"]) for x in rows))
    for dataset, variant in groups:
        selected = [x for x in rows if (x["dataset"], x["variant"]) == (dataset, variant)]
        row = {"dataset": dataset, "variant": variant, "runs": len(selected),
               "seeds": ",".join(str(x["seed"]) for x in selected)}
        for metric in ("MRR", "Hits@1", "Hits@3", "Hits@10", "SampledAUC", "SampledAUPR", "seconds"):
            values = np.asarray([x[metric] for x in selected], dtype=np.float64)
            row[metric + "_mean"] = float(values.mean())
            row[metric + "_sd"] = float(values.std(ddof=1)) if len(values) > 1 else ""
        summary.append(row)
    write_csv(output / "summary.csv", summary)
    differences = []
    for dataset in sorted(set(x["dataset"] for x in rows)):
        full = {x["seed"]: x for x in rows if x["dataset"] == dataset and x["variant"] == "Full"}
        for variant in sorted(set(x["variant"] for x in rows if x["dataset"] == dataset) - {"Full"}):
            control = {x["seed"]: x for x in rows if x["dataset"] == dataset and x["variant"] == variant}
            for seed in sorted(set(full) & set(control)):
                differences.append({"dataset": dataset, "control": variant, "seed": seed,
                                    **{metric + "_Full_minus_control": full[seed][metric] - control[seed][metric]
                                       for metric in ("MRR", "Hits@10", "SampledAUC", "SampledAUPR")}})
    write_csv(output / "paired_differences.csv", differences)
    effects = []
    for dataset in sorted(set(x["dataset"] for x in differences)):
        group = [x for x in differences if x["dataset"] == dataset]
        for metric in ("MRR", "Hits@10", "SampledAUC", "SampledAUPR"):
            values = np.asarray([x[metric + "_Full_minus_control"] for x in group])
            effects.append({"dataset": dataset, "metric": metric, "paired_seeds": len(values),
                            "mean_Full_minus_Pooled": float(values.mean()),
                            "sd_difference": float(values.std(ddof=1)) if len(values)>1 else "",
                            "wins": int((values>0).sum()), "ties": int((values==0).sum()),
                            "minimum": float(values.min()), "maximum": float(values.max())})
    write_csv(output / "bridge_effect_summary.csv", effects)
    print("Updated runs.csv, summary.csv and matched-seed differences under " + str(output), flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("check", "prepare", "all", "summary"))
    p.add_argument("--data-root", type=Path, default=HERE.parent)
    p.add_argument("--cache", type=Path, default=HERE / "cache")
    p.add_argument("--output", type=Path, default=HERE / "outputs")
    p.add_argument("--datasets", nargs="+", choices=("hetionet",), default=["hetionet"])
    p.add_argument("--variants", nargs="+", choices=VARIANTS, default=["Pooled", "Full"])
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    p.add_argument("--device", default="auto")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--split-seed", type=int, default=42)
    p.add_argument("--dim", type=int, default=64)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--attr-weight", type=float, default=0.5)
    p.add_argument("--path-weight", type=float, default=0.0, help="Must be zero in both bridge arms")
    p.add_argument("--neighbors", type=int, default=32)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--negatives", type=int, default=32)
    p.add_argument("--aux-batch", type=int, default=512)
    p.add_argument("--aux-negatives", type=int, default=4)
    p.add_argument("--aux-batches", type=int, default=100, help="Persistent cyclic context batches per epoch; 0=one full context pass per epoch")
    p.add_argument("--aux-weight", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--l2", type=float, default=1e-6)
    p.add_argument("--hierarchy-ridge", type=float, default=0.001)
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--patience", type=int, default=10, help="Number of validation checks without improvement")
    p.add_argument("--min-delta", type=float, default=1e-5)
    p.add_argument("--eval-negatives", type=int, default=10)
    p.add_argument("--encode-chunk", type=int, default=512)
    p.add_argument("--eval-batch", type=int, default=16)
    p.add_argument("--candidate-chunk", type=int, default=2048)
    p.add_argument("--log-every", type=int, default=100)
    return p


def main():
    args = parser().parse_args()
    if args.mode == "summary":
        summarize(args.output); return
    if args.path_weight != 0:
        raise ValueError("Bridge protocol omits the historical gene prior: --path-weight must be 0")
    positive = ("epochs", "batch_size", "negatives", "aux_batch", "aux_negatives", "neighbors", "dim",
                "eval_every", "patience", "eval_negatives", "encode_chunk", "eval_batch", "candidate_chunk", "threads", "log_every")
    if any(getattr(args, key) < 1 for key in positive):
        raise ValueError("Batch sizes, counts and epochs must be positive")
    if not 0 <= args.dropout < 1 or args.lr <= 0 or args.aux_weight <= 0 or args.l2 < 0 or args.min_delta < 0 or args.aux_batches < 0 or args.hierarchy_ridge < 0:
        raise ValueError("Invalid loss/optimizer hyperparameter")
    if len(set(args.seeds)) != len(args.seeds) or any(seed < 0 or seed > 2**32 - 1 for seed in args.seeds):
        raise ValueError("Seeds must be unique uint32 values")
    if len(set(args.variants)) != len(args.variants) or len(set(args.datasets)) != len(args.datasets):
        raise ValueError("Duplicate variants/datasets")
    torch.set_num_threads(args.threads)
    device = choose_device(args.device)
    check_environment(args, device)
    if args.mode == "check":
        return
    if args.mode == "all" and device.type == "cpu":
        print("WARNING: real full experiments will run on CPU; use explicit --device cuda:0 on the server if CUDA is available.", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    # Permit adding seeds/models later, but never pool different numerical protocols in one output root.
    common = vars(args).copy()
    for key in ("mode", "datasets", "variants", "seeds", "data_root", "cache", "output", "log_every"):
        common.pop(key)
    common["code"] = {name: digest_file(HERE / name) for name in ("run.py", "data.py", "model.py", "bridge.py")}
    common["environment"] = environment(device)
    manifest_path = args.output / "experiment.json"
    if manifest_path.is_file():
        if json.loads(manifest_path.read_text(encoding="utf-8")) != common:
            raise ValueError("Experiment protocol/environment changed; use a NEW --output directory")
    else:
        atomic_json(manifest_path, common)
    atomic_json(args.output / "environment.json", environment(device))
    total = len(args.datasets) * len(args.variants) * len(args.seeds)
    completed = 0
    for dataset in args.datasets:
        graph = prepare(args.data_root, args.cache, dataset, args.neighbors, args.split_seed)
        graph.bridge = prepare_bridge(graph, args.cache / (dataset + "_bridge"))
        print("{} counts: {}".format(dataset, graph.meta["counts"]), flush=True)
        atomic_json(args.output / (dataset + "_protocol.json"), {
            "protocol": PROTOCOL, "fingerprint": graph.meta["fingerprint"], "counts": graph.meta["counts"],
            "audit": graph.meta["audit"], "split_method": graph.meta["split_method"],
            "ranking": "all test positives; all Disease tails; filtered midrank; tail prediction only",
            "classification": "fixed typed uniform negative tails; ratio 1:{}; NOT global Cartesian AUC".format(args.eval_negatives),
            "context": "persistent full context coverage; checkpoint selection from first validation; stopping only after a full context pass",
            "bridge": "same LP PairScorer: pooled 5 features plus optional 3 main/all contrasts; main types = target endpoint types; no fixed gene prior",
            "pair_fingerprint": graph.bridge.fingerprint,
            "training_negative_filter": "training positives only; no validation/test facts used by optimizer",
            "cross_dataset_independence": "DRKG contains Hetionet; datasets are not three independent replications"})
        if args.mode == "prepare":
            del graph; gc.collect(); continue
        for variant in args.variants:
            for seed in args.seeds:
                completed += 1
                print("TASK {}/{}: {} {} seed={}".format(completed, total, dataset, variant, seed), flush=True)
                run_task(args, graph, variant, seed, device)
                summarize(args.output)
        del graph
        gc.collect()


if __name__ == "__main__":
    main()
