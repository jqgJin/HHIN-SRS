"""Shared warm start, joint/frozen fine tuning, and auditable relation metrics."""
from __future__ import annotations

import csv
import json
import math
import copy
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from model import Encoder, BaseReadout, LayerReadout, HybridReadout, PairScorer, make_encoder
from data import bank_batch, attach_pair


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def write_csv(path, rows):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for row in rows for k in row))
    temporary = Path(str(path) + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def cpu_state(module):
    # Immutable node buffers and graph are reconstructed, never serialized twice.
    return {name: p.detach().cpu().clone() for name, p in module.named_parameters()}


def load_parameters(module, state):
    if set(state) != {name for name, _ in module.named_parameters()}:
        raise ValueError("Checkpoint architecture mismatch")
    module.load_state_dict(state, strict=False)


def save_checkpoint(path, record):
    temporary = Path(str(path) + ".tmp")
    torch.save(record, str(temporary))
    temporary.replace(path)


def auc_score(labels, scores):
    """Exact Mann-Whitney AUC; average score ties; no sklearn dependency."""
    if not len(labels):
        raise ValueError("Empty candidate set")
    order = np.argsort(scores, kind="mergesort")
    y, s = labels[order], scores[order]
    start = np.r_[0, np.where(s[1:] != s[:-1])[0] + 1]
    positive = np.add.reduceat(y, start).astype(np.float64)
    negative = np.diff(np.r_[start, len(y)]) - positive
    if not positive.sum() or not negative.sum():
        raise ValueError("AUC requires both classes; check candidate audit")
    before = np.cumsum(negative) - negative
    return float((positive * (before + 0.5 * negative)).sum() / (positive.sum() * negative.sum()))


def metrics(scores, candidates, targets, protocol):
    """HGB first-positive/head ranks OR strict per-positive sampled ranks.

    Both report macro means across target relations. HGB tie sorting follows
    the reference np.argsort default; strict uses average-tie query ranks.
    """
    scores = np.asarray(scores).reshape(-1)
    edges, labels = candidates["edges"], candidates["labels"]
    if (edges.ndim != 2 or edges.shape[1] != 3 or len(labels) != len(edges) or
            not np.isin(labels, [0, 1]).all() or
            not np.isin(edges[:, 2], np.arange(len(targets))).all()):
        raise ValueError("Malformed relation edges/binary labels")
    if protocol == "strict" and (candidates["width"] < 2 or len(edges) % candidates["width"]):
        raise ValueError("Strict candidate width must group positive + negatives")
    if len(scores) != len(edges) or not np.isfinite(scores).all():
        raise FloatingPointError("Incorrect/non-finite predictions")
    per_relation = []
    for r, raw_r in enumerate(targets):
        mask = edges[:, 2] == r
        if not mask.any():
            raise ValueError("Missing evaluation relation %d" % raw_r)
        e, y, s = edges[mask], labels[mask], scores[mask]
        ranks = []
        if protocol == "strict":
            width = candidates["width"]
            matrix = s.reshape(-1, width)
            if not np.all(y.reshape(-1, width)[:, 0] == 1):
                raise ValueError("Strict candidate positive must be first")
            ranks = 1 + (matrix[:, 1:] > matrix[:, :1]).sum(1) + 0.5 * (matrix[:, 1:] == matrix[:, :1]).sum(1)
        else:
            # Stable head grouping, then reference score sorting within each head.
            order = np.argsort(e[:, 0], kind="mergesort")
            heads, y, s = e[order, 0], y[order], s[order]
            boundaries = np.r_[0, np.where(heads[1:] != heads[:-1])[0] + 1, len(heads)]
            for start, stop in zip(boundaries[:-1], boundaries[1:]):
                ranked = y[start:stop][np.argsort(-s[start:stop])]
                positions = np.flatnonzero(ranked == 1)
                if not len(positions):
                    raise ValueError("No positive for an evaluation head")
                ranks.append(1 + int(positions[0]))
            ranks = np.asarray(ranks, dtype=np.float64)
        per_relation.append({"relation": int(raw_r), "positives": int(y.sum()),
                             "candidates": int(len(y)), "rank_units": int(len(ranks)),
                             "auc": auc_score(y, s), "mrr": float(np.mean(1.0 / ranks)),
                             "hits10": float(np.mean(ranks <= 10))})
    return {"auc": float(np.mean([p["auc"] for p in per_relation])),
            "mrr": float(np.mean([p["mrr"] for p in per_relation])),
            "hits10": float(np.mean([p["hits10"] for p in per_relation])),
            "per_relation": per_relation}


def tensor_edges(edges, device):
    return tuple(torch.tensor(edges[:, i], dtype=torch.long, device=device) for i in range(3))


@torch.no_grad()
def evaluate(encoder, base, delta, candidates, ds, args, protocol=None, states=None):
    encoder.eval()
    states = encoder() if states is None else states
    projected = delta.project(states) if delta is not None else None
    scores = []
    for offset in range(0, len(candidates["edges"]), args.batch_size):
        h, t, r = tensor_edges(candidates["edges"][offset:offset + args.batch_size], args.device)
        s = base(states["fused"], h, t, r)
        if delta is not None:
            if getattr(delta, "uses_pair", False):
                pair = torch.tensor(np.asarray(candidates["pair"][offset:offset + args.batch_size]), dtype=torch.float32, device=args.device)
                s = s + delta(projected, h, t, r, pair)
            else:
                s = s + delta(projected, h, t, r)
        scores.append(s.cpu().numpy())
    if not scores:
        raise ValueError("Empty candidates")
    scores = np.concatenate(scores)
    return metrics(scores, candidates, ds.targets, protocol or args.protocol), scores


@torch.no_grad()
def validate(encoder, base, delta, prepared, ds, args):
    encoder.eval()
    states = encoder()
    benchmark, _ = evaluate(encoder, base, delta, prepared["valid"], ds, args, states=states)
    matched, _ = evaluate(encoder, base, delta, prepared["matched_valid"], ds, args,
                          protocol="strict", states=states)
    return {"benchmark": benchmark, "matched": matched}


def proximal_penalty(parameters, reference):
    """Equal-tensor normalized quadratic prior around the shared warm solution."""
    return sum((p - target).pow(2).mean() for p, target in zip(parameters, reference)) / len(parameters)


def edge_loss(scores, bpr_weight):
    # Class-balanced BCE and BPR over ALL sampled negatives, identical in every arm.
    positive, negative = scores[:, :1], scores[:, 1:]
    bce = 0.5 * F.softplus(-positive).mean() + 0.5 * F.softplus(negative).mean()
    return bce + bpr_weight * F.softplus(negative - positive).mean()


def backward_edges(states, base, delta, positives, negatives, args, anchor=None, pair_values=None):
    """Chunked scoring, ONE encoder backward: exact full-batch loss gradients."""
    originals = {"fused": states["fused"]}
    if delta is not None:
        originals.update(delta.project(states))
    proxies = {key: value.detach().requires_grad_(True) for key, value in originals.items()}
    loss_value = 0.0
    for offset in range(0, len(positives), args.batch_size):
        q, n = positives[offset:offset + args.batch_size], negatives[offset:offset + args.batch_size]
        tails = np.column_stack([q[:, 1], n])
        width = tails.shape[1]
        edges = np.column_stack([np.repeat(q[:, 0], width), tails.ravel(), np.repeat(q[:, 2], width)])
        h, t, r = tensor_edges(edges, args.device)
        score = base(proxies["fused"], h, t, r)
        if delta is not None:
            if getattr(delta, "uses_pair", False):
                values = np.asarray(pair_values[offset:offset+len(q)]).reshape(-1, pair_values.shape[-1])
                pair = torch.tensor(values, dtype=torch.float32, device=args.device)
                score = score + delta(proxies, h, t, r, pair)
            else:
                score = score + delta(proxies, h, t, r)
        loss = edge_loss(score.reshape(len(q), width), args.bpr_weight) * (len(q) / float(len(positives)))
        loss.backward()
        loss_value += float(loss.detach().cpu().item())
    if delta is not None and args.matrix_penalty:
        penalty = args.matrix_penalty * delta.penalty(args.cross_multiplier)
        penalty.backward()
        loss_value += float(penalty.detach().cpu().item())
    if anchor is not None and args.anchor_strength:
        penalty = args.anchor_strength * proximal_penalty(*anchor)
        penalty.backward()
        loss_value += float(penalty.detach().cpu().item())
    if getattr(delta, "uses_pair", False) and getattr(args, "hierarchy_ridge", 0):
        penalty = args.hierarchy_ridge * delta.pair_head.hierarchy_penalty()
        penalty.backward()
        loss_value += float(penalty.detach().cpu().item())
    outputs, gradients = [], []
    for key, value in originals.items():
        if value.requires_grad and proxies[key].grad is not None:
            outputs.append(value)
            gradients.append(proxies[key].grad)
    if outputs:
        torch.autograd.backward(outputs, gradients)
    return loss_value


def checked_step(optimizer, parameters):
    if any(p.grad is not None and not bool(torch.isfinite(p.grad).all().item()) for p in parameters):
        raise FloatingPointError("Non-finite gradient; stage not marked complete")
    torch.nn.utils.clip_grad_norm_(parameters, 5.0)
    optimizer.step()


def objective(valid, args):
    return valid["auc"] if args.selection == "auc" else 0.5 * (valid["auc"] + valid["mrr"])


def capture(encoder, base, delta, epoch, validation, args):
    valid = validation[args.selection_track]
    return {"encoder": cpu_state(encoder), "base": cpu_state(base),
            "delta": cpu_state(delta) if delta is not None else {},
            "epoch": epoch, "valid": valid, "objective": objective(valid, args),
            "validation": validation}


def restore(encoder, base, delta, record):
    load_parameters(encoder, record["encoder"])
    load_parameters(base, record["base"])
    if delta is not None:
        load_parameters(delta, record["delta"])


class Plateau:
    """Validation-only LR/early-stop monitor in EPOCH units, not eval-call units."""
    def __init__(self, optimizer, args, initial=None):
        self.optimizer, self.args = optimizer, args
        self.best, self.stale, self.lr_wait, self.last_epoch = (-float("inf") if initial is None else initial), 0, 0, 0
        self.start_lrs = [g["lr"] for g in optimizer.param_groups]
        self.reductions = 0

    def step(self, value, epoch):
        elapsed = epoch - self.last_epoch
        if value > self.best + self.args.min_delta:
            self.best, self.stale, self.lr_wait = value, 0, 0
        else:
            self.stale += elapsed
            self.lr_wait += elapsed
        self.last_epoch = epoch
        if self.lr_wait >= self.args.lr_patience:
            changed = False
            for group, start in zip(self.optimizer.param_groups, self.start_lrs):
                lower = max(start * 0.05, group["lr"] * 0.5)
                changed = changed or lower < group["lr"]
                group["lr"] = lower
            self.reductions += int(changed)
            self.lr_wait = 0

    def state_dict(self):
        return {k: getattr(self, k) for k in
                ("best", "stale", "lr_wait", "last_epoch", "start_lrs", "reductions")}

    def load_state_dict(self, state):
        for k, value in state.items():
            setattr(self, k, value)


def train_stage(ds, prepared, args, seed, label, encoder, base, delta, directory,
                frozen=False, fine=False):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint, latest = directory / "checkpoint.pt", directory / "latest.pt"
    if frozen:
        for p in list(encoder.parameters()) + list(base.parameters()):
            p.requires_grad_(False)
    if checkpoint.exists():
        record = torch.load(str(checkpoint), map_location="cpu")
        restore(encoder, base, delta, record)
        print("[%s seed=%d %s] reuse COMPLETED stage" % (ds.name, seed, label), flush=True)
        return record
    epochs = args.fine_epochs if fine else args.epochs
    representation = [p for p in list(encoder.parameters()) + list(base.parameters()) if p.requires_grad]
    anchor = (representation, [p.detach().clone() for p in representation]) if fine and representation else None
    groups = []
    if representation:
        groups.append({"params": representation, "lr": args.lr * (args.encoder_lr_ratio if fine else 1.0)})
    if delta is not None:
        groups.append({"params": list(delta.parameters()), "lr": args.lr})
    parameters = [p for g in groups for p in g["params"]]
    optimizer = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    initial = validate(encoder, base, delta, prepared, ds, args)
    best = capture(encoder, base, delta, 0, initial, args) if fine else None
    monitor_args = copy.copy(args)
    cosine = not fine and getattr(args, "warm_schedule", "plateau") == "cosine"
    if cosine:
        monitor_args.lr_patience = epochs + 1
    monitor = Plateau(optimizer, monitor_args, objective(initial[args.selection_track], args) if fine else None)
    history, first_epoch, elapsed_before = [], 1, 0.0
    if latest.exists():
        # Optimizer.load_state_dict in Torch 1.6 casts state to parameter devices.
        # Keep saved model/best copies on CPU to avoid duplicate GPU allocations.
        recovery = torch.load(str(latest), map_location="cpu")
        restore(encoder, base, delta, recovery["current"])
        optimizer.load_state_dict(recovery["optimizer"])
        monitor.load_state_dict(recovery["monitor"])
        best, initial, history = recovery["best"], recovery["initial"], recovery["history"]
        first_epoch, elapsed_before = recovery["epoch"] + 1, recovery["elapsed_seconds"]
        del recovery
        print("[%s seed=%d %s] RESUME at epoch %d" % (ds.name, seed, label, first_epoch), flush=True)
    fixed_states = None
    if frozen:
        encoder.eval()
        with torch.no_grad():
            fixed_states = encoder()
    started, last_epoch = time.time(), first_epoch - 1
    minimum = min(5 if fine else getattr(args, "min_warm_epochs", 20), epochs)
    stopping_patience = args.patience if fine else getattr(args, "warm_patience", args.patience)
    phase = 200000 if fine else 1000
    iterator = range(first_epoch, epochs + 1)
    if last_epoch >= minimum and monitor.stale >= stopping_patience:
        iterator = []
    for epoch in iterator:
        last_epoch = epoch
        seed_all(seed + phase + epoch)
        if cosine:
            factor = 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (epoch-1) / max(1, epochs-1)))
            for group, start in zip(optimizer.param_groups, monitor.start_lrs):
                group["lr"] = start * factor
        encoder.eval() if frozen else encoder.train()
        optimizer.zero_grad()
        states = fixed_states if frozen else encoder()
        hard = 0.5 * min(1.0, (epoch - 1) / 40.0)
        if "train_bank" in prepared:
            negatives, pair_values = bank_batch(prepared, args, seed + phase + epoch,
                                               features=getattr(delta, "uses_pair", False))
        else:
            negatives, _ = prepared["sampler"].negatives(
                prepared["train"], args.train_negatives, prepared["known"], "train", seed + phase + epoch, hard)
            pair_values = None
        loss = backward_edges(states, base, delta, prepared["train"], negatives, args, anchor, pair_values)
        checked_step(optimizer, parameters)
        del states
        if epoch == 1 or epoch % args.eval_every == 0 or epoch == epochs:
            validation = validate(encoder, base, delta, prepared, ds, args)
            valid = validation[args.selection_track]
            improved = best is None or objective(valid, args) > best["objective"] + 1e-12
            if improved:
                best = capture(encoder, base, delta, epoch, validation, args)
            monitor.step(objective(valid, args), epoch)
            elapsed = elapsed_before + time.time() - started
            history.append({"epoch": epoch, "loss": loss, "val_auc": valid["auc"], "val_mrr": valid["mrr"],
                            "benchmark_val_auc": validation["benchmark"]["auc"],
                            "matched_val_auc": validation["matched"]["auc"], "selected": int(improved),
                            "lr_min": min(g["lr"] for g in optimizer.param_groups),
                            "lr_max": max(g["lr"] for g in optimizer.param_groups),
                            "plateau_epochs": monitor.stale, "elapsed_seconds": elapsed})
            write_csv(directory / "history.csv", history)
            current = {"encoder": cpu_state(encoder), "base": cpu_state(base),
                       "delta": cpu_state(delta) if delta is not None else {}}
            save_checkpoint(latest, {"current": current, "best": best, "initial": initial,
                            "optimizer": optimizer.state_dict(), "monitor": monitor.state_dict(),
                            "epoch": epoch, "elapsed_seconds": elapsed, "history": history})
            print("[%s seed=%d %s] epoch=%03d/%d loss=%.4f val_auc=%.4f matched_auc=%.4f lr=%.6g best=%d" %
                  (ds.name, seed, label, epoch, epochs, loss, valid["auc"],
                   validation["matched"]["auc"], max(g["lr"] for g in optimizer.param_groups), best["epoch"]), flush=True)
            if epoch >= minimum and monitor.stale >= stopping_patience:
                break
    if best is None:
        raise RuntimeError("No eligible checkpoint")
    best.update({"duration_seconds": elapsed_before + time.time() - started, "last_epoch": last_epoch,
                 "initial_valid": initial[args.selection_track], "initial_validation": initial, "frozen": frozen,
                 "fine": fine, "selection_track": args.selection_track, "lr_reductions": monitor.reductions,
                 "reached_epoch_cap": last_epoch == epochs,
                 "trainable_parameters": sum(p.numel() for p in parameters)})
    restore(encoder, base, delta, best)
    save_checkpoint(checkpoint, best)
    return best



def structural_probe(ds, prepared, args, directory):
    """Development-seed diagnostic: degree / pooled walks / hierarchy walks.

    No encoder, no test scoring, and not a published-model comparison.
    A probe can reject an unhelpful feature hypothesis before a long GPU run.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    reports = []
    for name, columns in (("degree",[0,1]),("pooled",list(range(5))),("hierarchy",None)):
        path = directory/(name+".json")
        if path.exists():
            reports.append(json.loads(path.read_text(encoding="utf-8")))
            continue
        seed_all(args.development_seed)
        head = PairScorer(len(ds.targets),prepared["pair_mean"],prepared["pair_scale"],columns=columns).to(args.device)
        optimizer = torch.optim.AdamW(head.parameters(),lr=0.01,weight_decay=args.weight_decay)
        best, best_state = None, None
        for epoch in range(1,args.probe_epochs+1):
            head.train()
            _,values = bank_batch(prepared,args,args.development_seed+epoch)
            for offset in range(0,len(values),args.batch_size):
                v = values[offset:offset+args.batch_size]
                relation = np.repeat(prepared["train"][offset:offset+len(v),2],v.shape[1])
                x = torch.tensor(v.reshape(-1,v.shape[-1]),dtype=torch.float32,device=args.device)
                r = torch.tensor(relation,dtype=torch.long,device=args.device)
                optimizer.zero_grad()
                loss = edge_loss(head(x,r).reshape(len(v),v.shape[1]),args.bpr_weight)+args.hierarchy_ridge*head.hierarchy_penalty()
                loss.backward()
                checked_step(optimizer,list(head.parameters()))
            if epoch == 1 or epoch % args.eval_every == 0 or epoch == args.probe_epochs:
                head.eval()
                candidate = prepared["valid" if args.selection_track=="benchmark" else "matched_valid"]
                chunks = []
                with torch.no_grad():
                    for offset in range(0,len(candidate["edges"]),args.batch_size):
                        e = candidate["edges"][offset:offset+args.batch_size]
                        x = torch.tensor(np.asarray(candidate["pair"][offset:offset+len(e)]),dtype=torch.float32,device=args.device)
                        r = torch.tensor(e[:,2],dtype=torch.long,device=args.device)
                        chunks.append(head(x,r).cpu().numpy())
                protocol = args.protocol if args.selection_track=="benchmark" else "strict"
                report = metrics(np.concatenate(chunks),candidate,ds.targets,protocol)
                value = objective(report,args)
                if best is None or value > best["validation_objective"]+1e-12:
                    best = {"dataset":ds.name,"probe":name,"seed":args.development_seed,"best_epoch":epoch,
                            "validation_auc":report["auc"],"validation_mrr":report["mrr"],"validation_objective":value,
                            "parameters":sum(p.numel() for p in head.parameters()),"test_evaluated":False,
                            "scope":"Structural-only validation diagnostic, not final model or SOTA"}
                    best_state = cpu_state(head)
                print("[probe %s %s] epoch=%d/%d val_auc=%.5f val_mrr=%.5f best=%d" %
                      (ds.name,name,epoch,args.probe_epochs,report["auc"],report["mrr"],best["best_epoch"]),flush=True)
        save_checkpoint(directory/(name+".pt"),{"parameters":best_state,"report":best})
        path.write_text(json.dumps(best,indent=2),encoding="utf-8")
        reports.append(best)
    return reports


def warm_start(ds, prepared, args, seed, flat, directory):
    seed_all(seed)
    kind = flat if isinstance(flat, str) else ("flat" if flat else "hhin")
    encoder = make_encoder(ds, prepared, args, kind)
    base = BaseReadout(args.dim, len(ds.targets)).to(args.device)
    return train_stage(ds, prepared, args, seed, "warm_"+kind, encoder, base, None, directory)


def run_condition(ds, prepared, args, seed, condition, warm, directory, score_test=True):
    seed_all(seed)
    kind = condition if condition in ("flat", "rgcn", "simplehgn") else "hhin"
    encoder = make_encoder(ds, prepared, args, kind)
    base = BaseReadout(args.dim, len(ds.targets)).to(args.device)
    restore(encoder, base, None, warm)
    seed_all(seed + 5000)
    hps = getattr(args, "hps", False)
    paired = hps and condition in ("full", "flat", "pooled", "cross", "frozen")
    if condition in ("base", "rgcn", "simplehgn"):
        delta = None
    elif paired:
        delta = HybridReadout(args.dim, len(ds.targets), encoder.names, args.rank, seed+5000,
                              prepared["pair_mean"], prepared["pair_scale"],
                              pooled=condition == "pooled", cross=condition == "cross").to(args.device)
    else:
        readout = condition if condition in ("diag", "diag_wide") else ("diag" if hps else "full")
        delta = LayerReadout(args.dim, len(ds.targets), encoder.names, args.rank, readout, seed+5000).to(args.device)
    record = train_stage(ds, prepared, args, seed, condition, encoder, base, delta, directory,
                         frozen=condition == "frozen", fine=True)
    directory = Path(directory)
    if not score_test:
        # The development path exits BEFORE any test-feature building or scoring.
        report = {"dataset": ds.name, "condition": condition, "seed": seed,
                  "lr": args.lr, "validation_objective": record["objective"],
                  "val_auc": record["valid"]["auc"], "val_mrr": record["valid"]["mrr"],
                  "warm_best_epoch": warm["epoch"], "fine_best_epoch": record["epoch"],
                  "test_evaluated": False}
        (directory / "validation_only.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report
    if paired:
        data_directory = args.output / ds.name / "_data"
        for name in ("test", "matched_test"):
            if "pair" not in prepared[name]:
                attach_pair(prepared, prepared[name], data_directory / (name+"_pair.npy"))
    test, scores = evaluate(encoder, base, delta, prepared["test"], ds, args)
    matched, matched_scores = evaluate(encoder, base, delta, prepared["matched_test"], ds, args, protocol="strict")
    prediction = {"edges": prepared["test"]["edges"], "labels": prepared["test"]["labels"],
                  "scores": scores, "raw_relation_ids": np.asarray(ds.targets, dtype=np.int64),
                  "width": np.asarray(prepared["test"]["width"])}
    np.savez_compressed(str(directory / "predictions.npz"), **prediction)
    np.savez_compressed(str(directory / "matched_predictions.npz"), edges=prepared["matched_test"]["edges"],
                        labels=prepared["matched_test"]["labels"], scores=matched_scores,
                        width=np.asarray(prepared["matched_test"]["width"]))
    write_csv(directory / "per_relation.csv", test["per_relation"])
    write_csv(directory / "matched_per_relation.csv", matched["per_relation"])
    counts = {"encoder": sum(p.numel() for p in encoder.parameters()),
              "base": sum(p.numel() for p in base.parameters()),
              "delta": sum(p.numel() for p in delta.parameters()) if delta is not None else 0}
    coverage = {}
    if delta is not None:
        with torch.no_grad():
            states, edges = encoder(), prepared["train"]
            heads, tails, _ = tensor_edges(edges, args.device)
            for a, b in delta.blocks:
                coverage[a+"->"+b] = float((states["masks"][a][heads]*states["masks"][b][tails]).mean().cpu().item())
    audit = {"method_version": "HHIN-HPS-20261018", "views": encoder.names,
             "blocks": delta.blocks if delta is not None else [],
             "ranks_per_block": delta.ranks if delta is not None else [],
             "readout": delta.kind if delta is not None else "base_only",
             "bank_parameters": delta.bank_parameters() if delta is not None else 0,
             "budget_error": delta.budget_error if delta is not None else None,
             "parameter_counts": counts, "training_block_coverage": coverage,
             "coefficient_rms": delta.coefficient_rms() if delta is not None else [],
             "pair_head": paired, "pooled_pair": condition == "pooled",
             "pair_head_parameters": sum(p.numel() for p in delta.pair_head.parameters()) if paired else 0,
             "baseline_scope": "matched common-adapter/backbone port; NOT original end-to-end reproduction" if kind in ("rgcn","simplehgn") else "internal",
             "interpretation": "Training-graph statistics, not causal importance or guaranteed superiority"}
    (directory / "decoder_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    row = {"dataset": ds.name, "seed": seed, "condition": condition, "protocol": args.protocol,
           "test_auc": test["auc"], "test_mrr": test["mrr"], "test_hits10": test["hits10"],
           "matched_test_auc": matched["auc"], "matched_test_mrr": matched["mrr"],
           "val_auc": record["valid"]["auc"], "val_mrr": record["valid"]["mrr"],
           "benchmark_val_auc": record["validation"]["benchmark"]["auc"],
           "matched_val_auc": record["validation"]["matched"]["auc"],
           "initial_val_auc": record["initial_valid"]["auc"], "initial_val_mrr": record["initial_valid"]["mrr"],
           "warm_best_epoch": warm["epoch"], "warm_last_epoch": warm["last_epoch"],
           "fine_best_epoch": record["epoch"], "fine_last_epoch": record["last_epoch"],
           "selected_warm_checkpoint": int(record["epoch"] == 0),
           "warm_reached_cap": int(warm["reached_epoch_cap"]), "fine_reached_cap": int(record["reached_epoch_cap"]),
           "lr_reductions": record["lr_reductions"], "encoder_trainable": int(condition != "frozen"),
           "parameters": sum(counts.values()), "trainable_parameters": record["trainable_parameters"],
           "decoder_parameters": counts["base"] + counts["delta"],
           "pair_head_parameters": audit["pair_head_parameters"],
           "warm_seconds": warm["duration_seconds"], "fine_seconds": record["duration_seconds"],
           "standalone_seconds": warm["duration_seconds"]+record["duration_seconds"],
           "selection": args.selection, "selection_track": args.selection_track,
           "selected_lr": args.lr, "smoke_only": int(bool(args.limit)),
           "method_version": "HHIN-HPS-20261018", "baseline_scope": audit["baseline_scope"]}
    for key in ("split_hash", "valid_candidates_hash", "test_candidates_hash", "semantic_hash",
                "matched_valid_hash", "matched_test_hash"):
        row[key] = prepared["audit"][key]
    write_csv(directory / "result.csv", [row])
    print("DONE %s seed=%d %s [%s] AUC=%.5f MRR=%.5f matched_AUC=%.5f" %
          (ds.name, seed, condition, args.protocol, test["auc"], test["mrr"], matched["auc"]), flush=True)
    return row

