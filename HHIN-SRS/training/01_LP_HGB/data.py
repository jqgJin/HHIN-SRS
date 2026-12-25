"""Read-only HGB input; fixed splits/features; two explicitly separate protocols."""
from __future__ import annotations

import hashlib
import io
import json
import random
import zipfile
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

import numpy as np


def array_hash(*arrays):
    digest = hashlib.sha256()
    for array in arrays:
        array = np.ascontiguousarray(array)
        digest.update(str((array.shape, str(array.dtype))).encode("ascii"))
        digest.update(array.tobytes())
    return digest.hexdigest()


def locate(root, name):
    entries = sorted(Path(root).resolve().iterdir())
    directories = [p for p in entries if p.is_dir() and p.name.lower() == name.lower()]
    archives = [p for p in entries if p.is_file() and p.name.lower() == name.lower() + ".zip"]
    if directories:
        return directories[0].resolve()
    if archives:
        return archives[0].resolve()
    raise FileNotFoundError("Missing %s/ or %s.zip under %s" % (name, name, root))


@contextmanager
def open_source(source, filename):
    if source.is_dir():
        with (source / filename).open("r", encoding="utf-8-sig") as stream:
            yield stream
    else:
        with zipfile.ZipFile(str(source)) as archive:
            names = [n for n in archive.namelist()
                     if n.split("/")[-1] == filename and "__MACOSX" not in n]
            if len(names) != 1:
                raise ValueError("Expected exactly one %s in %s" % (filename, source))
            with archive.open(names[0]) as binary:
                with io.TextIOWrapper(binary, encoding="utf-8-sig") as stream:
                    yield stream


class Dataset:
    def __init__(self, root, name, symmetric=()):
        self.name, self.source = name, locate(root, name)
        digest, records = hashlib.sha256(), []
        with open_source(self.source, "node.dat") as stream:
            for line in stream:
                digest.update(line.encode("utf-8"))
                parts = line.rstrip("\r\n").split("\t")
                if len(parts) < 3:
                    raise ValueError("Malformed node.dat")
                attributes = None
                if len(parts) > 3 and parts[3].strip():
                    attributes = np.fromstring(parts[3], sep=",", dtype=np.float32)
                    if len(attributes) != len(parts[3].split(",")) or not np.isfinite(attributes).all():
                        raise ValueError("Malformed/non-finite attributes")
                records.append((int(parts[0]), int(parts[2]), attributes))
        if not records:
            raise ValueError("Empty node.dat")
        self.n = max(row[0] for row in records) + 1
        if sorted(row[0] for row in records) != list(range(self.n)):
            raise ValueError("Node IDs must be unique and contiguous from zero")
        types = {t: i for i, t in enumerate(sorted({row[1] for row in records}))}
        width = max([len(row[2]) for row in records if row[2] is not None] or [0])
        self.types = np.zeros(self.n, dtype=np.int64)
        self.attrs = np.zeros((self.n, width), dtype=np.float32)
        self.attr_mask = np.zeros(self.n, dtype=np.float32)
        for node, node_type, attributes in records:
            self.types[node] = types[node_type]
            if attributes is not None:
                self.attrs[node, :len(attributes)] = attributes
                self.attr_mask[node] = 1
        self.type_nodes = {t: np.where(self.types == t)[0] for t in range(len(types))}
        # Transductive node features are public input, not held-out link labels.
        for ids in self.type_nodes.values():
            ids = ids[self.attr_mask[ids] > 0]
            if width and len(ids):
                values = self.attrs[ids]
                scale = values.std(0)
                scale[scale < 1e-6] = 1
                self.attrs[ids] = np.clip((values - values.mean(0)) / scale, -10, 10)
        del records

        def links(filename):
            rows = []
            with open_source(self.source, filename) as stream:
                for line in stream:
                    digest.update(line.encode("utf-8"))
                    parts = line.split()
                    if len(parts) < 3:
                        raise ValueError("Malformed %s" % filename)
                    h, t, r = map(int, parts[:3])
                    if not (0 <= h < self.n and 0 <= t < self.n) or r < 0:
                        raise ValueError("Invalid endpoint/relation")
                    if len(parts) > 3 and (not np.isfinite(float(parts[3])) or float(parts[3]) <= 0):
                        raise ValueError("Positive-only HGB source required; do not pass labeled candidates")
                    rows.append((h, t, r))
            return np.asarray(sorted(set(rows)), dtype=np.int64).reshape(-1, 3)

        self.train, self.test = links("link.dat"), links("link.dat.test")
        if not len(self.train) or not len(self.test):
            raise ValueError("Empty training or test links")
        self.source_hash = digest.hexdigest()
        self.targets = sorted(set(self.test[:, 2].tolist()))
        self.rindex = {r: i for i, r in enumerate(self.targets)}
        self.schema = {}
        for h, t, r in np.concatenate([self.train, self.test]):
            pair = (int(self.types[h]), int(self.types[t]))
            if int(r) in self.schema and self.schema[int(r)] != pair:
                raise ValueError("Relation has inconsistent endpoint types")
            self.schema[int(r)] = pair
        self.main_types = {t for r in self.targets for t in self.schema[r]}
        self.symmetric = set(int(r) for r in symmetric)
        if not self.symmetric.issubset(self.schema):
            raise ValueError("Unknown symmetric relation in supplied policy")
        if any(self.schema[r][0] != self.schema[r][1] for r in self.symmetric):
            raise ValueError("Same-relation symmetry requires identical endpoint type domains")


def target_array(rows, ds):
    return np.asarray([(h, t, ds.rindex[int(r)]) for h, t, r in rows
                       if int(r) in ds.rindex], dtype=np.int64).reshape(-1, 3)


def positive_sets(rows, ds):
    known = defaultdict(set)
    for h, t, raw_r in rows:
        if int(raw_r) in ds.rindex:
            r = ds.rindex[int(raw_r)]
            known[(int(h), r)].add(int(t))
            # Node-type equality does NOT imply label symmetry.
            if int(raw_r) in ds.symmetric:
                known[(int(t), r)].add(int(h))
    return dict(known)


def split_edges(ds, seed, limit=0):
    rng, graph, valid, removed = np.random.RandomState(seed), [], [], 0

    def key(h, t, r):
        # Group reciprocal messages, but preserve the original ordered labels.
        return (min(h, t), max(h, t), r) if ds.schema[r][0] == ds.schema[r][1] else (h, t, r)

    test_keys = {key(int(h), int(t), int(r)) for h, t, r in ds.test}
    for r in sorted(ds.schema):
        rows = ds.train[ds.train[:, 2] == r]
        if r not in ds.targets:
            if limit and len(rows) > limit:
                rows = rows[rng.choice(len(rows), limit, replace=False)]
            graph.extend(map(tuple, rows.tolist()))
            continue
        groups = defaultdict(list)
        for h, t, raw_r in rows:
            k = key(int(h), int(t), int(raw_r))
            if k in test_keys:
                removed += 1
            else:
                groups[k].append((int(h), int(t), int(raw_r)))
        keys = sorted(groups)
        rng.shuffle(keys)
        if limit:
            keys = keys[:limit]
        if len(keys) < 2:
            raise ValueError("Too few target training groups for relation %d" % r)
        count = min(len(keys) - 1, max(1, int(round(0.1 * len(keys)))))
        for i, k in enumerate(keys):
            (valid if i < count else graph).extend(groups[k])
    test = ds.test
    if limit:
        test = np.concatenate([test[test[:, 2] == r][:limit] for r in ds.targets])
    return (np.asarray(sorted(graph), dtype=np.int64).reshape(-1, 3),
            np.asarray(sorted(valid), dtype=np.int64).reshape(-1, 3), test, removed)


def semantic_profiles(ds, graph, seed, width=64):
    auxiliary = np.where(~np.isin(ds.types, list(ds.main_types)))[0]
    if not len(auxiliary):
        return np.zeros((ds.n, 0), dtype=np.float32), np.zeros(ds.n, dtype=np.float32)
    values = np.zeros((ds.n, width), dtype=np.float32)
    values[auxiliary] = np.random.RandomState(seed).normal(
        0, 1 / np.sqrt(width), (len(auxiliary), width)).astype(np.float32)
    h, t = graph[:, 0], graph[:, 1]
    mh, mt = np.isin(ds.types[h], list(ds.main_types)), np.isin(ds.types[t], list(ds.main_types))
    degree = np.bincount(np.r_[t[mh & ~mt], h[~mh & mt]], minlength=ds.n)
    idf = np.log((1 + sum(len(ds.type_nodes[q]) for q in ds.main_types)) / (1 + degree)) + 1
    values[auxiliary] *= idf[auxiliary, None]
    np.add.at(values, h[mh & ~mt], values[t[mh & ~mt]])
    np.add.at(values, t[~mh & mt], values[h[~mh & mt]])
    values /= np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-8)
    initial, selected = values.copy(), np.isin(graph[:, 2], ds.targets)
    np.add.at(values, h[selected], initial[t[selected]])
    np.add.at(values, t[selected], initial[h[selected]])
    norm = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.maximum(norm, 1e-8), (norm[:, 0] > 1e-8).astype(np.float32)


def adjacency(rows):
    neighbors = defaultdict(set)
    for h, t, _ in rows:
        if h != t:
            neighbors[int(h)].add(int(t))
            neighbors[int(t)].add(int(h))
    return {h: np.asarray(sorted(ts), dtype=np.int64) for h, ts in neighbors.items()}


class Sampler:
    def __init__(self, ds, graph, seed):
        self.ds, self.seed, self.adj = ds, seed, adjacency(graph)
        self.pools, self.filtered = {}, {}

    def pool(self, h, r):
        k = (h, r)
        if k not in self.pools:
            rng = np.random.RandomState((self.seed + h * 113 + r * 997) % (2 ** 32 - 1))
            first, result = self.adj.get(h, []), set()
            tail_type = self.ds.schema[self.ds.targets[r]][1]
            for _ in range(512):
                if not len(first) or len(result) >= 128:
                    break
                second = self.adj.get(int(first[rng.randint(len(first))]), [])
                if len(second):
                    t = int(second[rng.randint(len(second))])
                    if t != h and self.ds.types[t] == tail_type:
                        result.add(t)
            self.pools[k] = np.asarray(sorted(result), dtype=np.int64)
        return self.pools[k]

    def negatives(self, queries, count, known, stage, seed, hard_probability=1.0):
        rng, fallback = np.random.RandomState(seed), 0
        result = np.empty((len(queries), count), dtype=np.int64)
        for i, (h, _, r) in enumerate(queries):
            h, r = int(h), int(r)
            forbidden, k = known.get((h, r), set()), (stage, h, r)
            if k not in self.filtered:
                self.filtered[k] = np.asarray([t for t in self.pool(h, r) if t not in forbidden], dtype=np.int64)
            pool, selected = self.filtered[k], []
            if rng.random_sample() < hard_probability and len(pool):
                selected = pool[rng.choice(len(pool), min(count, len(pool)), replace=False)].tolist()
            hard = len(selected)
            legal = self.ds.type_nodes[self.ds.schema[self.ds.targets[r]][1]]
            for _ in range(max(100, count * 50)):
                if len(selected) == count:
                    break
                t = int(legal[rng.randint(len(legal))])
                if t != h and t not in forbidden and t not in selected:
                    selected.append(t)
            if len(selected) < count:
                remaining = [int(t) for t in legal if t != h and t not in forbidden and t not in selected]
                if len(remaining) < count - len(selected):
                    raise ValueError("Not enough unique legal negatives for (%d,%d)" % (h, r))
                selected.extend(rng.choice(remaining, count - len(selected), replace=False).tolist())
            result[i] = selected
            fallback += count - hard
        return result, fallback


def strict_candidates(queries, negatives):
    tails = np.column_stack([queries[:, 1], negatives])
    width = tails.shape[1]
    edges = np.column_stack([np.repeat(queries[:, 0], width), tails.ravel(), np.repeat(queries[:, 2], width)])
    labels = np.zeros(tails.shape, dtype=np.int64)
    labels[:, 0] = 1
    return {"edges": edges, "labels": labels.ravel(), "queries": queries, "width": width}


def hgb_candidates(ds, positives, topology, seed=1):
    """Equivalent two-hop exclusion/choices on demand, without an N x N matrix.

    Test topology may contain benchmark-held-out positives ONLY here, on the
    evaluation side. Never return it as the encoder graph or training sampler.
    """
    neighbors, rng, edges, labels = adjacency(topology), random.Random(seed), [], []
    empty_heads = 0
    for raw_r in ds.targets:
        r, tail_type = ds.rindex[raw_r], ds.schema[raw_r][1]
        by_head = defaultdict(list)
        for h, t, _ in positives[positives[:, 2] == raw_r]:
            by_head[int(h)].append(int(t))
        for h in sorted(by_head):
            # Do not cache every head's potentially dense two-hop neighborhood.
            # Only one head's pool is held at a time, especially for PubMed.
            two = set()
            first = neighbors.get(h, [])
            for middle in first:
                two.update(neighbors.get(int(middle), []))
            two.difference_update(first)
            two.discard(h)
            candidates = np.asarray(sorted(two), dtype=np.int64)
            pool = candidates[ds.types[candidates] == tail_type].tolist()
            tails = sorted(by_head[h])
            edges.extend((h, t, r) for t in tails)
            labels.extend([1] * len(tails))
            # Reference HGB draws with replacement and has no fallback if empty.
            sampled = rng.choices(pool, k=len(tails)) if pool else []
            empty_heads += int(not pool)
            edges.extend((h, t, r) for t in sampled)
            labels.extend([0] * len(sampled))
    return {"edges": np.asarray(edges, dtype=np.int64).reshape(-1, 3),
            "labels": np.asarray(labels, dtype=np.int64), "width": 0,
            "empty_negative_heads": empty_heads}


def candidate_distribution(candidates, ds, degree):
    """Post-hoc diagnostics, never inputs to the encoder or model selection."""
    output = []
    for raw_r, compact in ds.rindex.items():
        selected = candidates["edges"][:, 2] == compact
        edges, labels = candidates["edges"][selected], candidates["labels"][selected]
        _, counts = np.unique(edges[labels == 1, 0], return_counts=True)
        row = {"relation": raw_r, "positive_per_head_mean": float(counts.mean()),
               "positive_per_head_max": int(counts.max()),
               "one_positive_head_fraction": float((counts == 1).mean())}
        for label, name in ((1, "positive"), (0, "negative")):
            values = degree[edges[labels == label, 1]]
            row[name + "_tail_train_degree_mean"] = float(values.mean()) if len(values) else None
            row[name + "_tail_train_degree_q95"] = float(np.percentile(values, 95)) if len(values) else None
        output.append(row)
    return output


def prepare(ds, args, directory):
    directory = Path(directory)
    graph, valid_rows, test_rows, removed = split_edges(ds, args.split_seed, args.limit)
    train = target_array(graph, ds)
    sampler = Sampler(ds, graph, args.candidate_seed)
    known = positive_sets(graph, ds)
    if args.protocol == "strict":
        valid_queries, test_queries = target_array(valid_rows, ds), target_array(test_rows, ds)
        vn, vf = sampler.negatives(valid_queries, args.eval_negatives,
                                   positive_sets(np.concatenate([graph, valid_rows]), ds),
                                   "valid", args.candidate_seed + 100000)
        tn, tf = sampler.negatives(test_queries, args.eval_negatives,
                                   positive_sets(np.concatenate([graph, valid_rows, ds.test]), ds),
                                   "test", args.candidate_seed + 200000)
        valid, test = strict_candidates(valid_queries, vn), strict_candidates(test_queries, tn)
        extra = {"valid_random_fallback_fraction": vf / float(vn.size),
                 "test_random_fallback_fraction": tf / float(tn.size)}
    else:
        valid = hgb_candidates(ds, valid_rows, np.concatenate([graph, valid_rows]), args.candidate_seed)
        test = hgb_candidates(ds, test_rows, np.concatenate([ds.train, ds.test]), args.candidate_seed)
        extra = {"valid_empty_negative_heads": valid["empty_negative_heads"],
                 "test_empty_negative_heads": test["empty_negative_heads"]}
    # Separate, explicitly labelled, SAME-training-topology diagnostic track.
    # This does NOT replace/relax the HGB test pool or force val/test gaps to close.
    if args.protocol == "strict" and args.eval_negatives == args.audit_negatives:
        matched_valid, matched_test = valid, test
    else:
        valid_queries, test_queries = target_array(valid_rows, ds), target_array(test_rows, ds)
        vn, vf = sampler.negatives(valid_queries, args.audit_negatives,
                                   positive_sets(np.concatenate([graph, valid_rows]), ds),
                                   "audit_valid", args.candidate_seed + 100000)
        tn, tf = sampler.negatives(test_queries, args.audit_negatives,
                                   positive_sets(np.concatenate([graph, valid_rows, ds.test]), ds),
                                   "audit_test", args.candidate_seed + 200000)
        matched_valid, matched_test = strict_candidates(valid_queries, vn), strict_candidates(test_queries, tn)
        extra.update({"matched_valid_fallback_fraction": vf / float(vn.size),
                      "matched_test_fallback_fraction": tf / float(tn.size)})
    semantic, semantic_mask = semantic_profiles(ds, graph, args.feature_seed)
    audit = {"dataset": ds.name, "protocol": args.protocol, "source_hash": ds.source_hash,
             "split_seed": args.split_seed, "feature_seed": args.feature_seed,
             "candidate_seed": args.candidate_seed, "symmetric_relations": sorted(ds.symmetric),
             "targets": ds.targets, "main_node_types": sorted(ds.main_types),
             "split_hash": array_hash(graph, valid_rows, test_rows), "topology_hash": array_hash(graph),
             "valid_candidates_hash": array_hash(valid["edges"], valid["labels"]),
             "test_candidates_hash": array_hash(test["edges"], test["labels"]),
             "matched_valid_hash": array_hash(matched_valid["edges"], matched_valid["labels"]),
             "matched_test_hash": array_hash(matched_test["edges"], matched_test["labels"]),
             "semantic_hash": array_hash(semantic, semantic_mask), "removed_overlap_rows": removed,
             "metric_aggregation": "macro mean of per-relation AUC and per-relation MRR",
             "test_topology_encoder_access": False, "smoke_only": bool(args.limit),
             "selection_track": args.selection_track,
             "matched_definition": "per-positive fixed-K; both pools from training graph only; average ties"}
    audit.update(extra)
    audit["candidate_counts"] = {}
    # Never invent HGB negatives or silently omit an unevaluable relation.
    for name, candidates in (("valid", valid), ("test", test),
                             ("matched_valid", matched_valid), ("matched_test", matched_test)):
        counts = []
        for raw_r, r in ds.rindex.items():
            selected = candidates["edges"][:, 2] == r
            labels = candidates["labels"][selected]
            if not len(labels) or not labels.min() == 0 or not labels.max() == 1:
                raise ValueError("%s relation %d has no positive/negative class under %s. "
                                 "For sparse smoke use --protocol strict, or increase --limit; "
                                 "formal HGB never inserts a random fallback." % (name, raw_r, args.protocol))
            counts.append({"relation": raw_r, "positives": int(labels.sum()),
                           "negatives": int(len(labels) - labels.sum()),
                           "heads": int(len(np.unique(candidates["edges"][selected, 0])))})
        audit["candidate_counts"][name] = counts
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "candidate_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    np.savez_compressed(str(directory / "candidates.npz"), graph=graph, train=train,
                        targets=np.asarray(ds.targets), protocol=np.asarray(args.protocol),
                        width=np.asarray(valid["width"]),
                        valid_edges=valid["edges"], valid_labels=valid["labels"],
                        test_edges=test["edges"], test_labels=test["labels"],
                        matched_width=np.asarray(matched_valid["width"]),
                        matched_valid_edges=matched_valid["edges"], matched_valid_labels=matched_valid["labels"],
                        matched_test_edges=matched_test["edges"], matched_test_labels=matched_test["labels"])
    degree = np.zeros(ds.n, dtype=np.int64)
    for node, tails in sampler.adj.items():
        degree[node] = len(tails)
    distributions = {name: candidate_distribution(c, ds, degree) for name, c in
                     (("valid", valid), ("test", test), ("matched_valid", matched_valid), ("matched_test", matched_test))}
    (directory / "protocol_audit.json").write_text(json.dumps({
        "warning": "Descriptive only; different label populations may still differ. No automatic test-driven changes.",
        "encoder_graph_hash": audit["topology_hash"], "distributions": distributions}, indent=2), encoding="utf-8")
    np.savez_compressed(str(directory / "node_features.npz"), types=ds.types, attached=ds.attrs,
                        attached_mask=ds.attr_mask, semantic=semantic, semantic_mask=semantic_mask)
    prepared = {"graph": graph, "train": train, "sampler": sampler, "known": known,
            "valid": valid, "test": test, "semantic": semantic,
            "matched_valid": matched_valid, "matched_test": matched_test,
            "semantic_mask": semantic_mask, "audit": audit}
    if getattr(args, "hps", False):
        prepare_pairs(ds, prepared, args, directory)
    return prepared


PAIR_NAMES = ("log_degree_head", "log_degree_tail", "log_cn_all", "log_walk3_all", "log_ra_all",
              "log_cn_main", "log_cn_aux", "log_walk3_main", "log_walk3_aux", "log_ra_main", "log_ra_aux")
POOLED_COLUMNS = (0, 1, 2, 3, 4)


class PairFeatures:
    """Exact short-walk statistics on an undirected, binary TRAINING graph.

    All/main adjacency share one node-ID space. No dense N x N matrices.
    Each queried pair is removed in BOTH directions, including parallel types.
    For loop-free symmetric A, (A_without_ht^3)[h,t] equals
    (A^3)[h,t] - A[h,t]*(degree[h] + degree[t] - 1).
    Two-hop counts/RA are unchanged by this pair deletion (h != t).
    Counts are walks, not arbitrary simple-path or causality estimates.
    """
    def __init__(self, ds, graph, head_chunk=16, query_chunk=256):
        try:
            from scipy import sparse
        except ImportError:
            raise ImportError("Pair features require SciPy >=1.5; use a Python-3.7-compatible SciPy on the old server")
        self.head_chunk, self.query_chunk = head_chunk, query_chunk
        h, t = graph[:, 0], graph[:, 1]
        nonself = h != t
        h, t = h[nonself], t[nonself]
        main = np.isin(ds.types[h], list(ds.main_types)) & np.isin(ds.types[t], list(ds.main_types))
        def matrix(selected):
            rows, cols = np.r_[h[selected], t[selected]], np.r_[t[selected], h[selected]]
            a = sparse.csr_matrix((np.ones(len(rows), dtype=np.float64), (rows, cols)), shape=(ds.n, ds.n))
            a.sum_duplicates()
            a.data[:] = 1
            a.sort_indices()
            return a
        self.all, self.main = matrix(np.ones(len(h), dtype=bool)), matrix(main)
        self.degree = np.asarray(self.all.sum(1)).ravel()
        self.main_degree = np.asarray(self.main.sum(1)).ravel()
        self.inverse_degree = 1.0 / np.maximum(self.degree, 1)

    def raw(self, edges, progress=False):
        edges = np.asarray(edges, dtype=np.int64)
        if edges.ndim != 2 or edges.shape[1] != 3:
            raise ValueError("Pair queries need (head, tail, compact relation)")
        if not len(edges):
            return np.empty((0, len(PAIR_NAMES)), dtype=np.float32)
        # A self query has no direct loop because all input self loops are removed.
        # Loop deletion does not change the graph, so no cubic correction applies.
        output = np.empty((len(edges), len(PAIR_NAMES)), dtype=np.float32)
        order = np.argsort(edges[:, 0], kind="mergesort")
        heads, begins = np.unique(edges[order, 0], return_index=True)
        boundaries = np.r_[begins, len(order)]
        for start in range(0, len(heads), self.head_chunk):
            hs = heads[start:start + self.head_chunk]
            # Only this bounded group of two-hop rows is materialized.
            products = [a[hs].dot(a).tocsr() for a in (self.all, self.main)]
            for j, h in enumerate(hs):
                ids = order[boundaries[start+j]:boundaries[start+j+1]]
                for offset in range(0, len(ids), self.query_chunk):
                    idx = ids[offset:offset+self.query_chunk]
                    tails = edges[idx, 1]
                    values = []
                    for a, product, degree in zip((self.all, self.main), products, (self.degree, self.main_degree)):
                        repeated = np.repeat(j, len(idx))
                        common = a[np.repeat(h, len(idx))].multiply(a[tails])
                        cn = np.asarray(common.sum(1)).ravel()
                        ra = np.asarray(common.dot(self.inverse_degree)).ravel()
                        walk = np.asarray(product[repeated].multiply(a[tails]).sum(1)).ravel()
                        direct = a[h][:, tails].toarray().ravel()
                        walk -= direct * (degree[h] + degree[tails] - 1)
                        values.append((cn, np.maximum(walk, 0), ra))
                    (cn, w3, ra), (mc, mw3, mr) = values
                    direct = self.all[h][:, tails].toarray().ravel()
                    output[idx] = np.log1p(np.column_stack([
                        self.degree[h] - direct, self.degree[tails] - direct,
                        cn, w3, ra, mc, np.maximum(cn-mc, 0), mw3, np.maximum(w3-mw3, 0),
                        mr, np.maximum(ra-mr, 0)]))
            if progress and (start == 0 or start % (self.head_chunk * 100) == 0 or start + len(hs) == len(heads)):
                print("[pair] exact train-graph features: heads %d/%d, queries=%d" %
                      (start + len(hs), len(heads), len(edges)), flush=True)
        if not np.isfinite(output).all():
            raise FloatingPointError("Non-finite structural features")
        return output


def prepare_pairs(ds, prepared, args, directory):
    """Fixed negative bank shared by ALL methods; only train labels filter it.

    This changes TRAINING sampling, never benchmark validation/test candidates.
    Standardization uses train-bank rows only. Test features are lazy, after
    validation selection, and never participate in feature normalization.
    """
    q, known = prepared["train"], prepared["known"]
    available = []
    for h, _, r in q:
        legal = ds.type_nodes[ds.schema[ds.targets[int(r)]][1]]
        forbidden = known.get((int(h), int(r)), set())
        available.append(len(legal) - len(forbidden) - int(ds.types[h] == ds.schema[ds.targets[int(r)]][1] and int(h) not in forbidden))
    width = min(args.bank_negatives, min(available))
    if width < 1:
        raise ValueError("No legal training negatives")
    negative, _ = prepared["sampler"].negatives(q, width, known, "fixed_bank", args.candidate_seed + 300000, 0.5)
    prepared["train_bank"] = negative
    directory = Path(directory)
    contract = {"version": 1, "graph": prepared["audit"]["topology_hash"], "train": array_hash(q),
                "negative_bank": array_hash(negative), "names": list(PAIR_NAMES), "width": width,
                "head_chunk": args.path_head_chunk, "edge_mask": "undirected query-pair deletion, all relation channels",
                "normalization": "train bank only", "training_filter": "training positives only; held-out labels unused"}
    contract_path = directory / "pair_contract.json"
    previous = json.loads(contract_path.read_text(encoding="utf-8")) if contract_path.exists() else None
    if previous is not None and any(previous.get(k) != v for k,v in contract.items()):
        raise ValueError("Pair cache contract mismatch; use a new output")
    builder = PairFeatures(ds, prepared["graph"], args.path_head_chunk)
    prepared["pair_builder"] = builder
    path = directory / "train_pair.npy"
    if not path.exists():
        tails = np.column_stack([q[:, 1], negative])
        edges = np.column_stack([np.repeat(q[:, 0], width+1), tails.ravel(), np.repeat(q[:, 2], width+1)])
        values = builder.raw(edges, progress=True).reshape(len(q), width+1, -1)
        temporary = directory / "train_pair.partial.npy"
        np.save(str(temporary), values)
        temporary.replace(path)
    prepared["train_pair"] = np.load(str(path), mmap_mode="r", allow_pickle=False)
    expected = (len(q), width+1, len(PAIR_NAMES))
    if prepared["train_pair"].shape != expected:
        raise ValueError("Wrong pair cache shape")
    flat = prepared["train_pair"].reshape(-1, len(PAIR_NAMES))
    mean, scale = np.asarray(flat.mean(0), dtype=np.float32), np.asarray(flat.std(0), dtype=np.float32)
    scale[scale < 1e-6] = 1
    prepared["pair_mean"], prepared["pair_scale"] = mean, scale
    for name in ("valid", "matched_valid"):
        attach_pair(prepared, prepared[name], directory / (name + "_pair.npy"))
    contract["features_sha256"] = array_hash(prepared["train_pair"])
    if previous is not None and previous.get("features_sha256") != contract["features_sha256"]:
        raise ValueError("Corrupt training pair feature cache")
    contract["effective_train_negatives"] = min(args.train_negatives, width)
    # Compare the immutable input portion on reuse, not the appended diagnostics.
    contract_path.write_text(json.dumps(contract, indent=2), encoding="utf-8")
    np.savez_compressed(str(directory / "train_bank.npz"), positives=q, negatives=negative, mean=mean, scale=scale)


def attach_pair(prepared, candidate, cache_path):
    cache_path = Path(cache_path)
    if not cache_path.exists():
        values = prepared["pair_builder"].raw(candidate["edges"], progress=True)
        temporary = cache_path.with_name(cache_path.stem + ".partial.npy")
        np.save(str(temporary), values)
        temporary.replace(cache_path)
    candidate["pair"] = np.load(str(cache_path), mmap_mode="r", allow_pickle=False)
    if candidate["pair"].shape != (len(candidate["edges"]), len(PAIR_NAMES)):
        raise ValueError("Candidate structural cache shape mismatch")


def bank_batch(prepared, args, seed, features=True):
    bank = prepared["train_bank"]
    count = min(args.train_negatives, bank.shape[1])
    rng = np.random.RandomState(seed)
    # One without-replacement subset per positive, identical across methods.
    choices = np.argsort(rng.random_sample(bank.shape), axis=1)[:, :count]
    rows = np.arange(len(bank))[:, None]
    negatives = bank[rows, choices]
    columns = np.column_stack([np.zeros(len(bank), dtype=np.int64), choices+1])
    values = np.asarray(prepared["train_pair"][rows, columns], dtype=np.float32) if features else None
    return negatives, values

