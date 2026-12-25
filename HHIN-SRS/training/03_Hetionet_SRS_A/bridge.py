"""Train-only LP pair features for a bounded Compound x Disease bridge study."""
import json
import os
from pathlib import Path

import numpy as np
from scipy import sparse

from data import atomic_json, digest_file, negative_tails


def adjacency(graph):
    rows = np.concatenate((graph.context, graph.train))
    h, t = rows[:, 0], rows[:, 2]
    A = sparse.coo_matrix((np.ones(2 * len(rows), dtype=np.float64),
                           (np.r_[h, t], np.r_[t, h])), shape=(graph.n, graph.n)).tocsr()
    A.setdiag(0); A.eliminate_zeros(); A.data[:] = 1
    # Exactly the LP rule: main types are target endpoint types.
    main_types = np.unique(graph.types[np.r_[graph.heads, graph.tails]])
    main = np.isin(graph.types, main_types).astype(np.float64)
    M = A.multiply(main[:, None]).multiply(main[None, :]).tocsr()
    M.eliminate_zeros()
    return A, M


def raw_features(A, M, heads, tails):
    """11 LP columns; cubic correction deletes the queried pair, both directions."""
    degree = np.asarray(A.sum(axis=1)).ravel()
    main_degree = np.asarray(M.sum(axis=1)).ravel()
    direct = A[heads][:, tails].toarray()
    direct_main = M[heads][:, tails].toarray()
    features = np.zeros((len(heads), len(tails), 11), dtype=np.float64)
    features[:, :, 0] = degree[heads, None] - direct
    features[:, :, 1] = degree[tails][None, :] - direct
    all_values, main_values = [], []
    for X, edge, d in ((A, direct, degree), (M, direct_main, main_degree)):
        row = X[heads]
        two = row @ X
        count2 = two[:, tails].toarray()
        count3 = (two @ X[:, tails]).toarray() - edge * (d[heads, None] + d[tails][None, :] - 1)
        ra = (row.multiply(1.0 / np.maximum(degree, 1)[None, :]) @ X[:, tails]).toarray()
        values = [count2, count3, ra]
        if X is A: all_values = values
        else: main_values = values
    for j, (a, m) in enumerate(zip(all_values, main_values)):
        if np.min(a - m) < -1e-7 or np.min(m) < -1e-7:
            raise ValueError("Invalid nonnegative structural evidence")
        features[:, :, 2+j] = a
        features[:, :, 5+2*j] = m
        features[:, :, 6+2*j] = np.maximum(a-m, 0)
    return np.maximum(features, 0)


class PairEvidence:
    def __init__(self, graph, values, mean, scale, fingerprint):
        self.graph, self.values = graph, values
        self.mean, self.scale, self.fingerprint = mean, scale, fingerprint

    def pairs(self, heads, tails):
        hi, ti = self.graph.head_pos[np.asarray(heads)], self.graph.tail_pos[np.asarray(tails)]
        if np.any(hi < 0) or np.any(ti < 0):
            raise ValueError("Structural branch is target-only")
        return self.values[hi, ti]

    def block(self, heads, tails):
        hi, ti = self.graph.head_pos[np.asarray(heads)], self.graph.tail_pos[np.asarray(tails)]
        if np.any(hi < 0) or np.any(ti < 0):
            raise ValueError("Invalid target candidate")
        return self.values[hi[:, None], ti[None, :]]


def prepare_bridge(graph, cache, bank_size=16):
    # Dense pair cache is intentionally bounded; never silently subsample a benchmark.
    count = len(graph.heads) * len(graph.tails)
    if count > 2000000:
        raise ValueError("This bridge package is bounded to 2 million target pairs; use Hetionet.")
    cache = Path(cache); cache.mkdir(parents=True, exist_ok=True)
    spec = {"source": graph.meta["fingerprint"], "code": digest_file(Path(__file__)),
            "bank_size": bank_size, "bank_seed": 1847, "main_rule": "target endpoint types",
            "feature_source": "eligible context + target training positives only"}
    path, meta_path = cache / "pair_features.npz", cache / "pair_features.json"
    if meta_path.is_file() and path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta["spec"] != spec or meta["sha256"] != digest_file(path):
            raise ValueError("Bridge cache changed/corrupt; select a NEW --cache directory")
        with np.load(str(path), allow_pickle=False) as z:
            return PairEvidence(graph, z["values"], z["mean"], z["scale"], meta["sha256"])
    A, M = adjacency(graph)
    values = np.empty((len(graph.heads), len(graph.tails), 11), dtype=np.float32)
    # One source row at a time bounds sparse two-step intermediates.
    for i, head in enumerate(graph.heads):
        values[i:i+1] = np.log1p(raw_features(A, M, np.array([head]), graph.tails)).astype(np.float32)
        if (i+1) % 100 == 0 or i+1 == len(graph.heads):
            print("pair features: {}/{} heads".format(i+1, len(graph.heads)), flush=True)
    provisional = PairEvidence(graph, values, None, None, None)
    bank = negative_tails(graph, graph.train, bank_size, np.random.RandomState(1847))
    training = np.concatenate((provisional.pairs(graph.train[:, 0], graph.train[:, 2]),
                               provisional.pairs(np.repeat(graph.train[:, 0], bank_size), bank.ravel())))
    mean = training.mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = training.std(axis=0, dtype=np.float64).astype(np.float32)
    scale[scale < 1e-6] = 1
    with open(str(path)+".tmp", "wb") as stream:
        np.savez_compressed(stream, values=values, mean=mean, scale=scale, normalization_negative_tails=bank)
    os.replace(str(path)+".tmp", str(path))
    fingerprint = digest_file(path)
    atomic_json(meta_path, {"spec": spec, "sha256": fingerprint, "pairs": count,
                           "mean": mean.tolist(), "scale": scale.tolist()})
    return PairEvidence(graph, values, mean, scale, fingerprint)
