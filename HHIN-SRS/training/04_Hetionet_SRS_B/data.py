"""Streaming adapters and train-only features; Python 3.7 / NumPy 1.19 compatible."""
import array
import contextlib
import csv
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import tarfile
import zipfile

import numpy as np
from scipy import sparse

PROTOCOL = "kg-lp-bridge-hetionet-v1"
DATASETS = ("hetionet", "drkg", "openbiolink")
MAIN_TYPES = {"Compound", "Disease", "Gene"}
DRKG_TARGETS = {"DRUGBANK::treats::Compound:Disease",
                "Hetionet::CtD::Compound:Disease"}
TYPE_ALIASES = {"DRUG": "Compound", "DIS": "Disease", "GENE": "Gene"}


def digest_file(path):
    value = hashlib.sha256()
    with open(str(path), "rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with open(str(temporary), "w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
    os.replace(str(temporary), str(path))


def save_array(path, value):
    temporary = Path(str(path) + ".tmp")
    with open(str(temporary), "wb") as stream:
        np.save(stream, value, allow_pickle=False)
    os.replace(str(temporary), str(path))


def locate_source(root, dataset):
    root = Path(root).resolve()
    if dataset == "hetionet":
        for name in ("hetionet-v1.0.0.zip", "hetionet-v1.0-edges.sif.gz"):
            if (root / name).is_file():
                return root / name
        matches = sorted((root / "data_cache").glob("**/hetionet-v1.0-edges.sif.gz"))
        if matches:
            return matches[0]
    elif dataset == "drkg":
        for name in ("drkg.tsv", "drkg.tar.gz"):
            if (root / name).is_file():
                return root / name
    elif dataset == "openbiolink":
        for name in ("HQ_DIR", "HQ_DIR.zip"):
            if (root / name).exists():
                return root / name
    raise FileNotFoundError("Cannot locate {} data under {}".format(dataset, root))


def source_signature(path):
    files = [path] if path.is_file() else sorted(x for x in path.rglob("*") if x.is_file())
    return [{"name": x.name if path.is_file() else str(x.relative_to(path)),
             "bytes": x.stat().st_size, "sha256": digest_file(x)} for x in files]


@contextlib.contextmanager
def text_member(source, suffix):
    """Read only the requested member; never extract archives or load pretrained weights."""
    source = Path(source)
    if source.is_dir():
        matches = list(source.rglob(Path(suffix).name))
        if len(matches) != 1:
            raise ValueError("Expected exactly one {} inside {}".format(suffix, source))
        with open(str(matches[0]), encoding="utf-8-sig", newline="") as stream:
            yield stream
    elif source.suffix.lower() == ".zip":
        with zipfile.ZipFile(str(source)) as archive:
            members = [x for x in archive.namelist() if x.endswith(suffix) and not x.startswith("__MACOSX/")]
            if len(members) != 1:
                raise ValueError("Ambiguous/missing archive member {}: {}".format(suffix, members))
            with archive.open(members[0]) as raw:
                wrapped = gzip.GzipFile(fileobj=raw) if suffix.endswith(".gz") else raw
                with io.TextIOWrapper(wrapped, encoding="utf-8-sig", newline="") as stream:
                    yield stream
    elif source.name.endswith(".tar.gz"):
        with tarfile.open(str(source), "r|gz") as archive:
            for member in archive:
                if member.isfile() and member.name.lstrip("./") == suffix:
                    # Tar stream ExFileObject.seekable is missing on some Python releases.
                    # Decode its line iterator directly rather than wrapping it in TextIOWrapper.
                    with archive.extractfile(member) as raw:
                        yield (line.decode("utf-8-sig") for line in raw)
                    return
        raise ValueError("Missing tar member " + suffix)
    elif source.suffix == ".gz":
        with gzip.open(str(source), "rt", encoding="utf-8-sig", newline="") as stream:
            yield stream
    else:
        with open(str(source), encoding="utf-8-sig", newline="") as stream:
            yield stream


def raw_rows(source, dataset):
    if dataset == "hetionet":
        with text_member(source, "hetionet-v1.0-edges.sif.gz") as stream:
            header = next(stream).strip().split("\t")
            if header != ["source", "metaedge", "target"]:
                raise ValueError("Unexpected Hetionet header: " + repr(header))
            for row in csv.reader(stream, delimiter="\t"):
                if len(row) != 3:
                    raise ValueError("Malformed Hetionet record")
                yield row[0], row[1], row[2], "graph"
    elif dataset == "drkg":
        with text_member(source, "drkg.tsv") as stream:
            for row in csv.reader(stream, delimiter="\t"):
                if len(row) != 3:
                    raise ValueError("Malformed DRKG record")
                yield row[0], row[1], row[2], "graph"
    else:
        for split, name in (("train", "train"), ("valid", "val"), ("test", "test")):
            with text_member(source, "train_test_data/{}_sample.csv".format(name)) as stream:
                for row in csv.reader(stream, delimiter="\t"):
                    if len(row) != 6 or row[4] != "1":
                        raise ValueError("Unexpected OpenBioLink positive split record: " + repr(row))
                    yield row[0], row[1], row[2], split


def encode_keys(triples, num_entities, num_relations):
    triples = np.asarray(triples, dtype=np.int64)
    return (triples[:, 0] * num_relations + triples[:, 1]) * num_entities + triples[:, 2]


def unique_triples(values, n, r):
    values = np.asarray(values, dtype=np.int32).reshape(-1, 3)
    if not len(values):
        return values
    _, positions = np.unique(encode_keys(values, n, r), return_index=True)
    return values[np.sort(positions)]


def contains(sorted_keys, keys):
    keys = np.asarray(keys, dtype=np.int64)
    if not len(sorted_keys):
        return np.zeros(keys.shape, dtype=bool)
    positions = np.searchsorted(sorted_keys, keys)
    return sorted_keys[np.minimum(positions, len(sorted_keys) - 1)] == keys


def _features(context, types, n, r, neighbors, seed, heads, tails):
    """Bounded reservoir adjacency + sparse binary, cosine-normalized gene incidence."""
    attr_ids = np.zeros((n, neighbors), dtype=np.int32)
    attr_rel = np.full((n, neighbors), -1, dtype=np.int32)
    seen = np.zeros(n, dtype=np.int64)
    rng = np.random.RandomState(seed)
    head_pos = np.full(n, -1, dtype=np.int32)
    tail_pos = np.full(n, -1, dtype=np.int32)
    head_pos[heads] = np.arange(len(heads))
    tail_pos[tails] = np.arange(len(tails))
    gene_ids = np.flatnonzero(types == "Gene")
    gene_pos = np.full(n, -1, dtype=np.int32)
    gene_pos[gene_ids] = np.arange(len(gene_ids))
    drug_rows, drug_cols, dis_rows, dis_cols = (array.array("i") for _ in range(4))
    main = np.isin(types, list(MAIN_TYPES))
    for index, (h0, rel0, t0) in enumerate(context):
        h, rel, t = int(h0), int(rel0), int(t0)
        if main[h] != main[t]:
            center, other, direction = (h, t, rel) if main[h] else (t, h, rel + r)
            seen[center] += 1
            count = int(seen[center])
            slot = count - 1 if count <= neighbors else int(rng.randint(count))
            if slot < neighbors:
                attr_ids[center, slot], attr_rel[center, slot] = other, direction
        if gene_pos[t] >= 0:
            if head_pos[h] >= 0:
                drug_rows.append(int(head_pos[h])); drug_cols.append(int(gene_pos[t]))
            elif tail_pos[h] >= 0:
                dis_rows.append(int(tail_pos[h])); dis_cols.append(int(gene_pos[t]))
        if gene_pos[h] >= 0:
            if head_pos[t] >= 0:
                drug_rows.append(int(head_pos[t])); drug_cols.append(int(gene_pos[h]))
            elif tail_pos[t] >= 0:
                dis_rows.append(int(tail_pos[t])); dis_cols.append(int(gene_pos[h]))
        if (index + 1) % 1000000 == 0:
            print("  features: {:,}/{:,} context edges".format(index + 1, len(context)), flush=True)

    def incidence(rows, cols, count):
        matrix = sparse.csr_matrix((np.ones(len(rows), dtype=np.float32),
                                    (np.asarray(rows), np.asarray(cols))),
                                   shape=(count, len(gene_ids)), dtype=np.float32)
        matrix.sum_duplicates()
        matrix.data[:] = 1.0
        degree = np.asarray(matrix.sum(axis=1)).ravel()
        scale = np.zeros(len(degree), dtype=np.float32)
        positive = degree > 0
        scale[positive] = 1.0 / np.sqrt(degree[positive])
        return sparse.diags(scale).dot(matrix).tocsr()
    return attr_ids, attr_rel, incidence(drug_rows, drug_cols, len(heads)), incidence(dis_rows, dis_cols, len(tails))


def prepare(root, cache_root, dataset, neighbors=32, split_seed=42):
    source = locate_source(root, dataset)
    fingerprint = {"protocol": PROTOCOL, "adapter_sha256": digest_file(__file__),
                   "dataset": dataset, "sources": source_signature(source),
                   "neighbors": neighbors, "split_seed": split_seed}
    folder = Path(cache_root) / dataset
    meta_file = folder / "meta.json"
    if meta_file.is_file():
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        if meta["fingerprint"] != fingerprint:
            raise ValueError("Cache provenance changed; use a new --cache directory: " + str(folder))
        return Graph(folder, meta)
    folder.mkdir(parents=True, exist_ok=True)
    print("Preparing {} from {} (all rows; no pretrained embeddings)".format(dataset, source), flush=True)
    entities, entity_ids, types, relations, relation_ids = [], {}, [], [], {}
    type_lookup = {}
    if dataset == "openbiolink":
        with text_member(source, "graph_files/nodes.csv") as stream:
            for row in csv.reader(stream, delimiter="\t"):
                if len(row) != 2:
                    raise ValueError("Malformed OpenBioLink node record")
                type_lookup[row[0]] = TYPE_ALIASES.get(row[1], row[1])
                entity_ids[row[0]] = len(entities)
                entities.append(row[0]); types.append(type_lookup[row[0]])

    def entity(name):
        if name not in entity_ids:
            typ = type_lookup.get(name) if dataset == "openbiolink" else name.split("::", 1)[0]
            if not typ:
                raise ValueError("Unknown entity/type " + name)
            entity_ids[name] = len(entities)
            entities.append(name); types.append(typ)
        return entity_ids[name]

    def relation(name):
        if name not in relation_ids:
            relation_ids[name] = len(relations); relations.append(name)
        return relation_ids[name]

    context_values = array.array("i")
    targets = {key: array.array("i") for key in ("graph", "train", "valid", "test")}
    target_r = relation("TARGET::drug_disease_indication")
    audit = {"raw_rows": 0, "non_target_official_heldout": 0,
             "direct_drug_disease_context_removed": 0, "target_source_counts": {}}
    for head_name, rel_name, tail_name, split in raw_rows(source, dataset):
        h, t = entity(head_name), entity(tail_name)
        is_target = ((dataset == "hetionet" and rel_name == "CtD") or
                     (dataset == "drkg" and rel_name in DRKG_TARGETS) or
                     (dataset == "openbiolink" and rel_name == "DIS_DRUG"))
        audit["raw_rows"] += 1
        if is_target:
            if types[h] == "Disease" and types[t] == "Compound":
                h, t = t, h
            if (types[h], types[t]) != ("Compound", "Disease"):
                raise ValueError("Target type mismatch")
            targets[split].extend((h, target_r, t))
            audit["target_source_counts"][rel_name] = audit["target_source_counts"].get(rel_name, 0) + 1
        elif dataset == "openbiolink" and split != "train":
            audit["non_target_official_heldout"] += 1
        elif {types[h], types[t]} == {"Compound", "Disease"}:
            # Avoid same-pair aliases, inverse relations and cross-source direct shortcuts.
            audit["direct_drug_disease_context_removed"] += 1
        else:
            context_values.extend((h, relation(rel_name), t))
        if audit["raw_rows"] % 1000000 == 0:
            print("  read {:,} rows".format(audit["raw_rows"]), flush=True)
    n, r = len(entities), len(relations)
    context = unique_triples(np.asarray(context_values, dtype=np.int32), n, r)
    del context_values
    if dataset == "openbiolink":
        splits = {key: unique_triples(targets[key], n, r) for key in ("train", "valid", "test")}
        split_method = "official positive splits; DIS_DRUG reversed to Compound->Disease"
    else:
        target = unique_triples(targets["graph"], n, r)
        order = np.random.RandomState(split_seed).permutation(len(target))
        nv = int(len(target) * 0.15)
        nt = int(len(target) * 0.15)
        splits = {"valid": target[order[:nv]], "test": target[order[nv:nv + nt]],
                  "train": target[order[nv + nt:]]}
        split_method = "fixed pair-deduplicated 70/15/15; split_seed={}".format(split_seed)
    if any(len(value) == 0 for value in splits.values()):
        raise ValueError("Empty target split; cannot run formal experiment")
    split_keys = {key: np.sort(encode_keys(value, n, r)) for key, value in splits.items()}
    for left, right in (("train", "valid"), ("train", "test"), ("valid", "test")):
        if np.intersect1d(split_keys[left], split_keys[right]).size:
            raise ValueError("Overlapping target splits: {} / {}".format(left, right))
    type_names = sorted(set(types))
    type_array = np.asarray(types)
    head_ids = np.flatnonzero(type_array == "Compound").astype(np.int32)
    tail_ids = np.flatnonzero(type_array == "Disease").astype(np.int32)
    if not len(context) or not len(head_ids) or not len(tail_ids):
        raise ValueError("Missing context or typed candidate entities")
    observed = np.zeros(n, dtype=bool)
    observed[context[:, 0]] = True; observed[context[:, 2]] = True
    observed[splits["train"][:, 0]] = True; observed[splits["train"][:, 2]] = True
    audit["entities_without_any_training_edge"] = int((~observed).sum())
    audit["test_queries_with_unseen_endpoint"] = int((~observed[splits["test"][:, 0]] |
                                                     ~observed[splits["test"][:, 2]]).sum())
    attrs, attr_rels, drug_gene, disease_gene = _features(
        context, type_array, n, r, neighbors, split_seed, head_ids, tail_ids)
    for name, value in dict(context=context, heads=head_ids, tails=tail_ids,
                            types=np.asarray([type_names.index(t) for t in types], dtype=np.int32),
                            attr_ids=attrs, attr_rels=attr_rels, **splits).items():
        save_array(folder / (name + ".npy"), value)
    sparse.save_npz(str(folder / "drug_gene.npz"), drug_gene)
    sparse.save_npz(str(folder / "disease_gene.npz"), disease_gene)
    meta = {"fingerprint": fingerprint, "dataset": dataset, "entities": entities,
            "relations": relations, "type_names": type_names, "split_method": split_method,
            "target_relation": target_r, "counts": {"entities": n, "context": len(context),
            "relations": r, "heads": len(head_ids), "tails": len(tail_ids),
            **{k: len(v) for k, v in splits.items()}}, "audit": audit,
            "path": "binary shared-gene cosine; all gene incidence from eligible training context only"}
    meta["artifacts"] = {path.name: digest_file(path) for path in sorted(folder.iterdir())
                         if path.suffix in (".npy", ".npz")}
    atomic_json(meta_file, meta)  # completion marker written last
    return Graph(folder, meta)


class Graph:
    def __init__(self, folder, meta):
        self.folder, self.meta = Path(folder), meta
        for name, expected in meta["artifacts"].items():
            if digest_file(self.folder / name) != expected:
                raise ValueError("Prepared cache checksum mismatch: " + name)
        self.n, self.r = len(meta["entities"]), len(meta["relations"])
        for key in ("context", "train", "valid", "test", "heads", "tails", "types", "attr_ids", "attr_rels"):
            setattr(self, key, np.load(str(self.folder / (key + ".npy")), mmap_mode="r", allow_pickle=False))
        self.type_pools = [np.flatnonzero(self.types == i).astype(np.int32)
                           for i in range(len(meta["type_names"]))]
        self.target_all = np.concatenate((self.train, self.valid, self.test))
        self.train_keys = np.unique(np.concatenate((encode_keys(self.context, self.n, self.r),
                                                    encode_keys(self.train, self.n, self.r))))
        self.head_pos = np.full(self.n, -1, dtype=np.int32)
        self.tail_pos = np.full(self.n, -1, dtype=np.int32)
        self.head_pos[self.heads] = np.arange(len(self.heads))
        self.tail_pos[self.tails] = np.arange(len(self.tails))
        self.drug_gene = sparse.load_npz(str(self.folder / "drug_gene.npz"))
        self.disease_gene = sparse.load_npz(str(self.folder / "disease_gene.npz"))

    def path_pairs(self, heads, tails):
        h, t = self.head_pos[np.asarray(heads)], self.tail_pos[np.asarray(tails)]
        if np.any(h < 0) or np.any(t < 0):
            raise ValueError("Path prior only defined on Compound->Disease")
        value = np.asarray(self.drug_gene[h].multiply(self.disease_gene[t]).sum(axis=1)).ravel()
        return np.log1p(10.0 * value).astype(np.float32)

    def path_block(self, heads, tails):
        value = (self.drug_gene[self.head_pos[heads]] @
                 self.disease_gene[self.tail_pos[tails]].T).toarray()
        return np.log1p(10.0 * value).astype(np.float32)


def negative_tails(graph, triples, count, rng, known_keys=None):
    """Type-constrained rejection sampling; never silently return a known positive."""
    triples = np.asarray(triples, dtype=np.int64)
    known_keys = graph.train_keys if known_keys is None else known_keys
    result = np.empty((len(triples), count), dtype=np.int64)
    tail_types = graph.types[triples[:, 2]]
    for typ in np.unique(tail_types):
        rows = np.flatnonzero(tail_types == typ)
        pool = graph.type_pools[int(typ)]
        result[rows] = pool[rng.randint(len(pool), size=(len(rows), count))]
    prefix = ((triples[:, 0] * graph.r + triples[:, 1]) * graph.n)[:, None]
    bad = contains(known_keys, prefix + result)
    for _ in range(30):
        if not bad.any():
            return result
        for row in np.flatnonzero(bad.any(axis=1)):
            pool = graph.type_pools[int(tail_types[row])]
            result[row, bad[row]] = pool[rng.randint(len(pool), size=int(bad[row].sum()))]
        bad = contains(known_keys, prefix + result)
    for row in np.flatnonzero(bad.any(axis=1)):
        pool = graph.type_pools[int(tail_types[row])]
        keys = prefix[row, 0] + pool.astype(np.int64)
        allowed = pool[~contains(known_keys, keys)]
        if not len(allowed):
            raise ValueError("No admissible negative for head/relation " + repr(triples[row, :2]))
        result[row, bad[row]] = allowed[rng.randint(len(allowed), size=int(bad[row].sum()))]
    return result
