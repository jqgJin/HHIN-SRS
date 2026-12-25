"""Keep only local pairing keys when exporting numeric summaries."""


def rank_rows(rows):
    """Use a common index across both partitions so shared test links stay paired."""
    rows = list(rows)
    ids = {
        col: {value: i for i, value in enumerate(sorted({int(row[col]) for row in rows}))}
        for col in ("head", "tail")
    }
    if len({r["relation"] for r in rows}) != 1:
        raise ValueError("Expected the single Hetionet treatment relation")
    for row in rows:
        yield dict(partition=row["partition"], seed=row["seed"],
                   compound=ids["head"][int(row["head"])], disease=ids["tail"][int(row["tail"])],
                   pooled=row["pooled"], srs=row["srs"])


def walk_rows(rows):
    """Replace each benchmark query by its ordinal within the corresponding graph."""
    indices = {}
    for row in rows:
        dataset = row["dataset"]
        lookup = indices.setdefault(dataset, {})
        key = (row["head"], row["relation"], row["target"])
        yield dict(dataset=dataset, query=lookup.setdefault(key, len(lookup)),
                   statistic=row["statistic"], bits=row["bits"],
                   roundoff=row["roundoff"], relative_error=row["relative_error"])
