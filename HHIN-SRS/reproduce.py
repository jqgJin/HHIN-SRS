"""Rebuild HHIN-SRS tables from paired metrics with the Python standard library."""
import argparse
from collections import defaultdict
import csv
from fractions import Fraction
import json
import math
from pathlib import Path
from statistics import fmean, mean, stdev

ROOT = Path(__file__).resolve().parent
SEEDS = range(42, 47)
LP = ("amazon", "LastFM", "PubMed")
KG = ("hetionet", "drkg", "openbiolink")
PARTITIONS = ("primary", "resampled")
LP_METRICS = ("test_auc", "test_mrr", "matched_test_auc", "matched_test_mrr")
KG_METRICS = ("MRR", "Hits@1", "Hits@3", "Hits@10", "SampledAUC", "SampledAUPR")
LABELS = dict(amazon="Amazon", LastFM="LastFM", PubMed="PubMed", hetionet="Hetionet",
              neural="Neural only", pooled="Pooled", full="HHIN-SRS", flat="Flat + SRS",
              simplehgn="Simple-HGN", rgcn="R-GCN", HHIN="HHIN-KG", NoAttr="No aggregation",
              NoPath="No gene prior", DistMult="DistMult", ComplEx="ComplEx",
              Pooled="Pooled", Full="SRS")
BLOCKS = [
    ("LPMain", "lp", LP, ("rgcn", "simplehgn", "full"), LP_METRICS),
    ("LPAblation", "lp", LP, ("neural", "pooled", "flat", "full"), LP_METRICS[:2]),
    ("KGMain", "kg", KG[:1], ("DistMult", "ComplEx", "HHIN"), KG_METRICS),
    ("KGAblation", "kg", KG[:1], ("NoAttr", "NoPath", "HHIN"), KG_METRICS),
    ("PrimaryRows", "primary", KG[:1], ("Pooled", "Full"), KG_METRICS),
    ("ResampledRows", "resampled", KG[:1], ("Pooled", "Full"), KG_METRICS),
]


def read(folder, name):
    with (folder / (name + ".csv")).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write(folder, name, rows):
    with (folder / (name + ".csv")).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def load_metrics(folder):
    values = defaultdict(dict)
    for stage, expected in (("lp", 90), ("kg", 75), ("primary", 10), ("resampled", 10)):
        rows = read(folder, stage)
        if len(rows) != expected:
            raise ValueError(f"{stage} needs {expected} rows, got {len(rows)}")
        for row in rows:
            key = stage, row["dataset"], row["condition" if stage == "lp" else "variant"]
            seed = int(row["seed"])
            if seed not in SEEDS or seed in values[key]:
                raise ValueError(f"Unexpected or repeated seed {seed} for {key}")
            values[key][seed] = row

    def series(stage, graph, model, metric):
        rows = values[stage, graph, model]
        scores = [float(rows[seed][metric]) for seed in SEEDS]
        if not all(0 <= v <= 1 for v in scores):
            raise ValueError(f"Invalid metric for {stage}, {graph}, {model}, {metric}")
        return [100 * value for value in scores] if stage == "lp" else scores
    return series


def write_tables(series, out):
    cells, macros = [], []
    for panel, stage, graphs, models, metrics in BLOCKS:
        lines = []
        for i, graph in enumerate(graphs):
            if i:
                lines.append(r"\midrule")
            if stage in PARTITIONS:
                lines.append(r"\multicolumn{7}{@{}l}{\textit{" + stage.capitalize() + r" partition}}\\")
            means = {m: {v: mean(series(stage, graph, v, m)) for v in models} for m in metrics}
            for j, model in enumerate(models):
                fields = [LABELS[graph] if j == 0 else ""] if stage == "lp" else []
                ref = (panel, model) in {("LPAblation", "full"), ("KGAblation", "HHIN")}
                fields.append(LABELS[model] + (" (ref.)" if ref else ""))
                for m in metrics:
                    avg = means[m][model]
                    sd = stdev(series(stage, graph, model, m))
                    # Only exact ties at the unrounded maximum are jointly highlighted.
                    rank = 1 + sum(v > avg for v in means[m].values())
                    cells.append(dict(panel=panel, dataset=graph, method=LABELS[model], metric=m,
                                      mean=avg, sample_sd=sd, rank=rank, bold=int(rank == 1)))
                    text = f"{avg:.4f}"
                    if rank == 1:
                        text = r"\mathbf{" + text + "}"
                    fields.append("$" + text + r"\sd" + f"{sd:.4f}$")
                lines.append(" & ".join(fields) + r" \\")
        macros.append("\\newcommand{\\" + panel + "}{%\n" + "\n".join(lines) + "%\n}")
    write(out, "cells", cells)
    (out / "results.tex").write_text("\n\n".join(macros) + "\n", encoding="utf-8")
    return cells


def paired_effects(series, out):
    rows = []
    for stage, graphs, pairs, metrics in [
        ("lp", LP, [("pooled", "neural"), ("full", "pooled"), ("full", "flat"),
                    ("full", "simplehgn"), ("full", "rgcn")], LP_METRICS),
        ("kg", KG, [("HHIN", name) for name in ("NoAttr", "NoPath", "DistMult", "ComplEx")], KG_METRICS),
        ("primary", KG[:1], [("Full", "Pooled")], KG_METRICS),
        ("resampled", KG[:1], [("Full", "Pooled")], KG_METRICS),
    ]:
        for graph in graphs:
            for left, right in pairs:
                for m in metrics:
                    a, b = (series(stage, graph, v, m) for v in (left, right))
                    changes = [x - y for x, y in zip(a, b)]
                    rows.append(dict(experiment=stage, graph=graph, left=left, right=right,
                                     metric=m, mean=mean(changes), sd=stdev(changes),
                                     positive=sum(x > 0 for x in changes),
                                     zero=changes.count(0), negative=sum(x < 0 for x in changes),
                                     **{f"run_{i}": v for i, v in enumerate(changes, 1)}))
    write(out, "paired_effects", rows)


def rank_analysis(folder, series):
    groups = {p: {} for p in PARTITIONS}
    for row in read(folder, "ranks"):
        pair = int(row["compound"]), int(row["disease"])
        key = pair, int(row["seed"])
        group = groups[row["partition"]]
        if key in group:
            raise ValueError(f"Duplicate link and seed {key}")
        group[key] = Fraction(row["pooled"]), Fraction(row["srs"])
    common = set.intersection(*({pair for pair, seed in group} for group in groups.values()))
    if len(common) != 13:
        raise ValueError("The two Hetionet partitions must share 13 test links")
    summary = {}
    for stage, group in groups.items():
        links = {pair for pair, seed in group}
        if len(links) != 113 or set(group) != {(pair, s) for pair in links for s in SEEDS}:
            raise ValueError(f"Incomplete paired ranks for {stage}")
        if not all(1 <= rank <= 136 for row in group.values() for rank in row):
            raise ValueError("Ranks must be within the disease inventory")
        change = {k: 1 / y - 1 / x for k, (x, y) in group.items()}
        by_link = {k: mean(change[k, s] for s in SEEDS) for k in links}
        delta = mean(change.values())
        by_seed = [mean(change[k, s] for k in links) for s in SEEDS]
        for idx, model in enumerate(("Pooled", "Full")):
            from_ranks = [mean(1 / group[k, s][idx] for k in links) for s in SEEDS]
            logged = series(stage, "hetionet", model, "MRR")
            if any(abs(float(x) - y) > 1e-12 for x, y in zip(from_ranks, logged)):
                raise ValueError(f"MRR mismatch in {stage} for {model}")
        # The hit-depth identity in the article assumes integer ranks.
        integral = all(rank.denominator == 1 for row in group.values() for rank in row)
        cumulative = {}
        if integral:
            terms = [Fraction(sum(int(y <= j) - int(x <= j) for x, y in group.values()),
                              len(group) * j * (j + 1)) for j in range(1, 136)]
            if sum(terms) != delta:
                raise ValueError("Depth decomposition failed")
            for k in (1, 3, 10):
                amount = sum(terms[:k])
                cumulative[str(k)] = dict(change=float(amount), share=float(amount / delta) if delta else None)
        leave = {name: min(mean(v for k, v in by_link.items() if k[i] != t)
                           for t in {k[i] for k in links}) for i, name in enumerate(("compound", "disease"))}
        summary[stage] = dict(
            mrr_difference=float(delta), sd=float(stdev(by_seed)),
            range=[float(min(by_seed)), float(max(by_seed))], cumulative=cumulative,
            top1_up=sum(x > 1 == y for x, y in group.values()),
            top1_down=sum(y > 1 == x for x, y in group.values()),
            improved_equal_declined=[sum(x > 0 for x in by_link.values()),
                                     sum(x == 0 for x in by_link.values()),
                                     sum(x < 0 for x in by_link.values())],
            omit_shared=float(mean(v for k, v in by_link.items() if k not in common)),
            min_after_omission={name: float(x) for name, x in leave.items()})
    return summary


def walk_information(folder, out):
    groups = defaultdict(dict)
    for row in read(folder, "walks"):
        values = groups[row["dataset"], row["statistic"]]
        if row["query"] in values or not 0 <= float(row["roundoff"]) < 2e-11:
            raise ValueError("Query repeated or entropy calculation failed")
        values[row["query"]] = row
    replay = read(folder, "fixed_weight_replay")
    summary = []
    for graph, expected in zip((*LP, *PARTITIONS), (6675, 1878, 3048, 113, 113)):
        record = dict(dataset=graph, queries=expected)
        for stat in ("two_step", "three_step", "resource_allocation"):
            rows = groups[graph, stat]
            if set(rows) != {str(i) for i in range(expected)}:
                raise ValueError(f"Unexpected queries for {graph} {stat}")
            bits = fmean(float(x["bits"]) for x in rows.values())
            err = fmean(float(x["relative_error"]) for x in rows.values())
            if not 0 <= bits <= 1 or not 0 <= err <= math.sqrt(bits * math.log(2) / 2) + 1e-10:
                raise ValueError(f"Information bound failed for {graph} {stat}")
            record[stat] = f"{bits:.4f}"
        summary.append(record)
        if graph in LP:
            rows = [x for x in replay if x["graph"] == graph]
            if sorted(int(x["seed"]) for x in rows) != list(SEEDS):
                raise ValueError("Incomplete fixed-weight replay")
            total = sum(int(x["queries"]) for x in rows)
            if total != expected * len(SEEDS):
                raise ValueError("Unexpected replay query count")
            changed = sum(int(x["toggle_first_rank_differences"]) for x in rows)
            print(f"{graph}: {changed:,}/{total:,} first-positive ranks changed")
    write(out, "information", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, default=ROOT / "reference")
    parser.add_argument("--diagnostics", type=Path, default=ROOT / "reference")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "tables")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    series = load_metrics(args.metrics)
    summary = rank_analysis(args.metrics, series)
    cells = write_tables(series, args.out)
    paired_effects(series, args.out)
    walk_information(args.diagnostics, args.out)
    report = dict(cells=len(cells), highlighted_means=sum(c["bold"] for c in cells), **summary)
    (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Reproduced {len(cells)} performance cells and 15 information values in {args.out}")


if __name__ == "__main__":
    main()
