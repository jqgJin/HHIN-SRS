# HHIN-SRS

Research code for **Link Prediction in Hierarchical Heterogeneous Information Networks with Role-Specific Walk Statistics**  
Qinggeng Jin, Jie Cui, Wujie Hu, Yongjie Liang and Jinzhao Wu

HHIN-SRS propagates messages separately along main and auxiliary relations. Structural residual scoring (SRS) compares short walks on the full graph with walks restricted to the target endpoint types. The three statistics are two-step walks, three-step walks and resource allocation.

## Rebuild the numerical results

Run this command from the repository root with Python 3.10 or newer. It uses only the standard library and the CSV files in [reference](reference/).

```bash
python reproduce.py
```

The script checks the paired seeds, reconciles Hetionet ranks with filtered MRR and checks the information bound. It writes the following files to `outputs/tables/`.

| File | Contents |
| --- | --- |
| `cells.csv`, `results.tex` | 120 performance cells, including means and sample standard deviations over five seeds |
| `paired_effects.csv` | Within-seed differences and their direction counts |
| `information.csv` | Mean information in bits for three walk statistics across five evaluation sets |
| `summary.json` | Rank changes by cutoff and sensitivity to excluding shared links |

This path summarizes saved measurements. To generate new predictions, follow the training instructions below. Raw graph data, checkpoints, individual prediction files, plots and manuscript files are excluded.

## Run the tests

Use a separate Python 3.10 environment for CPU tests and analysis. The tested environment uses Python 3.10.8 and PyTorch 2.8.0+cpu. Install the CPU build of PyTorch for your platform first if needed.

```bash
python -m pip install -r requirements.txt
python train.py test
```

The four suites use synthetic graphs and do not need the benchmark datasets. The launcher starts a separate Python process for each suite so that modules with the same name stay isolated.

## Obtain the data

Download the datasets from their maintainers and follow the applicable terms. The scripts read local files. No download starts during training.

| Source | Expected location |
| --- | --- |
| [HGB link prediction](https://github.com/THUDM/HGB) | `input/lp/amazon/`, `input/lp/LastFM/`, `input/lp/PubMed/` |
| [Hetionet v1.0](https://github.com/hetio/hetionet/releases/tag/v1.0.0) | `input/kg/hetionet-v1.0.0.zip` or `input/kg/hetionet-v1.0-edges.sif.gz` |
| [DRKG](https://github.com/gnn4dr/DRKG) | `input/kg/drkg.tar.gz` or `input/kg/drkg.tsv` |
| [OpenBioLink 2020, high-quality directed](https://zenodo.org/records/3834052) | `input/kg/HQ_DIR.zip` or `input/kg/HQ_DIR/` |

Each HGB folder must contain `node.dat`, `link.dat` and `link.dat.test`. A ZIP with the corresponding dataset name also works. Use the link prediction release with labeled evaluation candidates. Only Hetionet is needed for the two SRS transfer presets.

## Train the models

All presets use training seeds 42–46. The split seed controls the data partition separately. Each command runs in the foreground and writes to `runs/<preset>/`.

| Command | Experiment | Split seed | Recorded device | Runs |
| --- | --- | ---: | --- | ---: |
| `python train.py lp` | Three HGB graphs, six conditions | 123 | CUDA | 90 |
| `python train.py kg` | Three knowledge graphs, five encoder conditions | 42 | CUDA | 75 |
| `python train.py primary` | Hetionet, pooled and SRS scores | 42 | CUDA | 10 |
| `python train.py resampled` | Hetionet, pooled and SRS scores on a second partition | 20261208 | CPU | 10 |

For the first three presets, [requirements-server.txt](requirements-server.txt) records the original Python 3.7.16 environment with PyTorch 1.6.0 built for CUDA 10.1. Use a separate legacy environment if matching those runs. The resampled partition used the CPU environment above. Hardware, library versions and numerical precision can affect training results.

Inspect a preset without loading any data, or override the data directory, device and output parent. Replace the example path with a directory containing the relevant datasets.

```bash
python train.py resampled --dry-run
python train.py lp --data-root ../datasets/lp --device cpu --runs runs_cpu --dry-run
```

Remove `--dry-run` to begin training. Use a fresh output parent when changing settings. Keep the two Hetionet adapters in their respective directories. Their manifests record the code used for each partition.

### Read the experiment labels

- HGB `full` is HHIN-SRS. `neural` removes structural scoring, `pooled` omits role-specific contrasts and `flat` merges the propagation channels while retaining SRS. R-GCN and Simple-HGN are adapted to the shared evaluation protocol. The attention implementation references [HGB's myGATConv](https://github.com/THUDM/HGB/blob/master/LP/benchmark/methods/baseline/conv.py).
- The KG encoder comparison uses `HHIN` (HHIN-KG), `NoAttr`, `NoPath`, DistMult and ComplEx. DRKG and OpenBioLink are encoder comparisons only.
- In the Hetionet transfer runs, `Full` denotes SRS and `Pooled` is the matched comparator. Each test partition contains 113 treatment links. The 13 shared links make the second partition a sensitivity check.
- The performance tables report HGB AUC and MRR on a percentage scale. KG metrics use the unit interval. Benchmark and matched HGB candidate sets are reported separately.

## Check new predictions and diagnostics

After completing all four presets with the default directory layout, use the CPU analysis environment. Keep Python assertions enabled and use checkpoints from trusted runs.

```bash
python analysis/verify_predictions.py
python analysis/walk_information.py
python analysis/replay_scores.py
python reproduce.py --metrics outputs/verified --diagnostics outputs/diagnostics --out outputs/rebuilt
```

The first script recalculates metrics from predictions and checks candidate alignment. The second computes walk statistics from the graphs. The third replays saved HGB checkpoints with the role correction toggled at fixed weights. The final command uses both sets of new measurements. Run each script with `--help` to see path overrides.

## Repository contents

- [training](training/) contains the four training implementations, configuration snapshots, source fingerprints and synthetic tests.
- [analysis](analysis/) contains independent metric, walk and fixed-weight checks.
- [reference](reference/) contains four run-level CSVs (185 runs), paired Hetionet ranks, query-level walk summaries and fixed-weight replay counts. Local integer keys preserve pairings without distributing original entity identifiers.

When citing this work, use the manuscript title and author order above. Please also credit the original datasets and baseline methods used in your experiments.
