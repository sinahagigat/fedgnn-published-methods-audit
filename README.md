# fedgnn-published-methods-audit

Code and run records for the comparison of federated averaging (FedAvg) with published federated
graph learning methods in our article

> S. Haghighat, M. A. Balafar. When the protocol picks the winner: a controlled audit of federated
> graph learning methods for illicit transaction detection. (submitted)

The study keeps everything fixed that is not part of a method: data, client partitions, round and
epoch budgets, stopping rule, checkpoint selection, seeds and evaluation. FedGCN, FedGTA, FedSpray and
FedSage+ are run against FedAvg with the same GCN on three protocols: Elliptic split into Louvain
communities (N, 0.17% of edges cut), Elliptic split at random (R, 90.06% cut), both with 20 seeds,
and AMLworld HI-Small split by bank (NB, about 88.4% cut), with 5 seeds. A class-weighted loss for
FedSage+ and FedSpray is checked afterwards, as an exploratory sensitivity analysis on Elliptic.

This is the third repository of the project. The earlier Elliptic study is
[fedgnn-elliptic-audit](https://github.com/sinahagigat/fedgnn-elliptic-audit)
(DOI 10.5281/zenodo.23825265), and the AMLworld experiments and the FED-PUB port are
[fedgnn-amlworld-audit](https://github.com/sinahagigat/fedgnn-amlworld-audit)
(DOI 10.5281/zenodo.24328163). Nothing here changes either of them.

## What is where

`main.py`, `src/` and `configs/` are the code and settings of the runs. The code is a copy of the
FED-PUB code in fedgnn-amlworld-audit (`e1/`) with four methods added, each one file in `src/fed/`:
`fedgcn.py`, `fedgta.py`, `fedspray.py` and `fedsageplus.py`, plus their dispatch in `src/train.py`
and their names in `src/config.py`. Every run record stores a hash of the Python files in `src/` and of
`main.py` (`code_hash`). The methods were added one after another, so the records carry five hashes:

| `code_hash` | Run folders |
|---|---|
| `34b4a8bd9152` | `results/FGL0` |
| `5fb3c2391ee4` | `results/GTAAVG` |
| `caa8b872f0bc` | FedAvg, FedGCN, FedGTA and FedSpray on N and R (`results/N_*`, `results/R_*`) |
| `cadb5fed7108` | all NB runs (`results/NB_*`) and FedSpray with PyTorch Geometric initialization on N and R |
| `7e199a0565e7` | FedSage+ on N and R and all runs in `results_weighted_sens/` |

The last is the hash of `src/` as it is here; `src/` has not been changed since the last run, and the
change log in `PLAN.md` records each addition. To check that the additions left the earlier code paths
alone, seed 42 of FedAvg on protocol N was run again with the released code (1 thread) and compared
with `results/N_FedAvg_GCN` by `tools/compare_runs.py`: `RESULT: PASS, identical bit for bit`
(scores, best round, rounds run and all test metrics).

`PLAN.md` is the plan that was frozen before the runs, with a change log at the end that records every
later decision and deviation.

`results/<protocol>_<method>/` holds one run record per method and protocol (`artifacts.json`, with
the per-round history and all test metrics), the run log and the per-node scores. FedGCN on
NB ran as two processes, seeds 42-44 in `NB_FedGCN_L2_GCN` and 45-46 in `NB_FedGCN_L2_GCN_b`.
`results/FGL0` and `results/GTAAVG` are the identity checks on protocol A of the earlier study:
FedGCN with L = 0 and FedGTA with its aggregation turned into plain averaging must reproduce the
released FedAvg runs bit for bit.

The prediction files (`predictions/*.npz`) hold only the scores of the models (`p_*`). The labels
(`y_val`, `y_test`) were removed from them to respect the licenses of the Elliptic and AMLworld data, so
recomputing AP from the scores needs the labels loaded from the original datasets (see Data). All test
metrics are also stored in each `artifacts.json`.

`results_weighted_sens/` is the weighted-loss sensitivity analysis: its configs, the six run folders,
the logs, `make_configs.py`, `analyze_sens.py` and its output `summary.md`.

In the run logs, local folders are written as `REPO_DIR` (the repository), `DATA_DIR` (the data folder)
and `PYTHON_HOME` (the Python installation); the logs are otherwise unchanged. The stderr files of the
runs held only a warning from `torch.jit` and are not included.

`checks/` holds the outputs of the leakage test (gate 1), of the checks of each port against the
official code (gate 2, levels 1 and 2) and of the identity checks. `tools/` has the scripts that
produce them, the scripts that turn the run records into the tables and figures of the paper, and
`run_e4_main.ps1`, which starts the main runs. `analysis/` holds what those scripts write. `lit/` is
the literature search that chose the methods (gate 0).

`external/` holds files copied unchanged from the two earlier repositories, because some numbers of
the paper combine them with the runs here:

- `fedgnn-amlworld-audit/e2/results/NB1/artifacts.json`: FedAvg on NB, seeds 42-46. It was run with
  the same code and config in that repository and is not repeated here; the record holds other
  designs too, and only FedAvg_GCN is read.
- `fedgnn-amlworld-audit/e2/results/NC1/artifacts.json`: the centralized GCN on AMLworld, seeds
  42-46, for the share of the gap to centralized training that FedGCN closes on NB.
- `fedgnn-amlworld-audit/e1/analysis/output/runs.csv`: the FED-PUB and FedAvg runs on protocol N,
  for the FED-PUB row of the main table.
- `fedgnn-amlworld-audit/e2/tools/build_aml_graph.py`: builds the AMLworld graph (see Data).
- `fedgnn-elliptic-audit/analysis/output/tables.json`: the released analysis output of the earlier
  study, from which Fig. 2 (table `fixed_detail`) and Fig. S9 (table `runB`) are redrawn.
- `fedgnn-elliptic-audit/results/v7/D1` to `D10/artifacts_slim.json`: the centralized GCN on
  Elliptic, seeds 42-61, for the comparison of FedGCN on R with centralized training.

`external/SHA256SUMS` lists their hashes, which equal those in the `MANIFEST.sha256` of the source
repositories.

## Data

Neither dataset is redistributed here.

Elliptic (Weber et al., 2019): download `elliptic_txs_features.csv`, `elliptic_txs_classes.csv` and
`elliptic_txs_edgelist.csv` from Kaggle (`ellipticco/elliptic-data-set`) or through PyTorch
Geometric's `EllipticBitcoinDataset`, and put the three files in one folder, here `data/elliptic`.

AMLworld (Altman et al., NeurIPS 2023 Datasets and Benchmarks, license CDLA-Sharing-1.0): download
`HI-Small_Trans.csv`, `HI-Small_accounts.csv` and `HI-Small_Patterns.txt` from the AMLworld release
(Kaggle, `ealtman2019/ibm-transactions-for-anti-money-laundering-aml`) into `data/amlworld`, then
build the graph once:

```
python external/fedgnn-amlworld-audit/e2/tools/build_aml_graph.py --aml-dir data/amlworld --out-dir data/aml_graph
```

This writes `aml_hi_small_graph.pt`, a marker file `AMLWORLD` that tells the loader to use it, and
`graph_meta.json` with the graph's hash. The configs still carry the `raw_dir` of the machine they
were written on; `--data-dir` replaces it and is not part of the config hash.

## Environment

```
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

All runs used Python 3.14.6 on CPU with deterministic algorithms; each run record stores the
versions it ran with. networkx has to stay at 3.6.1, because 3.7 returns different Louvain
communities for the same seed and so changes every client partition of protocol N. Results repeat
to the last digit only with the same number of torch threads. The thread count of each run is in
its log and in Table S9 of Online Resource 1: 1 for every Elliptic run except FedSage+ (4); on NB 2
for FedGTA and FedSpray, 8 for FedGCN and 6 for the FedAvg runs of fedgnn-amlworld-audit.

## Rerunning the experiments

All commands are run from the repository root. A run that stops can be started again with the same
command; finished seeds are skipped. One Elliptic run takes 4 to 26 minutes, one NB run 2 to 13
hours (Table S9).

Main runs on Elliptic, one process per protocol and method:

```
python -u main.py --config configs/e4_N_main.yaml --data-dir data/elliptic --output-dir results/N_FedAvg_GCN --seeds 42-61 --variants FedAvg_GCN --threads 1 --skip-analysis
```

The same with `e4_R_main.yaml` and `R_` for protocol R, and with `FedGCN_L2_GCN`, `FedGTA_GCN`,
`FedSpray` and `FedSpray_PyGInit` in place of `FedAvg_GCN`; `FedSagePlus` with `--threads 4`. On
Windows, `tools/run_e4_main.ps1` starts these in the background (it uses the `python` on the path,
or the interpreter named in the environment variable `E4_PYTHON`):

```
./tools/run_e4_main.ps1 -Protocols N,R -DataDir data/elliptic -Variants FedAvg_GCN,FedGCN_L2_GCN,FedGTA_GCN,FedSpray,FedSpray_PyGInit
./tools/run_e4_main.ps1 -Protocols N,R -DataDir data/elliptic -Variants FedSagePlus -Threads 4
```

Main runs on AMLworld:

```
python -u main.py --config configs/e4_NB_main.yaml --data-dir data/aml_graph --output-dir results/NB_FedGTA_GCN --seeds 42-46 --variants FedGTA_GCN --threads 2 --skip-analysis
```

and the same for `FedSpray` and `FedSpray_PyGInit`, and for `FedGCN_L2_GCN` with `--threads 8`.

Progress shows in the run log (the first line is for PowerShell, the second for Linux and macOS) and
in the number of finished seeds:

```
Get-Content results/N_FedAvg_GCN/run.log -Tail 5
tail -n 5 results/N_FedAvg_GCN/run.log
python -c "import json; r = json.load(open('results/N_FedAvg_GCN/artifacts.json'))['runs']; print(sum(x['status'] == 'completed' for x in r.values()), 'of 20 done')"
```

Weighted-loss sensitivity:

```
python results_weighted_sens/make_configs.py
python -u main.py --config results_weighted_sens/configs/e4ws_N.yaml --data-dir data/elliptic --output-dir results_weighted_sens/N_FedSagePlus_W --seeds 42-61 --variants FedSagePlus_W --threads 4 --skip-analysis
python results_weighted_sens/analyze_sens.py
```

The run line is repeated for `FedSpray_W` and `FedSpray_PyGInit_W` with `--threads 1`, and for
protocol R with `e4ws_R.yaml`; `results_weighted_sens/resume.ps1 -DataDir data/elliptic` restarts
all six in the background.

## Gate 1 and gate 2

Gate 1 perturbs the features or labels of the validation and test periods and requires every weight
to stay bit-identical in all rounds; with `--control` the perturbation goes to the training period
and the test must fail. Both runs of a test use the same thread count, so any count will do. It is run for
each method on N and R:

```
python tools/gate1_leakage.py --config configs/e4_gate1.yaml --variant FedGCN_L2_GCN --protocol N --data-dir data/elliptic --threads 4
python tools/gate1_leakage.py --config configs/e4_gate1.yaml --variant FedGCN_L2_GCN --protocol N --data-dir data/elliptic --threads 4 --control
```

with `FedAvg_GCN`, `FedGTA_GCN`, `FedSpray` and `FedSagePlus` as the other variants. The results are
written to `checks/gate1_*.json`.

Gate 2 compares each port with the official code, which is not redistributed. Clone it at the commit
we checked against: FedGCN (github.com/yh-yao/FedGCN, 378438d), FedGTA (github.com/xkLi-Allen/FedGTA,
f8f6828), FedSpray (github.com/xbfu/FedSpray, 7e3d589) and OpenFGL for FedSage+
(github.com/xkLi-Allen/OpenFGL, 5483768). Level 1 feeds the same inputs to both and compares every
intermediate quantity:

```
python tools/fedgcn_level1_check.py --fedgcn-src <FedGCN>/src --data-dir data/elliptic
python tools/fedgta_level1_check.py --fedgta-src <FedGTA>
python tools/fedspray_level1_check.py --fedspray-src <FedSpray> --clients 3
python tools/fedsageplus_level1_check.py --openfgl-src <OpenFGL> --data <OpenFGL>/cora
```

Level 2 trains both on the official data and splits with ten paired seeds and tests the difference:

```
python tools/fedgta_level2_check.py --fedgta-src <FedGTA> --data <folder with Cora/ and PubMed/> --dataset Cora --side official --seeds 0-9
python tools/fedgta_level2_check.py --fedgta-src <FedGTA> --data <folder with Cora/ and PubMed/> --dataset Cora --side port --seeds 0-9
python tools/level2_compare.py --official checks/fedgta_level2_Cora_official.json --port checks/fedgta_level2_Cora_port.json
python tools/fedspray_level2_check.py --fedspray-src <FedSpray> --side official --seeds 0-9
python tools/fedspray_level2_check.py --fedspray-src <FedSpray> --side port --seeds 0-9
python tools/level2_compare.py --official checks/fedspray_level2_PubMed_official.json --port checks/fedspray_level2_PubMed_port.json
```

and the same for FedGTA on PubMed. The identity checks run `configs/e4_A_fedgcn_L0.yaml` and
`configs/e4_A_fedgta_as_fedavg.yaml` with seeds 42-46 and 4 threads into `results/FGL0` and
`results/GTAAVG`, and compare them with `tools/compare_runs.py`. That comparison needs the full
protocol A records of the earlier study with their predictions, which are not public (only the slim
records are), so its outputs are given in `checks/`. Since the released prediction files no longer
hold the labels, `compare_runs.py` compares the score arrays that both sides hold and lists the others
as not compared.

## Tables and figures

The analysis only reads the run records and takes seconds:

```
python tools/final_tables.py
python tools/fig1_edge_cut.py
python tools/or1_tables.py
python tools/or1_figures.py
python results_weighted_sens/analyze_sens.py
```

`final_tables.py` writes `analysis/runs.csv`, `summary.csv` and `paired_vs_fedavg.csv`, the numbers of
the main results table and of Fig. 1; `fig1_edge_cut.py` draws `analysis/Fig1.eps`. `or1_tables.py`
writes to `analysis/or1/` the main table with the FED-PUB row and Holm-adjusted p-values
(`main_table.csv`), Tables S1 to S11 of Part A of Online Resource 1 as LaTeX, the weighted-loss table
as CSV, and the other numbers quoted in the text (`numbers.txt`). `or1_figures.py` draws Fig. 2 and
Figs. S1 and S9 there. Parts B to D of Online Resource 1 come from the analysis scripts of the two
earlier repositories.

## License

The code is MIT licensed (see `LICENSE`). Run records and analysis outputs are CC BY 4.0. The FedSage+
port follows OpenFGL, whose MIT license is in `third_party/OpenFGL_LICENSE.txt`; the FedGCN port
follows the official simulation, whose MIT license is in `third_party/FedGCN_LICENSE.txt`. FedGTA and
FedSpray are reimplemented from their papers and official repositories; no code of theirs is included.

`src/fed/fedpub.py` is excluded from the MIT license of this repository. It is the FED-PUB port of
fedgnn-amlworld-audit, ported from github.com/JinheonBaek/FED-PUB, which has no license, and it is kept
here unchanged only because every run record hashes the Python files in `src/`. No run in this
repository uses it; the FED-PUB row of the main table is read from
`external/fedgnn-amlworld-audit/e1/analysis/output/runs.csv`. `third_party/THIRD_PARTY_NOTICES.md`
lists the origin and license of every file that follows code written by others.
