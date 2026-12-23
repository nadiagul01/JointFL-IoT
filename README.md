# Joint Client Selection, Model Assignment, and Aggregation for Federated Learning in Resource-Constrained IoT

Code and saved run outputs of RAFL (Resource-Aware Federated Learning), for the paper above and the MS thesis
*Resource-Aware Federated Learning: Integrated Client Selection and Aggregation for Lightweight Models in IoT Environments*.
RAFL decides three things together in every round: which devices train, which model size each device trains, and
how the updates are aggregated. The experiments cover four datasets: CIFAR-10, CIFAR-100, Widar and UT-HAR (1064 runs).

<p align="center"><img src="docs/rafl_architecture.png" width="720" alt="RAFL architecture"></p>

## RAFL in brief

| Component | What it does | Flag (ablation) |
|---|---|---|
| Readiness gate | Selects only devices whose battery and network quality are above a minimum (20%, 0.35). If fewer than 10 devices pass, all devices stay eligible. | `--no-gate` |
| Participation floor | Keeps the 30% least-selected devices, then draws 10 clients from them at random. | `--window 0` |
| Energy-budgeted model assignment | Gives each client a nested sub-model so that the round energy stays within 80% of the energy at the size caps. The cap is one size smaller when the battery is below 50%. | `--budget 1.0` |
| Hybrid aggregation | Closes the round at the 80th-percentile finish time. Late updates join the next round with weight 1/1.3. | `--agg sync` / `--agg async` |
| Server momentum | Smooths the global update (β = 0.7). | `--server-momentum 0` |
| Cross-tier sharing (Widar only) | A medium or strong device trains a small model with probability 0.3. | `--share 0` |

## Setup

- **Clients:** 100 simulated devices (40 weak, 30 medium, 30 strong), 10 per round, 1000 rounds.
- **Data split:** Dirichlet non-IID split with α = 0.3 and α = 0.6.
- **Local training:** 5 epochs, batch size 50, SGD with learning rate 0.01.
- **Device failures:** with `--dropout`, battery- and network-driven failures are added. The device trajectories are identical for every method.
- **Seeds:** 42, 43 and 44.
- **Models:** LiteNet-S (`--width 1`) and LiteNet-L (`--width 2`). Each has seven nested sub-models, S3 to L1.

| Model | Parameters, CIFAR-10 | Parameters, CIFAR-100 |
|---|---|---|
| LiteNet-S | 0.584M | 0.596M |
| LiteNet-L | 2.330M | 2.353M |

**Datasets:** CIFAR-10, CIFAR-100, Widar (Wi-Fi gesture recognition, 9 classes, FedAIoT preprocessing and user split) and UT-HAR (Wi-Fi CSI activity recognition, 7 classes, SenseFi split).

**Baselines:**

| Method | Client selection | Model per client | Aggregation |
|---|---|---|---|
| `fedavg` | random | largest model (L1) for every client | sample-weighted |
| `heterofl` | random | the client's largest model | per parameter |
| `decoupled` | random | the client's largest model, one model per tier | per tier |
| `scalefl` | random | width and depth scaling, early exits, self-distillation | per parameter |
| `fedcs` | fastest k from a random pool of 2k | the client's largest model | per parameter |
| `adaptivefl` | RL tables, random model dispatch, local pruning | min(sent, client maximum) | per parameter |

## Repository layout

| Path | Content |
|---|---|
| `run.py`, `fl/` | Training loop and implementation of all methods (data, device simulation, models, methods, aggregation, local training) |
| `test.py` | Fast checks on CPU with synthetic data for CIFAR, Widar and UT-HAR shapes |
| `run_experiments.sh` | Queue for the 728 CIFAR runs (`main`, `aggregation`, `ablation`, `hybrid-tier`, `cv`) |
| `run_iot_experiments.sh` | Queue for the 336 Widar and UT-HAR runs |
| `prepare_widar.py`, `prepare_uthar.py` | Download/check of the two IoT datasets |
| `make_tables.py` | All results tables from `results/` (tables `00`–`10`) |
| `make_iot_tables.py` | IoT tables against all baselines and IoT convergence (tables `11`–`13`) |
| `results.zip` | Saved outputs of all 1064 runs: `config.json`, `summary.json`, `history.json` (and `f1.json`) per run. Unzip it first: `unzip results.zip` |
| `tables/` | Output of the two table scripts, plus `all_runs.csv` (one row per run, all metrics) |
| `docs/` | Architecture figure |

Datasets and model checkpoints are not included. `torchvision` downloads CIFAR-10 and CIFAR-100 on the first run; Widar and UT-HAR are prepared with the two `prepare_*.py` scripts.

## Runs

| Study | Runs | Table |
|---|---|---|
| Main comparison, CIFAR-10 and CIFAR-100 | 336 | `01`–`04`, `08` |
| Aggregation (RAFL with synchronous and simplified asynchronous aggregation) | 96 | `07` |
| Ablation | 108 | `06` |
| Five-fold cross-validation, CIFAR-10 | 140 | `05` |
| Hybrid aggregation with one deadline per device tier | 48 | `07` |
| Widar: 7 methods × 2 models × 2 α × with/without dropout × 3 seeds | 168 | `09`, `11`, `13` |
| UT-HAR: same grid | 168 | `10`, `12`, `13` |
| **Total** | **1064** | `00` |

## Installation and tests

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python3 test.py        # CPU only, synthetic data; prints ALL TESTS PASSED
```

## Reproduce the tables (no training)

```bash
unzip results.zip                    # creates results/
python3 make_tables.py --results results --out tables
python3 make_iot_tables.py --results results --out tables
```

## Run the experiments

```bash
bash run_experiments.sh all 6            # 728 CIFAR runs, 6 in parallel on one GPU
python3 prepare_widar.py                 # once (needs gdown)
python3 prepare_uthar.py                 # once, after downloading UT-HAR (see the script)
bash run_iot_experiments.sh all 6        # 336 IoT runs
DRYRUN=1 bash run_iot_experiments.sh all # print the commands only
```

The commands of both queue scripts give exactly the configurations stored in `results/`.
