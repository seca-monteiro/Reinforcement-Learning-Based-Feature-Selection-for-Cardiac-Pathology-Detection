# Reinforcement learning-based feature selection for cardiac pathology detection

Code for the experiments in *Reinforcement Learning-Based Feature Selection for
Cardiac Pathology Detection: A Critical Evaluation on Screening Data*
(B. Monteiro, M. Nogueira and E. F. Gomes, HEALTHINF 2027).

PPO, A2C and DQN select a fixed number of features from tabular clinical
records. They are compared with conventional methods, sequential forward
selection, random search and references that require no selection.

## Setup

The experiments used Python 3.13 on Windows.

```
pip install -r requirements.txt
```

## Data

The clinical records are not included. [data/README.md](data/README.md)
describes the files expected by the code.

```
python scripts/build_dataset.py RECORDS.xlsx CC2.xlsx CC3.xlsx
```

## Running the experiments

```
python scripts/run_experiments.py --workers 9
python scripts/analyse_results.py
```

Each task writes one JSON file to `results/`. Finished tasks are skipped, so an
interrupted run can be resumed with the same command. The full set has 721 tasks
and took about 17 hours with nine processes on a desktop computer. For a quick
check, run a few experiments with less training and a separate output folder:

```
python scripts/run_experiments.py --experiments k10 --steps 4096 --results results_test
```

The result files contain patient identifiers and diagnoses and must not be
shared.

| Experiment | Description |
|---|---|
| `main` | Main comparison: ten partitions, three seeds |
| `fixed_partition` | One partition, 20 seeds |
| `without_murmur` | Murmur finding removed |
| `echocardiogram` | Echocardiogram result as the target |
| `reward_f1`, `reward_auc` | Alternative reward metrics |
| `reward_terminal` | No intermediate rewards |
| `k10`, `k20` | Other feature budgets |
| `can_stop` | The agent may stop before 15 features |
| `without_municipality` | Municipality of origin removed |
| `quality_all`, `quality_no_doubts` | Other quality filters for the training data |
| `with_pregnant` | Pregnant women included |

The first four use the three RL algorithms and the others use PPO only.

## Structure

| Path | Contents |
|---|---|
| `fselect/config.py` | Predictors, hyperparameters and experiments |
| `fselect/data.py` | Patient-level partitions and preprocessing |
| `fselect/quality.py` | Internal score of a subset |
| `fselect/environment.py` | Decision process and rewards |
| `fselect/agents.py` | RL algorithms with action masking |
| `fselect/baselines.py` | Conventional methods and random search |
| `fselect/evaluation.py` | Classifier tuning and test metrics |
| `fselect/statistics.py` | Confidence intervals and selection stability |
| `fselect/runner.py` | Execution of one task |
| `tests/` | Tests with synthetic data |

Run the tests with `python -m unittest discover tests`.
