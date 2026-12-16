"""Run one task of an experiment and store its results as JSON."""

import json
import time
from dataclasses import asdict

import numpy as np

from . import baselines
from .config import EXPERIMENTS, MURMUR, RL_PARAMS, TRAINING_STEPS
from .data import internal_folds, load_partition
from .evaluation import evaluate
from .quality import SubsetQuality


def _save(path, result):
    """Write to a temporary file first, so interrupted runs leave no partial results."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result), encoding="utf-8")
    temporary.replace(path)


def _describe(experiment_name, partition, data):
    return {
        "experiment": experiment_name,
        "config": asdict(EXPERIMENTS[experiment_name]),
        "partition": partition,
        "n_train": len(data.y_train),
        "n_test": len(data.y_test),
        "candidates": data.features,
        "test_ids": data.test_ids,
        "y_test": data.y_test.tolist(),
    }


def run_baselines(experiment_name, partition, path, steps=TRAINING_STEPS):
    """Evaluate the conventional methods and the references on one partition."""
    experiment = EXPERIMENTS[experiment_name]
    data = load_partition(experiment, partition)
    folds = internal_folds(data.X_raw, data.y_train, data.groups, 5)
    names, k = data.features, experiment.k
    rng = np.random.RandomState(partition)

    def quality():
        return SubsetQuality(data.X_raw, data.y_train, data.groups, experiment.reward)

    methods = {
        "all": lambda: names,
        "skb": lambda: baselines.select_k_best(data.X_train, data.y_train, k),
        "rf": lambda: baselines.random_forest(data.X_train, data.y_train, k),
        "l1": lambda: baselines.l1_logistic(data.X_train, data.y_train, k),
        "sfs": lambda: baselines.sequential_forward(names, quality(), k),
        # As many subsets as episodes in one RL run
        "random_search": lambda: baselines.random_search(names, quality(), k, steps // k, rng),
        "random_subset": lambda: baselines.random_subset(names, k, rng),
    }
    if MURMUR in names:
        methods["murmur"] = lambda: [MURMUR]

    results = {}
    for name, select in methods.items():
        start = time.perf_counter()
        features = select()
        seconds = time.perf_counter() - start
        results[name] = {
            "features": features,
            "seconds": seconds,
            "evaluation": evaluate(features, folds, data),
        }
    _save(path, {**_describe(experiment_name, partition, data), "methods": results})


def run_agent(experiment_name, partition, algorithm, seed, path, steps=TRAINING_STEPS):
    """Train one RL agent and evaluate the subset of its greedy policy."""
    import torch

    from .agents import greedy_subset, train_agent
    from .environment import FeatureSelectionEnv

    torch.set_num_threads(1)
    experiment = EXPERIMENTS[experiment_name]
    data = load_partition(experiment, partition)
    folds = internal_folds(data.X_raw, data.y_train, data.groups, 5)
    quality = SubsetQuality(data.X_raw, data.y_train, data.groups, experiment.reward)
    env = FeatureSelectionEnv(
        quality, experiment.k, experiment.can_stop, experiment.terminal_reward_only
    )

    start = time.perf_counter()
    model = train_agent(algorithm, env, seed, steps)
    seconds = time.perf_counter() - start
    n_fits = quality.n_fits

    # Mean subset quality per 1% of the training episodes
    curve = [float(np.mean(part)) for part in np.array_split(env.episode_scores, 100) if len(part)]
    mask = greedy_subset(model, env)
    features = [data.features[i] for i in np.flatnonzero(mask)]
    _save(path, {
        **_describe(experiment_name, partition, data),
        "algorithm": algorithm,
        "seed": seed,
        "steps": steps,
        "hyperparameters": RL_PARAMS[algorithm],
        "features": features,
        "seconds": seconds,
        "n_fits": n_fits,
        "internal_score": quality.cross_validated(mask),
        "training_curve": curve,
        "evaluation": evaluate(features, folds, data),
    })
