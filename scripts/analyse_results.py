"""Print the tables, intervals and stability estimates used in the paper."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fselect.config import ALL_RL, EXPERIMENTS, MUNICIPALITY, MURMUR, RESULTS
from fselect.statistics import bootstrap_roc_auc, corrected_interval, selection_stability

METRICS = ["roc_auc", "balanced_accuracy", "sensitivity", "specificity", "f1"]
CLASSIFIERS = ["tree", "logistic", "svm"]
ORDER = ["murmur", "all", "random_subset", "skb", "rf", "l1", "sfs", "random_search", *ALL_RL]
REFERENCES = ["murmur", "all", "skb", "l1", "sfs", "random_search"]


def load(results, name):
    """One row per method, partition, seed and classifier, plus the raw files."""
    files = [json.loads(path.read_text(encoding="utf-8"))
             for path in sorted((results / name).glob("*.json"))]
    rows = []
    for run in files:
        if "algorithm" in run:
            methods, seed = {run["algorithm"]: run}, run["seed"]
        else:
            methods, seed = run["methods"], 0
        for method, output in methods.items():
            for classifier, values in output["evaluation"].items():
                rows.append({
                    "method": method, "partition": run["partition"], "seed": seed,
                    "classifier": classifier, "features": output["features"],
                    "seconds": output["seconds"], "scores": values["scores"],
                    "predictions": values["predictions"],
                    **{metric: values[metric] for metric in METRICS},
                })
    return pd.DataFrame(rows), files


def by_partition(runs, classifier, metric):
    """Average the seeds of each partition: rows are partitions, columns methods."""
    selected = runs[runs.classifier == classifier]
    return selected.groupby(["partition", "method"])[metric].mean().unstack()


def format_interval(values):
    return "{:+.3f} [{:+.3f}, {:+.3f}]".format(*values)


def report_experiment(name, runs, files):
    ratio = files[0]["n_test"] / files[0]["n_train"]
    methods = [method for method in ORDER if method in set(runs.method)]

    for classifier in CLASSIFIERS:
        table = pd.DataFrame({
            metric: by_partition(runs, classifier, metric).agg(["mean", "std"]).T.apply(
                lambda row: f"{row['mean']:.3f} +/- {row['std']:.3f}", axis=1)
            for metric in METRICS
        })
        print(f"\n{name}: {classifier}\n{table.loc[methods].to_string()}")

    print(f"\n{name}: paired differences with the decision tree (95% interval)")
    for metric in ("roc_auc", "balanced_accuracy"):
        values = by_partition(runs, "tree", metric)
        pairs = [(algorithm, reference) for algorithm in ALL_RL for reference in REFERENCES]
        pairs += [(method, "murmur") for method in REFERENCES if method != "murmur"]
        for method, reference in pairs:
            if reference in values:
                interval = corrected_interval(values[method] - values[reference], ratio)
                print(f"  {metric:18s} {method:13s} - {reference:13s} {format_interval(interval)}")

    report_stability(name, runs, files[0]["candidates"])


def report_stability(name, runs, candidates):
    print(f"\n{name}: stability, selection frequency and search time")
    tree = runs[runs.classifier == "tree"]
    for method in ORDER:
        group = tree[tree.method == method]
        if group.empty or method in ("murmur", "all"):
            continue
        across = np.mean([selection_stability(g.features, candidates)
                          for _, g in group.groupby("seed")])
        text = f"  {method:14s} across partitions {across:.2f}"
        if method in ALL_RL:
            between = np.mean([selection_stability(g.features, candidates)
                               for _, g in group.groupby("partition")])
            text += f", between seeds {between:.2f}"
        for feature in (MURMUR, MUNICIPALITY):
            if feature in candidates:
                share = np.mean([feature in subset for subset in group.features])
                text += f", {feature} {share:.0%}"
        print(f"{text}, {group.seconds.mean():.0f} s")


def report_murmur_dependence(name, runs):
    """Agreement with the murmur finding and random subsets with and without it."""
    tree = runs[runs.classifier == "tree"]
    if "murmur" not in set(tree.method):
        return
    print(f"\n{name}: dependence on the murmur finding (decision tree)")
    murmur = tree[tree.method == "murmur"].set_index("partition").predictions
    for algorithm in ALL_RL:
        agreement = [np.mean(np.equal(run.predictions, murmur[run.partition]))
                     for run in tree[tree.method == algorithm].itertuples()]
        print(f"  {algorithm}: same prediction as the murmur alone for {np.mean(agreement):.1%}")
    subsets = tree[tree.method == "random_subset"]
    included = subsets.features.map(lambda features: MURMUR in features)
    for label, group in (("with", subsets[included]), ("without", subsets[~included])):
        print(f"  {len(group)} random subsets {label} the murmur: AUC {group.roc_auc.mean():.3f}")


def report_training(name, files):
    print(f"\n{name}: mean subset quality at the start and end of training")
    for algorithm in ALL_RL:
        curves = [run["training_curve"] for run in files if run.get("algorithm") == algorithm]
        if curves:
            first = np.mean([curve[0] for curve in curves])
            last = np.mean([curve[-1] for curve in curves])
            print(f"  {algorithm} {first:.2f} -> {last:.2f}")


def report_sensitivity(results, main_runs, ratio):
    """PPO variants compared with the main configuration on the same partitions."""
    print("\nSensitivity analyses: PPO, difference in ROC-AUC from the main configuration")
    variants = [name for name in EXPERIMENTS
                if name not in ("main", "fixed_partition", "without_murmur", "echocardiogram")]
    main_ppo = main_runs[main_runs.method == "ppo"]
    for name in variants:
        if not (results / name).exists():
            continue
        runs, _ = load(results, name)
        ppo = runs[runs.method == "ppo"]
        reference = main_ppo[main_ppo.seed.isin(ppo.seed.unique())]
        size = ppo.features.map(len).mean()
        for classifier in CLASSIFIERS:
            auc, accuracy = (by_partition(ppo, classifier, metric)["ppo"]
                             for metric in ("roc_auc", "balanced_accuracy"))
            text = f"  {name:21s} {classifier:9s} AUC {auc.mean():.3f}, BA {accuracy.mean():.3f}"
            if name != "with_pregnant":  # different patients, so no paired comparison
                difference = auc - by_partition(reference, classifier, "roc_auc")["ppo"]
                text += f", {format_interval(corrected_interval(difference, ratio))}"
            print(f"{text}, {size:.1f} features")


def report_fixed_partition(runs, files):
    """Variability between seeds and patient bootstrap on a single partition."""
    print("\nfixed_partition: ROC-AUC of the decision tree over seeds")
    tree = runs[runs.classifier == "tree"]
    for algorithm in ALL_RL:
        values = tree[tree.method == algorithm].roc_auc
        print(f"  {algorithm} {values.min():.3f} to {values.max():.3f}")

    scores = {method: np.array(tree[tree.method == method].scores.tolist())
              for method in ("murmur", "l1", *ALL_RL)}
    samples = bootstrap_roc_auc(np.array(files[0]["y_test"]), scores)
    for algorithm in ALL_RL:
        for reference in ("murmur", "l1"):
            difference = samples[algorithm] - samples[reference]
            interval = (difference.mean(), *np.percentile(difference, [2.5, 97.5]))
            print(f"  {algorithm} - {reference:7s} {format_interval(interval)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    args = parser.parse_args()

    for name in ("main", "without_murmur", "echocardiogram"):
        if (args.results / name).exists():
            runs, files = load(args.results, name)
            report_experiment(name, runs, files)
            report_murmur_dependence(name, runs)
            report_training(name, files)
            if name == "main":
                report_sensitivity(args.results, runs, files[0]["n_test"] / files[0]["n_train"])
    if (args.results / "fixed_partition").exists():
        report_fixed_partition(*load(args.results, "fixed_partition"))


if __name__ == "__main__":
    main()
