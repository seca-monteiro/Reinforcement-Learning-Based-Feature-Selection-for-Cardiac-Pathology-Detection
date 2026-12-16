"""Tests with synthetic data; no clinical records are required."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fselect import baselines
from fselect.agents import AGENTS, greedy_subset, train_agent
from fselect.config import MUNICIPALITY
from fselect.data import internal_folds, preprocess
from fselect.environment import FeatureSelectionEnv
from fselect.quality import SubsetQuality
from fselect.statistics import corrected_interval, mean_roc_auc, selection_stability


def synthetic_data(n_patients=120, n_features=8):
    """Only the first feature is related to the outcome."""
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, n_patients)
    X = pd.DataFrame(
        rng.normal(size=(n_patients, n_features)), columns=[f"x{i}" for i in range(n_features)]
    )
    X["x0"] += 3 * y
    return X, y, np.arange(n_patients)


class PreprocessingTest(unittest.TestCase):
    def test_uses_training_statistics_only(self):
        train = pd.DataFrame({"a": [1.0, 2.0, np.nan, 3.0], MUNICIPALITY: ["B", "A", "A", "B"]})
        test = pd.DataFrame({"a": [np.nan, 100.0], MUNICIPALITY: ["A", "unseen"]})
        X_train, X_test = preprocess(train, test)
        self.assertAlmostEqual(X_test.loc[0, "a"], 0.0)  # training median and mean are both 2
        self.assertAlmostEqual(X_train[MUNICIPALITY].mean(), 0.0)
        self.assertAlmostEqual(X_test.loc[1, MUNICIPALITY], -3.0)  # code -1; mean 0.5, sd 0.5

    def test_folds_do_not_share_patients(self):
        X, y, _ = synthetic_data()
        X["patient"] = np.repeat(np.arange(60), 2)
        raw = X.copy()
        for X_fit, _, X_val, _ in internal_folds(raw, y, raw["patient"].to_numpy(), 3):
            spread = raw["patient"].nunique()
            self.assertEqual(X_fit["patient"].nunique() + X_val["patient"].nunique(), spread)


class SelectionTest(unittest.TestCase):
    def setUp(self):
        self.X, self.y, groups = synthetic_data()
        self.quality = SubsetQuality(self.X, self.y, groups, "balanced_accuracy")
        self.names = list(self.X.columns)

    def test_conventional_methods_find_informative_feature(self):
        rng = np.random.RandomState(0)
        subsets = [
            baselines.select_k_best(self.X, self.y, 3),
            baselines.random_forest(self.X, self.y, 3),
            baselines.l1_logistic(self.X, self.y, 3),
            baselines.sequential_forward(self.names, self.quality, 3),
            baselines.random_search(self.names, self.quality, 3, 50, rng),
        ]
        for subset in subsets:
            self.assertIn("x0", subset)

    def test_rewards_sum_to_documented_return(self):
        env = FeatureSelectionEnv(self.quality, k=3)
        env.reset()
        total = sum(env.step(action)[1] for action in (0, 1, 2))
        two, three = np.zeros((2, 8), np.int8)
        two[:2], three[:3] = 1, 1
        expected = self.quality.cross_validated(three) + self.quality.holdout(two) - 0.5
        self.assertAlmostEqual(total, expected)

    def test_environment_rejects_repeated_features(self):
        env = FeatureSelectionEnv(self.quality, k=3)
        env.reset()
        env.step(0)
        with self.assertRaises(ValueError):
            env.step(0)

    def test_agents_select_k_distinct_features(self):
        # The environment raises an error if masking fails during training.
        for algorithm in AGENTS:
            with self.subTest(algorithm):
                env = FeatureSelectionEnv(self.quality, k=3)
                model = train_agent(algorithm, env, seed=0, steps=300)
                self.assertEqual(greedy_subset(model, env).sum(), 3)

    def test_stop_action_requires_a_feature(self):
        env = FeatureSelectionEnv(self.quality, k=8, can_stop=True)
        model = train_agent("ppo", env, seed=0, steps=300)
        self.assertGreaterEqual(greedy_subset(model, env).sum(), 1)


class StatisticsTest(unittest.TestCase):
    def test_stability_of_identical_subsets(self):
        self.assertAlmostEqual(selection_stability([["a", "b"]] * 5, list("abcd")), 1.0)

    def test_interval_is_centred_on_the_mean(self):
        mean, low, high = corrected_interval([0.1, 0.2, 0.3], 0.25)
        self.assertAlmostEqual(mean, 0.2)
        self.assertAlmostEqual(high - mean, mean - low)

    def test_roc_auc_with_ties(self):
        y = np.array([0, 0, 1, 1])
        self.assertAlmostEqual(mean_roc_auc(y, np.array([[0.1, 0.5, 0.5, 0.9]])), 0.875)


if __name__ == "__main__":
    unittest.main()
