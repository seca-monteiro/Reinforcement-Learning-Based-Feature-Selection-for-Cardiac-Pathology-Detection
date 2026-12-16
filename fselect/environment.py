"""Feature selection as a finite-horizon Markov decision process."""

import gymnasium as gym
import numpy as np

SIZE_PENALTY = 0.001


class FeatureSelectionEnv(gym.Env):
    """Add one feature per step until k features are selected.

    The observation is the binary vector of selected features, which is also the
    mask of invalid actions. With `can_stop`, one extra action ends the episode
    early and the final reward includes a small penalty per feature.
    """

    def __init__(self, quality, k, can_stop=False, terminal_reward_only=False):
        super().__init__()
        self.quality = quality
        self.k = k
        self.can_stop = can_stop
        self.terminal_reward_only = terminal_reward_only
        self.n_features = quality.n_features
        self.action_space = gym.spaces.Discrete(self.n_features + int(can_stop))
        self.observation_space = gym.spaces.MultiBinary(self.n_features)
        self.episode_scores = []

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.selected = np.zeros(self.n_features, np.int8)
        # Score of a classifier without features
        self.previous_score = 0.0 if self.quality.metric == "f1" else 0.5
        return self.selected.copy(), {}

    def step(self, action):
        action = int(action)
        stop = action == self.n_features
        if not stop:
            if self.selected[action]:
                raise ValueError(f"feature {action} is already selected")
            self.selected[action] = 1

        done = stop or self.selected.sum() >= self.k
        if done:
            score = self.quality.cross_validated(self.selected)
            self.episode_scores.append(score)
            reward = score - (SIZE_PENALTY * self.selected.sum() if self.can_stop else 0.0)
        elif self.terminal_reward_only:
            reward = 0.0
        else:
            score = self.quality.holdout(self.selected)
            reward = score - self.previous_score
            self.previous_score = score
        return self.selected.copy(), float(reward), bool(done), False, {}
