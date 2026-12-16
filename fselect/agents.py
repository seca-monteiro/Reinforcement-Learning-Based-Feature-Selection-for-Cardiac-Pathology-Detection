"""PPO, A2C and DQN with invalid-action masking."""

import numpy as np
import torch as th
import torch.nn.functional as F
from stable_baselines3 import A2C, DQN, PPO
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.dqn.policies import DQNPolicy

from .config import RL_PARAMS

INVALID_LOGIT = -1e8


class MaskedActorCriticPolicy(ActorCriticPolicy):
    """Mask selected features when sampling, computing gradients and predicting."""

    def _masked_distribution(self, obs, latent_pi):
        invalid = obs.bool()
        if self.action_space.n > invalid.shape[1]:
            # The stop action requires at least one selected feature.
            invalid = th.cat([invalid, ~invalid.any(dim=1, keepdim=True)], dim=1)
        logits = self.action_net(latent_pi).masked_fill(invalid, INVALID_LOGIT)
        return self.action_dist.proba_distribution(action_logits=logits)

    def _latents(self, obs):
        return self.mlp_extractor(self.extract_features(obs))

    def forward(self, obs, deterministic=False):
        latent_pi, latent_vf = self._latents(obs)
        distribution = self._masked_distribution(obs, latent_pi)
        actions = distribution.get_actions(deterministic=deterministic)
        return actions, self.value_net(latent_vf), distribution.log_prob(actions)

    def evaluate_actions(self, obs, actions):
        latent_pi, latent_vf = self._latents(obs)
        distribution = self._masked_distribution(obs, latent_pi)
        return self.value_net(latent_vf), distribution.log_prob(actions), distribution.entropy()

    def get_distribution(self, obs):
        latent_pi, _ = self._latents(obs)
        return self._masked_distribution(obs, latent_pi)


def mask_q_values(q_values, obs):
    """Set the value of selected features to -inf, unless none is left."""
    selected = obs.bool()
    any_valid = ~selected.all(dim=1, keepdim=True)
    return q_values.masked_fill(selected & any_valid, float("-inf"))


class MaskedDQNPolicy(DQNPolicy):
    def _predict(self, observation, deterministic=True):
        return mask_q_values(self.q_net(observation), observation).argmax(dim=1).reshape(-1)


class MaskedDQN(DQN):
    """DQN with masking in exploration and in the Bellman targets."""

    def _sample_action(self, learning_starts, action_noise=None, n_envs=1):
        rng = self.action_space.np_random
        if self.num_timesteps < learning_starts or rng.random() < self.exploration_rate:
            actions = np.array(
                [rng.choice(np.flatnonzero(obs == 0)) for obs in self._last_obs], dtype=np.int64
            )
        else:
            actions, _ = self.policy.predict(self._last_obs, deterministic=True)
        return actions, actions

    def train(self, gradient_steps, batch_size=100):
        # Same update as stable_baselines3.DQN, with masked next-state values.
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        losses = []
        for _ in range(gradient_steps):
            batch = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)
            with th.no_grad():
                next_q = mask_q_values(
                    self.q_net_target(batch.next_observations), batch.next_observations
                ).max(dim=1).values.reshape(-1, 1)
                target_q = batch.rewards + (1 - batch.dones) * self.gamma * next_q

            current_q = self.q_net(batch.observations).gather(1, batch.actions.long())
            loss = F.smooth_l1_loss(current_q, target_q)
            losses.append(loss.item())

            self.policy.optimizer.zero_grad()
            loss.backward()
            th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.policy.optimizer.step()

        self._n_updates += gradient_steps
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/loss", float(np.mean(losses)))


AGENTS = {
    "ppo": (PPO, MaskedActorCriticPolicy),
    "a2c": (A2C, MaskedActorCriticPolicy),
    "dqn": (MaskedDQN, MaskedDQNPolicy),
}


def train_agent(algorithm, env, seed, steps):
    model_class, policy = AGENTS[algorithm]
    model = model_class(policy, env, seed=seed, **RL_PARAMS[algorithm])
    return model.learn(steps)


def greedy_subset(model, env):
    """Mask of the features selected by the greedy policy."""
    obs, _ = env.reset()
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, done, _, _ = env.step(action)
    return obs
