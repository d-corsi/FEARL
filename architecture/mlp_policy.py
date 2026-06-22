"""MLP policy compatible with the custom PPO training loop."""

from __future__ import annotations

import torch
import torch.nn as nn


class MLP(nn.Module):
    """Simple MLP policy with SB3-like forward/evaluate_actions."""

    def __init__(
        self,
        observation_space=None,
        action_space=None,
        hidden_dim: int = 32,
        context_dim: int = 64,
        seed: int | None = None,
        features_extractor_kwargs: dict | None = None,
        **kwargs,
    ):
        super().__init__()
        if seed is not None:
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        del context_dim, features_extractor_kwargs, kwargs, seed

        if observation_space is None or action_space is None:
            raise ValueError("observation_space and action_space must be provided.")
        self.observation_space = observation_space
        self.action_space = action_space
        self.hidden_dim = hidden_dim
        if hasattr(observation_space, "spaces"):
            feature_dim = observation_space.spaces["state"].shape[0]
        else:
            feature_dim = observation_space["vector_observation_shape"][0]

        if hasattr(action_space, "n"):
            action_dim = action_space.n
        elif hasattr(action_space, "shape") and action_space.shape:
            action_dim = action_space.shape[0]
        else:
            action_dim = int(action_space)

        self.action_head = self._make_head(feature_dim, action_dim)
        self.value_head = self._make_head(feature_dim, 1)

    def forward(self, observations: dict, deterministic: bool = False):
        logits = self.action_head(observations["state"])
        dist = torch.distributions.Categorical(logits=logits)
        if deterministic:
            actions = torch.argmax(logits, dim=1)
        else:
            actions = dist.sample()
        log_prob = dist.log_prob(actions)
        values = self.value_head(observations["state"])
        return actions, values, log_prob

    def evaluate_actions(self, observations: dict, actions: torch.Tensor):
        logits = self.action_head(observations["state"])
        dist = torch.distributions.Categorical(logits=logits)
        actions = actions.to(logits.device)
        log_prob = dist.log_prob(actions)
        entropy = dist.entropy()
        values = self.value_head(observations["state"])
        return values, log_prob, entropy

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def _make_head(self, input_dim, output_dim):
        return nn.Sequential(
            nn.Linear(input_dim, self.hidden_dim),
            nn.Tanh(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.Tanh(),
            nn.Linear(self.hidden_dim, output_dim),
        )
