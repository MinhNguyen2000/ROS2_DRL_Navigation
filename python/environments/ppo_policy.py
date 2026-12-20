"""P28: PPO policy whose deterministic action is the TD3 actor that policy_node builds.

The action mean is low + (tanh(Linear(latent)) + 1) / 2 * (high - low), which is exactly policy_node._run_policy applied
to TD3's mu = Linear, ReLU, Linear, ReLU, Linear, Tanh. Training samples a Gaussian around that mean (state-independent
std, SB3's default) and SB3 clips the sample to the action space. The rescale has no parameters, so the exported
weights are the two hidden layers and the output Linear only.
Kept in its own module so PPO.load finds the class in training, evaluation, probes and export.
"""
import math

import torch
from torch import nn
from stable_baselines3.common.policies import ActorCriticPolicy


class TanhRescale(nn.Module):
    def __init__(self, low, high):
        super().__init__()
        # non-persistent: not in the state_dict, rebuilt from the action space when the model is loaded
        self.register_buffer("low", torch.as_tensor(low, dtype=torch.float32), persistent=False)
        self.register_buffer("high", torch.as_tensor(high, dtype=torch.float32), persistent=False)

    def forward(self, x):
        return self.low + 0.5 * (torch.tanh(x) + 1.0) * (self.high - self.low)


class TanhMeanPolicy(ActorCriticPolicy):
    """std_min (optional): floor on the Gaussian std, in action units. The sampling std and the ratio in the PPO loss use
    max(std, std_min); the stored log_std gets no gradient below the floor, so TensorBoard's train/std (the raw parameter)
    can read lower than the std that is used. None (the default) is the unchanged P28 pilot behaviour."""

    def __init__(self, *args, std_min=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.log_std_min = None if std_min is None else math.log(std_min)

    def _get_action_dist_from_latent(self, latent_pi):
        mean_actions = self.action_net(latent_pi)
        log_std = self.log_std if self.log_std_min is None else torch.clamp(self.log_std, min=self.log_std_min)
        return self.action_dist.proba_distribution(mean_actions, log_std)

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        self.action_net = nn.Sequential(self.action_net, TanhRescale(self.action_space.low, self.action_space.high))
        # the optimizer was built over the old action_net's parameters; they are the same tensors, but rebuild it so
        # the parameter list is exactly the policy's
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)
