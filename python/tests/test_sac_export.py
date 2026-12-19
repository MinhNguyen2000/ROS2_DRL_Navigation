"""P27: the exported SAC actor, loaded into the TD3 Actor that policy_node builds and rescaled as policy_node does, gives
SAC.predict(deterministic=True).
Run from the repo root with the repo .venv (no MuJoCo, no checkpoint needed):
    .venv/bin/python python/tests/test_sac_export.py
"""
import os, sys, unittest

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.td3.policies import Actor

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from export_policy import sac_to_td3_actor  # noqa: E402


class Dummy(gym.Env):
    observation_space = gym.spaces.Box(-np.inf, np.inf, (27,), np.float32)
    action_space = gym.spaces.Box(np.array([0.0, -1.0], np.float32), np.array([1.0, 1.0], np.float32))   # as Nav2D: v in [0, 1], w in [-1, 1]

    def reset(self, **kw):
        return np.zeros(27, np.float32), {}

    def step(self, a):
        return np.zeros(27, np.float32), 0.0, False, False, {}


class SacExport(unittest.TestCase):
    def test_mapped_actor_equals_sac_deterministic_action(self):
        torch.manual_seed(0)
        model = SAC("MlpPolicy", Dummy(), device="cpu", seed=0,
                    policy_kwargs=dict(net_arch=dict(pi=[512, 256], qf=[512, 256]), activation_fn=torch.nn.ReLU))
        # as in policy_node.py: the TD3 Actor, strict load of the mapped weights (a missing or extra key raises)
        actor = Actor(observation_space=Dummy.observation_space, action_space=Dummy.action_space, net_arch=[512, 256],
                      features_extractor=torch.nn.Identity(), features_dim=27, activation_fn=torch.nn.ReLU,
                      normalize_images=False)
        actor.load_state_dict(sac_to_td3_actor(model.policy.actor.state_dict()))
        actor.eval()
        obs = torch.randn(64, 27) * 3.0
        with torch.no_grad():
            tanh_out = actor(obs).numpy()
        low, high = Dummy.action_space.low, Dummy.action_space.high
        got = low + 0.5 * (tanh_out + 1.0) * (high - low)        # policy_node._run_policy
        expected, _ = model.predict(obs.numpy(), deterministic=True)
        self.assertTrue(np.allclose(got, expected, atol=1e-6), float(np.abs(got - expected).max()))
        self.assertGreater(float(expected.std()), 0.0)      # not a constant output

    def test_other_architecture_is_refused(self):
        model = SAC("MlpPolicy", Dummy(), device="cpu", policy_kwargs=dict(net_arch=dict(pi=[64], qf=[64])))
        with self.assertRaises(AssertionError):
            sac_to_td3_actor(model.policy.actor.state_dict())


if __name__ == "__main__":
    unittest.main()
