"""P28: the exported PPO actor, loaded into the TD3 Actor that policy_node builds and rescaled as policy_node does, gives
PPO.predict(deterministic=True), also after a save and load and after a few training updates.
Run from the repo root with the repo .venv (no MuJoCo, no checkpoint needed):
    .venv/bin/python python/tests/test_ppo_export.py
"""
import os, sys, tempfile, unittest

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.td3.policies import Actor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from export_policy import ppo_to_td3_actor  # noqa: E402  (also puts environments/ on the path)
from ppo_policy import TanhMeanPolicy  # noqa: E402


class Dummy(gym.Env):
    observation_space = gym.spaces.Box(-np.inf, np.inf, (27,), np.float32)

    def __init__(self, low=(0.0, -1.0)):        # as Nav2D direct: v in [0, 1], w in [-1, 1]; delta: [-1, 1] both
        self.action_space = gym.spaces.Box(np.array(low, np.float32), np.array([1.0, 1.0], np.float32))

    def reset(self, **kw):
        return self.observation_space.sample(), {}

    def step(self, a):
        return self.observation_space.sample(), float(a[0]), False, False, {}


def make(env):
    return PPO(TanhMeanPolicy, env, device="cpu", seed=0, n_steps=64, batch_size=32, n_epochs=2,
               policy_kwargs=dict(net_arch=dict(pi=[512, 256], vf=[512, 256]), activation_fn=torch.nn.ReLU))


def node_action(model, obs):
    """policy_node: the TD3 Actor, strict load of the mapped weights (a missing or extra key raises), then the rescale"""
    space = model.action_space
    actor = Actor(observation_space=model.observation_space, action_space=space, net_arch=[512, 256],
                  features_extractor=torch.nn.Identity(), features_dim=27, activation_fn=torch.nn.ReLU,
                  normalize_images=False)
    actor.load_state_dict(ppo_to_td3_actor(model.policy.state_dict()))
    actor.eval()
    with torch.no_grad():
        tanh_out = actor(torch.as_tensor(obs)).numpy()
    return space.low + 0.5 * (tanh_out + 1.0) * (space.high - space.low)        # policy_node._run_policy


class PpoExport(unittest.TestCase):
    def check(self, model):
        obs = (np.random.default_rng(1).standard_normal((64, 27)) * 3.0).astype(np.float32)
        expected, _ = model.predict(obs, deterministic=True)
        got = node_action(model, obs)
        self.assertTrue(np.allclose(got, expected, atol=1e-6), float(np.abs(got - expected).max()))
        self.assertGreater(float(expected.std()), 0.0)      # not a constant output

    def test_direct_and_delta_bounds(self):
        for low in ((0.0, -1.0), (-1.0, -1.0)):
            with self.subTest(low=low):
                self.check(make(Dummy(low)))

    def test_after_training_and_reload(self):
        torch.manual_seed(0)
        model = make(Dummy())
        model.learn(128)
        self.check(model)
        with tempfile.TemporaryDirectory() as d:
            model.save(os.path.join(d, "m"))
            loaded = PPO.load(os.path.join(d, "m"), device="cpu")
        self.check(loaded)
        self.assertTrue(torch.equal(loaded.policy.action_net[1].low, torch.tensor([0.0, -1.0])))

    def test_std_floor_and_options(self):
        """std_min floors the std that is sampled and used in the loss, survives save and load, and leaves the exported
        mean untouched; target_kl is passed through"""
        torch.manual_seed(0)
        model = PPO(TanhMeanPolicy, Dummy(), device="cpu", seed=0, n_steps=64, batch_size=32, n_epochs=2, target_kl=0.03,
                    policy_kwargs=dict(net_arch=dict(pi=[512, 256], vf=[512, 256]), activation_fn=torch.nn.ReLU, std_min=0.1))
        with torch.no_grad():
            model.policy.log_std.fill_(-5.0)                 # raw parameter far below the floor
        obs = torch.zeros(3, 27)
        std = model.policy.get_distribution(obs).distribution.stddev
        self.assertTrue(torch.allclose(std, torch.full_like(std, 0.1)))
        model.learn(128)
        self.check(model)
        with tempfile.TemporaryDirectory() as d:
            model.save(os.path.join(d, "m"))
            loaded = PPO.load(os.path.join(d, "m"), device="cpu")
        self.assertEqual(loaded.target_kl, 0.03)
        std = loaded.policy.get_distribution(obs).distribution.stddev
        self.assertTrue(torch.all(std >= 0.1 - 1e-6))
        self.check(loaded)

    def test_default_has_no_floor(self):
        model = make(Dummy())
        self.assertIsNone(model.policy.log_std_min)
        with torch.no_grad():
            model.policy.log_std.fill_(-5.0)
        std = model.policy.get_distribution(torch.zeros(1, 27)).distribution.stddev
        self.assertLess(float(std.max()), 0.01)

    def test_other_architecture_is_refused(self):
        model = PPO(TanhMeanPolicy, Dummy(), device="cpu", policy_kwargs=dict(net_arch=dict(pi=[64], vf=[64])))
        with self.assertRaises(AssertionError):
            ppo_to_td3_actor(model.policy.state_dict())


if __name__ == "__main__":
    unittest.main()
