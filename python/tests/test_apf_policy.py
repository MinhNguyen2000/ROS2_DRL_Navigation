"""Checks for the APF port (python/apf_policy.py) and its evaluator (python/eval_apf.py). Run from the repo root:
    .venv/bin/python python/tests/test_apf_policy.py
1. the control law on hand-computed cases (attraction cap, turning sign, repulsion, antennae mask, no-hit returns),
2. the beam order: after the reversal, the nearest wall falls in apf_node's counter-clockwise group,
3. the env turns the robot counter-clockwise for a positive angular command,
4. the evaluator is deterministic (same records twice) and reaches every goal in an empty arena.
"""
import os, sys, unittest
import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PY_DIR = os.path.join(REPO, "python")
ENV_DIR = os.path.join(PY_DIR, "environments")
sys.path[:0] = [PY_DIR, ENV_DIR]
os.chdir(ENV_DIR)

import gymnasium as gym  # noqa: E402
import nav2d  # noqa: E402,F401
from apf_policy import DEFAULT_GAINS, APFPolicy, apf_command, apf_force  # noqa: E402
import eval_apf  # noqa: E402

FAR = np.full(18, 12.0, dtype=np.float32)


def make_env(n_obstacles=0, seed=0):
    np.random.seed(seed)
    env = gym.make("Nav2D-v0", max_episode_steps=3000, obstacle_options={"n_obstacles": n_obstacles},
                   **eval_apf.ENV_KWARGS)
    env.unwrapped._set_agent_bound(1.0)
    env.unwrapped._set_goal_bound(1.0)
    return env


class ControlLaw(unittest.TestCase):
    g = DEFAULT_GAINS

    def test_goal_ahead_saturates_forward(self):
        fx, fy = apf_force(5.0, 0.0, 0.0, FAR, self.g)
        self.assertAlmostEqual(fx, 10.0, places=4)     # min(k_att * 5, att_cap)
        self.assertAlmostEqual(fy, 0.0, places=6)
        self.assertEqual(apf_command(fx, fy, self.g), (0.5, 0.0))

    def test_attraction_below_cap(self):
        fx, _ = apf_force(0.5, 0.0, 0.0, FAR, self.g)
        self.assertAlmostEqual(fx, 5.0, places=4)      # k_att * 0.5 < att_cap

    def test_goal_left_turns_ccw(self):
        # goal at world +y, robot facing +x: goal is to the left, so w > 0 and v ~ 0
        v, w = apf_command(*apf_force(0.0, 2.0, 0.0, FAR, self.g), self.g)
        self.assertAlmostEqual(w, 1.0)
        self.assertLess(v, 1e-3)

    def test_world_to_robot_rotation(self):
        # robot facing +y, goal at world +y: straight ahead
        fx, fy = apf_force(0.0, 3.0, np.pi / 2, FAR, self.g)
        self.assertAlmostEqual(fx, 10.0, places=4)
        self.assertAlmostEqual(fy, 0.0, places=4)

    def test_repulsion_from_left_group(self):
        # obstacle in ccw group 4 (80-100 deg, centre 90 deg = left) at 0.5 m pushes to the right (fy < 0)
        lid = FAR.copy(); lid[4] = 0.5
        fx, fy = apf_force(5.0, 0.0, 0.0, lid, self.g)
        mag = 0.3 * (1 / 0.5 - 1 / 1.0) / 0.25
        self.assertAlmostEqual(fy, -mag, places=4)
        self.assertAlmostEqual(fx, 10.0, places=4)

    def test_antennae_and_no_hit_ignored(self):
        lid = FAR.copy(); lid[0] = 0.15; lid[9] = -1.0
        self.assertEqual(apf_force(5.0, 0.0, 0.0, lid, self.g), apf_force(5.0, 0.0, 0.0, FAR, self.g))

    def test_beyond_d_safe_ignored(self):
        lid = FAR.copy(); lid[2] = 1.0
        self.assertEqual(apf_force(5.0, 0.0, 0.0, lid, self.g), apf_force(5.0, 0.0, 0.0, FAR, self.g))


class BeamOrder(unittest.TestCase):
    def test_nearest_wall_in_ccw_group(self):
        env = make_env()
        u = env.unwrapped
        W = float(u.size)       # inner wall faces at +-size from the arena centre
        checked = 0
        for k in range(40):
            obs, _ = env.reset(seed=1000 + k)
            x, y, yaw = (float(a) for a in u.agent_pose)
            d = {0.0: W - x, np.pi: x + W, np.pi / 2: W - y, -np.pi / 2: y + W}
            ranked = sorted(d.items(), key=lambda kv: kv[1])
            if ranked[1][1] - ranked[0][1] < 0.5:      # skip near-corner poses where two walls compete
                continue
            ang = (ranked[0][0] - yaw) % (2 * np.pi)
            expected = int(ang // (2 * np.pi / 18))
            ccw = np.array(obs[u.obs_lidar_0_idx:])[::-1]
            got = int(np.argmin(ccw))
            self.assertIn(got, {expected, (expected - 1) % 18, (expected + 1) % 18},
                          f"pose ({x:.2f}, {y:.2f}, {np.degrees(yaw):.0f} deg)")
            self.assertAlmostEqual(float(ccw.min()), ranked[0][1], delta=0.05)
            checked += 1
        self.assertGreater(checked, 10)
        env.close()


class EnvTurnSign(unittest.TestCase):
    def test_positive_w_turns_ccw(self):
        env = make_env()
        env.reset(seed=3)
        yaw0 = float(env.unwrapped.agent_pose[2])
        env.step(np.array([0.0, 1.0], dtype=np.float32))
        dyaw = (float(env.unwrapped.agent_pose[2]) - yaw0 + np.pi) % (2 * np.pi) - np.pi
        self.assertAlmostEqual(dyaw, 1.0 * eval_apf.CONTROL_DT, delta=0.005)
        env.close()


class Evaluator(unittest.TestCase):
    def test_deterministic(self):
        kw = dict(obstacles=(10,), seeds=(11, 12), episodes_per_seed=3, workers=2)
        s1, r1 = eval_apf.evaluate({}, **kw)
        s2, r2 = eval_apf.evaluate({}, **kw)
        self.assertEqual(r1, r2)
        s3, r3 = eval_apf.evaluate({}, lidar_noise=0.02, noise_seed=5, **kw)
        s4, r4 = eval_apf.evaluate({}, lidar_noise=0.02, noise_seed=5, **kw)
        self.assertEqual(r3, r4)

    def test_empty_arena_all_success(self):
        s, _ = eval_apf.evaluate({}, obstacles=(0,), seeds=(21, 22), episodes_per_seed=5, workers=2)
        self.assertEqual(s["success"], 1.0)
        self.assertEqual(s["collision"], 0.0)

    def test_objective(self):
        self.assertAlmostEqual(eval_apf.objective(0.9, 0.01, 0.8), 0.908)
        self.assertAlmostEqual(eval_apf.objective(0.9, 0.02, 0.8), 0.908 - 2.0)
        # any feasible gain set ranks above any infeasible one
        self.assertGreater(eval_apf.objective(0.0, 0.0, 0.0), eval_apf.objective(1.0, 0.02, 1.0))

    def test_time_cap(self):
        cap = eval_apf.TIME_CAP
        self.assertAlmostEqual(eval_apf.objective(1.0, 0.0, 0.9, 1.05, cap), 1.009)
        self.assertAlmostEqual(eval_apf.objective(1.0, 0.0, 0.9, 1.06, cap), 1.009 - 2.0)
        self.assertAlmostEqual(eval_apf.objective(1.0, 0.0, 0.9, None, cap), 1.009 - 2.0)
        self.assertAlmostEqual(eval_apf.objective(1.0, 0.0, 0.9, 9.0), 1.009)     # no cap: original objective

    def test_time_ratio_paired(self):
        def r(ep, ok, t):
            return {"obstacles": 10, "seed": 11, "episode": ep, "success": ok, "time_s": t}
        ref = [r(0, True, 10.0), r(1, True, 10.0), r(2, False, 60.0), r(3, True, 10.0)]
        rec = [r(0, True, 12.0), r(1, True, 10.0), r(2, True, 5.0), r(3, False, 60.0)]
        self.assertAlmostEqual(eval_apf.time_ratio(rec, ref), 1.1)     # episodes 0 and 1 only
        self.assertEqual(eval_apf.time_ratio(ref, ref), 1.0)
        self.assertIsNone(eval_apf.time_ratio([r(0, False, 60.0)], ref))


if __name__ == "__main__":
    unittest.main(verbosity=2)
