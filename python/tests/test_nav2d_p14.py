"""Checks for the P14 options of Nav2D. Run from the repo root with the repo .venv:
    .venv/bin/python python/tests/test_nav2d_p14.py
1. the defaults reproduce the paper's training environment (compared step by step with the code of the tag
   paper-seeds-00377-00405-snapshot, read from git),
2. held-command physics at a 0.1 s decision period (speed, turn rate, arc),
3. properties of the potential-based reward (telescoping, no gain from oscillating, obstacle cost shape).
"""
import importlib.util, os, subprocess, sys, tempfile, unittest
import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ENV_DIR = os.path.join(REPO, "python", "environments")
sys.path.insert(0, ENV_DIR)
os.chdir(ENV_DIR)

import nav2d  # noqa: E402

SNAPSHOT_TAG = "paper-seeds-00377-00405-snapshot"
LEGACY_REWARD = {"rew_dist_scale": 0.0, "rew_dist_approach_scale": 200.0, "rew_head_scale": 0.0,
                 "rew_head_approach_scale": 200.0, "rew_obs_align_scale": 0.5, "rew_obs_dist_scale": 0.0,
                 "rew_time": -0.5, "rew_act_diff": -0.5, "rew_goal_scale": 3000.0, "rew_obst_scale": -250.0}


def load_snapshot_module():
    src = subprocess.run(["git", "-C", REPO, "show", f"{SNAPSHOT_TAG}:python/environments/nav2d.py"],
                         capture_output=True, text=True, check=True).stdout
    tmp = tempfile.mkdtemp()
    path = os.path.join(tmp, "nav2d_snapshot.py")
    with open(path, "w") as f:
        f.write(src)
    for name in os.listdir(ENV_DIR):        # the module reads environment_params.json and the mesh next to itself
        if name.endswith((".json", ".stl", ".STL")):
            os.symlink(os.path.join(ENV_DIR, name), os.path.join(tmp, name))
    spec = importlib.util.spec_from_file_location("nav2d_snapshot", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make(cls=None, n_obstacles=0, seed=0, **kw):
    np.random.seed(seed)    # MakeEnv draws obstacle shapes and sizes from the global generator
    cls = cls or nav2d.Nav2D
    return cls(render_mode=None, obstacle_options={"n_obstacles": n_obstacles},
               randomization_options={"randomization_freq": 1}, **kw)


def place(env, x=0.0, y=0.0, yaw=0.0, goal=(3.0, 0.0)):
    """put the agent and goal at known world positions (qpos is relative to the compiled-in positions)"""
    env.reset(seed=0)
    qpos = env.data.qpos.copy()
    qvel = np.zeros_like(env.data.qvel)
    qpos[0:2] = np.array([x, y]) - env._agent_loc
    qpos[2] = yaw
    qpos[3:5] = np.array(goal) - env._task_loc
    env.set_state(qpos, qvel)
    env.action_last = np.zeros(2, dtype=np.float32)
    env.cmd_applied = env.action_last
    ob = env._get_obs()
    # refresh the per-episode histories that reset_model() computed for the random start
    env.d_goal_last = ob[env.obs_dgoal_idx]
    env.prev_abs_diff = abs(np.arctan2(ob[env.obs_s_psi_idx], ob[env.obs_c_psi_idx]))
    env.min_dist_last = float(np.min(ob[env.obs_lidar_0_idx:]))
    env.phi_last = env._potential(env.d_goal_last, env.prev_abs_diff)
    return env


class LegacyEquivalence(unittest.TestCase):
    def test_defaults_match_snapshot(self):
        snap = load_snapshot_module()
        for action_mode in ("direct", "delta"):
            kw = dict(reward_scale_options=LEGACY_REWARD, action_mode=action_mode,
                      delta_bound_options={"delta_linear": 0.05, "delta_angular": 0.05})
            a = make(snap.Nav2D, n_obstacles=10, seed=3, **kw)
            b = make(nav2d.Nav2D, n_obstacles=10, seed=3, **kw)
            oa, _ = a.reset(seed=11)
            ob, _ = b.reset(seed=11)
            np.testing.assert_array_equal(oa, ob)
            rng = np.random.default_rng(5)
            for t in range(400):
                lo, hi = a.action_space.low, a.action_space.high
                act = rng.uniform(lo, hi).astype(np.float32)
                ra = a.step(act)
                rb = b.step(act)
                np.testing.assert_array_equal(ra[0], rb[0], err_msg=f"obs differs at step {t} ({action_mode})")
                self.assertEqual(ra[1], rb[1], f"reward differs at step {t} ({action_mode})")
                self.assertEqual(ra[2], rb[2])
                if ra[2]:
                    oa, _ = a.reset(); ob, _ = b.reset()
                    np.testing.assert_array_equal(oa, ob)

    def test_bad_reward_mode(self):
        with self.assertRaises(ValueError):
            make(reward_mode="nope")


class HeldCommandPhysics(unittest.TestCase):
    KW = dict(control_dt=0.1, sim_dt=0.01, linear_scale=0.5, angular_scale=1.0)

    def test_timing(self):
        env = make(**self.KW)
        self.assertAlmostEqual(env.dt, 0.1, places=9)
        self.assertEqual(env.frame_skip, 10)

    def test_straight_speed(self):
        env = place(make(**self.KW), yaw=0.0)
        for _ in range(10):
            env.step(np.array([1.0, 0.0], dtype=np.float32))
        x, y = env.data.xpos[env.agent_id][:2]
        self.assertAlmostEqual(float(x), 0.5, delta=0.01)      # 0.5 m/s for 1 s
        self.assertAlmostEqual(float(y), 0.0, delta=0.01)

    def test_turn_rate(self):
        env = place(make(**self.KW), yaw=0.0)
        for _ in range(10):
            env.step(np.array([0.0, 1.0], dtype=np.float32))
        self.assertAlmostEqual(float(env.data.qpos[2]), 1.0, delta=0.02)    # 1 rad/s for 1 s, counter-clockwise

    def test_arc(self):
        env = place(make(**self.KW), yaw=0.0)
        for _ in range(10):
            env.step(np.array([1.0, 1.0], dtype=np.float32))
        x, y = env.data.xpos[env.agent_id][:2]
        # radius v/w = 0.5 m, turned 1 rad: x = R sin(1), y = R (1 - cos(1))
        self.assertAlmostEqual(float(x), 0.5 * np.sin(1.0), delta=0.01)
        self.assertAlmostEqual(float(y), 0.5 * (1 - np.cos(1.0)), delta=0.01)

    def test_heading_rotates_velocity(self):
        env = place(make(**self.KW), yaw=np.pi / 2)
        for _ in range(10):
            env.step(np.array([1.0, 0.0], dtype=np.float32))
        x, y = env.data.xpos[env.agent_id][:2]
        self.assertAlmostEqual(float(x), 0.0, delta=0.01)
        self.assertAlmostEqual(float(y), 0.5, delta=0.01)

    def test_delta_ramp(self):
        """delta mode at 0.1 s: the command moves by the bound per decision, clips at the limits, and with
        obs_current_command the observation's previous action is the command just applied (as in policy_node)"""
        b = 0.1
        env = place(make(action_mode="delta", delta_bound_options={"delta_linear": b, "delta_angular": b},
                         obs_current_command=True, **self.KW))
        np.testing.assert_allclose(env.action_space.high, [b, b])
        for k in range(1, 16):
            ob, *_ = env.step(np.array([b, -b], dtype=np.float32))
            expected = [min(k * b, 1.0), max(-k * b, -1.0)]
            np.testing.assert_allclose(env.action_last, expected, atol=1e-6)
            np.testing.assert_allclose(ob[[env.obs_v_lin_idx, env.obs_v_ang_idx]], expected, atol=1e-6)

    def test_delta_asymmetric(self):
        """asymmetric delta (delta_down > 0): the action is a fraction in [-1, 1]; the command speeds up by at most
        0.1 and slows down by at most 0.2 per decision, and a turn reversal stops at zero for one decision"""
        env = place(make(action_mode="delta", obs_current_command=True,
                         delta_bound_options={"delta_linear": 0.1, "delta_angular": 0.1, "delta_down": 0.2}, **self.KW))
        np.testing.assert_allclose([env.action_space.low, env.action_space.high], [[-1, -1], [1, 1]])
        steps = [([1, 1], [0.1, 0.1]), ([1, 1], [0.2, 0.2]), ([0.5, 1], [0.25, 0.3]),   # speed up at 0.1 x fraction
                 ([-1, -1], [0.05, 0.1]),           # slow down by 0.2, linear held at 0 by its lower limit
                 ([-1, -1], [0.0, 0.0]),            # turn rate 0.1 - 0.2 would cross zero: stops at 0
                 ([-1, -1], [0.0, -0.1]),           # from zero: speeds up the other way at 0.1
                 ([-0.5, 1], [0.0, 0.0])]           # toward zero at 0.2 x 1 from -0.1: stops at 0
        for action, expected in steps:
            ob, *_ = env.step(np.array(action, dtype=np.float32))
            np.testing.assert_allclose(env.action_last, expected, atol=1e-6)
            np.testing.assert_allclose(ob[[env.obs_v_lin_idx, env.obs_v_ang_idx]], expected, atol=1e-6)

    def test_default_keeps_one_decision_lag(self):
        """without obs_current_command the observation shows the command of the decision before (the paper's env)"""
        env = place(make(**self.KW))
        ob, *_ = env.step(np.array([0.7, -0.3], dtype=np.float32))
        np.testing.assert_allclose(ob[[env.obs_v_lin_idx, env.obs_v_ang_idx]], [0.0, 0.0], atol=1e-6)
        ob, *_ = env.step(np.array([0.2, 0.4], dtype=np.float32))
        np.testing.assert_allclose(ob[[env.obs_v_lin_idx, env.obs_v_ang_idx]], [0.7, -0.3], atol=1e-6)


def shaped_env(gamma=0.99, **ro):
    reward = {"rew_goal_scale": 0.0, "rew_obst_scale": 0.0, "rew_time": 0.0, "rew_act_diff": 0.0,
              "rew_pot_dist": 1.0, "rew_pot_head": 0.5, "rew_safety_scale": 0.0, "safety_influence": 1.0}
    reward.update(ro)
    return make(control_dt=0.1, sim_dt=0.01, linear_scale=0.5, angular_scale=1.0, reward_mode="shaped",
                shaping_gamma=gamma, reward_scale_options=reward)


class ShapedReward(unittest.TestCase):
    def test_telescoping(self):
        env = place(shaped_env(0.99), x=-2.0, y=0.5, yaw=2.0, goal=(2.0, -1.0))
        env.phi_last = env._potential(env.d_goal_last, env.prev_abs_diff)
        phi0 = env.phi_last
        rng = np.random.default_rng(1)
        total, T = 0.0, 40
        for t in range(T):
            _, r, term, _, _ = env.step(np.array([rng.uniform(0, 1), rng.uniform(-1, 1)], dtype=np.float32))
            self.assertFalse(term)
            total += 0.99 ** t * r
        self.assertAlmostEqual(total, 0.99 ** T * env.phi_last - phi0, places=5)

    def test_oscillation_earns_nothing(self):
        env = place(shaped_env(1.0), yaw=2.0, goal=(2.0, 1.0))
        env.phi_last = env._potential(env.d_goal_last, env.prev_abs_diff)
        total = 0.0
        for w in (+1.0, -1.0) * 10:
            total += env.step(np.array([0.0, w], dtype=np.float32))[1]
        self.assertAlmostEqual(total, 0.0, places=5)     # back at the same pose, nothing gained

    def test_standing_still_has_no_stationary_bonus(self):
        # with a shaping discount below 1 a robot that does nothing earns (1 - gamma) * k * d per step
        for gamma, expect_bonus in ((0.99, True), (1.0, False)):
            env = place(shaped_env(gamma, rew_time=-0.01), x=-2.0, y=0.0, yaw=0.0, goal=(2.0, 0.0))
            _, r, _, _, _ = env.step(np.array([0.0, 0.0], dtype=np.float32))
            time_cost = -0.02                                  # stalled: the time cost is doubled
            if expect_bonus:
                self.assertAlmostEqual(r, time_cost + (1 - gamma) * 4.0, places=6)
            else:
                self.assertAlmostEqual(r, time_cost, places=6)

    def test_collision_has_no_shaping_bonus(self):
        # one step into an obstacle: the shaping part must be the step's own potential change, not +k*d
        env = shaped_env(0.99, rew_obst_scale=-15.0)
        place(env, x=0.0, y=0.0, yaw=0.0, goal=(3.0, 0.0))
        phi_before = env.phi_last
        _, r, term, _, info = env.step(np.array([0.0, 0.0], dtype=np.float32))
        self.assertFalse(term)
        self.assertAlmostEqual(r, 0.99 * phi_before - phi_before, places=6)

    def test_safety_cost_shape(self):
        env = shaped_env(rew_safety_scale=0.05, safety_influence=1.0)
        env.action_last = np.zeros(2, dtype=np.float32)
        env.phi_last = 0.0
        costs = []
        for x in (1.5, 0.9, 0.6, 0.4, 0.25, 0.2, 0.1):
            env.phi_last = env._potential(3.0, 0.0)
            r = env._reward_shaped(3.0, 0.0, x, np.zeros(2, dtype=np.float32), False, False)
            costs.append(-(r - (0.99 - 1.0) * env.phi_last))
        self.assertAlmostEqual(costs[0], 0.0, places=9)              # outside the influence radius
        self.assertTrue(all(b >= a for a, b in zip(costs, costs[1:])))  # grows as the obstacle gets closer
        self.assertAlmostEqual(costs[-1], costs[-2], places=9)       # capped at the collision distance (0.2 m)
        self.assertAlmostEqual(costs[-1], 0.05 * (1 / 0.2 - 1.0), places=6)


class TrainingResume(unittest.TestCase):
    """train a few thousand steps, resume, and check that progress continues (needs CUDA, about a minute)"""

    def run_train(self, out, *extra):
        cmd = [sys.executable, "train_td3_a1.py", "--name", "t", "--seed", "1", "--n-envs", "2", "--lr", "3e-4",
               "--utd", "0.25", "--learning-starts", "500", "--ckpt-every", "2000", "--out", out, *extra]
        return subprocess.run(cmd, cwd=ENV_DIR, capture_output=True, text=True)

    def test_stop_and_resume(self):
        import json
        out = tempfile.mkdtemp()
        run_dir = os.path.join(out, "t")
        r = self.run_train(out, "--total-steps", "4000")
        self.assertEqual(r.returncode, 0, r.stderr[-2000:])
        r = self.run_train(out, "--total-steps", "6000")                # existing folder without --resume
        self.assertNotEqual(r.returncode, 0)
        r = self.run_train(out, "--total-steps", "6000", "--resume")
        self.assertEqual(r.returncode, 0, r.stderr[-2000:])
        with open(os.path.join(run_dir, "progress.json")) as f:
            progress = json.load(f)
        self.assertEqual(progress["steps"], 6000)
        self.assertEqual(len(progress["resumes"]), 1)
        self.assertEqual(progress["resumes"][0]["at_steps"], 4000)
        self.assertGreaterEqual(progress["resumes"][0]["buffer_transitions"], 4000)
        self.assertGreaterEqual(progress["num_timesteps"], 6000)
        for f in ("run_2k.zip", "run_4k.zip", "run_6k.zip", "norm_stats_6k.pkl", "replay_buffer.pkl"):
            self.assertTrue(os.path.exists(os.path.join(run_dir, f)), f)
        self.assertFalse([f for f in os.listdir(run_dir) if f.startswith(".tmp_")])
        r = self.run_train(out, "--total-steps", "6000", "--resume")    # finished: nothing to do
        self.assertEqual(r.returncode, 0, r.stderr[-2000:])
        self.assertIn("already finished", r.stdout)
        r = self.run_train(out, "--total-steps", "8000", "--resume", "--lr", "1e-3")   # mixed settings refused
        self.assertNotEqual(r.returncode, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
