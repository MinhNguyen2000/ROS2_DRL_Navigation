"""Evaluate one TD3 (or, from its config.json, SAC or PPO) checkpoint in the MuJoCo Nav2D environment and print one JSON line.

    .venv/bin/python python/eval_policy.py --ckpt-dir <dir with run_<tag>.zip and norm_stats_<tag>.pkl> --tag 1000 \
        --mode direct [--config <dir>/config.json] [--episodes 1000] [--envs 20] [--obstacles 10] [--seed 73]

Without --config the paper's environment is used (500 Hz, 2,500 steps, legacy reward). With --config the environment
options of a train_td3_a1.py run are used. Each parallel env contributes the same number of episodes, so short episodes
are not over-represented. Reported: success, collision and timeout rates; for successful episodes the median time (s of
simulated time), median path length, and the straight-line SPL over all episodes (S * L / max(L, P), L = start to goal
distance, P = travelled path), the same measure for every policy so they are comparable.
"""
import argparse, json, os, sys

import numpy as np

CWD = os.getcwd()
ENV_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "environments")
sys.path.insert(0, ENV_DIR)
os.chdir(ENV_DIR)

from stable_baselines3 import PPO, SAC, TD3
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
import nav2d  # noqa: F401
import ppo_policy  # noqa: F401  (PPO.load needs TanhMeanPolicy importable)

LEGACY_REWARD = {"rew_dist_scale": 0.0, "rew_dist_approach_scale": 200.0, "rew_head_scale": 0.0,
                 "rew_head_approach_scale": 200.0, "rew_obs_align_scale": 0.5, "rew_obs_dist_scale": 0.0,
                 "rew_time": -0.5, "rew_act_diff": -0.5, "rew_goal_scale": 3000.0, "rew_obst_scale": -250.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--mode", choices=["direct", "delta"], default="direct")
    ap.add_argument("--config", default=None)
    ap.add_argument("--episodes", type=int, default=1000)
    ap.add_argument("--envs", type=int, default=20)
    ap.add_argument("--obstacles", type=int, default=10)
    ap.add_argument("--seed", type=int, default=73)
    args = ap.parse_args()
    args.ckpt_dir = os.path.join(CWD, args.ckpt_dir)      # relative paths are relative to where the script was started
    args.config = os.path.join(CWD, args.config) if args.config else None
    if args.episodes % args.envs:
        sys.exit("--episodes must be a multiple of --envs")

    algo = "td3"
    if args.config:
        cfg = json.load(open(args.config))
        algo = cfg["args"].get("algo", "td3")       # P27/P28: SAC and PPO runs record --algo; older configs are TD3
        reward, max_steps, extra = cfg["reward"], cfg["max_episode_steps"], dict(cfg["env_kwargs"])
        # A1 runs record their action mode and delta bound; older configs (direct only) fall back to the flags
        args.mode = cfg["args"].get("action_mode", args.mode)
        bound = cfg["args"].get("delta_bound", 0.05)
        down = cfg["args"].get("delta_down", 0.0)       # > 0: asymmetric bound
    else:
        reward, max_steps, extra = LEGACY_REWARD, 2500, {}
        bound, down = 0.05, 0.0    # the paper's delta policies
    env_id = "Nav2D-v0" if args.mode == "direct" else "Nav2D-v1"

    env = make_vec_env(env_id=env_id, n_envs=args.envs, seed=args.seed,
                       env_kwargs={"max_episode_steps": max_steps, "is_eval": True, "reward_scale_options": reward,
                                   "randomization_options": {"randomization_freq": 1},
                                   "obstacle_options": {"n_obstacles": args.obstacles}, "n_ray_groups": 18,
                                   "delta_bound_options": {"delta_linear": bound, "delta_angular": bound,
                                                           "delta_down": down},
                                   "info_pose": True, **extra},
                       vec_env_cls=SubprocVecEnv, vec_env_kwargs=dict(start_method="forkserver"))
    env.seed(args.seed)
    env = VecNormalize.load(os.path.join(args.ckpt_dir, f"norm_stats_{args.tag}.pkl"), env)
    env.training = False
    env.norm_reward = False
    env.venv.env_method("_set_agent_bound", 1.0)
    env.venv.env_method("_set_goal_bound", 1.0)
    model = {"td3": TD3, "sac": SAC, "ppo": PPO}[algo].load(os.path.join(args.ckpt_dir, f"run_{args.tag}"), env=env)
    dt = float(env.venv.get_attr("dt")[0])

    n = args.envs
    quota = args.episodes // n
    counts = np.zeros(n, dtype=int)
    obs = env.reset()

    def episode_starts():
        return [np.array(p[:2], dtype=np.float64) for p in env.venv.get_attr("agent_pose")], list(env.venv.get_attr("d_init"))

    prev, L = episode_starts()
    P = np.zeros(n)
    steps = np.zeros(n, dtype=int)
    rec = []    # (success, collision, steps, path, straight distance)
    while counts.min() < quota:
        act, _ = model.predict(obs, deterministic=True)
        obs, _, dones, infos = env.step(act)
        for i in range(n):
            xy = infos[i]["agent_xy"]
            P[i] += float(np.linalg.norm(xy - prev[i]))
            prev[i] = xy
            steps[i] += 1
        if dones.any():
            new_prev, new_L = episode_starts()
            for i in np.flatnonzero(dones):
                if counts[i] < quota:
                    s = bool(infos[i].get("is_success", False))
                    c = bool(infos[i].get("obstacle_cond", False))
                    rec.append((s, c, int(steps[i]), float(P[i]), float(L[i])))
                counts[i] += 1
                prev[i], L[i] = new_prev[i], new_L[i]
                P[i] = 0.0
                steps[i] = 0
    env.close()

    s = np.array([r[0] for r in rec]); c = np.array([r[1] for r in rec])
    st = np.array([r[2] for r in rec]); path = np.array([r[3] for r in rec]); l = np.array([r[4] for r in rec])
    spl = np.where(s, l / np.maximum(l, path), 0.0)
    out = {"ckpt": os.path.join(os.path.basename(args.ckpt_dir.rstrip("/")), args.tag), "mode": args.mode,
           "config": bool(args.config), "obstacles": args.obstacles, "seed": args.seed, "episodes": len(rec),
           "success_pct": round(100 * s.mean(), 2), "collision_pct": round(100 * c.mean(), 2),
           "timeout_pct": round(100 * (1 - s.mean() - c.mean()), 2),
           "median_time_s": round(float(np.median(st[s] * dt)), 2) if s.any() else None,
           "median_path_m": round(float(np.median(path[s])), 2) if s.any() else None,
           "spl_straight": round(float(spl.mean()), 4)}
    print(json.dumps(out))


if __name__ == "__main__":
    main()
