"""Evaluate one APF gain set (python/apf_policy.py) in the MuJoCo Nav2D environment and print one JSON line.

Usage, from the repo root with the repo .venv:
    .venv/bin/python python/eval_apf.py [--k_att 10 --k_rep 0.3 ...] [--obstacles 10 20] [--seeds 11 12 13 14 15]
        [--episodes-per-seed 10] [--lidar-noise 0.0] [--noise-seed 0] [--episodes-out file.jsonl]

One unit = one (obstacle count, map seed) pair, run as a single env in its own process: env seeds and the global numpy
seed (Nav2D's model builder draws obstacle shapes from np.random) are both set from the map seed, so every gain set sees
the same start poses, goals and obstacle layouts (common random numbers). Episodes follow the environment's rules:
success within the goal threshold, collision at the obstacle threshold, timeout at 60 s.

Measures, as in eval_policy.py: success, collision and timeout rates; straight-line SPL (failures 0); plus the mean SPL
over successful episodes and the P6 objective (personal_hub notes/apf_tuning_protocol_20261110.md, amended by
notes/apf_tuning_protocol_v2_20261110.md):
    score = success + 0.01 * mean SPL of successful episodes, minus 2 when the collision rate is above 1 %
            or (v2) when the time ratio to the default gains is above TIME_CAP.
The time ratio is the median, over the episodes that both this gain set and the defaults reach, of this set's time
divided by the defaults' time on the same episode (see time_ratio()).
"""
import argparse, json, multiprocessing as mp, os, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ENV_DIR = os.path.join(HERE, "environments")
sys.path.insert(0, HERE)
from apf_policy import APFPolicy, DEFAULT_GAINS, TUNED_KEYS  # noqa: E402

LEGACY_REWARD = {"rew_dist_scale": 0.0, "rew_dist_approach_scale": 200.0, "rew_head_scale": 0.0,
                 "rew_head_approach_scale": 200.0, "rew_obs_align_scale": 0.5, "rew_obs_dist_scale": 0.0,
                 "rew_time": -0.5, "rew_act_diff": -0.5, "rew_goal_scale": 3000.0, "rew_obst_scale": -250.0}
CONTROL_DT = 0.02       # apf_node's 50 Hz loop
EPISODE_S = 60.0        # apf_node goal_timeout, and the A2 episode length (600 decisions at 0.1 s)
ENV_KWARGS = {"control_dt": CONTROL_DT, "sim_dt": 0.01, "linear_scale": 0.5, "angular_scale": 1.0,
              "is_eval": True, "reward_scale_options": LEGACY_REWARD, "randomization_options": {"randomization_freq": 1},
              "n_ray_groups": 18, "info_pose": True}
COLLISION_CAP = 0.01
TIME_CAP = 1.05         # protocol v2: at most 5 % slower than the defaults on the episodes both reach
IDX_KEYS = ("obs_dx_idx", "obs_dy_idx", "obs_c_theta_idx", "obs_s_theta_idx", "obs_lidar_0_idx")


def objective(success, collision, spl_success, time_ratio=None, time_cap=None):
    """P6 score. Without time_cap this is the original protocol's objective; with it, a time ratio above the cap
    (or no common successful episode, time_ratio None) makes the gain set infeasible like a collision rate above 1 %."""
    infeasible = collision > COLLISION_CAP
    if time_cap is not None:
        infeasible = infeasible or time_ratio is None or time_ratio > time_cap
    return success + 0.01 * spl_success - (2.0 if infeasible else 0.0)


def time_ratio(rec, ref_rec):
    """Median of per-episode time ratios (rec / ref_rec) over the episodes both reach; None if there are none.
    Both record lists must come from the same tuning set (same obstacles, seeds, episodes)."""
    ref = {(r["obstacles"], r["seed"], r["episode"]): r for r in ref_rec}
    ratios = [r["time_s"] / ref[k]["time_s"] for r in rec
              if r["success"] and (k := (r["obstacles"], r["seed"], r["episode"])) in ref and ref[k]["success"]]
    return round(float(np.median(ratios)), 4) if ratios else None


def run_unit(job):
    """Run episodes_per_seed episodes of one (obstacles, seed) unit; returns a list of per-episode dicts."""
    gains, n_obst, seed, n_ep, lidar_noise, noise_seed = job
    os.chdir(ENV_DIR)
    sys.path.insert(0, ENV_DIR)
    np.random.seed(seed)    # obstacle shapes and sizes in model_creation.MakeEnv
    import gymnasium as gym
    import nav2d  # noqa: F401  (registers Nav2D-v0)
    env = gym.make("Nav2D-v0", max_episode_steps=int(round(EPISODE_S / CONTROL_DT)),
                   obstacle_options={"n_obstacles": n_obst}, **ENV_KWARGS)
    u = env.unwrapped
    u._set_agent_bound(1.0)
    u._set_goal_bound(1.0)
    policy = APFPolicy(gains, {k: getattr(u, k) for k in IDX_KEYS}, u.linear_scale, u.angular_scale,
                       lidar_noise=lidar_noise, rng=np.random.default_rng([noise_seed, n_obst, seed]))
    out = []
    obs, _ = env.reset(seed=seed)
    for ep in range(n_ep):
        if ep:
            obs, _ = env.reset()
        prev = np.array(u.agent_pose[:2], dtype=np.float64)
        L, P, steps = float(u.d_init), 0.0, 0
        while True:
            obs, _, term, trunc, info = env.step(policy.act(obs))
            xy = info["agent_xy"]
            P += float(np.linalg.norm(xy - prev))
            prev = xy
            steps += 1
            if term or trunc:
                break
        s = bool(info.get("is_success", False)) if term else False
        c = bool(info.get("obstacle_cond", False)) if term else False
        out.append({"obstacles": n_obst, "seed": seed, "episode": ep, "success": s, "collision": c,
                    "timeout": not (s or c), "time_s": round(steps * CONTROL_DT, 3), "path_m": round(P, 4),
                    "straight_m": round(L, 4), "spl": round(L / max(L, P), 4) if s else 0.0})
    env.close()
    return out


def summarize(rec):
    s = np.array([r["success"] for r in rec]); c = np.array([r["collision"] for r in rec])
    spl = np.array([r["spl"] for r in rec]); t = np.array([r["time_s"] for r in rec])
    spl_s = float(spl[s].mean()) if s.any() else 0.0
    return {"episodes": len(rec), "success": round(float(s.mean()), 4), "collision": round(float(c.mean()), 4),
            "timeout": round(float(1 - s.mean() - c.mean()), 4), "spl_all": round(float(spl.mean()), 4),
            "spl_success": round(spl_s, 4), "median_time_s": round(float(np.median(t[s])), 2) if s.any() else None,
            "score": round(objective(float(s.mean()), float(c.mean()), spl_s), 6)}


def evaluate(gains, obstacles=(10, 20), seeds=(11, 12, 13, 14, 15), episodes_per_seed=10, lidar_noise=0.0,
             noise_seed=0, workers=None, pool=None):
    """Evaluate one gain set; returns (summary dict, per-episode records). Reuse `pool` across calls when tuning."""
    gains = {**DEFAULT_GAINS, **gains}
    jobs = [(gains, n, s, episodes_per_seed, lidar_noise, noise_seed) for n in obstacles for s in seeds]
    if pool is not None:
        parts = pool.map(run_unit, jobs)
    else:
        with mp.get_context("spawn").Pool(workers or min(len(jobs), os.cpu_count() or 1)) as p:
            parts = p.map(run_unit, jobs)
    rec = [r for part in parts for r in part]
    summary = summarize(rec)
    summary["by_obstacles"] = {str(n): summarize([r for r in rec if r["obstacles"] == n]) for n in obstacles}
    return summary, rec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    for k in TUNED_KEYS:
        ap.add_argument(f"--{k}", type=float, default=DEFAULT_GAINS[k])
    ap.add_argument("--obstacles", type=int, nargs="+", default=[10, 20])
    ap.add_argument("--seeds", type=int, nargs="+", default=[11, 12, 13, 14, 15])
    ap.add_argument("--episodes-per-seed", type=int, default=10)
    ap.add_argument("--lidar-noise", type=float, default=0.0, help="std [m] of Gaussian noise on the planner's LiDAR groups")
    ap.add_argument("--noise-seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--episodes-out", help="write the per-episode records to this JSONL file")
    args = ap.parse_args()
    gains = {k: getattr(args, k) for k in TUNED_KEYS}
    t0 = time.time()
    summary, rec = evaluate(gains, args.obstacles, args.seeds, args.episodes_per_seed, args.lidar_noise,
                            args.noise_seed, args.workers)
    if args.episodes_out:
        with open(args.episodes_out, "w") as f:
            for r in rec:
                f.write(json.dumps(r) + "\n")
    print(json.dumps({"gains": gains, "obstacles": args.obstacles, "seeds": args.seeds,
                      "episodes_per_seed": args.episodes_per_seed, "lidar_noise": args.lidar_noise,
                      "noise_seed": args.noise_seed, "wall_s": round(time.time() - t0, 1), **summary}))


if __name__ == "__main__":
    main()
