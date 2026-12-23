"""Collision probe for the A2 runs (P14): why A2 delta collides about twice as often as A2 direct in MuJoCo.
Each run's checkpoint is evaluated as in eval_policy.py (its config, 10 envs, 500 episodes, same seed and obstacles) and
every decision is recorded: the applied command, the requested change and the nearest LiDAR distance after it.
With LIMIT > 0 a direct run's command is moved at most LIMIT per decision toward the policy's output (the delta mode's
acceleration limit imposed on the direct policy). With --down D as well, the limit is asymmetric: LIMIT when the command
moves away from zero (speeding up), D when it moves toward zero (slowing down), stopping at zero when the output is on
the other side (asym below). Delta runs are replayed with the bound they were trained with, symmetric or asymmetric
(delta_down in config.json). Writes one JSON: a summary per run and the last 2 s of every collision.

    .venv/bin/python python/probe_collisions.py <out.json> <obstacles> <limit, 0 = none> <run folders...>
                                                [--tag 1500k] [--seed 1073] [--down D]
"""
import argparse, json, os, sys
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("obstacles", type=int); ap.add_argument("limit", type=float)
ap.add_argument("runs", nargs="+")
ap.add_argument("--tag", default="1500k")
ap.add_argument("--seed", type=int, default=1073)
ap.add_argument("--down", type=float, default=0.0, help="with limit > 0: limit when slowing down (asymmetric)")
A = ap.parse_args()
OUT = os.path.abspath(A.out)    # before chdir
ENV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "environments")
sys.path.insert(0, ENV); os.chdir(ENV)
from stable_baselines3 import SAC, TD3
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
from nav2d import asym_delta    # the import also registers the envs

OBST, LIMIT, DOWN, TAG, RUNS, SEED = A.obstacles, A.limit, A.down, A.tag, A.runs, A.seed
RES = os.path.join(ENV, "results/Nav2D_TD3_SB3_p14")
N, QUOTA, HIST = 10, 50, 20      # 10 envs x 50 = 500 episodes; 20 decisions = 2 s
NEAR = 0.5      # m, "near an obstacle" for the per-decision summary


def asym(last, target, up, down):
    """Move each command component toward target: by at most up when |command| grows on the same side (or from 0),
    by at most down when it shrinks; a target on the other side of zero brings it toward zero, stopping at zero."""
    away = (np.abs(target) > np.abs(last)) & (np.sign(target) * np.sign(last) >= 0)
    shrink = np.where(np.sign(target) * np.sign(last) < 0, np.abs(last), np.abs(last) - np.abs(target))
    return np.where(away, last + np.clip(target - last, -up, up),
                    np.sign(last) * (np.abs(last) - np.minimum(shrink, down)))


_c = asym(np.array([0.0, 0.5, 0.5, 0.3, -0.05, 0.4]), np.array([0.5, 0.0, 0.45, -1.0, -1.0, 0.4]), 0.1, 0.2)
assert np.allclose(_c, [0.1, 0.3, 0.45, 0.1, -0.15, 0.4]), _c     # up, down, small down, toward zero, up, hold


def probe(run):
    d = f"{RES}/{run}"; cfg = json.load(open(f"{d}/config.json"))
    mode, B = cfg["args"].get("action_mode", "direct"), cfg["args"].get("delta_bound", 0.05)
    down = cfg["args"].get("delta_down", 0.0)       # > 0: the run was trained with the asymmetric delta bound
    assert LIMIT == 0 or mode == "direct", "the limit is for direct runs"
    env = make_vec_env("Nav2D-v0" if mode == "direct" else "Nav2D-v1", n_envs=N, seed=SEED,
                       env_kwargs={"max_episode_steps": cfg["max_episode_steps"], "is_eval": True,
                                   "reward_scale_options": cfg["reward"], "randomization_options": {"randomization_freq": 1},
                                   "obstacle_options": {"n_obstacles": OBST}, "n_ray_groups": 18,
                                   "delta_bound_options": {"delta_linear": B, "delta_angular": B, "delta_down": down},
                                   "info_pose": True,
                                   **cfg["env_kwargs"]},
                       vec_env_cls=SubprocVecEnv, vec_env_kwargs=dict(start_method="forkserver"))
    env.seed(SEED)
    env = VecNormalize.load(f"{d}/norm_stats_{TAG}.pkl", env); env.training = False; env.norm_reward = False
    env.venv.env_method("_set_agent_bound", 1.0); env.venv.env_method("_set_goal_bound", 1.0)
    model = (SAC if cfg["args"].get("algo", "td3") == "sac" else TD3).load(f"{d}/run_{TAG}", env=env)
    iv, iw, il = (env.venv.get_attr(k)[0] for k in ("obs_v_lin_idx", "obs_v_ang_idx", "obs_lidar_0_idx"))

    lo, hi = np.array([0.0, -1.0]), np.array([1.0, 1.0])     # command bounds (normalized v, w)
    obs = env.reset(); raw = env.get_original_obs()
    counts = np.zeros(N, int); hist = [[] for _ in range(N)]
    steps = []      # per decision: applied v, w; nearest LiDAR distance after it (None at the end of an episode); requested dv, dw; flag
    eps, cols = [], []
    while counts.min() < QUOTA:
        act, _ = model.predict(obs, deterministic=True)
        last = raw[:, [iv, iw]].astype(np.float64)
        if mode == "delta" and down > 0:                # action = fraction of the allowed change
            cmd = np.clip(asym_delta(last, np.clip(act, -1.0, 1.0), B, down), lo, hi)
            req = cmd - last
            sat = (act[:, 0] <= -0.99) | (np.abs(act[:, 1]) >= 0.99)        # full braking or full turn-rate change
        elif mode == "delta":
            req = act.astype(np.float64)                    # requested change per decision
            cmd = np.clip(last + req, lo, hi)
            sat = (act[:, 0] <= -0.99 * B) | (np.abs(act[:, 1]) >= 0.99 * B)    # full braking or full turn-rate change
        elif LIMIT and DOWN:
            target = np.clip(act, lo, hi)
            req = target - last
            cmd = np.clip(asym(last, target, LIMIT, DOWN), lo, hi)
            sat = (np.abs(cmd - target) > 1e-6).any(1)      # the limit held the command back
            act = cmd.astype(np.float32)
        else:
            req = np.clip(act, lo, hi) - last
            sat = (np.abs(req) > (LIMIT or B)).any(1)       # change beyond the limit (would be clipped under delta)
            cmd = np.clip(last + np.clip(req, -LIMIT, LIMIT), lo, hi) if LIMIT else np.clip(act, lo, hi)
            if LIMIT:
                act = cmd.astype(np.float32)
        obs, _, dones, infos = env.step(act)
        raw = env.get_original_obs()
        # the recorded command must be the one the env applied (finished episodes already hold the reset observation)
        assert np.allclose(raw[~dones][:, [iv, iw]], cmd[~dones], atol=1e-5), "replayed command differs from the env's"
        for i in range(N):
            # nav2d returns its observation buffer in place, so SB3's terminal_observation already holds the next
            # episode's reset state: the distance after the last decision is not available
            dmin = None if dones[i] else float(np.min(raw[i, il:]))
            row = (float(cmd[i, 0]), float(cmd[i, 1]), dmin, float(req[i, 0]), float(req[i, 1]), bool(sat[i]))
            hist[i] = (hist[i] + [row])[-HIST:]
            if counts[i] < QUOTA:
                steps.append(row)
            if dones[i]:
                if counts[i] < QUOTA:
                    res = "success" if infos[i].get("is_success") else "collision" if infos[i].get("obstacle_cond") else "timeout"
                    eps.append(res)
                    if res == "collision":
                        cols.append(hist[i])
                counts[i] += 1; hist[i] = []
    env.close()

    s = np.array([r[:2] + (np.nan if r[2] is None else r[2],) + r[3:] for r in steps], float)
    nr = s[:, 2] < NEAR
    out = {"run": run, "mode": mode, "bound": B, "limit": LIMIT, "down": DOWN, "delta_down": down, "seed": SEED, "obstacles": OBST, "tag": TAG,
           "episodes": len(eps),
           "success_pct": 100 * eps.count("success") / len(eps), "collision_pct": 100 * eps.count("collision") / len(eps),
           "timeout_pct": 100 * eps.count("timeout") / len(eps),
           "mean_v": float(s[:, 0].mean()), "mean_abs_w": float(np.abs(s[:, 1]).mean()),
           "near_frac": float(nr.mean()), "mean_v_near": float(s[nr, 0].mean()) if nr.any() else None,
           "brake_frac_near": float((s[nr, 3] < 0).mean()) if nr.any() else None,
           "sat_frac_all": float(s[:, 5].mean()), "sat_frac_near": float(s[nr, 5].mean()) if nr.any() else None,
           "n_collisions": len(cols), "collisions": cols}
    print(run, f"limit {LIMIT}", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out.items()
                                   if k in ("success_pct", "collision_pct", "timeout_pct", "mean_v", "near_frac", "brake_frac_near")},
          flush=True)
    return out


if __name__ == "__main__":    # the forkserver workers import this module
    json.dump([probe(r) for r in RUNS], open(OUT, "w"))
