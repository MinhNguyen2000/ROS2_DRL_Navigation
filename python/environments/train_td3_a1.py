"""P14 phase A1: TD3 (direct action) trained at a 10 Hz decision rate with a potential-based reward.

    cd python/environments && ../../.venv/bin/python train_td3_a1.py --name a1_s1 --seed 101

Differences from gym_TD3.py (the paper's training script), each tied to a diagnosis in
personal_hub notes/drl_method_improvement_advice_20261105.md:
  R1  control_dt 0.1 s (sim_dt 0.01 s), velocity scales 0.5 m/s and 1 rad/s, 600 steps per episode (60 s)
  R2  reward normalisation off, rewards scaled by hand (goal +20, collision -12, progress 4 per metre)
  R3  progress and heading terms as potential differences with discount 1 (a signed progress reward)
  R4  continuous obstacle cost instead of the switch at d_safe
Everything else (obstacles, arena, observation, TD3 network and most hyperparameters) is as in the paper.
Each run writes config.json (all options, the seed and the code version) next to its checkpoints.
"""
import argparse, json, os, subprocess, time
from datetime import datetime

import numpy as np
import torch
from stable_baselines3 import TD3
from stable_baselines3.common.noise import NormalActionNoise

import nav2d  # noqa: F401  (registers Nav2D-v0)
from utils import make_env

HERE = os.path.dirname(os.path.abspath(__file__))

# shaping_gamma 1.0: with 0.99 the first A1 run (a1_s101, 2026-11-06) learned to stand still, because the potential
# shaping then pays (1 - 0.99) * k_d * d_goal per step for doing nothing (+0.05 per step at 5 m), more than the time cost
ENV_KWARGS = dict(control_dt=0.1, sim_dt=0.01, linear_scale=0.5, angular_scale=1.0,
                  reward_mode="shaped", shaping_gamma=1.0)

# The first A1 reward had 1 per metre of progress against -15 for a collision, so a typical 5 m trip paid less than a
# third of one collision and every run learned to avoid moving (a1_s101, a1b_s101, v3a, v3b: 77 to 88 percent timeouts).
# The paper's reward had the opposite ratio (about 1000 of progress per trip against -250). Progress is now 4 per metre.
REWARD = dict(rew_goal_scale=20.0, rew_obst_scale=-12.0, rew_time=-0.02, rew_act_diff=-0.05,
              rew_pot_dist=4.0, rew_pot_head=2.0, rew_safety_scale=0.08, safety_influence=1.0)

OBSTACLES = {"n_obstacles": 10}
RANDOMIZATION = {"randomization_freq": 1}
MAX_EPISODE_STEPS = 600


def git_state():
    def run(*a):
        return subprocess.run(["git", "-C", HERE, *a], capture_output=True, text=True).stdout.strip()
    return {"commit": run("rev-parse", "--short", "HEAD"), "branch": run("branch", "--show-current"),
            "dirty_code": bool(run("status", "--porcelain", "--", "nav2d.py", "utils.py", "model_creation.py", "environment_params.json", "train_td3_a1.py"))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--total-steps", type=int, default=2_000_000)
    ap.add_argument("--n-envs", type=int, default=24)
    ap.add_argument("--ckpt-every", type=int, default=100_000)
    ap.add_argument("--lr", type=float, default=7e-4)
    ap.add_argument("--utd", type=float, default=1.0, help="gradient steps per collected transition")
    ap.add_argument("--learning-starts", type=int, default=20_000)
    ap.add_argument("--act-noise", type=float, default=0.1)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "Nav2D_TD3_SB3_p14"))
    ap.add_argument("--reward", action="append", default=[], metavar="KEY=VALUE",
                    help="override one reward option, e.g. rew_obst_scale=-25 (repeatable); saved in config.json")
    args = ap.parse_args()
    reward = dict(REWARD)
    for item in args.reward:
        key, value = item.split("=")
        if key not in reward:
            raise SystemExit(f"unknown reward option {key}; known: {sorted(reward)}")
        reward[key] = float(value)

    run_dir = os.path.join(args.out, args.name)
    os.makedirs(run_dir, exist_ok=False)
    tb_dir = os.path.join(args.out + "_tensorboard")

    env = make_env(env_id="Nav2D-v0", n_proc=args.n_envs, seed=args.seed, max_episode_steps=MAX_EPISODE_STEPS,
                   reward_scale_options=reward, randomization_options=RANDOMIZATION, obstacle_options=OBSTACLES,
                   normalize=True, norm_reward=False, extra_env_kwargs=ENV_KWARGS)
    n_actions = env.get_attr("action_space")[0].shape[0]

    hyper = dict(learning_rate=args.lr, buffer_size=2_000_000, learning_starts=args.learning_starts, batch_size=256,
                 tau=3e-3, gamma=0.99, train_freq=1, gradient_steps=max(1, int(round(args.n_envs * args.utd))),
                 policy_delay=4, target_policy_noise=0.05, target_noise_clip=0.25, act_noise_std=args.act_noise,
                 net_arch=[512, 256])
    config = {"name": args.name, "seed": args.seed, "args": vars(args), "env_kwargs": ENV_KWARGS, "reward": reward,
              "obstacles": OBSTACLES, "max_episode_steps": MAX_EPISODE_STEPS, "hyperparameters": hyper,
              "code": git_state(), "started": datetime.now().isoformat(timespec="seconds")}
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    model = TD3("MlpPolicy", env, learning_rate=hyper["learning_rate"], buffer_size=hyper["buffer_size"],
                learning_starts=hyper["learning_starts"], batch_size=hyper["batch_size"], tau=hyper["tau"],
                gamma=hyper["gamma"], train_freq=hyper["train_freq"], gradient_steps=hyper["gradient_steps"],
                action_noise=NormalActionNoise(mean=np.zeros(n_actions), sigma=args.act_noise * np.ones(n_actions)),
                policy_delay=hyper["policy_delay"], target_policy_noise=hyper["target_policy_noise"],
                target_noise_clip=hyper["target_noise_clip"], verbose=0, seed=args.seed, device="cuda",
                policy_kwargs=dict(activation_fn=torch.nn.ReLU, net_arch=dict(pi=hyper["net_arch"], qf=hyper["net_arch"])),
                tensorboard_log=tb_dir)

    t0 = time.time()
    done_steps = 0
    while done_steps < args.total_steps:
        chunk = min(args.ckpt_every, args.total_steps - done_steps)
        model.learn(total_timesteps=chunk, tb_log_name=args.name, reset_num_timesteps=False)
        done_steps += chunk
        tag = f"{done_steps // 1000}k"
        model.save(os.path.join(run_dir, f"run_{tag}"))
        model.get_env().save(os.path.join(run_dir, f"norm_stats_{tag}.pkl"))
        print(f"{args.name}: {done_steps} steps, {time.time() - t0:.0f} s, {done_steps / (time.time() - t0):.0f} steps/s", flush=True)
    env.close()


if __name__ == "__main__":
    main()
