"""P14 phase A1: TD3 (direct action, or delta with --action-mode delta) trained at a 10 Hz decision rate with a potential-based reward.

    cd python/environments && ../../.venv/bin/python train_td3_a1.py --name a1_s1 --seed 101

Differences from gym_TD3.py (the paper's training script), each tied to a diagnosis in
personal_hub notes/drl_method_improvement_advice_20261105.md:
  R1  control_dt 0.1 s (sim_dt 0.01 s), velocity scales 0.5 m/s and 1 rad/s, 600 steps per episode (60 s)
  R2  reward normalisation off, rewards scaled by hand (goal +20, collision -12, progress 4 per metre)
  R3  progress and heading terms as potential differences with discount 1 (a signed progress reward)
  R4  continuous obstacle cost instead of the switch at d_safe
Everything else (obstacles, arena, observation, TD3 network and most hyperparameters) is as in the paper.
--algo sac (P27) trains SAC on the same environment, reward, budget and shared hyperparameters; TD3's action noise,
policy delay and target policy noise are dropped and SAC's automatic entropy coefficient (start 1.0, target -2) is
used. TD3 runs write the same config.json as before, so old runs still resume.
--algo ppo (P28) trains PPO the same way: the shared settings (environment, reward, budget, learning rate, gamma,
network, observation normalisation) stay; the off-policy settings (replay buffer, learning_starts, tau, utd, train_freq,
twin critics, TD3 noise) do not apply; PPO's own settings are SB3's defaults except batch 256 (as TD3), and the actor
is ppo_policy.TanhMeanPolicy so its deterministic action is the network policy_node runs. PPO collects whole rollouts
(n_steps x n_envs steps), so each checkpoint is taken at the first rollout boundary past its 100k mark; progress.json
records the real num_timesteps.
Each run writes config.json (all options, the seed and the code version) next to its checkpoints.
"""
import argparse, json, os, subprocess, time
from datetime import datetime

import numpy as np
import torch
from stable_baselines3 import PPO, SAC, TD3
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.vec_env import VecNormalize

import nav2d  # noqa: F401  (registers Nav2D-v0 and Nav2D-v1)
from utils import make_env
from ppo_policy import TanhMeanPolicy

HERE = os.path.dirname(os.path.abspath(__file__))

# shaping_gamma 1.0: with 0.99 the first A1 run (a1_s101, 2026-11-06) learned to stand still, because the potential
# shaping then pays (1 - 0.99) * k_d * d_goal per step for doing nothing (+0.05 per step at 5 m), more than the time cost
# obs_current_command: the observation carries the command just applied, as policy_node feeds it (A1 a1_h runs had the
# paper's one-decision lag; with delta actions the lag hides the command the policy adds its output to)
ENV_KWARGS = dict(control_dt=0.1, sim_dt=0.01, linear_scale=0.5, angular_scale=1.0,
                  reward_mode="shaped", shaping_gamma=1.0, obs_current_command=True)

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
    ap.add_argument("--resume", action="store_true",
                    help="continue the run folder from its last complete checkpoint (or start it if it has none)")
    ap.add_argument("--reward", action="append", default=[], metavar="KEY=VALUE",
                    help="override one reward option, e.g. rew_obst_scale=-25 (repeatable); saved in config.json")
    ap.add_argument("--action-mode", choices=["direct", "delta"], default="direct")
    ap.add_argument("--delta-bound", type=float, default=0.05,
                    help="delta mode: largest change of the normalized linear and angular command per decision")
    ap.add_argument("--delta-down", type=float, default=0.0,
                    help="delta mode, > 0: asymmetric bound, --delta-bound when speeding up and this when slowing down")
    ap.add_argument("--algo", choices=["td3", "sac", "ppo"], default="td3")
    ap.add_argument("--device", default="cpu", help="ppo only (td3 and sac always use cuda)")
    # ppo only, all default to None = the P28 pilot settings; a value set here is a stated deviation (saved in config.json)
    ap.add_argument("--ppo-target-kl", type=float, default=None, help="stop the epochs of an update once approx KL exceeds 1.5 x this")
    ap.add_argument("--ppo-ent-coef", type=float, default=None, help="entropy coefficient (pilot: 0)")
    ap.add_argument("--ppo-n-epochs", type=int, default=None, help="epochs per rollout (pilot: 10)")
    ap.add_argument("--ppo-std-min", type=float, default=None, help="floor on the Gaussian std, in action units (pilot: none)")
    ap.add_argument("--ppo-n-steps", type=int, default=None, help="steps per environment per rollout (pilot: 2048); n-envs x this must divide by 256")
    ap.add_argument("--ppo-norm-reward", action="store_const", const=True, default=None, help="also normalise rewards (VecNormalize norm_reward; pilot: off)")
    args = ap.parse_args()
    env_id = "Nav2D-v0" if args.action_mode == "direct" else "Nav2D-v1"
    delta_opts = {"delta_linear": args.delta_bound, "delta_angular": args.delta_bound, "delta_down": args.delta_down}
    reward = dict(REWARD)
    for item in args.reward:
        key, value = item.split("=")
        if key not in reward:
            raise SystemExit(f"unknown reward option {key}; known: {sorted(reward)}")
        reward[key] = float(value)

    run_dir = os.path.join(args.out, args.name)
    tb_dir = os.path.join(args.out + "_tensorboard")
    progress_path = os.path.join(run_dir, "progress.json")
    resuming = args.resume and os.path.exists(progress_path)
    if os.path.exists(run_dir) and not args.resume:
        raise SystemExit(f"{run_dir} exists; pass --resume to continue it")
    os.makedirs(run_dir, exist_ok=True)

    hyper = dict(learning_rate=args.lr, buffer_size=2_000_000, learning_starts=args.learning_starts, batch_size=256,
                 tau=3e-3, gamma=0.99, train_freq=1, gradient_steps=max(1, int(round(args.n_envs * args.utd))),
                 policy_delay=4, target_policy_noise=0.05, target_noise_clip=0.25, act_noise_std=args.act_noise,
                 net_arch=[512, 256])
    saved_args = {k: v for k, v in vars(args).items() if k != "resume"}
    if args.algo == "td3":
        for k in ("ppo_target_kl", "ppo_ent_coef", "ppo_n_epochs", "ppo_std_min", "ppo_n_steps", "ppo_norm_reward"):
            del saved_args[k]
        del saved_args["algo"], saved_args["device"]      # keeps the config of TD3 runs identical to the runs made before --algo existed
    elif args.algo == "sac":
        for k in ("ppo_target_kl", "ppo_ent_coef", "ppo_n_epochs", "ppo_std_min", "ppo_n_steps", "ppo_norm_reward"):
            del saved_args[k]
        for k in ("policy_delay", "target_policy_noise", "target_noise_clip", "act_noise_std"):
            del hyper[k]            # TD3 only
        del saved_args["act_noise"], saved_args["device"]
        hyper.update(ent_coef="auto", target_entropy="auto")
    else:                           # ppo: on-policy, so the replay and target-network settings do not exist
        for k in ("act_noise", "utd", "learning_starts"):
            del saved_args[k]
        hyper = dict(learning_rate=args.lr, gamma=0.99, batch_size=256, net_arch=[512, 256], n_steps=2048, n_epochs=10,
                     gae_lambda=0.95, clip_range=0.2, ent_coef=0.0, vf_coef=0.5, max_grad_norm=0.5, log_std_init=0.0)
        # the deviations from the pilot: only the ones that are set, so a default run has the pilot's config exactly
        for flag, key in (("ppo_target_kl", "target_kl"), ("ppo_ent_coef", "ent_coef"), ("ppo_n_epochs", "n_epochs"),
                          ("ppo_std_min", "std_min"), ("ppo_n_steps", "n_steps"), ("ppo_norm_reward", "norm_reward")):
            if saved_args[flag] is None:
                del saved_args[flag]
            else:
                hyper[key] = saved_args[flag]
    config = {"name": args.name, "seed": args.seed, "args": saved_args,
              "env_kwargs": ENV_KWARGS, "reward": reward, "obstacles": OBSTACLES,
              "max_episode_steps": MAX_EPISODE_STEPS, "hyperparameters": hyper}

    if resuming:
        with open(os.path.join(run_dir, "config.json")) as f:
            saved = json.load(f)
        # every setting must match the folder's config.json, except --total-steps (a run may be extended) and
        # --device (ppo only; where it runs, not what it learns)
        same = lambda d: {k: v for k, v in d.items() if k not in ("total_steps", "device")}
        for key in ("seed", "args", "env_kwargs", "reward", "obstacles", "max_episode_steps", "hyperparameters"):
            new_value, old_value = json.loads(json.dumps(config[key])), saved[key]
            if key == "args":
                new_value, old_value = same(new_value), same(old_value)
            if new_value != old_value:
                raise SystemExit(f"--resume: {key} differs from {run_dir}/config.json; refusing to mix settings")
        with open(progress_path) as f:
            progress = json.load(f)
        if progress["steps"] >= args.total_steps:
            print(f"{args.name}: already finished ({progress['steps']} steps)", flush=True)
            return
        tag = progress["last_tag"]
        # new environment seed per resume, so the resumed part does not replay the episodes of the first part
        env_seed = args.seed + 1000 * (len(progress["resumes"]) + 1)
        env = make_env(env_id=env_id, delta_bound_options=delta_opts, n_proc=args.n_envs, seed=env_seed, max_episode_steps=MAX_EPISODE_STEPS,
                       reward_scale_options=reward, randomization_options=RANDOMIZATION, obstacle_options=OBSTACLES,
                       normalize=False, extra_env_kwargs=ENV_KWARGS)
        env = VecNormalize.load(os.path.join(run_dir, f"norm_stats_{tag}.pkl"), env)
        env.training = True
        env.norm_reward = hyper.get("norm_reward", False)
        algo_cls = {"td3": TD3, "sac": SAC, "ppo": PPO}[args.algo]
        model = algo_cls.load(os.path.join(run_dir, f"run_{tag}"), env=env, tensorboard_log=tb_dir,
                              device=args.device if args.algo == "ppo" else "cuda")
        if args.algo != "ppo":
            model.load_replay_buffer(os.path.join(run_dir, "replay_buffer.pkl"))
        if args.algo == "td3":
            n_actions = env.action_space.shape[0]
            model.action_noise = NormalActionNoise(mean=np.zeros(n_actions), sigma=args.act_noise * np.ones(n_actions))
        progress["resumes"].append({"at_steps": progress["steps"], "total_steps": args.total_steps,
                                    "time": datetime.now().isoformat(timespec="seconds"),
                                    "env_seed": env_seed,
                                    "code": git_state()})
        if args.algo != "ppo":      # ReplayBuffer.size() counts rows of n_envs transitions each
            progress["resumes"][-1]["buffer_transitions"] = int(model.replay_buffer.size() * model.n_envs)
        print(f"{args.name}: resumed from {tag} ({model.num_timesteps} steps)", flush=True)
    else:
        config["code"] = git_state()
        config["started"] = datetime.now().isoformat(timespec="seconds")
        with open(os.path.join(run_dir, "config.json"), "w") as f:
            json.dump(config, f, indent=2)
        progress = {"steps": 0, "last_tag": None, "resumes": []}
        env = make_env(env_id=env_id, delta_bound_options=delta_opts, n_proc=args.n_envs, seed=args.seed, max_episode_steps=MAX_EPISODE_STEPS,
                       reward_scale_options=reward, randomization_options=RANDOMIZATION, obstacle_options=OBSTACLES,
                       normalize=True, norm_reward=hyper.get("norm_reward", False), extra_env_kwargs=ENV_KWARGS)
        n_actions = env.get_attr("action_space")[0].shape[0]
        if args.algo == "ppo":
            model = PPO(TanhMeanPolicy, env, **{k: hyper[k] for k in ("learning_rate", "gamma", "batch_size", "n_steps",
                        "n_epochs", "gae_lambda", "clip_range", "ent_coef", "vf_coef", "max_grad_norm")},
                        target_kl=hyper.get("target_kl"),
                        device=args.device, verbose=0, seed=args.seed, tensorboard_log=tb_dir,
                        policy_kwargs=dict(activation_fn=torch.nn.ReLU, log_std_init=hyper["log_std_init"],
                                           net_arch=dict(pi=hyper["net_arch"], vf=hyper["net_arch"]),
                                           **({"std_min": hyper["std_min"]} if "std_min" in hyper else {})))
        else:
            common = dict(learning_rate=hyper["learning_rate"], buffer_size=hyper["buffer_size"],
                          learning_starts=hyper["learning_starts"], batch_size=hyper["batch_size"], tau=hyper["tau"],
                          gamma=hyper["gamma"], train_freq=hyper["train_freq"], gradient_steps=hyper["gradient_steps"],
                          verbose=0, seed=args.seed, device="cuda",
                          policy_kwargs=dict(activation_fn=torch.nn.ReLU, net_arch=dict(pi=hyper["net_arch"], qf=hyper["net_arch"])),
                          tensorboard_log=tb_dir)
        if args.algo == "td3":
            model = TD3("MlpPolicy", env, **common,
                        action_noise=NormalActionNoise(mean=np.zeros(n_actions), sigma=args.act_noise * np.ones(n_actions)),
                        policy_delay=hyper["policy_delay"], target_policy_noise=hyper["target_policy_noise"],
                        target_noise_clip=hyper["target_noise_clip"])
        elif args.algo == "sac":
            model = SAC("MlpPolicy", env, **common, ent_coef=hyper["ent_coef"], target_entropy=hyper["target_entropy"])

    def atomic(path, save):
        """write through a temporary name, flush it to disk and rename, so a crash or a hard reset never leaves a
        half-written file under the final name"""
        tmp = os.path.join(run_dir, ".tmp_" + os.path.basename(path))
        save(tmp)
        with open(tmp, "rb") as f:
            os.fsync(f.fileno())
        os.replace(tmp, path)

    def write_json(path, data):
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    t0, start_steps = time.time(), progress["steps"]
    while progress["steps"] < args.total_steps:
        target = min(args.total_steps, (progress["steps"] // args.ckpt_every + 1) * args.ckpt_every)
        model.learn(total_timesteps=target - model.num_timesteps, tb_log_name=args.name, reset_num_timesteps=False)
        tag = f"{target // 1000}k"
        # SB3 appends .zip and .pkl itself, so save to the bare temporary name and rename the file it wrote
        atomic(os.path.join(run_dir, f"run_{tag}.zip"), lambda tmp: (model.save(tmp[:-4]), os.replace(tmp[:-4] + ".zip", tmp)))
        atomic(os.path.join(run_dir, f"norm_stats_{tag}.pkl"), lambda tmp: model.get_env().save(tmp))
        if args.algo != "ppo":
            atomic(os.path.join(run_dir, "replay_buffer.pkl"), lambda tmp: (model.save_replay_buffer(tmp[:-4]), os.replace(tmp[:-4] + ".pkl", tmp)))
        progress.update(steps=target, last_tag=tag, num_timesteps=int(model.num_timesteps),
                        updated=datetime.now().isoformat(timespec="seconds"))
        atomic(progress_path, lambda tmp: write_json(tmp, progress))
        rate = (progress["steps"] - start_steps) / (time.time() - t0)
        print(f"{args.name}: {progress['steps']} steps, {time.time() - t0:.0f} s, {rate:.0f} steps/s", flush=True)
    env.close()


if __name__ == "__main__":
    main()
