"""Export a TD3, SAC or PPO checkpoint to the files the ROS 2 policy_node loads (same format as X3_ROS2_ws/src/x3_drl_policy/policies/*):
actor_weights.pt (the actor's state_dict; for SAC and PPO renamed to the TD3 actor's keys, so policy_node needs no change) and
norm_stats.npz (observation mean, var and clip_obs of the VecNormalize stats).

    .venv/bin/python python/export_policy.py --ckpt-dir <dir> --tag 2000k --out <policies>/TD3_00911_2000
"""
import argparse, json, os, pickle, sys

import numpy as np
import torch
from stable_baselines3 import PPO, SAC, TD3

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "environments"))
import ppo_policy  # noqa: F401,E402  (PPO.load needs TanhMeanPolicy importable)


def sac_to_td3_actor(state):
    """SAC actor weights under the key names of the TD3 Actor that policy_node builds. The deterministic SAC action is
    tanh(mu(latent_pi(obs))), the same network as TD3's mu = Linear, ReLU, Linear, ReLU, Linear, Tanh; log_std is dropped.
    Only the two-hidden-layer [512, 256] actor of the A2 recipe is handled."""
    names = {"latent_pi.0": "mu.0", "latent_pi.2": "mu.2", "mu": "mu.4"}
    expected = {f"{old}.{p}" for old in names for p in ("weight", "bias")}
    assert {k for k in state if not k.startswith("log_std")} == expected, sorted(state)    # another architecture
    return {f"{new}.{p}": state[f"{old}.{p}"] for old, new in names.items() for p in ("weight", "bias")}


def ppo_to_td3_actor(state):
    """P28: PPO TanhMeanPolicy actor weights under the TD3 Actor's key names. The deterministic PPO action is
    TanhRescale(action_net.0(mlp_extractor.policy_net(obs))), and TanhRescale is policy_node's tanh and rescale, so the
    network is TD3's mu = Linear, ReLU, Linear, ReLU, Linear, Tanh. Takes the whole policy state_dict (the value
    network, log_std and the features extractor are dropped). Only the [512, 256] actor of the A2 recipe is handled."""
    names = {"mlp_extractor.policy_net.0": "mu.0", "mlp_extractor.policy_net.2": "mu.2", "action_net.0": "mu.4"}
    actor_keys = {k for k in state if k.startswith(("mlp_extractor.policy_net.", "action_net."))}
    assert actor_keys == {f"{old}.{p}" for old in names for p in ("weight", "bias")}, sorted(actor_keys)   # another architecture
    return {f"{new}.{p}": state[f"{old}.{p}"] for old, new in names.items() for p in ("weight", "bias")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--algo", choices=["td3", "sac", "ppo"], help="default: from the run's config.json, else td3")
    args = ap.parse_args()

    config = os.path.join(args.ckpt_dir, "config.json")
    algo = args.algo or (json.load(open(config))["args"].get("algo", "td3") if os.path.exists(config) else "td3")
    os.makedirs(args.out, exist_ok=True)
    model = {"td3": TD3, "sac": SAC, "ppo": PPO}[algo].load(os.path.join(args.ckpt_dir, f"run_{args.tag}"), device="cpu")
    if algo == "ppo":
        weights = ppo_to_td3_actor(model.policy.state_dict())
    else:
        actor = model.policy.actor.state_dict()
        weights = sac_to_td3_actor(actor) if algo == "sac" else actor
    torch.save(weights, os.path.join(args.out, "actor_weights.pt"))

    with open(os.path.join(args.ckpt_dir, f"norm_stats_{args.tag}.pkl"), "rb") as f:
        vec = pickle.load(f)
    np.savez(os.path.join(args.out, "norm_stats.npz"), mean=np.asarray(vec.obs_rms.mean, dtype=np.float64),
             var=np.asarray(vec.obs_rms.var, dtype=np.float64), clip_obs=np.float32(vec.clip_obs))
    print("exported", args.out)


if __name__ == "__main__":
    main()
