"""Export a TD3 checkpoint to the files the ROS 2 policy_node loads (same format as X3_ROS2_ws/src/x3_drl_policy/policies/*):
actor_weights.pt (the actor's state_dict) and norm_stats.npz (observation mean, var and clip_obs of the VecNormalize stats).

    .venv/bin/python python/export_policy.py --ckpt-dir <dir> --tag 2000k --out <policies>/TD3_00911_2000
"""
import argparse, os, pickle

import numpy as np
import torch
from stable_baselines3 import TD3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    model = TD3.load(os.path.join(args.ckpt_dir, f"run_{args.tag}"), device="cpu")
    torch.save(model.policy.actor.state_dict(), os.path.join(args.out, "actor_weights.pt"))

    with open(os.path.join(args.ckpt_dir, f"norm_stats_{args.tag}.pkl"), "rb") as f:
        vec = pickle.load(f)
    np.savez(os.path.join(args.out, "norm_stats.npz"), mean=np.asarray(vec.obs_rms.mean, dtype=np.float64),
             var=np.asarray(vec.obs_rms.var, dtype=np.float64), clip_obs=np.float32(vec.clip_obs))
    print("exported", args.out)


if __name__ == "__main__":
    main()
