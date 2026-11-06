"""Replay a saved policy in the Nav2D env of the checked-out code and print its success, collision and timeout rates, to check that the code reproduces a trained policy.
Compare with the training-time success rate in TensorBoard. Nothing is written to the repo.
Usage: python/replay_check.py <result_id> <run> <direct|delta> <n_episodes> <n_envs>
"""
import os, sys, json
import numpy as np
ENV_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "environments")
sys.path.insert(0, ENV_DIR)
os.chdir(ENV_DIR)

from stable_baselines3 import TD3
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
from stable_baselines3.common.env_util import make_vec_env
import nav2d  # noqa

reward_scale = {"rew_dist_scale": 0.0, "rew_dist_approach_scale": 200.0, "rew_head_scale": 0.0,
                "rew_head_approach_scale": 200.0, "rew_obs_align_scale": 0.5, "rew_obs_dist_scale": 0.0,
                "rew_time": -0.5, "rew_act_diff": -0.5, "rew_goal_scale": 3000.0, "rew_obst_scale": -250.0}


def main():
    rid, run, mode, n_ep, n_envs = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
    env_id = "Nav2D-v0" if mode == "direct" else "Nav2D-v1"
    rdir = os.path.join(ENV_DIR, "results", "Nav2D_TD3_SB3_results", f"result_{rid}")
    env = make_vec_env(env_id=env_id, n_envs=n_envs, seed=73,
                       env_kwargs={"max_episode_steps": 2500, "is_eval": True,
                                   "reward_scale_options": reward_scale,
                                   "randomization_options": {"randomization_freq": 1},
                                   "obstacle_options": {"n_obstacles": 10}, "n_ray_groups": 18,
                                   "delta_bound_options": {"delta_linear": 0.05, "delta_angular": 0.05}},
                       vec_env_cls=SubprocVecEnv, vec_env_kwargs=dict(start_method="forkserver"))
    env.seed(73)
    env = VecNormalize.load(os.path.join(rdir, f"norm_stats_{run}.pkl"), env)
    env.training = False
    env.norm_reward = False
    env.venv.env_method("_set_agent_bound", 1.0)
    env.venv.env_method("_set_goal_bound", 1.0)
    model = TD3.load(os.path.join(rdir, f"run_{run}"), env=env)

    obs = env.reset()
    n_done = succ = coll = 0
    while n_done < n_ep:
        act, _ = model.predict(obs, deterministic=True)
        obs, _, dones, infos = env.step(act)
        for d, info in zip(dones, infos):
            if d:
                n_done += 1
                succ += int(info.get("is_success", False))
                coll += int(info.get("obstacle_cond", False))
    env.close()
    print(json.dumps({"result": rid, "run": run, "mode": mode, "episodes": n_done,
                      "success_pct": round(100 * succ / n_done, 2),
                      "collision_pct": round(100 * coll / n_done, 2),
                      "timeout_pct": round(100 * (n_done - succ - coll) / n_done, 2)}))


if __name__ == "__main__":
    main()
