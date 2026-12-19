"""Closed-loop probe of the A1 Final policies (a1_h_s101 to s103, 1500k): robot at rest, heading 0, previous action 0,
empty arena (no obstacles), goal on a grid of bearings 0 to 90 deg and distances 1, 2, 4, 6, 8 m, 600 steps (60 s).
Used in notes/a1_seed102_stall_20261108.md to check whether a seed stalls at the start for the goal alone (P14).

    .venv/bin/python python/probe_stall.py <out.json> [run folder names, default a1_h_s101 a1_h_s102 a1_h_s103]

Delta runs (config args action_mode delta) are probed in Nav2D-v1 with their own delta bound; the velocity command
starts from 0 as on the robot.

Goals farther than the arena are outside it, so results at 6 and 8 m end in the arena border and are not a test of
reaching the goal; the first action at rest (row field "first") and a path under 0.3 m (a true stall) are the readout.
"""
import json, os, sys, numpy as np
ENV = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'environments')    # was a fixed path, so a worktree probed the main checkout
OUT = os.path.abspath(sys.argv[1])    # before chdir, so a relative output path is relative to the caller
sys.path.insert(0, ENV); os.chdir(ENV)
import gymnasium as gym, nav2d  # noqa
from stable_baselines3 import PPO, SAC, TD3
import ppo_policy  # noqa: F401
from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv
import mujoco as mj
RES = os.path.join(ENV, 'results/Nav2D_TD3_SB3_p14')
out = {}
for run in sys.argv[2:] or ['a1_h_s101', 'a1_h_s102', 'a1_h_s103']:
    d = f'{RES}/{run}'; cfg = json.load(open(f'{d}/config.json'))
    mode, b = cfg['args'].get('action_mode', 'direct'), cfg['args'].get('delta_bound', 0.05)
    kw = {"max_episode_steps": cfg["max_episode_steps"], "is_eval": True, "reward_scale_options": cfg["reward"],
          "randomization_options": {"randomization_freq": 1}, "obstacle_options": {"n_obstacles": 0}, "n_ray_groups": 18,
          "delta_bound_options": {"delta_linear": b, "delta_angular": b, "delta_down": cfg['args'].get('delta_down', 0.0)},
          "info_pose": True, **cfg["env_kwargs"]}
    venv = DummyVecEnv([lambda: gym.make('Nav2D-v0' if mode == 'direct' else 'Nav2D-v1', **kw)])
    venv = VecNormalize.load(f'{d}/norm_stats_1500k.pkl', venv); venv.training = False; venv.norm_reward = False
    model = {'td3': TD3, 'sac': SAC, 'ppo': PPO}[cfg['args'].get('algo', 'td3')].load(f'{d}/run_1500k', env=venv)
    e = venv.venv.envs[0].unwrapped
    e._set_agent_bound(1.0); e._set_goal_bound(1.0)
    rows = []
    for bear in range(0, 91, 15):
        for D in (1.0, 2.0, 4.0, 6.0, 8.0):
            venv.reset()
            gx, gy = D*np.cos(np.radians(bear)), D*np.sin(np.radians(bear))
            q = e.data.qpos; q[0:2] = -np.array(e._agent_loc); q[2] = 0.0; q[3:5] = np.array([gx, gy]) - np.array(e._task_loc)
            e.data.qvel[:] = 0; e.action_last[:] = 0; e.cmd_applied = np.zeros(2); mj.mj_forward(e.model, e.data)
            obs = venv.normalize_obs(e._get_obs().copy()[None]); 
            first = None; path = 0.0; prev = np.array([0., 0.]); done_info = None
            for t in range(600):
                act, _ = model.predict(obs, deterministic=True)
                if first is None: first = act[0].round(3).tolist()
                o, r, dn, info = venv.step(act)
                xy = np.array(info[0]['agent_xy']); path += np.linalg.norm(xy - prev); prev = xy; obs = o
                if dn[0]:
                    done_info = ('success' if info[0].get('is_success') else 'collision' if info[0].get('obstacle_cond') else 'timeout'); break
            rows.append(dict(bear=bear, D=D, first=first, result=done_info or 'timeout', steps=t+1, path=round(path, 2)))
    out[run] = rows
    print(run, {r['result'] for r in rows}, 'timeouts:', sum(r['result'] == 'timeout' for r in rows), 'of', len(rows), flush=True)
json.dump(out, open(OUT, 'w'))
