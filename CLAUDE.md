# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

Mapless navigation + obstacle avoidance with DRL (TD3 and SAC from stable-baselines3). Two halves that are linked only by a trained policy and a hand-duplicated observation/reward definition:

1. `python/` — train/evaluate policies in a custom MuJoCo gymnasium env (`Nav2D`).
2. `ros2_ws/` — ROS 2 Humble + Gazebo (`ros_gz`) simulation that deploys the trained policy on a differential-style robot with a 2D LiDAR.

Development happens inside the Dev Container (`.devcontainer/`, base `osrf/ros:humble-desktop-full`, GPU + X11 passthrough, `--network=host`). Python deps for training are in `requirements.txt` (UTF-16 encoded — re-encode before `pip install -r`, e.g. `iconv -f UTF-16 -t UTF-8 requirements.txt | pip install -r /dev/stdin`); a local `.venv/` is gitignored.

## Training / evaluating (python/)

There is no build, lint, or test-suite for this half — scripts are run directly.

- `nav2d.py` does `from model_creation import MakeEnv` and loads `environment_params.json` relative to itself, and `gym_*.py` / `test_*.py` do `import nav2d` / `from utils import ...`. **Run scripts with `python/environments` on the path** (cd there, or set `PYTHONPATH`). Note `test_TD3.py` builds `result_dir` from `os.getcwd()/python/environments`, so it expects to be run from the repo root with that dir on `PYTHONPATH`.
- Train: `python gym_TD3.py` / `python gym_SAC.py`. Training uses `SubprocVecEnv` with the `forkserver` start method (24 procs hard-coded in `gym_TD3.py`), so everything must stay under `if __name__ == "__main__"` and `nav2d` must be importable in subprocesses. Results (checkpoints `run_N`, `norm_stats_N.pkl`, TensorBoard logs) land under `python/environments/results/`, numbered `result_XXXXX`.
- Evaluate: `test_TD3.py` (SAC only has `test_SAC.ipynb`). `*.ipynb` files are early/experimental notebooks.
- `python/algorithms.py` is a from-scratch PyTorch TD3 (not used by the SB3 scripts).
- `utils.TensorBoardParser` aggregates mean/min/max curves across runs; `utils.AdvanceEnvCallback` drives obstacle-count curriculum from success rate.

## Architecture: Nav2D environment

- `model_creation.MakeEnv` builds the MuJoCo model programmatically (`MjSpec`) from `environment_params.json`: ground/walls, agent (slide-x, slide-y, hinge-yaw joints), goal, 360-ray LiDAR, and N primitive obstacles. Obstacle count is fixed at construction — changing `n_obstacles` means a new env.
- `nav2d.Nav2D` (registered as `Nav2D-v0` direct-velocity and `Nav2D-v1` delta-action; entry point `nav2d:Nav2D`) overrides `reset`/`reset_model`/`step`. Velocity commands are rotated into the world frame and written directly to `qvel` (no physics actuators), then scaled by `linear_scale=2`, `angular_scale=3`. Randomization of agent/goal/obstacle placement is done by writing `qpos` offsets relative to the compiled-in initial positions; `_set_agent_bound`/`_set_goal_bound` implement curriculum.
- Observation (27-dim with default 18 ray groups): `dx, dy, dgoal, cosθ, sinθ, cosψ, sinψ, v_lin, v_ang, lidar_0..17`. The 360 rays are min-pooled into `n_ray_groups`. `v_lin/v_ang` are the *previous commanded action*, not measured velocity. Index attributes (`obs_*_idx`) are generated dynamically in `_set_observation_space`.
- Reward switches on `min_dist >= d_safe` (goal-approach terms) vs. below it (obstacle-distance/alignment terms), plus sparse goal/collision terms, time penalty and action-difference penalty. Scales are passed via `reward_scale_options` from the training script (defaults in `nav2d.py` and `utils.py` differ from the training scripts — check which is actually in effect).

## Architecture: ROS 2 workspace (ros2_ws/src)

Build/run from `ros2_ws/` (inside the container):
```bash
colcon build --symlink-install            # build/, install/, log/ are gitignored
source install/setup.bash
ros2 launch agent_bringup launch_all.py world:=world_1.sdf   # Gazebo + agent + RViz + GUI
ros2 run drl_policy policy_node --ros-args -p model_name:=TD3_002
ros2 run drl_policy goal_sequence_server
colcon build --packages-select drl_policy && colcon test --packages-select drl_policy   # only ament flake8/pep257/copyright checks exist
```

Packages:
- `agent_bringup` — URDF/xacro, worlds (`world_1`, `world_2`, `empty_world`, `world_mt`), ros_gz bridge configs, `ros2_control` (diff-drive) vs. Gazebo-plugin control selected by `use_ros_control`, EKF (`robot_localization`) config. `launch_all.py` composes `launch_agent.py` + `launch_rviz.py` + `drl_gui`, and picks the spawn offset by world (`world_1` → -3.0, else -1.0); that offset is also passed to the GUI node and is the origin shift between odom and world coordinates.
- `drl_interfaces` — action definitions `NavigateToGoal` (single pose) and `NavigateToGoalSequence` (named path of waypoints).
- `drl_policy` — `policy_node` (action server `navigate_to_goal`; 50 Hz loop; loads SB3 `model.zip` + pickled `VecNormalize` `norm_stats.pkl` from `share/drl_policy/policy/<MODEL>/`; reads `/agent/odom` + `/agent/scan`, publishes `TwistStamped` on `/agent/cmd_vel`), `goal_sequence_server` (queues waypoints from `paths/*.json` and calls `navigate_to_goal`; records traversed paths to `<ws>/src/drl_policy/recorded_paths/<model>_<path>.json`), and thin clients.
- `drl_gui` — GUI node that sends point-to-point / path goals.
- `covariance_filter` — adds covariances to Gazebo IMU/LiDAR for the EKF; `rf2o_laser_odometry` — vendored C++ LiDAR odometry.
- `ros2_ws/scripts/visualize_path.py` — plots recorded paths; it reads `ros2_ws/scripts/recorded_paths/` (gitignored), so recorded files must be moved there from where the server saves them.

## Deploying a new policy (cross-cutting contract)

1. Copy the SB3 `model.zip` and matching `norm_stats.pkl` into `ros2_ws/src/drl_policy/policy/<TD3|SAC>_NNN/` (the prefix before `_` selects `TD3.load` vs `SAC.load`). `setup.py` globs `policy/**` and `paths/*` into the install share dir, so **rebuild** (`colcon build`, ideally `--symlink-install`) after adding files.
2. `policy_node.py` re-implements `Nav2D._get_obs` (including the LiDAR roll from (-π,π) to (0,2π) and the relative-bearing sign convention) and **hard-codes `n_ray_groups = 18`, `_obs_space_size = 27`**, `action_last` as the velocity observation, the same reward terms (recomputed in the node), and policy outputs in [0,1]/[-1,1] multiplied by the `max_lin_vel` (0.6) / `max_angular_vel` (0.9) params — these differ from the sim's `linear_scale=2` / `angular_scale=3`, so the robot is intentionally slower than in training. Any change to the observation layout, ray grouping, scales, or action mode in `nav2d.py` must be mirrored in `policy_node.py`, and policies trained on the old layout become incompatible.
3. Policies are trained with `VecNormalize`, so observations at inference must be normalized with the saved stats (`self.vec_norm`) before being fed to the actor.
