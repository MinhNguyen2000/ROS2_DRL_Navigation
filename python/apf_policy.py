"""APF planner of X3_ROS2_ws (src/x3_apf_planner/x3_apf_planner/apf_node.py) as a scripted policy for Nav2D.

The control law is a line-by-line port of apf_node's execute loop and _compute_apf_force, so gains tuned here mean the
same thing in Gazebo and on the robot:
    attraction  min(k_att * d_goal, att_cap) towards the goal, in the robot frame;
    repulsion   every LiDAR group closer than d_safe pushes away from its group centre with
                k_rep * (1/r - 1/d_safe) / r^2 (r floored at 0.05 m);
    command     v = clip(k_v * fx, 0, max_lin_vel), w = clip(k_w * atan2(fy, fx), +-max_angular_vel).

Differences from apf_node, all forced by the environment and none in the control law:
    - apf_node min-pools the raw scan itself; here the 18 groups come from Nav2D's observation (360 rays min-pooled into
      groups of 20). Nav2D's beams run clockwise from forward (policy_node's preprocess_scan flips the ROS scan into this
      "training beam order"), so Nav2D group g covers the clockwise angles 20g to 20g+20 deg. apf_node's group k covers
      the counter-clockwise angles 20k to 20k+20 deg, which is Nav2D group 17-k: the groups are reversed before use.
    - apf_node replaces returns at 0.20 m or less with range_max (rear antennae). Nav2D measures from the robot centre and
      ends the episode as a collision at 0.20 m, so such a return only appears on the terminal step; the mask is kept for
      faithfulness and has no effect on an episode's outcome.
    - Success, collision and timeout are decided by the environment (the same rules as the DRL selection), not by
      apf_node's goal_tolerance, obstacle_tolerance and goal_timeout, which are Gazebo benchmark rules.
"""
import numpy as np

# apf_node.py defaults (X3_ROS2_ws, unchanged since the package's first commit)
DEFAULT_GAINS = {"k_att": 10.0, "att_cap": 10.0, "k_rep": 0.30, "d_safe": 1.0, "k_v": 1.0, "k_w": 3.0}
TUNED_KEYS = tuple(DEFAULT_GAINS)
MAX_LIN_VEL = 0.5       # m/s, apf_node max_lin_vel (same limit as the A1 and A2 policies)
MAX_ANGULAR_VEL = 1.0   # rad/s, apf_node max_angular_vel
RANGE_MIN, RANGE_MAX = 0.13, 12.0   # Gazebo LiDAR range limits (x3_gazebo_properties.xacro), used by apf_node's clip
ANTENNAE = 0.20         # apf_node lidar_callback: returns at or below this are replaced by range_max


def apf_force(dx, dy, yaw, lidar_groups, gains):
    """apf_node._compute_apf_force: net force in the robot frame (x forward, y left).
    dx, dy: goal minus robot in the world frame; yaw: robot heading; lidar_groups: min-pooled ranges, group 0 forward."""
    c, s = np.cos(yaw), np.sin(yaw)
    dx_r = c * dx + s * dy
    dy_r = -s * dx + c * dy
    d_goal = np.sqrt(dx_r ** 2 + dy_r ** 2) + 1e-6

    att_mag = min(gains["k_att"] * d_goal, gains["att_cap"])
    fx = att_mag * (dx_r / d_goal)
    fy = att_mag * (dy_r / d_goal)

    raw = np.asarray(lidar_groups, dtype=np.float32).copy()
    raw = np.where(np.isfinite(raw) & (raw >= 0), raw, RANGE_MAX)    # MuJoCo rangefinders return -1 on no hit
    raw[raw <= ANTENNAE] = RANGE_MAX
    raw = np.clip(raw, RANGE_MIN, RANGE_MAX)

    n = len(raw)
    angles = (np.arange(n) + 0.5) * (2 * np.pi / n)
    mask = raw < gains["d_safe"]
    frx = fry = 0.0
    for r, th in zip(raw[mask], angles[mask]):
        r = max(float(r), 0.05)
        mag = gains["k_rep"] * (1.0 / r - 1.0 / gains["d_safe"]) * (1.0 / r ** 2)
        frx += mag * np.cos(th)
        fry += mag * np.sin(th)
    return fx - frx, fy - fry


def apf_command(fx, fy, gains):
    """apf_node execute_callback: force to (v [m/s], w [rad/s])."""
    v = np.clip(gains["k_v"] * fx, 0.0, MAX_LIN_VEL)
    w = np.clip(gains["k_w"] * np.arctan2(fy, fx if abs(fx) > 1e-6 else 1e-6), -MAX_ANGULAR_VEL, MAX_ANGULAR_VEL)
    return float(v), float(w)


class APFPolicy:
    """Scripted APF policy on Nav2D observations (direct action mode).

    idx: observation indices from the env (obs_dx_idx, obs_dy_idx, obs_c_theta_idx, obs_s_theta_idx, obs_lidar_0_idx);
    linear_scale, angular_scale: the env's m/s and rad/s for a normalized action of 1.
    lidar_noise: std [m] of Gaussian noise added to the LiDAR groups the planner sees (not to the env's collision check);
    rng: numpy Generator for that noise, one per env so the noise does not depend on the other envs."""

    def __init__(self, gains, idx, linear_scale, angular_scale, lidar_noise=0.0, rng=None):
        self.gains = {**DEFAULT_GAINS, **gains}
        self.idx = idx
        self.linear_scale, self.angular_scale = linear_scale, angular_scale
        self.lidar_noise = lidar_noise
        self.rng = rng if rng is not None else np.random.default_rng(0)

    def act(self, obs):
        i = self.idx
        dx, dy = float(obs[i["obs_dx_idx"]]), float(obs[i["obs_dy_idx"]])
        yaw = float(np.arctan2(obs[i["obs_s_theta_idx"]], obs[i["obs_c_theta_idx"]]))
        lidar = np.array(obs[i["obs_lidar_0_idx"]:], dtype=np.float32)[::-1]    # Nav2D clockwise -> apf_node ccw
        if self.lidar_noise > 0:
            lidar = lidar + self.rng.normal(0.0, self.lidar_noise, size=lidar.shape).astype(np.float32)
        v, w = apf_command(*apf_force(dx, dy, yaw, lidar, self.gains), self.gains)
        return np.array([v / self.linear_scale, w / self.angular_scale], dtype=np.float32)
