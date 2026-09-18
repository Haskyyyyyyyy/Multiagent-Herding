import gymnasium as gym
from gymnasium import spaces
import numpy as np
import math
from herdingrobot import DifferentialDriveRobot
import imageio as iio

try:
    import pygame
except ImportError:
    pygame = None

class HerdingSimEnv(gym.Env):
    def __init__(self, arena_length, arena_width, num_sheep, num_sheepdogs,
                 robot_distance_between_wheels, robot_wheel_radius, max_wheel_velocity,
                 initial_positions=None, goal_point=None, action_mode="wheel", attraction_factor=0.0,
                 min_sheep_count=None, use_center_of_mass_obs=None, 
                 cluster_std=0.6,  # 新增参数：羊群初始分布标准差
                 flock_attraction_strength=0.02, # Cohesion
                 flock_repulsion_strength=0.08   # Separation
                 ):
        """
        Initialize the simulation environment.

        Args:
            arena_length (float): Length of the arena (meters)
            arena_width (float): Width of the arena (meters)
            num_sheep (int): Number of sheep in the simulation
            num_sheepdogs (int): Number of sheepdogs in the simulation
            robot_distance_between_wheels (float): Distance between the wheels of the robots (meters)
            robot_wheel_radius (float): Radius of the wheels of the robots (meters)
            max_wheel_velocity (float): Maximum velocity of the wheels of the robots (meters/second)
            initial_positions (List[List[float]]): Initial positions of the robots in the simulation. [x, y, theta].
            goal_point (List[float]): Goal point for the sheep herd to reach [x, y]
            action_mode (str): Action mode for the sheep-dogs. Options: "wheel" or "vector" or "point" or "multi".
            attraction_factor (float): Attraction factor for the sheep to move towards the goal point. Must be between 0 and 1.
            min_sheep_count (int): Minimum number of sheep active in any episode. Defaults to num_sheep when None.
            use_center_of_mass_obs (bool): If True, observation includes sheep herd center of mass instead of individual sheep states.
            cluster_std (float): Standard deviation (meters) of initial sheep spread around the sampled cluster center.
            flock_attraction_strength (float): Strength of cohesion (attraction to neighbors).
            flock_repulsion_strength (float): Strength of separation (repulsion from neighbors).

        """
        super(HerdingSimEnv, self).__init__()
        # 与原仓库差异说明：
        # 1. 增加 min_sheep_count / use_center_of_mass_obs，可在多羊场景下动态裁剪羊数量并改成质心观测，方便和单羊训练对齐。
        # 2. 下面一系列 flocking/质心工具方法（_sample_active_sheep_count、_ensure_sheep_outside_goal 等）均是为多羊集群引入的行为控制和初始状态约束，原仓库未包含。
        # 3. self.last_reward_breakdown 及相关逻辑用于把奖励拆解给日志脚本使用，同样是新加的监控字段。
        self.arena_length = arena_length
        self.arena_width = arena_width
        self.num_sheep = num_sheep
        self.num_sheepdogs = num_sheepdogs
        self.distance_between_wheels = robot_distance_between_wheels
        self.wheel_radius = robot_wheel_radius
        self.max_wheel_velocity = max_wheel_velocity
        self.attraction_factor = attraction_factor
        self.cluster_std = max(0.01, float(cluster_std))
        self.initial_sheep_min_spacing = 0.52
        self.initial_sheep_spacing_attempts = 120
        self.initial_cluster_spread_gain = 0.060
        self.initial_radial_jitter_scale = 0.22
        self.initial_spacing_relax_iters = 14
        # 新增：允许在多羊场景中限制最少参与的羊数量，避免每次都满编出场。
        self.min_sheep_count = min_sheep_count if min_sheep_count is not None else num_sheep
        self.min_sheep_count = max(1, min(self.min_sheep_count, self.num_sheep))
        # 新增：提供一个开关，把原仓库单羊的观测接口替换为羊群质心，便于延续原奖励刻度。
        if use_center_of_mass_obs is None:
            self.use_center_of_mass_obs = self.num_sheep > 1 and action_mode != "multi"
        else:
            self.use_center_of_mass_obs = use_center_of_mass_obs if action_mode != "multi" else False
        # 新增：多羊时按最小/最大数量随机采样，确保 reset 后羊数有弹性。
        self.active_sheep_count = self._sample_active_sheep_count() if self.num_sheep > 0 else 0
        self.num_outliers = 0
        self.num_outlier_groups = 0
        self.outlier_group_sizes = []

        # Action and observation space
        # Action space is wheel velocities for sheep-dogs if action_mode is "wheel"
        self.action_mode = action_mode
        if action_mode == "wheel":
            self.action_space = spaces.Box(low=-1, high=1, 
                                        shape=(num_sheepdogs * 2,), dtype=np.float32)
        # Action space is the desired vector for sheep-dogs if action_mode is "vector"
        elif action_mode == "vector":
            self.action_space = spaces.Box(low=-1, high=1, 
                                        shape=(num_sheepdogs * 2,), dtype=np.float32)
        # Action space is the desired point for sheep-dogs if action_mode is "point"
        elif action_mode == "point":
            self.action_space = spaces.Box(low=-1, high=1, 
                                        shape=(num_sheepdogs * 2,), dtype=np.float32)
        # Action space is the desired point for individual sheep-dogs if action_mode is "multi"
        # This mode uses a single sheep and a single sheep-dog trained model with multiple sheep-dogs and sheep
        # At present the env is configured to use the point model for controlling the individual sheep-dogs
        elif action_mode == "multi":
            self.action_space = spaces.Box(low=-1, high=1, 
                                        shape=(1 * 2,), dtype=np.float32)
            self.active_sheep_count = 1
        
        self.flock_feature_dim = 0
        # 观测空间也做了改造：支持直接输出羊群统计特征（原仓库只有逐羊状态），以便保持维度常数。
        # Observation space is positions and orientations of all robots plus the goal point
        if self.action_mode == "wheel" or self.action_mode == "vector":
            if self.use_center_of_mass_obs:
                self.flock_feature_dim = 7  # gcm_x, gcm_y, mean_radius, std_radius, cov_xx, cov_xy, cov_yy
                obs_dim = (num_sheepdogs * 2) + self.flock_feature_dim + 2  # dogs (x,y) + flock statistics + goal (x,y)
            else:
                obs_dim = ((num_sheep + num_sheepdogs) * 2) + 2
            self.observation_space = spaces.Box(low=-1, high=1,
                                                shape=(obs_dim,), dtype=np.float32)
        elif self.action_mode == "point":
            if self.use_center_of_mass_obs:
                # 7 original (gcm, rad, cov) + 2 (furthest_rel)
                self.flock_feature_dim = 9
                # Dogs(2*N) + Features(9) + Goal(2) + Nearest_to_Dog_Rel(2*N)
                obs_dim = (num_sheepdogs * 2) + self.flock_feature_dim + 2 + (num_sheepdogs * 2)
            else:
                obs_dim = ((num_sheep + num_sheepdogs) * 2) + 2
            self.observation_space = spaces.Box(low=-1, high=1,
                                                shape=(obs_dim,), dtype=np.float32)
        elif self.action_mode == "multi":
            # when action mode is multi, the env is configured as a single-dog, single-sheep env
            self.observation_space = spaces.Box(low=-1, high=1, 
                                                shape=((1 + 1)*2 + 2,), dtype=np.float32)
            self.action_count = 0 # counter to keep track of the number of sheep-dogs that have taken their actions
            self.farthest_sheep = None # a list to keep track of the sheep farthest from the goal point 

        # self.observation_space = spaces.Box(low=-1, high=1, 
                                            # shape=(num_sheep + num_sheepdogs + 1, 3), dtype=np.float32)

        # Convert to pygame units (pixels)
        self.scale_factor = 51.2  # 1 meter = 51.2 pixels, adjust as needed (result must be divisible by 16 to maintain compatibility with video codecs)
        self.arena_length_px = self.arena_length * self.scale_factor
        self.arena_width_px = self.arena_width * self.scale_factor

        # save the frames at each step for future rendering
        self.frames = []

        # set max number of steps for each episode
        self.curr_iter = 0
        self.MAX_STEPS = 500

        # simulation parameters
        # these are hardcoded parameters that define the behavior of the sheep
        self.max_sheep_wheel_vel = max_wheel_velocity # match sheep top speed to dogs for consistent chase dynamics
        # Use parameters from boid_new / new-boid to match the standalone boid model
        self.flock_dt = 0.05
        
        # --- Threat-aware sheep dynamics ---
        # Low threat: loose grazing / browsing with weak cohesion.
        # High threat: stronger local grouping, alignment, and faster escape.
        self.flock_perception_dist = 2.2
        self.flock_threat_perception_dist = 5.2
        self.flock_fov_deg = 235.0
        self.flock_separation_strength = 0.044
        self.flock_cohesion_strength = 0.50
        self.flock_alignment_strength = 0.15
        self.flock_relaxed_cohesion_scale = 0.32
        self.flock_threat_cohesion_scale = 4.40
        self.flock_relaxed_alignment_scale = 0.35
        self.flock_threat_alignment_scale = 2.75
        self.flock_threat_centering_strength = 0.22
        self.flock_threat_core_radius = 3.4
        self.flock_threat_core_deadzone = 0.65
        self.flock_threat_core_max_pull = 6.2
        self.flock_threat_group_retention_strength = 0.30
        self.flock_threat_group_retention_radius = 2.8
        self.flock_relaxed_group_retention_strength = 0.060
        self.flock_relaxed_group_retention_radius = 2.65
        self.flock_relaxed_group_retention_max_pull = 2.2
        self.flock_social_alert_radius = 2.8
        self.flock_social_threat_gain = 0.65
        self.flock_pressure_wave_radius = 3.45
        self.flock_pressure_wave_gain = 0.75
        self.flock_pressure_alignment_gain = 1.55
        self.flock_pressure_escape_strength = 0.05
        self.flock_pressure_away_strength = 0.26

        # 1. Edge/Line Tension Mechanism
        self.flock_edge_neighbor_threshold = 3  # Neighbors count below which is considered "Edge"
        self.flock_edge_cohesion_multiplier = 7.0 # Mostly active under threat, not during grazing
        
        # 2. Non-linear Threat Response (Dog Repulsion)
        self.flock_panic_dist = 1.18
        self.flock_alert_dist = 4.1
        self.flock_dog_panic_strength = 5.7
        self.flock_dog_alert_strength = 2.7
        self.flock_dog_fear_decay = 1.10

        self.flock_relaxed_max_speed = 0.024
        self.flock_flee_max_speed = 0.13
        self.flock_threat_accel_cap = 1.35
        self.flock_threat_speed_trait_gain = 0.32
        self.flock_grazing_max_speed = 0.011
        self.flock_damping_relaxed = 1.35
        self.flock_damping_threat = 0.32
        self.flock_damping_coeff = self.flock_damping_relaxed
        self.flock_max_speed = self.flock_flee_max_speed
        self.flock_quiet_force_eps = 0.05     # Quiet Force Epsilon
        self.flock_dt = 0.05
        self.flock_wander_strength = 0.010
        self.flock_relaxed_cruise_speed = 0.0055
        self.flock_grazing_cruise_speed = 0.0025
        self.flock_noise_strength_relaxed = 0.009
        self.flock_noise_strength_threat = 0.024
        self.flock_grazing_enter_prob = 0.035
        self.flock_grazing_min_steps = 18
        self.flock_grazing_max_steps = 70
        
        # Legacy parameters (kept for compatibility but unused in new logic)
        self.flock_desired_distance = 0.7
        self.flock_attraction_strength = flock_attraction_strength
        self.flock_repulsion_strength = flock_repulsion_strength
        self.flock_hard_repulsion_strength = 0.5
        self.flock_hard_repulsion_dist = 0.3
        self.flock_dog_repulsion_strength = 0.18
        self.flock_dog_repulsion_dist = 1.5
        
        # gcm cohesion and shared-escape are not used in the boid_new dynamics
        self.flock_gcm_cohesion_strength = 0.0
        self.flock_shared_escape_strength = 0.0

        # 记录每只羊的平面速度向量，供势场积分使用
        self.sheep_velocities = np.zeros((self.num_sheep, 2), dtype=np.float32)
        self.sheep_grazing_timer = np.zeros(self.num_sheep, dtype=np.int32)
        self.sheep_wander_heading = np.random.uniform(-np.pi, np.pi, self.num_sheep).astype(np.float32)

        # arena parameters
        self.point_dist = 0.1 # distance between the point that is controlled using the vector headings on the robot and the center of the robot
        self.arena_threshold = 0.5 # distance from the boundary at which the sheep will start moving away from the boundary
        self.arena_rep = 1.0 # repulsion force from the boundary

    # generate random initial positions within the arena if not provided
        self.initial_positions = initial_positions
        if self.initial_positions is None:
            # We delay robot Init to reset() usually, but here we can init placeholder or just self.robots
            pass 
            # In legacy code, robots were inited here. 
            # But since reset() does it, we might be fine? 
            # NO, methods like render might be called before reset? Unlikely for RL loop.
        
    # set goal point parameters for the sheep herd
        self.goal_tolreance = 2.5 
        self.goal_point = goal_point
        if self.goal_point: self.goal = True 
        else: self.goal = False
        
        if self.goal_point is None:
            goal_x = np.random.uniform(self.arena_threshold + self.goal_tolreance, self.arena_length - self.arena_threshold - self.goal_tolreance)
            goal_y = np.random.uniform(self.arena_threshold + self.goal_tolreance, self.arena_width - self.arena_threshold - self.goal_tolreance)
            self.goal_point = [goal_x, goal_y]

        # Init breakdown
        self.last_reward_breakdown = {
            "time_penalty": 0.0,
            "success_bonus": 0.0,
            "truncated_penalty": 0.0,
            "goal_zone_bonus": 0.0,
            "progress_bonus": 0.0,
            "progress_penalty": 0.0,
            "dog_gcm_bonus": 0.0,
            "dog_gcm_penalty": 0.0,
            "partial_completion_bonus": 0.0,
            "partial_threshold_bonus": 0.0,
            "total": 0.0,
        }
        
        self.active_sheep_count = self.num_sheep
        self.gcm = None 
        # End of Init

    def reset(self, seed=None, options=None):
        if seed is not None:
             np.random.seed(seed)
             
        # Handle options. Legacy callers pass num_outliers as individual
        # sheep. New eval callers may pass outlier groups and group sizes.
        self.num_outliers = 0
        self.num_outlier_groups = 0
        self.outlier_group_sizes = []
        if options is not None:
             if "outlier_group_sizes" in options and options["outlier_group_sizes"] is not None:
                 self.outlier_group_sizes = [
                     int(max(1, min(8, int(x)))) for x in list(options["outlier_group_sizes"])
                 ]
                 self.num_outlier_groups = len(self.outlier_group_sizes)
                 self.num_outliers = int(sum(self.outlier_group_sizes))
             elif "num_outlier_groups" in options and int(options.get("num_outlier_groups") or 0) > 0:
                 self.num_outlier_groups = int(options.get("num_outlier_groups") or 0)
                 size_min = int(max(1, min(8, int(options.get("outlier_group_size_min", 1)))))
                 size_max = int(max(size_min, min(8, int(options.get("outlier_group_size_max", 8)))))
                 self.outlier_group_sizes = [
                     int(np.random.randint(size_min, size_max + 1))
                     for _ in range(self.num_outlier_groups)
                 ]
                 self.num_outliers = int(sum(self.outlier_group_sizes))
             elif "num_outliers" in options:
                 self.num_outliers = int(options["num_outliers"])
             
        self.active_sheep_count = self._sample_active_sheep_count() # Determine how many sheep are active
        
        # If active_sheep_count < num_outliers, cap outliers while keeping a
        # main flock whenever possible.
        max_outliers = max(0, self.active_sheep_count - 5)
        if self.num_outlier_groups > 0:
            max_outliers = max(self.num_outlier_groups, max_outliers)
            max_outliers = min(max_outliers, max(0, self.active_sheep_count - 1))
            while sum(self.outlier_group_sizes) > max_outliers and self.outlier_group_sizes:
                idx = int(np.argmax(self.outlier_group_sizes))
                if self.outlier_group_sizes[idx] > 1:
                    self.outlier_group_sizes[idx] -= 1
                else:
                    break
            self.outlier_group_sizes = [s for s in self.outlier_group_sizes if s > 0]
            self.num_outlier_groups = len(self.outlier_group_sizes)
            self.num_outliers = int(sum(self.outlier_group_sizes))
        elif self.num_outliers > self.active_sheep_count:
            self.num_outliers = max(0, self.active_sheep_count - 5) # Keep at least 5 in main flock if possible
            
        sampled_positions = self._generate_initial_positions()
        self.robots = self.init_robots(sampled_positions)

        self._ensure_sheep_outside_goal()
        self._relax_initial_sheep_spacing()
        self._ensure_sheep_outside_goal()
        self._relax_initial_sheep_spacing()
        self._reset_sheep_velocities()
        self._sample_sheep_traits() # Sample individual traits

        self.flock_panic_dist = 1.18          # Panic zone radius; keep synced with threat-aware dynamics.

        # if using multi action mode, initialize the farthest sheep list
        if self.action_mode == "multi":
            # the farthest sheep list contains the index of the sheep farthest from the goal point in self.robots
            # sort the sheep based on the distance from the goal point
            self.farthest_sheep = []
            for i in range(num_sheepdogs, len(self.robots)):
                x, y, _ = self.robots[i].get_state()
                dist = np.linalg.norm(np.array([x, y]) - np.array(self.goal_point))
                self.farthest_sheep.append((dist, i))
            self.farthest_sheep.sort(reverse=True)
            # remove the distance information from the list
            self.farthest_sheep = [i for _, i in self.farthest_sheep]

        self.prev_sheepdog_position = None
        self.prev_sheep_position = None
        self.gcm = self._get_center_of_mass()
        self._capture_dog_gcm_distances()
        # 新增：预先计算质心，供观测、奖励与渲染在 reset 之后立即使用。

        self.targeted = None # a list to keep track of sheep targeted by the sheep-dogs for herding in multi action mode
        self._reset_reward_breakdown()
        self.prev_gcm_dist = 0.0
        # 调整奖励缩放，降低噪声并为部分完成提供更平滑的正反馈。
        self.progress_scaling_factor = 10.0
        self.progress_epsilon = 0.002
        self.in_goal_zone = False
        self.dog_gcm_scaling_factor = 5.0
        self.dog_gcm_epsilon = 0.001
        self.prev_dog_to_gcm_dists = np.zeros(self.num_sheepdogs, dtype=np.float32)
        self.time_step_penalty = -1.0
        self.truncated_penalty_value = -20.0
        self.partial_completion_weight = 200.0
        self.partial_completion_threshold = 0.6

        # Prepare valid observations
        if self.action_mode != "multi":
            obs = self.get_observations()
            obs = self.normalize_observation(obs)
            obs = self.unpack_observation(obs, remove_orientation=True)
        else:
            obs = np.zeros(1)

        info = {"reward_breakdown": self.last_reward_breakdown.copy()}
        return obs, info

    def init_robots(self, initial_positions):
        robots = []
        for idx, pos in enumerate(initial_positions):
            robot = DifferentialDriveRobot(pos, self.distance_between_wheels, self.wheel_radius)
            if idx >= self.num_sheepdogs:
                robot.prev_velocity = np.array([0.0, 0.0])
            robots.append(robot)
        return robots

    def _reset_reward_breakdown(self):
        # 新增：用于回传奖励拆解给 rollout/test 记录，原仓库没有 info 字段统计。
        self.last_reward_breakdown = {
            "time_penalty": 0.0,
            "success_bonus": 0.0,
            "truncated_penalty": 0.0,
            "goal_zone_bonus": 0.0,
            "progress_bonus": 0.0,
            "progress_penalty": 0.0,
            "dog_gcm_bonus": 0.0,
            "dog_gcm_penalty": 0.0,
            "partial_completion_bonus": 0.0,
            "partial_threshold_bonus": 0.0,
            "total": 0.0,
        }

    # 新增：多羊情况下随机激活羊的数量，让样本更具多样性。
    def _sample_active_sheep_count(self):
        if self.min_sheep_count >= self.num_sheep:
            return self.num_sheep
        return np.random.randint(self.min_sheep_count, self.num_sheep + 1)

    def _reset_sheep_velocities(self):
        self.sheep_velocities = np.zeros((self.num_sheep, 2), dtype=np.float32)
        self.sheep_grazing_timer = np.zeros(self.num_sheep, dtype=np.int32)
        self.sheep_wander_heading = np.random.uniform(-np.pi, np.pi, self.num_sheep).astype(np.float32)
        active = self.active_sheep_count if hasattr(self, "active_sheep_count") else self.num_sheep
        for slot in range(active):
            self.sheep_velocities[slot] = np.random.uniform(-0.010, 0.010, size=2)
            if np.random.rand() < 0.25:
                self.sheep_grazing_timer[slot] = np.random.randint(
                    self.flock_grazing_min_steps,
                    self.flock_grazing_max_steps + 1,
                )

    def _capture_dog_gcm_distances(self):
        if self.num_sheepdogs == 0:
            self.prev_dog_to_gcm_dists = np.zeros(0, dtype=np.float32)
            return
        gcm = self.gcm if self.gcm is not None else self._get_center_of_mass()
        dists = []
        for idx in range(self.num_sheepdogs):
            x, y, _ = self.robots[idx].get_state()
            dists.append(np.linalg.norm(np.array([x, y]) - gcm))
        self.prev_dog_to_gcm_dists = np.array(dists, dtype=np.float32)

    def _dog_to_gcm_distances(self, gcm):
        if self.num_sheepdogs == 0:
            return np.zeros(0, dtype=np.float32)
        dists = []
        for idx in range(self.num_sheepdogs):
            x, y, _ = self.robots[idx].get_state()
            dists.append(np.linalg.norm(np.array([x, y]) - gcm))
        return np.array(dists, dtype=np.float32)

    # 新增：为了让多羊初始分布更贴近真实羊群，这里先采样集群中心再散布各羊，原仓库直接均匀采样。
    def _generate_initial_positions(self):
        positions = []
        # place sheepdogs anywhere within arena bounds
        for _ in range(self.num_sheepdogs):
            x = np.random.uniform(self.arena_threshold, self.arena_length - self.arena_threshold)
            y = np.random.uniform(self.arena_threshold, self.arena_width - self.arena_threshold)
            theta = np.random.uniform(-np.pi, np.pi)
            positions.append([x, y, theta])

        cluster_center = self._sample_cluster_center()

        # Handle Outliers Logic for Curriculum Phase 2
        outliers_count = 0
        if hasattr(self, "num_outliers"):
            # Ensure we don't exceed active sheep count
            active = self.active_sheep_count if hasattr(self, "active_sheep_count") else self.num_sheep
            outliers_count = min(self.num_outliers, active)
        
        active = self.active_sheep_count if hasattr(self, "active_sheep_count") else self.num_sheep
        main_flock_count = active - outliers_count

        # 1. Place Main Flock (Clustered, but not overlapping)
        main_positions = []
        for flock_slot in range(main_flock_count):
            x, y = self._sample_sheep_position(
                cluster_center,
                placed_positions=main_positions,
                flock_count=main_flock_count,
                flock_slot=flock_slot,
            )
            main_positions.append(np.array([x, y], dtype=np.float32))
            theta = np.random.uniform(-np.pi, np.pi)
            positions.append([x, y, theta])
            
        # 2. Place Outliers. Legacy episodes scatter individual outliers; new
        # group-aware eval episodes place small outlier clusters.
        group_sizes = list(getattr(self, "outlier_group_sizes", []))
        if group_sizes:
            group_centers = []
            for group_size in group_sizes:
                group_center = self._sample_outlier_group_center(cluster_center, group_centers)
                group_centers.append(group_center)
                placed_group = []
                group_std = 0.08 if int(group_size) <= 1 else 0.18
                for member in range(int(group_size)):
                    if int(group_size) == 1:
                        pos = group_center.copy()
                    else:
                        pos = self._sample_sheep_position(
                            group_center,
                            placed_positions=placed_group,
                            flock_count=int(group_size),
                            flock_slot=member,
                        )
                        pos = group_center + 0.45 * (pos - group_center) + np.random.normal(0.0, group_std, size=2)
                        pos[0] = np.clip(pos[0], self.arena_threshold, self.arena_length - self.arena_threshold)
                        pos[1] = np.clip(pos[1], self.arena_threshold, self.arena_width - self.arena_threshold)
                    placed_group.append(np.array(pos, dtype=np.float32))
                    positions.append([pos[0], pos[1], np.random.uniform(-np.pi, np.pi)])
        else:
            for _ in range(outliers_count):
                # Try to place far from cluster center (> 5m ideally)
                best_pos = np.array([0, 0])
                best_dist = -1.0
                for _ in range(20):
                    ox = np.random.uniform(self.arena_threshold, self.arena_length - self.arena_threshold)
                    oy = np.random.uniform(self.arena_threshold, self.arena_width - self.arena_threshold)
                    dist = np.linalg.norm(np.array([ox, oy]) - cluster_center)
                    if dist > best_dist:
                        best_dist = dist
                        best_pos = np.array([ox, oy])
                
                positions.append([best_pos[0], best_pos[1], np.random.uniform(-np.pi, np.pi)])

        # 3. Fill inactive slots (Standard cluster placement, ignored by physics/render)
        remaining = self.num_sheep - active
        for _ in range(remaining):
            x, y = self._sample_sheep_position(cluster_center)
            theta = np.random.uniform(-np.pi, np.pi)
            positions.append([x, y, theta])

        return positions
        
    def _sample_outlier_position(self, cluster_center):
        # Generate outlier at distance [outlier_dist_min, outlier_dist_max] from center
        # Default range: 8.0 to 12.0 meters away from center
        dist_min = 6.0
        dist_max = 12.0
        
        for _ in range(50):
            angle = np.random.uniform(-np.pi, np.pi)
            dist = np.random.uniform(dist_min, dist_max)
            offset = np.array([np.cos(angle), np.sin(angle)]) * dist
            candidate = cluster_center + offset
            
            # Check bounds
            if (candidate[0] > self.arena_threshold and 
                candidate[0] < self.arena_length - self.arena_threshold and
                candidate[1] > self.arena_threshold and 
                candidate[1] < self.arena_width - self.arena_threshold):
                return candidate
                
        # Fallback to random position in arena far from goal
        return self._sample_cluster_center() # Just pick another random center

    def _sample_outlier_group_center(self, cluster_center, existing_centers):
        arena_min = float(min(self.arena_length, self.arena_width))
        dist_min = max(4.0, 0.28 * arena_min)
        dist_max = max(dist_min + 0.8, 0.46 * arena_min)
        best = None
        best_score = -1.0
        for _ in range(80):
            angle = np.random.uniform(-np.pi, np.pi)
            dist = np.random.uniform(dist_min, dist_max)
            candidate = cluster_center + np.array([np.cos(angle), np.sin(angle)]) * dist
            if not (
                self.arena_threshold < candidate[0] < self.arena_length - self.arena_threshold
                and self.arena_threshold < candidate[1] < self.arena_width - self.arena_threshold
            ):
                candidate[0] = np.clip(candidate[0], self.arena_threshold, self.arena_length - self.arena_threshold)
                candidate[1] = np.clip(candidate[1], self.arena_threshold, self.arena_width - self.arena_threshold)
            sep_score = float(np.linalg.norm(candidate - cluster_center))
            if existing_centers:
                sep_score += min(float(np.linalg.norm(candidate - c)) for c in existing_centers)
            if sep_score > best_score:
                best_score = sep_score
                best = candidate.copy()
        if best is None:
            best = self._sample_outlier_position(cluster_center)
        return np.asarray(best, dtype=np.float32)

    def _sample_cluster_center(self):
        # 新增：随机采样羊群中心时避开目标点，确保起始状态不过近。
        margin = self.goal_tolreance + 1.0 if hasattr(self, "goal_tolreance") else 3.0
        for _ in range(100):
            x = np.random.uniform(self.arena_threshold + 1.0, self.arena_length - self.arena_threshold - 1.0)
            y = np.random.uniform(self.arena_threshold + 1.0, self.arena_width - self.arena_threshold - 1.0)
            point = np.array([x, y])
            if hasattr(self, "goal_point") and self.goal_point is not None:
                if np.linalg.norm(point - np.array(self.goal_point)) > margin:
                    return point
            else:
                return point
        return np.array([self.arena_length / 2.0, self.arena_width / 2.0])

    def _initial_cluster_std(self, flock_count):
        extra = self.initial_cluster_spread_gain * np.sqrt(max(float(flock_count) - 10.0, 0.0))
        return self.cluster_std + extra

    def _sample_sheep_position(self, cluster_center, placed_positions=None, flock_count=None, flock_slot=None):
        placed_positions = [] if placed_positions is None else placed_positions
        count = int(flock_count) if flock_count is not None else max(1, len(placed_positions) + 1)
        sample_std = self._initial_cluster_std(count)
        min_spacing = float(self.initial_sheep_min_spacing)
        attempts = int(self.initial_sheep_spacing_attempts)
        best_candidate = None
        best_min_dist = -1.0

        for attempt in range(max(1, attempts)):
            offset = np.random.normal(0.0, sample_std, size=2)
            if flock_slot is not None and count > 1:
                # A tiny polar scaffold keeps reset positions from clumping,
                # while the Gaussian term preserves natural variation.
                angle = (
                    2.0 * np.pi * (float(flock_slot) / float(count))
                    + np.random.normal(0.0, 0.22)
                )
                ring_ratio = math.sqrt((float(flock_slot) + 0.5) / float(count))
                radial = sample_std * float(self.initial_radial_jitter_scale) * ring_ratio
                offset += radial * np.array([np.cos(angle), np.sin(angle)], dtype=np.float32)
            candidate = cluster_center + offset
            candidate[0] = np.clip(candidate[0], self.arena_threshold, self.arena_length - self.arena_threshold)
            candidate[1] = np.clip(candidate[1], self.arena_threshold, self.arena_width - self.arena_threshold)

            if not placed_positions:
                return candidate

            placed = np.asarray(placed_positions, dtype=np.float32)
            nearest = float(np.min(np.linalg.norm(placed - candidate[None, :], axis=1)))
            if nearest > best_min_dist:
                best_min_dist = nearest
                best_candidate = candidate.copy()

            relaxed_spacing = min_spacing * (0.88 if attempt > attempts * 0.65 else 1.0)
            if nearest >= relaxed_spacing:
                return candidate

        return best_candidate if best_candidate is not None else cluster_center.copy()

    def _get_active_sheep_indices(self):
        # 新增：配合动态羊数量，只遍历实际参与的羊编号。
        return list(range(self.num_sheepdogs, self.num_sheepdogs + self.active_sheep_count))

    # 新增：显式计算羊群质心供观测/奖励复用，是把多羊问题等价成单点的核心改动。
    def _get_center_of_mass(self):
        """Compute herd center-of-mass; fall back to goal or arena midpoint when no sheep are active."""
        indices = self._get_active_sheep_indices()
        if not indices:
            return np.array(self.goal_point if self.goal_point is not None else [self.arena_length / 2.0, self.arena_width / 2.0])
        positions = []
        for idx in indices:
            x, y, _ = self.robots[idx].get_state()
            positions.append([x, y])
        return np.mean(positions, axis=0)

    def _collect_flock_features(self):
        """Summarize herd geometry with constant-size statistics."""
        indices = self._get_active_sheep_indices()
        if not indices:
            fallback = np.array(self.goal_point if self.goal_point is not None else [self.arena_length / 2.0, self.arena_width / 2.0])
            self.gcm = fallback
            return np.array([fallback[0], fallback[1], 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)

        positions = []
        for idx in indices:
            x, y, _ = self.robots[idx].get_state()
            positions.append([x, y])
        positions = np.array(positions, dtype=np.float32)

        gcm = np.mean(positions, axis=0)
        self.gcm = gcm
        centered = positions - gcm
        radii = np.linalg.norm(centered, axis=1)
        mean_radius = float(np.mean(radii)) if radii.size else 0.0
        std_radius = float(np.std(radii)) if radii.size else 0.0

        if len(indices) > 1:
            covariance = np.cov(centered, rowvar=False, bias=True)
        else:
            covariance = np.zeros((2, 2), dtype=np.float32)

        # Find furthest agent from GCM (Key for "Collecting" behavior)
        max_idx = np.argmax(radii) if radii.size else 0
        furthest_rel = centered[max_idx] if centered.shape[0] > 0 else np.zeros(2)

        features = np.array([
            float(gcm[0]),
            float(gcm[1]),
            mean_radius,
            std_radius,
            float(covariance[0, 0]),
            float(covariance[0, 1]),
            float(covariance[1, 1]),
            float(furthest_rel[0]), # Furthest sheep X rel to GCM
            float(furthest_rel[1]), # Furthest sheep Y rel to GCM
        ], dtype=np.float32)

        return features

    def _ensure_sheep_outside_goal(self):
        if self.goal_point is None:
            return
        indices = self._get_active_sheep_indices()
        goal = np.array(self.goal_point)
        min_dist = self.goal_tolreance + 0.5
        for idx in indices:
            x, y, theta = self.robots[idx].get_state()
            pos = np.array([x, y])
            dist = np.linalg.norm(pos - goal)
            if dist <= min_dist:
                # 与原仓库不同：如果羊群初始化时在目标区附近，就强制挪开，避免多羊情况下开局直接完成任务。
                direction = pos - goal
                if np.linalg.norm(direction) < 1e-6:
                    direction = np.random.uniform(-1.0, 1.0, size=2)
                direction = direction / np.linalg.norm(direction)
                new_pos = goal + direction * (min_dist + 0.2)
                new_pos[0] = np.clip(new_pos[0], self.arena_threshold, self.arena_length - self.arena_threshold)
                new_pos[1] = np.clip(new_pos[1], self.arena_threshold, self.arena_width - self.arena_threshold)
                self.robots[idx].x = new_pos[0]
                self.robots[idx].y = new_pos[1]
                self.robots[idx].theta = np.arctan2(direction[1], direction[0])

    def _relax_initial_sheep_spacing(self):
        """Resolve overly close reset positions without changing flock dynamics."""
        if not hasattr(self, "robots"):
            return
        indices = self._get_active_sheep_indices()
        if len(indices) < 2:
            return

        min_spacing = float(self.initial_sheep_min_spacing)
        for _ in range(int(self.initial_spacing_relax_iters)):
            moved = False
            for a in range(len(indices)):
                ia = indices[a]
                pa = np.array(self.robots[ia].get_state()[:2], dtype=np.float32)
                for b in range(a + 1, len(indices)):
                    ib = indices[b]
                    pb = np.array(self.robots[ib].get_state()[:2], dtype=np.float32)
                    delta = pa - pb
                    dist = float(np.linalg.norm(delta))
                    if dist >= min_spacing:
                        continue
                    if dist < 1e-6:
                        angle = np.random.uniform(-np.pi, np.pi)
                        direction = np.array([np.cos(angle), np.sin(angle)], dtype=np.float32)
                    else:
                        direction = delta / dist
                    push = 0.5 * (min_spacing - dist) * direction
                    pa = pa + push
                    pb = pb - push
                    self.robots[ia].x = float(np.clip(pa[0], self.arena_threshold, self.arena_length - self.arena_threshold))
                    self.robots[ia].y = float(np.clip(pa[1], self.arena_threshold, self.arena_width - self.arena_threshold))
                    self.robots[ib].x = float(np.clip(pb[0], self.arena_threshold, self.arena_length - self.arena_threshold))
                    self.robots[ib].y = float(np.clip(pb[1], self.arena_threshold, self.arena_width - self.arena_threshold))
                    moved = True
            if not moved:
                break

    def _clamp_robot_to_arena(self, robot):
        """Clamp a robot's position within the rendered arena bounds."""
        robot.x = np.clip(robot.x, 0.0, self.arena_length)
        robot.y = np.clip(robot.y, 0.0, self.arena_width)

    def step(self, action, robot_id = None):
        """
        Step the simulation environment forward by one time step.

        Args:
            action (List[float]): Action taken by the agent.
            robot_id (int): ID of the robot to take the action. If None, all robots take the action. Used in multi-agent environments.

        Returns:
            Tuple[np.ndarray, float, bool, bool, Dict]: Observation, reward, terminated, truncated, info

        """
        # check if the action is valid
        if not self.action_mode == "multi":
            assert len(action) == self.num_sheepdogs * 2, "Invalid action! Incorrect number of actions."
        else:
            assert len(action) == 2, "Invalid action! Incorrect number of actions."
            assert robot_id is not None, "Invalid robot ID! Please provide a valid robot ID."

        # Update sheep-dogs using RL agent actions
        if self.action_mode == "wheel":
            for i in range(self.num_sheepdogs):
                left_wheel_velocity = action[i * 2] * self.max_wheel_velocity # scale the action to the max wheel velocity
                right_wheel_velocity = action[i * 2 + 1] * self.max_wheel_velocity # scale the action to the max wheel velocity
                self.robots[i].update_position(left_wheel_velocity, right_wheel_velocity)
                self._clamp_robot_to_arena(self.robots[i])

        elif self.action_mode == "vector":
        
            for i in range(self.num_sheepdogs):
                # action[0] is the desired speed value for the sheep-dogs between -1 and 1
                # map the desired speed value to the max wheel velocity
                desired_speed = (action[i * 2] + 1) * self.max_wheel_velocity / 2

                # action[1] is the desired heading angle for the sheep-dogs between -1 and 1
                x, y, theta = self.robots[i].get_state()
                # scale to action to be between -pi and pi
                action[i * 2 + 1] = action[i * 2 + 1] * np.pi
                vec_desired = np.array([np.cos(action[i * 2 + 1]), np.sin(action[i * 2 + 1])])
                vec_desired = vec_desired / np.linalg.norm(vec_desired)

                # use the diff drive motion model to calculate the wheel velocities
                wheel_velocities = self.diff_drive_motion_model(vec_desired, [x, y, theta], desired_speed)

                # update the sheep-dog position based on the wheel velocities
                self.robots[i].update_position(wheel_velocities[0], wheel_velocities[1])
                self._clamp_robot_to_arena(self.robots[i])

        elif self.action_mode == "point":
            for i in range(self.num_sheepdogs):
                # action[0] is the x-coordinate of the point
                # action[1] is the y-coordinate of the point
                # map the actions from -1 to 1 to between the arena dimensions
                action[i * 2] = (action[i * 2] + 1) * self.arena_length / 2
                action[i * 2 + 1] = (action[i * 2 + 1] + 1) * self.arena_width / 2

                # get robot state
                x, y, theta = self.robots[i].get_state()

                # calulate the position of the point that is controlled on the robot
                x = x + self.point_dist * np.cos(theta)
                y = y + self.point_dist * np.sin(theta)

                # calculate the vector pointing towards the point
                vec_desired = np.array([action[i * 2] - x, action[i * 2 + 1] - y])

                # use the diff drive motion model to calculate the wheel velocities
                wheel_velocities = self.diff_drive_motion_model(vec_desired, [x, y, theta], self.max_wheel_velocity)

                # update the sheep-dog position based on the wheel velocities
                self.robots[i].update_position(wheel_velocities[0], wheel_velocities[1])
                self._clamp_robot_to_arena(self.robots[i])

        elif self.action_mode == "multi":
            assert robot_id is not None, "Invalid robot ID! Please provide a valid robot ID."

            # action[0] is the x-coordinate of the point
            # action[1] is the y-coordinate of the point
            # map the actions from -1 to 1 to between the arena dimensions
            action[0] = (action[0] + 1) * self.arena_length / 2
            action[1] = (action[1] + 1) * self.arena_width / 2

            # get robot state
            x, y, theta = self.robots[robot_id].get_state()

            # calulate the position of the point that is controlled on the robot
            x = x + self.point_dist * np.cos(theta)
            y = y + self.point_dist * np.sin(theta)

            # calculate the vector pointing towards the point
            vec_desired = np.array([action[0] - x, action[1] - y])

            # use the diff drive motion model to calculate the wheel velocities
            wheel_velocities = self.diff_drive_motion_model(vec_desired, [x, y, theta], self.max_wheel_velocity)

            # update the sheep-dog position based on the wheel velocities
            self.robots[robot_id].update_position(wheel_velocities[0], wheel_velocities[1])
            self._clamp_robot_to_arena(self.robots[robot_id])

        # Gather new observations (positions, orientations)
        if not self.action_mode == "multi":
            observations = self.get_observations()
            # normalize the observations
            observations = self.normalize_observation(observations)
            # unpack the observations
            observations = self.unpack_observation(observations, remove_orientation=True)

        else:
            observations = self.get_multi_observations(robot_id)
            # normalize the observations
            observations = self.normalize_observation(observations)
            # unpack the observations
            observations = self.unpack_observation(observations, remove_orientation=True)

        # Update sheep positions using predefined behavior 
        if self.action_mode == "multi":
            # 与原仓库不同：multi 模式也会把上一帧奖励拆解塞进 info，方便外部记录。
            info = {"reward_breakdown": self.last_reward_breakdown.copy()}
            # initialize the reward, terminated, and truncated variables if not already initialized
            if not hasattr(self, 'reward'):
                self.reward = 0
            if not hasattr(self, 'terminated'):
                self.terminated = False
            if not hasattr(self, 'truncated'):
                self.truncated = False
            # update the sheep position only after all the sheep-dogs have taken their actions
            if self.action_count == self.num_sheepdogs - 1:
                self.compute_sheep_actions()
                # compute reward, terminated, and info
                self.reward, self.terminated, self.truncated = self.compute_reward()
                self.action_count = 0
                info = {"reward_breakdown": self.last_reward_breakdown.copy()}
            else:
                self.action_count += 1
        else:
            self.compute_sheep_actions()
            # Compute reward, terminated, and info
            self.reward, self.terminated, self.truncated = self.compute_reward()
            # 新增：非 multi 模式下返回 reward_breakdown，原仓库 info 为空。
            info = {"reward_breakdown": self.last_reward_breakdown.copy()}

        return observations, self.reward, self.terminated, self.truncated, info

    def render(self, mode=None, fps=1):
        if pygame is None:
            raise ImportError("pygame is required only for HerdingSimEnv.render(); install pygame or use matplotlib eval videos.")
        # Initialize pygame if it hasn't been already
        if mode == "human":
            if not hasattr(self, 'screen') or not isinstance(self.screen, pygame.display.get_surface().__class__):
                pygame.init()
                self.screen = pygame.display.set_mode((self.arena_length_px, self.arena_width_px))
                pygame.display.set_caption("Herding Simulation")
                self.clock = pygame.time.Clock()
        else:
            if not hasattr(self, 'screen') or not isinstance(self.screen, pygame.Surface):
                pygame.init()
                self.screen = pygame.Surface((self.arena_length_px, self.arena_width_px))
                self.clock = pygame.time.Clock()  # Clock can still be used for controlling frame rate

        # Clear the previous frame
        self.screen.fill((0, 0, 0))  # Fill screen with black

        # Draw the arena border
        pygame.draw.rect(self.screen, (255, 255, 255), pygame.Rect(0, 0, self.arena_length_px, self.arena_width_px), 2)

        # Draw the goal point with a red circel indicating the tolerance zone
        goal_x_px = int(self.goal_point[0] * self.scale_factor)
        goal_y_px = self.arena_width_px - int(self.goal_point[1] * self.scale_factor) # Flip y-axis
        pygame.draw.circle(self.screen, (255, 0, 0), (goal_x_px, goal_y_px), int((self.goal_tolreance + 0.3) * self.scale_factor), 1)

        # Plot robots
        for i, robot in enumerate(self.robots):
            if i >= self.num_sheepdogs + self.active_sheep_count and i >= self.num_sheepdogs:
                # 新增：当只启用部分羊时，渲染时忽略未激活的个体。
                continue
            if i < self.num_sheepdogs:
                color = (0, 0, 255)  # Blue for Sheep-dogs
            elif self.targeted:
                if i in self.targeted:
                    color = (255, 0, 0) # Red for targeted sheep
                else:
                    color = (0, 255, 0)  # Green for Sheep
            else:
                color = (0, 255, 0)  # Green for Sheep

            robot_x, robot_y, robot_theta = robot.get_state()  # Get robot position
            robot_x_px = int(robot_x * self.scale_factor)
            robot_y_px = self.arena_width_px - int(robot_y * self.scale_factor) # Flip y-axis

            # Draw robot as a circle
            robot_size = 7.5  # Size of the robot
            pygame.draw.circle(self.screen, color, (robot_x_px, robot_y_px), robot_size)

            # Draw robot orientation as a white triangle
            # Triangle points to indicate direction based on robot_theta
            triangle_size = 2.5  # Size of the triangle
            angle_offset = 2 * np.pi / 3  # Offset to adjust the triangle's base around the center

            # Compute the vertices of the triangle
            point1 = (robot_x_px + (triangle_size + 2) * np.cos(robot_theta),
                      robot_y_px - (triangle_size + 2) * np.sin(robot_theta))
            point2 = (robot_x_px + triangle_size * np.cos(robot_theta + angle_offset),
                        robot_y_px - triangle_size * np.sin(robot_theta + angle_offset))
            point3 = (robot_x_px + triangle_size * np.cos(robot_theta - angle_offset),
                        robot_y_px - triangle_size * np.sin(robot_theta - angle_offset))
            
            # Draw the triangle
            pygame.draw.polygon(self.screen, (255, 255, 255), [point1, point2, point3])

            # draw an arrow to indicate the direction of the robot
            arrow_length = 15
            arrow_end = (robot_x_px + arrow_length * np.cos(robot_theta),
                         robot_y_px - arrow_length * np.sin(robot_theta))
            pygame.draw.line(self.screen, (255, 255, 255), (robot_x_px, robot_y_px), arrow_end, 2)

        # Draw the gcm of the sheep herd if not none
        if self.gcm is not None:
            gcm_x, gcm_y = self.gcm
            gcm_x_px = int(gcm_x * self.scale_factor)
            gcm_y_px = self.arena_width_px - int(gcm_y * self.scale_factor)

            # 新增：额外绘制质心，方便调试 COM-based 奖励。
            pygame.draw.circle(self.screen, (255, 255, 0), (gcm_x_px, gcm_y_px), 5)

            # 绘制协方差椭圆，展示传入策略/犬只的群体协方差信息
            try:
                indices = self._get_active_sheep_indices()
                if indices and len(indices) > 0:
                    pts = []
                    for idx in indices:
                        x_s, y_s, _ = self.robots[idx].get_state()
                        pts.append([x_s, y_s])
                    pts = np.array(pts, dtype=np.float32)
                    if pts.shape[0] > 1:
                        centered = pts - np.mean(pts, axis=0)
                        cov = np.cov(centered, rowvar=False, bias=True)
                    else:
                        cov = np.eye(2, dtype=np.float32) * 1e-3

                    # eigen decomposition
                    vals, vecs = np.linalg.eigh(cov)
                    vals = np.clip(vals, 1e-6, None)
                    axes = 2.0 * np.sqrt(vals)  # 2-sigma ellipse
                    angle = math.atan2(vecs[1, 0], vecs[0, 0])
                    theta = np.linspace(0, 2 * math.pi, 40)
                    ellipse = np.vstack((axes[0] * np.cos(theta), axes[1] * np.sin(theta))).T
                    c, s = math.cos(angle), math.sin(angle)
                    R = np.array([[c, -s], [s, c]])
                    ellipse_pts = ellipse.dot(R.T) + np.mean(pts, axis=0)
                    pts_int = [
                        (int(p[0] * self.scale_factor), int(self.arena_width_px - int(p[1] * self.scale_factor)))
                        for p in ellipse_pts
                    ]
                    try:
                        pygame.draw.aalines(self.screen, (255, 200, 0), True, pts_int)
                    except Exception:
                        pygame.draw.polygon(self.screen, (255, 200, 0), pts_int, 2)
            except Exception:
                pass

        # Update the display for "human" mode
        if mode == "human":
            pygame.display.flip()
            self.clock.tick(fps)  # Set frame rate 

        # Save frames if needed for video output
        frame = pygame.surfarray.array3d(self.screen)
        frame = np.rot90(frame)  # Convert Pygame surface to numpy array
        # flip the frame
        frame = np.flip(frame, axis=0)
        # reorder the axes to match the expected format (channel, height, width)
        frame = np.moveaxis(frame, -1, 0)
        self.frames.append(frame)  # Convert Pygame surface to numpy array

    def _sample_sheep_traits(self):
        """Sample heterogeneous traits for each sheep."""
        # Wider trait spreads deliberately create visible individual differences.
        self.traits_cohesion = np.clip(np.random.normal(1.0, 0.45, self.num_sheep), 0.20, 2.60).astype(np.float32)
        self.traits_separation = np.clip(np.random.normal(1.0, 0.40, self.num_sheep), 0.30, 2.80).astype(np.float32)
        self.traits_alignment = np.clip(np.random.normal(1.0, 0.50, self.num_sheep), 0.15, 2.70).astype(np.float32)
        self.traits_fear = np.clip(np.random.lognormal(mean=0.0, sigma=0.38, size=self.num_sheep), 0.35, 3.40).astype(np.float32)
        self.traits_noise = np.clip(np.random.normal(0.22, 0.13, self.num_sheep), 0.03, 0.75).astype(np.float32)
        self.traits_wander = np.clip(np.random.normal(1.0, 0.45, self.num_sheep), 0.25, 2.50).astype(np.float32)
        self.traits_graze = np.clip(np.random.normal(1.0, 0.35, self.num_sheep), 0.25, 2.20).astype(np.float32)
        self.traits_speed = np.clip(np.random.normal(1.0, 0.27, self.num_sheep), 0.50, 1.70).astype(np.float32)
        self.traits_vigilance = np.clip(np.random.normal(1.0, 0.28, self.num_sheep), 0.55, 1.85).astype(np.float32)

        # Directional bias: small persistent preference for a browsing direction.
        angle_bias = np.random.uniform(-np.pi, np.pi, self.num_sheep)
        mag_bias = np.random.exponential(0.006, self.num_sheep)
        self.traits_bias = np.stack([np.cos(angle_bias) * mag_bias, np.sin(angle_bias) * mag_bias], axis=1).astype(np.float32)


    def get_video_frames(self):
        frames = np.array(self.frames)
        # add a time dimension to the video
        frames = np.expand_dims(frames, axis=0)
        return frames

    def save_video(self, filepath, fps):
        # convert self.frames from (num_frames, 3, height, width) to shape (num_frames, height, width, 3)
        frames = np.array(self.frames)
        frames = np.moveaxis(frames, 1, -1)
        # save the video using imageio
        iio.mimwrite(filepath, frames, fps=fps)

    def reset_frames(self):
        self.frames = []

    def compute_sheep_actions(self):
        """
        Compute sheep dynamics based on:
        1. Anisotropic Vision (270 deg FOV) - Hierarchy
        2. Edge Tension (Density-dependent Cohesion)
        3. Non-linear Threat Response (Panic vs Alert Zones)
        Uses fully vectorized NumPy operations for efficiency.
        """
        sheep_indices = self._get_active_sheep_indices()
        if not sheep_indices:
            return

        N = len(sheep_indices)
        
        # --- Data Gathering (Vectorized) ---
        positions = np.zeros((N, 2), dtype=np.float32)
        velocities = np.zeros((N, 2), dtype=np.float32)
        
        # To update robots later, we keep map of indices
        global_indices = np.array(sheep_indices)
        
        for i, idx in enumerate(sheep_indices):
            positions[i] = self.robots[idx].get_state()[:2]
            slot = idx - self.num_sheepdogs
            if 0 <= slot < self.sheep_velocities.shape[0]:
                velocities[i] = self.sheep_velocities[slot]

        if self.num_sheepdogs > 0:
            dog_positions = np.array([self.robots[i].get_state()[:2] for i in range(self.num_sheepdogs)], dtype=np.float32)
        else:
            dog_positions = np.zeros((0, 2), dtype=np.float32)

        # --- 1. Pairwise Distances & Vision ---
        # diff_matrix[i, j] = pos[j] - pos[i]
        diff_matrix = positions[None, :, :] - positions[:, None, :] # shape (N, N, 2)
        dist_matrix = np.linalg.norm(diff_matrix, axis=2)           # shape (N, N)
        
        # Self-mask: set diagonal to infinity to ignore self
        np.fill_diagonal(dist_matrix, np.inf)

        # Anisotropic FOV (Hierarchy): "Frontal" neighbors influence more
        # Implementation: Only see neighbors within FOV cone relative to velocity vector
        fov_mask = np.ones((N, N), dtype=bool)
        speeds = np.linalg.norm(velocities, axis=1)
        nonzero_v_mask = speeds > 1e-6
        
        if np.any(nonzero_v_mask):
            # Normalize velocities for N sheep
            # (N_moving, 2)
            v_dirs = velocities[nonzero_v_mask] / speeds[nonzero_v_mask][:, None]
            
            # Vectors to neighbors for these moving sheep
            # diff_matrix subset: (N_moving, N, 2)
            # Normalize diff vectors:
            temp_dists = dist_matrix[nonzero_v_mask]
            # Avoid div by zero (dists can be inf, which results in 0 when dividing)
            # Use safe version
            safe_dists = temp_dists.copy()
            safe_dists[safe_dists == np.inf] = 1.0 # arbitrary large
            safe_dists[safe_dists < 1e-6] = 1.0
            
            # Neighbor directions from subject i to neighbor j
            neighbor_dirs = diff_matrix[nonzero_v_mask] / safe_dists[:, :, None]
            
            # Cosine similarity: dot(v_dir, neighbor_dir)
            # Broadcasting: (N_m, 1, 2) * (N_m, N, 2) -> sum axis 2 -> (N_m, N)
            cos_angles = np.sum(v_dirs[:, None, :] * neighbor_dirs, axis=2)
            
            # Threshold
            fov_rad_half = np.radians(self.flock_fov_deg / 2.0)
            min_cos = np.cos(fov_rad_half)
            
            fov_submask = cos_angles > min_cos
            fov_mask[nonzero_v_mask] = fov_submask

        # --- Pre-calculate Dog Distances (Required for Alignment & Repulsion) ---
        if self.num_sheepdogs > 0:
            vec_dog_to_sheep = positions[:, None, :] - dog_positions[None, :, :]
            dists_dog = np.linalg.norm(vec_dog_to_sheep, axis=2) # (N, M)
        else:
            dists_dog = np.zeros((N, 0), dtype=np.float32)
            vec_dog_to_sheep = np.zeros((N, 0, 2), dtype=np.float32)

        # --- 2. Calculate Forces (Vectorized) ---
        total_force = np.zeros((N, 2), dtype=np.float32)
        
        # Helper: traits subset for active sheep. Slots are stable across reset.
        active_slots = np.array([idx - self.num_sheepdogs for idx in sheep_indices], dtype=np.int64)

        t_coh = self.traits_cohesion[active_slots][:, None]
        t_sep = self.traits_separation[active_slots][:, None]
        t_align = self.traits_alignment[active_slots][:, None]
        t_fear = self.traits_fear[active_slots][:, None]
        t_noise = self.traits_noise[active_slots]
        t_wander = self.traits_wander[active_slots]
        t_graze = self.traits_graze[active_slots]
        t_speed = self.traits_speed[active_slots][:, None]
        t_vigilance = self.traits_vigilance[active_slots]
        t_bias = self.traits_bias[active_slots]

        if self.num_sheepdogs > 0 and dists_dog.shape[1] > 0:
            min_dist_to_dog = np.min(dists_dog, axis=1)
        else:
            min_dist_to_dog = np.full((N,), np.inf, dtype=np.float32)

        alert_radius = np.maximum(0.4, self.flock_alert_dist * t_vigilance)
        panic_radius = np.maximum(0.25, self.flock_panic_dist * t_vigilance)
        threat_raw = np.clip((alert_radius - min_dist_to_dog) / alert_radius, 0.0, 1.0)
        threat = threat_raw * threat_raw * (3.0 - 2.0 * threat_raw)
        direct_threat = threat.copy()
        panic_raw = np.clip((panic_radius - min_dist_to_dog) / panic_radius, 0.0, 1.0)
        panic_level = panic_raw * panic_raw * (3.0 - 2.0 * panic_raw)

        social_mask = (dist_matrix < self.flock_social_alert_radius) & (dist_matrix > 0.0)
        social_counts = np.sum(social_mask, axis=1)
        if np.any(social_counts > 0):
            social_sum = np.sum(threat[None, :] * social_mask, axis=1)
            social_threat = social_sum / np.maximum(social_counts, 1)
            threat = np.maximum(threat, social_threat * self.flock_social_threat_gain)

        pressure_weights = None
        pressure_wave_signal = np.zeros((N,), dtype=np.float32)
        if self.num_sheepdogs > 0 and np.any(np.isfinite(min_dist_to_dog)):
            # Pressure travels locally from sheep nearer the dog toward sheep
            # farther from the dog, like a small escape wave through the flock.
            pressure_mask = (dist_matrix < self.flock_pressure_wave_radius) & (dist_matrix > 0.0)
            if np.any(pressure_mask):
                dog_gap = min_dist_to_dog[:, None] - min_dist_to_dog[None, :]
                back_to_front = np.clip(dog_gap / self.flock_pressure_wave_radius, 0.0, 1.0)
                proximity = np.clip(1.0 - dist_matrix / self.flock_pressure_wave_radius, 0.0, 1.0)
                pressure_weights = pressure_mask * proximity * (0.35 + 0.65 * back_to_front)
                weight_sum = np.sum(pressure_weights, axis=1)
                if np.any(weight_sum > 1e-6):
                    pressure_threat = np.sum(threat[None, :] * pressure_weights, axis=1) / np.maximum(weight_sum, 1e-6)
                    propagated_threat = pressure_threat * self.flock_pressure_wave_gain
                    pressure_wave_signal = np.maximum(0.0, propagated_threat - direct_threat).astype(np.float32)
                    threat = np.maximum(threat, propagated_threat)

        threat_col = threat[:, None].astype(np.float32)

        # Threatened sheep watch a wider local neighborhood, which makes escape
        # look more like flocking and less like independent scattering.
        perception_radius = (
            self.flock_perception_dist
            + (self.flock_threat_perception_dist - self.flock_perception_dist) * threat
        )
        dist_mask = dist_matrix < perception_radius[:, None]
        neighbor_mask = dist_mask & fov_mask

        # Grazing / browsing state: relaxed sheep may stop or drift slowly.
        if not hasattr(self, "sheep_grazing_timer") or self.sheep_grazing_timer.shape[0] != self.num_sheep:
            self.sheep_grazing_timer = np.zeros(self.num_sheep, dtype=np.int32)
        if not hasattr(self, "sheep_wander_heading") or self.sheep_wander_heading.shape[0] != self.num_sheep:
            self.sheep_wander_heading = np.random.uniform(-np.pi, np.pi, self.num_sheep).astype(np.float32)

        active_timers = self.sheep_grazing_timer[active_slots].copy()
        low_threat = threat < 0.12
        active_timers[(active_timers > 0) & low_threat] -= 1
        active_timers[~low_threat] = 0
        enter_prob = self.flock_grazing_enter_prob * t_graze * np.square(np.clip(1.0 - threat, 0.0, 1.0))
        enter_grazing = low_threat & (active_timers <= 0) & (np.random.rand(N) < enter_prob)
        if np.any(enter_grazing):
            active_timers[enter_grazing] = np.random.randint(
                self.flock_grazing_min_steps,
                self.flock_grazing_max_steps + 1,
                size=int(np.sum(enter_grazing)),
            )
        self.sheep_grazing_timer[active_slots] = active_timers
        grazing = (active_timers > 0) & (threat < 0.18)
        grazing_force_scale = np.where(grazing, 0.12, 1.0).astype(np.float32)[:, None]
        
        # A. Edge tension stays weak while browsing and strengthens under pressure.
        neighbor_counts = np.sum(neighbor_mask, axis=1) # (N,)
        edge_bool = neighbor_counts < self.flock_edge_neighbor_threshold
        coh_weights = np.ones((N, 1), dtype=np.float32)
        edge_gain = 0.15 + 0.85 * threat_col
        coh_weights[edge_bool] = 1.0 + (self.flock_edge_cohesion_multiplier - 1.0) * edge_gain[edge_bool]

        with np.errstate(divide='ignore', invalid='ignore'):
            # B. Separation: sum_{j} (pos[i] - pos[j]) / dist^3 * weight
            # diff_matrix[i, j] is (pos[j] - pos[i])
            # Separation acts ONLY within vision (neighbor_mask)
            
            # Safe dists for separation calc
            sep_dists = dist_matrix.copy()
            sep_dists[sep_dists < 0.01] = 0.01 
            
            sep_terms = -diff_matrix / (sep_dists[:, :, None]**3)
            # Apply Vision Mask strictly
            sep_terms[~neighbor_mask] = 0.0
            
            # Sum and apply Individual Separation Trait
            # Note: t_sep modifies strength. 
            # Could interpret "Personal Space" as distance multiplier, but force multiplier is simpler proxy.
            sep_state_scale = (0.92 + 0.10 * threat_col) * grazing_force_scale
            f_sep = np.sum(sep_terms, axis=1) * self.flock_separation_strength * t_sep * sep_state_scale
            total_force += f_sep
            
            # C. Cohesion
            # Mask diff_matrix where not neighbor (Strict Vision)
            diff_masked = diff_matrix.copy()
            diff_masked[~neighbor_mask] = 0.0
            
            sum_pos_diff = np.sum(diff_masked, axis=1) # (N, 2)
            
            # Safe division
            safe_counts = neighbor_counts.copy()
            safe_counts[safe_counts == 0] = 1.0 
            
            cohesion_state_scale = (
                self.flock_relaxed_cohesion_scale
                + (self.flock_threat_cohesion_scale - self.flock_relaxed_cohesion_scale) * threat_col
            )
            f_coh = (
                (sum_pos_diff / safe_counts[:, None])
                * self.flock_cohesion_strength
                * coh_weights
                * t_coh
                * cohesion_state_scale
                * grazing_force_scale
            )
            total_force += f_coh

            quiet_center = np.mean(positions, axis=0, keepdims=True)
            quiet_vec = quiet_center - positions
            quiet_dist = np.linalg.norm(quiet_vec, axis=1, keepdims=True)
            quiet_pull = (
                quiet_vec
                / np.maximum(quiet_dist, 1e-6)
                * np.clip(
                    quiet_dist - self.flock_relaxed_group_retention_radius,
                    0.0,
                    self.flock_relaxed_group_retention_max_pull,
                )
                * self.flock_relaxed_group_retention_strength
                * np.square(np.clip(1.0 - threat_col, 0.0, 1.0))
                * t_coh
                * np.where(grazing, 0.45, 1.0).astype(np.float32)[:, None]
            )
            total_force += quiet_pull

            core_mask = (dist_matrix < self.flock_threat_core_radius) & (dist_matrix > 0.0)
            core_counts = np.sum(core_mask, axis=1)
            core_pos_sum = core_mask.astype(np.float32) @ positions
            core_centers = np.where(
                core_counts[:, None] > 0,
                core_pos_sum / np.maximum(core_counts[:, None], 1),
                np.mean(positions, axis=0, keepdims=True),
            )
            center_vec = core_centers - positions
            center_dist = np.linalg.norm(center_vec, axis=1, keepdims=True)
            center_pull = (
                center_vec
                / np.maximum(center_dist, 1e-6)
                * np.clip(
                    center_dist - self.flock_threat_core_deadzone,
                    0.0,
                    self.flock_threat_core_max_pull,
                )
                * self.flock_threat_centering_strength
                * np.power(threat_col, 1.35)
                * t_coh
            )
            total_force += center_pull

            if self.num_sheepdogs > 0:
                local_mask = (dist_matrix < self.flock_threat_group_retention_radius) & (dist_matrix > 0.0)
                local_counts = np.sum(local_mask, axis=1)
                local_sum = local_mask.astype(np.float32) @ positions
                local_centers = np.where(
                    local_counts[:, None] > 0,
                    local_sum / np.maximum(local_counts[:, None], 1),
                    core_centers,
                )
                retain_vec = local_centers - positions
                retain_dist = np.linalg.norm(retain_vec, axis=1, keepdims=True)
                retain_active = (local_counts[:, None] < self.flock_edge_neighbor_threshold + 2).astype(np.float32)
                retain_force = (
                    retain_vec
                    / np.maximum(retain_dist, 1e-6)
                    * np.clip(retain_dist - 0.45, 0.0, 4.0)
                    * self.flock_threat_group_retention_strength
                    * np.power(threat_col, 1.20)
                    * retain_active
                    * t_coh
                )
                total_force += retain_force
            
            # D. Alignment (Front-to-back Information Propagation)
            # Strategy: Neighbors "in front" (further from dog) have higher influence weight.
            # OR simple front-projection check based on individual velocity.
            
            # Here we implement "Front-to-back" via Leadership Weighting based on Distance to Dog.
            # Sheep further from the dog are "Leaders".
            # For each sheep i, weight of neighbor j is w_ij ~ exp(k * (dist_dog_j - dist_dog_i))
            
            # Mask velocities (Strict Vision)
            vel_matrix = velocities[None, :, :] 
            neighbor_vels = vel_matrix * neighbor_mask[:, :, None] # (N, N, 2)
            
            if self.num_sheepdogs > 0 and np.any(neighbor_mask):
                # Compare neighbor j's dist vs my dist i
                # diff_dist_matrix[i, j] = dist_j - dist_i
                diff_dist_matrix = min_dist_to_dog[None, :] - min_dist_to_dog[:, None]
                
                # Weight Calculation:
                # If j is further (diff > 0), weight > 1. If j is closer (diff < 0), weight < 1.
                # Use moderate exponent to avoid numerical explosion
                # align_weights[i, j]
                align_weights = np.exp(np.clip(1.2 * diff_dist_matrix, -3.0, 3.0))
                dog_gap = min_dist_to_dog[:, None] - min_dist_to_dog[None, :]
                pressure_leader = np.clip(dog_gap / self.flock_pressure_wave_radius, 0.0, 1.0)
                align_weights *= (
                    1.0
                    + self.flock_pressure_alignment_gain
                    * pressure_leader
                    * threat[None, :]
                )
                
                # Apply mask
                masked_weights = align_weights * neighbor_mask
                
                # Normalize weights
                sum_weights = np.sum(masked_weights, axis=1)
                sum_weights[sum_weights < 1e-6] = 1.0 # avoid div/0
                
                # Weighted Average Velocity
                # sum(w_ij * v_j) / sum(w_ij)
                w_vel_sum = np.sum(neighbor_vels * masked_weights[:, :, None], axis=1)
                avg_vel = w_vel_sum / sum_weights[:, None]
                
            else:
                # Fallback to standard uniform average if no dogs or no neighbors
                avg_vel = np.sum(neighbor_vels, axis=1) / safe_counts[:, None]
            
            avg_speed = np.linalg.norm(avg_vel, axis=1)
            valid_align = avg_speed > 1e-6
            
            f_align = np.zeros_like(avg_vel)
            if np.any(valid_align):
                align_state_scale = (
                    self.flock_relaxed_alignment_scale
                    + (self.flock_threat_alignment_scale - self.flock_relaxed_alignment_scale) * threat_col
                )
                f_align[valid_align] = (
                    (avg_vel[valid_align] / avg_speed[valid_align, None])
                    * self.flock_alignment_strength
                    * t_align[valid_align]
                    * align_state_scale[valid_align]
                    * grazing_force_scale[valid_align]
                )

            if pressure_weights is not None and np.any(pressure_weights):
                pressure_speed_weights = pressure_weights * threat[None, :]
                pressure_weight_sum = np.sum(pressure_speed_weights, axis=1)
                if np.any(pressure_weight_sum > 1e-6):
                    pressure_vel = np.sum(
                        velocities[None, :, :] * pressure_speed_weights[:, :, None],
                        axis=1,
                    ) / np.maximum(pressure_weight_sum[:, None], 1e-6)
                    pressure_speed = np.linalg.norm(pressure_vel, axis=1)
                    valid_pressure = pressure_speed > 1e-5
                    if np.any(valid_pressure):
                        f_pressure_escape = np.zeros_like(avg_vel)
                        f_pressure_escape[valid_pressure] = (
                            pressure_vel[valid_pressure]
                            / pressure_speed[valid_pressure, None]
                            * self.flock_pressure_escape_strength
                            * np.power(threat_col[valid_pressure], 1.10)
                            * t_align[valid_pressure]
                        )
                        total_force += f_pressure_escape
            
            # --- New Feature: Line Tension (Fluid-like Smooth Edge) REMOVED ---
            # User request: Sheep interactions should be strictly local. 
            # Global GCM forces are removed.

        # E. Non-linear Dog Repulsion (Exponential Decay + Smooth Taper)
        if self.num_sheepdogs > 0:
            # Re-use pre-calculated dists_dog and vec_dog_to_sheep
            safe_dists_dog = dists_dog.copy()
            
            # Normalize direction
            dist_safe_div = safe_dists_dog.copy()
            dist_safe_div[dist_safe_div < 1e-6] = 1e-6
            dir_dog_to_sheep = vec_dog_to_sheep / dist_safe_div[:, :, None]
            
            decay_scale = self.flock_dog_fear_decay
            base_strength = self.flock_dog_alert_strength + self.flock_dog_panic_strength * panic_level[:, None]
            
            # (N, M)
            repulsion_mags = base_strength * np.exp(-safe_dists_dog / decay_scale)

            # 2. Smooth Tapering (Cosine Window) instead of Hard Cutoff
            # We still want 0 influence far away, but we want it to fade to 0 smoothly.
            # Window function W(d): 1 at d=0, 0 at d=alert_dist, smooth S-curve in between.
            # Simple approach: Linear * Taper or Cosine.
            # Let's use Cosine Taper for d < alert_dist
            
            alert_limit = np.broadcast_to((alert_radius * 1.25)[:, None], safe_dists_dog.shape)
            in_range_mask = safe_dists_dog < alert_limit
            
            taper_weights = np.zeros_like(safe_dists_dog)
            # Normalized distance r in [0, 1]
            r = safe_dists_dog[in_range_mask] / alert_limit[in_range_mask]
            # Cosine fade: 0.5 * (1 + cos(pi * r)) -> Goes 1 to 0
            taper_weights[in_range_mask] = 0.5 * (1.0 + np.cos(np.pi * r))
            
            # Apply Taper
            repulsion_mags *= taper_weights
            
            # Apply weighting: Individual Fear
            # Force contribution from each dog
            # (N, 2)
            f_repulsion = np.sum(dir_dog_to_sheep * repulsion_mags[:, :, None], axis=1) * t_fear * (0.55 + 0.45 * t_speed)
            
            total_force += f_repulsion

            if np.any(pressure_wave_signal > 1e-5):
                nearest_dog_idx = np.argmin(safe_dists_dog, axis=1)
                nearest_escape_dir = dir_dog_to_sheep[np.arange(N), nearest_dog_idx]
                f_pressure_away = (
                    nearest_escape_dir
                    * self.flock_pressure_away_strength
                    * np.power(pressure_wave_signal[:, None], 1.15)
                    * t_fear
                    * (0.65 + 0.35 * t_speed)
                )
                total_force += f_pressure_away
            
            # Panic Noise: Sheep get erratic when close to dog
            # Intensity proportional to repulsion magnitude
            panic_intensity = np.sum(repulsion_mags, axis=1)
            panic_noise = (
                np.random.normal(0.0, 1.0, (N, 2))
                * panic_intensity[:, None]
                * (0.018 + 0.060 * t_noise[:, None])
            )
            
            total_force += panic_noise
            
            # disable alignment under extreme panic?
            # If force is very high, alignment is overridden by repulsion naturally.
            # But let's explicitly reduce alignment if overwhelmed, or just trust vector addition.
            # Vector addition works fine.
            
        # Add Alignment finally
        total_force += f_align
        
        # F. Boundary Force (Spring) - No traits needed usually, physical constraint
        # ... (previous bound code) ... 
        f_bound = np.zeros((N, 2), dtype=np.float32)
        buffer = self.arena_threshold + 0.5
        mask_l = positions[:, 0] < buffer
        f_bound[mask_l, 0] = self.arena_rep * (buffer - positions[mask_l, 0])
        mask_r = positions[:, 0] > self.arena_length - buffer
        f_bound[mask_r, 0] = -self.arena_rep * (positions[mask_r, 0] - (self.arena_length - buffer))
        mask_b = positions[:, 1] < buffer
        f_bound[mask_b, 1] = self.arena_rep * (buffer - positions[mask_b, 1])
        mask_t = positions[:, 1] > self.arena_width - buffer
        f_bound[mask_t, 1] = -self.arena_rep * (positions[mask_t, 1] - (self.arena_width - buffer))
        
        total_force += f_bound

        # --- 3. Relaxed browsing / stochastic wandering ---
        heading_delta = np.random.normal(0.0, 0.18, N).astype(np.float32) * t_wander.astype(np.float32)
        self.sheep_wander_heading[active_slots] = self.sheep_wander_heading[active_slots] + heading_delta
        wander_heading = self.sheep_wander_heading[active_slots]
        wander_vec = np.stack([np.cos(wander_heading), np.sin(wander_heading)], axis=1).astype(np.float32)
        relaxed_weight = np.clip(1.0 - threat, 0.0, 1.0).astype(np.float32)[:, None]
        wander_force = (
            wander_vec
            * self.flock_wander_strength
            * t_wander[:, None]
            * relaxed_weight
            * np.where(grazing, 0.28, 1.0).astype(np.float32)[:, None]
        )
        total_force += wander_force

        noise_strength = (
            self.flock_noise_strength_relaxed * np.clip(1.0 - threat, 0.0, 1.0)
            + self.flock_noise_strength_threat * threat
        )
        noise = np.random.normal(0.0, 1.0, (N, 2)) * t_noise[:, None] * noise_strength[:, None]
        total_force += noise
        total_force += t_bias * relaxed_weight

        # Determine acceleration: relaxed sheep are damped and may stop; threatened sheep accelerate.
        damping = (
            self.flock_damping_relaxed * np.clip(1.0 - threat, 0.0, 1.0)
            + self.flock_damping_threat * threat
            + np.where(grazing, 2.5, 0.0)
        ).astype(np.float32)
        
        accel = total_force - damping[:, None] * velocities
        accel_mags = np.linalg.norm(accel, axis=1)
        accel_caps = (
            self.flock_threat_accel_cap * np.clip(threat, 0.0, 1.0)
            + 0.55 * np.clip(1.0 - threat, 0.0, 1.0)
        ).astype(np.float32)
        cap_mask = accel_mags > accel_caps
        if np.any(cap_mask):
            accel[cap_mask] = accel[cap_mask] / accel_mags[cap_mask, None] * accel_caps[cap_mask, None]
        new_vels = velocities.copy() + accel * self.flock_dt
        
        # Minimal stop threshold: relaxed grazers can pause, but keep a
        # low browsing drift so the flock does not freeze in quiet scenes.
        speed_mags = np.linalg.norm(new_vels, axis=1)
        cruise_speeds = (
            self.flock_relaxed_cruise_speed * np.clip(1.0 - threat, 0.0, 1.0)
            * t_wander
        ).astype(np.float32)
        cruise_speeds = np.where(grazing, self.flock_grazing_cruise_speed * t_wander, cruise_speeds)
        cruise_mask = (threat < 0.10) & (speed_mags < cruise_speeds) & (np.random.rand(N) > 0.18)
        if np.any(cruise_mask):
            new_vels[cruise_mask] = wander_vec[cruise_mask] * cruise_speeds[cruise_mask, None]

        speed_mags = np.linalg.norm(new_vels, axis=1)
        stop_threshold = np.where(grazing, 0.0012, 0.0002)
        stop_mask = speed_mags < stop_threshold
        new_vels[stop_mask] = 0.0
        
        # Clamp speed per sheep: slow when browsing, bursty when herders are close.
        active_speeds = np.linalg.norm(new_vels, axis=1)
        relaxed_limits = (
            self.flock_relaxed_max_speed * np.clip(1.0 - threat, 0.0, 1.0)
            + self.flock_flee_max_speed * threat
        )
        grazing_limits = np.full((N,), self.flock_grazing_max_speed, dtype=np.float32)
        speed_trait = 1.0 + self.flock_threat_speed_trait_gain * (t_speed.reshape(-1) - 1.0)
        speed_trait = np.clip(speed_trait, 0.75, 1.25)
        max_speeds = np.where(grazing, grazing_limits, relaxed_limits).astype(np.float32) * speed_trait
        max_speeds = np.maximum(max_speeds, 0.001)
        speed_limit_mask = active_speeds > max_speeds
        
        if np.any(speed_limit_mask):
            new_vels[speed_limit_mask] = (
                new_vels[speed_limit_mask]
                / active_speeds[speed_limit_mask, None]
            ) * max_speeds[speed_limit_mask, None]

        # Update Positions
        new_positions = positions + new_vels
        
        # --- 4. Write Back to Robots ---
        for i, idx in enumerate(global_indices):
            # Position
            self.robots[idx].x = float(new_positions[i, 0])
            self.robots[idx].y = float(new_positions[i, 1])
            self._clamp_robot_to_arena(self.robots[idx])
            
            # Velocity / Theta
            v = new_vels[i]
            speed = float(np.linalg.norm(v))
            if speed > 1e-6:
                self.robots[idx].theta = float(np.arctan2(v[1], v[0]))
                
            slot = idx - self.num_sheepdogs
            if 0 <= slot < self.sheep_velocities.shape[0]:
                self.sheep_velocities[slot] = v
            self.robots[idx].prev_velocity = np.array([speed, 0.0])

        if self.action_mode == "multi":
            self.farthest_sheep = []
            for global_idx in sheep_indices:
                x, y, _ = self.robots[global_idx].get_state()
                dist = np.linalg.norm(np.array([x, y]) - np.array(self.goal_point))
                self.farthest_sheep.append((dist, global_idx))
            self.farthest_sheep.sort(reverse=True)
            self.farthest_sheep = [i for _, i in self.farthest_sheep]

        self.gcm = self._get_center_of_mass()

    def get_observations(self):
        """Assemble observation vector, optionally swapping individual sheep states for the herd COM."""
        if self.use_center_of_mass_obs:
            dog_states = []
            dog_positions_list = []
            for idx in range(self.num_sheepdogs):
                x, y, _ = self.robots[idx].get_state()
                dog_states.extend([x, y])
                dog_positions_list.append(np.array([x, y]))
            
            dog_states = np.array(dog_states, dtype=np.float32) if dog_states else np.empty(0, dtype=np.float32)
            flock_features = self._collect_flock_features() # Size 9
            goal = np.array(self.goal_point, dtype=np.float32)
            
            # --- Nearest sheep position for each dog (absolute) ---
            # Used for collision avoidance and pressure regulation
            nearest_pos_list = []
            sheep_indices = self._get_active_sheep_indices()
            
            if not sheep_indices:
                for _ in range(self.num_sheepdogs):
                    nearest_pos_list.extend([0.0, 0.0])
            else:
                sheep_positions = []
                for idx in sheep_indices:
                    x, y, _ = self.robots[idx].get_state()
                    sheep_positions.append(np.array([x, y]))
                sheep_positions = np.array(sheep_positions)
                
                # Calculate nearest for each dog
                for dog_pos in dog_positions_list:
                    dists = np.linalg.norm(sheep_positions - dog_pos, axis=1)
                    min_idx = np.argmin(dists)
                    nearest_pos = sheep_positions[min_idx]
                    nearest_pos_list.extend([nearest_pos[0], nearest_pos[1]])
            
            nearest_pos = np.array(nearest_pos_list, dtype=np.float32)
            
            observation = np.concatenate((dog_states, flock_features, goal, nearest_pos), dtype=np.float32)
            return observation

        # 相比原仓库：当关闭统计特征时，仍旧返回逐羊状态列表。
        obs = []
        for idx in range(self.num_sheepdogs):
            obs.append(self.robots[idx].get_state())

        for idx in self._get_active_sheep_indices():
            obs.append(self.robots[idx].get_state())

        goal = np.array([self.goal_point[0], self.goal_point[1], 0.0])
        obs.append(goal)

        return np.array(obs)

    def get_multi_observations(self, robot_id):
        # Return positions and orientations of the sheep and the sheep-dog with robot_id and the goal point
        obs = []
        obs.append(self.robots[robot_id].get_state()) # add the appropriate sheep-dog state 
        obs.append(self.get_obs_for_sheep(robot_id)) # add the appropriate sheep state
        # append the goal point to the observations
        goal = np.array(self.goal_point + [0.0]) # add a dummy orientation

        if self.gcm is not None:
            # 新增：multi 模式下也交付质心位置给策略参考。
            goal = np.array(self.gcm + [0.0]) # set the gcm as the goal point when using compute_reward_v7
        else:
            goal = np.array(self.goal_point + [0.0])
        obs.append(goal)

        return np.array(obs)

    def get_obs_for_sheep(self, robot_id):
        """
        This function is used to define the logic for which sheep the sheep-dog with robot_id should observe.

        The sheep-dog with robot_id will observe the sheep that is farthest from goal but closest to it.

        Args:
            robot_id (int): ID of the sheep-dog to determine the sheep to observe.

        Returns:
            np.ndarray: Observation of the sheep that the sheep-dog with robot_id should observe.
        """

        # from the first num_sheepdog sheep, find the sheep that is closest to the sheep-dog with robot_id
        # this is the sheep that the sheep-dog with robot_id should observe
        # remove this sheep from the farthest sheep list so that it is not observed by other sheep-dogs
        # this avoids multiple sheep-dogs observing the same sheep
        min_dist_id = 0
        min_dist = float('inf')
        for i in range(self.num_sheepdogs - robot_id):
            dist = np.linalg.norm(np.array(self.robots[robot_id].get_state()[:2]) - np.array(self.robots[self.farthest_sheep[i]].get_state()[:2]))
            if dist < min_dist:
                min_dist = dist
                min_dist_id = i

        sheep_id = self.farthest_sheep.pop(min_dist_id)

        # add sheep_id to the targeted list
        if self.targeted is not None:
            self.targeted.append(sheep_id)
        else:
            self.targeted = [sheep_id]

        # 新增：记录被分配的羊，后续渲染可以高亮目标个体。
        return self.robots[sheep_id].get_state()

    def normalize_observation(self, observation):
        # Normalize the observations (both positions and orientations)
        if self.use_center_of_mass_obs and observation.ndim == 1:
            obs = observation.astype(np.float32).copy()
            idx = 0
            for _ in range(self.num_sheepdogs):
                if idx + 1 >= obs.size:
                    break
                obs[idx] = 2.0 * (obs[idx] / self.arena_length) - 1.0
                obs[idx + 1] = 2.0 * (obs[idx + 1] / self.arena_width) - 1.0
                idx += 2

            max_radius = np.sqrt(self.arena_length ** 2 + self.arena_width ** 2)
            max_radius = max(max_radius, 1e-6)
            max_cov = max_radius ** 2

            # gcm x, gcm y
            obs[idx] = 2.0 * (obs[idx] / self.arena_length) - 1.0
            obs[idx + 1] = 2.0 * (obs[idx + 1] / self.arena_width) - 1.0
            idx += 2

            # mean_radius, std_radius mapped to [-1, 1]
            scaled = np.clip(obs[idx] / max_radius, 0.0, 1.0)
            obs[idx] = scaled * 2.0 - 1.0
            scaled = np.clip(obs[idx + 1] / max_radius, 0.0, 1.0)
            obs[idx + 1] = scaled * 2.0 - 1.0
            idx += 2

            # cov_xx, cov_xy, cov_yy scaled to [-1, 1]
            obs[idx] = np.clip(obs[idx] / max_cov, -1.0, 1.0)
            obs[idx + 1] = np.clip(obs[idx + 1] / max_cov, -1.0, 1.0)
            obs[idx + 2] = np.clip(obs[idx + 2] / max_cov, -1.0, 1.0)
            idx += 3
            
            # Furthest sheep position (absolute)
            obs[idx] = 2.0 * (obs[idx] / self.arena_length) - 1.0
            obs[idx + 1] = 2.0 * (obs[idx + 1] / self.arena_width) - 1.0
            idx += 2

            # goal x, goal y
            obs[idx] = 2.0 * (obs[idx] / self.arena_length) - 1.0
            obs[idx + 1] = 2.0 * (obs[idx + 1] / self.arena_width) - 1.0
            idx += 2
            
            # Nearest sheep position per dog (absolute)
            while idx < obs.size:
                obs[idx] = 2.0 * (obs[idx] / self.arena_length) - 1.0
                obs[idx + 1] = 2.0 * (obs[idx + 1] / self.arena_width) - 1.0
                idx += 2

            return obs

        for i in range(len(observation)):
            observation[i][0] = 2 * (observation[i][0] / self.arena_length) - 1
            observation[i][1] = 2 * (observation[i][1] / self.arena_width) - 1
            observation[i][2] = observation[i][2] / np.pi

        return observation

    def unpack_observation(self, observation, remove_orientation=False):
        # unpack the observation sublists into one list
        if observation.ndim == 1:
            return observation.astype(np.float32)
        obs = []
        for i in range(len(observation)):
            obs.extend(observation[i])
        if remove_orientation:
            # remove every third element from the list as it is the orientation
            obs = [val for idx, val in enumerate(obs) if (idx + 1) % 3 != 0]
        else:
            # pop the last element from the list as it is the orientation of the goal point
            obs.pop()

        return np.array(obs, dtype=np.float32)

    def compute_reward(self):
        """
        Compute the reward based on score improvements from the minimum achieved score.
        Score is calculated based on sheep distance from goal, with:
        - Positive rewards for improving the minimum score achieved
        - Time penalty per step
        - Large terminal reward for success
        - No penalty for score reduction

        Returns:
            float: Reward value
        """

        # 关键差异：原仓库只跟踪单只羊，这里改为使用羊群质心距离来复用原奖励刻度，并额外记录到 reward_breakdown 中供日志分析。
        reward = 0.0  # 初始化本步奖励，后续按质心状态累加各项分值
        breakdown = {
            "time_penalty": 0.0,          # 记录时间步惩罚（对应原仓库的逐步负奖励）
            "success_bonus": 0.0,        # 记录到达目标后的终止奖励
            "truncated_penalty": 0.0,    # 记录被截断时的额外惩罚
            "goal_zone_bonus": 0.0,      # 记录质心进入目标圈的奖励
            "progress_bonus": 0.0,       # 记录质心距离目标的正向进步
            "progress_penalty": 0.0,     # 记录质心距离目标的退步
            "dog_gcm_bonus": 0.0,        # 记录牧羊犬靠近羊群质心的奖励
            "dog_gcm_penalty": 0.0,      # 记录牧羊犬远离羊群质心的惩罚
            "total": 0.0,                # 汇总以上项的合计奖励
        }
        # 新增：把 reward 拆成和原仓库一致的几个组成部分，方便复盘差异。

        terminated = self.check_terminated()  # 判断所有激活羊是否已进入目标区域
        truncated = self.check_truncated()    # 判断是否达到最大步数触发截断

        if terminated:  # 成功终止直接发放大额奖励并返回
            # 终止逻辑改成“所有羊都进圈”，对应多羊需求；原仓库只判断单羊。
            reward += 1000.0
            breakdown["success_bonus"] = 1000.0
            breakdown["total"] = reward
            self.last_reward_breakdown = breakdown
            return reward, terminated, truncated

        if truncated:  # 被截断时仅给一个固定惩罚以维持原仓库行为
            reward += self.truncated_penalty_value
            breakdown["truncated_penalty"] = self.truncated_penalty_value
            breakdown["total"] = reward
            self.last_reward_breakdown = breakdown
            return reward, terminated, truncated

        reward += self.time_step_penalty  # 每步时间惩罚，鼓励快速完成
        breakdown["time_penalty"] = self.time_step_penalty

        com = self._get_center_of_mass()  # 使用当前激活羊的质心位置代替单羊坐标
        self.gcm = com  # 缓存质心，供渲染及观测复用
        # 新增：把最新质心缓存在成员变量中供渲染/观测复用。
        dist_to_goal = np.linalg.norm(np.array(com) - np.array(self.goal_point))  # 计算质心到目标的欧氏距离

        if dist_to_goal <= self.goal_tolreance and not self.in_goal_zone:  # 质心首次进入目标圈给予额外奖励
            reward += 200.0
            breakdown["goal_zone_bonus"] = 200.0
            self.in_goal_zone = True

        progress = self.prev_gcm_dist - dist_to_goal
        if abs(progress) < self.progress_epsilon:
            progress = 0.0
        shaping_reward = progress * self.progress_scaling_factor
        reward += shaping_reward
        if shaping_reward >= 0.0:
            breakdown["progress_bonus"] = shaping_reward
            breakdown["progress_penalty"] = 0.0
        else:
            breakdown["progress_penalty"] = shaping_reward
            breakdown["progress_bonus"] = 0.0

        dog_dists = self._dog_to_gcm_distances(com)
        if dog_dists.size:
            if self.prev_dog_to_gcm_dists.shape[0] != dog_dists.shape[0]:
                self.prev_dog_to_gcm_dists = np.zeros_like(dog_dists)
            deltas = self.prev_dog_to_gcm_dists - dog_dists
            deltas[np.abs(deltas) < self.dog_gcm_epsilon] = 0.0
            positive = np.sum(np.clip(deltas, 0.0, None))
            negative = np.sum(np.clip(deltas, None, 0.0))
            dog_shaping = (positive + negative) * self.dog_gcm_scaling_factor
            reward += dog_shaping
            breakdown["dog_gcm_bonus"] = positive * self.dog_gcm_scaling_factor
            breakdown["dog_gcm_penalty"] = negative * self.dog_gcm_scaling_factor
            self.prev_dog_to_gcm_dists = dog_dists
        else:
            self.prev_dog_to_gcm_dists = dog_dists

        # 统计进入目标区域的羊只比例，为部分完成提供额外奖励。
        inside_count = 0
        active_indices = self._get_active_sheep_indices()
        if active_indices:
            for idx in active_indices:
                x, y, _ = self.robots[idx].get_state()
                d = np.linalg.norm(np.array([x, y]) - np.array(self.goal_point))
                if d <= self.goal_tolreance:
                    inside_count += 1

            fraction_inside = inside_count / len(active_indices)
            if fraction_inside > 0.0:
                partial_bonus = self.partial_completion_weight * fraction_inside
                reward += partial_bonus
                breakdown["partial_completion_bonus"] = partial_bonus

                if fraction_inside >= self.partial_completion_threshold:
                    threshold_bonus = self.partial_completion_weight * 0.5
                    reward += threshold_bonus
                    breakdown["partial_threshold_bonus"] = threshold_bonus

        self.prev_gcm_dist = dist_to_goal

        breakdown["total"] = reward  # 记录本步最终奖励，用于 info 回传
        self.last_reward_breakdown = breakdown  # 缓存拆解明细，便于外部读取

        return reward, terminated, truncated  # 返回奖励值及是否终止/截断的标志

    def check_terminated(self):
        # check if the sheep herd has reached the goal point
        # 新增：只针对当前激活的羊进行判定，避免未出场个体影响结果。
        terminated = True
        for i in self._get_active_sheep_indices():
            x, y, _ = self.robots[i].get_state()
            dist = np.linalg.norm(np.array([x, y]) - np.array(self.goal_point))
            if dist > self.goal_tolreance:
                terminated = False
        return terminated

    def check_truncated(self):
        # check if the episode is truncated
        self.curr_iter += 1
        if self.curr_iter >= self.MAX_STEPS:
            return True
        
        return False

    def diff_drive_motion_model(self, vec_desired, pose, max_vel) -> np.array:
        """
        Compute the wheel velocities for the sheep based on the desired and current heading vectors.

        Args:
            vec_desired (np.array): Desired heading vector
            pose (np.array): Current position and orientation of the robot

        Returns:
            np.array: Wheel velocities for the robot
        """

        # calculate the angle for the desired heading vector
        if vec_desired[0] or vec_desired[1]:
            vec_desired = vec_desired / np.linalg.norm(vec_desired) # normalize the vector
        des_angle = np.arctan2(vec_desired[1], vec_desired[0])

        # calculate the angle difference
        angle_diff = des_angle - pose[2]

        # normalize the angle difference
        angle_diff = (angle_diff + np.pi) % (2 * np.pi) - np.pi

        # calculate the body frame forward velocity 
        v_b = np.cos(angle_diff)

        # calculate the body frame angular velocity
        w_b = np.sin(angle_diff) / self.point_dist

        # calculate the wheel velocities
        left_wheel_velocity = (2 * v_b - w_b * self.distance_between_wheels) / (2 * self.wheel_radius)
        right_wheel_velocity = (2 * v_b + w_b * self.distance_between_wheels) / (2 * self.wheel_radius)

        wheel_velocities = np.array([left_wheel_velocity, right_wheel_velocity])

        # normalize and scale the wheel velocities
        max_wheel_velocity = max(abs(left_wheel_velocity), abs(right_wheel_velocity))
        wheel_velocities = wheel_velocities / max_wheel_velocity * max_vel 

        return wheel_velocities

    
