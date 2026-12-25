import numpy as np
import torch
from collections import deque
from config import bc_config

ACTION_MODE = bc_config.ACTION_MODE
SIMPLIFIED_ACTION_SPACE = bc_config.SIMPLIFY_ACTIONS

if SIMPLIFIED_ACTION_SPACE:
    speed_map = bc_config.SIMPLIFY_SPEED_MAP
    turn_map = bc_config.SIMPLIFY_TURN_MAP
else:
    speed_map = bc_config.SPEED_MAP
    turn_map = bc_config.TURN_MAP


def _normalize_value(v, key, norm_stats, cfg=None):
    cfg = cfg if cfg is not None else bc_config
    v = np.asarray(v)

    if cfg.SCALING_METHOD == "min_max":
        if key in norm_stats:
            s_min = norm_stats[key]["min"]
            s_max = norm_stats[key]["max"]
            if s_max - s_min > 1e-6:
                norm_v = 2.0 * (v - s_min) / (s_max - s_min) - 1.0
                return np.clip(norm_v, -1.0, 1.0)
        return np.zeros_like(v)

    elif cfg.SCALING_METHOD == "z_score":
        if key in norm_stats:
            mean = norm_stats[key]["mean"]
            std = norm_stats[key]["std"]
            if std > 1e-6:
                return (v - mean) / std
        return np.zeros_like(v)

    elif cfg.SCALING_METHOD == "fixed":
        return v / cfg.MAX_SPEED if "speed" in key else v

    return v


def wrap_angle_pi(angle):
    angle = np.asarray(angle)
    return (angle + np.pi) % (2 * np.pi) - np.pi


def compute_spatial_distances(grid_2d):
    # On a 25x11 grid with ego at (12, 5), rows 13..24 span 12 cells ahead, rows 0..11 span
    # 12 cells behind, and cols 0..4 / 6..10 span 5 cells laterally. Clear-road caps must
    # match the full grid extent so a clear road never looks closer than a far obstacle.
    MAX_FRONT = 12.0
    MAX_BACK = 12.0
    MAX_SIDE = 5.0

    dist_front = MAX_FRONT
    dist_back  = MAX_BACK
    dist_right = MAX_SIDE
    dist_left  = MAX_SIDE

    ego_positions = np.argwhere((grid_2d == 3) | (grid_2d == 9))
    if len(ego_positions) == 0:
        return np.array([dist_front, dist_back, dist_left, dist_right], dtype=np.float32)

    ego_y, ego_x = ego_positions[0]

    column_in_front = grid_2d[ego_y + 1:, ego_x]
    obstacles_ahead = np.argwhere((column_in_front == 1) | (column_in_front == 2))
    if len(obstacles_ahead) > 0:
        dist_front = float(obstacles_ahead[0][0] + 1)

    column_behind = grid_2d[:ego_y, ego_x][::-1]
    obstacles_behind = np.argwhere((column_behind == 1) | (column_behind == 2))
    if len(obstacles_behind) > 0:
        dist_back = float(obstacles_behind[0][0] + 1)

    row_to_left = grid_2d[ego_y, :ego_x][::-1]
    obstacles_left = np.argwhere((row_to_left == 1) | (row_to_left == 2))
    if len(obstacles_left) > 0:
        dist_left = float(obstacles_left[0][0] + 1)

    row_to_right = grid_2d[ego_y, ego_x + 1:]
    obstacles_right = np.argwhere((row_to_right == 1) | (row_to_right == 2))
    if len(obstacles_right) > 0:
        dist_right = float(obstacles_right[0][0] + 1)

    return np.array([dist_front, dist_back, dist_left, dist_right], dtype=np.float32)


class ObsHistory:
    def __init__(self, window_size=3, one_hot=True, norm_stats=None, cfg=None):
        self.window_size = window_size
        self.one_hot = one_hot
        self.norm_stats = norm_stats or {}
        self.cfg = cfg if cfg is not None else bc_config

        self.presence = deque(maxlen=window_size)
        self.speed_x = deque(maxlen=window_size)
        self.speed_y = deque(maxlen=window_size)

    def reset(self):
        self.presence.clear()
        self.speed_x.clear()
        self.speed_y.clear()

    def update(self, obs):
        p = obs["presence"]
        sx = obs.get("speed_x", np.zeros_like(p))
        sy = obs.get("speed_y", np.zeros_like(p))

        if torch.is_tensor(p):  p  = p.cpu().numpy()
        if torch.is_tensor(sx): sx = sx.cpu().numpy()
        if torch.is_tensor(sy): sy = sy.cpu().numpy()

        if len(self.presence) == 0:
            for _ in range(self.window_size):
                self.presence.append(p)
                self.speed_x.append(sx)
                self.speed_y.append(sy)
        else:
            self.presence.append(p)
            self.speed_x.append(sx)
            self.speed_y.append(sy)

    def get_grid(self):
        frames = []
        for i in range(self.window_size):
            p = self.presence[i]
            sx = _normalize_value(self.speed_x[i], "obs_speed_x", self.norm_stats, cfg=self.cfg)
            sy = _normalize_value(self.speed_y[i], "obs_speed_y", self.norm_stats, cfg=self.cfg)

            if self.one_hot:
                mask_v = (p == 1).astype(np.float32)
                mask_w = (p == 2).astype(np.float32)
                mask_e = ((p == 3) | (p == 9)).astype(np.float32)
                frame_stack = np.stack([mask_v, mask_w, mask_e, sx, sy], axis=0)
            else:
                p_norm = np.where(p == 9, 3, p).astype(np.float32)
                frame_stack = np.stack([p_norm, sx, sy], axis=0)

            frames.append(frame_stack)

        return np.concatenate(frames, axis=0).astype(np.float32)


class CarlaObsWrapper:
    """
    Observation preprocessing wrapper for:
    - grid/scalar preprocessing
    - history stacking
    - normalization
    - spatial features
    - action mapping (discrete mode only)
    
    NOTE: Action post-processing (throttle floor, brake exclusivity, 
    steering smoothing) is now handled by CarlaEnv._process_action().
    This wrapper only handles observation preprocessing.
    """
    def __init__(self, norm_stats, device, action_mode=None, cfg=None):
        self.cfg = cfg if cfg is not None else bc_config
        self.norm_stats = norm_stats or {}
        self.device = device
        self.action_mode = action_mode or self.cfg.ACTION_MODE

        self.history = ObsHistory(
            one_hot=self.cfg.USE_ONE_HOT_GRID,
            window_size=self.cfg.WINDOW_SIZE,
            norm_stats=self.norm_stats,
            cfg=self.cfg,
        )

    def reset(self):
        self.history.reset()

    def preprocess(self, obs):
        # Copy and normalize presence grid shape without mutating the caller's obs dict/array
        raw_presence = obs["presence"]
        if torch.is_tensor(raw_presence):
            presence = raw_presence.detach().cpu().numpy().copy()
        else:
            presence = np.array(raw_presence, copy=True)
        if presence.ndim == 1:
            presence = presence.reshape(25, 11)
        elif presence.ndim == 3:
            presence = presence.squeeze()

        # Remap ego ID 9 -> 3 on our local copy only
        presence[presence == 9] = 3

        # spatial features
        dist_front, dist_back, dist_left, dist_right = 10.0, 10.0, 5.0, 5.0
        if getattr(self.cfg, "USE_SPATIAL_FEATURES", False):
            dists = compute_spatial_distances(presence)
            dist_front = _normalize_value(dists[0], "obs_dist_front", self.norm_stats, cfg=self.cfg)
            dist_back  = _normalize_value(dists[1], "obs_dist_back", self.norm_stats, cfg=self.cfg)
            dist_left  = _normalize_value(dists[2], "obs_dist_left", self.norm_stats, cfg=self.cfg)
            dist_right = _normalize_value(dists[3], "obs_dist_right", self.norm_stats, cfg=self.cfg)

        # update history using the local remapped presence
        self.history.update({
            "presence": presence,
            "speed_x": obs.get("speed_x", np.zeros_like(presence)),
            "speed_y": obs.get("speed_y", np.zeros_like(presence)),
        })
        grid = self.history.get_grid()

        # scalars
        raw_lane_angle = wrap_angle_pi(obs["lane_angle"][0])
        lane_angle = _normalize_value(raw_lane_angle, "obs_lane_angle", self.norm_stats, cfg=self.cfg)
        lane_pos   = _normalize_value(obs["ego_in_lane_position_x"][0], "obs_ego_in_lane_position_x", self.norm_stats, cfg=self.cfg)
        speed_x    = _normalize_value(obs["ego_speed_x"][0], "obs_ego_speed_x", self.norm_stats, cfg=self.cfg)
        speed_y    = _normalize_value(obs["ego_speed_y"][0], "obs_ego_speed_y", self.norm_stats, cfg=self.cfg)

        if getattr(self.cfg, "USE_SPATIAL_FEATURES", False):
            # ORDER MUST MATCH BCDataset.add_scalar order (imitation/datasets/bc_dataset.py):
            # [lane_angle, lane_pos, speed_x, speed_y, dist_front, dist_LEFT, dist_RIGHT, dist_BACK].
            # The wrapper previously fed [.., dist_front, dist_BACK, dist_LEFT, dist_RIGHT] —
            # three of eight scalars PERMUTED between training and driving, so at eval time the
            # policy read "car on the left" as "car behind", etc. Training metrics can never
            # catch this class of bug; only closed-loop driving degrades.
            scalars = np.array([lane_angle, lane_pos, speed_x, speed_y,
                                dist_front, dist_left, dist_right, dist_back], dtype=np.float32)
        else:
            scalars = np.array([lane_angle, lane_pos, speed_x, speed_y], dtype=np.float32)

        return grid, scalars

    def to_tensor(self, grid, scalars):
        grid_t = torch.tensor(grid, dtype=torch.float32).unsqueeze(0).to(self.device)
        scal_t = torch.tensor(scalars, dtype=torch.float32).unsqueeze(0).to(self.device)
        return grid_t, scal_t

    def map_action_for_env(self, action):
        """Maps discrete action indices to environment action format."""
        speed, turn = action
        if getattr(self.cfg, "SIMPLIFY_ACTIONS", SIMPLIFIED_ACTION_SPACE):
            if getattr(self.cfg, "REMOVE_REVERSE", getattr(bc_config, "REMOVE_REVERSE", True)):
                if speed == 3:
                    speed = 4
            if getattr(self.cfg, "REMOVE_NO_TURN", getattr(bc_config, "REMOVE_NO_TURN", True)):
                if turn == 2:
                    turn = 3
        return [speed, turn]