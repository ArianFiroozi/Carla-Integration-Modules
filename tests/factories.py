"""
Reusable synthetic factories for offline unit and integration tests.

All builders produce fresh, isolated objects (configs, observations, BEV grids,
and temporary .npz datasets) with zero dependency on live CARLA or global config state.
"""

import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterable, Optional, Sequence, Tuple

import numpy as np


def make_reward_cfg(**overrides: Any) -> SimpleNamespace:
    defaults = dict(
        TARGET_SPEED_MS=6.0,
        WEIGHT_PROGRESS=1.0,
        WEIGHT_CENTERING=0.4,
        LANE_ALPHA=0.5,
        WEIGHT_HEADING=0.2,
        PENALTY_STEER_DELTA=0.4,
        PENALTY_THROTTLE_DELTA=0.15,
        PENALTY_PEDAL_OVERLAP=-0.5,
        PENALTY_TERMINAL_CRASH=-10.0,
        PENALTY_LANE_INVASION=-0.5,
        PENALTY_ROLLING_BACKWARD=-0.5,
        STALL_SPEED_THRESHOLD=1.0,
        PENALTY_STALLING=-0.6,
        PENALTY_PROXIMITY=-0.8,
        PROXIMITY_DIST_M=12.0,
        PROXIMITY_LAT_HALFWIDTH_M=2.0,
        REWARD_SCALE_FACTOR=1.0,
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def make_bc_cfg(**overrides: Any) -> SimpleNamespace:
    defaults = dict(
        ACTION_MODE="continuous",
        SCALING_METHOD="z_score",
        MAX_SPEED=30.0,
        WINDOW_SIZE=1,
        USE_ONE_HOT_GRID=True,
        USE_SPATIAL_FEATURES=True,
        SIMPLIFY_ACTIONS=True,
        USE_CONTINUOUS_UNDERSAMPLING=False,
        UNDERSAMPLING_THRESHOLD=0.05,
        UNDERSAMPLING_PROBABILITY=0.6,
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def make_sample_norm_stats() -> Dict[str, Dict[str, float]]:
    return {
        "obs_speed_x": {"min": -2.0, "max": 12.0, "mean": 3.0, "std": 2.0},
        "obs_speed_y": {"min": -4.0, "max": 4.0, "mean": 0.0, "std": 1.0},
        "obs_lane_angle": {"min": -1.0, "max": 1.0, "mean": 0.0, "std": 0.2},
        "obs_ego_in_lane_position_x": {"min": -2.0, "max": 2.0, "mean": 0.0, "std": 0.5},
        "obs_ego_speed_x": {"min": 0.0, "max": 15.0, "mean": 6.0, "std": 2.5},
        "obs_ego_speed_y": {"min": -2.0, "max": 2.0, "mean": 0.0, "std": 0.5},
        "obs_dist_front": {"min": 1.0, "max": 12.0, "mean": 8.0, "std": 2.0},
        "obs_dist_back": {"min": 1.0, "max": 12.0, "mean": 9.0, "std": 2.0},
        "obs_dist_left": {"min": 1.0, "max": 5.0, "mean": 3.0, "std": 1.0},
        "obs_dist_right": {"min": 1.0, "max": 5.0, "mean": 3.5, "std": 1.0},
    }


def make_presence_grid(
    ego_val: int = 9,
    npcs: Sequence[Tuple[int, int]] = (),
    wall_cols: Iterable[int] = (0, 1, 9, 10),
    wall_cells: Sequence[Tuple[int, int]] = (),
    shape: Tuple[int, int] = (25, 11),
) -> np.ndarray:
    grid = np.zeros(shape, dtype=np.int64)
    for c in wall_cols:
        grid[:, c] = 2
    for r, c in wall_cells:
        grid[r, c] = 2
    for r, c in npcs:
        grid[r, c] = 1
    grid[shape[0] // 2, shape[1] // 2] = ego_val
    return grid


def make_raw_obs(
    presence: Optional[np.ndarray] = None,
    speed_x: Optional[np.ndarray] = None,
    speed_y: Optional[np.ndarray] = None,
    lane_angle: float = 0.05,
    lane_pos: float = 0.25,
    ego_speed_x: float = 5.5,
    ego_speed_y: float = 0.1,
    throttle: float = 0.35,
    brake: float = 0.0,
    steer: float = 0.02,
    reverse: float = 0.0,
) -> Dict[str, np.ndarray]:
    if presence is None:
        presence = make_presence_grid(ego_val=9, npcs=[(16, 5)])
    else:
        presence = np.array(presence, copy=True)
    sx = np.zeros_like(presence, dtype=np.float32) if speed_x is None else np.array(speed_x, dtype=np.float32, copy=True)
    sy = np.zeros_like(presence, dtype=np.float32) if speed_y is None else np.array(speed_y, dtype=np.float32, copy=True)
    return {
        "presence": presence,
        "speed_x": sx,
        "speed_y": sy,
        "lane_angle": np.array([lane_angle], dtype=np.float32),
        "ego_in_lane_position_x": np.array([lane_pos], dtype=np.float32),
        "ego_speed_x": np.array([ego_speed_x], dtype=np.float32),
        "ego_speed_y": np.array([ego_speed_y], dtype=np.float32),
        "max_speed": np.array([100.0], dtype=np.float32),
        "traffic_signs": np.zeros((5,), dtype=np.float32),
        "throttle": np.array([throttle], dtype=np.float32),
        "brake": np.array([brake], dtype=np.float32),
        "steering_angle": np.array([steer], dtype=np.float32),
        "reverse": np.array([reverse], dtype=np.float32),
    }


def make_aligned_reward_pair(
    speed_ms: float = 6.0,
    lane_angle: float = 0.0,
    lane_offset: float = 0.0,
    steer_change: float = 0.0,
    throttle_change: float = 0.0,
    throttle: float = 0.3,
    brake: float = 0.0,
    is_reversing: bool = False,
    is_lane_invaded: int = 0,
    is_terminal_crash: int = 0,
    lead_gap_m: float = 999.0,
    presence: Optional[np.ndarray] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Construct a geometrically matched (info_dict, obs_dict) pair where the road
    points along +X, lateral offset is perpendicular to road heading, and vehicle
    velocity is aligned with car heading (zero lateral slip).
    """
    car_fx = math.cos(lane_angle)
    car_fy = math.sin(lane_angle)
    v_sign = -1.0 if is_reversing else 1.0
    vx_world = v_sign * speed_ms * car_fx
    vy_world = v_sign * speed_ms * car_fy
    if presence is None:
        presence = make_presence_grid(ego_val=3, npcs=(), wall_cols=(0, 1, 9, 10))

    info = {
        "velocity_x": vx_world,
        "velocity_y": vy_world,
        "velocity_z": 0.0,
        "road_forward_x": 1.0,
        "road_forward_y": 0.0,
        "car_forward_x": car_fx,
        "car_forward_y": car_fy,
        "car_forward_z": 0.0,
        "vehicle_loc_x": 10.0,
        "vehicle_loc_y": lane_offset,
        "lane_center_x": 10.0,
        "lane_center_y": 0.0,
        "steer_change": steer_change,
        "throttle_change": throttle_change,
        "is_pedal_overlap": int(throttle > 0.1 and brake > 0.1),
        "is_lane_invaded": int(is_lane_invaded),
        "is_terminal_crash": int(is_terminal_crash),
        "lead_gap_m": float(lead_gap_m),
    }

    obs = {
        "obs_ego_speed_x": v_sign * speed_ms,
        "obs_ego_speed_y": 0.0,
        "obs_lane_angle": lane_angle,
        "obs_ego_in_lane_position_x": lane_offset,
        "obs_throttle": throttle,
        "obs_brake": brake,
        "obs_reverse": float(is_reversing),
        "terminated": float(is_terminal_crash),
        "steer_change": steer_change,
        "throttle_change": throttle_change,
        "obs_presence": presence,
    }
    return info, obs


def write_synthetic_raw_demo(
    path: Path,
    T: int = 12,
    terminated_at_end: bool = True,
    base_speed: float = 5.0,
    steer_val: float = 0.0,
) -> Path:
    """Write a synthetic raw demo .npz matching the map1_30car schema."""
    presence = np.stack([make_presence_grid(ego_val=9, npcs=[(16, 5)]) for _ in range(T)], axis=0).astype(np.int64)
    speed_x = np.zeros((T, 25, 11), dtype=np.float32)
    speed_y = np.zeros((T, 25, 11), dtype=np.float32)
    speed_x[:, 16, 5] = 4.0
    speed_y[:, 16, 5] = 0.25

    ego_vx = np.linspace(base_speed, base_speed + 0.5, T, dtype=np.float32).reshape(T, 1)
    ego_vy = np.full((T, 1), 0.1, dtype=np.float32)
    lane_ang = np.full((T, 1), 0.05, dtype=np.float32)
    lane_pos = np.full((T, 1), 0.2, dtype=np.float32)
    throttle = np.full((T, 1), 0.35, dtype=np.float32)
    brake = np.zeros((T, 1), dtype=np.float32)
    steer = np.full((T, 1), steer_val, dtype=np.float32)
    reverse = np.zeros((T, 1), dtype=np.float32)

    terminated = np.zeros((T,), dtype=bool)
    truncated = np.zeros((T,), dtype=bool)
    if terminated_at_end:
        terminated[-1] = True
    else:
        truncated[-1] = True
    dones = terminated | truncated

    np.savez_compressed(
        path,
        obs_presence=presence,
        obs_speed_x=speed_x,
        obs_speed_y=speed_y,
        obs_lane_angle=lane_ang,
        obs_traffic_signs=np.zeros((T, 5), dtype=np.float32),
        obs_max_speed=np.full((T, 1), 100.0, dtype=np.float32),
        obs_ego_speed_x=ego_vx,
        obs_ego_speed_y=ego_vy,
        obs_ego_in_lane_position_x=lane_pos,
        obs_throttle=throttle,
        obs_brake=brake,
        obs_steering_angle=steer,
        obs_reverse=reverse,
        actions=np.column_stack([throttle[:, 0], brake[:, 0], steer[:, 0]]).astype(np.float32),
        rewards=np.ones((T,), dtype=np.float32),
        terminated=terminated,
        truncated=truncated,
        dones=dones,
        t=np.arange(T, dtype=np.int32),
    )
    return path


def write_synthetic_rl_dataset(
    path: Path,
    episodes: int = 2,
    steps_per_ep: int = 6,
    norm_stats: Optional[Dict[str, Dict[str, float]]] = None,
    include_boundary_gap: bool = True,
) -> Path:
    """
    Write a compiled RL dataset `.npz` + `.meta.json` matching `dataset_rl_buffer.npz`.

    Episode 0 runs at ego_speed_x ~ 2.0..2.5 (next_obs at last step = 2.6),
    Episode 1 runs at ego_speed_x ~ 9.0..9.5 (distinct jump across boundary with done=0),
    making cross-episode `next_obs` leakage immediately detectable.
    """
    N = episodes * steps_per_ep
    obs_presence = np.zeros((N, 1, 25, 11), dtype=np.float32)
    next_obs_presence = np.zeros((N, 1, 25, 11), dtype=np.float32)
    obs_speed_x = np.zeros((N, 1, 25, 11), dtype=np.float32)
    next_obs_speed_x = np.zeros((N, 1, 25, 11), dtype=np.float32)
    obs_speed_y = np.zeros((N, 1, 25, 11), dtype=np.float32)
    next_obs_speed_y = np.zeros((N, 1, 25, 11), dtype=np.float32)

    obs_lane_angle = np.zeros((N, 1), dtype=np.float32)
    next_obs_lane_angle = np.zeros((N, 1), dtype=np.float32)
    obs_lane_pos = np.zeros((N, 1), dtype=np.float32)
    next_obs_lane_pos = np.zeros((N, 1), dtype=np.float32)
    obs_ego_vx = np.zeros((N, 1), dtype=np.float32)
    next_obs_ego_vx = np.zeros((N, 1), dtype=np.float32)
    obs_ego_vy = np.zeros((N, 1), dtype=np.float32)
    next_obs_ego_vy = np.zeros((N, 1), dtype=np.float32)

    obs_df = np.full((N, 1), 6.0, dtype=np.float32)
    obs_dl = np.full((N, 1), 3.0, dtype=np.float32)
    obs_dr = np.full((N, 1), 3.0, dtype=np.float32)
    obs_db = np.full((N, 1), 10.0, dtype=np.float32)
    next_obs_df = np.full((N, 1), 6.0, dtype=np.float32)
    next_obs_dl = np.full((N, 1), 3.0, dtype=np.float32)
    next_obs_dr = np.full((N, 1), 3.0, dtype=np.float32)
    next_obs_db = np.full((N, 1), 10.0, dtype=np.float32)

    actions = np.zeros((N, 3), dtype=np.float32)
    rewards = np.ones((N,), dtype=np.float32)
    dones = np.zeros((N,), dtype=np.float32)

    idx = 0
    for ep in range(episodes):
        base_v = 2.0 + ep * (7.0 if include_boundary_gap else 0.5)
        npc_row = 16 if ep == 0 else 20
        for t in range(steps_per_ep):
            obs_presence[idx, 0] = make_presence_grid(ego_val=3, npcs=[(npc_row, 5)])
            next_obs_presence[idx, 0] = make_presence_grid(ego_val=3, npcs=[(min(24, npc_row + 1), 5)])
            obs_speed_x[idx, 0, npc_row, 5] = base_v
            next_obs_speed_x[idx, 0, min(24, npc_row + 1), 5] = base_v + 0.1

            v_cur = base_v + 0.1 * t
            v_nxt = v_cur + 0.1
            obs_ego_vx[idx, 0] = v_cur
            next_obs_ego_vx[idx, 0] = v_nxt
            obs_lane_pos[idx, 0] = 0.1 * ep
            next_obs_lane_pos[idx, 0] = 0.1 * ep
            actions[idx] = [0.35, 0.0, 0.02 * (t - 2)]
            rewards[idx] = 1.0 + 0.01 * ep
            idx += 1

    np.savez_compressed(
        path,
        obs_presence=obs_presence,
        obs_speed_x=obs_speed_x,
        obs_speed_y=obs_speed_y,
        obs_lane_angle=obs_lane_angle,
        obs_ego_in_lane_position_x=obs_lane_pos,
        obs_ego_speed_x=obs_ego_vx,
        obs_ego_speed_y=obs_ego_vy,
        obs_dist_front=obs_df,
        obs_dist_left=obs_dl,
        obs_dist_right=obs_dr,
        obs_dist_back=obs_db,
        next_obs_presence=next_obs_presence,
        next_obs_speed_x=next_obs_speed_x,
        next_obs_speed_y=next_obs_speed_y,
        next_obs_lane_angle=next_obs_lane_angle,
        next_obs_ego_in_lane_position_x=next_obs_lane_pos,
        next_obs_ego_speed_x=next_obs_ego_vx,
        next_obs_ego_speed_y=next_obs_ego_vy,
        next_obs_dist_front=next_obs_df,
        next_obs_dist_left=next_obs_dl,
        next_obs_dist_right=next_obs_dr,
        next_obs_dist_back=next_obs_db,
        actions=actions,
        rewards=rewards,
        dones=dones,
    )

    stats = norm_stats if norm_stats is not None else make_sample_norm_stats()
    meta_path = path.with_suffix(".meta.json")
    meta_path.write_text(
        json.dumps({"total_samples": N, "normalization_stats": stats}, indent=2),
        encoding="utf-8",
    )
    return path
