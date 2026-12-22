import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from collections import Counter
import argparse
import json
import time
from config import bc_config
from .utils.viz import *
from .utils.stats import *
from utils.seed_utils import seed_everything
from config import general_config
from utils.reward_compiler import compile_reward
seed_everything(bc_config.GLOBAL_SEED)

ROOT = Path(__file__).resolve().parents[0]
PROJECT_ROOT = Path(__file__).resolve().parent

DEMO_DIRS = bc_config.DEMO_LIST
if bc_config.ACTION_MODE == "discrete":
    BC_OUT_PATH = bc_config.DISCRETE_DATASET_PATH
else:
    BC_OUT_PATH = bc_config.CONTINUOUS_DATASET_PATH
RNG_SEED = bc_config.BUILD_RNG_SEED
RL_OUT_PATH = bc_config.RL_REPLAY_BUFFER_PATH
# Window Size configuration 
WINDOW_SIZE = bc_config.WINDOW_SIZE

# Termination Filtering
DROP_TERMINATED = bc_config.DROP_TERMINATED
DROP_LAST_N_BEFORE_TERMINATION = bc_config.DROP_LAST_N_BEFORE_TERMINATION

# Idle / Silence Filtering
FILTER_IDLE_FRAMES = bc_config.FILTER_IDLE_FRAMES
IDLE_FILTER_MODE = bc_config.IDLE_FILTER_MODE
IDLE_SPEED_THRESHOLD = bc_config.IDLE_SPEED_THRESHOLD
IDLE_THROTTLE_THRESHOLD = bc_config.IDLE_THROTTLE_THRESHOLD
IDLE_BRAKE_THRESHOLD = bc_config.IDLE_BRAKE_THRESHOLD

# Action Maps & Discrete
SPEED_MAP = bc_config.SPEED_MAP
TURN_MAP = bc_config.TURN_MAP
JOINT_KEEP_PROBS = bc_config.JOINT_KEEP_PROBS


# Observation Bounds
OBS_BOUNDS = bc_config.OBS_BOUNDS

# Optional simplification
SIMPLIFY_ACTIONS = bc_config.SIMPLIFY_ACTIONS
REMOVE_REVERSE = bc_config.REMOVE_REVERSE
REMOVE_NO_TURN = bc_config.REMOVE_NO_TURN
 
# Mirror augmentation
MIRROR_DATASET = bc_config.MIRROR_DATASET
MIRROR_STEERING_THRESHOLD = bc_config.MIRROR_STEERING_THRESHOLD



USE_SPATIAL_FEATURES=  bc_config.USE_SPATIAL_FEATURES

# Target keys mapping
TARGET_RENAME_KEYS = ["obs_throttle", "obs_brake", "obs_steering_angle", "obs_reverse"]
GRID_KEYS = ["obs_presence", "obs_speed_x", "obs_speed_y"]


def init_stats():
    """Initializes and returns a clean dictionary for tracking dataset statistics."""
    return {
        "total_frames": 0,
        "obs_violations": Counter(),
        "obs_violation_frames": 0,
        "idle_frames_trimmed": 0,
        "terminated_dropped": 0,
        "truncated_dropped": 0,
        "pre_termination_dropped": 0,
        "sampling_dropped": 0, 
        "kept": 0,
    }

def to_plain(obj):
    if isinstance(obj, dict):
        return {k: to_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_plain(x) for x in obj]
    if isinstance(obj, (np.generic,)):
        return obj.item()
    if hasattr(obj, "__int__") and not isinstance(obj, bool):
        return int(obj)
    return obj

def _safe_relpath(path, root):
    resolved = Path(path).resolve()
    try:
        return str(resolved.relative_to(root))
    except ValueError:
        return str(resolved)


def save_dataset_meta(stats, obs_keys, obs_shapes, total_kept, files, mode, norm_stats=None):
    """Save dataset metadata (.meta.json) next to the .npz file."""
    clean_stats = to_plain(stats)
    pipeline_config = {
        "mode": mode,
        "window_size": WINDOW_SIZE,
        "simplify_actions": SIMPLIFY_ACTIONS,
        "remove_reverse": REMOVE_REVERSE,
        "remove_no_turn": REMOVE_NO_TURN,
        "idle_trim_enabled": FILTER_IDLE_FRAMES,
        "idle_speed_threshold": IDLE_SPEED_THRESHOLD,
        "idle_throttle_threshold": IDLE_THROTTLE_THRESHOLD,
        "mirror_enabled": MIRROR_DATASET,
        "mirror_steering_threshold": MIRROR_STEERING_THRESHOLD,
        "use_spatial_features": USE_SPATIAL_FEATURES
    }

    meta = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dataset_path": _safe_relpath(BC_OUT_PATH, PROJECT_ROOT),
        "source_files": [_safe_relpath(f, PROJECT_ROOT) for f in files],
        "total_samples": int(total_kept),
        "observation_keys": list(obs_keys),
        "observation_shapes": {k: list(v) for k, v in obs_shapes.items()},
        "stats": clean_stats,
        "pipeline_config": pipeline_config,
    }
    
    if norm_stats is not None:
        meta["normalization_stats"] = norm_stats

    meta_path = BC_OUT_PATH.with_suffix(".meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[META] saved → {meta_path}")

def gather_demo_files(dirs):
    """Collects all .npz demo files from given directories."""
    all_files = []
    for d in dirs:
        path = Path(d)

        # A configured directory that is missing or empty is a CONFIG/SYNC ERROR, not a
        # shrug: silently continuing is how the 2026-07-09 BC got trained on 55 intervention
        # files instead of the 178-demo main dataset. Fail loudly instead.
        if not path.exists():
            raise FileNotFoundError(
                f"[DATA FATAL] DEMO_LIST directory does not exist: {path}\n"
                f"  Fix DEMO_LIST in config/bc_config.py or restore/sync the demo data.")

        found = sorted(path.glob("*.npz"))
        if not found:
            raise FileNotFoundError(
                f"[DATA FATAL] DEMO_LIST directory contains no .npz demos: {path}\n"
                f"  Fix DEMO_LIST in config/bc_config.py or restore/sync the demo data.")
        print(f"[DATA] Found {len(found)} demos in {path.resolve()}")
        all_files.extend(found)

    assert len(all_files) > 0, "No demo files found in any provided directory."
    print(f"[DATA] Total demos collected: {len(all_files)}\n")

    return sorted(all_files)




def compute_spatial_distances(grid_2d):
    """
    Computes the distance to the nearest obstacle in 4 directions (front, back, left, right).

    Args:
        grid_2d (np.ndarray): A 2D array representing the bird's-eye view.

    Returns:
        np.ndarray: A float32 array of shape (4,) containing distances
                    in the order [front, back, left, right].
    """
    
    MAX_FRONT = 10.0
    MAX_BACK = 10.0
    MAX_SIDE = 5.0

    dist_front = MAX_FRONT
    dist_back  = MAX_BACK
    dist_right  = MAX_SIDE
    dist_left = MAX_SIDE

    # Find the ego vehicle's position
    ego_positions = np.argwhere(grid_2d == 9)
    if len(ego_positions) == 0:
        # Return default max distances if ego is not found
        return np.array([dist_front, dist_back, dist_left, dist_right], dtype=np.float32)

    ego_y, ego_x = ego_positions[0]
    

    # High row index is front, so we look from ego_y + 1 to the end.
    column_in_front = grid_2d[ego_y + 1:, ego_x]
    obstacles_ahead = np.argwhere((column_in_front == 1) |(column_in_front == 2))
    if len(obstacles_ahead) > 0:
        # The first obstacle found is the closest one
        closest_obs_y = obstacles_ahead[0][0]
        dist_front = float(closest_obs_y + 1) # +1 because index 0 is 1 cell away


    # Low row index is back, so we look from the start up to ego_y.
    # We reverse the array `[::-1]` so the closest obstacle is at the first index.
    column_behind = grid_2d[:ego_y, ego_x][::-1]
    obstacles_behind = np.argwhere((column_behind == 1)| (column_behind == 2))
    if len(obstacles_behind) > 0:
        closest_obs_y = obstacles_behind[0][0]
        dist_back = float(closest_obs_y + 1)


    # Low col index is left, so we look from the start up to ego_x.
    # We reverse `[::-1]` to find the closest one first.
    row_to_left = grid_2d[ego_y, :ego_x][::-1]
    
    obstacles_left = np.argwhere((row_to_left == 1) | (row_to_left == 2))
    if len(obstacles_left) > 0:
        closest_obs_x = obstacles_left[0][0]
        dist_left = float(closest_obs_x + 1)

    # Slice the grid for the row to the right of the ego
    # High col index is right, so we look from ego_x + 1 to the end.
    row_to_right = grid_2d[ego_y, ego_x + 1:]
    obstacles_right = np.argwhere((row_to_right == 1) | (row_to_right == 2))
    if len(obstacles_right) > 0:
        closest_obs_x = obstacles_right[0][0]
        dist_right = float(closest_obs_x + 1)
        
    return np.array([dist_front, dist_back, dist_left, dist_right], dtype=np.float32)


def add_spatial_features(d):
    """
    Wrapper function to compute and add spatial distances for an entire episode.
    """
    if not USE_SPATIAL_FEATURES or "obs_presence" not in d:
        return
            
    presence_grids = d["obs_presence"]
    T = presence_grids.shape[0]
    

    dist_front = np.zeros((T, 1), dtype=np.float32)
    dist_back = np.zeros((T, 1), dtype=np.float32)
    dist_left = np.zeros((T, 1), dtype=np.float32)
    dist_right = np.zeros((T, 1), dtype=np.float32)
    
    for t in range(T):
        dists = compute_spatial_distances(presence_grids[t])
        dist_front[t, 0] = dists[0]
        dist_back[t, 0]  = dists[1]
        dist_left[t, 0]  = dists[2]
        dist_right[t, 0] = dists[3]
            
    d["obs_dist_front"] = dist_front
    d["obs_dist_back"] = dist_back
    d["obs_dist_left"] = dist_left
    d["obs_dist_right"] = dist_right


# ==============================================================================
# 1. FILTERING LOGIC
# ==============================================================================

def get_idle_trim_mask(d):
    speed = np.abs(d["obs_ego_speed_x"].reshape(-1))
    throttle = d["obs_throttle"].reshape(-1)
    brake = d["obs_brake"].reshape(-1)
    
    is_idle = (speed < IDLE_SPEED_THRESHOLD) & \
              (throttle < IDLE_THROTTLE_THRESHOLD) & \
              (brake < IDLE_BRAKE_THRESHOLD)
              
    trim_mask = np.zeros(len(speed), dtype=bool)
    if IDLE_FILTER_MODE == "all":
        trim_mask = is_idle
    elif IDLE_FILTER_MODE == "start":
        non_idle_idx = np.where(~is_idle)[0]
        if len(non_idle_idx) > 0:
            trim_mask[:non_idle_idx[0]] = True
        else:
            trim_mask[:] = True
    else:
        raise ValueError(f"Unknown IDLE_FILTER_MODE: {IDLE_FILTER_MODE}")       
            
    return trim_mask

def validate_observations(d, stats):
    T = next(iter(d.values())).shape[0]
    valid_mask = np.ones(T, dtype=bool)
    for obs_key, bounds in OBS_BOUNDS.items():
        
        if obs_key not in d: 
            continue
        
        x_flat = d[obs_key].reshape(T, -1)
        
        violated_any = ((x_flat < bounds["low"]) | (x_flat > bounds["high"])).any(axis=1)
        if violated_any.sum() > 0:
            stats["obs_violations"][obs_key] += int(violated_any.sum())
            
            valid_mask &= ~violated_any
    stats["obs_violation_frames"] += int((~valid_mask).sum())
    return valid_mask

def should_keep_discrete(action, rng):
    speed, turn = map(int, action)
    return rng.random() < JOINT_KEEP_PROBS.get((speed, turn), 1.0)

def compute_episode_mask(d, stats, mode, rng):
    """Evaluates all filters on the raw episode. Returns boolean mask of shape (T,)."""
    T = d["actions"].shape[0]
    stats["total_frames"] += T
    mask = validate_observations(d, stats)

    if FILTER_IDLE_FRAMES:
        idle_trim_mask = get_idle_trim_mask(d)
        stats["idle_frames_trimmed"] += int(idle_trim_mask.sum())
        mask[idle_trim_mask] = False

    terminated = d["terminated"].astype(bool)
    truncated = d["truncated"].astype(bool)
    term_idx = int(np.argmax(terminated)) if terminated.any() else None

    if DROP_TERMINATED:
        stats["terminated_dropped"] += np.sum(terminated)
        stats["truncated_dropped"] += np.sum(truncated)
        mask &= ~(terminated | truncated)

    if term_idx is not None and DROP_LAST_N_BEFORE_TERMINATION > 0:
        start = max(0, term_idx - DROP_LAST_N_BEFORE_TERMINATION)
        stats["pre_termination_dropped"] += np.sum(mask[start:term_idx + 1])
        mask[start:term_idx + 1] = False

    if mode == "discrete":
        actions = d["actions"]
        for t in range(T):
            if mask[t]:
                if not should_keep_discrete(actions[t], rng):
                    mask[t] = False
                    stats["sampling_dropped"] += 1

    return mask

# ==============================================================================
# 2. DATASET AUGMENTATION & FORMATTING
# ==============================================================================
def wrap_lane_angle(d):
    """Normalize lane angle to [-pi, pi]."""
    if "obs_lane_angle" in d:
        lane = d["obs_lane_angle"].astype(np.float32)
        lane = (lane + np.pi) % (2 * np.pi) - np.pi
        d["obs_lane_angle"] = lane

def remap_presence_grid(out_obs, mapping=None, verify=True):
    """Remaps presence IDs across ALL time steps seamlessly."""
    if mapping is None:
        mapping = {0: 0, 1: 1, 2: 2, 9: 3}

    target_key = "next_obs_presence" if "next_obs_presence" in out_obs else "obs_presence"
    grid = out_obs[target_key]

    if verify:
        values, counts = np.unique(grid, return_counts=True)
        print("\n[PRESENCE] BEFORE remapping:")
        for v, c in zip(values, counts):
            print(f"value {v}: {c}")

    remapped = np.zeros_like(grid, dtype=np.int32)
    for old, new in mapping.items():
        remapped[grid == old] = new

    out_obs[target_key] = remapped.astype(np.float32)

    if verify:
        values, counts = np.unique(remapped, return_counts=True)
        print("\n[PRESENCE] AFTER remapping:")
        for v, c in zip(values, counts):
            print(f"value {v}: {c}")

    return out_obs


def _compute_mirror_mask(out_obs, out_actions, mode):
    """Compute boolean selection mask for horizontal mirror augmentation."""
    prefix = "next_" if any(k.startswith("next_") for k in out_obs) else ""
    steer_key = f"{prefix}obs_steering_angle"
    if steer_key not in out_obs:
        return None
    if mode == "continuous":
        steer = out_obs[steer_key].reshape(-1)
        return np.abs(steer) > MIRROR_STEERING_THRESHOLD
    right_idx = 0
    left_idx = 1
    turn = out_actions[:, 1]
    return (turn == left_idx) | (turn == right_idx)


def apply_mirror_augmentation(out_obs, out_actions, mode, mirror_mask=None):
    """
    Mirrors dataset. Flips grids horizontally, negates lateral/steering variables
    (including obs_ego_speed_y and continuous action steer), swaps obs_dist_left/right,
    and supports both `obs_*` and `next_obs_*` observation dictionaries.
    Works across temporal windows of shape [Batch, Window, H, W].
    """
    prefix = "next_" if any(k.startswith("next_") for k in out_obs) else ""
    if mirror_mask is None:
        mirror_mask = _compute_mirror_mask(out_obs, out_actions, mode)
        if mirror_mask is None:
            return out_obs, out_actions

    m = int(mirror_mask.sum())
    if m == 0:
        return out_obs, out_actions

    n_obs = len(mirror_mask)
    obs_m = {k: v[mirror_mask].copy() for k, v in out_obs.items()}

    # Mirror Actions only when `out_actions` matches `out_obs` length (avoids double-mirroring
    # when mirroring `out_next_rl` with an already-augmented `out_actions_rl`).
    mirror_actions = out_actions is not None and len(out_actions) == n_obs
    if mirror_actions:
        act_m = out_actions[mirror_mask].copy()
        if mode == "discrete":
            right_idx, left_idx = 0, 1
            is_left = act_m[:, 1] == left_idx
            is_right = act_m[:, 1] == right_idx
            act_m[is_left, 1] = right_idx
            act_m[is_right, 1] = left_idx
        else:
            if act_m.ndim == 2 and act_m.shape[1] >= 3:
                act_m[:, 2] = -act_m[:, 2]

    # Mirror Observations
    lateral_negate_keys = {
        "obs_steering_angle",
        "obs_lane_angle",
        "obs_ego_in_lane_position_x",
        "obs_ego_speed_y",
    }
    for k, v in list(obs_m.items()):
        base_k = k[5:] if k.startswith("next_") else k
        if base_k in lateral_negate_keys:
            obs_m[k] = -v
        elif base_k in GRID_KEYS:
            flipped = np.flip(v, axis=-1)
            # Lateral speed left becomes right, so it must ALSO be negated
            if base_k == "obs_speed_y":
                flipped = -flipped
            obs_m[k] = flipped

    # Swap left and right spatial distances after horizontal flip
    left_dist_k = f"{prefix}obs_dist_left"
    right_dist_k = f"{prefix}obs_dist_right"
    if left_dist_k in obs_m and right_dist_k in obs_m:
        obs_m[left_dist_k], obs_m[right_dist_k] = (
            obs_m[right_dist_k].copy(),
            obs_m[left_dist_k].copy(),
        )

    out_obs_aug = {k: np.concatenate([out_obs[k], obs_m[k]], axis=0) for k in out_obs}
    if mirror_actions:
        out_actions_aug = np.concatenate([out_actions, act_m], axis=0)
    else:
        out_actions_aug = out_actions

    print(f"[MIRROR] Added {m} mirrored samples (dataset size -> {len(next(iter(out_obs_aug.values())))})")
    return out_obs_aug, out_actions_aug

def simplify_actions(out_obs, out_actions):
    """Simplifies the discrete action space by optionally removing Reverse / No Turn."""
    speed, turn = out_actions[:, 0], out_actions[:, 1]
    keep_mask = np.ones(len(out_actions), dtype=bool)

    if REMOVE_REVERSE: keep_mask &= (speed != 3)
    if REMOVE_NO_TURN: keep_mask &= (turn != 2)

    new_act = out_actions[keep_mask].copy()
    new_obs = {k: v[keep_mask] for k, v in out_obs.items()}

    for col in [0, 1]:
        unique_vals = sorted(np.unique(new_act[:, col]))
        mapping = {old: new for new, old in enumerate(unique_vals)}
        for old, new in mapping.items():
            new_act[new_act[:, col] == old, col] = new

    return new_obs, new_act

# ==============================================================================
# 3. PIPELINE PASSES (Memory-efficient Pre-allocation)
# ==============================================================================

def _select_valid_indices(mask, terminated):
    """
    Select episode indices that have full history (`>= WINDOW_SIZE - 1`) and either
    have a recorded next frame (`< T - 1`) or are a true terminal crash (`terminated[t]`,
    whose `done=1` masks `next_obs` in Bellman backups). Shared by pass_1 and pass_2
    so pre-allocated counts and written rows always match exactly.
    """
    T = len(mask)
    valid_indices = np.where(mask)[0]
    if T == 0 or len(valid_indices) == 0:
        return valid_indices[:0]
    term_arr = np.asarray(terminated, dtype=bool)
    in_history = valid_indices >= (WINDOW_SIZE - 1)
    has_next_or_terminal = (valid_indices < (T - 1)) | term_arr[valid_indices]
    return valid_indices[in_history & has_next_or_terminal]


def pass_1_compute_masks(files, stats, mode, rng):
    """Calculates exactly how many valid windows each file yields."""
    keep_masks = []
    total_kept = 0
    obs_keys = None
    obs_shapes = {}

    for f in files:
        d_raw = np.load(f, allow_pickle=True)
        d = {k: v for k, v in d_raw.items()}
        wrap_lane_angle(d)

        add_spatial_features(d)

        if obs_keys is None:
            obs_keys = [k for k in d.keys() if k.startswith("obs_")]
            for k in obs_keys:
                obs_shapes[k] = (1,) if d[k].ndim == 1 else d[k].shape[1:]

        mask = compute_episode_mask(d, stats, mode, rng)
        valid_indices = _select_valid_indices(mask, d["terminated"])
        total_kept += int(len(valid_indices))
        keep_masks.append(mask)

    stats["kept"] = total_kept
    return keep_masks, total_kept, obs_keys, obs_shapes




def pass_2_build_dataset(files, keep_masks, total_kept, obs_keys, obs_shapes):
    out_obs = {}
    out_next_obs = {} # NEW: Track next observation states (s') for RL algorithms

    # Pre-allocate arrays
    for k in obs_keys:
        if k in GRID_KEYS:
            H, W = obs_shapes[k]
            out_obs[k] = np.empty((total_kept, WINDOW_SIZE, H, W), dtype=np.float32)
            out_next_obs[f"next_{k}"] = np.empty((total_kept, WINDOW_SIZE, H, W), dtype=np.float32) # Allocate s' spatial tracking
        else:
            out_obs[k] = np.empty((total_kept, *obs_shapes[k]), dtype=np.float32)
            out_next_obs[f"next_{k}"] = np.empty((total_kept, *obs_shapes[k]), dtype=np.float32) # Allocate s' scalar tracking

    # Ensure correct action dimensions based on the action space mode
    if bc_config.ACTION_MODE == "discrete":
        out_actions = np.empty((total_kept, 2), dtype=np.int64)
    else:
        out_actions = np.empty((total_kept, 3), dtype=np.float32)

    out_rewards = np.empty((total_kept,), dtype=np.float32) # Array for compiled rewards
    out_dones = np.zeros((total_kept,), dtype=np.float32) # Explicit terminal flags tracking for RL

    idx = 0

    for f, mask in zip(files, keep_masks):
        d_raw = np.load(f, allow_pickle=True)
        d = {k: v for k, v in d_raw.items()}   # make it mutable
        wrap_lane_angle(d)

        add_spatial_features(d)

        valid_indices = _select_valid_indices(mask, d["terminated"])
        n = len(valid_indices)

        if n == 0:
            continue

        last_frame = len(mask) - 1

        # WINDOW STARTS → shape (n,)
        window_starts = valid_indices - (WINDOW_SIZE - 1)

        # Build (n, WINDOW_SIZE) table of indices
        index_table = window_starts[:, None] + np.arange(WINDOW_SIZE)

        # Shift temporal indexing look-ahead step forward; clamp terminal crash frame T-1
        # safely in-bounds (its done=1 masks next_obs in RL Bellman targets).
        next_index_table = np.minimum(index_table + 1, last_frame)

        # 1. Batch copy GRID KEYS
        for k in GRID_KEYS:
            out_obs[k][idx:idx+n] = d[k][index_table]
            out_next_obs[f"next_{k}"][idx:idx+n] = d[k][next_index_table] # Copy next state grids

        # 2. Batch copy scalars
        scalar_src = valid_indices
        scalar_next_src = np.minimum(valid_indices + 1, last_frame) # Target indices for s' tracking
        for k in obs_keys:
            if k not in GRID_KEYS:
                out_obs[k][idx:idx+n] = d[k][scalar_src]
                out_next_obs[f"next_{k}"][idx:idx+n] = d[k][scalar_next_src] # Copy next state scalars

        # 3. Actions
        if bc_config.ACTION_MODE == "discrete":
            out_actions[idx:idx+n] = d["actions"][scalar_src]
        else:
            # Safely grab the continuous floats (checking both 'obs_' and 'target_' prefixes)
            t = d.get("obs_throttle", d.get("target_throttle"))[scalar_src].flatten()
            b = d.get("obs_brake", d.get("target_brake"))[scalar_src].flatten()
            s = d.get("obs_steering_angle", d.get("target_steering_angle"))[scalar_src].flatten()
            
            # Stack them into the 3-column array [throttle, brake, steer]
            out_actions[idx:idx+n] = np.column_stack([t, b, s])
            
        out_dones[idx:idx+n] = d["terminated"][scalar_src].astype(np.float32) # Extract clean terminal boundaries
        # 4. COMPILE REWARDS
        for i, src_idx in enumerate(scalar_src):
            # Attempt to extract the rich info dict
            step_info = {k[5:]: d[k][src_idx] for k in d.keys() if k.startswith("info_")}

            if step_info:
                # We have the new data format!
                # Demos recorded before lead_gap_m existed get the presence-grid fallback so
                # relabeled proximity penalties stay consistent with the online reward.
                if 'lead_gap_m' not in step_info and 'obs_presence' in d:
                    step_info['obs_presence'] = d['obs_presence'][src_idx]
                compiled_reward, _ = compile_reward(step_info, general_config, mode="info", is_tensor=False)
            else:
                # We have the old data format! Calculate smoothness manually.
                # Use max(0, src_idx - 1) to safely look backward without array out-of-bounds
                steer_curr = float(d["obs_steering_angle"][src_idx])
                steer_prev = float(d["obs_steering_angle"][max(0, src_idx - 1)])
                throttle_curr = float(d["obs_throttle"][src_idx])
                throttle_prev = float(d["obs_throttle"][max(0, src_idx - 1)])

                step_obs = {
                    'obs_ego_speed_x': float(d["obs_ego_speed_x"][src_idx]),
                    'obs_ego_speed_y': float(d["obs_ego_speed_y"][src_idx]),
                    'obs_lane_angle': float(d["obs_lane_angle"][src_idx]),
                    'obs_ego_in_lane_position_x': float(d["obs_ego_in_lane_position_x"][src_idx]),
                    'obs_throttle': throttle_curr,
                    'obs_brake': float(d["obs_brake"][src_idx]),
                    'obs_reverse': float(d["obs_reverse"][src_idx]),
                    'terminated': float(d["terminated"][src_idx]),
                    'steer_change': abs(steer_curr - steer_prev),
                    'throttle_change': abs(throttle_curr - throttle_prev)
                }
                if 'obs_presence' in d:   # proximity shaping from the grid (see reward_compiler)
                    step_obs['obs_presence'] = d['obs_presence'][src_idx]
                compiled_reward, _ = compile_reward(step_obs, general_config, mode="obs", is_tensor=False)
                
            out_rewards[idx + i] = compiled_reward

        idx += n

    if idx != total_kept:
        raise RuntimeError(
            f"[DATA FATAL] Dataset row count mismatch: allocated {total_kept}, wrote {idx}"
        )

    # SANITY GATE: continuous control targets must be physically plausible. Corrupt demo
    # files (e.g. round-1 interventions with throttle=9.0) must abort the build, not
    # silently poison a week of downstream training.
    if out_actions.dtype.kind == "f" and out_actions.shape[1] == 3:
        thr_max, brk_max = float(out_actions[:, 0].max()), float(out_actions[:, 1].max())
        steer_abs = float(np.abs(out_actions[:, 2]).max())
        if thr_max > 1.01 or brk_max > 1.01 or steer_abs > 1.01 or float(out_actions[:, :2].min()) < -0.01:
            raise ValueError(
                f"[DATA FATAL] Corrupt control targets in demo data: "
                f"throttle_max={thr_max:.2f}, brake_max={brk_max:.2f}, |steer|_max={steer_abs:.2f} "
                f"(expected throttle/brake in [0,1], steer in [-1,1]). "
                f"A source demo file is corrupt — inspect the directories in DEMO_LIST.")

    return out_obs, out_actions, out_rewards, out_next_obs, out_dones

# ==============================================================================
# 4. MAIN ORCHESTRATOR
# ==============================================================================

def compute_normalization_stats(out_obs):
    """
    Computes min, max, mean, and std for dataset features.
    - For scalar features, stats are computed across all samples.
    - For grid features (speed_x, speed_y), stats are computed ONLY from
      cells where a car is present (i.e., where obs_presence == 1).
    """
    norm_stats = {}
    
    # Define which keys represent sparse grids that need special handling
    sparse_grid_keys = ["obs_speed_x", "obs_speed_y"]
    presence_grid = out_obs.get("obs_presence")
    if presence_grid is None:
        print("[WARN] 'obs_presence' not found. Cannot compute masked stats for speed grids.")
        car_mask = None
    else:

        car_mask = (presence_grid == 1)

    for k, arr in out_obs.items():
    
        if k == "obs_presence":
            continue

        values_to_process = None

        if k in sparse_grid_keys and car_mask is not None:
  
            if arr.shape == car_mask.shape:
                values_to_process = arr[car_mask]
                print(f"[STATS] For '{k}', using {values_to_process.size} non-zero values for stats.")
            else:
                print(f"[WARN] Shape mismatch for '{k}' and 'obs_presence'. Falling back to global stats.")
                values_to_process = arr.flatten()
        else:
            # This is a scalar or other non-masked feature. Flatten and compute global stats.
            values_to_process = arr.flatten()

        # --- Compute and Store Statistics ---
        if values_to_process is not None and values_to_process.size > 0:
            norm_stats[k] = {
                "min": float(values_to_process.min()),
                "max": float(values_to_process.max()),
                "mean": float(values_to_process.mean()),
                "std": float(values_to_process.std())
            }
        else:
            # Handle cases where there might be no data (e.g., a dataset with no cars)
            print(f"[WARN] No data points found for '{k}' after masking. Using zero for stats.")
            norm_stats[k] = {"min": 0.0, "max": 0.0, "mean": 0.0, "std": 0.0}
            
    return norm_stats

def run_pipeline(mode, visualize=False, extra_dirs=None, upweight=1):
    print(f"[{mode.upper()}] Starting dataset pipeline with Window Size {WINDOW_SIZE}...")
    rng = np.random.default_rng(RNG_SEED)
    stats = init_stats()
    # Base demos (required). Then AGGREGATE extra dirs (e.g. DAgger interventions) into the
    # dataset, each replicated `upweight` times so the agent pays EXTRA attention to the
    # corrected failure states. Replicating files = replicating their kept samples downstream.
    files = list(gather_demo_files(DEMO_DIRS))
    if extra_dirs:
        upweight = int(max(1, upweight))
        extra_files = []
        for d in extra_dirs:
            p = Path(d)
            if not p.exists():
                print(f"[WARN] --extra-dir does not exist (skipping): {p}")
                continue
            found = sorted(p.glob("*.npz"))
            print(f"[AGGREGATE] {len(found)} extra demos in {p.resolve()}  (upweight x{upweight})")
            extra_files.extend(found)
        if extra_files:
            files = files + extra_files * upweight
            print(f"[AGGREGATE] Dataset now spans {len(files)} episode-files "
                  f"({len(extra_files)} unique interventions x{upweight}).\n")

    # =========================================================================
    # PASS A: RUN SUPERVISED LEARNING COMPILATION (BC POLICY FORMAT)
    # =========================================================================
    print(f"\n--- [PASS A] Generating BC Policy Dataset (Filtering Crashes) ---")
    keep_masks_bc, total_kept_bc, obs_keys_bc, obs_shapes_bc = pass_1_compute_masks(files, stats, mode, rng)
    assert total_kept_bc > 0, "No samples kept for BC! Check filtering/sampling rules."
    
    out_obs_bc, out_actions_bc, out_rewards_bc, _, _ = pass_2_build_dataset(
        files, keep_masks_bc, total_kept_bc, obs_keys_bc, obs_shapes_bc
    )
    
    out_obs_bc = remap_presence_grid(out_obs_bc, verify=False)
    if MIRROR_DATASET:
        bc_mirror_mask = _compute_mirror_mask(out_obs_bc, out_actions_bc, mode)
        if bc_mirror_mask is not None and int(bc_mirror_mask.sum()) > 0:
            out_obs_bc, out_actions_bc = apply_mirror_augmentation(
                out_obs_bc, out_actions_bc, mode, mirror_mask=bc_mirror_mask
            )
            out_rewards_bc = np.concatenate([out_rewards_bc, out_rewards_bc[bc_mirror_mask]], axis=0)
            total_kept_bc = len(out_actions_bc)
    if mode == "discrete" and SIMPLIFY_ACTIONS:
        out_obs_bc, out_actions_bc = simplify_actions(out_obs_bc, out_actions_bc)
        total_kept_bc = len(out_actions_bc)

    # =========================================================================
    # PASS B: RUN REINFORCEMENT LEARNING COMPILATION (SAC REPLAY BUFFER FORMAT)
    # =========================================================================
    print(f"\n--- [PASS B] Generating RL Replay Dataset (Retaining Crash History) ---")
    # Temporarily override configuration rules to capture the complete crash sequences
    global DROP_TERMINATED, DROP_LAST_N_BEFORE_TERMINATION
    old_drop_term = DROP_TERMINATED
    old_drop_n = DROP_LAST_N_BEFORE_TERMINATION
    
    DROP_TERMINATED = False
    DROP_LAST_N_BEFORE_TERMINATION = 0
    
    stats_rl = init_stats()
    keep_masks_rl, total_kept_rl, obs_keys_rl, obs_shapes_rl = pass_1_compute_masks(files, stats_rl, mode, rng)
    
    out_obs_rl, out_actions_rl, out_rewards_rl, out_next_rl, out_dones_rl = pass_2_build_dataset(
        files, keep_masks_rl, total_kept_rl, obs_keys_rl, obs_shapes_rl
    )
    
    out_obs_rl = remap_presence_grid(out_obs_rl, verify=False)
    out_next_rl = remap_presence_grid(out_next_rl, verify=False) # Ensure next state keys mirror processing updates
    
    if MIRROR_DATASET:
        rl_mirror_mask = _compute_mirror_mask(out_obs_rl, out_actions_rl, mode)
        if rl_mirror_mask is not None and int(rl_mirror_mask.sum()) > 0:
            out_obs_rl, out_actions_rl = apply_mirror_augmentation(
                out_obs_rl, out_actions_rl, mode, mirror_mask=rl_mirror_mask
            )
            # Re-run mirror logic over next-states with the exact same row mask so transitions stay aligned
            out_next_rl, _ = apply_mirror_augmentation(
                out_next_rl, out_actions_rl, mode, mirror_mask=rl_mirror_mask
            )
            out_rewards_rl = np.concatenate([out_rewards_rl, out_rewards_rl[rl_mirror_mask]], axis=0)
            out_dones_rl = np.concatenate([out_dones_rl, out_dones_rl[rl_mirror_mask]], axis=0)
            total_kept_rl = len(out_actions_rl)
        
    # Revert tracking boundaries back to safety baselines
    DROP_TERMINATED = old_drop_term
    DROP_LAST_N_BEFORE_TERMINATION = old_drop_n

    # Print summary information using Pass A metrics
    print_minmax_summary(out_obs_bc)
    print_trim_statistics(stats)
    
    if mode == "discrete":
        print_distribution_summary(out_actions_bc, files)
        if visualize:
            visualize_discrete(out_actions_bc, out_obs_bc)
    else:
        print_obs_continuous_stats(out_obs_bc)
        if visualize:
            visualize_continuous(out_obs_bc)

    # --- Compute Normalization Stats ---
    norm_stats = compute_normalization_stats(out_obs_bc)

    # --- Save Pass A: BC Policy Dataset ---
    # Rename target trackers to keep consistency with the supervised loader
    for k in TARGET_RENAME_KEYS:
        if k in out_obs_bc:
            out_obs_bc[f"target_{k[4:]}"] = out_obs_bc.pop(k)

    final_obs_bc = {k: v for k, v in out_obs_bc.items() if not k.startswith("info_")}
    save_dict_bc = {**final_obs_bc, "actions": out_actions_bc, "rewards": out_rewards_bc}
    np.savez_compressed(BC_OUT_PATH, **save_dict_bc)
    print(f"\n[BC DATASET] ✅ Saved Supervised Targets to: {BC_OUT_PATH.resolve()}")
    save_dataset_meta(stats, obs_keys_bc, obs_shapes_bc, total_kept_bc, files, mode=mode, norm_stats=norm_stats)

    # --- Save Pass B: RL Buffer Preloading Dataset ---
    # Strip any internal logging maps out to isolate pure numpy matrices
    final_obs_rl = {k: v for k, v in out_obs_rl.items() if not k.startswith("info_")}
    final_next_rl = {k: v for k, v in out_next_rl.items() if not k.startswith("info_")}
    

    save_dict_rl = {
        **final_obs_rl, 
        **final_next_rl, 
        "actions": out_actions_rl, 
        "rewards": out_rewards_rl, 
        "dones": out_dones_rl
    }
    np.savez_compressed(RL_OUT_PATH, **save_dict_rl)
    print(f"[RL DATASET] ✅ Saved Complete Sequence Transitions to: {RL_OUT_PATH.resolve()}")
    

    # NEW: Clone the metadata to the RL output path so the buffer loader finds it
    rl_meta_path = RL_OUT_PATH.with_suffix(".meta.json")
    with open(rl_meta_path, "w") as f:
        meta = {
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "dataset_path": _safe_relpath(RL_OUT_PATH, PROJECT_ROOT),
            "source_files": [_safe_relpath(f, PROJECT_ROOT) for f in files],
            "total_samples": int(total_kept_rl),
            "observation_keys": list(obs_keys_rl),
            "observation_shapes": {k: list(v) for k, v in obs_shapes_rl.items()},
            "normalization_stats": norm_stats
        }
        json.dump(meta, f, indent=2)
    print(f"[META] cloned for RL buffer → {rl_meta_path}")



# ==============================================================================
# 5. VIZ
# ==============================================================================



def compute_action_stats_from_dataset(out_actions):
    speed = out_actions[:, 0]
    turn = out_actions[:, 1]

    speed_counts = np.bincount(speed, minlength=5)
    turn_counts = np.bincount(turn, minlength=4)

    joint_counts = Counter(map(tuple, out_actions))

    stats = {
        "speed_counts": speed_counts,
        "turn_counts": turn_counts,
        "joint_counts": joint_counts
    }

    return stats


def visualize_discrete(out_actions, out_obs):
    """Discrete visualization entry point."""

    stats = compute_action_stats_from_dataset(out_actions)

    features = {k: v.reshape(-1) for k, v in out_obs.items()}

    plot_discrete_actions(stats)
    plot_joint_heatmap(stats["joint_counts"])
    plot_feature_distributions(features)


def visualize_continuous(out_obs):
    """Continuous visualization entry point."""

    features = {k: v.reshape(-1) for k, v in out_obs.items()}

    plot_continuous_deltas(features)
    plot_continuous_2d_relationships(features)
    plot_feature_distributions(features)




if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-path", type=str, default=None)
    parser.add_argument("--visualize", action="store_true")
    parser.add_argument("--action-mode", type=str, default=bc_config.ACTION_MODE, choices=["discrete", "continuous"])
    parser.add_argument("--extra-dirs", type=str, nargs="*", default=None,
                        help="Extra demo dirs to AGGREGATE in (DAgger loop: imitation/data/interventions_raw)")
    parser.add_argument("--upweight", type=int, default=1,
                        help="Replicate each --extra-dirs episode N times (emphasize corrected failure states)")
    args = parser.parse_args()

    if args.out_path:
        BC_OUT_PATH = Path(args.out_path)

    run_pipeline(mode=args.action_mode, visualize=args.visualize or bc_config.BUILD_VISUALIZE,
                 extra_dirs=args.extra_dirs, upweight=args.upweight)
