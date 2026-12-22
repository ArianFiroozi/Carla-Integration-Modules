"""
Canonical continuous action post-processing shared by CarlaEnv and BC/RL datasets.

Kept free of `carla` imports so offline dataset/training code runs without CARLA installed.
"""

import numpy as np

# Single source of truth for longitudinal throttle dead-zone floor.
THROTTLE_FLOOR_MIN = 0.05
THROTTLE_FLOOR_VALUE = 0.13


def process_continuous_action(action):
    """
    Apply deterministic net-longitudinal post-processing to a single raw continuous action.

    Args:
        action: sequence/np.array [throttle, brake, steer] in [0,1], [0,1], [-1,1]

    Returns:
        np.ndarray [throttle, brake, steer] post-processed (float32)
    """
    throttle = float(np.clip(action[0], 0.0, 1.0))
    brake = float(np.clip(action[1], 0.0, 1.0))
    steer = float(np.clip(action[2], -1.0, 1.0))

    # Net longitudinal control: pedals combine into a signed net command so a
    # throttle+brake hedge resolves to its net effect while preserving light braking.
    net = throttle - brake
    if net >= 0.0:
        throttle, brake = net, 0.0
        if THROTTLE_FLOOR_MIN < throttle < THROTTLE_FLOOR_VALUE:
            throttle = THROTTLE_FLOOR_VALUE
    else:
        throttle, brake = 0.0, -net

    return np.array([throttle, brake, steer], dtype=np.float32)


def process_continuous_actions_batch(actions):
    """
    Vectorized equivalent of `process_continuous_action` for an (N, 3) array.

    Computes intermediate net-longitudinal arithmetic in float64 to remain bit-for-bit
    identical to per-row `process_continuous_action` calls on both float32 and float64 inputs.
    """
    arr = np.asarray(actions, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"Expected continuous actions of shape (N, 3), got {arr.shape}")

    t = np.clip(arr[:, 0], 0.0, 1.0)
    b = np.clip(arr[:, 1], 0.0, 1.0)
    s = np.clip(arr[:, 2], -1.0, 1.0)

    net = t - b
    pos = net >= 0.0
    out_t = np.where(pos, net, 0.0)
    out_b = np.where(pos, 0.0, -net)

    floor_mask = pos & (out_t > THROTTLE_FLOOR_MIN) & (out_t < THROTTLE_FLOOR_VALUE)
    out_t = np.where(floor_mask, THROTTLE_FLOOR_VALUE, out_t)

    return np.stack([out_t, out_b, s], axis=1).astype(np.float32)
