import torch
import numpy as np


def _lead_gap_from_presence(presence, cell_length=2.0, is_tensor=False):
    """
    Approximate longitudinal center-to-center distance (m) to the nearest NPC vehicle
    (presence == 1) ahead, from the 25x11 ego-centric presence grid (ego at row H//2,
    col W//2; symmetric 3-column ego-lane corridor [ego_col-1, ego_col, ego_col+1]).
    Supports 2D (H, W), batched 3D (B, H, W), and stacked 4D (B, W_stack, H, W) inputs
    in both NumPy and PyTorch tensor modes. Returns 999.0 when no NPC is ahead.
    """
    try:
        if is_tensor and torch.is_tensor(presence):
            p = presence
            if p.ndim == 4:
                p = p[:, -1, :, :]
            if p.ndim == 2:
                H, W = p.shape
                if H < 15 or W < 7:
                    return torch.tensor(999.0, device=p.device, dtype=torch.float32)
                ego_row = H // 2
                ego_col = W // 2
                corridor = p[ego_row + 1:, ego_col - 1 : ego_col + 2]
                has_npc = ((corridor > 0.5) & (corridor < 1.5)).any(dim=-1)
                n_rows = has_npc.shape[0]
                row_dists = torch.arange(1, n_rows + 1, device=p.device, dtype=torch.float32) * float(cell_length)
                masked = torch.where(has_npc, row_dists, torch.full_like(row_dists, 999.0))
                return masked.min()
            if p.ndim == 3:
                B, H, W = p.shape
                if H < 15 or W < 7:
                    return torch.full((B,), 999.0, device=p.device, dtype=torch.float32)
                ego_row = H // 2
                ego_col = W // 2
                corridor = p[:, ego_row + 1:, ego_col - 1 : ego_col + 2]
                has_npc = ((corridor > 0.5) & (corridor < 1.5)).any(dim=-1)
                n_rows = has_npc.shape[1]
                row_dists = torch.arange(1, n_rows + 1, device=p.device, dtype=torch.float32) * float(cell_length)
                masked = torch.where(
                    has_npc,
                    row_dists.unsqueeze(0),
                    torch.full((1, 1), 999.0, device=p.device, dtype=torch.float32),
                )
                return masked.min(dim=-1).values
            return 999.0

        p = presence
        if hasattr(p, "detach"):
            p = p.detach().cpu().numpy()
        p = np.asarray(p)
        if p.ndim == 4:
            p = p[:, -1, :, :]
        if p.ndim == 3:
            B, H, W = p.shape
            if H < 15 or W < 7:
                return np.full((B,), 999.0, dtype=np.float32)
            ego_row = H // 2
            ego_col = W // 2
            corridor = p[:, ego_row + 1:, ego_col - 1 : ego_col + 2]
            has_npc = ((corridor > 0.5) & (corridor < 1.5)).any(axis=-1)
            n_rows = has_npc.shape[1]
            row_dists = np.arange(1, n_rows + 1, dtype=np.float32) * float(cell_length)
            masked = np.where(has_npc, row_dists[None, :], 999.0)
            return masked.min(axis=-1).astype(np.float32)
        if p.ndim != 2 or p.shape[0] < 15 or p.shape[1] < 7:
            return 999.0
        ego_row = p.shape[0] // 2
        ego_col = p.shape[1] // 2
        corridor = p[ego_row + 1:, ego_col - 1 : ego_col + 2]  # cells strictly ahead, symmetric ego-lane corridor
        occupied_rows = np.where(((corridor > 0.5) & (corridor < 1.5)).any(axis=1))[0]
        if occupied_rows.size == 0:
            return 999.0
        return float((occupied_rows[0] + 1) * cell_length)
    except Exception:
        return 999.0


def compile_reward(data, cfg, mode="info", is_tensor=False):
    """
    Unified Reward Compiler.
    - mode="info": Uses rich 3D vectors from CARLA environment.
    - mode="obs": Uses 2D trigonometry approximations from offline datasets.
    """
    def clip(val, min_v, max_v):
        return torch.clamp(val, min_v, max_v) if is_tensor else np.clip(val, min_v, max_v)
            
    def exp(val):
        return torch.exp(val) if is_tensor else np.exp(val)

    def sqrt(val):
        return torch.sqrt(val) if is_tensor else np.sqrt(val)
        
    def cos(val):
        return torch.cos(val) if is_tensor else np.cos(val)
        
    def abs_val(val):
        return torch.abs(val) if is_tensor else np.abs(val)

    # =========================================================================
    # ENGINE CALCULATIONS (Mode Dependent)
    # =========================================================================
    if mode == "info":
        speed_ms = sqrt(data['velocity_x']**2 + data['velocity_y']**2 + data['velocity_z']**2)
        
        # Progress — PEAKED at TARGET_SPEED_MS (was saturating: clip(v/T,0,1) paid the same
        # +1.0 for 6 m/s and 12 m/s, so overspeeding was FREE — visual eval showed reckless
        # full-throttle driving). Peak reward at v=T, linearly falling to 0 at v=0 and v=2T:
        # driving too fast now costs exactly as much as driving too slow.
        raw_progress = (data['velocity_x'] * data['road_forward_x']) + (data['velocity_y'] * data['road_forward_y'])
        progress_score = clip(1.0 - abs_val(raw_progress - cfg.TARGET_SPEED_MS) / cfg.TARGET_SPEED_MS, 0.0, 1.0) * cfg.WEIGHT_PROGRESS
        
        # Alignment
        car_vec_norm_x = data['car_forward_x'] / (sqrt(data['car_forward_x']**2 + data['car_forward_y']**2) + 1e-6)
        car_vec_norm_y = data['car_forward_y'] / (sqrt(data['car_forward_x']**2 + data['car_forward_y']**2) + 1e-6)
        raw_heading_dot = (car_vec_norm_x * data['road_forward_x']) + (car_vec_norm_y * data['road_forward_y'])
        
        dx = data['vehicle_loc_x'] - data['lane_center_x']
        dy = data['vehicle_loc_y'] - data['lane_center_y']
        raw_lane_distance = sqrt(dx**2 + dy**2)
        
        centering_score = exp(-cfg.LANE_ALPHA * raw_lane_distance) * cfg.WEIGHT_CENTERING
        heading_score = raw_heading_dot * cfg.WEIGHT_HEADING
        
        # Physics Flags
        v_dot_fwd = (data['velocity_x'] * data['car_forward_x']) + \
                    (data['velocity_y'] * data['car_forward_y']) + \
                    (data['velocity_z'] * data['car_forward_z'])
                    
        is_pedal_overlap_raw = data['is_pedal_overlap']
        is_reversing_raw = (v_dot_fwd < -0.5)
        is_lane_invaded_raw = data['is_lane_invaded']
        is_terminal_raw = data['is_terminal_crash']

        # Lead-vehicle gap: live measurement from the env if present; otherwise approximate
        # from the presence grid (pre-change recordings); otherwise no vehicle ahead.
        lead_gap = data.get('lead_gap_m', None) if isinstance(data, dict) else None
        if lead_gap is None:
            lead_gap = (
                _lead_gap_from_presence(data['obs_presence'], is_tensor=is_tensor)
                if (isinstance(data, dict) and 'obs_presence' in data)
                else 999.0
            )

    elif mode == "obs":
        speed_ms = sqrt(data['obs_ego_speed_x']**2 + data['obs_ego_speed_y']**2)
        
        # Progress (Trig Approximation) — PEAKED at TARGET_SPEED_MS, mirroring the info-mode
        # form so relabeled preload rewards stay consistent with the online reward.
        progress_velocity = speed_ms * cos(data['obs_lane_angle'])
        progress_score = clip(1.0 - abs_val(progress_velocity - cfg.TARGET_SPEED_MS) / cfg.TARGET_SPEED_MS, 0.0, 1.0) * cfg.WEIGHT_PROGRESS
        
        # Alignment
        lane_distance = abs_val(data['obs_ego_in_lane_position_x'])
        centering_score = exp(-cfg.LANE_ALPHA * lane_distance) * cfg.WEIGHT_CENTERING
        heading_score = cos(data['obs_lane_angle']) * cfg.WEIGHT_HEADING
        
        # Physics Flags
        is_pedal_overlap_raw = (data['obs_throttle'] > 0.1) & (data['obs_brake'] > 0.1) if is_tensor else (float(data['obs_throttle']) > 0.1 and float(data['obs_brake']) > 0.1)
        is_reversing_raw = data['obs_reverse']
        is_lane_invaded_raw = 0.0  # We don't have lane invasion sensors in the old dataset, default to safe
        is_terminal_raw = data['terminated']

        # Lead-vehicle gap approximated from the presence grid (offline data has no live scan)
        lead_gap = (
            _lead_gap_from_presence(data['obs_presence'], is_tensor=is_tensor)
            if (isinstance(data, dict) and 'obs_presence' in data)
            else 999.0
        )

    else:
        raise ValueError("Invalid mode. Choose 'info' or 'obs'.")

    # =========================================================================
    # UNIVERSAL PENALTIES & SUMMATION (Mode Independent)
    # =========================================================================
    
    # Smoothness (Both modes now provide these keys!)
    steer_penalty = -(data['steer_change'] * cfg.PENALTY_STEER_DELTA)
    throttle_penalty = -(data['throttle_change'] * cfg.PENALTY_THROTTLE_DELTA)

    # Cast flags safely
    if is_tensor:
        pedal_flag = is_pedal_overlap_raw.float()
        is_rolling = is_reversing_raw.float()
        is_stalling = (speed_ms < cfg.STALL_SPEED_THRESHOLD).float()
        crash_mask = is_terminal_raw.float()
        lane_flag = is_lane_invaded_raw.float() if isinstance(is_lane_invaded_raw, torch.Tensor) else float(is_lane_invaded_raw)
    else:
        pedal_flag = float(is_pedal_overlap_raw)
        is_rolling = float(is_reversing_raw)
        is_stalling = 1.0 if float(speed_ms) < cfg.STALL_SPEED_THRESHOLD else 0.0
        crash_mask = float(is_terminal_raw)
        lane_flag = float(is_lane_invaded_raw)

    pedal_penalty = pedal_flag * cfg.PENALTY_PEDAL_OVERLAP
    rolling_penalty = is_rolling * cfg.PENALTY_ROLLING_BACKWARD
    lane_penalty = lane_flag * cfg.PENALTY_LANE_INVASION
    stall_penalty = is_stalling * cfg.PENALTY_STALLING

    # Proximity/headway shaping: linear ramp from 0 (at PROXIMITY_DIST_M) to PENALTY_PROXIMITY
    # (bumper-to-bumper). Gives the critic a smooth pre-crash gradient — before this, the -10
    # crash penalty was a cliff with no warning signal, so "freeze and wait" was the only safe
    # behavior the value function could represent.
    if is_tensor and torch.is_tensor(lead_gap):
        if lead_gap.ndim < speed_ms.ndim:
            lead_gap = lead_gap.view_as(speed_ms)
        proximity_frac = torch.clamp(1.0 - lead_gap / cfg.PROXIMITY_DIST_M, 0.0, 1.0)
    else:
        proximity_frac = min(1.0, max(0.0, 1.0 - float(lead_gap) / cfg.PROXIMITY_DIST_M))
    proximity_penalty = proximity_frac * cfg.PENALTY_PROXIMITY

    total_reward = (progress_score + centering_score + heading_score +
                    steer_penalty + throttle_penalty +
                    pedal_penalty + rolling_penalty + lane_penalty + stall_penalty +
                    proximity_penalty)
                    
    final_reward = (crash_mask * cfg.PENALTY_TERMINAL_CRASH) + ((1.0 - crash_mask) * total_reward)

    metrics = {}
    if not is_tensor:
        metrics = {
            'reward_progress': float(progress_score),
            'reward_centering': float(centering_score),
            'reward_heading': float(heading_score),
            'penalty_steer': float(steer_penalty),
            'penalty_throttle': float(throttle_penalty),
            'penalty_pedals': float(pedal_penalty),
            'penalty_rolling': float(rolling_penalty),
            'penalty_lane': float(lane_penalty),
            'penalty_stall': float(stall_penalty),
            'penalty_proximity': float(proximity_penalty),
            'lead_gap_m': float(lead_gap) if not (is_tensor and torch.is_tensor(lead_gap)) else float('nan'),
            'terminal_crash': float(crash_mask * cfg.PENALTY_TERMINAL_CRASH)
        }
        
    scaled_final_reward = final_reward / cfg.REWARD_SCALE_FACTOR
    return float(scaled_final_reward) if not is_tensor else scaled_final_reward, metrics