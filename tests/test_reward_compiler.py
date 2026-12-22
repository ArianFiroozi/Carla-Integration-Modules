"""
Unit tests for `utils/reward_compiler.py`.

Covers:
  - Peaked progress curve, centering/heading alignment, smoothness, pedal overlap,
    reversing, lane invasion, stalling threshold, proximity ramp, scaling, error handling
  - Terminal crash replacement & unmasked metrics contract
  - Tensor vs NumPy parity (including batched 3D obs_presence contract)
  - Scoped online (`info`) vs offline (`obs`) parity and cell-centered proximity contracts
"""

import math
import numpy as np
import pytest
import torch

from utils.reward_compiler import _lead_gap_from_presence, compile_reward
from tests.factories import make_aligned_reward_pair, make_presence_grid, make_reward_cfg


@pytest.mark.unit
class TestProgressAndAlignment:
    @pytest.mark.parametrize(
        "speed,expected_prog",
        [
            (0.0, 0.0),
            (3.0, 0.5),
            (6.0, 1.0),
            (9.0, 0.5),
            (12.0, 0.0),
            (15.0, 0.0),
        ],
    )
    def test_peaked_progress_curve_info_and_obs(self, default_reward_cfg, speed, expected_prog):
        info, obs = make_aligned_reward_pair(speed_ms=speed)
        _, m_info = compile_reward(info, default_reward_cfg, mode="info", is_tensor=False)
        _, m_obs = compile_reward(obs, default_reward_cfg, mode="obs", is_tensor=False)
        assert m_info["reward_progress"] == pytest.approx(expected_prog, abs=1e-6)
        assert m_obs["reward_progress"] == pytest.approx(expected_prog, abs=1e-6)

    @pytest.mark.parametrize("angle_rad", [0.0, math.pi / 6.0, math.pi / 3.0, math.pi / 2.0])
    def test_heading_and_projected_progress(self, default_reward_cfg, angle_rad):
        info, obs = make_aligned_reward_pair(speed_ms=6.0, lane_angle=angle_rad)
        _, m_info = compile_reward(info, default_reward_cfg, mode="info", is_tensor=False)
        _, m_obs = compile_reward(obs, default_reward_cfg, mode="obs", is_tensor=False)

        expected_hdg = math.cos(angle_rad) * default_reward_cfg.WEIGHT_HEADING
        v_fwd = 6.0 * math.cos(angle_rad)
        expected_prog = max(0.0, min(1.0, 1.0 - abs(v_fwd - 6.0) / 6.0)) * default_reward_cfg.WEIGHT_PROGRESS
        assert m_info["reward_heading"] == pytest.approx(expected_hdg, abs=1e-5)
        assert m_obs["reward_heading"] == pytest.approx(expected_hdg, abs=1e-5)
        assert m_info["reward_progress"] == pytest.approx(expected_prog, abs=1e-5)
        assert m_obs["reward_progress"] == pytest.approx(expected_prog, abs=1e-5)

    @pytest.mark.parametrize("offset_m", [0.0, 0.5, 1.5])
    def test_centering_exponential_decay(self, default_reward_cfg, offset_m):
        info, obs = make_aligned_reward_pair(speed_ms=6.0, lane_offset=offset_m)
        _, m_info = compile_reward(info, default_reward_cfg, mode="info", is_tensor=False)
        _, m_obs = compile_reward(obs, default_reward_cfg, mode="obs", is_tensor=False)
        expected = math.exp(-default_reward_cfg.LANE_ALPHA * abs(offset_m)) * default_reward_cfg.WEIGHT_CENTERING
        assert m_info["reward_centering"] == pytest.approx(expected, abs=1e-6)
        assert m_obs["reward_centering"] == pytest.approx(expected, abs=1e-6)

    def test_reward_scale_factor_and_invalid_mode(self):
        cfg = make_reward_cfg(REWARD_SCALE_FACTOR=2.0)
        info, _ = make_aligned_reward_pair(speed_ms=6.0)
        r_scaled, _ = compile_reward(info, cfg, mode="info", is_tensor=False)
        r_unscaled, _ = compile_reward(info, make_reward_cfg(REWARD_SCALE_FACTOR=1.0), mode="info", is_tensor=False)
        assert r_scaled == pytest.approx(r_unscaled / 2.0, abs=1e-6)

        with pytest.raises(ValueError, match="Invalid mode"):
            compile_reward(info, cfg, mode="unknown", is_tensor=False)


@pytest.mark.unit
class TestPenaltiesAndTerminals:
    def test_smoothness_and_stall_boundaries(self, default_reward_cfg):
        info_stalled, _ = make_aligned_reward_pair(speed_ms=0.999, steer_change=0.25, throttle_change=0.4)
        _, m_st = compile_reward(info_stalled, default_reward_cfg, mode="info", is_tensor=False)
        assert m_st["penalty_stall"] == pytest.approx(default_reward_cfg.PENALTY_STALLING)
        assert m_st["penalty_steer"] == pytest.approx(-0.25 * default_reward_cfg.PENALTY_STEER_DELTA)
        assert m_st["penalty_throttle"] == pytest.approx(-0.4 * default_reward_cfg.PENALTY_THROTTLE_DELTA)

        info_moving, _ = make_aligned_reward_pair(speed_ms=1.000)
        _, m_mv = compile_reward(info_moving, default_reward_cfg, mode="info", is_tensor=False)
        assert m_mv["penalty_stall"] == 0.0

    def test_pedal_overlap_and_float32_0_1_behavior(self, default_reward_cfg):
        # Clear overlap vs non-overlap
        info_ov, obs_ov = make_aligned_reward_pair(throttle=0.2, brake=0.2)
        _, m_i = compile_reward(info_ov, default_reward_cfg, mode="info", is_tensor=False)
        _, m_o = compile_reward(obs_ov, default_reward_cfg, mode="obs", is_tensor=False)
        assert m_i["penalty_pedals"] == pytest.approx(default_reward_cfg.PENALTY_PEDAL_OVERLAP)
        assert m_o["penalty_pedals"] == pytest.approx(default_reward_cfg.PENALTY_PEDAL_OVERLAP)

        info_ok, obs_ok = make_aligned_reward_pair(throttle=0.2, brake=0.05)
        _, m_i2 = compile_reward(info_ok, default_reward_cfg, mode="info", is_tensor=False)
        _, m_o2 = compile_reward(obs_ok, default_reward_cfg, mode="obs", is_tensor=False)
        assert m_i2["penalty_pedals"] == 0.0
        assert m_o2["penalty_pedals"] == 0.0

        # Document float32(0.1) Python-float cast edge case in obs mode:
        # float(np.float32(0.1)) == 0.10000000149011612 > 0.1 -> triggers overlap penalty
        _, obs_f32 = make_aligned_reward_pair(throttle=float(np.float32(0.5)), brake=np.float32(0.1))
        _, m_f32 = compile_reward(obs_f32, default_reward_cfg, mode="obs", is_tensor=False)
        assert m_f32["penalty_pedals"] == pytest.approx(default_reward_cfg.PENALTY_PEDAL_OVERLAP)

    def test_reversing_and_lane_invasion(self, default_reward_cfg):
        info_rev, obs_rev = make_aligned_reward_pair(speed_ms=0.6, is_reversing=True, is_lane_invaded=1)
        _, m_i = compile_reward(info_rev, default_reward_cfg, mode="info", is_tensor=False)
        _, m_o = compile_reward(obs_rev, default_reward_cfg, mode="obs", is_tensor=False)
        assert m_i["penalty_rolling"] == pytest.approx(default_reward_cfg.PENALTY_ROLLING_BACKWARD)
        assert m_o["penalty_rolling"] == pytest.approx(default_reward_cfg.PENALTY_ROLLING_BACKWARD)
        assert m_i["penalty_lane"] == pytest.approx(default_reward_cfg.PENALTY_LANE_INVASION)
        # Documented obs-mode assumption: old demos have no lane-invasion sensor -> 0.0
        assert m_o["penalty_lane"] == 0.0

    @pytest.mark.parametrize(
        "gap_m,expected_pen",
        [
            (0.0, -0.8),
            (6.0, -0.4),
            (12.0, 0.0),
            (999.0, 0.0),
        ],
    )
    def test_proximity_linear_ramp(self, default_reward_cfg, gap_m, expected_pen):
        info, _ = make_aligned_reward_pair(speed_ms=6.0, lead_gap_m=gap_m)
        _, m = compile_reward(info, default_reward_cfg, mode="info", is_tensor=False)
        assert m["penalty_proximity"] == pytest.approx(expected_pen, abs=1e-6)

    def test_terminal_crash_replaces_step_reward_and_metrics_stay_unmasked(self, default_reward_cfg):
        info, obs = make_aligned_reward_pair(speed_ms=6.0, is_terminal_crash=1)
        r_info, m_info = compile_reward(info, default_reward_cfg, mode="info", is_tensor=False)
        r_obs, m_obs = compile_reward(obs, default_reward_cfg, mode="obs", is_tensor=False)

        assert r_info == pytest.approx(default_reward_cfg.PENALTY_TERMINAL_CRASH)
        assert r_obs == pytest.approx(default_reward_cfg.PENALTY_TERMINAL_CRASH)
        assert m_info["terminal_crash"] == pytest.approx(default_reward_cfg.PENALTY_TERMINAL_CRASH)
        # Contract note: per-term metrics record pre-mask step values even on terminal crash steps
        assert m_info["reward_progress"] == pytest.approx(1.0)
        assert m_info["reward_centering"] == pytest.approx(0.4)


@pytest.mark.unit
class TestTensorVsNumpyParity:
    def test_batched_info_tensor_matches_scalar_numpy(self, default_reward_cfg):
        pairs = [
            make_aligned_reward_pair(speed_ms=6.0, lane_offset=0.2, lead_gap_m=8.0)[0],
            make_aligned_reward_pair(speed_ms=0.3, lane_offset=0.0, is_lane_invaded=1)[0],
            make_aligned_reward_pair(speed_ms=10.5, throttle=0.5, brake=0.2)[0],
            make_aligned_reward_pair(speed_ms=5.0, is_terminal_crash=1)[0],
        ]
        scalar_out = [compile_reward(p, default_reward_cfg, mode="info", is_tensor=False)[0] for p in pairs]

        batched = {
            k: torch.tensor([float(p[k]) for p in pairs], dtype=torch.float32)
            for k in pairs[0].keys()
        }
        tensor_out, metrics = compile_reward(batched, default_reward_cfg, mode="info", is_tensor=True)
        assert metrics == {}
        np.testing.assert_allclose(tensor_out.numpy(), np.array(scalar_out, dtype=np.float32), atol=1e-5)

    def test_batched_obs_tensor_computes_proximity_from_3d_presence(self, default_reward_cfg):
        """
        Strict contract: batched `is_tensor=True` in `obs` mode with 3D `(B, 25, 11)`
        `obs_presence` must compute per-item lead-vehicle proximity instead of silently
        falling back to 999.0 when `p.ndim != 2`.
        """
        grid_close = make_presence_grid(ego_val=3, npcs=[(14, 5)], wall_cols=())  # 4m ahead
        grid_clear = make_presence_grid(ego_val=3, npcs=(), wall_cols=())
        _, o1 = make_aligned_reward_pair(speed_ms=6.0, presence=grid_close)
        _, o2 = make_aligned_reward_pair(speed_ms=6.0, presence=grid_clear)

        r1, _ = compile_reward(o1, default_reward_cfg, mode="obs", is_tensor=False)
        r2, _ = compile_reward(o2, default_reward_cfg, mode="obs", is_tensor=False)
        assert r1 < r2 - 0.3  # sanity: 4m NPC incurs proximity penalty in scalar mode

        batched = {}
        for k in o1.keys():
            if k == "obs_presence":
                batched[k] = torch.tensor(np.stack([o1[k], o2[k]], axis=0), dtype=torch.float32)
            else:
                batched[k] = torch.tensor([float(o1[k]), float(o2[k])], dtype=torch.float32)

        r_batch, _ = compile_reward(batched, default_reward_cfg, mode="obs", is_tensor=True)
        np.testing.assert_allclose(r_batch.numpy(), np.array([r1, r2], dtype=np.float32), atol=1e-5)


@pytest.mark.unit
class TestOnlineOfflineParityAndProximity:
    @pytest.mark.parametrize(
        "kwargs",
        [
            dict(speed_ms=0.0),
            dict(speed_ms=3.0, lane_offset=0.4),
            dict(speed_ms=6.0, lane_angle=0.1, lane_offset=-0.3),
            dict(speed_ms=10.0, steer_change=0.1, throttle_change=0.2),
            dict(speed_ms=5.0, throttle=0.4, brake=0.3),
            dict(speed_ms=5.0, is_terminal_crash=1),
        ],
    )
    def test_aligned_zero_slip_info_obs_exact_parity(self, default_reward_cfg, kwargs):
        info, obs = make_aligned_reward_pair(**kwargs)
        r_info, _ = compile_reward(info, default_reward_cfg, mode="info", is_tensor=False)
        r_obs, _ = compile_reward(obs, default_reward_cfg, mode="obs", is_tensor=False)
        assert r_info == pytest.approx(r_obs, abs=1e-5)

    @pytest.mark.parametrize("lead_m,npc_row", [(4.0, 14), (6.0, 15), (8.0, 16)])
    def test_lead_npc_ahead_quantization_bounded_parity(self, default_reward_cfg, lead_m, npc_row):
        grid = make_presence_grid(ego_val=3, npcs=[(npc_row, 5)], wall_cols=())
        info, obs = make_aligned_reward_pair(speed_ms=6.0, lead_gap_m=lead_m, presence=grid)
        r_info, m_info = compile_reward(info, default_reward_cfg, mode="info", is_tensor=False)
        r_obs, m_obs = compile_reward(obs, default_reward_cfg, mode="obs", is_tensor=False)
        assert abs(m_obs["lead_gap_m"] - m_info["lead_gap_m"]) <= 2.0 + 1e-6
        assert abs(r_obs - r_info) <= abs(default_reward_cfg.PENALTY_PROXIMITY) * (2.0 / default_reward_cfg.PROXIMITY_DIST_M) + 1e-5

    def test_curved_wall_without_npc_must_not_trigger_proximity_penalty(self, default_reward_cfg):
        """
        Strict contract: `_lead_gap_from_presence` checks `(corridor > 0.5)`,
        falsely treating off-road/wall cells (`2`) as lead vehicles. Curved walls with zero
        NPCs must return gap = 999.0 and proximity penalty = 0.0.
        """
        wall_ahead = make_presence_grid(
            ego_val=3,
            npcs=(),
            wall_cols=(),
            wall_cells=[(14, 4), (14, 5), (15, 5), (15, 6)],
        )
        gap = _lead_gap_from_presence(wall_ahead)
        assert gap == pytest.approx(999.0), f"Wall cells falsely detected as lead vehicle at {gap}m"

        _, obs = make_aligned_reward_pair(speed_ms=6.0, presence=wall_ahead)
        _, m_obs = compile_reward(obs, default_reward_cfg, mode="obs", is_tensor=False)
        assert m_obs["penalty_proximity"] == 0.0

    def test_lead_corridor_left_right_symmetry(self, default_reward_cfg):
        """
        Strict cell-centered BEV contract: with ego centered in column 5 (dy in [-1, +1)m),
        col 4 at -2m and col 6 at +2m are symmetric, so NPCs at (14, 4) and (14, 6)
        must yield identical lead-gap and proximity penalty.
        """
        grid_left = make_presence_grid(ego_val=3, npcs=[(14, 4)], wall_cols=())
        grid_right = make_presence_grid(ego_val=3, npcs=[(14, 6)], wall_cols=())
        gap_left = _lead_gap_from_presence(grid_left)
        gap_right = _lead_gap_from_presence(grid_right)
        assert gap_left == pytest.approx(gap_right), (
            f"Asymmetric lead corridor around ego col 5: col 4 -> {gap_left}m vs col 6 -> {gap_right}m"
        )

    def test_lead_gap_4d_stacked_presence_uses_newest_frame_numpy_and_torch(self):
        # Window of 3 frames: oldest has NPC at row 14 (4m), middle clear, newest has NPC at row 17 (10m)
        f0 = make_presence_grid(ego_val=3, npcs=[(14, 5)], wall_cols=())
        f1 = make_presence_grid(ego_val=3, npcs=(), wall_cols=())
        f2 = make_presence_grid(ego_val=3, npcs=[(17, 5)], wall_cols=())
        stacked_np = np.stack([np.stack([f0, f1, f2], axis=0), np.stack([f2, f1, f0], axis=0)], axis=0)
        stacked_pt = torch.tensor(stacked_np, dtype=torch.float32)

        gaps_np = _lead_gap_from_presence(stacked_np, is_tensor=False)
        gaps_pt = _lead_gap_from_presence(stacked_pt, is_tensor=True)
        np.testing.assert_allclose(gaps_np, np.array([10.0, 4.0], dtype=np.float32), atol=1e-5)
        np.testing.assert_allclose(gaps_pt.numpy(), np.array([10.0, 4.0], dtype=np.float32), atol=1e-5)

    def test_info_mode_falls_back_to_obs_presence_when_lead_gap_m_absent(self, default_reward_cfg):
        grid = make_presence_grid(ego_val=3, npcs=[(14, 5)], wall_cols=())
        info, _ = make_aligned_reward_pair(speed_ms=6.0, lead_gap_m=999.0, presence=grid)
        info.pop("lead_gap_m")
        info["obs_presence"] = grid
        _, m = compile_reward(info, default_reward_cfg, mode="info", is_tensor=False)
        assert m["lead_gap_m"] == pytest.approx(4.0)
        assert m["penalty_proximity"] < 0.0

    def test_obs_mode_reversing_and_lateral_slip_progress_matches_info_mode(self, default_reward_cfg):
        """
        Strict contract: `mode='obs'` must project signed velocity onto the road forward vector
        (`vx * cos(lane_angle) - vy * sin(lane_angle)`), not unsigned `sqrt(vx^2 + vy^2) * cos(lane_angle)`.
        Reversing (-6 m/s) or sliding purely sideways (vx=0, vy=6) must yield 0 progress reward.
        """
        # 1. Reversing straight along lane (vx = -6.0, vy = 0.0, lane_angle = 0.0)
        info_rev, obs_rev = make_aligned_reward_pair(speed_ms=6.0, is_reversing=True)
        _, m_info_rev = compile_reward(info_rev, default_reward_cfg, mode="info", is_tensor=False)
        _, m_obs_rev = compile_reward(obs_rev, default_reward_cfg, mode="obs", is_tensor=False)
        assert m_info_rev["reward_progress"] == pytest.approx(0.0)
        assert m_obs_rev["reward_progress"] == pytest.approx(0.0, abs=1e-5), (
            f"mode='obs' awarded +{m_obs_rev['reward_progress']:.3f} forward progress while reversing at -6 m/s"
        )

        # 2. Pure sideways slip along road normal (lane_angle = 0, vx_local = 0, vy_local = 6.0)
        obs_slip = dict(obs_rev)
        obs_slip["obs_ego_speed_x"] = 0.0
        obs_slip["obs_ego_speed_y"] = 6.0
        obs_slip["obs_lane_angle"] = 0.0
        obs_slip["obs_reverse"] = 0.0
        _, m_obs_slip = compile_reward(obs_slip, default_reward_cfg, mode="obs", is_tensor=False)
        assert m_obs_slip["reward_progress"] == pytest.approx(0.0, abs=1e-5), (
            f"mode='obs' awarded +{m_obs_slip['reward_progress']:.3f} forward progress for pure sideways slip"
        )

    def test_obs_mode_reversing_penalty_uses_backward_velocity_like_info_mode(self, default_reward_cfg):
        """
        Strict contract: `mode='obs'` rolling-backward penalty must match `mode='info'`'s
        kinematic condition (`obs_ego_speed_x < -0.5`) rather than the `obs_reverse` gear flag.
        """
        # Rolling backward in forward gear (vx = -1.0, obs_reverse = 0.0) -> must incur rolling penalty
        info_roll, obs_roll = make_aligned_reward_pair(speed_ms=1.0, is_reversing=True)
        obs_roll["obs_reverse"] = 0.0
        _, m_info = compile_reward(info_roll, default_reward_cfg, mode="info", is_tensor=False)
        _, m_obs = compile_reward(obs_roll, default_reward_cfg, mode="obs", is_tensor=False)
        assert m_info["penalty_rolling"] == pytest.approx(default_reward_cfg.PENALTY_ROLLING_BACKWARD)
        assert m_obs["penalty_rolling"] == pytest.approx(default_reward_cfg.PENALTY_ROLLING_BACKWARD), (
            f"mode='obs' missed rolling-backward penalty in forward gear (got {m_obs['penalty_rolling']})"
        )

        # Reverse gear engaged at standstill (vx = 0.0, obs_reverse = 1.0) -> must NOT incur rolling penalty
        _, obs_still = make_aligned_reward_pair(speed_ms=0.0, is_reversing=False)
        obs_still["obs_reverse"] = 1.0
        _, m_obs_still = compile_reward(obs_still, default_reward_cfg, mode="obs", is_tensor=False)
        assert m_obs_still["penalty_rolling"] == pytest.approx(0.0), (
            f"mode='obs' charged rolling penalty at standstill in reverse gear (got {m_obs_still['penalty_rolling']})"
        )

    def test_obs_mode_float32_brake_tap_0_1_parity_between_numpy_and_tensor(self, default_reward_cfg):
        """
        Strict contract: `np.float32(0.1)` (saved from CARLA's `BRAKE_TAP = 0.10`) must NOT
        trigger a phantom `-0.5` pedal-overlap penalty in `is_tensor=False` while evaluating
        False in `is_tensor=True` and online `VehicleController`.
        """
        _, obs_np = make_aligned_reward_pair(speed_ms=6.0, throttle=0.4, brake=0.1)
        obs_np["obs_throttle"] = np.float32(0.4)
        obs_np["obs_brake"] = np.float32(0.1)
        r_np, m_np = compile_reward(obs_np, default_reward_cfg, mode="obs", is_tensor=False)

        obs_pt = {
            k: (
                torch.tensor(v, dtype=torch.float32).unsqueeze(0)
                if k == "obs_presence"
                else torch.tensor([float(v)], dtype=torch.float32)
            )
            for k, v in obs_np.items()
        }
        r_pt, _ = compile_reward(obs_pt, default_reward_cfg, mode="obs", is_tensor=True)

        assert m_np["penalty_pedals"] == 0.0, (
            f"float32(0.1) brake tap triggered phantom pedal-overlap penalty ({m_np['penalty_pedals']}) in NumPy mode"
        )
        assert r_np == pytest.approx(float(r_pt.item()), abs=1e-5)
