"""
Unit and offline integration tests for observation preprocessing, train/eval parity,
spatial distance extraction, action post-processing (frozen contracts + divergence audit),
and `imitation/build_dataset.py` pipeline helpers.
"""

import json
import random
import numpy as np
import pytest
import torch

from CarlaEnv.env import process_continuous_action
from imitation.datasets.bc_dataset import BCDatasetContinuous, _process_actions_np
from utils.eval_recorder import raw_spatial_flrb
from utils.obs_wrapper import (
    CarlaObsWrapper,
    ObsHistory,
    _normalize_value,
    compute_spatial_distances as wrapper_spatial_dists,
    wrap_angle_pi,
)
from utils.reward_compiler import compile_reward
from tests.factories import (
    make_aligned_reward_pair,
    make_bc_cfg,
    make_presence_grid,
    make_raw_obs,
    make_reward_cfg,
    make_sample_norm_stats,
    write_synthetic_raw_demo,
    write_synthetic_rl_dataset,
)


def _import_build_dataset_preserving_rng():
    """Import imitation.build_dataset without leaking its import-time seed_everything() call."""
    py_st = random.getstate()
    np_st = np.random.get_state()
    th_st = torch.get_rng_state()
    try:
        from imitation import build_dataset  # noqa: WPS433
        return build_dataset
    finally:
        random.setstate(py_st)
        np.random.set_state(np_st)
        torch.set_rng_state(th_st)


@pytest.mark.integration
class TestTrainEvalObservationParity:
    @pytest.mark.parametrize("scaling_method", ["z_score", "min_max", "fixed"])
    @pytest.mark.parametrize("one_hot", [True, False])
    @pytest.mark.parametrize("use_spatial", [True, False])
    def test_wrapper_matches_bc_dataset_continuous(
        self, tmp_path, sample_norm_stats, scaling_method, one_hot, use_spatial
    ):
        cfg = make_bc_cfg(
            SCALING_METHOD=scaling_method,
            USE_ONE_HOT_GRID=one_hot,
            USE_SPATIAL_FEATURES=use_spatial,
            WINDOW_SIZE=1,
        )
        ds_path = write_synthetic_rl_dataset(tmp_path / "mini.npz", episodes=1, steps_per_ep=4, norm_stats=sample_norm_stats)
        ds = BCDatasetContinuous(str(ds_path), one_hot_presence=one_hot, cfg=cfg)
        wrapper = CarlaObsWrapper(norm_stats=sample_norm_stats, device="cpu", action_mode="continuous", cfg=cfg)

        with np.load(str(ds_path)) as raw:
            p0 = raw["obs_presence"][0, 0].astype(np.int64)
            p0_raw = p0.copy()
            p0_raw[p0_raw == 3] = 9  # live CARLA sends 9 for ego
            obs = make_raw_obs(
                presence=p0_raw,
                speed_x=raw["obs_speed_x"][0, 0],
                speed_y=raw["obs_speed_y"][0, 0],
                lane_angle=float(raw["obs_lane_angle"][0, 0]),
                lane_pos=float(raw["obs_ego_in_lane_position_x"][0, 0]),
                ego_speed_x=float(raw["obs_ego_speed_x"][0, 0]),
                ego_speed_y=float(raw["obs_ego_speed_y"][0, 0]),
            )
            # Align synthetic dataset spatial distances with what compute_spatial_distances yields
            d_calc = wrapper_spatial_dists(p0)
            ds_grid, ds_scalars, _ = ds[0]

        # Recompute expected scalars when dataset uses its stored obs_dist_* vs wrapper's live calc
        w_grid, w_scalars = wrapper.preprocess(obs)

        # Strict parity across ALL channels including channel 0 when one_hot=False
        assert w_grid.shape == tuple(ds_grid.shape)
        np.testing.assert_allclose(w_grid, ds_grid.numpy(), atol=1e-5)

        # First 4 scalars must always match identically
        np.testing.assert_allclose(w_scalars[:4], ds_scalars.numpy()[:4], atol=1e-5)
        expected_scalar_dim = 8 if use_spatial else 4
        assert w_scalars.shape == (expected_scalar_dim,)
        assert ds_scalars.shape == (expected_scalar_dim,)
        if use_spatial:
            # Check exact scalar ordering [front, left, right, back] matches BCDatasetContinuous
            expected_dists = [
                _normalize_value(d_calc[0], "obs_dist_front", sample_norm_stats, cfg=cfg),
                _normalize_value(d_calc[2], "obs_dist_left", sample_norm_stats, cfg=cfg),
                _normalize_value(d_calc[3], "obs_dist_right", sample_norm_stats, cfg=cfg),
                _normalize_value(d_calc[1], "obs_dist_back", sample_norm_stats, cfg=cfg),
            ]
            np.testing.assert_allclose(w_scalars[4:], np.array(expected_dists, dtype=np.float32), atol=1e-5)

    def test_zero_std_and_explicit_empty_norm_stats_safe(self, tmp_path, sample_norm_stats):
        cfg = make_bc_cfg(SCALING_METHOD="z_score")
        ds_path = write_synthetic_rl_dataset(tmp_path / "mini.npz", episodes=1, steps_per_ep=3, norm_stats=sample_norm_stats)

        # Explicit norm_stats={} must NOT fall back to reading .meta.json
        ds_empty = BCDatasetContinuous(str(ds_path), one_hot_presence=True, cfg=cfg, norm_stats={})
        assert ds_empty.norm_stats == {}
        grid, scalars, _ = ds_empty[0]
        assert torch.isfinite(grid).all() and torch.isfinite(scalars).all()
        assert torch.all(scalars == 0.0)

        zero_std_stats = {k: {"min": 1.0, "max": 1.0, "mean": 1.0, "std": 0.0} for k in sample_norm_stats}
        wrapper = CarlaObsWrapper(norm_stats=zero_std_stats, device="cpu", cfg=cfg)
        g, s = wrapper.preprocess(make_raw_obs())
        assert np.all(np.isfinite(g)) and np.all(np.isfinite(s))

    def test_wrapper_preprocess_preserves_caller_obs_and_map_action_respects_cfg(self, sample_norm_stats):
        """
        Strict contracts:
          1. `CarlaObsWrapper.preprocess(obs)` must NOT mutate caller's `obs['presence']` in place
             (mutating 9 -> 3 silently corrupted recorded DAgger / offline-RL demos).
          2. `map_action_for_env()` must honor `REMOVE_REVERSE` and `REMOVE_NO_TURN` flags
             independently when `SIMPLIFY_ACTIONS=True`.
        """
        obs = make_raw_obs(presence=make_presence_grid(ego_val=9))
        wrapper = CarlaObsWrapper(
            norm_stats=sample_norm_stats,
            device="cpu",
            cfg=make_bc_cfg(SIMPLIFY_ACTIONS=True, REMOVE_REVERSE=True, REMOVE_NO_TURN=True),
        )
        wrapper.preprocess(obs)
        assert int(obs["presence"][12, 5]) == 9, (
            "CarlaObsWrapper.preprocess() mutated caller obs['presence'] in place (9 -> 3)"
        )
        assert wrapper.map_action_for_env((3, 2)) == [4, 3]

        wrapper_keep_rev = CarlaObsWrapper(
            norm_stats=sample_norm_stats,
            device="cpu",
            cfg=make_bc_cfg(SIMPLIFY_ACTIONS=True, REMOVE_REVERSE=False, REMOVE_NO_TURN=True),
        )
        assert wrapper_keep_rev.map_action_for_env((3, 2)) == [3, 3], (
            "map_action_for_env remapped speed=3 even though REMOVE_REVERSE=False"
        )

        wrapper_keep_no_turn = CarlaObsWrapper(
            norm_stats=sample_norm_stats,
            device="cpu",
            cfg=make_bc_cfg(SIMPLIFY_ACTIONS=True, REMOVE_REVERSE=True, REMOVE_NO_TURN=False),
        )
        assert wrapper_keep_no_turn.map_action_for_env((3, 2)) == [4, 2], (
            "map_action_for_env remapped turn=2 even though REMOVE_NO_TURN=False"
        )

        wrapper_unsimplified = CarlaObsWrapper(
            norm_stats=sample_norm_stats, device="cpu", cfg=make_bc_cfg(SIMPLIFY_ACTIONS=False)
        )
        assert wrapper_unsimplified.map_action_for_env((3, 2)) == [3, 2]

    def test_window_size_3_wrapper_matches_bc_dataset_continuous(self, tmp_path, sample_norm_stats):
        cfg = make_bc_cfg(
            SCALING_METHOD="z_score",
            USE_ONE_HOT_GRID=True,
            USE_SPATIAL_FEATURES=True,
            WINDOW_SIZE=3,
        )
        # Build a 1-episode compiled dataset with WINDOW_SIZE=3 stacked grids directly
        ds_path = tmp_path / "mini_w3.npz"
        meta_path = ds_path.with_suffix(".meta.json")
        meta_path.write_text(json.dumps({"normalization_stats": sample_norm_stats}), encoding="utf-8")

        frames_p = [make_presence_grid(ego_val=3, npcs=[(14 + t, 5)], wall_cols=()) for t in range(3)]
        frames_sx = [np.zeros((25, 11), dtype=np.float32) for _ in range(3)]
        frames_sy = [np.zeros((25, 11), dtype=np.float32) for _ in range(3)]
        for t in range(3):
            frames_sx[t][14 + t, 5] = 4.0 + t

        d_last = wrapper_spatial_dists(frames_p[2])
        np.savez_compressed(
            ds_path,
            obs_presence=np.stack(frames_p, axis=0)[None, ...].astype(np.float32),
            obs_speed_x=np.stack(frames_sx, axis=0)[None, ...].astype(np.float32),
            obs_speed_y=np.stack(frames_sy, axis=0)[None, ...].astype(np.float32),
            obs_lane_angle=np.array([[0.1]], dtype=np.float32),
            obs_ego_in_lane_position_x=np.array([[0.2]], dtype=np.float32),
            obs_ego_speed_x=np.array([[6.0]], dtype=np.float32),
            obs_ego_speed_y=np.array([[0.0]], dtype=np.float32),
            obs_dist_front=np.array([[d_last[0]]], dtype=np.float32),
            obs_dist_back=np.array([[d_last[1]]], dtype=np.float32),
            obs_dist_left=np.array([[d_last[2]]], dtype=np.float32),
            obs_dist_right=np.array([[d_last[3]]], dtype=np.float32),
            actions=np.array([[0.3, 0.0, 0.0]], dtype=np.float32),
        )

        ds = BCDatasetContinuous(str(ds_path), one_hot_presence=True, cfg=cfg)
        wrapper = CarlaObsWrapper(norm_stats=sample_norm_stats, device="cpu", action_mode="continuous", cfg=cfg)
        for t in range(3):
            p_raw = frames_p[t].copy()
            p_raw[p_raw == 3] = 9
            w_grid, w_scalars = wrapper.preprocess(
                make_raw_obs(
                    presence=p_raw,
                    speed_x=frames_sx[t],
                    speed_y=frames_sy[t],
                    lane_angle=0.1,
                    lane_pos=0.2,
                    ego_speed_x=6.0,
                    ego_speed_y=0.0,
                )
            )

        ds_grid, ds_scalars, _ = ds[0]
        assert w_grid.shape == (15, 25, 11)
        np.testing.assert_allclose(w_grid, ds_grid.numpy(), atol=1e-5)
        np.testing.assert_allclose(w_scalars, ds_scalars.numpy(), atol=1e-5)

    def test_fixed_scaling_preserves_nonzero_non_speed_scalars(self, sample_norm_stats):
        """
        Strict contract (per bc_config.py): SCALING_METHOD='fixed' divides speed features
        by MAX_SPEED and leaves non-speed scalars unnormalized (not silently zeroed).
        """
        cfg = make_bc_cfg(SCALING_METHOD="fixed", MAX_SPEED=30.0, USE_SPATIAL_FEATURES=True)
        wrapper = CarlaObsWrapper(norm_stats=sample_norm_stats, device="cpu", cfg=cfg)
        _, scalars = wrapper.preprocess(
            make_raw_obs(lane_angle=0.25, lane_pos=-0.4, ego_speed_x=6.0, ego_speed_y=0.3)
        )
        assert scalars[0] == pytest.approx(0.25, abs=1e-5), f"lane_angle was zeroed under fixed scaling: {scalars}"
        assert scalars[1] == pytest.approx(-0.4, abs=1e-5), f"lane_pos was zeroed under fixed scaling: {scalars}"
        assert scalars[2] == pytest.approx(6.0 / 30.0, abs=1e-5)
        assert float(scalars[4]) >= 1.0, f"spatial dist_front was zeroed under fixed scaling: {scalars}"

    def test_obs_history_recognizes_raw_ego_9_directly(self, sample_norm_stats):
        """
        Strict contract: `ObsHistory.get_grid()` must recognize both raw ego ID `9` and
        remapped ego ID `3` on the ego one-hot channel (index 2).
        """
        cfg = make_bc_cfg(WINDOW_SIZE=1, USE_ONE_HOT_GRID=True)
        hist = ObsHistory(window_size=1, one_hot=True, norm_stats=sample_norm_stats, cfg=cfg)
        hist.update(
            {
                "presence": make_presence_grid(ego_val=9, npcs=[], wall_cols=()),
                "speed_x": np.zeros((25, 11), dtype=np.float32),
                "speed_y": np.zeros((25, 11), dtype=np.float32),
            }
        )
        grid = hist.get_grid()
        assert grid[2, 12, 5] == 1.0, "ObsHistory ego channel missed raw ego ID 9"

        hist_raw = ObsHistory(window_size=1, one_hot=False, norm_stats=sample_norm_stats, cfg=cfg)
        hist_raw.update(
            {
                "presence": make_presence_grid(ego_val=9, npcs=[(14, 5)], wall_cols=(0,)),
                "speed_x": np.zeros((25, 11), dtype=np.float32),
                "speed_y": np.zeros((25, 11), dtype=np.float32),
            }
        )
        grid_raw = hist_raw.get_grid()
        assert grid_raw[0, 12, 5] == 3.0 and grid_raw[0, 14, 5] == 1.0 and grid_raw[0, 12, 0] == 2.0


@pytest.mark.unit
class TestObsHistoryStacking:
    @pytest.mark.parametrize("window_size", [1, 3])
    def test_initial_padding_fifo_shift_and_reset(self, sample_norm_stats, window_size):
        cfg = make_bc_cfg(WINDOW_SIZE=window_size, USE_ONE_HOT_GRID=True)
        hist = ObsHistory(window_size=window_size, one_hot=True, norm_stats=sample_norm_stats, cfg=cfg)

        for step in range(4):
            p = make_presence_grid(ego_val=3, npcs=[(13 + step, 5)], wall_cols=())
            hist.update({"presence": p, "speed_x": np.zeros((25, 11)), "speed_y": np.zeros((25, 11))})
            g = hist.get_grid()
            assert g.shape == (5 * window_size, 25, 11)
            if step == 0 and window_size == 3:
                # First step replicates frame 0 across all 3 window slots
                np.testing.assert_array_equal(g[0:5], g[5:10])
                np.testing.assert_array_equal(g[0:5], g[10:15])
            if step == 3 and window_size == 3:
                # Oldest slot holds step=1 (row 14), middle holds step=2 (row 15), newest holds step=3 (row 16)
                assert g[0, 14, 5] == 1.0
                assert g[5, 15, 5] == 1.0
                assert g[10, 16, 5] == 1.0

        hist.reset()
        assert len(hist.presence) == 0


@pytest.mark.unit
class TestSpatialDistancesContract:
    def test_cross_module_spatial_distance_parity(self):
        bd = _import_build_dataset_preserving_rng()
        g9 = make_presence_grid(ego_val=9, npcs=[(15, 5), (8, 5)], wall_cols=(), wall_cells=[(12, 2), (12, 7)])
        g3 = g9.copy()
        g3[g3 == 9] = 3

        d_wrap = wrapper_spatial_dists(g3)        # [front, back, left, right]
        d_bd = bd.compute_spatial_distances(g9)   # [front, back, left, right]
        d_eval = raw_spatial_flrb(g9)             # [front, left, right, back]

        np.testing.assert_array_equal(d_wrap, np.array([3.0, 4.0, 3.0, 2.0], dtype=np.float32))
        np.testing.assert_array_equal(d_bd, d_wrap)
        np.testing.assert_array_equal(d_eval, np.array([3.0, 3.0, 2.0, 4.0], dtype=np.float32))

    def test_clear_road_distance_must_not_be_smaller_than_far_obstacle(self):
        """
        Strict contract: on a 25x11 grid with ego at row 12, rows 13..24 span 12 cells ahead
        and rows 0..11 span 12 cells behind. A clear road must report a distance >= an obstacle
        at row 24 / row 0 (12 cells), not a smaller cap (MAX_FRONT = MAX_BACK = 10.0).
        """
        clear_grid = make_presence_grid(ego_val=3, npcs=(), wall_cols=())
        far_front = make_presence_grid(ego_val=3, npcs=[(24, 5)], wall_cols=())
        far_back = make_presence_grid(ego_val=3, npcs=[(0, 5)], wall_cols=())

        d_clear = wrapper_spatial_dists(clear_grid)
        d_front = wrapper_spatial_dists(far_front)
        d_back = wrapper_spatial_dists(far_back)

        assert d_clear[0] >= d_front[0], f"Clear road front ({d_clear[0]}) < far obstacle ({d_front[0]})"
        assert d_clear[1] >= d_back[1], f"Clear road back ({d_clear[1]}) < far obstacle ({d_back[1]})"


@pytest.mark.unit
class TestActionProcessingParityContracts:
    @pytest.mark.parametrize(
        "raw,expected",
        [
            ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
            ([0.04, 0.0, 0.0], [0.04, 0.0, 0.0]),       # <= 0.05 stays below floor
            ([0.05, 0.0, 0.0], [0.05, 0.0, 0.0]),       # exact boundary 0.05
            ([0.06, 0.0, 0.0], [0.13, 0.0, 0.0]),       # intentional launch floor push
            ([0.129, 0.0, 0.0], [0.13, 0.0, 0.0]),      # intentional launch floor push
            ([0.13, 0.0, 0.0], [0.13, 0.0, 0.0]),       # exact boundary 0.13
            ([0.5, 0.2, 0.25], [0.3, 0.0, 0.25]),       # net throttle = 0.3
            ([0.2, 0.5, -0.3], [0.0, 0.3, -0.3]),       # net brake = 0.3
            ([0.3, 0.3, 0.0], [0.0, 0.0, 0.0]),         # exact cancellation
            ([1.5, -0.2, -2.0], [1.0, 0.0, -1.0]),      # clipping
        ],
    )
    def test_env_process_continuous_action_as_designed(self, raw, expected):
        # Pass Python floats directly so exact float64 boundaries (0.05, 0.13) are tested cleanly;
        # note float(np.float32(0.05)) == 0.05000000074505806 > 0.05 and triggers the 0.13 floor.
        out = process_continuous_action(raw)
        np.testing.assert_allclose(out, np.array(expected, dtype=np.float32), atol=1e-6)

    def test_env_process_continuous_action_float32_0_05_edge_case(self):
        # Documented float32->float64 widening edge case: float(float32(0.05)) > 0.05 -> 0.13
        out = process_continuous_action(np.array([0.05, 0.0, 0.0], dtype=np.float32))
        assert float(out[0]) == pytest.approx(0.13, abs=1e-6)

    def test_bc_process_actions_np_matches_env_process_continuous_action(self):
        inp = np.array(
            [
                [0.0, 0.0, 0.0],
                [0.04, 0.0, 0.0],
                [0.05, 0.0, 0.0],           # float32(0.05) -> 0.13 (matches process_continuous_action)
                [0.10, 0.0, 0.0],           # throttle floor 0.10 -> 0.13
                [0.5, 0.1, 0.0],            # net throttle = 0.4
                [0.5, 0.2, 0.25],           # net throttle = 0.3
                [0.06, 0.013, 0.0],         # net throttle = 0.047 (below 0.05 floor)
                [0.0, 0.1, 0.0],            # light brake preserved (not erased)
                [0.2, 0.5, -0.3],           # net brake = 0.3
                [0.0, 0.4, -0.2],           # strong brake kept
                [1.5, -0.2, -2.0],          # clipped bounds
            ],
            dtype=np.float32,
        )
        bc_out = _process_actions_np(inp.copy())
        env_out = np.stack([process_continuous_action(row) for row in inp], axis=0)
        np.testing.assert_array_equal(bc_out, env_out)
        # Light braking (0 < brake <= 0.1) must be preserved rather than erased to 0
        assert float(bc_out[7, 1]) == pytest.approx(0.1, abs=1e-6)

    def test_action_processing_parity_audit(self, record_property):
        """
        Verify zero divergence between `CarlaEnv.process_continuous_action` and
        `bc_dataset._process_actions_np` across overlap, launch-floor, and light-brake cases.
        """
        rcfg = make_reward_cfg()
        cases = [
            ("overlap_f32_0_1", np.array([0.5, 0.1, 0.0], dtype=np.float32)),
            ("overlap_0_2", np.array([0.5, 0.2, 0.0], dtype=np.float32)),
            ("startup_brake_noise", np.array([0.06, 0.013, 0.0], dtype=np.float32)),
            ("light_throttle_0_10", np.array([0.10, 0.0, 0.0], dtype=np.float32)),
            ("light_brake_f32_0_1", np.array([0.0, 0.1, 0.0], dtype=np.float32)),
            ("strong_brake_0_4", np.array([0.0, 0.4, 0.0], dtype=np.float32)),
        ]
        summary = {}
        for label, a in cases:
            env_a = process_continuous_action(a)
            bc_a = _process_actions_np(a.reshape(1, 3).copy())[0]
            _, obs_d = make_aligned_reward_pair(throttle=a[0], brake=a[1])
            _, m_obs = compile_reward(obs_d, rcfg, mode="obs", is_tensor=False)
            l2_diff = float(np.linalg.norm(env_a - bc_a))
            assert l2_diff == 0.0, f"Action processing diverged on {label}: env={env_a}, bc={bc_a}"
            summary[label] = {
                "raw": [round(float(x), 4) for x in a],
                "env_exec": [round(float(x), 4) for x in env_a],
                "bc_target": [round(float(x), 4) for x in bc_a],
                "obs_pedal_overlap_pen": float(m_obs["penalty_pedals"]),
                "l2_diff_env_vs_bc": round(l2_diff, 4),
            }

        record_property("action_processing_divergence", summary)
        assert summary["overlap_f32_0_1"]["bc_target"] == pytest.approx([0.4, 0.0, 0.0], abs=1e-4)
        assert summary["light_brake_f32_0_1"]["bc_target"] == pytest.approx([0.0, 0.1, 0.0], abs=1e-4)
        assert summary["startup_brake_noise"]["bc_target"][0] == pytest.approx(0.047, abs=1e-3)

    def test_process_continuous_actions_batch_rejects_bad_shape(self):
        from utils.action_processing import process_continuous_actions_batch

        with pytest.raises(ValueError, match="Expected continuous actions"):
            process_continuous_actions_batch(np.zeros((4, 2), dtype=np.float32))
        empty = process_continuous_actions_batch(np.zeros((0, 3), dtype=np.float32))
        assert empty.shape == (0, 3) and empty.dtype == np.float32


@pytest.mark.integration
class TestBuildDatasetPipeline:
    def test_wrap_remap_validate_and_masked_norm_stats(self):
        bd = _import_build_dataset_preserving_rng()

        d = {"obs_lane_angle": np.array([3.5, -3.5, 0.0], dtype=np.float32)}
        bd.wrap_lane_angle(d)
        assert np.all(d["obs_lane_angle"] >= -np.pi) and np.all(d["obs_lane_angle"] <= np.pi)
        assert wrap_angle_pi(3.5) == pytest.approx(float(d["obs_lane_angle"][0]), abs=1e-6)

        pres = np.stack([make_presence_grid(ego_val=9, npcs=[(15, 5)]) for _ in range(3)], axis=0)
        remapped = bd.remap_presence_grid({"obs_presence": pres.copy()}, verify=False)["obs_presence"]
        assert 9 not in np.unique(remapped)
        assert remapped[0, 12, 5] == 3.0

        # compute_normalization_stats must compute obs_speed_x mean/std ONLY over cells where presence == 1
        sx = np.zeros((3, 1, 25, 11), dtype=np.float32)
        sx[:, 0, 15, 5] = [2.0, 4.0, 6.0]  # only NPC cell has non-zero speed
        stats = bd.compute_normalization_stats(
            {
                "obs_presence": remapped[:, None, :, :],
                "obs_speed_x": sx,
                "obs_ego_speed_x": np.array([[4.0], [6.0], [8.0]], dtype=np.float32),
            }
        )
        assert stats["obs_speed_x"]["mean"] == pytest.approx(4.0, abs=1e-6)
        assert stats["obs_ego_speed_x"]["mean"] == pytest.approx(6.0, abs=1e-6)

    def test_pass_b_rl_compilation_keeps_terminal_crashes_and_has_no_unwritten_rows(self, tmp_path, monkeypatch):
        """
        Strict contract: Pass B (`DROP_TERMINATED=False`, `DROP_LAST_N_BEFORE_TERMINATION=0`)
        must not leave unwritten `np.empty` trailing rows (pass_1 vs pass_2 count mismatch)
        and must retain terminal crash frames (`dones == 1`) at t = T - 1.
        """
        bd = _import_build_dataset_preserving_rng()
        f1 = write_synthetic_raw_demo(tmp_path / "ep0.npz", T=10, terminated_at_end=True, base_speed=5.0)
        f2 = write_synthetic_raw_demo(tmp_path / "ep1.npz", T=10, terminated_at_end=True, base_speed=6.0)

        monkeypatch.setattr(bd, "WINDOW_SIZE", 1)
        monkeypatch.setattr(bd, "DROP_TERMINATED", False)
        monkeypatch.setattr(bd, "DROP_LAST_N_BEFORE_TERMINATION", 0)
        monkeypatch.setattr(bd, "FILTER_IDLE_FRAMES", False)
        monkeypatch.setattr(bd, "USE_SPATIAL_FEATURES", True)

        stats = bd.init_stats()
        rng = np.random.default_rng(42)
        masks, total_kept, obs_keys, obs_shapes = bd.pass_1_compute_masks([f1, f2], stats, "continuous", rng)
        out_obs, out_actions, out_rewards, out_next, out_dones = bd.pass_2_build_dataset(
            [f1, f2], masks, total_kept, obs_keys, obs_shapes
        )

        # Every allocated row must have been written with valid spatial distances (>= 1.0)
        assert np.all(out_obs["obs_dist_front"] >= 1.0), (
            f"Unwritten trailing rows detected: {(out_obs['obs_dist_front'] < 1.0).sum()} of {total_kept}"
        )
        # Pass B must retain both terminal crash transitions
        assert int((out_dones > 0.5).sum()) == 2, (
            f"Expected 2 terminal crash frames retained in Pass B, got {int((out_dones > 0.5).sum())}"
        )

    def test_mirror_augmentation_continuous_and_pass_b_contract(self, monkeypatch):
        """
        Strict contract: horizontal mirroring in continuous mode must flip grids, negate
        all lateral velocities/angles/steer (including `obs_ego_speed_y` and `out_actions[:, 2]`),
        swap `obs_dist_left` <-> `obs_dist_right`, and mirror `out_next_rl` in sync with `out_obs_rl`.
        """
        bd = _import_build_dataset_preserving_rng()
        monkeypatch.setattr(bd, "MIRROR_STEERING_THRESHOLD", 0.04)

        pres = make_presence_grid(ego_val=3, npcs=[(15, 2)], wall_cols=())[None, None, :, :].astype(np.float32)
        sy = np.zeros_like(pres)
        sy[0, 0, 15, 2] = 1.5
        out_obs = {
            "obs_presence": pres,
            "obs_speed_x": np.zeros_like(pres),
            "obs_speed_y": sy,
            "obs_lane_angle": np.array([[0.2]], dtype=np.float32),
            "obs_ego_in_lane_position_x": np.array([[0.4]], dtype=np.float32),
            "obs_ego_speed_y": np.array([[0.7]], dtype=np.float32),
            "obs_steering_angle": np.array([[0.25]], dtype=np.float32),
            "obs_dist_left": np.array([[2.0]], dtype=np.float32),
            "obs_dist_right": np.array([[5.0]], dtype=np.float32),
        }
        out_actions = np.array([[0.4, 0.0, 0.25]], dtype=np.float32)

        aug_obs, aug_act = bd.apply_mirror_augmentation(out_obs, out_actions, mode="continuous")
        assert len(aug_act) == 2
        # Grid flipped horizontally: col 2 -> col 8
        assert aug_obs["obs_presence"][1, 0, 15, 8] == 1.0
        assert aug_obs["obs_speed_y"][1, 0, 15, 8] == pytest.approx(-1.5)
        # Lateral scalars + continuous action steer must all be negated and left/right swapped
        assert aug_obs["obs_lane_angle"][1, 0] == pytest.approx(-0.2)
        assert aug_obs["obs_ego_in_lane_position_x"][1, 0] == pytest.approx(-0.4)
        assert aug_obs["obs_ego_speed_y"][1, 0] == pytest.approx(-0.7), "obs_ego_speed_y was not negated"
        assert aug_act[1, 2] == pytest.approx(-0.25), "continuous out_actions[:, 2] (steer) was not negated"
        assert aug_obs["obs_dist_left"][1, 0] == pytest.approx(5.0), "obs_dist_left/right were not swapped"
        assert aug_obs["obs_dist_right"][1, 0] == pytest.approx(2.0), "obs_dist_left/right were not swapped"

        # Pass B next_obs dict mirroring check
        out_next = {f"next_{k}": v.copy() for k, v in out_obs.items()}
        aug_next, _ = bd.apply_mirror_augmentation(out_next, aug_act, mode="continuous")
        assert len(aug_next["next_obs_presence"]) == len(aug_obs["obs_presence"]), (
            "Pass B next_obs mirror length mismatch"
        )

    def test_remap_presence_grid_preserves_already_remapped_ego_3(self):
        """
        Strict contract: `remap_presence_grid` must map BOTH raw ego (`9`) and already-remapped
        ego (`3`, as present on frame 0 of existing DAgger interventions) to `3`, never erasing ego to `0`.
        """
        bd = _import_build_dataset_preserving_rng()
        g_raw9 = make_presence_grid(ego_val=9, npcs=[(15, 5)], wall_cols=())
        g_remapped3 = make_presence_grid(ego_val=3, npcs=[(15, 5)], wall_cols=())
        batch = np.stack([g_remapped3, g_raw9], axis=0).astype(np.float32)

        remapped = bd.remap_presence_grid({"obs_presence": batch.copy()}, verify=False)["obs_presence"]
        assert remapped[0, 12, 5] == 3.0, "remap_presence_grid erased ego=3 to 0 on frame 0"
        assert remapped[1, 12, 5] == 3.0

    def test_build_dataset_mode_discrete_overrides_continuous_bc_config(self, tmp_path, monkeypatch):
        """
        Strict contract: running `build_dataset.run_pipeline(mode='discrete')` while
        `bc_config.ACTION_MODE == 'continuous'` must allocate discrete (N, 2) int64 actions
        and write to `DISCRETE_DATASET_PATH` without crashing.
        """
        bd = _import_build_dataset_preserving_rng()
        demo_dir = tmp_path / "demos"
        demo_dir.mkdir()
        demo_path = write_synthetic_raw_demo(demo_dir / "ep0.npz", T=10, terminated_at_end=False)
        # write_synthetic_raw_demo stores continuous (T, 3); replace with discrete (T, 2) int64 matching real demos
        with np.load(demo_path) as z:
            d = {k: z[k] for k in z.files}
        d["actions"] = np.tile(np.array([[0, 3]], dtype=np.int64), (10, 1))
        np.savez_compressed(demo_path, **d)

        bc_out = tmp_path / "out_discrete.npz"
        rl_out = tmp_path / "out_rl.npz"
        monkeypatch.setattr(bd.bc_config, "ACTION_MODE", "continuous")
        monkeypatch.setattr(bd.bc_config, "DISCRETE_DATASET_PATH", bc_out)
        monkeypatch.setattr(bd, "DEMO_DIRS", [demo_dir])
        monkeypatch.setattr(bd, "BC_OUT_PATH", tmp_path / "wrong_continuous_path.npz")
        monkeypatch.setattr(bd, "RL_OUT_PATH", rl_out)
        monkeypatch.setattr(bd, "WINDOW_SIZE", 1)
        monkeypatch.setattr(bd, "FILTER_IDLE_FRAMES", False)
        monkeypatch.setattr(bd, "MIRROR_DATASET", False)
        monkeypatch.setattr(bd, "SIMPLIFY_ACTIONS", False)

        bd.run_pipeline(mode="discrete", visualize=False)

        assert bc_out.exists(), "run_pipeline(mode='discrete') did not write to DISCRETE_DATASET_PATH"
        meta_out = bc_out.with_suffix(".meta.json")
        assert meta_out.exists(), "run_pipeline(mode='discrete') did not write companion .meta.json next to bc_out"
        assert json.loads(meta_out.read_text(encoding="utf-8"))["pipeline_config"]["mode"] == "discrete"
        with np.load(bc_out) as out:
            assert out["actions"].ndim == 2 and out["actions"].shape[1] == 2
            assert np.issubdtype(out["actions"].dtype, np.integer)

    def test_importing_build_dataset_does_not_reset_global_rng(self):
        """Importing/reloading build_dataset must not silently reseed Python/NumPy/Torch RNGs."""
        import importlib
        from imitation import build_dataset as bd

        random.seed(98765)
        np.random.seed(98765)
        torch.manual_seed(98765)
        py_st = random.getstate()
        np_st = np.random.get_state()
        th_st = torch.get_rng_state()

        expected = (random.random(), float(np.random.rand()), float(torch.rand(1).item()))

        random.setstate(py_st)
        np.random.set_state(np_st)
        torch.set_rng_state(th_st)
        importlib.reload(bd)

        actual = (random.random(), float(np.random.rand()), float(torch.rand(1).item()))
        assert actual == expected, f"Reloading build_dataset mutated global RNG state: {actual} != {expected}"
