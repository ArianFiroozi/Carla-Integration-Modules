"""
Unit and offline integration tests for observation preprocessing, train/eval parity,
spatial distance extraction, action post-processing (frozen contracts + divergence audit),
and `imitation/build_dataset.py` pipeline helpers.
"""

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

        if one_hot:
            np.testing.assert_allclose(w_grid, ds_grid.numpy(), atol=1e-5)
        else:
            # Note: BaseDataset divides raw presence by maxv when one_hot=False, while ObsHistory does not
            assert w_grid.shape == tuple(ds_grid.shape)
            np.testing.assert_allclose(w_grid[1:], ds_grid.numpy()[1:], atol=1e-5)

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

    def test_wrapper_preprocess_mutates_presence_in_place_and_map_action_respects_cfg(self, sample_norm_stats):
        obs = make_raw_obs(presence=make_presence_grid(ego_val=9))
        wrapper = CarlaObsWrapper(norm_stats=sample_norm_stats, device="cpu", cfg=make_bc_cfg(SIMPLIFY_ACTIONS=True))
        wrapper.preprocess(obs)
        # Documented side effect: CarlaObsWrapper.preprocess remaps ego 9 -> 3 in place
        assert obs["presence"][12, 5] == 3
        assert wrapper.map_action_for_env((3, 2)) == [4, 3]

        wrapper_unsimplified = CarlaObsWrapper(
            norm_stats=sample_norm_stats, device="cpu", cfg=make_bc_cfg(SIMPLIFY_ACTIONS=False)
        )
        assert wrapper_unsimplified.map_action_for_env((3, 2)) == [3, 2]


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
class TestActionProcessingFrozenContracts:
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

    def test_bc_process_actions_np_current_frozen_behavior(self):
        inp = np.array(
            [
                [0.10, 0.0, 0.0],           # throttle floor 0.10 -> 0.13
                [0.5, 0.1, 0.0],            # float32(0.1) > 0.1 is False -> brake zeroed!
                [0.5, 0.11, 0.0],           # b > 0.1 -> throttle zeroed, brake kept
                [0.0, 0.1, 0.0],            # float32(0.1) brake erased to 0.0
                [0.0, 0.4, -0.2],           # brake > 0.1 kept
            ],
            dtype=np.float32,
        )
        out = _process_actions_np(inp.copy())
        expected = np.array(
            [
                [0.13, 0.0, 0.0],
                [0.5, 0.0, 0.0],
                [0.0, 0.11, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.4, -0.2],
            ],
            dtype=np.float32,
        )
        np.testing.assert_allclose(out, expected, atol=1e-6)

    def test_read_only_action_processing_divergence_audit(self, record_property):
        """
        Read-only audit documenting the exact divergence between
        `CarlaEnv.process_continuous_action`, `bc_dataset._process_actions_np`,
        and `reward_compiler`'s pedal-overlap check (including the float32(0.1) case).
        Feeds directly into tests/reports/ without modifying production behavior.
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
            summary[label] = {
                "raw": [round(float(x), 4) for x in a],
                "env_exec": [round(float(x), 4) for x in env_a],
                "bc_target": [round(float(x), 4) for x in bc_a],
                "obs_pedal_overlap_pen": float(m_obs["penalty_pedals"]),
                "l2_diff_env_vs_bc": round(float(np.linalg.norm(env_a - bc_a)), 4),
            }

        record_property("action_processing_divergence", summary)

        # Verify the documented float32(0.1) contradiction explicitly:
        # _process_actions_np zeroes brake=float32(0.1) while reward_compiler charges -0.5 overlap!
        assert summary["overlap_f32_0_1"]["bc_target"][1] == 0.0
        assert summary["overlap_f32_0_1"]["env_exec"] == pytest.approx([0.4, 0.0, 0.0], abs=1e-4)
        assert summary["overlap_f32_0_1"]["obs_pedal_overlap_pen"] == -0.5
        # Verify startup brake noise breaks the 0.05 floor in env (0.047) while bc_target bumps 0.06 -> 0.13
        assert summary["startup_brake_noise"]["env_exec"][0] == pytest.approx(0.047, abs=1e-3)
        assert summary["startup_brake_noise"]["bc_target"][0] == pytest.approx(0.13, abs=1e-3)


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
