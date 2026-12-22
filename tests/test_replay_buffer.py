"""
Unit and dataset-audit tests for `utils/replay_buffer.py` and the real
preloaded expert dataset (`imitation/data/processed/dataset_rl_buffer.npz`).
"""

import json
import numpy as np
import pytest

from config import general_config
from utils.replay_buffer import SACReplayBuffer
from utils.reward_compiler import compile_reward
from tests.factories import make_bc_cfg, make_sample_norm_stats, write_synthetic_rl_dataset


@pytest.mark.unit
class TestOnlineReplayBuffer:
    def test_circular_fifo_wraparound_and_sample_shapes(self):
        buf = SACReplayBuffer(capacity=5, device="cpu", expert_ratio=0.5)
        assert len(buf) == 0
        with pytest.raises(AssertionError):
            buf.sample(2)

        for i in range(8):
            g = np.full((5, 25, 11), float(i), dtype=np.float32)
            s = np.full((8,), float(i), dtype=np.float32)
            a = np.array([0.3, 0.0, 0.05 * i], dtype=np.float32)
            buf.add(g, s, a, float(i), g + 1.0, s + 1.0, float(i == 7))

        assert buf.online_size == 5
        assert len(buf) == 5
        assert buf.ptr == 3  # 8 % 5
        # FIFO slots must hold the 5 most recent rewards {3, 4, 5, 6, 7}
        assert set(buf.rewards[:5, 0].tolist()) == {3.0, 4.0, 5.0, 6.0, 7.0}

        batch = buf.sample(4)
        g_b, s_b, a_b, r_b, gn_b, sn_b, d_b = batch
        assert g_b.shape == (4, 5, 25, 11)
        assert s_b.shape == (4, 8)
        assert a_b.shape == (4, 3)
        assert r_b.shape == (4, 1)
        assert gn_b.shape == (4, 5, 25, 11)
        assert sn_b.shape == (4, 8)
        assert d_b.shape == (4, 1)

    def test_dual_source_sampling_ratios_and_fallbacks(self, tmp_path):
        ds_path = write_synthetic_rl_dataset(tmp_path / "exp.npz", episodes=1, steps_per_ep=6)
        buf = SACReplayBuffer(capacity=20, device="cpu", expert_ratio=0.5)
        buf.load_offline_dataset(str(ds_path), dataset_cfg=make_bc_cfg())

        # Expert-only fallback (online_size == 0)
        assert buf.has_expert and buf.online_size == 0
        _, _, _, r_exp_only, _, _, _ = buf.sample(8)
        assert r_exp_only.shape == (8, 1)
        assert float(r_exp_only.min()) >= 0.99

        # Add online transitions with distinct reward = 99.0
        for _ in range(6):
            g = np.zeros((5, 25, 11), dtype=np.float32)
            s = np.zeros((8,), dtype=np.float32)
            a = np.zeros((3,), dtype=np.float32)
            buf.add(g, s, a, 99.0, g, s, 0.0)

        _, _, _, r_mix, _, _, _ = buf.sample(10)
        n_expert = int((r_mix[:, 0] < 50.0).sum().item())
        n_online = int((r_mix[:, 0] > 50.0).sum().item())
        assert n_expert == 5 and n_online == 5


@pytest.mark.unit
class TestOfflineReplayLoadingContracts:
    def test_load_offline_dataset_uses_saved_next_obs_at_episode_boundary(self, tmp_path):
        """
        Strict contract: `SACReplayBuffer.load_offline_dataset` must load
        the saved `next_obs_*` arrays from the RL dataset rather than assuming `next_idx = i + 1`
        across episode boundaries where `done == 0`.
        """
        stats = make_sample_norm_stats()
        ds_path = write_synthetic_rl_dataset(
            tmp_path / "two_ep.npz", episodes=2, steps_per_ep=5, norm_stats=stats, include_boundary_gap=True
        )
        buf = SACReplayBuffer(capacity=10, device="cpu")
        buf.load_offline_dataset(str(ds_path), dataset_cfg=make_bc_cfg())

        # Transition 4 is the last step of episode 0:
        # obs_ego_vx[4] = 2.4, saved next_obs_ego_vx[4] = 2.5, whereas episode 1 starts at obs_ego_vx[5] = 9.0!
        mean_vx = stats["obs_ego_speed_x"]["mean"]
        std_vx = stats["obs_ego_speed_x"]["std"]
        expected_next_vx_norm = (2.5 - mean_vx) / std_vx
        leaked_ep1_vx_norm = (9.0 - mean_vx) / std_vx

        actual_next_vx_norm = float(buf.exp_scalar_obs_next[4, 2])  # scalar index 2 = ego_speed_x
        assert actual_next_vx_norm == pytest.approx(expected_next_vx_norm, abs=1e-4), (
            f"Episode-boundary teleportation: got {actual_next_vx_norm:.4f} "
            f"(ep1 start={leaked_ep1_vx_norm:.4f}) instead of saved next_obs ({expected_next_vx_norm:.4f})"
        )

    def test_load_offline_dataset_alignment_when_undersampling_enabled(self, tmp_path):
        """
        Strict contract: if `USE_CONTINUOUS_UNDERSAMPLING=True`, `exp_actions`, `exp_rewards`,
        and `exp_dones` must remain aligned with identical lengths (no silent index drift).
        """
        ds_path = write_synthetic_rl_dataset(tmp_path / "under.npz", episodes=2, steps_per_ep=10)
        cfg = make_bc_cfg(
            USE_CONTINUOUS_UNDERSAMPLING=True,
            UNDERSAMPLING_THRESHOLD=0.5,
            UNDERSAMPLING_PROBABILITY=0.5,
        )
        np.random.seed(0)
        buf = SACReplayBuffer(capacity=10, device="cpu")
        buf.load_offline_dataset(str(ds_path), dataset_cfg=cfg)
        assert buf.expert_size > 0
        assert len(buf.exp_actions) == len(buf.exp_rewards) == len(buf.exp_dones) == buf.expert_size

    def test_load_offline_dataset_warns_loudly_on_legacy_missing_next_obs(self, tmp_path, capsys):
        """Regression test: missing `next_obs_*` must emit both stdout banner and UserWarning."""
        ds_path = write_synthetic_rl_dataset(tmp_path / "with_next.npz", episodes=1, steps_per_ep=5)
        legacy_path = tmp_path / "legacy_no_next.npz"
        with np.load(ds_path) as z:
            legacy_dict = {k: z[k] for k in z.files if not k.startswith("next_")}
        np.savez_compressed(legacy_path, **legacy_dict)
        meta_src = ds_path.with_suffix(".meta.json")
        if meta_src.exists():
            legacy_path.with_suffix(".meta.json").write_text(meta_src.read_text(encoding="utf-8"), encoding="utf-8")

        buf = SACReplayBuffer(capacity=10, device="cpu")
        with pytest.warns(UserWarning, match="LEGACY FALLBACK ENTERED"):
            buf.load_offline_dataset(str(legacy_path), dataset_cfg=make_bc_cfg())

        captured = capsys.readouterr()
        assert "LEGACY FALLBACK ENTERED" in captured.out
        assert buf.expert_size == 5


@pytest.mark.dataset
class TestRealDatasetAudit:
    def _dataset_paths(self, repo_root):
        proc = repo_root / "imitation" / "data" / "processed"
        buf_path = proc / "dataset_rl_buffer.npz"
        meta_path = proc / "dataset_rl_buffer.meta.json"
        if not buf_path.exists() or not meta_path.exists():
            pytest.skip(f"Preloaded RL buffer not present at {buf_path}")
        return buf_path, meta_path

    def test_real_buffer_has_no_unwritten_trailing_rows(self, repo_root, record_property):
        """
        Strict contract: every row in `dataset_rl_buffer.npz` must be validly populated
        (no trailing unwritten `np.empty` rows with `obs_dist_front == 0`).
        """
        buf_path, meta_path = self._dataset_paths(repo_root)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        with np.load(str(buf_path), allow_pickle=True) as z:
            df = z["obs_dist_front"][:, 0]
            dn = z["dones"]
            rw = z["rewards"]

        zero_df = int((df == 0.0).sum())
        record_property("total_rows", int(len(df)))
        record_property("source_file_count", len(meta.get("source_files", [])))
        record_property("trailing_zero_rows", zero_df)
        record_property("dones_count", int((dn > 0.5).sum()))
        record_property("stored_reward_min", round(float(rw.min()), 4))
        record_property("stored_reward_max", round(float(rw.max()), 4))

        assert zero_df == 0, f"Found {zero_df} unwritten rows (obs_dist_front == 0.0) in dataset_rl_buffer.npz"

    def test_real_buffer_rewards_match_current_config_obs_only(self, repo_root, record_property):
        """
        Strict contract: for obs-only source demos, stored rewards in
        `dataset_rl_buffer.npz` must match recompilation under current `general_config`
        + `utils/reward_compiler.py`. Arrays are loaded once into RAM before sampling.
        """
        buf_path, meta_path = self._dataset_paths(repo_root)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

        # Check whether source demos are obs-only (if info_* keys exist, obs-mode MAE is not strict)
        sample_src = meta.get("source_files", [])
        if sample_src:
            first_demo = repo_root / "imitation" / sample_src[0]
            if first_demo.exists():
                with np.load(str(first_demo), allow_pickle=True) as dz:
                    if any(k.startswith("info_") for k in dz.files):
                        pytest.skip("Source demos contain info_* keys; obs-mode MAE check not applicable")

        # Load all needed arrays once (never index NpzFile inside a loop!)
        with np.load(str(buf_path), allow_pickle=True) as z:
            vx = z["obs_ego_speed_x"][:, 0]
            vy = z["obs_ego_speed_y"][:, 0]
            nvx = z["next_obs_ego_speed_x"][:, 0]
            la = z["obs_lane_angle"][:, 0]
            lp = z["obs_ego_in_lane_position_x"][:, 0]
            th = z["obs_throttle"][:, 0]
            bk = z["obs_brake"][:, 0]
            st = z["obs_steering_angle"][:, 0]
            rv = z["obs_reverse"][:, 0]
            dn = z["dones"]
            rw = z["rewards"]
            pr = z["obs_presence"][:, 0]
            df = z["obs_dist_front"][:, 0]
            acts = z["actions"]

        spd = np.sqrt(vx**2 + vy**2)
        valid_mask = df > 0.0
        # Exclude rows immediately following an episode-boundary jump so steer/throttle delta is clean
        boundary_after = np.zeros(len(vx), dtype=bool)
        boundary_after[0] = True
        boundary_after[1:] = np.abs(nvx[:-1] - vx[1:]) > 0.05
        clean_indices = np.where(valid_mask & ~boundary_after)[0]

        sample_idx = clean_indices[np.linspace(0, len(clean_indices) - 1, min(2000, len(clean_indices)), dtype=int)]
        errs = []
        for i in sample_idx:
            step_obs = {
                "obs_ego_speed_x": float(vx[i]),
                "obs_ego_speed_y": float(vy[i]),
                "obs_lane_angle": float(la[i]),
                "obs_ego_in_lane_position_x": float(lp[i]),
                "obs_throttle": float(th[i]),
                "obs_brake": float(bk[i]),
                "obs_reverse": float(rv[i]),
                "terminated": float(dn[i]),
                "steer_change": abs(float(st[i]) - float(st[i - 1])),
                "throttle_change": abs(float(th[i]) - float(th[i - 1])),
                "obs_presence": pr[i],
            }
            r_cur, _ = compile_reward(step_obs, general_config, mode="obs", is_tensor=False)
            errs.append(r_cur - float(rw[i]))

        errs_arr = np.asarray(errs, dtype=np.float64)
        mae = float(np.abs(errs_arr).mean())
        bias = float(errs_arr.mean())

        record_property("recompiled_obs_mae", round(mae, 4))
        record_property("recompiled_obs_bias", round(bias, 4))
        record_property("overspeed_gt_7_8_frac", round(float((spd[valid_mask] > 7.8).mean()), 4))
        record_property("brake_gt_0_15_frac", round(float((acts[valid_mask, 1] > 0.15).mean()), 4))
        record_property("suspected_boundary_jumps", int(boundary_after[1:].sum()))

        assert mae < 0.02, (
            f"Stale preloaded rewards in dataset_rl_buffer.npz: MAE={mae:.4f}, bias={bias:+.4f} "
            f"(stored max={float(rw.max()):.4f}; rebuild via scripts/rebuild_buffer.bat)"
        )

    def test_clean_map1_30car_demo_folder_has_no_fast_duplicates(self, repo_root, record_property):
        demo_dir = repo_root / "imitation" / "data" / "demos" / "map1_30car"
        fast_dir = repo_root / "imitation" / "data" / "archive" / "map1_30car_fast"
        if not demo_dir.exists():
            pytest.skip("map1_30car demo directory not present")

        demo_names = {p.name for p in demo_dir.glob("*.npz")}
        fast_names = {p.name for p in fast_dir.glob("*.npz")} if fast_dir.exists() else set()
        overlap = sorted(demo_names & fast_names)

        record_property("map1_30car_demo_count", len(demo_names))
        record_property("overlap_with_archive_fast", len(overlap))

        assert len(overlap) == 0, f"Found {len(overlap)} duplicate fast demos inside map1_30car: {overlap[:5]}"
        assert len(demo_names) == 92
