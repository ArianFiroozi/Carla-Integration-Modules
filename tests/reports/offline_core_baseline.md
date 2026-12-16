# Test Suite Report — `offline_core_baseline`

- **Generated:** `2026-12-16 12:19:07` | **Git commit:** `6182cab` | **Exit status:** `1`
- **Runtime:** Python `3.8.10`, pytest `8.3.5`, NumPy `1.24.4`, PyTorch `2.4.1+cu124` (CUDA=True)
- **Command args:** `-m not carla --save-report --report-name offline_core_baseline -v`

## Summary

| Total | Passed | Failed | Errors | Skipped | Duration |
|---:|---:|---:|---:|---:|---:|
| 101 | 86 | 14 | 0 | 1 | 14.31s |

## Per-File Breakdown

| File | Passed | Failed/Err | Skipped |
|---|---:|---:|---:|
| `tests/test_bev_geometry.py` | 13 | 4 | 0 |
| `tests/test_diagnostics_pipeline.py` | 7 | 0 | 0 |
| `tests/test_live_carla_diagnostics.py` | 0 | 0 | 1 |
| `tests/test_obs_and_action_parity.py` | 31 | 3 | 0 |
| `tests/test_replay_buffer.py` | 3 | 4 | 0 |
| `tests/test_reward_compiler.py` | 32 | 3 | 0 |

## Failed / Error Tests (14)

| Test | Outcome | Failure Summary |
|---|---|---|
| `tests/test_bev_geometry.py::TestCellCenteredBevGridContract::test_left_right_symmetry_around_ego_column_5` | `failed` | AssertionError: dy=-0.1m must bin into ego center col 5 ([-1, +1)m) |
| `tests/test_bev_geometry.py::TestCellCenteredBevGridContract::test_npc_and_wall_cell_centers_agree` | `failed` | AssertionError: dy=-0.9m should be inside col 5 [-1, +1)m |
| `tests/test_bev_geometry.py::TestCellCenteredBevGridContract::test_npc_ahead_at_1_2m_not_overwritten_by_ego_and_ego_speed_stays_clean` | `failed` | AssertionError: NPC at dx=+1.2m was overwritten by ego cell (12, 5) |
| `tests/test_bev_geometry.py::TestCellCenteredBevGridContract::test_two_npcs_in_same_cell_do_not_double_velocity` | `failed` | AssertionError: Velocity summed across 2 NPCs in same cell: 10.0 |
| `tests/test_obs_and_action_parity.py::TestSpatialDistancesContract::test_clear_road_distance_must_not_be_smaller_than_far_obstacle` | `failed` | AssertionError: Clear road front (10.0) < far obstacle (12.0) |
| `tests/test_obs_and_action_parity.py::TestBuildDatasetPipeline::test_pass_b_rl_compilation_keeps_terminal_crashes_and_has_no_unwritten_rows` | `failed` | ValueError: [DATA FATAL] Corrupt control targets in demo data: throttle_max=2.54, brake_max=0.00, \|steer\|_max=2.04 (expected throttle/brake in [0,1], steer in [-1,1]). A source demo file is corrupt — inspect the directories in DEMO_LIST. |
| `tests/test_obs_and_action_parity.py::TestBuildDatasetPipeline::test_mirror_augmentation_continuous_and_pass_b_contract` | `failed` | AssertionError: obs_ego_speed_y was not negated |
| `tests/test_replay_buffer.py::TestOfflineReplayLoadingContracts::test_load_offline_dataset_uses_saved_next_obs_at_episode_boundary` | `failed` | AssertionError: Episode-boundary teleportation: got 1.2000 (ep1 start=1.2000) instead of saved next_obs (-1.4000) |
| `tests/test_replay_buffer.py::TestOfflineReplayLoadingContracts::test_load_offline_dataset_alignment_when_undersampling_enabled` | `failed` | assert 14 == 20 |
| `tests/test_replay_buffer.py::TestRealDatasetAudit::test_real_buffer_has_no_unwritten_trailing_rows` | `failed` | AssertionError: Found 92 unwritten rows (obs_dist_front == 0.0) in dataset_rl_buffer.npz |
| `tests/test_replay_buffer.py::TestRealDatasetAudit::test_real_buffer_rewards_match_current_config_obs_only` | `failed` | AssertionError: Stale preloaded rewards in dataset_rl_buffer.npz: MAE=0.2226, bias=-0.1680 (stored max=1.5000; rebuild via scripts/rebuild_buffer.bat) |
| `tests/test_reward_compiler.py::TestTensorVsNumpyParity::test_batched_obs_tensor_computes_proximity_from_3d_presence` | `failed` | AssertionError: |
| `tests/test_reward_compiler.py::TestOnlineOfflineParityAndProximity::test_curved_wall_without_npc_must_not_trigger_proximity_penalty` | `failed` | AssertionError: Wall cells falsely detected as lead vehicle at 4.0m |
| `tests/test_reward_compiler.py::TestOnlineOfflineParityAndProximity::test_lead_corridor_left_right_symmetry` | `failed` | AssertionError: Asymmetric lead corridor around ego col 5: col 4 -> 4.0m vs col 6 -> 999.0m |

## Recorded Diagnostic Properties

### `tests/test_bev_geometry.py::TestMap1XodrSanity::test_map1_xodr_structure_and_lane_widths` (`passed`)

| Metric | Value |
|---|---|
| `xodr_road_count` | `58` |
| `xodr_driving_lane_count` | `232` |
| `xodr_unique_widths_m` | `[3.2]` |

### `tests/test_obs_and_action_parity.py::TestActionProcessingFrozenContracts::test_read_only_action_processing_divergence_audit` (`passed`)

| Metric | Value |
|---|---|
| `action_processing_divergence` | `{"overlap_f32_0_1": {"raw": [0.5, 0.1, 0.0], "env_exec": [0.4, 0.0, 0.0], "bc_target": [0.5, 0.0, 0.0], "obs_pedal_overlap_pen": -0.5, "l2_diff_env_vs_bc": 0.1}, "overlap_0_2": {"raw": [0.5, 0.2, 0.0], "env_exec": [0.3, 0.0, 0.0], "bc_target": [0.0, 0.2, 0.0], "obs_pedal_overlap_pen": -0.5, "l2_diff_env_vs_bc": 0.3606}, "startup_brake_noise": {"raw": [0.06, 0.013, 0.0], "env_exec": [0.047, 0.0, 0.0], "bc_target": [0.13, 0.0, 0.0], "obs_pedal_overlap_pen": -0.0, "l2_diff_env_vs_bc": 0.083}, "light_throttle_0_10": {"raw": [0.1, 0.0, 0.0], "env_exec": [0.13, 0.0, 0.0], "bc_target": [0.13, 0.0, 0.0], "obs_pedal_overlap_pen": -0.0, "l2_diff_env_vs_bc": 0.0}, "light_brake_f32_0_1": {"raw": [0.0, 0.1, 0.0], "env_exec": [0.0, 0.1, 0.0], "bc_target": [0.0, 0.0, 0.0], "obs_pedal_overlap_pen": -0.0, "l2_diff_env_vs_bc": 0.1}, "strong_brake_0_4": {"raw": [0.0, 0.4, 0.0], "env_exec": [0.0, 0.4, 0.0], "bc_target": [0.0, 0.4, 0.0], "obs_pedal_overlap_pen": -0.0, "l2_diff_env_vs_bc": 0.0}}` |

### `tests/test_replay_buffer.py::TestRealDatasetAudit::test_real_buffer_has_no_unwritten_trailing_rows` (`failed`)

| Metric | Value |
|---|---|
| `total_rows` | `175797` |
| `source_file_count` | `92` |
| `trailing_zero_rows` | `92` |
| `dones_count` | `0` |
| `stored_reward_min` | `-0.5249` |
| `stored_reward_max` | `1.5` |

### `tests/test_replay_buffer.py::TestRealDatasetAudit::test_real_buffer_rewards_match_current_config_obs_only` (`failed`)

| Metric | Value |
|---|---|
| `recompiled_obs_mae` | `0.2226` |
| `recompiled_obs_bias` | `-0.168` |
| `overspeed_gt_7_8_frac` | `0.2461` |
| `brake_gt_0_15_frac` | `0.0018` |
| `suspected_boundary_jumps` | `92` |

### `tests/test_replay_buffer.py::TestRealDatasetAudit::test_clean_map1_30car_demo_folder_has_no_fast_duplicates` (`passed`)

| Metric | Value |
|---|---|
| `map1_30car_demo_count` | `92` |
| `overlap_with_archive_fast` | `0` |
