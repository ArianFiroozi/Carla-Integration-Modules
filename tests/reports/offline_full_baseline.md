# Test Suite Report — `offline_full_baseline`

- **Generated:** `2026-12-16 16:36:33` | **Git commit:** `b2acaca` | **Exit status:** `1`
- **Runtime:** Python `3.8.10`, pytest `8.3.5`, NumPy `1.24.4`, PyTorch `2.4.1+cu124` (CUDA=True)
- **Command args:** `-m not carla --save-report --report-name offline_full_baseline -v`

## Summary

| Total | Passed | Failed | Errors | Skipped | Duration |
|---:|---:|---:|---:|---:|---:|
| 209 | 177 | 32 | 0 | 0 | 79.50s |

## Per-File Breakdown

| File | Passed | Failed/Err | Skipped |
|---|---:|---:|---:|
| `tests/test_bev_geometry.py` | 13 | 4 | 0 |
| `tests/test_checkpointing_and_training_loops.py` | 12 | 6 | 0 |
| `tests/test_diagnostics_pipeline.py` | 7 | 0 | 0 |
| `tests/test_networks_and_bc.py` | 16 | 5 | 0 |
| `tests/test_obs_and_action_parity.py` | 31 | 3 | 0 |
| `tests/test_offline_rl_and_dagger.py` | 12 | 6 | 0 |
| `tests/test_preflight_utils_and_cli.py` | 31 | 0 | 0 |
| `tests/test_replay_buffer.py` | 3 | 4 | 0 |
| `tests/test_reward_compiler.py` | 32 | 3 | 0 |
| `tests/test_sac_agent.py` | 20 | 1 | 0 |

## Failed / Error Tests (32)

| Test | Outcome | Failure Summary |
|---|---|---|
| `tests/test_bev_geometry.py::TestCellCenteredBevGridContract::test_left_right_symmetry_around_ego_column_5` | `failed` | AssertionError: dy=-0.1m must bin into ego center col 5 ([-1, +1)m) |
| `tests/test_bev_geometry.py::TestCellCenteredBevGridContract::test_npc_and_wall_cell_centers_agree` | `failed` | AssertionError: dy=-0.9m should be inside col 5 [-1, +1)m |
| `tests/test_bev_geometry.py::TestCellCenteredBevGridContract::test_npc_ahead_at_1_2m_not_overwritten_by_ego_and_ego_speed_stays_clean` | `failed` | AssertionError: NPC at dx=+1.2m was overwritten by ego cell (12, 5) |
| `tests/test_bev_geometry.py::TestCellCenteredBevGridContract::test_two_npcs_in_same_cell_do_not_double_velocity` | `failed` | AssertionError: Velocity summed across 2 NPCs in same cell: 10.0 |
| `tests/test_checkpointing_and_training_loops.py::TestSACCheckpointingAndCleanup::test_cleanup_old_checkpoints_preserves_last_complete_pair_after_failed_state_save` | `failed` | AssertionError: cleanup_old_checkpoints(keep=1) pruned .pt and .pkl independently and deleted checkpoint_step_5000.pt, leaving zero resumable complete checkpoint pairs on disk |
| `tests/test_checkpointing_and_training_loops.py::TestSACTrainingLoopAndResumeContracts::test_sac_mid_episode_eval_does_not_corrupt_next_training_transition` | `failed` | AssertionError: Mid-episode eval corrupted replay transition across episodes: per-step \|vx_s - vx_s'\| = [0.0, 0.0, 0.0, 4.0, 0.0] (train_sac.py runs evaluate() on the shared env without resetting outer obs/episode state) |
| `tests/test_checkpointing_and_training_loops.py::TestAWACCheckpointingAndTrainingLoopContracts::test_awac_load_full_checkpoint_falls_back_past_corrupt_and_unpaired_latest` | `failed` | _pickle.UnpicklingError: pickle data was truncated |
| `tests/test_checkpointing_and_training_loops.py::TestAWACCheckpointingAndTrainingLoopContracts::test_awac_resume_dir_without_resume_flag_resumes_existing_dir` | `failed` | AssertionError: train_awac ignored --resume-dir without --resume and created a new directory: [WindowsPath('C:/Users/manih/AppData/Local/Temp/pytest-of-manih/pytest-13/test_awac_resume_dir_without_r0/awac_runs/2026-01-04_00-00-00_awac_Existing'), WindowsPath('C:/Users/manih/AppData/Local/Temp/pytest-of-manih/pytest-13/test_awac_resume_dir_without_r0/awac_runs/2026-12-16_16-35-15_awac_Mani')] |
| `tests/test_checkpointing_and_training_loops.py::TestAWACCheckpointingAndTrainingLoopContracts::test_awac_resume_restores_rng_state` | `failed` | AssertionError: train_awac resume did not restore Python RNG state (0.12049047611259744 != 0.41661987254534116) |
| `tests/test_checkpointing_and_training_loops.py::TestAWACCheckpointingAndTrainingLoopContracts::test_awac_online_loop_does_not_mark_timeout_truncation_as_terminal_done` | `failed` | AssertionError: train_awac stored done=1.0 on max-steps timeout truncation (got [0.0, 0.0, 1.0, 0.0, 1.0]); train_awac.py:355 sets `done = terminated or truncated` instead of `done = terminated` |
| `tests/test_networks_and_bc.py::TestFeatureExtractorAndHeads::test_gaussian_head_shared_and_decoupled_init_log_std_to_configured_bias` | `failed` | AssertionError: Decoupled BCGaussianContinuousHead initial log_std is input-dependent (max deviation from bias=-2.0 is 2.484113; speed_logstd/steer_logstd weights not zeroed) |
| `tests/test_networks_and_bc.py::TestGaussianAndDiscreteBCContracts::test_gaussian_bc_pipeline_can_represent_low_throttle_targets` | `failed` | AssertionError: Gaussian BC pipeline failed to represent low-throttle target [0.05, 0.0, -0.8]: MAE=0.3295 (double-squashing traps throttle/brake inside [0.5, 0.8808]) |
| `tests/test_networks_and_bc.py::TestGaussianAndDiscreteBCContracts::test_gaussian_bc_eval_avg_std_respects_configured_std_bounds` | `failed` | AssertionError: Gaussian BC avg_std=1.0513 outside [MIN_STD=0.05, MAX_STD=1.0] (log_std clamped with linear std bounds instead of log bounds) |
| `tests/test_networks_and_bc.py::TestGaussianAndDiscreteBCContracts::test_gaussian_bc_with_weighted_loss_computes_scalar_loss` | `failed` | IndexError: too many indices for tensor of dimension 1 |
| `tests/test_networks_and_bc.py::TestGaussianAndDiscreteBCContracts::test_build_bc_model_discrete_returns_discrete_actor_head` | `failed` | AssertionError: Expected mode='discrete', got mode='continuous' |
| `tests/test_obs_and_action_parity.py::TestSpatialDistancesContract::test_clear_road_distance_must_not_be_smaller_than_far_obstacle` | `failed` | AssertionError: Clear road front (10.0) < far obstacle (12.0) |
| `tests/test_obs_and_action_parity.py::TestBuildDatasetPipeline::test_pass_b_rl_compilation_keeps_terminal_crashes_and_has_no_unwritten_rows` | `failed` | ValueError: [DATA FATAL] Corrupt control targets in demo data: throttle_max=2.54, brake_max=0.00, \|steer\|_max=2.04 (expected throttle/brake in [0,1], steer in [-1,1]). A source demo file is corrupt — inspect the directories in DEMO_LIST. |
| `tests/test_obs_and_action_parity.py::TestBuildDatasetPipeline::test_mirror_augmentation_continuous_and_pass_b_contract` | `failed` | AssertionError: obs_ego_speed_y was not negated |
| `tests/test_offline_rl_and_dagger.py::TestAWACAgentContracts::test_awac_critic_target_soft_updates_during_warmup` | `failed` | AssertionError: AWAC critic_target remained frozen at random initialization throughout critic warmup (early return at awac_agent.py skips soft_update) |
| `tests/test_offline_rl_and_dagger.py::TestAWACAgentContracts::test_awac_online_actor_and_critic_have_zero_dropout_in_train_mode` | `failed` | AssertionError: AWACActor exhibits stochastic dropout noise in .train() mode (expected dropout=0.0) |
| `tests/test_offline_rl_and_dagger.py::TestAWACAgentContracts::test_awac_critic_target_is_deterministic_eval_mode` | `failed` | AssertionError: AWACAgent.critic_target is in .train() mode instead of .eval() |
| `tests/test_offline_rl_and_dagger.py::TestIQLAgentAndBufferContracts::test_iql_value_target_computation_is_deterministic` | `failed` | AssertionError: IQL Bellman target next_v is stochastic across RNG seeds (max_diff=0.00402; IQLValueNet runs dropout=0.2 in .train() mode during no_grad target computation) |
| `tests/test_offline_rl_and_dagger.py::TestIQLAgentAndBufferContracts::test_iql_populate_buffer_retains_terminal_crash_and_preserves_timeout_bootstrap` | `failed` | AssertionError: train_iql.populate_buffer dropped terminal crash frame t=T-1 (loaded 11/12 transitions, done_count=0, min_reward=1.00; expected done_count=1, min_reward=-10.0) |
| `tests/test_offline_rl_and_dagger.py::TestIQLDatasetContracts::test_iql_configured_data_dir_actions_match_agent_action_dim` | `failed` | AssertionError: offline_rl_config.SAVE_DIR (C:\carla\Carla-Integration-Modules\imitation\data\demos\map1_30car) stores actions with shape=(2000, 2), dtype=int64 (discrete manual controls) which is incompatible with IQLAgent's continuous ACTION_DIM=3 (float32) and crashes SACCritic on first update |
| `tests/test_replay_buffer.py::TestOfflineReplayLoadingContracts::test_load_offline_dataset_uses_saved_next_obs_at_episode_boundary` | `failed` | AssertionError: Episode-boundary teleportation: got 1.2000 (ep1 start=1.2000) instead of saved next_obs (-1.4000) |
| `tests/test_replay_buffer.py::TestOfflineReplayLoadingContracts::test_load_offline_dataset_alignment_when_undersampling_enabled` | `failed` | assert 14 == 20 |
| `tests/test_replay_buffer.py::TestRealDatasetAudit::test_real_buffer_has_no_unwritten_trailing_rows` | `failed` | AssertionError: Found 92 unwritten rows (obs_dist_front == 0.0) in dataset_rl_buffer.npz |
| `tests/test_replay_buffer.py::TestRealDatasetAudit::test_real_buffer_rewards_match_current_config_obs_only` | `failed` | AssertionError: Stale preloaded rewards in dataset_rl_buffer.npz: MAE=0.2226, bias=-0.1680 (stored max=1.5000; rebuild via scripts/rebuild_buffer.bat) |
| `tests/test_reward_compiler.py::TestTensorVsNumpyParity::test_batched_obs_tensor_computes_proximity_from_3d_presence` | `failed` | AssertionError: |
| `tests/test_reward_compiler.py::TestOnlineOfflineParityAndProximity::test_curved_wall_without_npc_must_not_trigger_proximity_penalty` | `failed` | AssertionError: Wall cells falsely detected as lead vehicle at 4.0m |
| `tests/test_reward_compiler.py::TestOnlineOfflineParityAndProximity::test_lead_corridor_left_right_symmetry` | `failed` | AssertionError: Asymmetric lead corridor around ego col 5: col 4 -> 4.0m vs col 6 -> 999.0m |
| `tests/test_sac_agent.py::TestSACAgentUpdateContracts::test_sac_critic_target_soft_updates_during_warmup` | `failed` | AssertionError: SAC critic_target remained frozen at random initialization throughout critic warmup (early return at sac_agent.py skips soft_update) |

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

### `tests/test_offline_rl_and_dagger.py::TestAWACRealBCHandoff::test_real_bc_checkpoint_loads_into_awac_with_eval_parity` (`passed`)

| Metric | Value |
|---|---|
| `bc_to_awac_eval_max_abs_diff` | `0.0` |

### `tests/test_offline_rl_and_dagger.py::TestIQLDatasetContracts::test_iql_configured_data_dir_actions_match_agent_action_dim` (`failed`)

| Metric | Value |
|---|---|
| `iql_data_dir` | `C:\carla\Carla-Integration-Modules\imitation\data\demos\map1_30car` |
| `iql_sample_file` | `map1_20260422_172747_ep0000.npz` |
| `iql_sample_action_shape` | `(2000, 2)` |
| `iql_sample_action_dtype` | `int64` |

### `tests/test_offline_rl_and_dagger.py::TestIQLDatasetContracts::test_real_bc_checkpoint_loads_into_iql_with_eval_parity` (`passed`)

| Metric | Value |
|---|---|
| `bc_to_iql_eval_max_abs_diff` | `0.0` |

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

### `tests/test_sac_agent.py::TestRealBCCheckpointToSACHandoff::test_real_bc_checkpoint_loads_into_sac_with_eval_parity_and_refreshed_anchor` (`passed`)

| Metric | Value |
|---|---|
| `bc_to_sac_eval_max_abs_diff` | `0.0` |
