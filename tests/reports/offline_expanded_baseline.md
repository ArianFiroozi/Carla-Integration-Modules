# Test Suite Report — `offline_expanded_baseline`

- **Generated:** `2026-12-22 10:28:19` | **Git commit:** `fa9190f` | **Exit status:** `1`
- **Runtime:** Python `3.8.10`, pytest `8.3.5`, NumPy `1.24.4`, PyTorch `2.4.1+cu124` (CUDA=True)
- **Command args:** `-m not carla --save-report --report-name offline_expanded_baseline -q --tb=no`

## Summary

| Total | Passed | Failed | Errors | Skipped | Duration |
|---:|---:|---:|---:|---:|---:|
| 257 | 220 | 36 | 0 | 1 | 67.75s |

## Per-File Breakdown

| File | Passed | Failed/Err | Skipped |
|---|---:|---:|---:|
| `tests/test_bev_geometry.py` | 13 | 4 | 0 |
| `tests/test_carla_env_and_spawners_offline.py` | 3 | 9 | 0 |
| `tests/test_checkpointing_and_training_loops.py` | 22 | 2 | 0 |
| `tests/test_diagnostics_pipeline.py` | 7 | 0 | 0 |
| `tests/test_evaluators_and_recorders.py` | 6 | 5 | 0 |
| `tests/test_networks_and_bc.py` | 25 | 0 | 0 |
| `tests/test_obs_and_action_parity.py` | 29 | 11 | 0 |
| `tests/test_offline_rl_and_dagger.py` | 18 | 2 | 1 |
| `tests/test_preflight_utils_and_cli.py` | 31 | 0 | 0 |
| `tests/test_replay_buffer.py` | 8 | 0 | 0 |
| `tests/test_reward_compiler.py` | 37 | 3 | 0 |
| `tests/test_sac_agent.py` | 21 | 0 | 0 |

## Failed / Error Tests (36)

| Test | Outcome | Failure Summary |
|---|---|---|
| `tests/test_bev_geometry.py::TestCellCenteredBevGridContract::test_left_right_symmetry_around_ego_column_5` | `failed` | AssertionError: dy=-0.1m must bin into ego center col 5 ([-1, +1)m) |
| `tests/test_bev_geometry.py::TestCellCenteredBevGridContract::test_npc_and_wall_cell_centers_agree` | `failed` | AssertionError: dy=-0.9m should be inside col 5 [-1, +1)m |
| `tests/test_bev_geometry.py::TestCellCenteredBevGridContract::test_npc_ahead_at_1_2m_not_overwritten_by_ego_and_ego_speed_stays_clean` | `failed` | AssertionError: NPC at dx=+1.2m was overwritten by ego cell (12, 5) |
| `tests/test_bev_geometry.py::TestCellCenteredBevGridContract::test_two_npcs_in_same_cell_do_not_double_velocity` | `failed` | AssertionError: Velocity summed across 2 NPCs in same cell: 10.0 |
| `tests/test_carla_env_and_spawners_offline.py::TestCarlaEnvOfflineContracts::test_carla_env_wedged_server_reaches_3x_guard_when_reset_ticks_also_fail` | `failed` | RuntimeError: Simulated CARLA world.tick() timeout |
| `tests/test_carla_env_and_spawners_offline.py::TestCarlaEnvOfflineContracts::test_carla_env_autopilot_and_dagger_keep_vehicle_controller_controls_in_sync` | `failed` | AssertionError: Autopilot env.step(None) reported stale throttle_change=0.0 (expected 0.5) |
| `tests/test_carla_env_and_spawners_offline.py::TestCarlaEnvOfflineContracts::test_carla_env_reset_clears_settling_tick_sensor_flags_and_accepts_options` | `failed` | TypeError: reset() got an unexpected keyword argument 'options' |
| `tests/test_carla_env_and_spawners_offline.py::TestCarlaEnvOfflineContracts::test_carla_env_observation_space_contains_returned_obs` | `failed` | AssertionError: obs['traffic_signs'] has dtype float64, expected float32 |
| `tests/test_carla_env_and_spawners_offline.py::TestVehicleControllerAndSpawnersOffline::test_vehicle_controller_collision_verdicts_and_callback_ordering` | `failed` | AssertionError: collision_callback set self.collision_happened=True BEFORE computing self.last_collision (sensor-thread race condition mislabels crashes as off_map_fall) |
| `tests/test_carla_env_and_spawners_offline.py::TestVehicleControllerAndSpawnersOffline::test_vehicle_controller_lead_gap_invalidates_destroyed_npc_actor` | `failed` | AssertionError: Destroying one cached NPC broke _lead_vehicle_gap() for all remaining live NPCs (got 999.0) |
| `tests/test_carla_env_and_spawners_offline.py::TestVehicleControllerAndSpawnersOffline::test_pedestrian_spawner_filters_only_pedestrians_and_bounds_retries` | `failed` | AssertionError: spawn_pedestrians spawned non-pedestrian actor(s): ['walker.pedestrian.0001', 'controller.ai.walker', 'walker.pedestrian.0001', 'walker.pedestrian.0001', 'walker.pedestrian.0001', 'controller.ai.walker', 'controller.ai.walker', 'controller.ai.walker', 'walker.pedestrian.0001', 'controller.ai.walker'] |
| `tests/test_carla_env_and_spawners_offline.py::TestVehicleControllerAndSpawnersOffline::test_step_peds_controls_newly_respawned_walker_not_destroyed_actor` | `failed` | AssertionError: step_peds applied WalkerControl to the destroyed old walker instead of the respawned new_guy |
| `tests/test_carla_env_and_spawners_offline.py::TestVehicleControllerAndSpawnersOffline::test_lane_angle_wraps_output_within_minus_pi_to_pi` | `failed` | AssertionError: compute_lane_angle returned unwrapped angle -6.2483 rad outside [-pi, pi] |
| `tests/test_checkpointing_and_training_loops.py::TestSACTrainingLoopAndResumeContracts::test_sac_online_loop_does_not_store_tick_failed_recovery_transition` | `failed` | AssertionError: train_sac stored a spliced tick_failed_recovery transition across unrelated spawns: \|vx_s - vx_s'\| = [0.0, 4.0, 0.0] |
| `tests/test_checkpointing_and_training_loops.py::TestAWACCheckpointingAndTrainingLoopContracts::test_awac_online_loop_does_not_store_tick_failed_recovery_transition` | `failed` | AssertionError: train_awac stored a spliced tick_failed_recovery transition across unrelated spawns: \|vx_s - vx_s'\| = [0.0, 4.0, 0.0] |
| `tests/test_evaluators_and_recorders.py::TestEvaluateSacAndImitationContracts::test_evaluate_sac_run_eval_episode_survives_tick_failed_recovery` | `failed` | KeyError: 'velocity_x' |
| `tests/test_evaluators_and_recorders.py::TestEvaluateSacAndImitationContracts::test_evaluate_imitation_run_episode_survives_tick_failed_recovery` | `failed` | KeyError: 'velocity_x' |
| `tests/test_evaluators_and_recorders.py::TestEvaluateSacAndImitationContracts::test_evaluate_sac_compare_with_uses_comparison_models_own_norm_stats` | `failed` | AssertionError: --compare_with reused primary norm_stats instead of comparison model's BC norm_stats: [5.0, 5.0] |
| `tests/test_evaluators_and_recorders.py::TestEvaluateSacAndImitationContracts::test_bc_anchor_evaluator_squashes_gaussian_and_reads_custom_arch_from_config` | `failed` | AssertionError: BCAnchorEvaluator.try_load ignored checkpoint config.json and failed to load custom-architecture BC model |
| `tests/test_evaluators_and_recorders.py::TestRecordersAndRewardVerifierContracts::test_record_demos_manual_enables_rendering_and_closes_env` | `failed` | AssertionError: record_demos --mode manual did not set no_rendering=False (got None) |
| `tests/test_obs_and_action_parity.py::TestTrainEvalObservationParity::test_wrapper_matches_bc_dataset_continuous[True-False-z_score]` | `failed` | AssertionError: |
| `tests/test_obs_and_action_parity.py::TestTrainEvalObservationParity::test_wrapper_matches_bc_dataset_continuous[True-False-min_max]` | `failed` | AssertionError: |
| `tests/test_obs_and_action_parity.py::TestTrainEvalObservationParity::test_wrapper_matches_bc_dataset_continuous[True-False-fixed]` | `failed` | AssertionError: |
| `tests/test_obs_and_action_parity.py::TestTrainEvalObservationParity::test_wrapper_matches_bc_dataset_continuous[False-False-z_score]` | `failed` | AssertionError: |
| `tests/test_obs_and_action_parity.py::TestTrainEvalObservationParity::test_wrapper_matches_bc_dataset_continuous[False-False-min_max]` | `failed` | AssertionError: |
| `tests/test_obs_and_action_parity.py::TestTrainEvalObservationParity::test_wrapper_matches_bc_dataset_continuous[False-False-fixed]` | `failed` | AssertionError: |
| `tests/test_obs_and_action_parity.py::TestTrainEvalObservationParity::test_wrapper_preprocess_preserves_caller_obs_and_map_action_respects_cfg` | `failed` | AssertionError: CarlaObsWrapper.preprocess() mutated caller obs['presence'] in place (9 -> 3) |
| `tests/test_obs_and_action_parity.py::TestTrainEvalObservationParity::test_fixed_scaling_preserves_nonzero_non_speed_scalars` | `failed` | AssertionError: lane_angle was zeroed under fixed scaling: [0.   0.   0.2  0.01 0.   0.   0.   0.  ] |
| `tests/test_obs_and_action_parity.py::TestTrainEvalObservationParity::test_obs_history_recognizes_raw_ego_9_directly` | `failed` | AssertionError: ObsHistory ego channel missed raw ego ID 9 |
| `tests/test_obs_and_action_parity.py::TestBuildDatasetPipeline::test_remap_presence_grid_preserves_already_remapped_ego_3` | `failed` | AssertionError: remap_presence_grid erased ego=3 to 0 on frame 0 |
| `tests/test_obs_and_action_parity.py::TestBuildDatasetPipeline::test_build_dataset_mode_discrete_overrides_continuous_bc_config` | `failed` | TypeError: Cannot cast array data from dtype('float32') to dtype('int64') according to the rule 'safe' |
| `tests/test_offline_rl_and_dagger.py::TestImitationControllerOffline::test_imitation_controller_loads_gaussian_custom_arch_and_saves_clean_episodes` | `failed` | RuntimeError: Error(s) in loading state_dict for ImitationPolicy: |
| `tests/test_offline_rl_and_dagger.py::TestEnsembleDAggerOffline::test_ensemble_dagger_resets_after_intervention_crash_and_records_clean_controls` | `failed` | AssertionError: run_live_dagger continued stepping a terminated episode after human_intervention crashed |
| `tests/test_reward_compiler.py::TestOnlineOfflineParityAndProximity::test_obs_mode_reversing_and_lateral_slip_progress_matches_info_mode` | `failed` | AssertionError: mode='obs' awarded +1.000 forward progress while reversing at -6 m/s |
| `tests/test_reward_compiler.py::TestOnlineOfflineParityAndProximity::test_obs_mode_reversing_penalty_uses_backward_velocity_like_info_mode` | `failed` | AssertionError: mode='obs' missed rolling-backward penalty in forward gear (got -0.0) |
| `tests/test_reward_compiler.py::TestOnlineOfflineParityAndProximity::test_obs_mode_float32_brake_tap_0_1_parity_between_numpy_and_tensor` | `failed` | AssertionError: float32(0.1) brake tap triggered phantom pedal-overlap penalty (-0.5) in NumPy mode |

## Recorded Diagnostic Properties

### `tests/test_bev_geometry.py::TestMap1XodrSanity::test_map1_xodr_structure_and_lane_widths` (`passed`)

| Metric | Value |
|---|---|
| `xodr_road_count` | `58` |
| `xodr_driving_lane_count` | `232` |
| `xodr_unique_widths_m` | `[3.2]` |

### `tests/test_obs_and_action_parity.py::TestActionProcessingParityContracts::test_action_processing_parity_audit` (`passed`)

| Metric | Value |
|---|---|
| `action_processing_divergence` | `{"overlap_f32_0_1": {"raw": [0.5, 0.1, 0.0], "env_exec": [0.4, 0.0, 0.0], "bc_target": [0.4, 0.0, 0.0], "obs_pedal_overlap_pen": -0.5, "l2_diff_env_vs_bc": 0.0}, "overlap_0_2": {"raw": [0.5, 0.2, 0.0], "env_exec": [0.3, 0.0, 0.0], "bc_target": [0.3, 0.0, 0.0], "obs_pedal_overlap_pen": -0.5, "l2_diff_env_vs_bc": 0.0}, "startup_brake_noise": {"raw": [0.06, 0.013, 0.0], "env_exec": [0.047, 0.0, 0.0], "bc_target": [0.047, 0.0, 0.0], "obs_pedal_overlap_pen": -0.0, "l2_diff_env_vs_bc": 0.0}, "light_throttle_0_10": {"raw": [0.1, 0.0, 0.0], "env_exec": [0.13, 0.0, 0.0], "bc_target": [0.13, 0.0, 0.0], "obs_pedal_overlap_pen": -0.0, "l2_diff_env_vs_bc": 0.0}, "light_brake_f32_0_1": {"raw": [0.0, 0.1, 0.0], "env_exec": [0.0, 0.1, 0.0], "bc_target": [0.0, 0.1, 0.0], "obs_pedal_overlap_pen": -0.0, "l2_diff_env_vs_bc": 0.0}, "strong_brake_0_4": {"raw": [0.0, 0.4, 0.0], "env_exec": [0.0, 0.4, 0.0], "bc_target": [0.0, 0.4, 0.0], "obs_pedal_overlap_pen": -0.0, "l2_diff_env_vs_bc": 0.0}}` |

### `tests/test_offline_rl_and_dagger.py::TestAWACRealBCHandoff::test_real_bc_checkpoint_loads_into_awac_with_eval_parity` (`passed`)

| Metric | Value |
|---|---|
| `bc_to_awac_eval_max_abs_diff` | `0.0` |

### `tests/test_offline_rl_and_dagger.py::TestIQLDatasetContracts::test_real_bc_checkpoint_loads_into_iql_with_eval_parity` (`passed`)

| Metric | Value |
|---|---|
| `bc_to_iql_eval_max_abs_diff` | `0.0` |

### `tests/test_replay_buffer.py::TestRealDatasetAudit::test_real_buffer_has_no_unwritten_trailing_rows` (`passed`)

| Metric | Value |
|---|---|
| `total_rows` | `175716` |
| `source_file_count` | `92` |
| `trailing_zero_rows` | `0` |
| `dones_count` | `11` |
| `stored_reward_min` | `-10.0` |
| `stored_reward_max` | `1.5995` |

### `tests/test_replay_buffer.py::TestRealDatasetAudit::test_real_buffer_rewards_match_current_config_obs_only` (`passed`)

| Metric | Value |
|---|---|
| `recompiled_obs_mae` | `0.0` |
| `recompiled_obs_bias` | `-0.0` |
| `overspeed_gt_7_8_frac` | `0.2461` |
| `brake_gt_0_15_frac` | `0.0018` |
| `suspected_boundary_jumps` | `91` |

### `tests/test_replay_buffer.py::TestRealDatasetAudit::test_clean_map1_30car_demo_folder_has_no_fast_duplicates` (`passed`)

| Metric | Value |
|---|---|
| `map1_30car_demo_count` | `92` |
| `overlap_with_archive_fast` | `0` |

### `tests/test_sac_agent.py::TestRealBCCheckpointToSACHandoff::test_real_bc_checkpoint_loads_into_sac_with_eval_parity_and_refreshed_anchor` (`passed`)

| Metric | Value |
|---|---|
| `bc_to_sac_eval_max_abs_diff` | `0.0` |
