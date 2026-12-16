# Test Suite Report — `live_carla_baseline`

- **Generated:** `2026-12-16 15:52:12` | **Git commit:** `fefaee2` | **Exit status:** `1`
- **Runtime:** Python `3.8.10`, pytest `8.3.5`, NumPy `1.24.4`, PyTorch `2.4.1+cu124` (CUDA=True)
- **Command args:** `-m carla --save-report --report-name live_carla_baseline -v`

## Summary

| Total | Passed | Failed | Errors | Skipped | Duration |
|---:|---:|---:|---:|---:|---:|
| 11 | 9 | 2 | 0 | 0 | 82.07s |

## Per-File Breakdown

| File | Passed | Failed/Err | Skipped |
|---|---:|---:|---:|
| `tests/test_live_carla_diagnostics.py` | 1 | 0 | 0 |
| `tests/test_live_carla_env.py` | 8 | 2 | 0 |

## Failed / Error Tests (2)

| Test | Outcome | Failure Summary |
|---|---|---|
| `tests/test_live_carla_env.py::TestLiveResetSpawnAndTeardownStability::test_env_close_reverts_sync_mode_and_cleans_up_actors_and_sensors` | `failed` | AssertionError: CarlaEnv.close() leaked 11 vehicles and 2 listening sensors on the server |
| `tests/test_live_carla_env.py::TestLiveSeedDeterminism::test_seed_determinism_with_traffic_initial_spawns_and_multistep_tm` | `failed` | AssertionError: Traffic Manager multi-step trajectories diverged across identical env.reset(seed=42) runs: max_npc_diff=35.044m, ego_diff=0.000m (CarlaEnv.reset does not call tm.set_random_device_seed) |

## Recorded Diagnostic Properties

### `tests/test_live_carla_env.py::TestLiveActuatorPhysics::test_throttle_launch_curve_and_floor_physics` (`passed`)

| Metric | Value |
|---|---|
| `throttle_launch_curve` | `{"0.0": {"raw_throttle": 0.0, "executed_throttle": 0.0, "carla_control_throttle": 0.0, "speed_after_1_5s_ms": 0.0, "dist_traveled_m": 0.0}, "0.04": {"raw_throttle": 0.04, "executed_throttle": 0.04, "carla_control_throttle": 0.04, "speed_after_1_5s_ms": 0.0, "dist_traveled_m": 0.0}, "0.1": {"raw_throttle": 0.1, "executed_throttle": 0.13, "carla_control_throttle": 0.13, "speed_after_1_5s_ms": 0.0, "dist_traveled_m": 0.0}, "0.13": {"raw_throttle": 0.13, "executed_throttle": 0.13, "carla_control_throttle": 0.13, "speed_after_1_5s_ms": 0.0, "dist_traveled_m": 0.0}, "0.18": {"raw_throttle": 0.18, "executed_throttle": 0.18, "carla_control_throttle": 0.18, "speed_after_1_5s_ms": 1.12, "dist_traveled_m": 0.058}, "0.25": {"raw_throttle": 0.25, "executed_throttle": 0.25, "carla_control_throttle": 0.25, "speed_after_1_5s_ms": 1.534, "dist_traveled_m": 1.009}, "0.5": {"raw_throttle": 0.5, "executed_throttle": 0.5, "carla_control_throttle": 0.5, "speed_after_1_5s_ms": 3.828, "dist_traveled_m": 2.664}}` |

### `tests/test_live_carla_env.py::TestLiveActuatorPhysics::test_braking_deceleration_curve_from_cruise_speed` (`passed`)

| Metric | Value |
|---|---|
| `braking_deceleration_curve` | `{"0.0": {"raw_brake": 0.0, "executed_brake": 0.0, "carla_control_brake": 0.0, "initial_speed_ms": 6.087, "speed_after_0_25s_ms": 6.207, "final_speed_ms": 4.648, "stopping_time_s": null, "effective_decel_mps2": 1.439}, "0.1": {"raw_brake": 0.1, "executed_brake": 0.1, "carla_control_brake": 0.1, "initial_speed_ms": 6.079, "speed_after_0_25s_ms": 6.097, "final_speed_ms": 4.403, "stopping_time_s": null, "effective_decel_mps2": 1.675}, "0.3": {"raw_brake": 0.3, "executed_brake": 0.3, "carla_control_brake": 0.3, "initial_speed_ms": 6.074, "speed_after_0_25s_ms": 5.986, "final_speed_ms": 0.0, "stopping_time_s": 0.8, "effective_decel_mps2": 7.592}, "0.6": {"raw_brake": 0.6, "executed_brake": 0.6, "carla_control_brake": 0.6, "initial_speed_ms": 6.051, "speed_after_0_25s_ms": 5.903, "final_speed_ms": 0.0, "stopping_time_s": 0.6, "effective_decel_mps2": 10.085}, "1.0": {"raw_brake": 1.0, "executed_brake": 1.0, "carla_control_brake": 1.0, "initial_speed_ms": 6.054, "speed_after_0_25s_ms": 5.84, "final_speed_ms": 0.0, "stopping_time_s": 0.5, "effective_decel_mps2": 12.107}}` |

### `tests/test_live_carla_env.py::TestLiveBEVAndSensorsGroundTruth::test_live_bev_matches_carla_actors_walls_and_lead_gap` (`passed`)

| Metric | Value |
|---|---|
| `live_lead_gap_error_m` | `0.0` |
| `live_npc_at_dx6_dy_neg0_2_cells` | `[[15, 4]]` |

### `tests/test_live_carla_env.py::TestLiveBEVAndSensorsGroundTruth::test_live_sensors_fire_on_deliberate_lane_invasion_and_collision` (`passed`)

| Metric | Value |
|---|---|
| `sensor_test_lane_invasion_step` | `36` |
| `sensor_test_collision_forensics` | `{"verdict": "at_fault_static", "other_type": "static.unknown", "impact_lon_m": 60.42, "impulse_mag": 10060.1, "ego_speed_ms": 5.15, "loc_x": 89.9, "loc_y": 76.2, "loc_z": 0.0, "yaw_deg": 161.1, "lane_offset_m": -0.4, "lane_angle_rad": 0.674, "lateral_side": "left", "road_curvature_deg_10m": 0.0, "step": 69, "is_spawn_artifact": false}` |

### `tests/test_live_carla_env.py::TestLiveResetSpawnAndTeardownStability::test_multi_reset_spawn_stability_and_zero_actor_leak` (`passed`)

| Metric | Value |
|---|---|
| `multi_reset_count` | `12` |
| `multi_reset_min_vehicles` | `31` |
| `multi_reset_max_vehicles` | `31` |
| `multi_reset_sensor_counts` | `[2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2]` |
| `multi_reset_spawn_artifact_crashes` | `0` |

### `tests/test_live_carla_env.py::TestLiveResetSpawnAndTeardownStability::test_env_close_reverts_sync_mode_and_cleans_up_actors_and_sensors` (`failed`)

| Metric | Value |
|---|---|
| `post_close_sync_mode` | `False` |
| `post_close_leaked_vehicles` | `11` |
| `post_close_leaked_sensors` | `2` |

### `tests/test_live_carla_env.py::TestLiveRolloutInfoVsObsRewardAudit::test_scripted_rollout_obs_space_controls_and_info_vs_obs_reward_audit` (`passed`)

| Metric | Value |
|---|---|
| `rollout_steps` | `150` |
| `rollout_terminated` | `False` |
| `rollout_mean_speed_ms` | `4.548` |
| `rollout_lane_invasion_steps` | `0` |
| `info_vs_obs_reward_mae` | `0.0249` |
| `info_vs_obs_reward_max_diff` | `0.6` |
| `info_vs_obs_non_invasion_mae` | `0.0249` |
| `info_vs_obs_proximity_mismatch_steps` | `0` |
| `control_async_race_lag_steps` | `0` |

### `tests/test_live_carla_env.py::TestLiveSeedDeterminism::test_seed_determinism_with_traffic_initial_spawns_and_multistep_tm` (`failed`)

| Metric | Value |
|---|---|
| `tm_spawn_count` | `30` |
| `tm_ticks_run` | `[160, 160]` |
| `tm_init_max_diff_m` | `0.0` |
| `tm_final_max_npc_diff_m` | `35.0439` |
| `tm_final_ego_diff_m` | `0.0005` |
