# Test Suite Report — `models_and_rl_baseline`

- **Generated:** `2026-12-16 14:04:33` | **Git commit:** `3e41f81` | **Exit status:** `1`
- **Runtime:** Python `3.8.10`, pytest `8.3.5`, NumPy `1.24.4`, PyTorch `2.4.1+cu124` (CUDA=True)
- **Command args:** `tests\test_networks_and_bc.py tests\test_sac_agent.py tests\test_offline_rl_and_dagger.py --save-report --report-name models_and_rl_baseline -v`

## Summary

| Total | Passed | Failed | Errors | Skipped | Duration |
|---:|---:|---:|---:|---:|---:|
| 60 | 48 | 12 | 0 | 0 | 16.96s |

## Per-File Breakdown

| File | Passed | Failed/Err | Skipped |
|---|---:|---:|---:|
| `tests/test_networks_and_bc.py` | 16 | 5 | 0 |
| `tests/test_offline_rl_and_dagger.py` | 12 | 6 | 0 |
| `tests/test_sac_agent.py` | 20 | 1 | 0 |

## Failed / Error Tests (12)

| Test | Outcome | Failure Summary |
|---|---|---|
| `tests/test_networks_and_bc.py::TestFeatureExtractorAndHeads::test_gaussian_head_shared_and_decoupled_init_log_std_to_configured_bias` | `failed` | AssertionError: Decoupled BCGaussianContinuousHead initial log_std is input-dependent (max deviation from bias=-2.0 is 2.484113; speed_logstd/steer_logstd weights not zeroed) |
| `tests/test_networks_and_bc.py::TestGaussianAndDiscreteBCContracts::test_gaussian_bc_pipeline_can_represent_low_throttle_targets` | `failed` | AssertionError: Gaussian BC pipeline failed to represent low-throttle target [0.05, 0.0, -0.8]: MAE=0.3295 (double-squashing traps throttle/brake inside [0.5, 0.8808]) |
| `tests/test_networks_and_bc.py::TestGaussianAndDiscreteBCContracts::test_gaussian_bc_eval_avg_std_respects_configured_std_bounds` | `failed` | AssertionError: Gaussian BC avg_std=1.0513 outside [MIN_STD=0.05, MAX_STD=1.0] (log_std clamped with linear std bounds instead of log bounds) |
| `tests/test_networks_and_bc.py::TestGaussianAndDiscreteBCContracts::test_gaussian_bc_with_weighted_loss_computes_scalar_loss` | `failed` | IndexError: too many indices for tensor of dimension 1 |
| `tests/test_networks_and_bc.py::TestGaussianAndDiscreteBCContracts::test_build_bc_model_discrete_returns_discrete_actor_head` | `failed` | AssertionError: Expected mode='discrete', got mode='continuous' |
| `tests/test_sac_agent.py::TestSACAgentUpdateContracts::test_sac_critic_target_soft_updates_during_warmup` | `failed` | AssertionError: SAC critic_target remained frozen at random initialization throughout critic warmup (early return at sac_agent.py skips soft_update) |
| `tests/test_offline_rl_and_dagger.py::TestAWACAgentContracts::test_awac_critic_target_soft_updates_during_warmup` | `failed` | AssertionError: AWAC critic_target remained frozen at random initialization throughout critic warmup (early return at awac_agent.py skips soft_update) |
| `tests/test_offline_rl_and_dagger.py::TestAWACAgentContracts::test_awac_online_actor_and_critic_have_zero_dropout_in_train_mode` | `failed` | AssertionError: AWACActor exhibits stochastic dropout noise in .train() mode (expected dropout=0.0) |
| `tests/test_offline_rl_and_dagger.py::TestAWACAgentContracts::test_awac_critic_target_is_deterministic_eval_mode` | `failed` | AssertionError: AWACAgent.critic_target is in .train() mode instead of .eval() |
| `tests/test_offline_rl_and_dagger.py::TestIQLAgentAndBufferContracts::test_iql_value_target_computation_is_deterministic` | `failed` | AssertionError: IQL Bellman target next_v is stochastic across RNG seeds (max_diff=0.00402; IQLValueNet runs dropout=0.2 in .train() mode during no_grad target computation) |
| `tests/test_offline_rl_and_dagger.py::TestIQLAgentAndBufferContracts::test_iql_populate_buffer_retains_terminal_crash_and_preserves_timeout_bootstrap` | `failed` | AssertionError: train_iql.populate_buffer dropped terminal crash frame t=T-1 (loaded 11/12 transitions, done_count=0, min_reward=1.00; expected done_count=1, min_reward=-10.0) |
| `tests/test_offline_rl_and_dagger.py::TestIQLDatasetContracts::test_iql_configured_data_dir_actions_match_agent_action_dim` | `failed` | AssertionError: offline_rl_config.SAVE_DIR (C:\carla\Carla-Integration-Modules\imitation\data\demos\map1_30car) stores actions with shape=(2000, 2), dtype=int64 (discrete manual controls) which is incompatible with IQLAgent's continuous ACTION_DIM=3 (float32) and crashes SACCritic on first update |

## Recorded Diagnostic Properties

### `tests/test_sac_agent.py::TestRealBCCheckpointToSACHandoff::test_real_bc_checkpoint_loads_into_sac_with_eval_parity_and_refreshed_anchor` (`passed`)

| Metric | Value |
|---|---|
| `bc_to_sac_eval_max_abs_diff` | `0.0` |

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
