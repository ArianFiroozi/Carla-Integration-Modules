# Test Suite Report — `preflight_checkpointing_cli_baseline`

- **Generated:** `2026-12-16 16:34:39` | **Git commit:** `b2acaca` | **Exit status:** `1`
- **Runtime:** Python `3.8.10`, pytest `8.3.5`, NumPy `1.24.4`, PyTorch `2.4.1+cu124` (CUDA=True)
- **Command args:** `tests/test_checkpointing_and_training_loops.py tests/test_preflight_utils_and_cli.py --save-report --report-name preflight_checkpointing_cli_baseline -v`

## Summary

| Total | Passed | Failed | Errors | Skipped | Duration |
|---:|---:|---:|---:|---:|---:|
| 49 | 43 | 6 | 0 | 0 | 54.18s |

## Per-File Breakdown

| File | Passed | Failed/Err | Skipped |
|---|---:|---:|---:|
| `tests/test_checkpointing_and_training_loops.py` | 12 | 6 | 0 |
| `tests/test_preflight_utils_and_cli.py` | 31 | 0 | 0 |

## Failed / Error Tests (6)

| Test | Outcome | Failure Summary |
|---|---|---|
| `tests/test_checkpointing_and_training_loops.py::TestSACCheckpointingAndCleanup::test_cleanup_old_checkpoints_preserves_last_complete_pair_after_failed_state_save` | `failed` | AssertionError: cleanup_old_checkpoints(keep=1) pruned .pt and .pkl independently and deleted checkpoint_step_5000.pt, leaving zero resumable complete checkpoint pairs on disk |
| `tests/test_checkpointing_and_training_loops.py::TestSACTrainingLoopAndResumeContracts::test_sac_mid_episode_eval_does_not_corrupt_next_training_transition` | `failed` | AssertionError: Mid-episode eval corrupted replay transition across episodes: per-step \|vx_s - vx_s'\| = [0.0, 0.0, 0.0, 4.0, 0.0] (train_sac.py runs evaluate() on the shared env without resetting outer obs/episode state) |
| `tests/test_checkpointing_and_training_loops.py::TestAWACCheckpointingAndTrainingLoopContracts::test_awac_load_full_checkpoint_falls_back_past_corrupt_and_unpaired_latest` | `failed` | _pickle.UnpicklingError: pickle data was truncated |
| `tests/test_checkpointing_and_training_loops.py::TestAWACCheckpointingAndTrainingLoopContracts::test_awac_resume_dir_without_resume_flag_resumes_existing_dir` | `failed` | AssertionError: train_awac ignored --resume-dir without --resume and created a new directory: [WindowsPath('C:/Users/manih/AppData/Local/Temp/pytest-of-manih/pytest-12/test_awac_resume_dir_without_r0/awac_runs/2026-01-04_00-00-00_awac_Existing'), WindowsPath('C:/Users/manih/AppData/Local/Temp/pytest-of-manih/pytest-12/test_awac_resume_dir_without_r0/awac_runs/2026-12-16_16-33-48_awac_Mani')] |
| `tests/test_checkpointing_and_training_loops.py::TestAWACCheckpointingAndTrainingLoopContracts::test_awac_resume_restores_rng_state` | `failed` | AssertionError: train_awac resume did not restore Python RNG state (0.12049047611259744 != 0.41661987254534116) |
| `tests/test_checkpointing_and_training_loops.py::TestAWACCheckpointingAndTrainingLoopContracts::test_awac_online_loop_does_not_mark_timeout_truncation_as_terminal_done` | `failed` | AssertionError: train_awac stored done=1.0 on max-steps timeout truncation (got [0.0, 0.0, 1.0, 0.0, 1.0]); train_awac.py:355 sets `done = terminated or truncated` instead of `done = terminated` |
