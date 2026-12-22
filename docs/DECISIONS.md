# Project Design Decisions & Open Bug Tracker

Living project memory for humans and AI coding agents. Check this file before proposing architectural changes or starting a new fix so settled choices are respected and intentionally deferred items are not touched prematurely.

---

## 1. Locked Design Decisions

- **Real-hardware deployment target (`../pythonDraft`):** Policies are designed to transfer to a real toy car (Raspberry Pi 5, single brushed DC motor with stiction floor and no separate mechanical brake, steering servo, front ToF sensors, and camera). This motivates both the net-longitudinal action space and closest-to-ego BEV occupancy choices below.
- **Unified continuous action processing (`d22429b`):** `utils/action_processing.py` is the single source of truth shared by `CarlaEnv._process_action` and `BCDataset` — net longitudinal `throttle - brake` with the intentional `0.05 < throttle < 0.13 -> 0.13` launch push. Live CARLA 0.9.15 sweeps on flat `map1.xodr` road `308` (`tests/reports/live_carla_baseline.md`) established:
  - From `0.0 m/s` standstill over `1.5 s`, Tesla Model 3 stays at `0.000 m/s` at `throttle = 0.13` and breaks away between `0.13` and `0.18` (`0.18 -> 1.120 m/s`, `0.25 -> 1.534 m/s`, `0.50 -> 3.828 m/s`).
  - From `~6.07 m/s` cruise over `1.0 s`, light brake `0.1` measurably decelerates more than coasting (`4.403` vs `4.648 m/s`), and `0.3 / 0.6 / 1.0` reach full stop in `0.80 s / 0.60 s / 0.50 s`.
- **No legacy 1-step lag shift in `build_dataset.py`:** `ManualController` was fixed (`3766ffd`) to log post-step `ego.get_control()` (matching `AutopilotController`). Never add a 1-step action shift in `build_dataset.py` for older demos — it would double-shift newly collected demos.
- **Clean demo directory & offline RL data dir:** 86 SHA-256-verified duplicate high-speed demos stay removed from `imitation/data/demos/map1_30car` (92 clean demos remain; originals stay archived in `archive/map1_30car_fast`). `offline_rl` `SAVE_DIR` stays `offline_rl/data` (`385da21`).
- **Clear-road spatial distance cap (`bc4a4fd`):** Clear-road distances cap at `12.0` cells via shared `compute_spatial_distances` across `utils/obs_wrapper.py` and `imitation/build_dataset.py`.
- **Network & replay-buffer invariants:** `AWACActor`, `AWACCritic`, and `AWACAgent.critic_target` use `dropout = 0.0` (`029cf53`); `IQLAgent.critic_target` stays frozen in `eval()` (`385da21`); decoupled `BCGaussianContinuousHead` `speed_logstd`/`steer_logstd` weights are zero-initialized to match the shared head (`aaf8cef`); `SACReplayBuffer` emits a loud warning on legacy missing `next_obs_*` fallback (`0875c76`).
- **Live CARLA test safety:** `@pytest.mark.carla` tests enforce serial-only execution (blocking `pytest-xdist`), an exclusive endpoint lockfile, zero pre-existing foreign dynamic actors, actor-ownership cleanup, and exact restoration of original world/Traffic Manager settings.

---

## 2. Intentionally Deferred (Hold Until Right Before Demo Recollection)

Do **not** fix these during offline bug-fix cycles — both shift observation geometry relative to existing demos and should land together right before fresh demo recollection and retraining:

- **Cell-centered symmetric BEV grid (`CarlaEnv/ObservationAdaptors/ObjectSpeeds.py`, `tests/test_bev_geometry.py`):** Standardize ego cell `(12, 5)` to `[-1, +1) m` in `dx` and `dy` (total coverage `[-25, +25) m × [-11, +11) m`, `floor((dx + 25) / 2)` and `floor((dy + 11) / 2)`), keep ego speed clean without overwriting nearby NPCs, and resolve same-cell multi-NPC occupancy with **closest-to-ego wins** (matching real ToF/camera line-of-sight).
- **Road-yaw lane-offset projection (`CarlaEnv/env.py` `ego_in_lane_position_x`):** Currently projects onto `ego_yaw` instead of `waypoint.transform.rotation.yaw` (`road_yaw`).

---

## 3. Open Bug Groups

Run `C:\carla\.venv\Scripts\pytest.exe -m "not carla" -q` for live pass/fail counts. See `git log --oneline` for completed fixes (`a71625c` through `b290134` cleared SAC/AWAC/IQL core, BC policy heads/CLI, `VehicleController`, `LaneAngle`, and `PedstrianSpawner`).

- [ ] **Reward compiler `mode="obs"` parity + buffer rebuild** (`utils/reward_compiler.py`, `tests/test_reward_compiler.py`): reversing/lateral-slip forward progress, backward-velocity rolling penalty, and `float32(0.1)` brake-tap overlap parity (then rebuild `dataset_rl_buffer.npz` via `scripts/rebuild_buffer.bat` with approval).
- [ ] **Observation preprocessing & dataset builder** (`utils/obs_wrapper.py`, `imitation/build_dataset.py`, `tests/test_obs_and_action_parity.py`): `one_hot=False` channel-0 parity, non-mutating `preprocess()`, `map_action_for_env` flags, `SCALING_METHOD="fixed"` non-speed scalars, `ObsHistory` raw ego `9`, `remap_presence_grid` preserving ego `3`, and `build_dataset` `--action-mode discrete` override.
- [ ] **Imitation & DAgger controllers/evaluators** (`offline_rl/controllers/imitation_controller.py`, `imitation/train_interactive_dagger.py`, `utils/eval_recorder.py`, `tests/test_offline_rl_and_dagger.py`, `tests/test_evaluators_and_recorders.py`): Gaussian/custom-arch `config.json` loading (`ImitationController`, `BCAnchorEvaluator`), non-mutating ego IDs, `"dones"` key, and post-intervention crash reset/control timing in `EnsembleDAgger`.
- [ ] **`CarlaEnv` reset, autopilot sync, and observation space** (`CarlaEnv/env.py`, `tests/test_carla_env_and_spawners_offline.py`): wedged-server 3× guard across `reset()` ticks, `options=None` + clearing settling-tick sensor flags, autopilot/DAgger `VehicleController` sync, and `observation_space.contains(obs)` dtypes/bounds.
- [ ] **Online RL recovery transitions, evaluators, and recorder** (`rl/sac/train_sac.py`, `offline_rl/awac/train_awac.py`, `rl/sac/evaluate_sac.py`, `imitation/evaluate_imitation.py`, `imitation/record_demos.py`): skip spliced `tick_failed_recovery` transitions in SAC/AWAC training, survive `tick_failed_recovery` in evaluators, load comparison `norm_stats` in `evaluate_sac --compare_with`, and force `no_rendering=False` + `env.close()` in manual `record_demos`.

---

## Maintenance Rule

Keep this file concise: when an open bug group lands, remove it from Section 3 (relying on `git log` for history) and update only the affected 1–2 lines in the same commit. Never hardcode exact pass/fail counts here.
