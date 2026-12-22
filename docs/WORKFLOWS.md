# Standard Engineering & Research Workflows

Open this file on demand when executing one of the four recurring workflows below. Always honor the guardrails in [AGENTS.md](../AGENTS.md).

---

## 1. Scoped Bug-Fix Cycle

Use when fixing any failing contract test or isolated bug:

1. **Check prior context:** Read [docs/DECISIONS.md](DECISIONS.md) so you do not undo a locked-in choice, touch an intentionally deferred item, or duplicate completed work.
2. **Inspect the contract first:** Read the exact failing test and the target production function(s). Never weaken a test assertion to make it pass.
3. **Respect scope & planning gate:** Fix **one** cohesive defect group at a time. If the **production-code** edit will span `> 3` files or `~100` lines (or touches `config/*.py`), present a brief written plan and wait for user approval before editing (test additions do not trip this gate).
4. **Implement minimally:** Keep diffs tightly scoped with zero unrelated refactors or hyperparameter tweaks.
5. **Verify against gates:**
   - Run targeted tests first (`C:\carla\.venv\Scripts\pytest.exe tests/<module>.py -v`).
   - Run the full offline regression suite (`C:\carla\.venv\Scripts\pytest.exe -m "not carla" -q`) and confirm zero regressions.
   - If `CarlaEnv/` changed and a CARLA server is already running, run `C:\carla\.venv\Scripts\pytest.exe -m carla -v` and confirm post-run server hygiene; never auto-launch CARLA — otherwise verify via `tests/test_carla_env_and_spawners_offline.py` and note live verification as pending.
   - Check `git status --short` and `git diff --stat` to confirm zero unintended files, zero overwrites of existing snapshots in `tests/reports/`, and zero unapproved writes inside `experiments/` or `imitation/data/`.
6. **Update memory & commit:** Update the affected 1–2 lines in [docs/DECISIONS.md](DECISIONS.md) and auto-commit with a plain, descriptive message (no `Batch 1`, `Phase 1`, or `B2` labels) once verification gates pass, unless told otherwise.

---

## 2. 3-Step Eval Diagnosis Protocol (Progressive Disclosure)

Never start by opening 30 raw full-length videos. Every SAC and BC evaluation auto-generates `<eval_dir>/diagnostics/` (or run `C:\carla\.venv\Scripts\python.exe scripts/diagnose_eval.py <eval_dir>` if missing):

1. **Read the brief first:** Open `<eval_dir>/diagnostics/report.md` (and `manifest.json` for programmatic queries).
   - Separate **Policy Failures** from **Spawn Artifacts** (early low-speed crashes at `step <= 15`).
   - Review **Strong Points**, **Failure Clusters** (`high_speed_static`, `low_speed_static`, `vehicle_front`, `off_map_fall`), **Spatial Hotspots**, and **Low-Return Survivors**.
2. **Inspect compact visuals:**
   - Open `diagnostics/map_heatmap.png` for road geometry, trajectories, and repeating crash hotspots.
   - Open representative X-Ray Crash Cards in `diagnostics/cards/ep_XXX_crash.jpg` (8-frame countdown storyboard + synchronized 10 s speed / throttle-brake-steer / BC-steer / lane / Twin-Q strip chart).
   - Check `diagnostics/crash_reel.mp4` and `diagnostics/baseline_reel.mp4` (~2–5 MB each) only when motion timing or oscillation matters.
3. **Verify quantitatively before proposing fixes:** Load `<eval_dir>/telemetry/episode_XXX.npz` in Python to confirm hypotheses (reward-term sums, pre-crash braking, Twin-Q uncertainty `|Q1 - Q2|`, or SAC-vs-BC divergence `bc_l2_diff`) before proposing any code, reward, or hyperparameter change. See [docs/DIAGNOSTICS.md](DIAGNOSTICS.md) for the complete `.npz` schema. Save any written diagnosis reports under `docs/diagnoses/`.

---

## 3. Controlled Experiment & Hyperparameter Iteration

Use whenever tuning rewards, network settings, or RL training schedules:

1. **State the hypothesis first:** Before editing any `config/*.py` value, write down (a) the exact observed failure mode backed by telemetry, (b) the 1–2 parameters proposed to change, and (c) the metric expected to improve — then wait for user approval.
2. **Rebuild offline rewards when required (with approval):** If any reward weight or formula in `config/general_config.py` or `utils/reward_compiler.py` changed, rebuild `dataset_rl_buffer.npz` via `scripts/rebuild_buffer.bat` after user approval so preloaded transitions carry matching rewards.
3. **Run preflight before launching training:** Execute `C:\carla\.venv\Scripts\python.exe -m rl.sac.preflight` (and `pytest -m "not carla"` if code changed) to verify dependencies, BC normalization stats, buffer freshness, and idle CARLA state before spending GPU hours.
4. **Evaluate & diagnose reproducibly:** After training, run `evaluate_sac.py` / `evaluate_imitation.py` with fixed seeds and inspect results via the 3-step Eval Diagnosis Protocol above.

---

## 4. Live CARLA Verification Safety

Use whenever running `@pytest.mark.carla` or live evaluation smoke tests:

1. **Never disturb active runs or auto-launch CARLA:** Confirm an existing CARLA server is idle (`synchronous_mode=False`, `0` foreign dynamic actors). Never kill or wipe actors owned by another simulation or training process.
2. **Serial-only execution:** Always run live CARLA tests serially (`C:\carla\.venv\Scripts\pytest.exe -m carla -v`, never `pytest-xdist`). Use `--carla-host`, `--carla-port`, and `--carla-tm-port` when targeting a non-default server.
3. **Isolate all outputs:** Always pass `--out-dir <temp_or_scratch_dir>` for ad-hoc live evaluations; automated live test traces belong strictly in gitignored `extra_stats/test_runs/`.
4. **Verify clean teardown:** After live runs finish, verify the server returned to `synchronous_mode=False` with `0` residual vehicles, walkers, or sensors.
