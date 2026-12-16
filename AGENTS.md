# AGENTS.md — Working Guide for AI Coding & Vision Agents

This repository (`Carla-Integration-Modules`) trains and evaluates autonomous-driving policies in **CARLA 0.9.15** using **Behavior Cloning (BC) → online Soft Actor-Critic (SAC)** in 30-vehicle traffic on `CarlaEnv/LoadOpenDrive2/map1.xodr`.

## Critical Invariants (Read Before Diagnosing or Editing)

1. **Perception is NOT RGB:** Both BC and SAC act purely on ground-truth simulator state: a **25×11 ego-centric BEV grid** (`2 m × 2 m` cells, ego at `(12, 5)`, `1=NPC`, `2=wall/off-road`, `3/9=ego`, plus local NPC `vx, vy`) and **8 scalars** (`lane_angle`, `lane_offset`, `ego_vx`, `ego_vy`, `dist_front`, `dist_left`, `dist_right`, `dist_back`). Chase-cam and top-down RGB videos are purely diagnostic — never blame lighting, shadows, or camera angle for a driving failure.
2. **Single reward source of truth:** `utils/reward_compiler.py` defines all reward/penalty terms. Any reward change requires rebuilding `dataset_rl_buffer.npz` before SAC training.
3. **Environment quirks:** Python virtual env is `C:\carla\.venv` (Python 3.8 on Windows). Never run `git clean -dxf` (deletes untracked checkpoints, datasets, and run folders).
4. **Keep test runs isolated:** When running evaluation smoke tests against a live CARLA server, always pass `--out-dir <temp_or_scratch_dir>` so `experiments/` is never polluted.

---

## 3-Step Eval Diagnosis Protocol (Progressive Disclosure)

Never start by inspecting 30 raw full-length videos. Every SAC and BC evaluation auto-generates `<eval_dir>/diagnostics/` (or run `python scripts/diagnose_eval.py <eval_dir>` if missing):

1. **Read the brief first:** Open `<eval_dir>/diagnostics/report.md` (and `manifest.json` if querying programmatically).
   - Check **Policy Failures vs. Spawn Artifacts** (early low-speed crashes at step ≤ 15 are separated from policy errors).
   - Check **Strong Points**, **Failure Clusters** (`high_speed_static`, `low_speed_static`, `vehicle_front`, `off_map_fall`), **Spatial Hotspots**, and **Low-Return Survivors**.
2. **Inspect compact visuals:**
   - Open `diagnostics/map_heatmap.png` to see road geometry, trajectories, and repeating crash hotspots.
   - Open representative X-Ray Crash Cards in `diagnostics/cards/ep_XXX_crash.jpg` (top: 8-frame countdown storyboard with HUD + 25×11 BEV PiP; bottom: synchronized 10 s speed / throttle-brake-steer / BC-steer / lane / Twin-Q strip chart).
   - If motion timing or steering oscillation matters, inspect `diagnostics/crash_reel.mp4` and `diagnostics/baseline_reel.mp4` (~2–5 MB each).
3. **Verify quantitatively before proposing fixes:** Load `<eval_dir>/telemetry/episode_XXX.npz` in Python to confirm hypotheses (reward-term sums, pre-crash braking, Twin-Q uncertainty `|Q1 - Q2|`, or SAC-vs-BC divergence `bc_l2_diff`) before editing reward weights, observations, or hyperparameters.

---

## Key Commands

```powershell
# Standalone diagnostics on any new or legacy eval run
python scripts/diagnose_eval.py [eval_dir]

# SAC evaluation (H.264 HUD+BEV video, .npz telemetry, auto-diagnostics)
python -m rl.sac.evaluate_sac --exp_id <run> --episodes 30 [--watch] [--top-down] [--no-hud] [--out-dir <dir>]

# BC evaluation (shared telemetry, forensics, HUD, auto-diagnostics)
python -m imitation.evaluate_imitation --exp_id <run> --episodes 20 --record [--watch] [--top-down] [--out-dir <dir>]

# Training curves plot (headless, no TB server required)
python scripts/plot_run.py [experiments/rl/sac/<run>]

# Full offline test suite (no CARLA needed; never writes to experiments/)
pytest -m "not carla" -v

# Live CARLA verification suite (serial-only; requires idle headless CARLA server)
pytest -m carla -v [--carla-host 127.0.0.1 --carla-port 2000 --carla-tm-port 8000]

# Save lightweight Markdown + JSON test reports to tests/reports/<name>.{md,json}
pytest -m "not carla" --save-report --report-name offline_full_baseline -v
```

### Automated Test Suite Conventions
- **Offline vs. Live separation:** All live simulator tests carry `@pytest.mark.carla` (auto-skipped if CARLA is unreachable, safe-fail if another simulation is active or `pytest-xdist` parallel workers are used, and wrapped in actor-ownership cleanup that restores original world/TM settings).
- **Strict-contract baselines:** Tracked reports under `tests/reports/` document confirmed pre-existing defects as failing contract tests; heavy live-CARLA traces go strictly to gitignored `extra_stats/test_runs/`.

See [docs/DIAGNOSTICS.md](docs/DIAGNOSTICS.md) for the complete `.npz` telemetry schema and HUD legend.
