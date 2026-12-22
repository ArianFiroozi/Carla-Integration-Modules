# AGENTS.md — Working Guide for AI Coding Agents

`Carla-Integration-Modules` trains and evaluates autonomous-driving policies in **CARLA 0.9.15** using **Behavior Cloning (BC) -> online Soft Actor-Critic (SAC)** in 30-vehicle traffic on `CarlaEnv/LoadOpenDrive2/map1.xodr`.

---

## Hard Guardrails (Mandatory)

1. **Ask before editing configs or semantics:** Never change `config/*.py` hyperparameters, reward weights, or observation/action definitions without explicit user approval. Reward changes invalidate `dataset_rl_buffer.npz`; observation/action changes invalidate existing datasets and checkpoints.
2. **One logical change per commit:** Keep each change to one focused fix or one experimental hypothesis. Never bundle unrelated bug fixes, refactors, and hyperparameter tuning together. Auto-commit each scoped fix once verification gates pass unless told otherwise.
3. **Plan before large production edits:** Present a brief written plan and wait for user approval before any **production-code** edit spanning more than **3 files** or **~100 lines** (test additions do not trip this gate).
4. **Protected paths & simulator safety:** Never create, modify, or delete files inside `experiments/` or raw demos in `imitation/data/demos/` unless explicitly asked (only rebuild `imitation/data/processed/` via `scripts/rebuild_buffer.bat` with approval). Never run `git clean -dxf`. Never destroy unrelated/foreign actors on a shared CARLA server.
5. **Strict test integrity & immutable reports:** Never weaken, skip, or delete a failing contract test just to make the test suite pass. Treat `tests/reports/*` as immutable point-in-time snapshots — never overwrite existing baseline files; only save a new `--report-name <new_name>` when asked or after a major milestone.
6. **Single-agent by default:** Work single-agentically — do not spawn subagents unless explicitly asked.
7. **Descriptive naming everywhere:** Never use opaque labels (`Batch 1`, `Phase 2`, `Milestone 1`, `B2`) in commits, code, comments, test names, or docs. Use plain names an outside developer immediately understands.
8. **Keep project memory current:** When fixing a tracked defect or locking in a new design decision, update the 1–2 relevant lines in [docs/DECISIONS.md](docs/DECISIONS.md) in the same commit.

---

## Critical Simulator & Perception Invariants

1. **Perception is NOT RGB:** Both BC and SAC act purely on ground-truth simulator state: a **25×11 ego-centric BEV grid** (`2 m × 2 m` cells, ego at `(12, 5)`, `1=NPC`, `2=wall/off-road`, `3/9=ego`, plus local NPC `vx, vy`) and **8 scalars** (`lane_angle`, `lane_offset`, `ego_vx`, `ego_vy`, `dist_front`, `dist_left`, `dist_right`, `dist_back`). Chase-cam and top-down RGB videos are purely diagnostic — never blame lighting, shadows, or camera angle for a driving failure.
2. **Single reward source of truth:** `utils/reward_compiler.py` defines all reward/penalty terms. Any reward edit requires rebuilding `dataset_rl_buffer.npz` via `scripts/rebuild_buffer.bat` (with approval) before SAC training.
3. **Runtime environment:** Python 3.8 on Windows PowerShell 5.1, CARLA 0.9.15 — invoke `C:\carla\.venv\Scripts\python.exe` and `C:\carla\.venv\Scripts\pytest.exe` directly rather than assuming an activated shell.
4. **Output isolation:** Pass `--out-dir <temp_dir>` for ad-hoc or smoke eval runs so `experiments/` is never polluted; heavy live-CARLA test traces go strictly to gitignored `extra_stats/test_runs/`.

---

## Required Verification Gates & Key Commands

Run the matching gate before claiming a task is done (using `C:\carla\.venv\Scripts\{python,pytest}.exe`):

```powershell
# Offline edits (required for all code/model/data/config changes; no CARLA needed)
C:\carla\.venv\Scripts\pytest.exe -m "not carla" -v

# Live CARLA edits (only when touching CarlaEnv/ AND a CARLA server is already running;
# never auto-launch CARLA — otherwise verify via tests/test_carla_env_and_spawners_offline.py
# and note live verification as pending)
C:\carla\.venv\Scripts\pytest.exe -m carla -v [--carla-host 127.0.0.1 --carla-port 2000 --carla-tm-port 8000]

# Save a NEW lightweight Markdown + JSON snapshot to tests/reports/<new_name>.{md,json}
# (only when asked or after a major milestone; never overwrite an existing baseline)
C:\carla\.venv\Scripts\pytest.exe -m "not carla" --save-report --report-name <new_name> -v

# Preflight gate before a fresh SAC run
C:\carla\.venv\Scripts\python.exe -m rl.sac.preflight [--skip-buffer-check] [--ignore-sync] [--allow-cpu]

# Standalone eval diagnostics & training-curve plotter (headless, no TB server required)
C:\carla\.venv\Scripts\python.exe scripts/diagnose_eval.py [eval_dir]
C:\carla\.venv\Scripts\python.exe scripts/plot_run.py [experiments/rl/sac/<run>]

# SAC / BC evaluations (H.264 HUD+BEV video, .npz telemetry, auto-diagnostics)
C:\carla\.venv\Scripts\python.exe -m rl.sac.evaluate_sac --exp_id <run> --episodes 30 [--watch] [--top-down] [--no-hud] [--out-dir <dir>]
C:\carla\.venv\Scripts\python.exe -m imitation.evaluate_imitation --exp_id <run> --episodes 20 --record [--watch] [--top-down] [--out-dir <dir>]
```

---

## Where to Look Next (Read On Demand)

| Document | Open When |
|---|---|
| [docs/DECISIONS.md](docs/DECISIONS.md) | **Read first** before proposing architectural changes or choosing the next bug fix (locked-in choices, intentionally deferred items, and open bug groups). |
| [docs/WORKFLOWS.md](docs/WORKFLOWS.md) | Running a scoped bug-fix cycle, 3-step eval diagnosis, controlled hyperparameter/experiment change, or live CARLA check. |
| [docs/DIAGNOSTICS.md](docs/DIAGNOSTICS.md) | Inspecting `.npz` telemetry fields, collision forensics verdicts, or HUD overlay legends. |
| [tests/reports/offline_expanded_baseline.md](tests/reports/offline_expanded_baseline.md) | Checking the latest recorded offline snapshot (`live_carla_baseline.md` for live CARLA metrics; check `tests/reports/` for any newer snapshots). |
