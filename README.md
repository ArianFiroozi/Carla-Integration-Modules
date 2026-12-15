# Carla-Integration-Modules

Autonomous-driving research framework on **CARLA 0.9.15** and **PyTorch**. A driving policy is
first learned from human demonstrations with **Behavior Cloning (BC)** and then fine-tuned with
online **Soft Actor-Critic (SAC)** in dense traffic (30 NPC vehicles on a custom OpenDRIVE map).
DAgger and offline RL (AWAC, IQL) were explored as secondary directions.

- **How the project got here** — the development history, debugging case studies, results and
  open problems — is in **[docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md)**.
- **Per-run notes** are in [experiments/README.md](experiments/README.md) and
  [experiments_archive/README.md](experiments_archive/README.md).

> **Scope.** Observations are built from ground-truth simulator state (actor positions/velocities
> and map queries), not from cameras. Results describe planning/control under ideal perception.

---

## How it works

```
human demos ──► build_dataset ──► dataset_bc_continuous.npz ──► train_bc ──► BC policy
                     │                                                         │ warm start
                     └──► dataset_rl_buffer.npz (demos relabeled with reward) ─┴─► train_sac ──► SAC policy
```

| Path | Responsibility |
|---|---|
| [CarlaEnv/](CarlaEnv/) | Gymnasium env (`env.py`): synchronous CARLA client, map loading, spawning, a 25×11 bird's-eye grid plus 8 scalars, action execution, collision/lane sensors and collision forensics |
| [utils/](utils/) | Observation normalization (`obs_wrapper.py`), the single reward definition (`reward_compiler.py`), replay buffer, seeding, experiment naming |
| [networks/](networks/) | Shared CNN+MLP feature extractor and actor/critic heads — shared by BC and SAC, which is what makes the BC→SAC weight transfer work |
| [agents/](agents/) | `ImitationPolicy` (BC), `SACAgent`, `AWACAgent` |
| [imitation/](imitation/) | Demo recording, dataset building, BC training/evaluation, interactive DAgger ([DAGGER_LOOP.md](imitation/DAGGER_LOOP.md)) |
| [rl/](rl/) | SAC training, evaluation (with paired statistical tests), preflight checks, reward verifier |
| [offline_rl/](offline_rl/) | Experimental AWAC/IQL |
| [config/](config/) | All hyperparameters. `general_config.py` holds shared settings and every reward weight; the others add algorithm-specific values |
| [scripts/](scripts/) | Windows run scripts and `plot_run.py` |
| [experiments/](experiments/), [experiments_archive/](experiments_archive/) | Run configs, evaluation JSONs, plots and notes (weights are not committed) |
| [archive/](archive/) | Legacy prototype code, kept for reference only |

---

## Setup

1. **CARLA 0.9.15** must be running on port 2000 before any script that touches the environment.
   For training (headless):
   ```bash
   CarlaUE4.exe -RenderOffScreen -quality-level=Low -NoSound -carla-rpc-port=2000
   ```
   For DAgger or manual recording, run it **windowed** (drop `-RenderOffScreen`). Start only one
   instance; a second one fails with "out of video memory". After force-killing a training run,
   restart CARLA — a server left in synchronous mode hangs.
2. **Python dependencies:** `pip install -r requirements.txt` (a CUDA build of PyTorch is required
   for SAC training).
3. **BC checkpoint.** Model weights are gitignored. SAC starts from
   `experiments/bc/2026_05_03_21_45_02_bc_continuous_Mani/models/best_model.pt`
   (`BC_CHECKPOINT_PATH` in `config/sac_config.py`, `offline_rl_config.py`, `awac_config.py`), which
   must be copied in from a machine that has it — or train your own BC and point the three configs
   at it.

**Windows lab notes**

- **Administrator terminals.** DAgger and manual recording need them (the `keyboard` library
  requires it).
- **Remote Desktop and the GPU.** Over Remote Desktop, the session may not see the GPU: PyTorch
  reports no CUDA device and CARLA fails with "out of video memory". Enable *Use hardware graphics
  adapters for all Remote Desktop Services sessions* (gpedit:
  `Computer Configuration → Administrative Templates → Windows Components → Remote Desktop Services
  → Remote Desktop Session Host → Remote Session Environment`), run `gpupdate /force`, reboot, and
  reconnect.
- **Wi-Fi port problems.** If ports are unavailable because of the Wi-Fi adapter, see
  `archive/loopback/run_loopback.py`.
- **Never run `git clean -dxf` in a working copy.** It permanently deletes untracked weights,
  datasets and run folders.

---

## Main workflow (run from the repository root)

### 1. Record demonstrations
```bash
python -m imitation.record_demos --mode manual --action-mode continuous
python -m imitation.inspect_demo --visualize
```

### 2. Build datasets
```bash
python -m imitation.build_dataset --action-mode continuous
```
This writes `imitation/data/processed/dataset_bc_continuous.npz` (with normalization statistics)
and `dataset_rl_buffer.npz` (demos relabeled with the current reward).

**Re-run this after any change to the reward weights** — otherwise SAC preloads demos scored with
the old reward. On Windows: `scripts\rebuild_buffer.bat` (backs up the old files first). Do not pass
`--out-path`; it is currently broken.

### 3. Train and evaluate BC
```bash
python -m imitation.train_bc --mode continuous
python -m imitation.evaluate_imitation --model_path experiments/bc/<run>/models/best_model.pt
```

### 4. (Optional) DAgger
```bash
python -m imitation.train_interactive_dagger
python -m imitation.build_dataset --extra-dirs imitation/data/interventions_raw --upweight 3
```
Then retrain BC. The full loop is in [imitation/DAGGER_LOOP.md](imitation/DAGGER_LOOP.md).

### 5. Train SAC
```bash
python -m rl.sac.preflight          # checks GPU, BC checkpoint + norm stats, buffer freshness, CARLA state
python -m rl.sac.train_sac --vehicles 30 --seed 42
```
On Windows, `scripts\start_sac_forensics_run.bat [SEED]` runs the preflight and then training.

- **Resume** with `--resume-dir <run dir>`.
- **Branch** a new run from a saved state with `--branch-from <state.pkl>`.
- **Preflight flags:** `--wait-carla N`, `--skip-buffer-check`, `--ignore-sync`, `--allow-cpu`.

### 6. Evaluate and compare
```bash
python -m rl.sac.evaluate_sac --exp_id <run dir name> --episodes 30
python -m rl.sac.evaluate_sac --exp_id <run dir name> --episodes 5 --watch --top-down
python -m rl.sac.evaluate_sac --model_path <A.pt> --compare_with <B.pt> --episodes 30   # paired Wilcoxon
python -m imitation.evaluate_imitation --exp_id <run dir name> --episodes 20 --record
```
Both SAC and BC evaluators record H.264 HUD + 25×11 BEV videos (`--no-hud` for raw, `--top-down` for an optional bird's-eye RGB inset), save per-step telemetry (`telemetry/episode_XXX.npz`) with upgraded collision forensics, and auto-generate an agent-friendly `diagnostics/` pack (`--no-diagnose` to skip; `--out-dir` to isolate ad-hoc/test runs). `--watch` opens CARLA rendering alongside a live HUD/BEV dashboard.

### 7. Diagnostics
```bash
python scripts/diagnose_eval.py [eval_dir_or_exp_dir]   # report.md, map_heatmap.png, X-Ray cards, compact reels
python -m rl.reward_verifier --total-steps 2000         # live magnitude of each reward term
python scripts/plot_run.py [experiments/rl/sac/<run>]
```
See **[docs/DIAGNOSTICS.md](docs/DIAGNOSTICS.md)** for the telemetry schema and HUD legend, and **[AGENTS.md](AGENTS.md)** for the AI-agent inspection protocol. TensorBoard logs are in each run's `tb/` folder.

---

## Status

| Component | Status |
|---|---|
| Continuous BC, BC→SAC, evaluation with paired tests, preflight, forensics | Working |
| Interactive DAgger | Working; one round was run and did not beat the base BC |
| AWAC / IQL | Experimental — AWAC runs degraded; IQL has no saved models and its dataset was lost |
| Discrete BC (`--mode discrete`) | Broken |
| `build_dataset --out-path` | Broken — omit the flag |
| Gaussian BC head (`IS_GAUSSIAN`) | Known bug; keep `False` |
| Traffic-sign observation | Stub (zeros) |

**Best committed result:** SAC `2026-07-07_02-54-05_Mehdi` — 13/30 episodes reached the 2000-step
cap in 30-car traffic (return 1467 ± 930). The most recent run, Iteration 1
(`2026-11-05_08-39-08_Mani`), reached 9/30, and off-road impacts remain the main failure mode. See
the [report](docs/TECHNICAL_REPORT.md) §6.

**Changing hyperparameters.** Configs are plain module-level constants in `config/`; command-line
flags override them where available. Each run saves its full config to `config.json` in its
experiment folder. After retraining BC, update `BC_CHECKPOINT_PATH` in `sac_config.py`,
`offline_rl_config.py` and `awac_config.py`.
