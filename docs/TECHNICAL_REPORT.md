# Carla-Integration-Modules — Technical and Development Report

This report documents what was built in this repository, what was tried, what went wrong, how the
problems were investigated, and where the project stands. The [README](../README.md) explains how
to use the code; this document explains how it got to its current form and why.

**Snapshot:** `main` at `fdc1cc7` (2026-11-14), 168 commits from 2024-12-12 onward, plus the remote
branch `origin/lab-backup-1024` (`a99a2cb`), which preserves the lab machine's uncommitted state of
24 Oct 2026.

---

## How to read this report

The evidence comes from five sources. They are not equally reliable, so the text marks which
one supports each claim.

| Source | What it contains | Reliability |
|---|---|---|
| **Git history** (commit diffs, not only messages) | Code and config changes, with dates and authors | High — but commit messages are often terse ("cleanup", "update") and some large commits bundle many unrelated changes |
| **Config comments** (`config/*.py`, and the richer versions on `origin/lab-backup-1024`) | The team's own explanations of *why* a value changed, often citing the run that motivated it | High for intent; the runs they cite are sometimes not committed |
| **Committed evaluation JSONs** (`experiments/**/eval/*/eval_summary.json`, `episode_*.json`, `comparison_summary.json`) | Post-hoc evaluation results | High — every number in the result tables below was re-read from these files |
| **Mani's written experiment notes** (`experiments_archive/*/report.md`) | First-hand, run-by-run observations, including what the car looked like when driving | Medium-high; qualitative, written during the work |
| **TensorBoard values quoted in the previous version of this report** | Training curves (Q-values, alpha, periodic eval) | Medium — `*.tfevents.*` files are gitignored, so these numbers could not be re-verified here; they are marked "(TB, unverified)" |

Conventions: "30 cars" means 30 NPC vehicles under the CARLA Traffic Manager on the custom map
`map1.xodr`; episodes are capped at 2000 steps (100 s at `dt = 0.05`). An episode that reaches the
cap is "truncated" (survived); one that ends early is "terminated" (collision or fall-off).

---

## 1. Objective and direction

The project trains a driving policy for dense traffic in CARLA 0.9.15. The central approach,
consistent throughout the history, is:

> **Behavior Cloning (BC) on human demonstrations → fine-tuning with online Soft Actor-Critic (SAC).**

BC gives a policy that can already drive; SAC is meant to improve on it through interaction
(overtaking, recovery, safety) instead of learning from scratch. Two secondary directions were
explored and are documented as such:

- **DAgger** — collecting human corrections at states where the BC policy is uncertain, to
  strengthen the BC foundation before SAC.
- **Offline RL (AWAC, IQL)** — learning from the demonstration dataset without (or before)
  online interaction. These runs did not produce a policy that beat the BC→SAC path.

A note on scope that matters for any publication: the policy's observations are built from
**ground-truth simulator state** (`world.get_actors()` and map queries in
`CarlaEnv/ObservationAdaptors/`), not from camera images. The environment attaches no cameras. The
results therefore characterize planning/control under ideal perception; the RGB→BEV perception
stack is developed separately by another team (see §9).

---

## 2. Architecture

```mermaid
flowchart TD
    CARLA["CARLA 0.9.15 server<br/>map1.xodr, 30 NPC vehicles, sync mode dt=0.05"] --> ENV["CarlaEnv (CarlaEnv/env.py)"]
    ENV --> AD["ObservationAdaptors<br/>25x11 BEV grid + lane angle + distance scalars"]
    ENV --> VC["VehicleController<br/>action execution, collision/lane sensors, forensics"]
    ENV --> WRAP["CarlaObsWrapper (utils/obs_wrapper.py)<br/>z-score normalization"]
    VC --> REW["compile_reward (utils/reward_compiler.py)"]

    DEMO["record_demos (manual/autopilot)"] --> BUILD["build_dataset"]
    BUILD --> BCDS["dataset_bc_continuous.npz + norm stats"]
    BUILD --> RLDS["dataset_rl_buffer.npz<br/>(demos relabeled with compile_reward)"]
    REW -. relabels .-> RLDS

    BCDS --> BC["train_bc -> ImitationPolicy"]
    BC --> SAC["train_sac -> SACAgent<br/>actor warm-started from BC"]
    RLDS --> SAC
    BC -. frozen copy = BC anchor .-> SAC
    BC --> DAG["train_interactive_dagger<br/>5-model ensemble, human takeover"]
    DAG --> BUILD
    RLDS --> OFF["AWAC / IQL (experimental)"]
```

### 2.1 Environment and observations

`CarlaEnv` is a Gymnasium environment around a synchronous CARLA client. Each step produces:

- **A bird's-eye grid**, 25×11 cells, heading-aligned around the ego vehicle, with a presence
  channel and the x/y speeds of occupying objects. Since April 2026 presence is **one-hot
  encoded** into separate wall/car/ego channels (`USE_ONE_HOT_GRID`), giving 5 grid channels.
- **Eight scalars:** lane angle, lane-relative position, ego speed (x, y), and distances to the
  nearest object front / left / right / back (the "spatial features" added in April 2026).

Only two sensors are attached: collision and lane invasion. That is why training can run with
CARLA's `no_rendering_mode`.

### 2.2 Shared networks and the BC→SAC handoff

`networks/` provides a `FeatureExtractor` (CNN with channels `[16, 32, 64]` over the grid plus a
2-layer MLP over the scalars, fused to a 128-d latent) and the actor/critic heads. BC, SAC and AWAC
all use it, which is what lets the SAC actor be initialized directly from BC weights
(`load_actor_from_bc`, commit `1d92710`).

Normalization statistics are computed once by `build_dataset` and stored in the BC experiment's
`config.json`. Every downstream consumer loads them from there, so **a policy is only valid with
the statistics of the BC checkpoint it descends from**.

### 2.3 SAC formulation as it stands

The actor loss is the SAC objective normalized by the batch Q magnitude, plus a decaying-but-floored
penalty towards a frozen copy of the BC policy:

```
L_actor = (alpha*log pi(a|s) - min Q(s,a)) / max(mean|Q|, 1)  +  beta_t * || mu_theta(s) - mu_BC(s) ||^2
beta_t  = max(BC_PENALTY_FLOOR, BC_PENALTY_INIT * (1 - t / BC_PENALTY_STEPS))    # 30 -> 5 over 500k
```

Stabilizers, each added in response to a specific failure (§4): 100k critic-only warm-up steps,
actor/alpha updated once per 10 critic updates, Huber critic loss, entropy temperature capped at
`ALPHA_MAX`, policy log-std bounded to `[-2.5, -1.0]`, expert demonstrations preloaded in the
replay buffer.

### 2.4 Reward

`utils/reward_compiler.py::compile_reward` is the single reward definition. It runs on live env
info during SAC (`mode="info"`) and on recorded observations when relabeling demonstrations
(`mode="obs"`). Terms at HEAD (`config/general_config.py`):

| Term | Value | Notes |
|---|---|---|
| Progress | `1.0 * clip(1 - abs(v_fwd - 6)/6, 0, 1)` | **Peaked** at 6 m/s since `91194ed`; previously saturating |
| Lane centering | `0.4 * exp(-0.5 d)` | was 0.3 before Iteration 1 |
| Heading alignment | `0.2 * cos(heading error)` | |
| Steering / throttle change | `-0.4 abs(dsteer)`, `-0.15 abs(dthrottle)` | anti-weave smoothing |
| Pedal overlap, reversing, stalling (<1 m/s) | `-0.5`, `-0.5`, `-0.6` | stalling was -0.5 before Iteration 1 |
| Lane invasion (per marking crossed) | `-0.5` | was 0.0 before Iteration 1 |
| Headway to lead vehicle (<12 m) | up to `-0.8`, linear ramp | present in most runs since 07-07, but 0.0 in the 07-17 run |
| Collision (terminal) | `-10` | |

### 2.5 Evaluation and diagnostics

- `rl/sac/evaluate_sac.py` evaluates a checkpoint over a deterministic set of episode seeds; with
  `--compare_with` it runs a paired Wilcoxon test against a second checkpoint (`9bfbe48`).
- **Collision forensics** (`808c329`, `CarlaEnv/VehicleControl/VehicleController.py`): every
  terminal collision is classified as `at_fault_static` (non-vehicle: wall, pole, off-road object),
  `at_fault_front`, `side_contact`, `npc_rear_end` or `unknown`, and the verdict is written into the
  episode JSON. This is what made failure modes countable instead of anecdotal.
- `rl/reward_verifier.py` (`199a6d0`) prints each reward term's live magnitude while a policy
  drives.
- `rl/sac/preflight.py` and `scripts/start_sac_forensics_run.bat` (`808c329`, `21252a6`) refuse to
  start a long run when the GPU is not visible, the BC checkpoint or norm stats are missing, the
  replay buffer is older than the reward config, or the CARLA server is already in synchronous mode
  (wedged by a killed run, or in use).

---

## 3. Development timeline

| Phase | Dates | Main contributors | What happened |
|---|---|---|---|
| 0. Prototype | Dec 2024 – Mar 2025 | Arian, Mohammadreza, Sohrab | Environment modules (map loader, spawners, observation matrices, rewards), a Gym wrapper, Stable-Baselines3 PPO/SAC experiments, a keyboard manual controller. Mostly dormant from Mar 2025 to Feb 2026. |
| 1. Imitation foundation | Feb – Apr 2026 | Mani, Mehdi | Correct terminated/truncated handling, demo recording, dataset builder, repo restructure (`73668ea`), continuous BC, ~22 documented BC experiments. |
| 2. BC→SAC, first attempts | May 2026 | Mani, Mehdi | SAC implemented and warm-started from BC. Repeated "actor collapse" the moment the actor started learning. ~17 documented SAC experiments. |
| 3. Reward unification and offline RL | mid-May – Jun 2026 | Mani, Mehdi | IQL/AWAC, reward relabeling, Huber critic loss, replay mixing, run branching. AWAC runs degraded. |
| 4. Stabilization | late Jun – mid-Jul 2026 | Arian, Mani, Mehdi | DAgger infrastructure; seeding; a cluster of critical bug fixes (`3803ca1`, `91194ed`); the first runs that trained stably in 30-car traffic. |
| 5. Forensics, iteration and cleanup | Oct – Nov 2026 | Mehdi, Mani | Repo cleanup, collision forensics, Iteration 1 reward change, run tooling, lab-machine sync problems, the Nov 5 1M-step run, refactor and documentation. |

---

## 4. The development story

### Phase 0 — prototype (Dec 2024 – Mar 2025)

The first commits (`e7c1184` onward) build the environment modules that still exist under
`CarlaEnv/`: OpenDRIVE map loading (maps are drawn in SUMO netedit and converted with
`netconvert`), vehicle/pedestrian spawners, the speed and presence observation matrices, the lane
angle, and a configurable reward. A Gym wrapper and SB3 PPO/SAC scripts followed in Jan 2025, then
synchronous world ticking (`3bdbec8`), a loopback network adapter workaround for the lab's Wi-Fi
issue, and a keyboard manual controller (Mohammadreza, Feb 2025). The SB3 code now lives in
`archive/`. There is no recorded evidence of a working driving policy from this phase.

### Phase 1 — building the imitation foundation (Feb – Apr 2026)

Work restarted in Feb 2026. Early fixes that shaped everything after:

- separating **terminated** (crash) from **truncated** (timeout) episodes (`bd42cc6`), which every
  later evaluation depends on;
- recording integrated into the manual controller, a dataset builder (`ef10d54`), and a full repo
  restructure into today's layout (`73668ea`);
- idle-frame removal, continuous control (`14afa27`, `285ecce`), feature scaling and data
  normalization from dataset statistics (`f954b4b`, `0e7adfc`).

Mani's BC notes (`experiments_archive/bc/report.md`) document 22 experiments. The findings that
carried forward:

1. **One-hot presence grid** was the first big win — the first run with it "did surprisingly
   well" (avg length ~528 in an empty map).
2. **Z-score normalization** made driving markedly more stable (to ~1k length), and generalized
   better than min-max when moving to traffic data.
3. **Traffic is a different problem.** Every model that did well without cars dropped sharply
   with 30 cars (typically 300–800 length), often with a left-turn bias traced to how the human
   demonstrations overtook (always on the left, accelerating).
4. **More data was not automatically better**: adding a 60k-frame batch first hurt, then helped
   once the four spatial-distance scalars were added (`0dae433`). The "baseline" BC came from that
   combination (exp. 17).
5. **A Gaussian BC head performed badly** in every variant ("lazy", slow steering into walls); it
   has a training bug that was never fixed, so `IS_GAUSSIAN = False` remains a hard rule.
6. Bigger networks and dataset mirroring did not help.

A short-lived custom PPO+BC branch (`c121626`, "UT-CAR actor-critic") was added and later removed
(`47e450c`); there is no evaluation record of it.

The BC checkpoint used by every later SAC run, `experiments/bc/2026_05_03_21_45_02_bc_continuous_Mani`,
comes from the end of this phase. Its committed evaluations show the traffic gap plainly: 20/20
episodes terminated, mean length 667, in 30-car traffic (`eval/2026-05-03_22-00-26`).

### Phase 2 — BC→SAC, and the actor-collapse problem (May 2026)

SAC was implemented on the shared networks (`b064008`, `9c78733`) and the BC weights loaded into
the actor (`1d92710`, including key translation between the two module layouts). Two plumbing bugs
followed immediately: the car not throttling under SAC (`88f61f9`), and action post-processing
being split between agent and environment (`47e450c` moved it all into the env).

Then came the problem that defined the next two months. Mani's SAC notes
(`experiments_archive/rl/sac/report.md`) describe the same pattern across 14 experiments: as long
as only the critic trained, driving stayed at BC level; **the moment the actor began updating,
return and episode length collapsed**, and the car either sat still or steered randomly. The team
varied almost every knob — critic warm-up on/off and 30k–100k steps (`73f39c4`, `248d558`), alpha
frozen or zeroed, actor learning rate down to 5e-7, actor updates every 10–20 critic updates, frozen
log-std, Q-normalization, BC penalties with beta from 10 to 1000, collision penalties from -10 to
-500. Some changes softened the collapse; none removed it. The clearest partial result was that
roughly 100k critic-only steps were needed before critic gradients stopped exploding.

Experiment 15 (`2026-05-22_11-14-10`) shows a second failure mode: the **stall equilibrium**. With
heavy crash penalties the policy learned that not moving keeps the episode alive (periodic eval
length hit 2000 at 100k, TB, unverified) while the return stayed negative.

### Phase 3 — reward unification, buffer mixing, and offline RL (mid-May – Jun 2026)

- **Offline RL.** IQL and AWAC were added (`c8ada43`) and AWAC improved later (`1581c09`). Mani's
  AWAC notes describe all four June runs as collapsing or "dying slowly"; the previous report's TB
  figures (e.g. 765.8 → -8.5 return on 06-12) agree. IQL produced no saved models, and its noisy
  dataset was later lost in a lab sync (`config/offline_rl_config.py`). Offline RL is therefore an
  explored-but-unsuccessful direction, not a working pipeline.
- **One reward definition.** `utils/reward_compiler.py` became the single reward, usable both
  online and for relabeling recorded demos (`48ca40c`, `586a859`).
- **Huber critic loss and replay mixing** (`f06d0fb`): 50% expert / 50% online samples. Mani's
  last May experiment combined mixing with no BC penalty and saw "the same problem as always".
- **Run branching** (`318ec27`) allowed forking a new experiment from a saved state.

Commit `48ca40c` (29 May) also introduced the BC penalty's frozen anchor network. As §5.2 shows,
this anchor was broken until 9 July.

### Phase 4 — stabilization (late Jun – mid-Jul 2026)

This is where SAC started to work, and the reasons are well documented in commit diffs and config
comments.

**"Stage 1c" and DAgger (27–29 Jun).** Arian's `86ea478` reworked SAC configs, env rewards and
spawn logic, and committed the maps into the repo. Mani's `167f504` added the interactive DAgger
infrastructure, tuned by Arian (`42ec8e0`) and documented in `imitation/DAGGER_LOOP.md`. Two DAgger
ensembles exist. The config comments record the outcome: a BC trained only on round-1 keyboard
interventions reached an average length of 256 in traffic, and the base BC remained stronger than
the DAgger-round-1 BC (1629 vs 966). DAgger was not pursued further after that.

**Seeding (5 Jul).** `7a77aa1`, `6445145` and `b839bdd` made spawns reproducible. That is what made
paired evaluations meaningful.

**The `3803ca1` / `f3e1dfe` fix cluster (9 Jul).** Several independent bugs were found and fixed
together. They are described in §5: the BC anchor bug (§5.2), the alpha ratchet (§5.3), the
Town10HD map fallback (§5.4), dropout inside the TD target, and an unbounded log-std. Alongside
them came Q-normalization on by default, `BC_PENALTY_INIT` 200 → 30, a permanent
`BC_PENALTY_FLOOR = 5` against late-training exploitation, `EVAL_EPISODES` 5 → 10, a lower
`REPLAY_BUFFER_SIZE`, and saving the replay buffer in every checkpoint after the "2026-07-04
incident" (resuming from a checkpoint without a buffer caused catastrophic forgetting).

The runs before and after these fixes:

| Run | Regime | 30-episode eval (30 cars) |
|---|---|---|
| `2026-06-29_13-58-24_Mani` | pre-fix: `USE_Q_NORM=False`, beta 200, alpha uncapped, log-std in `[-5, 2]` | best model, n=10: 1655 ± 727, 5/10 survived. At 400k: 550, 1/10 survived. Alpha 0.1 → 1.86, Q1 mean → -845 (TB, unverified) |
| `2026-07-05_02-54-05_Mehdi` | Q-norm, beta 30→5, fixed alpha 0.01, 300k | 300k: 1154 ± 845, 6/30 survived. Paired vs 06-29 best: worse on return (p = 0.036) |
| `2026-07-07_02-54-05_Mehdi` | + auto-entropy with `ALPHA_MAX=0.3`, log-std in `[-2.5, -1]`, headway penalty -0.8, 500k | **1467 ± 930, 13/30 survived** — best committed result. Paired vs 07-05: not significant (p = 0.21) |

**The scalar-permutation bug and the rest of `91194ed` (16 Jul).** §5.1 describes the most
important single bug in the project's history. The same commit also:

- **reverted frame stacking** (`WINDOW_SIZE` 3 → 1). With the permutation fixed, a 3-frame BC still
  reached only ~248 mean length versus 667 for the 1-frame baseline in traffic. The comment
  attributes this to the 16-filter first convolution being overloaded by 3× input channels, and
  says to revisit only with a wider CNN. Causal confusion is a possible alternative explanation,
  but no experiment separates the two;
- made the progress reward **peaked** at 6 m/s instead of saturating, because visual evaluation
  showed reckless full-throttle driving (overspeeding was free);
- raised `GAMMA` 0.99 → 0.995 (≈10 s effective horizon) and lowered `ALPHA_MAX` 0.3 → 0.1;
- extended `MAX_TRAIN_STEPS`, citing "the 2026-07-10 run (14/30 survivals, best yet)". **That run is
  not committed anywhere**; it is the most likely origin of the "14/30" figure that has been
  quoted for the project.

| Run | Regime | Eval |
|---|---|---|
| `2026-07-15_02-54-05_Mehdi` | γ = 0.995, extended to 1M steps (config snapshot shows α_max 0.3 at start) | 1M checkpoint, n = 30: 1361 ± 907, **12/30 survived**, mean length 1250. Paired vs 07-05 300k: longer episodes (p = 0.024), return not significant |
| `2026-07-17_12-07-03_Mani` | post-`91194ed`, `ALPHA_MAX=0.1`, **headway penalty 0.0** | two incomplete evals (n = 13 and n = 7); forensics 9 static / 6 front-impact out of 15 failures |

Whether the 07-15 run already had the permutation fix is uncertain. The fix was committed on 07-16;
the run started 07-15 and may have used locally edited code.

### Phase 5 — forensics, Iteration 1, and cleanup (Oct – Nov 2026)

**Cleanup and run tooling (14 Oct).** `efad4e0` archived stale scripts and untracked runtime files.
`808c329` did four things:

- resolved 31 unresolved merge-conflict hunks that `f3e1dfe` had committed into
  `train_interactive_dagger.py` (the DAgger script could not run);
- added the forensics classifier output to evaluation;
- introduced **Iteration 1**, the first reward change motivated by forensics counts;
- added the preflight checker and the Windows run scripts.

**Iteration 1 — the reasoning.** Forensics on the 1M-step model attributed most failures to
off-road/static impacts, not traffic. The lane-invasion weight was 0, so the reward never charged
for crossing a line. Iteration 1 set:

- `PENALTY_LANE_INVASION` 0 → -0.5. It is charged once per marking crossed, so a legal overtake
  costs about one step's reward;
- `WEIGHT_CENTERING` 0.3 → 0.4;
- `PENALTY_STALLING` -0.5 → -0.6, so a stopped, centered car still nets exactly 0 per step instead
  of becoming profitable.

A check run while preparing the change found that the demonstration replay buffer used for SAC
preloading (built 29 June) **predated the peaked-progress reward**: about 0.32 per step of the
demos' reward came from the old saturating formula. This is why the run scripts now refuse to start
on a buffer older than the reward config.

**Lab-machine incidents (24 Oct).** Syncing the lab PC to the new `main` exposed several problems:

- The lab copy had months of uncommitted local edits. They were preserved on
  `origin/lab-backup-1024`; on inspection every parameter value already matched `main`.
- A `git clean -dxf` run on the lab machine permanently deleted untracked files: several BC/IQL
  model folders, SAC run folders, the processed datasets and a Python venv. The canonical BC
  checkpoint survived.
- Over Remote Desktop, PyTorch reported no CUDA device and CARLA failed with "out of video memory".
  Both are symptoms of the RDP session not exposing the physical GPU.

**Iteration 1 run and refactor (5–14 Nov).** Mani ran Iteration 1 for 1M steps on GPU
(`2026-11-05_08-39-08_Mani`), added `rl/reward_verifier.py`, refactored paths, tagged every
experiment with its creator (`_Mani` / `_Mehdi`), consolidated archived runs into
`experiments_archive/`, and moved the scripts into `scripts/`. Results are in §6.

---

## 5. Debugging case studies

These are the problems that most changed the project's trajectory. Each was invisible to training
metrics and only showed up in closed-loop driving or in a careful reading of the code.

### 5.1 The silent scalar permutation (`91194ed`)

**Symptom.** BC trained to a low validation error but drove much worse in closed loop than its
offline metrics suggested.

**Cause.** The dataset builder stored the distance scalars as
`[dist_front, dist_left, dist_right, dist_back]`, but the observation wrapper used for driving fed
them as `[dist_front, dist_back, dist_left, dist_right]`. Three of the eight scalars were permuted
between training and inference, so the policy read "car on the left" as "car behind".

**Fix.** Reordered the wrapper to match `BCDataset.add_scalar`, with a comment that the order must
match.

**Lesson (from the commit comment).** "Training metrics can never catch this class of bug; only
closed-loop driving degrades." Any policy trained or evaluated before the fix was affected to some
degree.

### 5.2 The BC anchor that anchored to noise (`48ca40c` → `3803ca1`)

**Symptom.** BC-penalty experiments (beta 10 to 1000) did not prevent the actor collapse.

**Cause.** The frozen "BC anchor" network was created in `SACAgent.__init__` as a deep copy of the
actor **before** the BC weights were loaded into the actor. The BC penalty therefore pulled the
actor toward a randomly initialized network. On resume, the anchor was not restored either.

**Fix.** `3803ca1` refreshes the anchor from the loaded BC actor and restores it first when resuming.

**Impact.** The bug was live from 29 May to 9 July. That covers the late-May SAC experiments, the
June runs and the 06-29 run. It is the most plausible explanation of why the BC regularizer seemed
useless in that period. It is not proven to be the *only* cause of the earlier May collapses, which
predate the anchor.

### 5.3 The alpha ratchet (`3803ca1`)

**Symptom.** In the 400k 06-29 run, the entropy temperature grew from 0.1 to about 1.86 and Q-values
collapsed (TB, unverified); evaluation return fell from its peak to 550.

**Cause** (as analyzed in the config comments):

- The BC checkpoint has no log-std head, so the SAC actor started at `LOG_STD_INIT_BIAS = -3`
  (σ ≈ 0.05). That entropy sat far below the target, and with log-std allowed down to -5 it could
  never reach it.
- The alpha gradient therefore always had the same sign, and Adam integrated it into exponential
  growth.
- The large alpha then contaminated the TD target through `-alpha*log pi'`.

**Fix.** Start σ at 0.14 (`LOG_STD_INIT_BIAS = -2`), bound log-std to `[-2.5, -1.0]` so a target
of -5.1 is reachable, add a hard clamp `ALPHA_MAX`, and halve the alpha learning rate.

### 5.4 Training on the wrong map (`3803ca1`)

**Symptom.** None visible during training.

**Cause.** `CARLA_MAP_PATH` was an absolute path from one developer's machine
(`C:\carla\...\map1.xodr`). It did not exist on the lab PC, so the environment **silently fell
back to Town10HD for every run there**, while the BC policy had been trained on `map1`.

**Fix.** The path is now repo-relative.

**Impact.** The comment does not say which runs were affected; any lab-machine run before 9 July
may have been on the wrong map.

### 5.5 Smaller fixes with outsized effect

- **Dropout in the critic target.** Dropout made TD targets noisy; it was disabled in the actor and
  critic, and the target network is always in eval mode (`3803ca1`).
- **Replay buffer missing from checkpoints.** With `SAVE_BUFFER_EVERY = 4`, only the 100k-mark
  checkpoints carried the replay buffer, so resuming from any other one restarted with an empty
  buffer and caused catastrophic forgetting (the 2026-07-04 incident). It is now saved in every
  checkpoint.
- **Winner's-curse checkpoint selection.** With `EVAL_EPISODES = 5` and a bimodal return
  distribution (std ≈ 850), `best_model.pt` was picked largely by luck. It was raised to 10 — still
  noisy (§6.2).
- **Stale replay-buffer rewards.** Demos relabeled under an older reward formula silently disagree
  with the online reward. Handled by `scripts/rebuild_buffer.bat` and the preflight timestamp check.

---

## 6. Results

### 6.1 Committed evaluations

All numbers below are re-read from committed JSON files. "Survived" = reached the 2000-step cap.

| Model | Traffic | n | Return | Length | Survived |
|---|---|---|---|---|---|
| BC `2026_05_03` (canonical) | 0 cars, old reward | 20 | -888 ± 281 | 1566 | 11/20 |
| BC `2026_05_03` | 30 cars, old reward | 20 | -558 ± 299 | 667 | 0/20 |
| BC `2026_05_03` | 0 cars, newer reward | 20 | 2071 ± 714 | 1629 | 11/20 |
| BC `2026_06_28_Mehdi` | 30 cars | 30 | 313 ± 637 | 300 | 0/30 (7 crash, 23 stall) |
| SAC `06-29` best | 30 cars | 10 | 1655 ± 727 | 1468 | 5/10 |
| SAC `06-29` best | 60 cars | 10 | 760 ± 612 | 729 | 0/10 |
| SAC `07-05` 300k | 30 cars | 30 | 1154 ± 845 | 1022 | 6/30 |
| SAC `07-07` 500k | 30 cars | 30 | **1467 ± 930** | **1279** | **13/30** |
| SAC `07-15` 1M | 30 cars | 30 | 1361 ± 907 | 1250 | 12/30 |
| SAC `11-05` (Iteration 1) best | 30 cars | 30 | 1186 ± 854 | 1148 | 9/30 |
| SAC `11-05` (Iteration 1) best, re-run | 30 cars | 30 | 1210 ± 858 | 1170 | 9/30 |

Different rows used different reward versions, so returns are only comparable within a reward era.
Episode length and survival count are the more robust cross-era measures.

### 6.2 Did Iteration 1 help?

**Not on the committed evidence.**

| | 07-15 (1M, before) | 11-05 (Iteration 1) |
|---|---|---|
| Survived | 12/30 | 9/30 (both evaluations) |
| Mean length | 1250 | 1148 / 1170 |
| Static/off-road share of failures | not recorded (pre-forensics eval) | 14/21 and 16/21 |
| Front-impact failures | not recorded | 5/21 and 3/21 |

Off-road impacts, the failure mode Iteration 1 targeted, remain the dominant failure, and their
share went up. The previous report's TB figures show periodic in-training evaluation peaking
around 1868 at 650k steps (TB, unverified), well above the 30-episode result of the selected
checkpoint. This is another sign that 10-episode periodic evaluation is too noisy for checkpoint
selection.

The comparison is confounded in four ways, so it does not prove Iteration 1 is harmful either:

1. **Possibly stale buffer.** The previous audit found the processed buffer on the machine that ran
   11-05 dated 17 July. If the run was started with `train_sac` directly rather than the preflight
   script, it preloaded demos relabeled with the pre-Iteration-1 reward.
2. **More than one change.** Relative to 07-15, 11-05 also differs in `ALPHA_MAX` from step 0, and
   relative to 07-17 it re-enables the headway penalty. It is not a single-intervention ablation.
3. **One seed each.**
4. **Different checkpoints and tooling.** 07-15 evaluated its 1M checkpoint, 11-05 its `best_model.pt`.
   A per-episode pairing of the two 30-episode evaluations shows almost no overlap in which
   episodes survived (2 common, 10 only-before, 7 only-after), consistent with the evaluation code
   having changed in between.

---

## 7. Current state

| Component | Status |
|---|---|
| CARLA environment, ground-truth BEV observations, collision/lane sensors | Working |
| Continuous BC (`train_bc`, `evaluate_imitation`) | Working; primary baseline |
| BC→SAC (`train_sac`, `evaluate_sac` with paired tests, preflight, run scripts) | Working and stable since July; best committed result 13/30 survivals in 30-car traffic |
| Collision forensics, reward verifier, plotting | Working |
| Interactive DAgger | Working after the `808c329` conflict fix; one round run; did not beat base BC |
| AWAC | Runs, but all recorded runs degraded; superseded |
| IQL | Code present; no saved models; dataset lost |
| Discrete BC | **Broken** — `train_bc.py` builds a continuous model when `--mode discrete` is passed |
| `build_dataset --out-path` | **Broken** — references an undefined `args.BC_OUT_PATH`; omit the flag |
| Gaussian BC head | **Known bug**, disabled (`IS_GAUSSIAN = False`) |
| Traffic-sign observation | Stub (returns zeros) |

**Reproducibility gaps.**

- `*.pt`, `*.npz`, `*.pkl` and TensorBoard files are gitignored. The canonical BC checkpoint
  (`experiments/bc/2026_05_03_21_45_02_bc_continuous_Mani/models/best_model.pt`) is **not in git**,
  so a fresh clone cannot start SAC until that file is copied in from a machine that has it.
- Running on the lab PC over Remote Desktop requires GPU access for the RDP session (README).

---

## 8. Lessons

1. **Closed-loop evaluation is the only reliable test.** The scalar permutation, the BC anchor bug
   and the wrong map all left training curves looking normal.
2. **Most SAC "instability" was a stack of independent defects,** not one hyperparameter. Stable
   training arrived only once anchor, entropy, log-std bounds, Q-normalization, critic warm-up,
   dropout and buffer persistence were all fixed. Several months of tuning (Phase 2) were spent
   against problems that tuning could not fix.
3. **Policies that work in empty maps fail in traffic.** Evaluating in 30-car traffic, with fixed
   seeds and paired tests, is what separated real gains from noise.
4. **Small evaluations mislead.** With per-episode return std near 850, 5- or 10-episode estimates
   (and `best_model.pt` chosen from them) are close to a lottery; 30 paired episodes are a minimum.
5. **Reward changes have hidden coupling.** Raising one positive term can make stalling profitable;
   changing the reward without rebuilding the demonstration buffer makes offline and online rewards
   disagree.
6. **Counting failures beats guessing them.** The forensics classifier showed the remaining problem
   is lane keeping and static impacts, not traffic interaction. That redirected the work, even
   though the first reward-side attempt has not yet shown a gain.

---

## 9. Future directions

1. **Re-run Iteration 1 cleanly:** rebuilt buffer verified by preflight, 3 seeds, evaluated against
   a same-seed baseline run with the pre-Iteration-1 reward. Report survival with Wilson intervals
   and paired McNemar/Wilcoxon tests.
2. **Attack off-road failures directly:** distinguish solid from broken lane markings (the CARLA
   lane-invasion event reports the marking type), add per-step off-road time to forensics, and look
   at failure locations on the map. Mani's note that the car "can not turn at a corner and overtake
   shortly afterwards" suggests specific geometry.
3. **Separate the frame-stacking explanations:** a 3-frame model with a wider first convolution.
4. **Commit or share the canonical BC checkpoint,** and record each run's buffer creation time in its
   `config.json`.
5. **Bridge to the perception stack:** the UT-Car vision work (RGB lane detection and distance
   sensing on a Raspberry Pi car) produces the kind of signals this policy consumes as ground truth.
   Measuring the policy on perceived rather than ground-truth inputs is the step that would turn
   these results into a perception-to-control result.

---

## 10. Gaps in the evidence

- **The "14/30" run (`2026-07-10`)** is cited in config comments but has no directory, config or
  evaluation file.
- **Training curves** (Q-values, alpha, periodic eval) are not in the repo; the values quoted here
  from the previous report could not be re-verified.
- **Which lab runs were on Town10HD** before `3803ca1` is not recorded.
- **Whether 07-15 included the permutation fix** is uncertain (started a day before it was committed).
- **Whether 11-05 used a rebuilt buffer** is unverified.
- **07-17 evaluations** stopped at 13 and 7 episodes.
- **Many early commits** have uninformative messages ("nothing", "idk-bouding box", "hashem karde
  nemidunam", "whatever that is done last semester"); their purpose can only be inferred from diffs.
- **Files deleted by the lab `git clean -dxf`** (24 Oct) cannot be recovered from git.
