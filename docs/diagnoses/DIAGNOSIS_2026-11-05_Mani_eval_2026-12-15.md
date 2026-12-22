# Evaluation Diagnosis Report — `2026-11-05_08-39-08_Mani` (`eval/2026-12-15_15-12-59`)

**Date:** 2026-12-15  
**Protocol:** [AGENTS.md](../../AGENTS.md) 3-Step Eval Diagnosis Protocol  
**Scope:** Full diagnostic audit of the 30-episode SAC evaluation run, cross-checked against all 30 per-step `.npz` telemetry files (`34,852` steps), all 20 X-Ray crash/anomaly cards, `map_heatmap.png`, training TensorBoard logs (`0 → 1M` steps), checkpoints (`best_model.pt` & `checkpoint_step_1000000.pt`), `dataset_rl_buffer.npz`, `map1.xodr`, and source code.

---

## 1. Run Snapshot & Executive KPIs

| Field | Value |
|---|---|
| **Experiment** | `experiments/rl/sac/2026-11-05_08-39-08_Mani` |
| **Eval folder** | `experiments/rl/sac/2026-11-05_08-39-08_Mani/eval/2026-12-15_15-12-59` |
| **Model evaluated** | `models/best_model.pt` (`train_step = 649,001`, `alpha = 0.09375`) |
| **Parent BC anchor** | `experiments/bc/2026_05_03_21_45_02_bc_continuous_Mani/models/best_model.pt` |
| **Git commit** | `c5ba46e` |
| **Scenario** | `map1.xodr`, 30 NPC vehicles, 0 walkers, `TARGET_SPEED_MS = 6.0`, `CARLA_MAX_STEPS = 2000` (`dt = 0.05 s`) |
| **Episodes** | **30** (`9` survived, `19` policy crashes, `2` spawn artifacts: Ep 04 @ step 11, Ep 29 @ step 2) |
| **Survival rate** | **9/30 (30.0%)** raw — **9/28 (32.1%)** excluding spawn artifacts |
| **Return (mean ± std)** | `1208.0 ± 856.7` (min `-10.0`, max `2394.8`) |
| **Length (mean ± std)** | `1161.7 ± 718.6` steps |
| **Low-return survivor** | Ep 02 (`1616.1` vs survivor median `2275.8`; lost `-429.6` to stall penalty, `-459` to progress vs Ep 24) |
| **Repeating hotspots (`r = 15 m`)** | `(94.9, -1.3)` 3× (Ep 13, 18, 28); `(-55.2, -43.7)` 2× (Ep 6, 10); `(124.1, 44.1)` 2× (Ep 15, 23); `(-31.5, -46.9)` 2× (Ep 20, 25) |

### Failure Cluster Summary

| Cluster | Count | % of Policy Crashes | Episodes |
|---|---:|---:|---|
| `low_speed_static` | 13 | 68.4% | Ep 01, 03, 06, 08, 10, 12, 13, 15, 23, 25, 26, 27, 28 |
| `high_speed_static` | 2 | 10.5% | Ep 07 (`10.54 m/s`), Ep 21 (`9.63 m/s`) |
| `vehicle_front` | 4 | 21.1% | Ep 11, 18, 19, 20 |
| `spawn_artifact` *(excluded)* | 2 | — | Ep 04 (step 11), Ep 29 (step 2) |
| `survived` | 9 | — | Ep 02, 05, 09, 14, 16, 17, 22, 24, 30 |

**Bottom line:** After 1,000,000 training steps, **`best_model.pt` is functionally still the parent BC policy** (`bc_l2_diff` mean `0.0134`), plus an entropy-driven `~0.0121` raw brake offset that never produces actual braking (`executed_brake == 0.0` on 100.0% of steps) but actively worsens post-spawn stalls. In-training `eval/avg_return` shows zero upward trend from step 125k to 1M (`best_model.pt`'s 10-ep `1868.3` at 650k was a ~2σ lucky sample given `SE = 856.7 / √10 = 271`).

---

## 2. Quantitative Telemetry & Training Audit

### 2.1 Global Actions, SAC-vs-BC Divergence, and Policy `std` (`N = 34,852` steps)

| Dim | `raw_action` (mean / p95 / max) | `executed_action` (mean / p95 / max) | `bc_action` (mean / p95 / max) | `\|raw - bc\|` (mean / p95 / max) | `action_std` (min / mean / max) |
|---|---|---|---|---|---|
| **throttle** | `0.2680 / 0.4306 / 0.5554` | `0.2607 / 0.4185 / 0.5434` | `0.2659 / 0.4301 / 0.5542` | `0.00272 / 0.00719 / 0.02263` | `0.3679 / 0.3679 / 0.3679` *(pegged at `LOG_STD_MAX = -1.0`)* |
| **brake** | `0.0121 / 0.0133 / 0.0158` | **`0.0000 / 0.0000 / 0.0000`** | `0.0004 / 0.0015 / 0.0065` | `0.01168 / 0.01304 / 0.01570` | `0.3679 / 0.3679 / 0.3679` *(pegged at `LOG_STD_MAX = -1.0`)* |
| **steer** | `0.0258 / 0.2509 / 0.9897` | `0.0258 / 0.2509 / 0.9897` | `0.0236 / 0.2494 / 0.9957` | `0.00449 / 0.01173 / 0.09511` | `0.0821 / 0.0850 / 0.1013` *(pinned near `LOG_STD_MIN = -2.5`)* |

* **SAC-vs-BC L2 diff:** mean `0.01342`, median `0.01303`, p95 `0.01700`, p99 `0.02008`, max `0.09714`. Visual check across all 20 X-Ray cards confirms SAC steer and BC steer curves overlap pixel-for-pixel.
* **Braking thresholds:** `executed_brake > 0.001` occurred on **`0.000%` (`0 / 34,852`)** of steps; `raw_brake > 0.05` occurred on **`0.000%`** of steps.
* **`CarlaEnv._process_action()` modification rate:** modified `throttle` and `brake` on **`100.00%`** of steps (subtracting `raw_brake ≈ 0.0121` via `net = throttle - brake`, zeroing `brake`, and pulling low launch throttle below the `0.05` dead-zone floor trigger).

### 2.2 Speed Distribution, Overspeeding, and Critic Values

| Speed Bin (`m/s`) | Steps | % of Eval | Mean `reward_progress` | Mean `reward_total` | Mean `exe_thr` | Mean `exe_brk` | Mean `minQ` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `[0.0, 0.5)` | 3,758 | 10.78% | `+0.000` | `-0.007` | `0.101` | `0.0000` | **`-100.8`** |
| `[0.5, 1.0)` | 53 | 0.15% | `+0.056` | `-0.154` | `0.135` | `0.0000` | `-66.2` |
| `[1.0, 3.0)` | 5,650 | 16.21% | `+0.368` | `+0.867` | `0.167` | `0.0000` | `+102.3` |
| `[3.0, 5.0)` | 9,360 | 26.86% | `+0.671` | `+1.142` | `0.233` | `0.0000` | `+142.1` |
| `[5.0, 6.0)` | 8,546 | 24.52% | `+0.877` | `+1.357` | `0.318` | `0.0000` | `+164.1` |
| `[6.0, 7.0)` | 3,350 | 9.61% | `+0.930` | `+1.387` | `0.356` | `0.0000` | `+168.4` |
| `[7.0, 8.0)` | 1,986 | 5.70% | `+0.769` | `+1.238` | `0.381` | `0.0000` | `+173.7` |
| `[8.0, 9.0)` | 974 | 2.79% | `+0.604` | `+1.069` | `0.401` | `0.0000` | `+176.3` |
| `[9.0, 10.0)` | 629 | 1.80% | `+0.445` | `+0.893` | `0.428` | `0.0000` | `+171.2` |
| **`[10.0, 15.0)`** | **546** | **1.57%** | **`+0.222`** | **`+0.681`** | **`0.446`** | **`0.0000`** | **`+179.5`** |

Key takeaways:
* **Positive-feedback overspeed runaway:** Throttle monotonically *increases* with speed (`0.318` @ 5–6 m/s → `0.446` @ 10–15 m/s), inherited from BC demos (`24.60%` of expert frames exceed `7.8 m/s`, max `15.76 m/s`).
* **Overspeeding still looks optimal to the critic:** `[10.0, 15.0) m/s` has the **highest `minQ` (`+179.5`)** of any speed bin (above target `5–6 m/s` at `+164.1`), and step reward stays positive (`+0.681`) because `progress_score` clips at `0.0` instead of going negative.
* **11 episodes** exceeded `7.8 m/s` (up to `11.95 m/s` in Ep 24, `11.65 m/s` in Ep 20, `11.31 m/s` in Ep 10, `10.54 m/s` in Ep 07).

### 2.3 Universal Startup Stall Trap (`28/28` Non-Spawn Episodes)

* **`3,804 / 3,805` (99.97%)** of all stall steps (`speed < 1.0 m/s`) across the 28 non-spawn episodes were **post-spawn startup freezes** (`190.2 s` total = `10.9%` of eval time). Only **1** mid-episode stall step occurred (on Ep 15's terminal crash frame).
* **Every single non-spawn episode (`28/28`)** froze for at least `1.6 s` (`31` steps) after spawn. Worst freezes:

| Episode | Outcome | Startup Stall | `raw_thr` | `raw_brk` | `exe_thr` | `% steps net <= 0.05` | Mean `minQ` During Stall |
|---|---|---:|---:|---:|---:|---:|---:|
| Ep 12 | `low_speed_static` | **36.6 s** (733 steps) | `0.061` | `0.013` | `0.066` | 65% | `-117.0` |
| Ep 02 | `survived` *(low-return)* | **35.8 s** (716 steps) | `0.059` | `0.013` | `0.058` | 80% | `-118.8` |
| Ep 26 | `low_speed_static` | **10.8 s** (216 steps) | `0.060` | `0.013` | `0.083` | 50% | `-117.8` |
| Ep 28 | `low_speed_static` | **10.2 s** (204 steps) | `0.074` | `0.013` | `0.101` | 27% | `-113.6` |
| Ep 30 | `survived` | **9.4 s** (188 steps) | `0.066` | `0.013` | `0.081` | 54% | `-116.0` |
| Ep 01 | `low_speed_static` | **7.7 s** (154 steps) | `0.089` | `0.014` | `0.104` | 32% | `-69.4` |
| Ep 22 | `survived` | **7.1 s** (141 steps) | `0.076` | `0.012` | `0.091` | 35% | `-102.8` |
| Ep 10, 11, 14, 17, 18, 19 | mixed | **4.5–4.7 s** (90–93 steps) | `0.064–0.142` | `0.013` | `0.130` | 0–24% | `-118 to -26` |

**Exact mechanism:** At `v = 0`, BC outputs `raw_throttle ≈ 0.03–0.06` (`FILTER_IDLE_FRAMES = False`, `4.1%` standstill frames in demos). Subtracting SAC's `raw_brake ≈ 0.013` in `net = throttle - brake` ([CarlaEnv/env.py:253-258](../../CarlaEnv/env.py#L253-L258)) pushes `net <= 0.05`, bypassing the `if 0.05 < throttle < 0.13: throttle = 0.13` dead-zone floor. Even when the `0.13` floor *does* fire, `0.13` takes `4.5–4.7 s` to break `1.0 m/s`.

### 2.4 Reward-Term Decomposition by Cluster (Mean Per Episode / Per Step)

| Term | `survived` (n=9, len 2000) | `low_speed_static` (n=13, len 885) | `high_speed_static` (n=2, len 691) | `vehicle_front` (n=4, len 988) |
|---|---:|---:|---:|---:|
| `reward_progress` | `+1299.42` (`+0.650/st`) | `+508.69` (`+0.575/st`) | `+364.65` (`+0.528/st`) | `+611.64` (`+0.619/st`) |
| `reward_centering` | `+628.87` (`+0.314/st`) | `+293.81` (`+0.332/st`) | `+232.42` (`+0.336/st`) | `+307.13` (`+0.311/st`) |
| `reward_heading` | `+395.79` (`+0.198/st`) | `+175.32` (`+0.198/st`) | `+136.94` (`+0.198/st`) | `+195.55` (`+0.198/st`) |
| `penalty_stall` | `-95.07` (`-0.048/st`) | `-87.37` (`-0.099/st`) | `-42.30` (`-0.061/st`) | `-51.75` (`-0.052/st`) |
| `penalty_lane` | `-25.89` (`-0.013/st`) | `-8.54` (`-0.010/st`) | `-11.00` (`-0.016/st`) | `-9.75` (`-0.010/st`) |
| `penalty_proximity` | `-8.43` (`-0.004/st`) | `-8.61` (`-0.010/st`) | `0.00` | `-16.26` (`-0.017/st`) |
| `penalty_steer + thr` | `-9.29` | `-3.57` | `-2.52` | `-3.60` |
| `terminal_crash` | `0.00` | `-10.00` | `-10.00` | `-10.00` |
| **`reward_total`** | **`+2185.40`** | **`+858.67`** | **`+667.39`** | **`+1022.64`** |

### 2.5 Critic Calibration (`minQ` vs Realized Discounted Return `G_t`, `γ = 0.995`) & Training History

| Group | Predicted `minQ` | Realized `G_t` | Bias (`Q - G`) | Notes |
|---|---:|---:|---:|---|
| **Survivors (full ep mean, n=9)** | `+123.0 .. +163.3` | `+187.4 .. +247.8` | **`-84.5 .. -128.6`** | Systematic underestimation during nominal driving |
| **All policy crashes — final 1 s (n=19)** | `+94.1` | `+1.1` | **`+93.0`** | Massive pre-crash overestimation |
| `low_speed_static` — final 1 s / crash step | `+79.6` / `+83.0` | `+2.1` / `-10.0` | `+77.5` / `+93.0` | Split: sharp corners plunge to `-36..+11`; outer-lane curb scrapes stay `+136..+180` |
| `high_speed_static` — final 1 s / crash step | `+79.2` / `+49.6` | `-1.6` / `-10.0` | `+80.8` / `+59.6` | Ep 21 drops to `-16`; Ep 07 stays `+115` |
| **`vehicle_front` — final 1 s / crash step (n=4)** | **`+148.9` / `+147.0`** | **`-0.7` / `-10.0`** | **`+149.6` / `+157.0`** | **Critic completely blind to imminent vehicle impacts** (Ep 11: `+118`, Ep 18: `+160`, Ep 19: `+170`, Ep 20: `+140`) |

* **Twin-Q epistemic disagreement (`|Q1 - Q2|`):** `0.05 – 0.55` across all episodes (`< 0.3%` of Q scale), even on `+150`-overestimated crashes.

#### TensorBoard Training Curve Checkpoints (`experiments/rl/sac/2026-11-05_08-39-08_Mani/tb/`)

| Metric | `10k` | `100k` *(warmup end)* | `150k` | `250k` | `400k` | `500k` | `650k` *(best)* | `800k` | `999k` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `critic/q1_mean` | `0.914` | **`0.925`** | `87.89` | `170.6` | `174.3` | `164.4` | `136.3` | `144.1` | `155.9` |
| `grad_norms/critic` | `0.145` | `0.517` | `60.3` | **`566.6`** | `93.2` | `394.7` | `270.6` | `239.8` | `58.2` |
| `train/bc_mse` | `0` | `0` | `4.9e-6` | `5.3e-6` | `2.1e-5` | `3.9e-5` | `5.9e-5` | `4.1e-5` | `3.7e-5` |
| `train/beta` | `30` | `30` | `21.1` | `15.1` | `6.1` | `5.0` | `5.0` | `5.0` | `5.0` |
| `grad_norms/actor` | `0` | `0` | `0.011` | `0.032` | `0.0045` | `0.0047` | `0.0050` | `0.011` | `0.0069` |
| `train/alpha` | `0.01` | `0.01` | `0.0124` | `0.0202` | `0.0412` | `0.0646` | `0.0937` | `0.0649` | `0.0599` |
| `policy/entropy` | `-11.06` | `-11.31` | `-6.50` | `-6.39` | `-5.75` | `-5.32` | `-5.20` | `-5.06` | `-5.09` |
| `log_std` `(thr / brk / str)` | `-2/-2/-2` | `-2/-2/-2` | **`-1/-1/-2.5`** | **`-1/-1/-2.5`** | **`-1/-1/-2.5`** | **`-1/-1/-2.5`** | **`-1/-1/-2.4`** | **`-1/-1/-2.5`** | **`-1/-1/-2.4`** |
| `eval/avg_return` (10 eps) | — | `879.5` | `816.9` | `1836.8` | `1629.4` | `987.5` | **`1868.3`** | `1160.8` | `1685.1` |

### 2.6 Static Crash Sub-Classification (`15 / 19` Policy Crashes)

From `map1.xodr` and [LoadOpenDriveMap.py](../../CarlaEnv/LoadOpenDrive2/LoadOpenDriveMap.py#L28-L38): all 232 driving lanes are **`3.2 m` wide** (half-width `1.60 m`) with **no shoulder/sidewalk** and a `1.0 m` solid road-edge wall (`static.unknown`). Subtracting Tesla Model 3 half-width (`~1.08 m`) leaves only **`~0.52 m` of lateral clearance** in outer lanes. **14 of 15 static crashes** occurred directly beside a `2 m` BEV road-edge wall:

1. **Outer-lane curb scrapes (`5` eps: Ep 06, 08, 12, 25, 26):** Nearly straight (`|ang| = 2.9°–6.4°`), wall at `2 m` for 100% of final 1 s, colliding at `|lat| = 0.41–0.54 m` with tiny steering (`max|str|2s = 0.01–0.09` in 4/5). Critic completely blind (`crash_step Q = +85 .. +180`): `2 m` BEV cells don't change between `lat = 0.00 m` (safe) and `0.52 m` (impact), and `centering_score` still pays `77%` (`0.308 / 0.400`) at `0.52 m`.
2. **Corner / bend run-offs (`7` eps: Ep 03, 13, 15, 21, 23, 27 + Ep 28 @ `-45.2°` Hotspot #1):** Steep heading error (`8.3°–38.7°`), front wall closing to `2–8 m` (Hotspots #1 & #3). In 6/7 wall approaches, `minQ` plunged to `-36 .. +11` 1–2 s early, proving the critic foresaw the wall crash while the actor stayed glued to BC. *(Ep 28 is the lone `walls = 10/6`, `lat = +0.19 m`, `loc_z = 0.09 m` static contact at the `-45.2°` bend seam with a bus immediately left.)*
3. **Overspeed / overtake wall run-offs (`3` eps: Ep 01, 07, 10):** High speed (`10.54 m/s` in Ep 07, `11.31 m/s` peak in Ep 10) or late right-side overtake weave (Ep 01, Ep 10) ending in the right road-edge wall.

### 2.7 Front Vehicle Collisions (`4 / 19` Policy Crashes: Ep 11, 18, 19, 20)

| Ep | Vehicle Hit | Pre-Crash Speed | Min `lead_gap_m` | 2 s `prox_pen` | 2 s `exe_thr` | Max `raw_brk` | `minQ` (`-1s / -0.5s / 0s`) | Key Detail |
|---|---|---:|---:|---:|---:|---:|---|---|
| Ep 11 | `carlacola` truck | `5.0 m/s` | `4.97 m` | `-11.36` | `0.25` | `0.0125` | `+141 / +94 / +118` | Truck occupies 1 BEV cell; ego keeps gas on |
| Ep 18 | `ford.ambulance` | `4.8 m/s` | `5.14 m` | `-10.11` | `0.21` | `0.0119` | `+156 / +162 / +160` | Sideways ambulance across road = 1 BEV cell; steers only at `-0.2 s` |
| Ep 19 | `seat.leon` | `5.3 m/s` | `2.66 m` → `999` | `-9.57` | `0.32` | `0.0130` | `+171 / +171 / +170` | `lead_gap_m` jumped to `999.0` at `-0.5 s` as angled car's center shifted into col `+1` while bumper clipped ego |
| Ep 20 | `yamaha.yzf` | `5.7 m/s` | `3.00 m` | `-17.50` | `0.26` | `0.0131` | `+157 / +159 / +140` | Oversped to `11.65 m/s`, coasted slowly to `5.7 m/s` with `thr = 0.22`, zero brake |

### 2.8 Preloaded Expert Dataset Audit (`imitation/data/processed/dataset_rl_buffer.npz`)

* **Build timestamp:** `2026-07-17 12:04` (3.5 months **before** the `2026-11-05` SAC run), `175,797` transitions.
* **Stale reward values stored inside `.npz`:** `min = -0.5249`, `max = +1.5000` (old `WEIGHT_CENTERING = 0.3`, `PENALTY_STALLING = -0.5`, `PENALTY_LANE_INVASION = 0.0`, no proximity penalty). At `speed > 10 m/s` (`n = 10,237`, mean `11.19 m/s`), stored reward is **`+1.3920` (max `+1.4999`)** — old **saturating** speed reward instead of peaked speed!
* **Action & speed skew:** `actions[brake] > 0.15` = **`0.18%`** (`mean = 0.0036`); `speed > 7.8 m/s` = **`24.60%`** (`p95 = 10.18`, `max = 15.76 m/s`); `speed < 1.0 m/s` = `4.10%`.
* **Terminals & episode boundaries:** `dones == 1` count = **`0 / 175,797`**, with **`89` suspected cross-episode teleports** (`|Δv| > 2.5 m/s` in 1 step with `done = 0`).

---

## 3. Root-Cause Inventory: Objective Bugs vs. Design Hypotheses

To avoid mixing provable software/data defects with experimental RL design choices, findings are separated into two distinct buckets.

### Category A — Objective Code & Data Bugs (Verifiable via Fast Tests, Fix First)

| ID | Location | Verified Defect | Evidence |
|---|---|---|---|
| **B1** | [agents/sac/sac_agent.py:262-274](../../agents/sac/sac_agent.py#L262-L274), [358-359](../../agents/sac/sac_agent.py#L358-L359) | **Warmup skips target-network sync:** early `return` during `CRITIC_WARMUP_STEPS` (`100k`) bypasses `soft_update(critic, critic_target)`. | TB: `critic/q1_mean = 0.925` at step `100k`, then spikes to `170.6` (`grad_norm = 566.6`) once actor updates start. |
| **B2** | [imitation/data/processed/dataset_rl_buffer.npz](../../imitation/data/processed/dataset_rl_buffer.meta.json#L2) | **Stale preloaded expert buffer (violates AGENTS.md Invariant #2):** 50% of every SAC batch uses pre-peaked, pre-proximity, pre-lane-penalty rewards. | Built `2026-07-17`; `max = 1.500`, `speed > 10 m/s` pays `+1.392/step` → explains `minQ = +179.5` at `10–15 m/s` and `+149` Q on vehicle crashes. |
| **B3** | [utils/replay_buffer.py:76-93](../../utils/replay_buffer.py#L76-L93) | **Expert buffer ignores saved `next_obs_*`:** hardcodes `next_idx = min(i + 1, expert_size - 1)` instead of reading `next_obs_*` from the `.npz`. | `89` unflagged episode-boundary teleports (`dones == 0` for all `175,797` rows). |
| **B4** | [utils/reward_compiler.py:22-23](../../utils/reward_compiler.py#L22-L23) | **`_lead_gap_from_presence` offline proximity bug:** slices `p[ego_row+1:, 4:6]` (omits col 6) and checks `corridor > 0.5` (matches walls `2` as cars!). | On `dataset_rl_buffer.npz`: **`17.81%` (`31,317` frames)** wall false-positives vs `13.59%` true NPCs; **`11.81%` (`20,760` frames)** col-6 NPCs missed. |
| **B5** | [CarlaEnv/ObservationAdaptors/ObjectSpeeds.py:44-64](../../CarlaEnv/ObservationAdaptors/ObjectSpeeds.py#L44-L64) | **1.0 m NPC-vs-wall grid shift & ego overwrite:** NPCs use `int((dy + 10) // 2)` without `+ cell_width/2`, shifting NPCs by half a cell vs wall cells `(j-5)*2`; an NPC at `dx ∈ [0,2), dy ∈ [0,2)` maps to `(12,5)` and is erased by `presence[12,5] = 9`. | Pure coordinate math mismatch between lines 45–52 and 71–72. |
| **B6** | [imitation/datasets/bc_dataset.py:170-187](../../imitation/datasets/bc_dataset.py#L170-L187) vs [CarlaEnv/env.py:233-262](../../CarlaEnv/env.py#L233-L262) | **Train/env action-processing divergence (frozen — see §5.2 Design Note):** `bc_dataset._process_actions_np` uses hard brake exclusivity (`b > 0.1`), while `CarlaEnv._process_action` uses `net = throttle - brake` + `0.05 < net < 0.13` floor; online SAC/AWAC/IQL store raw actions while offline SAC/AWAC preload runs `_process_actions_np`. | Directly interacts with SAC's `raw_brake ≈ 0.013` to break the `0.05` throttle floor on `28/28` episodes; `_process_actions_np` and `CarlaEnv._process_action` disagree on `89.99%` of eval steps. |
| **B7** | [imitation/build_dataset.py:471](../../imitation/build_dataset.py#L471), [515](../../imitation/build_dataset.py#L515) | **RL buffer builder drops all terminal crashes & leaves 92 unwritten trailing rows:** Pass 1 allocates `T` rows/episode (`175,797`), while Pass 2 clamps `valid_indices < len(mask) - 1` (`175,705`), leaving 92 trailing all-zero rows (`175,705..175,796`) and dropping `11/11` terminal crash frames (all occur at `t = T - 1`). | `dones == 1` count is `0 / 175,797` despite Pass B setting `DROP_TERMINATED = False`; last non-zero row is `175,704`. *(Pass A `dataset_bc_continuous.npz` has `0` trailing rows.)* |
| **B8** | `imitation/data/demos/map1_30car/` *(data hygiene)* | **86 archived `map1_30car_fast` duplicates copied into `demos/map1_30car/` on `2026-11-05 08:21`:** Running `rebuild_buffer.bat` as-is would contaminate both BC and RL datasets with older April 12–17 reckless high-speed demos (`mean 8.95 m/s`, `max 22.52 m/s`, `40.7%` crash rate vs `6.12 m/s` / `12.0%` in the 92 canonical April 22–23 demos). | `86/86` extra files in `demos/map1_30car/` are byte-for-byte SHA-256 identical to `imitation/data/archive/map1_30car_fast/`. |
| **B9** | [imitation/datasets/bc_dataset.py:183](../../imitation/datasets/bc_dataset.py#L183), [imitation/build_dataset.py:582](../../imitation/build_dataset.py#L582) | **`brake == 0.1` erasure + `float32(0.1)` phantom overlap penalty:** Manual demos have discrete `brake ∈ {0.0, 0.1, 1.0}`. In NumPy `float32`, `np.float32(0.1) > 0.1` is `False`, so `_process_actions_np` wipes `100%` of light-braking frames (`3,032` in BC, `3,143` in RL buffer = `92%` of braking). Simultaneously, Python `float(np.float32(0.1)) > 0.1` (`0.10000000149 > 0.1`) is `True`, charging `-0.5` `PENALTY_PEDAL_OVERLAP` on those zeroed-brake rows. | Verified on `map1_30car` (`N = 318,902`), `dataset_bc_continuous.npz`, and `dataset_rl_buffer.npz` (`-0.5000` reward drop on `b == 0.1, t > 0.1` frames). |
| **B10** | [imitation/build_dataset.py:401-418](../../imitation/build_dataset.py#L401-L418) | **Incomplete continuous-mode mirror augmentation (currently OFF):** `MIRROR_DATASET` is `False`, but if enabled: continuous `act_m[:, 2]` (steer) is never negated, `obs_ego_speed_y` is never negated, `obs_dist_left`/`obs_dist_right` are never swapped, and Convention B NPCs have a `100%` (+1 col) mirror error. | Source inspection + 10,000-point mirror-symmetry sweep (`100.0%` mismatch under Conv. B vs `0.0%` under Conv. A). |

### Category B — RL Design, Reward & Architecture Hypotheses (Discuss & Ablate One-at-a-Time)

*These are **not** all automatic "must-do" fixes — they involve trade-offs and require controlled training runs (`>10 min`) to verify attribution.*

1. **Actor BC-tether scaling (`USE_Q_NORM` vs `BC_PENALTY_FLOOR = 5.0`, `ACTOR_LR = 3e-5`, `ACTOR_UPDATE_EVERY = 10`):**
   * *Observation:* `q_norm ≈ 150` shrinks RL loss ~150× while `beta * bc_mse` stays unnormalized (`5..30`), keeping `|raw - bc| ≈ 0.003–0.005` after 1M steps.
   * *Candidate fixes to ablate:* scale `beta` to `O(0.05–0.2)` under `USE_Q_NORM`, or use **Q-filtered BC** (only apply `bc_mse` where `Q(s, a_BC) > Q(s, a_π)`), plus faster actor updates (`ACTOR_UPDATE_EVERY = 2`, `ACTOR_LR = 1e-4`).
2. **Braking & longitudinal action parameterization + entropy target:**
   * *Observation:* `0.18%` expert brake + boundary `tanh` saturation + `TARGET_ENTROPY_SCALE = 1.7` (`-5.1`) slams `log_std_throttle/brake` into `LOG_STD_MAX = -1.0` and keeps `executed_brake = 0` on 100% of steps.
   * *Candidate options:* (a) unified signed `accel ∈ [-1, 1]` (`[accel, steer]`, breaks 3-dim BC head directly unless mapped); **or** (b) keep 3-dim `[thr, brk, str]`, adjust `TARGET_ENTROPY_SCALE` (e.g. `1.0`), separate `log_std` head, and fix launch floor so `0.013` brake noise doesn't stall startup.
3. **Critic crash credit assignment & Twin-Q diversity:**
   * *Observation:* Crashes are `~0.03%` of sampled transitions, `smooth_l1_loss(beta=1.0)` clips `180`-pt TD errors to `1.0`, `PENALTY_TERMINAL_CRASH = -10.0` vs `V ≈ +220`, and Q1/Q2 share one `FeatureExtractor` (`|Q1 - Q2| ≈ 0.1`).
   * *Candidate options:* raise Huber `beta` (`20–50`) or use clipped MSE, add crash/pre-crash stratified sampling (or PER), decay `expert_ratio` (`0.5 → 0.1`), and optionally decouple Q1/Q2 `FeatureExtractor`s.
4. **Reward shaping (requires rebuilding `dataset_rl_buffer.npz`):**
   * *Candidate terms:* true negative overspeed penalty above `TARGET_SPEED_MS`; outer-lane road-edge clearance penalty (addressing the `0.52 m` curb-scrape blind spot); larger `PENALTY_TERMINAL_CRASH` (`-50`); TTC/closing-speed weighted proximity penalty.
5. **Observation upgrades (requires BC + SAC retrain):**
   * Full rotated 2D bounding-box NPC rasterization in `ObjectSpeeds.py` (fixes single-cell buses/trucks/ambulances).
   * Additional scalars: continuous left/right road-edge clearance (`m`) and 10 m / 20 m lookahead road curvature (already computed in [VehicleController.py:269-274](../../CarlaEnv/VehicleControl/VehicleController.py#L269-L274)).
6. **Eval & spawn hygiene:**
   * Increase in-training `EVAL_EPISODES` (`10 → 20–30`) with fixed seeds to stop lucky-draw `best_model.pt` selection.
   * Reject ego spawn points within `< 12 m` of spawned NPCs in [EgoVehicleSpawner.py](../../CarlaEnv/ObjectSpawn/EgoVehicleSpawner.py) to eliminate the `2/30` spawn artifacts.

---

## 4. Recommended Workflow: Test First → Fix Bugs Only → Ablate One Knob at a Time

1. **Step 1 — Write & run informative software/CARLA tests in `tests/` (read-only against production code):**
   * **Tier A (offline, `< 20 s`):**
     * `tests/test_sac_mechanics.py` — warmup target sync, BC weight loading & resume anchor integrity, `save/load` round-trip, tanh/entropy finiteness, synthetic 1-step toy MDP gradient/movement check.
     * `tests/test_obs_and_action_parity.py` — `BCDatasetContinuous` vs `CarlaObsWrapper` parity, `compute_spatial_distances` parity across modules, `_process_action` vs `_process_actions_np` parity, mirror augmentation checks.
     * `tests/test_reward_and_buffer.py` — `compile_reward` `info` vs `obs` & `tensor` vs `numpy` parity, `SACReplayBuffer.load_offline_dataset` `next_obs` boundary test, `dataset_rl_buffer.npz` reward-freshness & distribution audit.
     * `tests/test_bev_geometry.py` — `ObjectSpeeds.py` NPC-vs-wall binning alignment & `(12, 5)` overwrite check, `map1.xodr` lane geometry sanity.
   * **Tier B (live CARLA, `~1–2 min`, auto-skips if server unreachable, isolated from `experiments/`):**
     * `tests/test_live_carla_sanity.py` — throttle launch curve & braking deceleration ground truth, live BEV vs ground-truth NPC placement, 15-reset spawn-artifact check, 300-step live `info`-vs-`obs` reward parity, seed determinism.
2. **Step 2 — Fix only agreed Category A bugs** until Tier A + Tier B pass 100%, then lock a clean baseline run.
3. **Step 3 — Run controlled one-factor-at-a-time experiments** for agreed Category B changes, always comparing on the same 30 deterministic seeds via `rl/sac/evaluate_sac.py --compare_with` + `diagnostics/report.md`.

---

## 5. Independent Deep-Audit Addendum (2026-12-16)

Follow-up verification of BEV geometry, action semantics, and `dataset_rl_buffer.npz` provenance surfaced four critical notes to keep in mind before executing Step 2:

### 5.1 Canonical BEV Convention Decision (Convention A — Cell-Centered)
* **Verified via `carla.Transform` (6 yaw angles) and `pythonDraft` (`LaneDetector.py`):** Continuous world↔ego rotation in `ObjectSpeeds.py` is exact (`+dx` ahead, `+dy` right), and `pythonDraft` uses a symmetric ego-centered frame (`-` left, `+` right).
* **Canonical target:** Cell `(i, j)` centered at `((i - 12)·2, (j - 5)·2)` m, covering `dx ∈ [-25, +25)` m, `dy ∈ [-11, +11)` m, ego centered at `(12, 5)`. Fix `ObjectSpeeds.py` (`+ cell/2` with `math.floor`), `CarlaEnv/env.py` debug box (`[-25, +25) × [-11, +11)`), and `_lead_gap_from_presence` (`cols 4:7`, `corridor == 1`).
* **Retraining impact:** Existing 92 raw demos store pre-rasterized grids (not raw NPC coordinates), so retraining BC on existing demos will not change NPC alignment. Walls and road scalars are already Convention A. **Plan:** Switch live env to Convention A → run a 30-seed A/B eval of the May 3 BC checkpoint → retrain SAC (online rollouts will be true Convention A) → schedule fresh demo recording + BC retrain for the next data/observation cycle.

### 5.2 Technical-Debt / Design Note — Action Processing Contract (Frozen for Now)
* **Status:** Intentionally **not** modified yet (frozen while building the baseline test suite to avoid confounding comparisons).
* **Verified mismatch:** Online SAC (`train_sac.py:692`), Phase-2 AWAC (`train_awac.py:359`), and Offline IQL (`train_iql.py:62` + `imitation_controller.py:171`) all store **raw policy-space actions** before `CarlaEnv._process_action`. By contrast, offline SAC/AWAC preloading (`replay_buffer.py:55`) routes `dataset_rl_buffer.npz` through `BCDatasetContinuous` → `_process_actions_np`, mutating stored CARLA controls and erasing 100% of `brake == 0.1` light-braking frames (**B9**).
* **Target architecture when ready:** Unify action processing at the environment boundary (`CarlaEnv._process_action`) as part of deterministic transition dynamics `P(s' | s, a_raw)`. Decouple `SACReplayBuffer.load_offline_dataset` from `_process_actions_np` (`process_actions=False`), fix the `float32(0.1)` overlap threshold in `reward_compiler.py`, and fix BC's `b > 0.1` light-braking erasure (or ablate 2-dim `[accel, steer]` in Category B).

### 5.3 Provenance of `dataset_rl_buffer.npz` & Pre-Rebuild Safety Gate
* **Exact provenance:** Built `2026-07-17 12:04:11` — **2 min 52 s** before `experiments/rl/sac/2026-07-17_12-07-03_Mani` — from the exact **92 canonical April 22–23 demos** (same 92 files that trained the May 3 BC checkpoint, `92/92` row-for-row match). Its stored rewards match `2026-07-17_12-07-03_Mani/config.json` (`PENALTY_PROXIMITY = 0.0`, `WEIGHT_CENTERING = 0.3`, `PENALTY_STALLING = -0.5`, `PENALTY_LANE_INVASION = 0.0`, saturating progress) to `< 10⁻⁵`.
* **Pre-rebuild gate (CRITICAL):** Before running `scripts/rebuild_buffer.bat`, (1) **remove the 86 duplicate `map1_30car_fast` copies** (`mtime = 2026-11-05 08:21`) from `imitation/data/demos/map1_30car/` (they remain preserved in `imitation/data/archive/map1_30car_fast/`), and (2) fix **B3** (`replay_buffer.py` `next_obs`), **B4** (`_lead_gap_from_presence`), and **B7** (`build_dataset.py:515` terminal-frame retention + zero trailing rows).
