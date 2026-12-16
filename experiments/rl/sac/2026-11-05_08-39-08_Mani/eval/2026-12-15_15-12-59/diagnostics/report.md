# Evaluation Diagnostic Report — `2026-11-05_08-39-08_Mani / 2026-12-15_15-12-59`

- **Telemetry mode:** `full` | **Algorithm:** `sac` | **Git commit:** `c5ba46e`
- **Model:** `C:\carla\Carla-Integration-Modules\experiments\rl\sac\2026-11-05_08-39-08_Mani\models\best_model.pt`
- **Policy perception reminder:** Policy acts on ground-truth **25×11 ego-centric BEV grid + 8 scalars** (NOT camera RGB). Target speed = `6.0 m/s`.

## Executive KPIs

| Metric | Value |
|---|---|
| Episodes | 30 (9 survived, 19 policy crashes, 2 spawn artifacts) |
| Survival rate | **9/30 (30.0%)** — **9/28 (32.1%)** excl. spawns |
| Return (mean ± std) | `1208.0 ± 856.7` (min `-10.0`, max `2394.8`) |
| Length (mean ± std) | `1161.7 ± 718.6` steps |
| Raw videos total | `67.8 MB` → compact reels: `crash_reel.mp4` (2.4 MB), `baseline_reel.mp4` (1.12 MB) |

## Strong Points

- **Survival:** 9/30 episodes reached the cap (32.1% excluding 2 spawn artifact(s)). Top runs: Ep 24 (2394.8), Ep 09 (2392.7), Ep 16 (2316.7).
- **Survivor driving quality:** mean speed `4.52 m/s` (target `6.0`), mean |lane offset| `0.51 m`, handled `195` close-proximity steps (<10 m) without crashing.

## Weak Points & Failure Clusters

- **Primary policy failure mode:** `low_speed_static` (13/19 policy crashes — 68%).
- **Overspeeding into static objects:** 2/15 static crashes occurred above `7.8 m/s` (1.3× target `6.0`): Ep 07 (10.54 m/s), Ep 21 (9.63 m/s).
- **Pre-crash 2 s control signature:** No meaningful brake (`>0.15`) was applied in **19/19** policy crashes (mean 2 s throttle `0.31`).
- **SAC vs. BC anchor divergence:** Mean L2 action diff in final 2 s before crash was `0.014` vs. overall episode average `0.013`.
- **Repeating map crash hotspots (r=15 m):** `(94.9, -1.3)` (3×: Ep 13,18,28); `(-55.2, -43.7)` (2×: Ep 6,10); `(124.1, 44.1)` (2×: Ep 15,23); `(-31.5, -46.9)` (2×: Ep 20,25).
- **Low-return survivor:** Ep 02 survived all 2000 steps but scored `1616.1` vs. survivor median `2275.8` — main point losses vs Ep 24: `reward_progress` (-459), `penalty_stall` (-400).
- **Environment spawn artifacts (excluded from policy crash counts):** 2 episode(s) — Ep 04 (step 11), Ep 29 (step 2).

### Failure Cluster Breakdown

| Cluster | Count | Episodes | Cards |
|---|---:|---|---|
| `high_speed_static` (High-Speed Static Crash) | 2 | Ep 07, Ep 21 | [Ep 07](cards/ep_007_crash.jpg), [Ep 21](cards/ep_021_crash.jpg) |
| `low_speed_static` (Low-Speed Static Crash) | 13 | Ep 01, Ep 03, Ep 06, Ep 08, Ep 10, Ep 12, Ep 13, Ep 15, Ep 23, Ep 25, Ep 26, Ep 27, Ep 28 | [Ep 01](cards/ep_001_crash.jpg), [Ep 03](cards/ep_003_crash.jpg), [Ep 06](cards/ep_006_crash.jpg), [Ep 08](cards/ep_008_crash.jpg), [Ep 10](cards/ep_010_crash.jpg), [Ep 12](cards/ep_012_crash.jpg), [Ep 13](cards/ep_013_crash.jpg), [Ep 15](cards/ep_015_crash.jpg), [Ep 23](cards/ep_023_crash.jpg), [Ep 25](cards/ep_025_crash.jpg), [Ep 26](cards/ep_026_crash.jpg), [Ep 27](cards/ep_027_crash.jpg), [Ep 28](cards/ep_028_crash.jpg) |
| `vehicle_front` (Front Vehicle Collision) | 4 | Ep 11, Ep 18, Ep 19, Ep 20 | [Ep 11](cards/ep_011_crash.jpg), [Ep 18](cards/ep_018_crash.jpg), [Ep 19](cards/ep_019_crash.jpg), [Ep 20](cards/ep_020_crash.jpg) |
| `spawn_artifact` (Spawn Artifact) | 2 | Ep 04, Ep 29 | — |

## Visual Artifacts (Inspect in This Order)

1. **[map_heatmap.png](map_heatmap.png)** — Top-down OpenDRIVE road map, trajectories, crash pins & hotspots.
2. **[crash_reel.mp4](crash_reel.mp4)** (`2.4 MB`) — Final 10 s of all policy crashes grouped by cluster.
3. **[baseline_reel.mp4](baseline_reel.mp4)** (`1.12 MB`) — 3× timelapse of top survivors + lowest-return survivor.
4. **Crash / Anomaly Cards (`cards/`)** — 20 high-resolution X-Ray storyboards (~250 KB each).
5. **Per-step telemetry (`../telemetry/episode_XXX.npz`)** — Query quantitatively in Python to verify hypotheses.

## Per-Episode Table

| Ep | Len | Return | Cluster | Crash Speed | Location (x, y) | Other / Side / Curv | Card |
|---:|---:|---:|---|---:|---|---|---|
| 01 | 1040 | 836.9 | `low_speed_static` | 5.05 | (230.2, -2.2) | static.unknown, side=center, curv=0.0d | [card](cards/ep_001_crash.jpg) |
| 02 | 2000 | 1616.1 | `survived` | — | — | — | [card](cards/ep_002_low_return.jpg) |
| 03 | 1640 | 1905.3 | `low_speed_static` | 5.94 | (95.0, 67.3) | static.unknown, side=center, curv=0.0d | [card](cards/ep_003_crash.jpg) |
| 04 | 11 | -7.1 | `spawn_artifact` | 0.20 | (3.9, -34.4) | vehicle.tesla.cybertruck, side=center, curv=44.6d | — |
| 05 | 2000 | 2226.8 | `survived` | — | — | — | — |
| 06 | 138 | 124.6 | `low_speed_static` | 5.85 | (-50.4, -44.3) | static.unknown, side=right, curv=11.7d | [card](cards/ep_006_crash.jpg) |
| 07 | 663 | 632.9 | `high_speed_static` | 10.54 | (-36.0, 73.7) | static.unknown, side=right, curv=0.0d | [card](cards/ep_007_crash.jpg) |
| 08 | 1421 | 1467.7 | `low_speed_static` | 6.37 | (30.0, 12.1) | static.unknown, side=right, curv=0.0d | [card](cards/ep_008_crash.jpg) |
| 09 | 2000 | 2392.7 | `survived` | — | — | — | — |
| 10 | 1462 | 1499.3 | `low_speed_static` | 7.22 | (-60.0, -43.1) | static.unknown, side=center, curv=0.0d | [card](cards/ep_010_crash.jpg) |
| 11 | 1261 | 1453.8 | `vehicle_front` | 4.92 | (4.2, -30.7) | vehicle.carlamotors.carlacola, side=left, curv=38.3d | [card](cards/ep_011_crash.jpg) |
| 12 | 813 | 67.3 | `low_speed_static` | 3.03 | (-93.8, -31.3) | static.unknown, side=left, curv=0.0d | [card](cards/ep_012_crash.jpg) |
| 13 | 875 | 1007.4 | `low_speed_static` | 4.99 | (94.1, 3.0) | static.unknown, side=right, curv=-45.2d | [card](cards/ep_013_crash.jpg) |
| 14 | 2000 | 2124.4 | `survived` | — | — | — | — |
| 15 | 217 | 222.6 | `low_speed_static` | 6.38 | (125.0, 43.4) | static.unknown, side=center, curv=-0.5d | [card](cards/ep_015_crash.jpg) |
| 16 | 2000 | 2316.7 | `survived` | — | — | — | — |
| 17 | 2000 | 2286.0 | `survived` | — | — | — | — |
| 18 | 1182 | 1191.1 | `vehicle_front` | 4.59 | (98.8, -7.3) | vehicle.ford.ambulance, side=center, curv=-8.7d | [card](cards/ep_018_crash.jpg) |
| 19 | 616 | 658.2 | `vehicle_front` | 5.33 | (59.6, 14.7) | vehicle.seat.leon, side=right, curv=-0.3d | [card](cards/ep_019_crash.jpg) |
| 20 | 893 | 787.5 | `vehicle_front` | 5.59 | (-34.8, -51.5) | vehicle.yamaha.yzf, side=left, curv=0.0d | [card](cards/ep_020_crash.jpg) |
| 21 | 719 | 701.9 | `high_speed_static` | 9.63 | (11.9, 6.7) | static.unknown, side=left, curv=0.0d | [card](cards/ep_021_crash.jpg) |
| 22 | 2000 | 2275.8 | `survived` | — | — | — | — |
| 23 | 1613 | 1865.3 | `low_speed_static` | 6.17 | (123.2, 44.9) | static.unknown, side=center, curv=0.0d | [card](cards/ep_023_crash.jpg) |
| 24 | 2000 | 2394.8 | `survived` | — | — | — | — |
| 25 | 120 | 85.6 | `low_speed_static` | 5.33 | (-28.2, -42.3) | static.unknown, side=right, curv=0.0d | [card](cards/ep_025_crash.jpg) |
| 26 | 354 | 124.5 | `low_speed_static` | 2.90 | (12.9, -13.2) | static.unknown, side=left, curv=0.0d | [card](cards/ep_026_crash.jpg) |
| 27 | 180 | 76.7 | `low_speed_static` | 1.84 | (220.7, 67.7) | static.unknown, side=left, curv=9.8d | [card](cards/ep_027_crash.jpg) |
| 28 | 1632 | 1879.5 | `low_speed_static` | 3.64 | (91.8, 0.3) | static.unknown, side=center, curv=-45.2d | [card](cards/ep_028_crash.jpg) |
| 29 | 2 | -10.0 | `spawn_artifact` | 0.98 | (-12.8, 80.4) | vehicle.lincoln.mkz_2020, side=center, curv=-51.4d | — |
| 30 | 2000 | 2035.2 | `survived` | — | — | — | — |
