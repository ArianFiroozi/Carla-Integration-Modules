# Evaluation Diagnostic Report — `2026-11-05_08-39-08_Mani / 2026-11-06_15-12-57`

- **Telemetry mode:** `legacy` | **Algorithm:** `sac`
- **Model:** `experiments\rl\sac\2026-11-05_08-39-08_Mani\models\best_model.pt`
- **Policy perception reminder:** Policy acts on ground-truth **25×11 ego-centric BEV grid + 8 scalars** (NOT camera RGB). Target speed = `6.0 m/s`.

## Executive KPIs

| Metric | Value |
|---|---|
| Episodes | 30 (9 survived, 19 policy crashes, 2 spawn artifacts) |
| Survival rate | **9/30 (30.0%)** — **9/28 (32.1%)** excl. spawns |
| Return (mean ± std) | `1210.1 ± 858.1` (min `-10.0`, max `2397.2`) |
| Length (mean ± std) | `1170.0 ± 726.3` steps |
| Raw videos total | `309.1 MB` → compact reels: `crash_reel.mp4` (2.89 MB), `baseline_reel.mp4` (1.63 MB) |

## Strong Points

- **Survival:** 9/30 episodes reached the cap (32.1% excluding 2 spawn artifact(s)). Top runs: Ep 09 (2397.2), Ep 24 (2394.9), Ep 18 (2344.8).

## Weak Points & Failure Clusters

- **Primary policy failure mode:** `low_speed_static` (12/19 policy crashes — 63%).
- **Overspeeding into static objects:** 4/16 static crashes occurred above `7.8 m/s` (1.3× target `6.0`): Ep 05 (10.44 m/s), Ep 07 (11.61 m/s), Ep 21 (9.63 m/s), Ep 28 (8.31 m/s).
- **Repeating map crash hotspots (r=15 m):** `(-25.1, 74.1)` (2×: Ep 5,7); `(54.1, 17.1)` (2×: Ep 11,19); `(124.1, 44.1)` (2×: Ep 15,23); `(104.9, -5.3)` (2×: Ep 22,28).
- **Low-return survivor:** Ep 02 survived all 2000 steps but scored `1616.1` vs. survivor median `2202.8`.
- **Environment spawn artifacts (excluded from policy crash counts):** 2 episode(s) — Ep 04 (step 11), Ep 29 (step 2).

### Failure Cluster Breakdown

| Cluster | Count | Episodes | Cards |
|---|---:|---|---|
| `high_speed_static` (High-Speed Static Crash) | 4 | Ep 05, Ep 07, Ep 21, Ep 28 | [Ep 05](cards/ep_005_crash.jpg), [Ep 07](cards/ep_007_crash.jpg), [Ep 21](cards/ep_021_crash.jpg), [Ep 28](cards/ep_028_crash.jpg) |
| `low_speed_static` (Low-Speed Static Crash) | 12 | Ep 01, Ep 06, Ep 10, Ep 11, Ep 12, Ep 15, Ep 22, Ep 23, Ep 25, Ep 26, Ep 27, Ep 30 | [Ep 01](cards/ep_001_crash.jpg), [Ep 06](cards/ep_006_crash.jpg), [Ep 10](cards/ep_010_crash.jpg), [Ep 11](cards/ep_011_crash.jpg), [Ep 12](cards/ep_012_crash.jpg), [Ep 15](cards/ep_015_crash.jpg), [Ep 22](cards/ep_022_crash.jpg), [Ep 23](cards/ep_023_crash.jpg), [Ep 25](cards/ep_025_crash.jpg), [Ep 26](cards/ep_026_crash.jpg), [Ep 27](cards/ep_027_crash.jpg), [Ep 30](cards/ep_030_crash.jpg) |
| `vehicle_front` (Front Vehicle Collision) | 2 | Ep 08, Ep 19 | [Ep 08](cards/ep_008_crash.jpg), [Ep 19](cards/ep_019_crash.jpg) |
| `off_map_fall` (Off-Map Fall) | 1 | Ep 13 | [Ep 13](cards/ep_013_crash.jpg) |
| `spawn_artifact` (Spawn Artifact) | 2 | Ep 04, Ep 29 | — |

## Visual Artifacts (Inspect in This Order)

1. **[map_heatmap.png](map_heatmap.png)** — Top-down OpenDRIVE road map, trajectories, crash pins & hotspots.
2. **[crash_reel.mp4](crash_reel.mp4)** (`2.89 MB`) — Final 10 s of all policy crashes grouped by cluster.
3. **[baseline_reel.mp4](baseline_reel.mp4)** (`1.63 MB`) — 3× timelapse of top survivors + lowest-return survivor.
4. **Crash / Anomaly Cards (`cards/`)** — 20 high-resolution X-Ray storyboards (~250 KB each).

## Per-Episode Table

| Ep | Len | Return | Cluster | Crash Speed | Location (x, y) | Other / Side / Curv | Card |
|---:|---:|---:|---|---:|---|---|---|
| 01 | 1193 | 1011.4 | `low_speed_static` | 3.30 | (245.3, 7.0) | static.unknown | [card](cards/ep_001_crash.jpg) |
| 02 | 2000 | 1616.1 | `survived` | — | — | — | [card](cards/ep_002_low_return.jpg) |
| 03 | 2000 | 2336.9 | `survived` | — | — | — | — |
| 04 | 11 | -7.1 | `spawn_artifact` | 0.20 | (3.9, -34.4) | vehicle.tesla.cybertruck | — |
| 05 | 711 | 798.6 | `high_speed_static` | 10.44 | (-30.6, 73.7) | static.unknown | [card](cards/ep_005_crash.jpg) |
| 06 | 138 | 124.6 | `low_speed_static` | 5.85 | (-50.4, -44.3) | static.unknown | [card](cards/ep_006_crash.jpg) |
| 07 | 623 | 597.9 | `high_speed_static` | 11.61 | (-19.6, 74.4) | static.unknown | [card](cards/ep_007_crash.jpg) |
| 08 | 1415 | 1267.2 | `vehicle_front` | 5.06 | (4.2, -34.0) | vehicle.carlamotors.carlacola | [card](cards/ep_008_crash.jpg) |
| 09 | 2000 | 2397.2 | `survived` | — | — | — | — |
| 10 | 1381 | 1381.8 | `low_speed_static` | 6.77 | (-77.0, -35.2) | static.unknown | [card](cards/ep_010_crash.jpg) |
| 11 | 1785 | 2029.3 | `low_speed_static` | 7.78 | (59.7, 18.4) | static.unknown | [card](cards/ep_011_crash.jpg) |
| 12 | 813 | 67.3 | `low_speed_static` | 3.03 | (-93.8, -31.3) | static.unknown | [card](cards/ep_012_crash.jpg) |
| 13 | 943 | 1068.9 | `off_map_fall` | — | — | off_map_fall | [card](cards/ep_013_crash.jpg) |
| 14 | 2000 | 2113.6 | `survived` | — | — | — | — |
| 15 | 217 | 222.6 | `low_speed_static` | 6.38 | (125.0, 43.4) | static.unknown | [card](cards/ep_015_crash.jpg) |
| 16 | 2000 | 2150.0 | `survived` | — | — | — | — |
| 17 | 2000 | 2202.8 | `survived` | — | — | — | — |
| 18 | 2000 | 2344.8 | `survived` | — | — | — | — |
| 19 | 570 | 593.8 | `vehicle_front` | 5.62 | (48.5, 15.8) | vehicle.seat.leon | [card](cards/ep_019_crash.jpg) |
| 20 | 2000 | 2146.5 | `survived` | — | — | — | — |
| 21 | 719 | 701.9 | `high_speed_static` | 9.63 | (11.9, 6.7) | static.unknown | [card](cards/ep_021_crash.jpg) |
| 22 | 1313 | 1323.4 | `low_speed_static` | 5.83 | (105.3, -6.9) | static.unknown | [card](cards/ep_022_crash.jpg) |
| 23 | 1613 | 1865.3 | `low_speed_static` | 6.17 | (123.2, 44.9) | static.unknown | [card](cards/ep_023_crash.jpg) |
| 24 | 2000 | 2394.9 | `survived` | — | — | — | — |
| 25 | 120 | 85.6 | `low_speed_static` | 5.33 | (-28.2, -42.3) | static.unknown | [card](cards/ep_025_crash.jpg) |
| 26 | 354 | 124.5 | `low_speed_static` | 2.90 | (12.9, -13.2) | static.unknown | [card](cards/ep_026_crash.jpg) |
| 27 | 180 | 76.7 | `low_speed_static` | 1.84 | (220.7, 67.7) | static.unknown | [card](cards/ep_027_crash.jpg) |
| 28 | 1611 | 1841.7 | `high_speed_static` | 8.31 | (104.5, -3.7) | static.unknown | [card](cards/ep_028_crash.jpg) |
| 29 | 2 | -10.0 | `spawn_artifact` | 0.98 | (-12.8, 80.4) | vehicle.lincoln.mkz_2020 | — |
| 30 | 1389 | 1434.8 | `low_speed_static` | 5.76 | (168.8, -47.1) | static.unknown | [card](cards/ep_030_crash.jpg) |
