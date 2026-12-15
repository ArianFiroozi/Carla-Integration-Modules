"""
Offline unit and end-to-end integration tests for the agent-friendly diagnostics stack.
Requires NO running CARLA server and leaves `experiments/` untouched.

Run from repo root:
    python -m unittest tests/test_diagnostics_pipeline.py -v
"""

import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from config import general_config
from utils.hud_renderer import (
    HudFrameData,
    render_bev_panel,
    render_hud_frame,
    render_standalone_dashboard,
)
from utils.eval_recorder import (
    EpisodeTelemetryRecorder,
    FFmpegVideoRecorder,
    REWARD_METRIC_KEYS,
    parse_video_res,
    raw_spatial_flrb,
)
from utils.reward_compiler import compile_reward
from scripts.diagnose_eval import generate_diagnostics, parse_xodr_roads


def _make_synthetic_presence(npc_ahead_row: int = 18) -> np.ndarray:
    grid = np.zeros((25, 11), dtype=np.uint8)
    grid[:, 0:2] = 2      # left wall / off-road
    grid[:, 9:11] = 2     # right wall / off-road
    grid[12, 5] = 9       # ego
    if 0 <= npc_ahead_row < 25:
        grid[npc_ahead_row, 5] = 1  # lead NPC
    grid[14, 3] = 1       # left-lane NPC
    return grid


def _make_synthetic_info(
    step: int,
    speed: float,
    x: float,
    y: float,
    lane_offset: float = 0.2,
    lead_gap: float = 20.0,
    lane_inv: int = 0,
    pedal_overlap: int = 0,
    terminal: int = 0,
) -> dict:
    return {
        "velocity_x": speed,
        "velocity_y": 0.0,
        "velocity_z": 0.0,
        "road_forward_x": 1.0,
        "road_forward_y": 0.0,
        "car_forward_x": 1.0,
        "car_forward_y": 0.0,
        "car_forward_z": 0.0,
        "vehicle_loc_x": x,
        "vehicle_loc_y": y,
        "lane_center_x": x,
        "lane_center_y": y - lane_offset,
        "steer_change": 0.03,
        "throttle_change": 0.02,
        "is_pedal_overlap": pedal_overlap,
        "is_lane_invaded": lane_inv,
        "is_terminal_crash": terminal,
        "lead_gap_m": lead_gap,
    }


class TestDiagnosticsPipelineOffline(unittest.TestCase):
    def test_parse_video_res(self):
        self.assertEqual(parse_video_res("960x540"), (960, 540))
        self.assertEqual(parse_video_res("961x541"), (960, 540))  # even enforcement for yuv420p
        self.assertEqual(parse_video_res("invalid", default=(640, 360)), (640, 360))

    def test_raw_spatial_flrb_ordering(self):
        grid = np.zeros((25, 11), dtype=np.uint8)
        grid[12, 5] = 9
        grid[15, 5] = 1  # 3 cells ahead
        grid[12, 2] = 2  # 3 cells left
        grid[12, 7] = 2  # 2 cells right
        grid[8, 5] = 1   # 4 cells back
        flrb = raw_spatial_flrb(grid)
        self.assertIsNotNone(flrb)
        self.assertEqual(flrb.tolist(), [3.0, 3.0, 2.0, 4.0])

    def test_hud_renderer_and_bev_panel(self):
        presence = _make_synthetic_presence()
        sx = np.zeros((25, 11), dtype=np.float32)
        sy = np.zeros((25, 11), dtype=np.float32)
        sx[18, 5] = 5.0
        sy[14, 3] = -1.5

        bev = render_bev_panel(presence, speed_x=sx, speed_y=sy, spatial_dists=[6, 3, 4, 10])
        self.assertEqual(bev.ndim, 3)
        self.assertEqual(bev.shape[2], 3)

        frame = np.full((540, 960, 3), 90, dtype=np.uint8)
        td_inset = np.full((240, 240, 3), 140, dtype=np.uint8)
        hud = HudFrameData(
            episode_idx=7,
            step=120,
            max_steps=2000,
            speed_ms=10.5,
            target_speed_ms=6.0,
            raw_action=[0.85, 0.25, -0.35],
            executed_action=[0.60, 0.0, -0.35],
            reward_total=-0.42,
            cumulative_return=188.4,
            reward_metrics={
                "reward_progress": 0.25,
                "penalty_proximity": -0.45,
                "penalty_pedals": -0.5,
                "penalty_lane": -0.5,
            },
            lane_offset_m=1.1,
            lane_angle_rad=-0.12,
            lead_gap_m=5.5,
            spatial_dists=[6, 3, 4, 10],
            presence=presence,
            speed_x=sx,
            speed_y=sy,
            q1=112.4,
            q2=94.1,
            action_std=[0.11, 0.08, 0.14],
            bc_action=[0.20, 0.55, 0.25],
            top_down_bgr=td_inset,
        )

        out = render_hud_frame(frame, hud, show_hud=True, show_bev=True)
        self.assertEqual(out.shape, frame.shape)
        self.assertGreater(float(np.abs(out.astype(np.int32) - frame.astype(np.int32)).mean()), 5.0)

        dash = render_standalone_dashboard(hud)
        self.assertEqual(dash.shape, (400, 620, 3))

    def test_ffmpeg_h264_recorder(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_mp4 = Path(tmp) / "clip.mp4"
            rec = FFmpegVideoRecorder(out_mp4, fps=20, crf=25, show_hud=True, show_bev=True)
            presence = _make_synthetic_presence()
            for t in range(30):
                frame = np.full((540, 960, 3), (40 + t, 60, 80), dtype=np.uint8)
                hud = HudFrameData(
                    episode_idx=1,
                    step=t + 1,
                    max_steps=30,
                    speed_ms=6.0,
                    raw_action=[0.5, 0.0, 0.1],
                    executed_action=[0.5, 0.0, 0.1],
                    presence=presence,
                )
                rec.write_bgr_frame(frame, hud_data=hud)
            rec.release()

            self.assertTrue(out_mp4.exists())
            self.assertGreater(out_mp4.stat().st_size, 1000)

            cap = cv2.VideoCapture(str(out_mp4))
            self.assertTrue(cap.isOpened())
            self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 30)
            self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), 960)
            self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), 540)
            fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
            codec = "".join(chr((fourcc >> (8 * i)) & 0xFF) for i in range(4)).lower()
            cap.release()
            self.assertIn(codec, ("avc1", "h264", "x264"))

    def test_xodr_offline_parser(self):
        map_path = REPO_ROOT / "CarlaEnv" / "LoadOpenDrive2" / "map1.xodr"
        if not map_path.exists():
            self.skipTest("map1.xodr not present")
        roads = parse_xodr_roads(map_path)
        self.assertGreaterEqual(len(roads), 50)
        for r in roads:
            self.assertGreaterEqual(len(r["x"]), 2)
            self.assertEqual(len(r["x"]), len(r["y"]))

    def test_full_telemetry_diagnose_eval_end_to_end(self):
        """
        End-to-end synthetic 4-episode eval folder covering:
          - Ep 01: Strong survivor
          - Ep 02: Low-return stalled survivor (anomaly)
          - Ep 03: High-speed at_fault_static crash with SAC-vs-BC steer divergence & no braking
          - Ep 04: Spawn collision at step 2 (excluded from policy crash counts)
        """
        with tempfile.TemporaryDirectory() as tmp:
            eval_dir = Path(tmp) / "fake_exp" / "eval" / "2026-12-14_test"
            (eval_dir / "videos").mkdir(parents=True)
            (eval_dir / "telemetry").mkdir(parents=True)
            with open(eval_dir.parent.parent / "config.json", "w") as f:
                json.dump({"TARGET_SPEED_MS": 6.0}, f)

            scenarios = [
                # (ep_num, steps, speed, end_reason, col_dict, is_stalled)
                (1, 140, 6.0, "truncated", None, False),
                (2, 140, 0.5, "truncated", None, True),
                (
                    3,
                    140,
                    10.8,
                    "terminated",
                    {
                        "verdict": "at_fault_static",
                        "other_type": "static.unknown",
                        "ego_speed_ms": 10.8,
                        "loc_x": 105.0,
                        "loc_y": -5.0,
                        "loc_z": 0.1,
                        "yaw_deg": 12.0,
                        "lane_offset_m": 2.4,
                        "lateral_side": "right",
                        "road_curvature_deg_10m": 18.5,
                        "step": 140,
                        "is_spawn_artifact": False,
                    },
                    False,
                ),
                (
                    4,
                    2,
                    0.3,
                    "terminated",
                    {
                        "verdict": "side_contact",
                        "other_type": "vehicle.lincoln.mkz_2020",
                        "ego_speed_ms": 0.3,
                        "loc_x": -12.0,
                        "loc_y": 80.0,
                        "step": 2,
                        "is_spawn_artifact": True,
                    },
                    False,
                ),
            ]

            for ep_num, n_steps, base_spd, end_reason, col, stalled in scenarios:
                tel = EpisodeTelemetryRecorder(target_speed_ms=6.0)
                rec = FFmpegVideoRecorder(eval_dir / "videos" / f"episode_{ep_num:03d}.mp4", fps=20, crf=28)
                cum_ret = 0.0
                for t in range(n_steps):
                    term = 1 if (end_reason == "terminated" and t == n_steps - 1) else 0
                    spd = base_spd + 0.3 * math.sin(t * 0.1)
                    x = -20.0 + t * spd * 0.05
                    y = 10.0 + (2.5 * (t / max(1, n_steps)) if ep_num == 3 else 0.0)
                    lat = 0.15 if ep_num != 3 else 2.4 * (t / max(1, n_steps))
                    raw_a = np.array([0.8 if not stalled else 0.02, 0.0, 0.25 if ep_num == 3 else 0.0], dtype=np.float32)
                    bc_a = np.array([0.2, 0.4, -0.35] if ep_num == 3 else [0.5, 0.0, 0.0], dtype=np.float32)
                    info = _make_synthetic_info(t + 1, spd, x, y, lane_offset=lat, terminal=term)
                    rew, r_metrics = compile_reward(info, general_config, is_tensor=False)
                    cum_ret += rew
                    pres = _make_synthetic_presence(npc_ahead_row=16 if t % 2 == 0 else 18)
                    obs = {
                        "presence": pres,
                        "ego_speed_x": np.array([spd], dtype=np.float32),
                        "ego_speed_y": np.array([0.0], dtype=np.float32),
                        "ego_in_lane_position_x": np.array([lat], dtype=np.float32),
                        "lane_angle": np.array([0.05], dtype=np.float32),
                    }
                    internals = {
                        "q1": 120.0 - (0.5 * t if ep_num == 3 else 0.0),
                        "q2": 115.0 - (0.7 * t if ep_num == 3 else 0.0),
                        "action_std": np.array([0.11, 0.09, 0.13], dtype=np.float32),
                        "bc_action": bc_a,
                    }
                    flrb = raw_spatial_flrb(pres)
                    tel.record_step(
                        step=t + 1, obs=obs, info=info, raw_action=raw_a, executed_action=raw_a,
                        reward_total=rew, reward_metrics=r_metrics, spatial_dists=flrb, internals=internals,
                    )
                    fr = np.full((360, 640, 3), (35, 45 + (ep_num * 20), 60), dtype=np.uint8)
                    hud = HudFrameData(
                        episode_idx=ep_num, step=t + 1, max_steps=n_steps, speed_ms=spd,
                        raw_action=raw_a, executed_action=raw_a, reward_total=rew,
                        cumulative_return=cum_ret, reward_metrics=r_metrics, presence=pres,
                        q1=internals["q1"], q2=internals["q2"], bc_action=bc_a,
                    )
                    rec.write_bgr_frame(fr, hud_data=hud)
                rec.release()
                npz_path = tel.save_npz(eval_dir / "telemetry" / f"episode_{ep_num:03d}.npz")

                # Verify .npz schema on episode 3
                if ep_num == 3:
                    with np.load(str(npz_path)) as z:
                        for req_key in ("step", "x", "y", "speed_ms", "raw_action", "executed_action",
                                        "presence", "q1", "q2", "q_diff", "action_std", "bc_action", "bc_l2_diff") + REWARD_METRIC_KEYS:
                            self.assertIn(req_key, z.files)
                        self.assertEqual(z["presence"].shape, (n_steps, 25, 11))

                with open(eval_dir / f"episode_{ep_num:03d}.json", "w") as f:
                    json.dump({
                        "return": cum_ret,
                        "mean_reward": cum_ret / n_steps,
                        "length": n_steps,
                        "end_reason": end_reason,
                        "collision": col,
                        "telemetry_summary": tel.summarize(terminated=(end_reason == "terminated")),
                    }, f, indent=2)

            with open(eval_dir / "eval_summary.json", "w") as f:
                json.dump({"algorithm": "sac", "episodes": 4, "telemetry_recorded": True}, f, indent=2)

            diag_dir = generate_diagnostics(eval_dir)

            # Verify all generated artifacts
            report_path = diag_dir / "report.md"
            manifest_path = diag_dir / "manifest.json"
            map_path = diag_dir / "map_heatmap.png"
            card_crash = diag_dir / "cards" / "ep_003_crash.jpg"
            card_low = diag_dir / "cards" / "ep_002_low_return.jpg"
            crash_reel = diag_dir / "crash_reel.mp4"
            base_reel = diag_dir / "baseline_reel.mp4"

            for p in (report_path, manifest_path, map_path, card_crash, card_low, crash_reel, base_reel):
                self.assertTrue(p.exists(), f"Missing artifact: {p}")
                self.assertGreater(p.stat().st_size, 500, f"Empty artifact: {p}")

            # Verify manifest semantics
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["telemetry_mode"], "full")
            self.assertEqual(manifest["kpis"]["survived"], 2)
            self.assertEqual(manifest["kpis"]["policy_crashes"], 1)
            self.assertEqual(manifest["kpis"]["spawn_artifacts"], 1)
            self.assertEqual(manifest["low_return_survivors"], [2])

            # Verify X-Ray Crash Card includes the bottom telemetry strip chart (height > 800px)
            card_img = cv2.imread(str(card_crash))
            self.assertIsNotNone(card_img)
            self.assertGreater(card_img.shape[0], 800)

            # Verify report text contains automated strong/weak insights
            rep_txt = report_path.read_text(encoding="utf-8")
            self.assertIn("high_speed_static", rep_txt)
            self.assertIn("No meaningful brake", rep_txt)
            self.assertIn("SAC vs. BC anchor divergence", rep_txt)
            self.assertIn("Low-return survivor", rep_txt)

    def test_cli_help_flags(self):
        for cmd in (
            [sys.executable, str(REPO_ROOT / "scripts" / "diagnose_eval.py"), "--help"],
            [sys.executable, "-m", "rl.sac.evaluate_sac", "--help"],
            [sys.executable, "-m", "imitation.evaluate_imitation", "--help"],
        ):
            res = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=30)
            self.assertEqual(res.returncode, 0, f"CLI --help failed for {cmd}: {res.stderr}")
            if "evaluate_" in " ".join(cmd):
                self.assertIn("--top-down", res.stdout)
                self.assertIn("--out-dir", res.stdout)
                self.assertIn("--no-hud", res.stdout)
                self.assertIn("--no-diagnose", res.stdout)


if __name__ == "__main__":
    unittest.main()
