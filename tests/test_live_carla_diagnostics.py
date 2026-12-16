"""
Live CARLA integration smoke test for the evaluation HUD, H.264 recorder, dual-camera
`--top-down` inset, upgraded collision forensics, `.npz` telemetry, and auto-diagnostics.

SAFETY: Always writes strictly to an isolated directory (`extra_stats/test_live_diagnostics`
or a temporary directory) via `--out-dir` and NEVER modifies `experiments/`.

Run from repo root while CarlaUE4.exe is running on localhost:2000:
    python -m unittest tests/test_live_carla_diagnostics.py -v

Set `KEEP_LIVE_TEST_OUTPUT=1` in the environment to inspect the generated video/cards in
`extra_stats/test_live_diagnostics/` after the test passes.
"""

import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np

try:
    import pytest
    _CARLA_MARK = pytest.mark.carla
except ImportError:
    def _CARLA_MARK(obj):
        return obj

REPO_ROOT = Path(__file__).resolve().parent.parent


def _get_carla_endpoint():
    host = os.environ.get("CARLA_TEST_HOST", "127.0.0.1")
    port = int(os.environ.get("CARLA_TEST_PORT", "2000"))
    tm_port = int(os.environ.get("CARLA_TEST_TM_PORT", "8000"))
    return host, port, tm_port


def _is_carla_reachable(host: str = None, port: int = None, timeout: float = 1.5) -> bool:
    env_host, env_port, _ = _get_carla_endpoint()
    h = env_host if host is None else host
    p = env_port if port is None else port
    try:
        with socket.create_connection((h, p), timeout=timeout):
            return True
    except OSError:
        return False


def _find_sac_model() -> Path:
    preferred = (
        REPO_ROOT
        / "experiments"
        / "rl"
        / "sac"
        / "2026-11-05_08-39-08_Mani"
        / "models"
        / "best_model.pt"
    )
    if preferred.exists():
        return preferred
    sac_root = REPO_ROOT / "experiments" / "rl" / "sac"
    if sac_root.exists():
        ckpts = sorted(sac_root.glob("*/models/best_model.pt"))
        if ckpts:
            return ckpts[-1]
    raise FileNotFoundError("No SAC best_model.pt found under experiments/rl/sac")


@_CARLA_MARK
class TestLiveCarlaDiagnostics(unittest.TestCase):
    def test_live_sac_one_episode_with_top_down_and_diagnostics(self):
        host, port, tm_port = _get_carla_endpoint()
        if not _is_carla_reachable(host, port):
            self.skipTest(f"CARLA server is not listening on {host}:{port}")

        model_path = _find_sac_model()
        keep_output = os.environ.get("KEEP_LIVE_TEST_OUTPUT", "0") == "1"

        if keep_output:
            out_dir = REPO_ROOT / "extra_stats" / "test_live_diagnostics"
            if out_dir.exists():
                shutil.rmtree(out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            cleanup = False
        else:
            out_dir = Path(tempfile.mkdtemp(prefix="carla_diag_live_test_"))
            cleanup = True

        guard = None
        try:
            from tests.conftest import CarlaOwnershipGuard
            guard = CarlaOwnershipGuard(host=host, port=port, tm_port=tm_port)
            guard.__enter__()
        except Exception:
            guard = None

        try:
            cmd = [
                sys.executable,
                "-m",
                "rl.sac.evaluate_sac",
                "--model_path", str(model_path),
                "--episodes", "2",
                "--max-steps", "220",
                "--seed", "100",
                "--record",
                "--top-down",
                "--no-spectator",
                "--carla-host", host,
                "--carla-port", str(port),
                "--carla-tm-port", str(tm_port),
                "--out-dir", str(out_dir),
            ]
            res = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=180)
            self.assertEqual(
                res.returncode,
                0,
                f"Live SAC eval failed (rc={res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}",
            )

            # 1. Verify isolated outputs
            ep_json = out_dir / "episode_001.json"
            sum_json = out_dir / "eval_summary.json"
            vid_mp4 = out_dir / "videos" / "episode_001.mp4"
            tel_npz = out_dir / "telemetry" / "episode_001.npz"
            diag_dir = out_dir / "diagnostics"

            for p in (ep_json, sum_json, vid_mp4, tel_npz, diag_dir / "report.md", diag_dir / "manifest.json", diag_dir / "map_heatmap.png"):
                self.assertTrue(p.exists(), f"Missing live eval artifact: {p}")
                self.assertGreater(p.stat().st_size, 100, f"Artifact unexpectedly empty: {p}")

            # 2. Verify H.264 video matches episode length & resolution
            ep_data = json.loads(ep_json.read_text(encoding="utf-8"))
            ep_len = int(ep_data["length"])
            self.assertGreater(ep_len, 0)

            cap = cv2.VideoCapture(str(vid_mp4))
            self.assertTrue(cap.isOpened())
            n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap.release()
            self.assertEqual((w, h), (960, 540))
            self.assertGreaterEqual(n_frames, ep_len)

            # 3. Verify telemetry .npz has real finite poses, BEV grid, rewards, and Twin-Q
            with np.load(str(tel_npz)) as z:
                self.assertEqual(len(z["step"]), ep_len)
                self.assertEqual(z["presence"].shape, (ep_len, 25, 11))
                self.assertTrue(np.all(np.isfinite(z["x"])))
                self.assertTrue(np.all(np.isfinite(z["q1"])))
                self.assertTrue(np.all(np.isfinite(z["q2"])))
                self.assertTrue(np.all(np.isfinite(z["action_std"])))

            # 4. Verify diagnostics manifest is in full telemetry mode
            manifest = json.loads((diag_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["telemetry_mode"], "full")
            self.assertEqual(manifest["kpis"]["episodes"], 2)
        finally:
            if guard is not None:
                try:
                    guard.cleanup()
                except Exception:
                    pass
            if cleanup and out_dir.exists():
                shutil.rmtree(out_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
