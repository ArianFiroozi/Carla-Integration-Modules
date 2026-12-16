"""
Offline test suite for SAC preflight validation, experiment/seed/TensorBoard utilities,
headless training-curve plotting (`scripts/plot_run.py`), evaluation path resolution,
and CLI `--help` smoke checks across active repository entrypoints.

Requires NO CARLA server and never writes inside `experiments/`.
"""

import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List, Optional

import cv2
import numpy as np
import pytest
import torch
from torch.utils.tensorboard import SummaryWriter

from imitation import evaluate_imitation
from imitation.utils.experiment_logger import ExperimentLogger
from rl.sac import evaluate_sac, preflight
from scripts import plot_run
from tests.factories import make_sample_norm_stats
from utils.copy_tensorboard_logs import copy_tensorboard_logs
from utils.experiment_utils import get_experiment_creator
from utils.seed_utils import seed_everything, seed_worker

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Helpers for offline preflight tests
# ---------------------------------------------------------------------------


def _make_fake_carla_module(sync_mode: bool = False, raise_on_connect: Optional[Exception] = None):
    class _FakeWorld:
        def get_settings(self):
            return SimpleNamespace(synchronous_mode=sync_mode)

    class _FakeClient:
        def __init__(self, host, port):
            if raise_on_connect is not None:
                raise raise_on_connect
            self.host = host
            self.port = port

        def set_timeout(self, t):
            self.timeout = t

        def get_server_version(self):
            return "0.9.15-mock"

        def get_client_version(self):
            return "0.9.15-mock"

        def get_world(self):
            return _FakeWorld()

    return SimpleNamespace(Client=_FakeClient)


def _setup_preflight_fixtures(tmp_path: Path, buffer_newer_than_cfg: bool = True):
    bc_dir = tmp_path / "bc_exp"
    (bc_dir / "models").mkdir(parents=True)
    bc_ckpt = bc_dir / "models" / "best_model.pt"
    bc_ckpt.write_bytes(b"fake-pt")
    with open(bc_dir / "config.json", "w") as f:
        json.dump({"dataset_meta": {"normalization_stats": make_sample_norm_stats()}}, f)

    gen_cfg_file = tmp_path / "general_config.py"
    gen_cfg_file.write_text("# mock general_config\n")

    buf_file = tmp_path / "dataset_rl_buffer.npz"
    buf_file.write_bytes(b"fake-npz")

    now = time.time()
    if buffer_newer_than_cfg:
        os.utime(gen_cfg_file, (now - 120, now - 120))
        os.utime(buf_file, (now, now))
    else:
        os.utime(buf_file, (now - 120, now - 120))
        os.utime(gen_cfg_file, (now, now))

    cfg_obj = SimpleNamespace(
        DEVICE="cpu",
        RESUME_CHECKPOINT=False,
        BRANCH_FROM=None,
        LOAD_BC_WEIGHTS=True,
        PRELOAD_EXPERT_DATA=True,
        MAX_TRAIN_STEPS=1_000_000,
        BC_CHECKPOINT_PATH=bc_ckpt,
        COMPILED_DATASET_PATH=buf_file,
    )
    gen_cfg = SimpleNamespace(
        __file__=str(gen_cfg_file),
        PENALTY_LANE_INVASION=-0.5,
        WEIGHT_CENTERING=0.4,
        PENALTY_STALLING=-0.6,
    )
    return cfg_obj, gen_cfg


# ---------------------------------------------------------------------------
# Group 1: SAC Preflight Gates
# ---------------------------------------------------------------------------


class TestSACPreflightChecks:
    def test_preflight_passes_with_valid_config_bc_fresh_buffer_and_idle_carla(self, tmp_path):
        cfg_obj, gen_cfg = _setup_preflight_fixtures(tmp_path, buffer_newer_than_cfg=True)
        fake_carla = _make_fake_carla_module(sync_mode=False)

        preflight.failures.clear()
        preflight.check_deps(allow_cpu=True, cfg_obj=cfg_obj)
        preflight.check_config(cfg_obj=cfg_obj, general_cfg=gen_cfg)
        preflight.check_bc(cfg_obj=cfg_obj)
        preflight.check_buffer(skip=False, cfg_obj=cfg_obj, general_cfg=gen_cfg)
        preflight.check_carla(wait_s=0, ignore_sync=False, host="127.0.0.1", port=2000, carla_mod=fake_carla)

        assert preflight.failures == []

    @pytest.mark.parametrize(
        "override_key,override_val",
        [
            ("RESUME_CHECKPOINT", True),
            ("BRANCH_FROM", "some_ckpt.pkl"),
            ("LOAD_BC_WEIGHTS", False),
            ("PRELOAD_EXPERT_DATA", False),
        ],
    )
    def test_preflight_fails_when_config_is_not_fresh_bc_run(self, tmp_path, override_key, override_val):
        cfg_obj, gen_cfg = _setup_preflight_fixtures(tmp_path)
        setattr(cfg_obj, override_key, override_val)

        preflight.failures.clear()
        preflight.check_config(cfg_obj=cfg_obj, general_cfg=gen_cfg)
        assert any(override_key in msg for msg in preflight.failures), (
            f"Expected check_config failure mentioning {override_key}, got {preflight.failures}"
        )

    def test_preflight_fails_when_bc_checkpoint_or_norm_stats_missing(self, tmp_path):
        cfg_obj, _ = _setup_preflight_fixtures(tmp_path)

        # Case 1: missing BC checkpoint .pt
        cfg_obj.BC_CHECKPOINT_PATH.unlink()
        preflight.failures.clear()
        preflight.check_bc(cfg_obj=cfg_obj)
        assert len(preflight.failures) == 1 and "missing" in preflight.failures[0]

        # Case 2: .pt exists, but config.json has empty normalization_stats
        cfg_obj.BC_CHECKPOINT_PATH.write_bytes(b"fake-pt")
        cfg_json = cfg_obj.BC_CHECKPOINT_PATH.parents[1] / "config.json"
        cfg_json.write_text(json.dumps({"dataset_meta": {"normalization_stats": {}}}))
        preflight.failures.clear()
        preflight.check_bc(cfg_obj=cfg_obj)
        assert len(preflight.failures) == 1 and "normalization stats" in preflight.failures[0]

        # Case 3: config.json missing entirely
        cfg_json.unlink()
        preflight.failures.clear()
        preflight.check_bc(cfg_obj=cfg_obj)
        assert len(preflight.failures) == 1 and "cannot read" in preflight.failures[0]

    def test_preflight_buffer_staleness_check_and_skip_override(self, tmp_path):
        cfg_obj, gen_cfg = _setup_preflight_fixtures(tmp_path, buffer_newer_than_cfg=False)

        # Stale buffer fails without --skip-buffer-check
        preflight.failures.clear()
        preflight.check_buffer(skip=False, cfg_obj=cfg_obj, general_cfg=gen_cfg)
        assert len(preflight.failures) == 1 and "OLDER" in preflight.failures[0]

        # Passes when skip=True
        preflight.failures.clear()
        preflight.check_buffer(skip=True, cfg_obj=cfg_obj, general_cfg=gen_cfg)
        assert preflight.failures == []

        # Missing buffer still fails even when skip=True
        cfg_obj.COMPILED_DATASET_PATH.unlink()
        preflight.failures.clear()
        preflight.check_buffer(skip=True, cfg_obj=cfg_obj, general_cfg=gen_cfg)
        assert len(preflight.failures) == 1 and "missing" in preflight.failures[0]

    def test_preflight_carla_sync_wedged_and_ignore_sync_override(self):
        wedged_carla = _make_fake_carla_module(sync_mode=True)

        preflight.failures.clear()
        preflight.check_carla(wait_s=0, ignore_sync=False, carla_mod=wedged_carla)
        assert len(preflight.failures) == 1 and "synchronous mode" in preflight.failures[0]

        preflight.failures.clear()
        preflight.check_carla(wait_s=0, ignore_sync=True, carla_mod=wedged_carla)
        assert preflight.failures == []

        dead_carla = _make_fake_carla_module(raise_on_connect=RuntimeError("connection refused"))
        preflight.failures.clear()
        preflight.check_carla(wait_s=0, ignore_sync=False, carla_mod=dead_carla)
        assert len(preflight.failures) == 1 and "no CARLA server answering" in preflight.failures[0]

    def test_preflight_cpu_check_and_allow_cpu_override(self, monkeypatch):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

        # CPU device without --allow-cpu fails
        preflight.failures.clear()
        preflight.check_deps(allow_cpu=False, cfg_obj=SimpleNamespace(DEVICE="cpu"))
        assert any("no CUDA GPU" in msg for msg in preflight.failures)

        # CPU device with --allow-cpu passes
        preflight.failures.clear()
        preflight.check_deps(allow_cpu=True, cfg_obj=SimpleNamespace(DEVICE="cpu"))
        assert preflight.failures == []

        # CUDA device when CUDA unavailable fails even with --allow-cpu
        preflight.failures.clear()
        preflight.check_deps(allow_cpu=True, cfg_obj=SimpleNamespace(DEVICE="cuda"))
        assert any("is_available() is False" in msg for msg in preflight.failures)

    def test_preflight_main_resets_failures_across_repeated_invocations(self, tmp_path, monkeypatch):
        cfg_obj, gen_cfg = _setup_preflight_fixtures(tmp_path, buffer_newer_than_cfg=True)
        fake_carla = _make_fake_carla_module(sync_mode=False)

        monkeypatch.setattr(preflight, "cfg", cfg_obj)
        monkeypatch.setattr(preflight, "general_config", gen_cfg)
        orig_check_carla = preflight.check_carla
        monkeypatch.setattr(
            preflight,
            "check_carla",
            lambda wait_s, ignore_sync: orig_check_carla(wait_s, ignore_sync, carla_mod=fake_carla),
        )

        # First run: force failure via RESUME_CHECKPOINT=True -> exits with code 1
        cfg_obj.RESUME_CHECKPOINT = True
        with pytest.raises(SystemExit) as exc_info:
            preflight.main(argv=["--allow-cpu"])
        assert exc_info.value.code == 1
        assert len(preflight.failures) >= 1

        # Second run in same process: fix flag -> failures must reset and pass cleanly
        cfg_obj.RESUME_CHECKPOINT = False
        preflight.main(argv=["--allow-cpu"])
        assert preflight.failures == []


# ---------------------------------------------------------------------------
# Group 2: Standalone Utilities, Plotter & Eval Path Resolution
# ---------------------------------------------------------------------------


class TestUtilitiesAndPlotRun:
    def test_seed_everything_reproduces_python_numpy_and_torch_streams(self):
        seed_everything(2026)
        a_py = [random.random() for _ in range(4)]
        a_np = np.random.rand(4).tolist()
        a_pt = torch.rand(4).tolist()
        assert os.environ["PYTHONHASHSEED"] == "2026"

        seed_everything(2026)
        assert [random.random() for _ in range(4)] == a_py
        assert np.random.rand(4).tolist() == a_np
        assert torch.rand(4).tolist() == a_pt

        # Verify DataLoader worker seeder determinism
        torch.manual_seed(99)
        seed_worker(0)
        w1 = (random.random(), float(np.random.rand()))
        torch.manual_seed(99)
        seed_worker(0)
        w2 = (random.random(), float(np.random.rand()))
        assert w1 == w2

    def test_get_experiment_creator_env_override_and_fallback(self, monkeypatch):
        monkeypatch.setenv("EXPERIMENT_CREATOR", "  Alice  ")
        assert get_experiment_creator() == "Alice"

        # Empty override falls back to hostname / user / git / Mehdi
        monkeypatch.setenv("EXPERIMENT_CREATOR", "   ")
        creator = get_experiment_creator()
        assert isinstance(creator, str) and len(creator) > 0

    def test_experiment_logger_directory_layout_config_and_jsonl_logs(self, tmp_path, monkeypatch):
        monkeypatch.setenv("EXPERIMENT_CREATOR", "QA")
        logger = ExperimentLogger(experiment_name="unit_bc", base_dir=str(tmp_path))

        base = Path(logger.base_path)
        assert base.parent == tmp_path
        assert base.name.endswith("_unit_bc_QA")
        assert Path(logger.model_dir).is_dir()
        assert Path(logger.eval_dir).is_dir()
        assert Path(logger.logs_dir).is_dir()

        logger.save_config({"lr": 1e-3, "batch_size": 32})
        cfg_data = json.loads((base / "config.json").read_text())
        assert cfg_data["creator"] == "QA"
        assert cfg_data["lr"] == 1e-3
        assert "timestamp" in cfg_data["metadata"] and "git_commit" in cfg_data["metadata"]

        logger.log_training(step=1, metrics={"loss": 0.5})
        logger.log_training(step=2, metrics={"loss": 0.3})
        lines = [json.loads(line) for line in (base / "logs" / "train_log.jsonl").read_text().splitlines()]
        assert len(lines) == 2 and lines[0]["step"] == 1 and lines[1]["metrics"]["loss"] == 0.3

        logger.log_eval_episode({"episode": 4, "return": 88.5})
        ep_data = json.loads((base / "eval" / "episode_4.json").read_text())
        assert ep_data["return"] == 88.5

    def test_copy_tensorboard_logs_preserves_directory_structure_and_filters_tfevents(self, tmp_path):
        src = tmp_path / "src_experiments"
        dst = tmp_path / "dst_tb_only"
        tb_dir = src / "rl" / "sac" / "run_001" / "tb"
        models_dir = src / "rl" / "sac" / "run_001" / "models"
        tb_dir.mkdir(parents=True)
        models_dir.mkdir(parents=True)

        ev_file = tb_dir / "events.out.tfevents.123456.host"
        ev_file.write_bytes(b"mock-event-bytes")
        (models_dir / "best_model.pt").write_bytes(b"weights")
        (src / "rl" / "sac" / "run_001" / "video.mp4").write_bytes(b"video")

        copy_tensorboard_logs(str(src), str(dst))

        copied = dst / "rl" / "sac" / "run_001" / "tb" / ev_file.name
        assert copied.exists() and copied.read_bytes() == b"mock-event-bytes"
        assert not (dst / "rl" / "sac" / "run_001" / "models" / "best_model.pt").exists()
        assert not (dst / "rl" / "sac" / "run_001" / "video.mp4").exists()

    def test_plot_run_renders_png_from_synthetic_tensorboard_events(self, tmp_path):
        # Unit check on smooth() edge cases
        short = np.array([1.0, 2.0, 3.0])
        np.testing.assert_allclose(plot_run.smooth(short, k=15), short)
        const = np.full(40, 5.0)
        smoothed = plot_run.smooth(const, k=5)
        assert smoothed.shape == const.shape
        np.testing.assert_allclose(smoothed[5:-5], 5.0, atol=1e-6)

        # End-to-end CLI render from synthetic TensorBoard scalars in tmp_path
        run_dir = tmp_path / "synthetic_sac_run"
        writer = SummaryWriter(str(run_dir / "tb"))
        for step in range(1, 45):
            writer.add_scalar("train/critic_loss", 10.0 / step, step)
            writer.add_scalar("grad_norms/critic", 1.5 + 0.01 * step, step)
            writer.add_scalar("train/actor_loss", -0.1 * step, step)
            writer.add_scalar("train/alpha", 0.05, step)
            writer.add_scalar("critic/q1_mean", float(step), step)
            writer.add_scalar("policy/log_std_mean", -2.0, step)
            writer.add_scalar("train/episode_return", 2.0 * step, step)
            writer.add_scalar("train/episode_length", 100.0 + step, step)
        writer.flush()
        writer.close()

        out_png = tmp_path / "curves.png"
        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "plot_run.py"), str(run_dir), "--out", str(out_png)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert proc.returncode == 0, f"plot_run.py failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        assert out_png.exists() and out_png.stat().st_size > 10_000
        img = cv2.imread(str(out_png))
        assert img is not None and img.shape[0] > 400 and img.shape[1] > 800

    def test_eval_script_path_resolution_helpers(self, tmp_path):
        # --- SAC eval helpers ---
        sac_root = tmp_path / "sac_root"
        run1 = sac_root / "2026-01-01_run"
        run2 = sac_root / "2026-02-01_run"
        (run1 / "models").mkdir(parents=True)
        (run2 / "models").mkdir(parents=True)
        (run2 / "models" / "checkpoint_step_5000.pt").write_bytes(b"5k")
        (run2 / "models" / "checkpoint_step_15000.pt").write_bytes(b"15k")

        assert evaluate_sac.get_latest_experiment(sac_root) == run2
        ckpt_path, ckpt_name = evaluate_sac.get_best_or_last_checkpoint(run2 / "models")
        assert ckpt_path.name == "checkpoint_step_15000.pt" and ckpt_name == "checkpoint_step_15000"

        # best_model.pt takes precedence once present
        best_sac = run2 / "models" / "best_model.pt"
        best_sac.write_bytes(b"best")
        ckpt_path, ckpt_name = evaluate_sac.get_best_or_last_checkpoint(run2 / "models")
        assert ckpt_path == best_sac and ckpt_name == "best_model"

        # Passing --out-dir must NOT create run2/eval/
        args_isolated = SimpleNamespace(
            model_path=None,
            experiments_root=str(sac_root),
            exp_id=None,
            out_dir=str(tmp_path / "isolated_out"),
        )
        m_path, c_path, e_dir = evaluate_sac.resolve_paths(args_isolated)
        assert m_path == best_sac and c_path == run2 / "config.json" and e_dir == run2 / "eval"
        assert not (run2 / "eval").exists()

        # resolve_bc_checkpoint_for_exp prefers experiment config.json's BC_CHECKPOINT_PATH when present
        bc_file = tmp_path / "bc_parent.pt"
        bc_file.write_bytes(b"bc")
        (run2 / "config.json").write_text(json.dumps({"BC_CHECKPOINT_PATH": str(bc_file)}))
        assert evaluate_sac.resolve_bc_checkpoint_for_exp(run2 / "config.json") == bc_file

        # --- BC eval helpers ---
        bc_root = tmp_path / "bc_root"
        bc_run = bc_root / "2026_05_01_bc"
        (bc_run / "models").mkdir(parents=True)
        (bc_run / "models" / "checkpoint_epoch_2.pt").write_bytes(b"e2")
        (bc_run / "models" / "checkpoint_epoch_10.pt").write_bytes(b"e10")
        assert evaluate_imitation.get_latest_experiment(bc_root) == bc_run
        assert evaluate_imitation.get_best_or_last_checkpoint(bc_run / "models").name == "checkpoint_epoch_10.pt"

        bc_args = SimpleNamespace(
            model_path=None,
            experiments_root=str(bc_root),
            exp_id=None,
            out_dir=str(tmp_path / "isolated_bc_out"),
        )
        bm_path, _, _ = evaluate_imitation.resolve_paths(bc_args)
        assert bm_path.name == "checkpoint_epoch_10.pt"
        assert not (bc_run / "eval").exists()


# ---------------------------------------------------------------------------
# Group 3: CLI `--help` Smoke Checks Across All 15 Active Entrypoints
# ---------------------------------------------------------------------------


_CLI_ENTRYPOINTS: List[List[str]] = [
    ["-m", "rl.sac.preflight", "--help"],
    ["-m", "rl.sac.train_sac", "--help"],
    ["-m", "rl.sac.evaluate_sac", "--help"],
    ["-m", "rl.reward_verifier", "--help"],
    ["-m", "offline_rl.awac.train_awac", "--help"],
    ["-m", "offline_rl.iql.evaluate_iql", "--help"],
    ["-m", "offline_rl.record_fake_demos", "--help"],
    ["-m", "imitation.build_dataset", "--help"],
    ["-m", "imitation.train_bc", "--help"],
    ["-m", "imitation.evaluate_imitation", "--help"],
    ["-m", "imitation.train_interactive_dagger", "--help"],
    ["-m", "imitation.inspect_demo", "--help"],
    [str(REPO_ROOT / "scripts" / "diagnose_eval.py"), "--help"],
    [str(REPO_ROOT / "scripts" / "plot_run.py"), "--help"],
    [str(REPO_ROOT / "utils" / "copy_tensorboard_logs.py"), "--help"],
]


def _cli_id(cmd: List[str]) -> str:
    return cmd[1] if cmd[0] == "-m" else Path(cmd[0]).name


class TestCLISmokeChecks:
    @pytest.mark.parametrize("cli_args", _CLI_ENTRYPOINTS, ids=_cli_id)
    def test_cli_entrypoint_help_exits_zero_without_side_effects(self, cli_args):
        proc = subprocess.run(
            [sys.executable] + cli_args,
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=45,
        )
        assert proc.returncode == 0, (
            f"CLI {' '.join(cli_args)} exited with {proc.returncode}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
        assert "usage:" in proc.stdout.lower(), (
            f"Expected argparse usage output on stdout for {' '.join(cli_args)}, got:\n{proc.stdout}"
        )
