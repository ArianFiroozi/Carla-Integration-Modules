"""
Offline test suite for SAC & AWAC crash-safe checkpointing, rolling cleanup,
resume & branching integrity, frozen BC anchor preservation, timeout bootstrapping,
and mid-episode evaluation state isolation.

Requires NO CARLA server and writes strictly under pytest's `tmp_path`
(never touches `experiments/`).
"""

import json
import pickle
import random
import shutil
from collections import namedtuple
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pytest
import torch

from agents.awac.awac_agent import AWACAgent
from agents.bc.imitation_policy import ImitationPolicy
from agents.sac.sac_agent import SACAgent
from offline_rl.awac import train_awac
from rl.sac import train_sac
from tests.factories import (
    make_aligned_reward_pair,
    make_awac_cfg,
    make_populated_replay_buffer,
    make_raw_obs,
    make_sac_cfg,
    make_sample_norm_stats,
)
from utils.obs_wrapper import CarlaObsWrapper
from utils.seed_utils import seed_everything


# ---------------------------------------------------------------------------
# Shared synthetic builders & deterministic FakeTrainingEnv
# ---------------------------------------------------------------------------


def _write_synthetic_bc_experiment(tmp_path: Path) -> Tuple[Path, ImitationPolicy]:
    """Create a tiny BC experiment folder with matching weights and config.json norm_stats."""
    bc_dir = tmp_path / "bc_exp"
    models_dir = bc_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(11)
    policy = ImitationPolicy(
        mode="continuous",
        grid_channels=5,
        scalar_dim=8,
        cnn_channels=[8, 16],
        kernel_sizes=[3, 3],
        scalar_n_mlp_layers=2,
        scalar_mlp_hidden_size=16,
        head_n_mlp_layers=2,
        head_mlp_hidden_size=16,
        latent_dim=32,
        is_gaussian=False,
        decoupled=False,
    )
    ckpt_path = models_dir / "best_model.pt"
    torch.save(
        {
            "mode": "continuous",
            "grid_channels": 5,
            "scalar_dim": 8,
            "model_state_dict": policy.state_dict(),
        },
        ckpt_path,
    )
    with open(bc_dir / "config.json", "w") as f:
        json.dump(
            {
                "ACTION_MODE": "continuous",
                "dataset_meta": {"normalization_stats": make_sample_norm_stats()},
            },
            f,
        )
    return ckpt_path, policy


def _patch_tiny_sac_config(monkeypatch, tmp_path: Path, bc_ckpt: Path, **overrides: Any) -> Path:
    save_dir = tmp_path / "sac_runs"
    save_dir.mkdir(parents=True, exist_ok=True)
    defaults = dict(
        GRID_CHANNELS=5,
        SCALAR_DIM=8,
        LATENT_DIM=32,
        ACTION_DIM=3,
        CNN_CHANNELS=[8, 16],
        KERNEL_SIZES=[3, 3],
        SCALAR_N_MLP_LAYERS=2,
        SCALAR_MLP_HIDDEN_SIZE=16,
        HEAD_N_MLP_LAYERS=2,
        HEAD_MLP_HIDDEN_SIZE=16,
        SAVE_DIR=save_dir,
        BC_CHECKPOINT_PATH=bc_ckpt,
        COMPILED_DATASET_PATH=tmp_path / "unused_buffer.npz",
        PRELOAD_EXPERT_DATA=False,
        LOAD_BC_WEIGHTS=True,
        RESUME_CHECKPOINT=False,
        BRANCH_FROM=None,
        REPLAY_BUFFER_SIZE=64,
        BATCH_SIZE=2,
        UPDATE_AFTER=1000,
        GRADIENT_UPDATES=1,
        MAX_TRAIN_STEPS=6,
        EVAL_INTERVAL=100,
        EVAL_EPISODES=1,
        CHECKPOINT_INTERVAL=6,
        SAVE_BUFFER_EVERY=1,
        KEEP_CHECKPOINTS=2,
        LOG_EVERY=1000,
        DEVICE="cpu",
        USE_RANDOM_POLICY_WARMUP=False,
        CRITIC_WARMUP_STEPS=10,
        CARLA_WALKERS=0,
        CARLA_VEHICLES=0,
        CARLA_INIT_SPEED=0.0,
        CARLA_MAX_STEPS=20,
        RANDOM_EGO_START_POS=False,
        RANDOM_VEHICLE_START_POS=False,
    )
    defaults.update(overrides)
    for k, v in defaults.items():
        monkeypatch.setattr(train_sac.cfg, k, v, raising=False)
    return save_dir


def _patch_tiny_awac_config(monkeypatch, tmp_path: Path, bc_ckpt: Path, **overrides: Any) -> Path:
    save_dir = tmp_path / "awac_runs"
    save_dir.mkdir(parents=True, exist_ok=True)
    defaults = dict(
        GRID_CHANNELS=5,
        SCALAR_DIM=8,
        LATENT_DIM=32,
        ACTION_DIM=3,
        CNN_CHANNELS=[8, 16],
        KERNEL_SIZES=[3, 3],
        SCALAR_N_MLP_LAYERS=2,
        SCALAR_MLP_HIDDEN_SIZE=16,
        HEAD_N_MLP_LAYERS=2,
        HEAD_MLP_HIDDEN_SIZE=16,
        SAVE_DIR=save_dir,
        BC_CHECKPOINT_PATH=bc_ckpt,
        COMPILED_DATASET_PATH=tmp_path / "unused_buffer.npz",
        PRELOAD_EXPERT_DATA=False,
        LOAD_BC_WEIGHTS=True,
        RESUME_CHECKPOINT=False,
        REPLAY_BUFFER_SIZE=64,
        BATCH_SIZE=2,
        UPDATE_AFTER=1000,
        GRADIENT_UPDATES=1,
        OFFLINE_PRETRAIN_STEPS=0,
        MAX_TRAIN_STEPS=6,
        EVAL_INTERVAL=100,
        EVAL_EPISODES=1,
        CHECKPOINT_INTERVAL=6,
        SAVE_BUFFER_EVERY=1,
        KEEP_CHECKPOINTS=2,
        LOG_EVERY=1000,
        DEVICE="cpu",
        USE_RANDOM_POLICY_WARMUP=False,
        CRITIC_WARMUP_STEPS=10,
        CARLA_WALKERS=0,
        CARLA_VEHICLES=0,
        CARLA_INIT_SPEED=0.0,
        CARLA_MAX_STEPS=20,
        RANDOM_EGO_START_POS=False,
        RANDOM_VEHICLE_START_POS=False,
    )
    defaults.update(overrides)
    for k, v in defaults.items():
        monkeypatch.setattr(train_awac.cfg, k, v, raising=False)
    return save_dir


class FakeTrainingEnv:
    """
    Deterministic offline Gymnasium-like environment for driving train_sac.main()
    and train_awac.main() without CARLA.

    Each reset() assigns an episode ID (1, 2, 3, ...) and stamps `ego_speed_x`
    with a configurable episode-specific value so cross-episode state corruption
    is immediately detectable in replay-buffer transitions.
    """

    def __init__(
        self,
        *args: Any,
        episode_outcomes: Optional[Dict[int, Tuple[int, bool, bool]]] = None,
        episode_speeds: Optional[Dict[int, float]] = None,
        **kwargs: Any,
    ) -> None:
        self.init_kwargs = kwargs
        # Map episode_id (1-indexed) -> (end_step, terminated, truncated)
        self.episode_outcomes = episode_outcomes or {}
        # Map episode_id (1-indexed) -> constant ego_speed_x during that episode
        self.episode_speeds = episode_speeds or {}
        self.episode_id = 0
        self.step_in_ep = 0
        self.closed = False

    def _current_speed(self) -> float:
        if self.episode_id in self.episode_speeds:
            return float(self.episode_speeds[self.episode_id])
        return float(1.0 + 10.0 * (self.episode_id - 1))

    def reset(self, seed: Optional[int] = None):
        self.episode_id += 1
        self.step_in_ep = 0
        return make_raw_obs(ego_speed_x=self._current_speed()), {}

    def step(self, action):
        self.step_in_ep += 1
        end_step, term_flag, trunc_flag = self.episode_outcomes.get(self.episode_id, (999, False, False))
        terminated = bool(term_flag and self.step_in_ep >= end_step)
        truncated = bool(trunc_flag and self.step_in_ep >= end_step)
        spd = self._current_speed()
        info, _ = make_aligned_reward_pair(speed_ms=spd, is_terminal_crash=int(terminated))
        reward = -10.0 if terminated else 1.0
        obs = make_raw_obs(ego_speed_x=spd)
        return obs, float(reward), terminated, truncated, info

    def close(self) -> None:
        self.closed = True


# ---------------------------------------------------------------------------
# Group 1: SAC Crash-Safe Checkpointing, Fallback & Rolling Cleanup
# ---------------------------------------------------------------------------


class TestSACCheckpointingAndCleanup:
    def test_save_and_load_full_checkpoint_round_trip(self, tmp_path):
        exp_dir = tmp_path / "sac_exp"
        (exp_dir / "models").mkdir(parents=True)

        sac_cfg = make_sac_cfg(BATCH_SIZE=4)
        agent = SACAgent(device="cpu", cfg=sac_cfg)
        agent.train_step = 42
        with torch.no_grad():
            agent.log_alpha.fill_(-3.21)

        buf = make_populated_replay_buffer(n_online=12, n_expert=0, device="cpu", seed=3)
        opt_states = {
            "actor_opt": agent.actor_opt.state_dict(),
            "critic_opt": agent.critic_opt.state_dict(),
            "alpha_opt": agent.alpha_opt.state_dict(),
        }
        extra = {"episode": 9, "best_eval_return": 123.4}

        model_path, state_path = train_sac.save_full_checkpoint(
            exp_dir, step=5000, agent=agent, replay_buffer=buf, optimizer_states=opt_states, extra_info=extra
        )
        assert model_path is not None and model_path.exists()
        assert state_path is not None and state_path.exists()
        assert not (exp_dir / "models" / "checkpoint_state_5000.pkl.tmp").exists()

        loaded = train_sac.load_full_checkpoint(exp_dir, device="cpu")
        assert loaded is not None
        assert loaded["model_path"] == model_path
        st = loaded["checkpoint_state"]
        assert st["step"] == 5000
        assert st["extra_info"] == extra
        assert float(st["log_alpha"].item()) == pytest.approx(-3.21, abs=1e-6)
        assert len(st["replay_buffer"]) == 12
        assert "python" in st["rng_state"] and "numpy" in st["rng_state"] and "torch" in st["rng_state"]

        restored = SACAgent(device="cpu", cfg=sac_cfg)
        restored.load(loaded["model_path"])
        assert restored.train_step == 42
        for p1, p2 in zip(agent.actor.parameters(), restored.actor.parameters()):
            torch.testing.assert_close(p1, p2)

    def test_save_full_checkpoint_never_raises_on_write_failure_and_cleans_tmp(self, tmp_path, monkeypatch):
        exp_dir = tmp_path / "sac_disk_full"
        (exp_dir / "models").mkdir(parents=True)
        agent = SACAgent(device="cpu", cfg=make_sac_cfg())

        def _boom(*args, **kwargs):
            raise OSError(28, "No space left on device")

        monkeypatch.setattr(pickle, "dump", _boom)

        model_path, state_path = train_sac.save_full_checkpoint(
            exp_dir, step=10000, agent=agent, replay_buffer=None, optimizer_states={}, extra_info={}
        )
        assert model_path is not None and model_path.exists()
        assert state_path is None
        assert not (exp_dir / "models" / "checkpoint_state_10000.pkl").exists()
        assert not (exp_dir / "models" / "checkpoint_state_10000.pkl.tmp").exists()

    def test_save_full_checkpoint_degrades_gracefully_on_low_disk_space(self, tmp_path, monkeypatch):
        exp_dir = tmp_path / "sac_low_disk"
        (exp_dir / "models").mkdir(parents=True)
        agent = SACAgent(device="cpu", cfg=make_sac_cfg())
        buf = make_populated_replay_buffer(n_online=10, device="cpu")

        # Seed one existing state file so disk preflight estimates required space
        train_sac.save_full_checkpoint(exp_dir, step=5000, agent=agent, replay_buffer=buf, optimizer_states={})

        DiskUsage = namedtuple("DiskUsage", ["total", "used", "free"])
        monkeypatch.setattr(shutil, "disk_usage", lambda _p: DiskUsage(10**9, 999_000_000, 1_000_000))

        model_path, state_path = train_sac.save_full_checkpoint(
            exp_dir,
            step=10000,
            agent=agent,
            replay_buffer=buf,
            optimizer_states={"actor_opt": agent.actor_opt.state_dict()},
            extra_info={"episode": 3},
        )
        assert model_path is not None and model_path.exists()
        assert state_path is not None and state_path.exists()

        with open(state_path, "rb") as f:
            state = pickle.load(f)
        assert state["step"] == 10000
        assert state.get("replay_buffer") is None
        assert "actor_opt" in state["optimizer_states"]
        assert state["extra_info"]["episode"] == 3

    def test_load_full_checkpoint_falls_back_past_corrupt_and_unpaired_latest(self, tmp_path):
        exp_dir = tmp_path / "sac_fallback"
        models_dir = exp_dir / "models"
        models_dir.mkdir(parents=True)
        agent = SACAgent(device="cpu", cfg=make_sac_cfg())

        # Step 5000: valid complete pair
        train_sac.save_full_checkpoint(exp_dir, step=5000, agent=agent, replay_buffer=None, extra_info={"ok": 5000})

        # Step 10000: unpaired .pkl (missing .pt)
        with open(models_dir / "checkpoint_state_10000.pkl", "wb") as f:
            pickle.dump({"step": 10000}, f)

        # Step 15000: paired .pt exists, but .pkl is truncated/corrupt
        agent.save(models_dir / "checkpoint_step_15000.pt")
        (models_dir / "checkpoint_state_15000.pkl").write_bytes(b"\x80\x04CORRUPT_TRUNCATED")

        loaded = train_sac.load_full_checkpoint(exp_dir, device="cpu")
        assert loaded is not None
        assert loaded["checkpoint_state"]["step"] == 5000
        assert loaded["model_path"] == models_dir / "checkpoint_step_5000.pt"

    def test_load_specific_checkpoint_branching_and_missing_pair(self, tmp_path):
        exp_dir = tmp_path / "sac_branch"
        models_dir = exp_dir / "models"
        models_dir.mkdir(parents=True)
        agent = SACAgent(device="cpu", cfg=make_sac_cfg())

        m5, s5 = train_sac.save_full_checkpoint(exp_dir, step=5000, agent=agent, extra_info={"tag": "branch_me"})
        train_sac.save_full_checkpoint(exp_dir, step=10000, agent=agent, extra_info={"tag": "newer"})

        branched = train_sac.load_specific_checkpoint(s5, device="cpu")
        assert branched is not None
        assert branched["model_path"] == m5
        assert branched["checkpoint_state"]["extra_info"]["tag"] == "branch_me"

        # Unpaired .pkl returns None
        orphan = models_dir / "checkpoint_state_20000.pkl"
        with open(orphan, "wb") as f:
            pickle.dump({"step": 20000}, f)
        assert train_sac.load_specific_checkpoint(orphan, device="cpu") is None

    def test_cleanup_old_checkpoints_preserves_best_model_and_recent_pairs(self, tmp_path):
        exp_dir = tmp_path / "sac_cleanup"
        models_dir = exp_dir / "models"
        models_dir.mkdir(parents=True)
        agent = SACAgent(device="cpu", cfg=make_sac_cfg())

        best_path = models_dir / "best_model.pt"
        agent.save(best_path)
        for step in (5000, 10000, 15000, 20000, 25000):
            train_sac.save_full_checkpoint(exp_dir, step=step, agent=agent)

        train_sac.cleanup_old_checkpoints(exp_dir, keep=2)

        assert best_path.exists()
        remaining_pts = sorted(p.name for p in models_dir.glob("checkpoint_step_*.pt"))
        remaining_pkls = sorted(p.name for p in models_dir.glob("checkpoint_state_*.pkl"))
        assert remaining_pts == ["checkpoint_step_20000.pt", "checkpoint_step_25000.pt"]
        assert remaining_pkls == ["checkpoint_state_20000.pkl", "checkpoint_state_25000.pkl"]

    def test_cleanup_old_checkpoints_preserves_last_complete_pair_after_failed_state_save(self, tmp_path):
        """
        Strict contract: rolling pre-save cleanup (`keep=1`, matching `train_sac.py:800`
        with `KEEP_CHECKPOINTS=2`) must preserve at least `keep` COMPLETE paired
        (checkpoint_step_<N>.pt + checkpoint_state_<N>.pkl) checkpoints so a single failed
        `.pkl` write cannot cause the next cleanup to delete the last valid `.pt`.
        """
        exp_dir = tmp_path / "sac_cleanup_unpaired"
        models_dir = exp_dir / "models"
        models_dir.mkdir(parents=True)
        agent = SACAgent(device="cpu", cfg=make_sac_cfg())

        # Step 5000: valid complete checkpoint pair
        train_sac.save_full_checkpoint(exp_dir, step=5000, agent=agent, extra_info={"step_tag": 5000})

        # Step 10000: .pt succeeded, .pkl write failed (disk full) -> unpaired .pt on disk
        agent.save(models_dir / "checkpoint_step_10000.pt")

        # Next checkpoint cycle prunes to KEEP_CHECKPOINTS - 1 = 1 before writing step 15000
        train_sac.cleanup_old_checkpoints(exp_dir, keep=1)

        loaded = train_sac.load_full_checkpoint(exp_dir, device="cpu")
        assert loaded is not None and loaded["checkpoint_state"]["step"] == 5000, (
            "cleanup_old_checkpoints(keep=1) pruned .pt and .pkl independently and deleted "
            "checkpoint_step_5000.pt, leaving zero resumable complete checkpoint pairs on disk"
        )

    def test_load_norm_stats_from_bc_checkpoint_make_dir_and_save_config(self, tmp_path, monkeypatch):
        bc_ckpt, _ = _write_synthetic_bc_experiment(tmp_path)
        save_dir = _patch_tiny_sac_config(monkeypatch, tmp_path, bc_ckpt)
        monkeypatch.setenv("EXPERIMENT_CREATOR", "TestBot")

        stats = train_sac.load_norm_stats_from_bc_checkpoint()
        assert "obs_ego_speed_x" in stats and stats["obs_ego_speed_x"]["mean"] == pytest.approx(6.0)

        exp_dir = train_sac.make_experiment_dir()
        assert exp_dir.parent == save_dir
        assert exp_dir.name.endswith("_TestBot")
        assert (exp_dir / "models").is_dir() and (exp_dir / "tb").is_dir()

        train_sac.save_config(exp_dir)
        cfg_json = json.loads((exp_dir / "config.json").read_text())
        assert cfg_json["creator"] == "TestBot"
        assert "BATCH_SIZE" in cfg_json

        assert train_sac.make_experiment_dir(resume_dir=str(exp_dir)) == exp_dir
        with pytest.raises(ValueError, match="does not exist"):
            train_sac.make_experiment_dir(resume_dir=str(tmp_path / "missing_dir"))


# ---------------------------------------------------------------------------
# Group 2: SAC Training Loop & Resume End-to-End Contracts (Offline Fake Env)
# ---------------------------------------------------------------------------


class TestSACTrainingLoopAndResumeContracts:
    def test_sac_resume_preserves_frozen_bc_anchor_and_trained_actor(self, tmp_path, monkeypatch):
        bc_ckpt, _ = _write_synthetic_bc_experiment(tmp_path)
        save_dir = _patch_tiny_sac_config(
            monkeypatch,
            tmp_path,
            bc_ckpt,
            MAX_TRAIN_STEPS=4,
            CHECKPOINT_INTERVAL=4,
            EVAL_INTERVAL=100,
        )

        # Build a reference agent initialized from BC, then drift its actor weights to simulate RL training
        ref_bc_agent = SACAgent(device="cpu", cfg=train_sac.cfg)
        ref_bc_agent.load_actor_from_bc(bc_ckpt, strict=False)
        expected_bc_params = [p.detach().clone() for p in ref_bc_agent.bc_actor.parameters()]

        trained_agent = SACAgent(device="cpu", cfg=train_sac.cfg)
        trained_agent.load_actor_from_bc(bc_ckpt, strict=False)
        with torch.no_grad():
            for p in trained_agent.actor.parameters():
                p.add_(0.5)
        expected_rl_params = [p.detach().clone() for p in trained_agent.actor.parameters()]

        exp_dir = save_dir / "2026-01-01_00-00-00_Test"
        (exp_dir / "models").mkdir(parents=True)
        (exp_dir / "tb").mkdir(parents=True)
        buf = make_populated_replay_buffer(n_online=6, device="cpu")
        train_sac.save_full_checkpoint(
            exp_dir,
            step=4,
            agent=trained_agent,
            replay_buffer=buf,
            optimizer_states={
                "actor_opt": trained_agent.actor_opt.state_dict(),
                "critic_opt": trained_agent.critic_opt.state_dict(),
                "alpha_opt": trained_agent.alpha_opt.state_dict(),
            },
            extra_info={"episode": 1, "best_eval_return": 5.0},
        )

        captured: List[SACAgent] = []
        orig_sac_cls = train_sac.SACAgent

        def _capture_agent(*args, **kwargs):
            ag = orig_sac_cls(*args, **kwargs)
            captured.append(ag)
            return ag

        monkeypatch.setattr(train_sac, "SACAgent", _capture_agent)

        train_sac.main(
            argv=["--resume-dir", str(exp_dir), "--device", "cpu", "--vehicles", "0", "--max-steps", "10", "--seed", "7"],
            env_factory=FakeTrainingEnv,
        )

        assert len(captured) == 1
        resumed = captured[0]
        for p_actual, p_bc in zip(resumed.bc_actor.parameters(), expected_bc_params):
            torch.testing.assert_close(p_actual, p_bc, atol=1e-6, rtol=0.0)
        for p_actual, p_rl in zip(resumed.actor.parameters(), expected_rl_params):
            torch.testing.assert_close(p_actual, p_rl, atol=1e-6, rtol=0.0)

    def test_sac_resume_dir_without_resume_flag_resumes_existing_dir(self, tmp_path, monkeypatch):
        bc_ckpt, _ = _write_synthetic_bc_experiment(tmp_path)
        save_dir = _patch_tiny_sac_config(
            monkeypatch,
            tmp_path,
            bc_ckpt,
            MAX_TRAIN_STEPS=6,
            CHECKPOINT_INTERVAL=3,
            EVAL_INTERVAL=100,
        )

        exp_dir = save_dir / "2026-01-02_00-00-00_Existing"
        (exp_dir / "models").mkdir(parents=True)
        (exp_dir / "tb").mkdir(parents=True)
        agent = SACAgent(device="cpu", cfg=train_sac.cfg)
        train_sac.save_full_checkpoint(
            exp_dir,
            step=3,
            agent=agent,
            replay_buffer=make_populated_replay_buffer(n_online=3, device="cpu"),
            optimizer_states={},
            extra_info={"episode": 1, "best_eval_return": 0.0},
        )

        # Pass --resume-dir WITHOUT --resume
        train_sac.main(
            argv=["--resume-dir", str(exp_dir), "--device", "cpu", "--vehicles", "0", "--max-steps", "10", "--seed", "7"],
            env_factory=FakeTrainingEnv,
        )

        dirs = [d for d in save_dir.iterdir() if d.is_dir()]
        assert dirs == [exp_dir], f"--resume-dir alone created a new directory instead of resuming: {dirs}"
        assert (exp_dir / "models" / "checkpoint_step_6.pt").exists()

    def test_sac_resume_fails_fast_when_bc_anchor_checkpoint_missing(self, tmp_path, monkeypatch):
        bc_ckpt, _ = _write_synthetic_bc_experiment(tmp_path)
        save_dir = _patch_tiny_sac_config(
            monkeypatch,
            tmp_path,
            bc_ckpt,
            MAX_TRAIN_STEPS=6,
            CHECKPOINT_INTERVAL=3,
            EVAL_INTERVAL=100,
        )

        exp_dir = save_dir / "2026-01-03_00-00-00_MissingBC"
        (exp_dir / "models").mkdir(parents=True)
        (exp_dir / "tb").mkdir(parents=True)
        agent = SACAgent(device="cpu", cfg=train_sac.cfg)
        train_sac.save_full_checkpoint(exp_dir, step=3, agent=agent, replay_buffer=make_populated_replay_buffer(3, device="cpu"))

        # Delete .pt while keeping config.json so norm_stats loads, then resume must fail fast
        bc_ckpt.unlink()

        with pytest.raises(SystemExit) as exc_info:
            train_sac.main(
                argv=["--resume-dir", str(exp_dir), "--device", "cpu", "--vehicles", "0", "--max-steps", "10", "--seed", "7"],
                env_factory=FakeTrainingEnv,
            )
        assert "BC checkpoint not found" in str(exc_info.value)

    def test_sac_online_loop_does_not_mark_timeout_truncation_as_terminal_done(self, tmp_path, monkeypatch):
        bc_ckpt, _ = _write_synthetic_bc_experiment(tmp_path)
        save_dir = _patch_tiny_sac_config(
            monkeypatch,
            tmp_path,
            bc_ckpt,
            MAX_TRAIN_STEPS=5,
            CHECKPOINT_INTERVAL=5,
            EVAL_INTERVAL=100,
        )

        def _env_factory(*args, **kwargs):
            return FakeTrainingEnv(
                *args,
                episode_outcomes={
                    1: (3, False, True),   # step 3: timeout truncation -> done must be 0.0
                    2: (2, True, False),   # step 5: terminal crash     -> done must be 1.0
                },
                **kwargs,
            )

        train_sac.main(
            argv=["--device", "cpu", "--vehicles", "0", "--max-steps", "10", "--seed", "7"],
            env_factory=_env_factory,
        )

        exp_dir = next(d for d in save_dir.iterdir() if d.is_dir())
        loaded = train_sac.load_full_checkpoint(exp_dir, device="cpu")
        assert loaded is not None
        buf = loaded["checkpoint_state"]["replay_buffer"]
        assert buf.online_size == 5
        dones = buf.dones[:5, 0].tolist()
        assert dones == [0.0, 0.0, 0.0, 0.0, 1.0], f"Expected timeout done=0 and crash done=1, got {dones}"

    def test_sac_mid_episode_eval_does_not_corrupt_next_training_transition(self, tmp_path, monkeypatch):
        """
        Strict contract: when `EVAL_INTERVAL` triggers mid-episode on the shared `env`,
        `evaluate()` resets `env` and `wrapper`, so the outer training loop must NOT
        pair stale pre-eval `obs` with post-eval `env.step()` on the next step.
        """
        bc_ckpt, _ = _write_synthetic_bc_experiment(tmp_path)
        save_dir = _patch_tiny_sac_config(
            monkeypatch,
            tmp_path,
            bc_ckpt,
            MAX_TRAIN_STEPS=5,
            EVAL_INTERVAL=3,
            EVAL_EPISODES=1,
            CHECKPOINT_INTERVAL=5,
            UPDATE_AFTER=100,
        )

        def _env_factory(*args, **kwargs):
            return FakeTrainingEnv(
                *args,
                episode_outcomes={
                    1: (20, False, False),  # still running when EVAL_INTERVAL=3 triggers
                    2: (2, True, False),    # eval episode terminates at step 2
                    3: (20, False, False),  # clean post-eval training episode (if reset properly)
                },
                episode_speeds={1: 1.0, 2: 11.0, 3: 21.0},
                **kwargs,
            )

        train_sac.main(
            argv=["--device", "cpu", "--vehicles", "0", "--max-steps", "20", "--seed", "7"],
            env_factory=_env_factory,
        )

        exp_dir = next(d for d in save_dir.iterdir() if d.is_dir())
        loaded = train_sac.load_full_checkpoint(exp_dir, device="cpu")
        assert loaded is not None
        buf = loaded["checkpoint_state"]["replay_buffer"]
        assert buf.online_size == 5

        # Scalar index 2 is normalized ego_speed_x; within any single episode it is constant (diff == 0.0),
        # while crossing episodes produces a jump of 10.0 / 2.5 = 4.0 z-score units.
        vx_diffs = np.abs(buf.scalar_obs[:5, 2] - buf.next_scalar_obs[:5, 2])
        assert float(vx_diffs.max()) < 0.5, (
            f"Mid-episode eval corrupted replay transition across episodes: "
            f"per-step |vx_s - vx_s'| = {np.round(vx_diffs, 3).tolist()} "
            "(train_sac.py runs evaluate() on the shared env without resetting outer obs/episode state)"
        )

    def test_sac_window_size_3_pushes_obs_history_once_per_step(self, tmp_path, monkeypatch):
        """Regression test: train_sac must reuse preprocessed (grid, scalars) so ObsHistory pushes once/step."""
        bc_ckpt, _ = _write_synthetic_bc_experiment(tmp_path)
        monkeypatch.setattr(train_sac.bc_config, "WINDOW_SIZE", 3)
        save_dir = _patch_tiny_sac_config(
            monkeypatch,
            tmp_path,
            bc_ckpt,
            GRID_CHANNELS=15,
            LOAD_BC_WEIGHTS=False,
            MAX_TRAIN_STEPS=4,
            CHECKPOINT_INTERVAL=4,
            EVAL_INTERVAL=100,
        )

        class _MovingNpcEnv(FakeTrainingEnv):
            def _make_obs_for_step(self, step_num: int):
                from tests.factories import make_presence_grid

                return make_raw_obs(
                    presence=make_presence_grid(ego_val=9, npcs=[(13 + step_num, 5)], wall_cols=()),
                    ego_speed_x=5.0,
                )

            def reset(self, seed=None):
                self.episode_id += 1
                self.step_in_ep = 0
                return self._make_obs_for_step(0), {}

            def step(self, action):
                self.step_in_ep += 1
                info, _ = make_aligned_reward_pair(speed_ms=5.0)
                return self._make_obs_for_step(self.step_in_ep), 1.0, False, False, info

        train_sac.main(
            argv=["--device", "cpu", "--vehicles", "0", "--max-steps", "20", "--seed", "7"],
            env_factory=_MovingNpcEnv,
        )
        exp_dir = next(d for d in save_dir.iterdir() if d.is_dir())
        buf = train_sac.load_full_checkpoint(exp_dir, device="cpu")["checkpoint_state"]["replay_buffer"]
        # At transition t=3, grid_obs must hold frames (1, 2, 3) at NPC rows (14, 15, 16) — NOT duplicated!
        g3 = buf.grid_obs[3]
        assert g3[0, 14, 5] == 1.0 and g3[5, 15, 5] == 1.0 and g3[10, 16, 5] == 1.0

    def test_sac_resume_resets_replay_buffer_device_from_cuda_to_cpu(self, tmp_path, monkeypatch):
        """Regression test: resuming a CUDA-saved replay buffer on --device cpu must update buffer.device."""
        bc_ckpt, _ = _write_synthetic_bc_experiment(tmp_path)
        save_dir = _patch_tiny_sac_config(
            monkeypatch,
            tmp_path,
            bc_ckpt,
            MAX_TRAIN_STEPS=5,
            CHECKPOINT_INTERVAL=5,
            UPDATE_AFTER=1,
            BATCH_SIZE=2,
            EVAL_INTERVAL=100,
        )
        exp_dir = save_dir / "2026-01-06_00-00-00_CrossDev"
        (exp_dir / "models").mkdir(parents=True)
        (exp_dir / "tb").mkdir(parents=True)
        agent = SACAgent(device="cpu", cfg=train_sac.cfg)
        buf = make_populated_replay_buffer(n_online=6, device="cpu")
        buf.device = "cuda"  # simulate checkpoint saved on a GPU host
        train_sac.save_full_checkpoint(
            exp_dir, step=3, agent=agent, replay_buffer=buf, optimizer_states={}, extra_info={"episode": 1}
        )

        train_sac.main(
            argv=["--resume-dir", str(exp_dir), "--device", "cpu", "--vehicles", "0", "--max-steps", "10", "--seed", "7"],
            env_factory=FakeTrainingEnv,
        )
        loaded = train_sac.load_full_checkpoint(exp_dir, device="cpu")
        assert loaded is not None and loaded["checkpoint_state"]["step"] == 5
        assert str(loaded["checkpoint_state"]["replay_buffer"].device) == "cpu"

    def test_sac_online_loop_does_not_store_tick_failed_recovery_transition(self, tmp_path, monkeypatch):
        """
        Strict contract: when CarlaEnv.step() returns `info={'tick_failed_recovery': True}`
        (with `next_obs` coming from a freshly reset spawn), `train_sac` must NOT store a
        spliced `(pre_failure_obs, action, 0.0, new_spawn_obs, done=False)` transition.
        """
        bc_ckpt, _ = _write_synthetic_bc_experiment(tmp_path)
        save_dir = _patch_tiny_sac_config(
            monkeypatch,
            tmp_path,
            bc_ckpt,
            MAX_TRAIN_STEPS=3,
            CHECKPOINT_INTERVAL=3,
            EVAL_INTERVAL=100,
        )

        state = {"triggered": False}

        class _TickFailOnceEnv(FakeTrainingEnv):
            def step(self, action):
                if self.episode_id == 1 and self.step_in_ep == 1:
                    state["triggered"] = True
                    reset_obs, _ = self.reset()
                    return reset_obs, 0.0, False, True, {"tick_failed_recovery": True}
                return super().step(action)

        train_sac.main(
            argv=["--device", "cpu", "--vehicles", "0", "--max-steps", "10", "--seed", "7"],
            env_factory=_TickFailOnceEnv,
        )
        assert state["triggered"] is True
        exp_dir = next(d for d in save_dir.iterdir() if d.is_dir())
        buf = train_sac.load_full_checkpoint(exp_dir, device="cpu")["checkpoint_state"]["replay_buffer"]
        assert buf.online_size == 3, f"Expected 3 non-recovery transitions, got {buf.online_size}"
        vx_diffs = np.abs(buf.scalar_obs[: buf.online_size, 2] - buf.next_scalar_obs[: buf.online_size, 2])
        assert float(vx_diffs.max()) < 0.5, (
            f"train_sac stored a spliced tick_failed_recovery transition across unrelated spawns: "
            f"|vx_s - vx_s'| = {np.round(vx_diffs, 3).tolist()}"
        )

        # Inline run_eval_episode must also stop cleanly on tick_failed_recovery without logging 0.0 reward
        eval_env = _TickFailOnceEnv(max_steps=10)
        wrapper = CarlaObsWrapper(norm_stats=make_sample_norm_stats(), device="cpu")
        eval_res = train_sac.run_eval_episode(eval_env, SACAgent(device="cpu", cfg=train_sac.cfg), wrapper, max_steps=10)
        assert eval_res["end_reason"] == "tick_failed_recovery"
        assert eval_res["length"] == 1


# ---------------------------------------------------------------------------
# Group 3: AWAC Checkpointing, Resume & Online Loop Contracts
# ---------------------------------------------------------------------------


class TestAWACCheckpointingAndTrainingLoopContracts:
    def test_awac_save_and_load_full_checkpoint_happy_path_and_cleanup(self, tmp_path):
        exp_dir = tmp_path / "awac_exp"
        models_dir = exp_dir / "models"
        models_dir.mkdir(parents=True)

        awac_cfg = make_awac_cfg(BATCH_SIZE=4)
        agent = AWACAgent(device="cpu", cfg=awac_cfg)
        agent.train_step = 19
        best_path = models_dir / "best_model.pt"
        agent.save(best_path)

        buf = make_populated_replay_buffer(n_online=8, device="cpu", seed=5)
        for step in (5000, 10000, 15000):
            train_awac.save_full_checkpoint(
                exp_dir,
                step=step,
                agent=agent,
                replay_buffer=buf if step == 15000 else None,
                optimizer_states={
                    "actor_opt": agent.actor_opt.state_dict(),
                    "critic_opt": agent.critic_opt.state_dict(),
                },
                extra_info={"episode": step // 5000, "best_eval_return": 7.5},
            )

        train_awac.cleanup_old_checkpoints(exp_dir, keep=1)
        assert best_path.exists()
        assert not (models_dir / "checkpoint_step_5000.pt").exists()
        assert (models_dir / "checkpoint_step_15000.pt").exists()

        loaded = train_awac.load_full_checkpoint(exp_dir, device="cpu")
        assert loaded is not None
        assert loaded["checkpoint_state"]["step"] == 15000
        assert len(loaded["checkpoint_state"]["replay_buffer"]) == 8

    def test_awac_load_full_checkpoint_falls_back_past_corrupt_and_unpaired_latest(self, tmp_path):
        """
        Strict contract: `train_awac.load_full_checkpoint` must verify step pairing and
        fall back to the newest valid complete checkpoint when the latest `.pkl` is
        corrupt or unpaired (matching `train_sac.load_full_checkpoint`).
        """
        exp_dir = tmp_path / "awac_fallback"
        models_dir = exp_dir / "models"
        models_dir.mkdir(parents=True)
        agent = AWACAgent(device="cpu", cfg=make_awac_cfg())

        # Valid step 5000 pair
        train_awac.save_full_checkpoint(exp_dir, step=5000, agent=agent, extra_info={"ok": 5000})

        # Corrupt step 10000 .pkl + valid step 10000 .pt
        agent.save(models_dir / "checkpoint_step_10000.pt")
        (models_dir / "checkpoint_state_10000.pkl").write_bytes(b"\x80\x04TRUNCATED_BAD_PICKLE")

        loaded = train_awac.load_full_checkpoint(exp_dir, device="cpu")
        assert loaded is not None
        assert loaded["checkpoint_state"]["step"] == 5000
        assert loaded["model_path"] == models_dir / "checkpoint_step_5000.pt"

    def test_awac_resume_dir_without_resume_flag_resumes_existing_dir(self, tmp_path, monkeypatch):
        """
        Strict contract: passing `--resume-dir <path>` explicitly requests resuming that
        directory and must not require a redundant `--resume` flag.
        """
        bc_ckpt, _ = _write_synthetic_bc_experiment(tmp_path)
        save_dir = _patch_tiny_awac_config(
            monkeypatch,
            tmp_path,
            bc_ckpt,
            MAX_TRAIN_STEPS=6,
            CHECKPOINT_INTERVAL=3,
            OFFLINE_PRETRAIN_STEPS=0,
        )

        exp_dir = save_dir / "2026-01-04_00-00-00_awac_Existing"
        (exp_dir / "models").mkdir(parents=True)
        (exp_dir / "tb").mkdir(parents=True)
        agent = AWACAgent(device="cpu", cfg=train_awac.cfg)
        train_awac.save_full_checkpoint(
            exp_dir,
            step=3,
            agent=agent,
            replay_buffer=make_populated_replay_buffer(n_online=3, device="cpu"),
            optimizer_states={},
            extra_info={"episode": 1, "best_eval_return": 0.0},
        )

        # Pass --resume-dir WITHOUT --resume
        train_awac.main(
            argv=["--resume-dir", str(exp_dir), "--device", "cpu", "--max-steps", "10", "--seed", "7"],
            env_factory=FakeTrainingEnv,
        )

        dirs = [d for d in save_dir.iterdir() if d.is_dir()]
        assert dirs == [exp_dir], (
            f"train_awac ignored --resume-dir without --resume and created a new directory: {dirs}"
        )

    def test_awac_resume_restores_rng_state(self, tmp_path, monkeypatch):
        """
        Strict contract: `train_awac.save_full_checkpoint` stores Python/NumPy/Torch `rng_state`,
        so resuming must restore those RNG streams rather than continuing from the CLI seed.
        """
        bc_ckpt, _ = _write_synthetic_bc_experiment(tmp_path)
        save_dir = _patch_tiny_awac_config(
            monkeypatch,
            tmp_path,
            bc_ckpt,
            MAX_TRAIN_STEPS=4,
            CHECKPOINT_INTERVAL=4,
            OFFLINE_PRETRAIN_STEPS=0,
        )

        exp_dir = save_dir / "2026-01-05_00-00-00_awac_RNG"
        (exp_dir / "models").mkdir(parents=True)
        (exp_dir / "tb").mkdir(parents=True)
        agent = AWACAgent(device="cpu", cfg=train_awac.cfg)

        # Save checkpoint at known RNG state and record the exact next draws
        seed_everything(12345)
        train_awac.save_full_checkpoint(
            exp_dir,
            step=4,
            agent=agent,
            replay_buffer=make_populated_replay_buffer(n_online=4, device="cpu"),
            optimizer_states={},
            extra_info={"episode": 1, "best_eval_return": 0.0},
        )
        expected_py = random.random()
        expected_np = float(np.random.rand())
        expected_torch = float(torch.rand(1).item())

        # Resume with a completely different CLI seed; MAX_TRAIN_STEPS == saved step (4) exits cleanly after restore
        train_awac.main(
            argv=["--resume", "--resume-dir", str(exp_dir), "--device", "cpu", "--max-steps", "10", "--seed", "99999"],
            env_factory=FakeTrainingEnv,
        )

        got_py = random.random()
        got_np = float(np.random.rand())
        got_torch = float(torch.rand(1).item())

        assert got_py == pytest.approx(expected_py, abs=1e-12), (
            f"train_awac resume did not restore Python RNG state ({got_py} != {expected_py})"
        )
        assert got_np == pytest.approx(expected_np, abs=1e-12), (
            f"train_awac resume did not restore NumPy RNG state ({got_np} != {expected_np})"
        )
        assert got_torch == pytest.approx(expected_torch, abs=1e-6), (
            f"train_awac resume did not restore Torch RNG state ({got_torch} != {expected_torch})"
        )

    def test_awac_online_loop_does_not_mark_timeout_truncation_as_terminal_done(self, tmp_path, monkeypatch):
        """
        Strict contract: max-steps timeout (`truncated=True, terminated=False`) must store
        `done=0.0` in the replay buffer so Bellman backups bootstrap through episode time limits.
        """
        bc_ckpt, _ = _write_synthetic_bc_experiment(tmp_path)
        save_dir = _patch_tiny_awac_config(
            monkeypatch,
            tmp_path,
            bc_ckpt,
            MAX_TRAIN_STEPS=5,
            CHECKPOINT_INTERVAL=5,
            SAVE_BUFFER_EVERY=1,
            OFFLINE_PRETRAIN_STEPS=0,
        )

        def _env_factory(*args, **kwargs):
            return FakeTrainingEnv(
                *args,
                episode_outcomes={
                    1: (3, False, True),   # step 3: timeout truncation -> done must be 0.0
                    2: (2, True, False),   # step 5: terminal crash     -> done must be 1.0
                },
                **kwargs,
            )

        train_awac.main(
            argv=["--device", "cpu", "--max-steps", "10", "--seed", "7"],
            env_factory=_env_factory,
        )

        exp_dir = next(d for d in save_dir.iterdir() if d.is_dir())
        loaded = train_awac.load_full_checkpoint(exp_dir, device="cpu")
        assert loaded is not None
        buf = loaded["checkpoint_state"]["replay_buffer"]
        assert buf.online_size == 5
        dones = buf.dones[:5, 0].tolist()
        assert dones == [0.0, 0.0, 0.0, 0.0, 1.0], (
            f"train_awac stored done=1.0 on max-steps timeout truncation (got {dones}); "
            "train_awac.py:355 sets `done = terminated or truncated` instead of `done = terminated`"
        )

    def test_awac_cleanup_preserves_last_complete_pair_and_save_survives_write_error(self, tmp_path, monkeypatch):
        exp_dir = tmp_path / "awac_safe"
        models_dir = exp_dir / "models"
        models_dir.mkdir(parents=True)
        agent = AWACAgent(device="cpu", cfg=make_awac_cfg())

        train_awac.save_full_checkpoint(exp_dir, step=5000, agent=agent, extra_info={"tag": 5000})
        agent.save(models_dir / "checkpoint_step_10000.pt")  # unpaired .pt after failed .pkl
        train_awac.cleanup_old_checkpoints(exp_dir, keep=1)
        loaded = train_awac.load_full_checkpoint(exp_dir, device="cpu")
        assert loaded is not None and loaded["checkpoint_state"]["step"] == 5000

        monkeypatch.setattr(pickle, "dump", lambda *a, **kw: (_ for _ in ()).throw(OSError(28, "No space")))
        mp, sp = train_awac.save_full_checkpoint(exp_dir, step=15000, agent=agent)
        assert mp is not None and mp.exists() and sp is None
        assert not (models_dir / "checkpoint_state_15000.pkl.tmp").exists()

    def test_awac_mid_episode_eval_isolation_and_resume_latest_cross_device(self, tmp_path, monkeypatch):
        bc_ckpt, _ = _write_synthetic_bc_experiment(tmp_path)
        save_dir = _patch_tiny_awac_config(
            monkeypatch,
            tmp_path,
            bc_ckpt,
            MAX_TRAIN_STEPS=5,
            EVAL_INTERVAL=3,
            EVAL_EPISODES=1,
            CHECKPOINT_INTERVAL=5,
            SAVE_BUFFER_EVERY=1,
            UPDATE_AFTER=100,
        )

        def _env_factory(*args, **kwargs):
            return FakeTrainingEnv(
                *args,
                episode_outcomes={1: (20, False, False), 2: (2, True, False), 3: (20, False, False)},
                episode_speeds={1: 1.0, 2: 11.0, 3: 21.0},
                **kwargs,
            )

        train_awac.main(argv=["--device", "cpu", "--max-steps", "20", "--seed", "7"], env_factory=_env_factory)
        run_dir = next(d for d in save_dir.iterdir() if d.is_dir())
        buf = train_awac.load_full_checkpoint(run_dir, device="cpu")["checkpoint_state"]["replay_buffer"]
        vx_diffs = np.abs(buf.scalar_obs[:5, 2] - buf.next_scalar_obs[:5, 2])
        assert float(vx_diffs.max()) < 0.5

        # Simulate GPU-saved buffer and resume with --resume (without --resume-dir) on CPU
        buf.device = "cuda"
        agent = AWACAgent(device="cpu", cfg=train_awac.cfg)
        train_awac.save_full_checkpoint(
            run_dir, step=5, agent=agent, replay_buffer=buf, optimizer_states={}, extra_info={"episode": 2}
        )
        monkeypatch.setattr(train_awac.cfg, "MAX_TRAIN_STEPS", 7)
        monkeypatch.setattr(train_awac.cfg, "CHECKPOINT_INTERVAL", 7)
        monkeypatch.setattr(train_awac.cfg, "EVAL_INTERVAL", 100)
        monkeypatch.setattr(train_awac.cfg, "UPDATE_AFTER", 1)

        train_awac.main(argv=["--resume", "--device", "cpu", "--max-steps", "20", "--seed", "7"], env_factory=FakeTrainingEnv)
        assert [d for d in save_dir.iterdir() if d.is_dir()] == [run_dir]
        loaded2 = train_awac.load_full_checkpoint(run_dir, device="cpu")
        assert loaded2 is not None and loaded2["checkpoint_state"]["step"] == 7
        assert str(loaded2["checkpoint_state"]["replay_buffer"].device) == "cpu"

    def test_awac_online_loop_does_not_store_tick_failed_recovery_transition(self, tmp_path, monkeypatch):
        """
        Strict contract: `train_awac` must skip storing `info={'tick_failed_recovery': True}`
        transitions so unrelated spawns are never spliced in the replay buffer.
        """
        bc_ckpt, _ = _write_synthetic_bc_experiment(tmp_path)
        save_dir = _patch_tiny_awac_config(
            monkeypatch,
            tmp_path,
            bc_ckpt,
            MAX_TRAIN_STEPS=3,
            CHECKPOINT_INTERVAL=3,
            SAVE_BUFFER_EVERY=1,
            EVAL_INTERVAL=100,
        )

        state = {"triggered": False}

        class _TickFailOnceEnv(FakeTrainingEnv):
            def step(self, action):
                if self.episode_id == 1 and self.step_in_ep == 1:
                    state["triggered"] = True
                    reset_obs, _ = self.reset()
                    return reset_obs, 0.0, False, True, {"tick_failed_recovery": True}
                return super().step(action)

        train_awac.main(argv=["--device", "cpu", "--max-steps", "10", "--seed", "7"], env_factory=_TickFailOnceEnv)
        assert state["triggered"] is True
        exp_dir = next(d for d in save_dir.iterdir() if d.is_dir())
        buf = train_awac.load_full_checkpoint(exp_dir, device="cpu")["checkpoint_state"]["replay_buffer"]
        assert buf.online_size == 3, f"Expected 3 non-recovery transitions, got {buf.online_size}"
        vx_diffs = np.abs(buf.scalar_obs[: buf.online_size, 2] - buf.next_scalar_obs[: buf.online_size, 2])
        assert float(vx_diffs.max()) < 0.5, (
            f"train_awac stored a spliced tick_failed_recovery transition across unrelated spawns: "
            f"|vx_s - vx_s'| = {np.round(vx_diffs, 3).tolist()}"
        )

        # Inline run_eval_episode must also stop cleanly on tick_failed_recovery without logging 0.0 reward
        eval_env = _TickFailOnceEnv(max_steps=10)
        wrapper = CarlaObsWrapper(norm_stats=make_sample_norm_stats(), device="cpu")
        eval_res = train_awac.run_eval_episode(eval_env, AWACAgent(device="cpu", cfg=train_awac.cfg), wrapper, max_steps=10)
        assert eval_res["end_reason"] == "tick_failed_recovery"
        assert eval_res["length"] == 1
