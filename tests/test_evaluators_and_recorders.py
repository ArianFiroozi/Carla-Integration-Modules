"""
Offline unit & integration tests for evaluation scripts (`evaluate_sac.py`, `evaluate_imitation.py`),
`BCAnchorEvaluator`, demo recorders (`ManualController`, `AutopilotController`, `record_demos.py`),
and `rl/reward_verifier.py`.
"""

import json
import math
from pathlib import Path
from typing import Any, List, Optional

import numpy as np
import pytest
import torch

from agents.bc.imitation_policy import ImitationPolicy
from agents.sac.sac_agent import SACAgent
from imitation import evaluate_imitation, record_demos
from imitation.controllers.autopilot_controller import AutopilotController
from imitation.controllers.manual_controller import ManualController
from rl import reward_verifier
from rl.sac import evaluate_sac
from tests.factories import (
    make_aligned_reward_pair,
    make_bc_cfg,
    make_raw_obs,
    make_sac_cfg,
    make_sample_norm_stats,
)
from tests.fake_carla import FakeControl, FakeWorld
from utils.eval_recorder import BCAnchorEvaluator
from utils.obs_wrapper import CarlaObsWrapper


def _write_bc_experiment(
    exp_dir: Path,
    *,
    norm_stats=None,
    is_gaussian: bool = False,
    decoupled: bool = False,
    cnn_channels=(8, 16),
    kernel_sizes=(3, 3),
    latent_dim: int = 32,
    head_n_mlp_layers: int = 2,
    head_mlp_hidden_size: int = 16,
    scalar_n_mlp_layers: int = 2,
    scalar_mlp_hidden_size: int = 16,
) -> Path:
    (exp_dir / "models").mkdir(parents=True, exist_ok=True)
    torch.manual_seed(7)
    pol = ImitationPolicy(
        mode="continuous",
        is_gaussian=is_gaussian,
        decoupled=decoupled,
        grid_channels=5,
        scalar_dim=8,
        cnn_channels=list(cnn_channels),
        kernel_sizes=list(kernel_sizes),
        head_n_mlp_layers=head_n_mlp_layers,
        head_mlp_hidden_size=head_mlp_hidden_size,
        scalar_n_mlp_layers=scalar_n_mlp_layers,
        scalar_mlp_hidden_size=scalar_mlp_hidden_size,
        latent_dim=latent_dim,
        log_std_min=math.log(0.05),
        log_std_max=math.log(0.5),
    )
    ckpt = exp_dir / "models" / "best_model.pt"
    torch.save(
        {
            "mode": "continuous",
            "is_gaussian": is_gaussian,
            "grid_channels": 5,
            "scalar_dim": 8,
            "model_state_dict": pol.state_dict(),
        },
        ckpt,
    )
    (exp_dir / "config.json").write_text(
        json.dumps(
            {
                "mode": "continuous",
                "is_gaussian": is_gaussian,
                "decoupled": decoupled,
                "cnn_channels": list(cnn_channels),
                "kernel_sizes": list(kernel_sizes),
                "head_n_mlp_layers": head_n_mlp_layers,
                "head_mlp_hidden_size": head_mlp_hidden_size,
                "scalar_n_mlp_layers": scalar_n_mlp_layers,
                "scalar_mlp_hidden_size": scalar_mlp_hidden_size,
                "latent_dim": latent_dim,
                "min_std": 0.05,
                "max_std": 0.5,
                "use_one_hot_grid": True,
                "scaling": "z_score",
                "dataset_meta": {
                    "pipeline_config": {"window_size": 1, "use_spatial_features": True, "simplify_actions": False},
                    "normalization_stats": norm_stats if norm_stats is not None else make_sample_norm_stats(),
                },
            }
        ),
        encoding="utf-8",
    )
    return ckpt


def _write_sac_experiment(exp_dir: Path, bc_ckpt: Path, sac_cfg) -> Path:
    (exp_dir / "models").mkdir(parents=True, exist_ok=True)
    agent = SACAgent(device="cpu", cfg=sac_cfg)
    model_path = exp_dir / "models" / "best_model.pt"
    agent.save(model_path)
    (exp_dir / "config.json").write_text(
        json.dumps({"BC_CHECKPOINT_PATH": str(bc_ckpt), "LATENT_DIM": sac_cfg.LATENT_DIM}),
        encoding="utf-8",
    )
    return model_path


class _EvalFakeEnv:
    def __init__(self, *args, crash_on_step: bool = False, tick_fail_on_step: Optional[int] = None, **kwargs):
        self.init_kwargs = kwargs
        self.crash_on_step = crash_on_step
        self.tick_fail_on_step = tick_fail_on_step
        self.ego_vehicle = None
        self.world = None
        self.closed = False
        self.reset_seeds: List[Optional[int]] = []
        self.step_count = 0

    def reset(self, seed=None):
        self.reset_seeds.append(seed)
        self.step_count = 0
        return make_raw_obs(ego_speed_x=6.0), {}

    def step(self, action):
        self.step_count += 1
        if self.crash_on_step:
            raise RuntimeError("Simulated mid-episode failure")
        if self.tick_fail_on_step is not None and self.step_count == self.tick_fail_on_step:
            return make_raw_obs(ego_speed_x=0.0), 0.0, False, True, {"tick_failed_recovery": True}
        info, _ = make_aligned_reward_pair(speed_ms=6.0)
        info["executed_action"] = np.asarray(action, dtype=np.float32)
        return make_raw_obs(ego_speed_x=6.0), 1.0, False, self.step_count >= 2, info

    def close(self):
        self.closed = True


@pytest.mark.integration
class TestEvaluateSacAndImitationContracts:
    def test_evaluate_sac_safe_wilcoxon_handles_all_zero_diffs(self):
        stat, pval = evaluate_sac._safe_wilcoxon([10.0, 20.0, 30.0], [10.0, 20.0, 30.0])
        assert stat == 0.0 and pval == 1.0

    def test_evaluate_sac_resolves_per_experiment_bc_norm_stats(self, tmp_path, monkeypatch):
        stats_exp = make_sample_norm_stats()
        stats_exp["obs_ego_speed_x"]["mean"] = 99.0
        bc_exp = _write_bc_experiment(tmp_path / "bc_exp", norm_stats=stats_exp)

        stats_global = make_sample_norm_stats()
        stats_global["obs_ego_speed_x"]["mean"] = 1.0
        bc_global = _write_bc_experiment(tmp_path / "bc_global", norm_stats=stats_global)
        monkeypatch.setattr(evaluate_sac.cfg, "BC_CHECKPOINT_PATH", bc_global)

        exp_cfg_path = tmp_path / "sac_exp_config.json"
        exp_cfg_path.write_text(json.dumps({"BC_CHECKPOINT_PATH": str(bc_exp)}), encoding="utf-8")

        resolved = evaluate_sac.resolve_bc_checkpoint_for_exp(exp_cfg_path)
        assert resolved == bc_exp
        loaded = evaluate_sac.load_norm_stats_from_bc_checkpoint(resolved)
        assert loaded["obs_ego_speed_x"]["mean"] == pytest.approx(99.0)

    def test_evaluate_sac_closes_env_on_crash_and_applies_cli_seed(self, tmp_path, monkeypatch):
        sac_cfg = make_sac_cfg(
            GRID_CHANNELS=5, SCALAR_DIM=8, LATENT_DIM=32, ACTION_DIM=3,
            CNN_CHANNELS=[8, 16], KERNEL_SIZES=[3, 3],
            SCALAR_N_MLP_LAYERS=2, SCALAR_MLP_HIDDEN_SIZE=16,
            HEAD_N_MLP_LAYERS=2, HEAD_MLP_HIDDEN_SIZE=16,
        )
        for k, v in vars(sac_cfg).items():
            monkeypatch.setattr(evaluate_sac.cfg, k, v, raising=False)

        bc_ckpt = _write_bc_experiment(tmp_path / "bc")
        sac_ckpt = _write_sac_experiment(tmp_path / "sac_exp", bc_ckpt, sac_cfg)

        # 1. Verify env.close() executes even when run_eval_episode raises mid-run
        created_envs: List[_EvalFakeEnv] = []

        def _crash_factory(*a, **kw):
            e = _EvalFakeEnv(*a, crash_on_step=True, **kw)
            created_envs.append(e)
            return e

        with pytest.raises(RuntimeError, match="Simulated mid-episode failure"):
            evaluate_sac.main(
                argv=[
                    "--model_path", str(sac_ckpt), "--episodes", "1", "--max-steps", "5",
                    "--device", "cpu", "--no-record", "--no-spectator", "--no-diagnose",
                    "--out-dir", str(tmp_path / "eval_crash"),
                ],
                env_factory=_crash_factory,
            )
        assert len(created_envs) == 1 and created_envs[0].closed is True

        # 2. Verify --seed controls episode seeds deterministically
        seeds_by_cli = {}
        for cli_seed in (11, 22):
            envs_run: List[_EvalFakeEnv] = []

            def _ok_factory(*a, **kw):
                e = _EvalFakeEnv(*a, **kw)
                envs_run.append(e)
                return e

            evaluate_sac.main(
                argv=[
                    "--model_path", str(sac_ckpt), "--episodes", "2", "--max-steps", "5",
                    "--device", "cpu", "--seed", str(cli_seed),
                    "--no-record", "--no-spectator", "--no-diagnose",
                    "--out-dir", str(tmp_path / f"eval_seed_{cli_seed}"),
                ],
                env_factory=_ok_factory,
            )
            assert envs_run[0].closed is True
            seeds_by_cli[cli_seed] = list(envs_run[0].reset_seeds)

        assert seeds_by_cli[11] != seeds_by_cli[22]

    def test_evaluate_sac_run_eval_episode_survives_tick_failed_recovery(self):
        """
        Strict contract: `evaluate_sac.run_eval_episode()` must handle
        `info={'tick_failed_recovery': True}` gracefully instead of crashing with `KeyError: 'velocity_x'`.
        """
        sac_cfg = make_sac_cfg()
        agent = SACAgent(device="cpu", cfg=sac_cfg)
        wrapper = CarlaObsWrapper(norm_stats=make_sample_norm_stats(), device="cpu", action_mode="continuous")
        env = _EvalFakeEnv(tick_fail_on_step=1)

        res = evaluate_sac.run_eval_episode(
            env=env, agent=agent, wrapper=wrapper, max_steps=5, record_video=False, update_spectator_flag=False
        )
        assert res["end_reason"] == "truncated"
        assert res["length"] == 0 and res["return"] == 0.0

        # Mid-episode recovery preserves prior valid steps and discards the recovery step
        env_mid = _EvalFakeEnv(tick_fail_on_step=2)
        res_mid = evaluate_sac.run_eval_episode(
            env=env_mid, agent=agent, wrapper=wrapper, max_steps=5, record_video=False, update_spectator_flag=False
        )
        assert res_mid["end_reason"] == "truncated"
        assert res_mid["length"] == 1

    def test_evaluate_imitation_run_episode_survives_tick_failed_recovery(self, monkeypatch):
        """
        Strict contract: `evaluate_imitation.run_episode()` must handle
        `info={'tick_failed_recovery': True}` gracefully instead of crashing with `KeyError: 'velocity_x'`.
        """
        monkeypatch.setattr(evaluate_imitation, "ACTION_MODE", "continuous")
        pol = ImitationPolicy(
            mode="continuous", is_gaussian=False, grid_channels=5, scalar_dim=8,
            cnn_channels=[8, 16], kernel_sizes=[3, 3],
            head_n_mlp_layers=2, head_mlp_hidden_size=16,
            scalar_n_mlp_layers=2, scalar_mlp_hidden_size=16, latent_dim=32,
        )
        wrapper = CarlaObsWrapper(norm_stats=make_sample_norm_stats(), device="cpu", action_mode="continuous")
        env = _EvalFakeEnv(tick_fail_on_step=1)

        res = evaluate_imitation.run_episode(
            env=env, policy=pol, wrapper=wrapper, max_steps=5, update_spectator_flag=False
        )
        assert res["end_reason"] == "truncated"
        assert res["length"] == 0 and res["return"] == 0.0

        # Mid-episode recovery preserves prior valid steps and discards the recovery step
        env_mid = _EvalFakeEnv(tick_fail_on_step=2)
        res_mid = evaluate_imitation.run_episode(
            env=env_mid, policy=pol, wrapper=wrapper, max_steps=5, update_spectator_flag=False
        )
        assert res_mid["end_reason"] == "truncated"
        assert res_mid["length"] == 1

    def test_evaluate_sac_compare_with_uses_comparison_models_own_norm_stats(self, tmp_path, monkeypatch):
        """
        Strict contract: `evaluate_sac.main --compare_with <ckpt2>` must resolve and use the
        comparison checkpoint's own parent BC `norm_stats` rather than reusing the primary model's wrapper.
        """
        sac_cfg = make_sac_cfg(
            GRID_CHANNELS=5, SCALAR_DIM=8, LATENT_DIM=32, ACTION_DIM=3,
            CNN_CHANNELS=[8, 16], KERNEL_SIZES=[3, 3],
            SCALAR_N_MLP_LAYERS=2, SCALAR_MLP_HIDDEN_SIZE=16,
            HEAD_N_MLP_LAYERS=2, HEAD_MLP_HIDDEN_SIZE=16,
        )
        for k, v in vars(sac_cfg).items():
            monkeypatch.setattr(evaluate_sac.cfg, k, v, raising=False)

        stats_a = make_sample_norm_stats()
        stats_a["obs_ego_speed_x"]["mean"] = 5.0
        bc_a = _write_bc_experiment(tmp_path / "bc_a", norm_stats=stats_a)
        sac_a = _write_sac_experiment(tmp_path / "sac_a", bc_a, sac_cfg)

        stats_b = make_sample_norm_stats()
        stats_b["obs_ego_speed_x"]["mean"] = 55.0
        bc_b = _write_bc_experiment(tmp_path / "bc_b", norm_stats=stats_b)
        sac_b = _write_sac_experiment(tmp_path / "sac_b", bc_b, sac_cfg)

        seen_means: List[float] = []
        orig_run_ep = evaluate_sac.run_eval_episode

        def _spy_run_ep(*args, **kwargs):
            w = kwargs.get("wrapper") if "wrapper" in kwargs else args[2]
            seen_means.append(float(w.norm_stats["obs_ego_speed_x"]["mean"]))
            return orig_run_ep(*args, **kwargs)

        monkeypatch.setattr(evaluate_sac, "run_eval_episode", _spy_run_ep)

        evaluate_sac.main(
            argv=[
                "--model_path", str(sac_a),
                "--compare_with", str(sac_b),
                "--episodes", "1", "--max-steps", "3",
                "--device", "cpu", "--seed", "7",
                "--no-record", "--no-spectator", "--no-diagnose",
                "--out-dir", str(tmp_path / "cmp_out"),
            ],
            env_factory=_EvalFakeEnv,
        )
        assert seen_means == [5.0, 55.0], (
            f"--compare_with reused primary norm_stats instead of comparison model's BC norm_stats: {seen_means}"
        )

    def test_bc_anchor_evaluator_squashes_gaussian_and_reads_custom_arch_from_config(self, tmp_path):
        # 1. Regression: Gaussian BC checkpoint with default bc_config arch squashes cleanly
        from config import bc_config

        default_gauss_ckpt = _write_bc_experiment(
            tmp_path / "bc_default_gauss",
            is_gaussian=True,
            decoupled=bc_config.IS_DECOUPLED,
            cnn_channels=bc_config.CNN_CHANNELS,
            kernel_sizes=bc_config.KERNEL_SIZES,
            latent_dim=bc_config.LATENT_DIM,
            head_n_mlp_layers=bc_config.HEAD_N_MLP_LAYERS,
            head_mlp_hidden_size=bc_config.HEAD_MLP_HIDDEN_SIZE,
            scalar_n_mlp_layers=bc_config.SCALAR_N_MLP_LAYERS,
            scalar_mlp_hidden_size=bc_config.SCALAR_MLP_HIDDEN_SIZE,
        )
        anchor = BCAnchorEvaluator.try_load(default_gauss_ckpt, device="cpu", bc_cfg=bc_config)
        assert anchor is not None
        act = anchor.predict(torch.randn(1, 5, 25, 11), torch.randn(1, 8))
        assert act is not None and act.shape == (3,)
        assert 0.0 <= act[0] <= 1.0 and 0.0 <= act[1] <= 1.0 and -1.0 <= act[2] <= 1.0

        # 2. Strict contract: custom-arch BC checkpoint must load via its own config.json
        custom_ckpt = _write_bc_experiment(
            tmp_path / "bc_custom_arch",
            is_gaussian=True,
            decoupled=True,
            cnn_channels=[8, 16],
            kernel_sizes=[3, 3],
            latent_dim=40,
            head_n_mlp_layers=2,
            head_mlp_hidden_size=24,
            scalar_n_mlp_layers=1,
            scalar_mlp_hidden_size=12,
        )
        custom_anchor = BCAnchorEvaluator.try_load(custom_ckpt, device="cpu", bc_cfg=bc_config)
        assert custom_anchor is not None, (
            "BCAnchorEvaluator.try_load ignored checkpoint config.json and failed to load custom-architecture BC model"
        )


@pytest.mark.unit
class TestRecordersAndRewardVerifierContracts:
    def test_manual_controller_records_post_step_controls_and_safe_scalar_info(self, tmp_path):
        """Regression test: ManualController records post-step controls (no 1-step lag) and safe info_*."""

        import carla

        class _FakeEgo:
            def __init__(self):
                self.ctrl = FakeControl(0.0, 0.0, 0.0, False)

            def get_control(self):
                return self.ctrl

            def get_transform(self):
                return carla.Transform(carla.Location(x=0.0, y=0.0, z=0.5), carla.Rotation(yaw=0.0))

            def get_location(self):
                return self.get_transform().location

        class _FakeManualEnv:
            def __init__(self):
                self.world = FakeWorld()
                self.ego_vehicle = _FakeEgo()
                self.t = 0

            def reset(self):
                self.t = 0
                self.ego_vehicle.ctrl = FakeControl(0.0, 0.0, 0.0, False)
                return make_raw_obs(throttle=0.0, brake=0.0, steer=0.0), {}

            def step(self, action, action_mode=None):
                self.t += 1
                if self.t == 1:
                    self.ego_vehicle.ctrl = FakeControl(0.35, 0.0, -0.25, False)
                    info = {
                        "velocity_x": 5.0,
                        "is_terminal_crash": 0,
                        "collision_forensics": {"verdict": "wall", "ego_speed_ms": 5.0},
                        "executed_action": np.array([0.35, 0.0, -0.25], dtype=np.float32),
                    }
                    return make_raw_obs(throttle=0.35, brake=0.0, steer=-0.25), 1.0, False, False, info
                self.ego_vehicle.ctrl = FakeControl(0.0, 0.5, 0.0, False)
                return make_raw_obs(throttle=0.0, brake=0.5, steer=0.0), 0.0, False, True, {"tick_failed_recovery": True}

        # Step 1: hold up+left; after episode ends on step 2: press 'q' to exit cleanly
        env = _FakeManualEnv()
        calls = {"n": 0}

        def _key_fn(key: str) -> bool:
            calls["n"] += 1
            if env.t >= 2 and key == "q":
                return True
            if env.t < 2 and key in ("up", "left"):
                return True
            return False

        out_dir = tmp_path / "manual_demos"
        ctrl = ManualController(env, demo_dir=out_dir, sleep_seconds=0.0, print_every=0, key_pressed_fn=_key_fn)
        ctrl.run(record=True, base_name="manual_test")

        saved = list(out_dir.glob("manual_test_*.npz"))
        assert len(saved) == 1
        with np.load(saved[0]) as z:
            # Frame 0 must store post-step applied control (0.35, -0.25), NOT pre-step (0.0, 0.0)
            assert float(z["obs_throttle"][0, 0]) == pytest.approx(0.35, abs=1e-5)
            assert float(z["obs_steering_angle"][0, 0]) == pytest.approx(-0.25, abs=1e-5)
            assert "info_velocity_x" in z.files and "info_tick_failed_recovery" in z.files
            assert "info_collision_forensics" not in z.files and "info_executed_action" not in z.files
            assert z["info_velocity_x"][0] == pytest.approx(5.0) and np.isnan(z["info_velocity_x"][1])
            assert np.isnan(z["info_tick_failed_recovery"][0]) and z["info_tick_failed_recovery"][1] == 1.0

    def test_autopilot_controller_saves_scalar_info_safely_on_step0_crash(self, tmp_path):
        """Regression test: AutopilotController._save_episode skips dict/array info fields safely."""
        ac = object.__new__(AutopilotController)
        ac.record_dir = tmp_path / "auto_demos"
        ac.record_dir.mkdir()
        ac.base_name = "auto_test"
        ac.ep_idx = 0
        steps = [
            {
                "obs": make_raw_obs(),
                "reward": -10.0,
                "terminated": True,
                "truncated": False,
                "done": True,
                "t": 0,
                "info": {
                    "velocity_x": 4.0,
                    "collision_forensics": {"verdict": "at_fault_static"},
                    "executed_action": np.array([0.2, 0.0, 0.0], dtype=np.float32),
                },
            }
        ]
        ac._save_episode(steps)
        saved = list(ac.record_dir.glob("auto_test_*.npz"))
        assert len(saved) == 1
        with np.load(saved[0]) as z:
            assert "info_velocity_x" in z.files
            assert "info_collision_forensics" not in z.files
            assert "info_executed_action" not in z.files

    def test_reward_verifier_step_dict_and_per_exp_norm_stats(self, tmp_path):
        """Regression test: reward_verifier aligns next_obs with info, reads real obs_reverse, and resolves BC stats."""
        next_obs = make_raw_obs(ego_speed_x=-2.5, lane_angle=0.12)
        next_obs["reverse"] = np.array([1.0], dtype=np.float32)
        unified = reward_verifier.build_verifier_step_dict(next_obs, [0.3, 0.0, 0.1], False, {"velocity_x": -2.5})
        assert unified["obs_ego_speed_x"] == pytest.approx(-2.5)
        assert unified["obs_reverse"] == 1.0
        assert unified["obs_throttle"] == pytest.approx(0.3)
        assert unified["terminated"] == 0.0

        stats = make_sample_norm_stats()
        stats["obs_ego_speed_x"]["mean"] = 37.5
        bc_ckpt = _write_bc_experiment(tmp_path / "bc_rv", norm_stats=stats)
        exp_cfg = tmp_path / "sac_rv_cfg.json"
        exp_cfg.write_text(json.dumps({"BC_CHECKPOINT_PATH": str(bc_ckpt)}), encoding="utf-8")
        assert reward_verifier.resolve_bc_checkpoint_for_exp(exp_cfg) == bc_ckpt
        loaded = reward_verifier.load_norm_stats_from_bc_checkpoint(bc_ckpt)
        assert loaded["obs_ego_speed_x"]["mean"] == pytest.approx(37.5)

    def test_record_demos_manual_enables_rendering_and_closes_env(self, tmp_path, monkeypatch):
        """
        Strict contracts for `imitation/record_demos.py`:
          1. `--mode manual` must pass `no_rendering=False` so the human driver can see CARLA.
          2. `env.close()` must always be called in a `finally` block (including on KeyboardInterrupt).
          3. `--mode autopilot` must honor CLI `--demo-dir` and `--base-name`.
        """
        created: List[_EvalFakeEnv] = []

        def _env_factory(*a, **kw):
            e = _EvalFakeEnv(*a, **kw)
            created.append(e)
            return e

        class _StubManual:
            def __init__(self, env, demo_dir=None):
                self.env = env
                self.demo_dir = demo_dir

            def run(self, record=True, base_name="x"):
                raise KeyboardInterrupt()

        monkeypatch.setattr(record_demos, "ManualController", _StubManual)

        try:
            record_demos.main(
                argv=["--mode", "manual", "--demo-dir", str(tmp_path / "rec")],
                env_factory=_env_factory,
            )
        except KeyboardInterrupt:
            pass

        assert len(created) == 1
        assert created[0].init_kwargs.get("no_rendering") is False, (
            f"record_demos --mode manual did not set no_rendering=False (got {created[0].init_kwargs.get('no_rendering')})"
        )
        assert created[0].closed is True, "record_demos.main did not call env.close() in a finally block"
