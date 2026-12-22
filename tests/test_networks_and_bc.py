"""
Unit and integration tests for `networks/`, `agents/bc/imitation_policy.py`,
and `imitation/train_bc.py` (continuous deterministic, Gaussian BC, and discrete BC).
"""

import json
import math
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from agents.bc.imitation_policy import ImitationPolicy
from imitation.train_bc import (
    build_bc_model,
    compute_class_weights,
    evaluate_continuous,
    evaluate_discrete,
    split_dataset,
    squashed_gaussian_nll,
    train_epoch_continuous,
    train_epoch_discrete,
    validate_dataset_config,
)
from networks.actor_heads import (
    BCContinuousHead,
    BCGaussianContinuousHead,
    DiscreteActorHead,
)
from networks.feature_extractor import FeatureExtractor
from tests.factories import make_bc_train_cfg, make_synthetic_bc_dataset

pytestmark = pytest.mark.usefixtures("seed_test_rng")


@pytest.mark.unit
class TestFeatureExtractorAndHeads:
    @pytest.mark.parametrize("grid_channels,n_mlp_layers", [(5, 2), (15, 2), (5, 0)])
    def test_feature_extractor_shapes_and_gradients(self, grid_channels, n_mlp_layers):
        torch.manual_seed(0)
        ext = FeatureExtractor(
            grid_channels=grid_channels,
            scalar_dim=8,
            latent_dim=32,
            cnn_channels=[8, 16],
            kernel_sizes=[3, 3],
            n_mlp_layers=n_mlp_layers,
            mlp_hidden_size=16,
            dropout=0.0,
        )
        grid = torch.randn(4, grid_channels, 25, 11)
        scalars = torch.randn(4, 8)
        out = ext(grid, scalars)
        assert out.shape == (4, 32)
        assert torch.isfinite(out).all()

        out.sum().backward()
        has_cnn_grad = any(p.grad is not None and p.grad.abs().sum() > 0 for p in ext.cnn.parameters())
        assert has_cnn_grad
        if n_mlp_layers > 0:
            has_scalar_grad = any(
                p.grad is not None and p.grad.abs().sum() > 0 for p in ext.scalar_mlp.parameters()
            )
            assert has_scalar_grad

    def test_feature_extractor_dropout_behavior(self):
        grid = torch.randn(4, 5, 25, 11)
        scalars = torch.randn(4, 8)

        ext_det = FeatureExtractor(
            grid_channels=5, scalar_dim=8, latent_dim=32, cnn_channels=[8, 16], kernel_sizes=[3, 3], dropout=0.0
        )
        ext_det.train()
        torch.manual_seed(1)
        out_train_1 = ext_det(grid, scalars)
        torch.manual_seed(2)
        out_train_2 = ext_det(grid, scalars)
        ext_det.eval()
        out_eval = ext_det(grid, scalars)
        assert torch.allclose(out_train_1, out_train_2)
        assert torch.allclose(out_train_1, out_eval)

        ext_drop = FeatureExtractor(
            grid_channels=5, scalar_dim=8, latent_dim=32, cnn_channels=[8, 16], kernel_sizes=[3, 3], dropout=0.2
        )
        ext_drop.train()
        torch.manual_seed(1)
        d1 = ext_drop(grid, scalars)
        torch.manual_seed(2)
        d2 = ext_drop(grid, scalars)
        assert not torch.allclose(d1, d2)
        ext_drop.eval()
        torch.manual_seed(1)
        e1 = ext_drop(grid, scalars)
        torch.manual_seed(2)
        e2 = ext_drop(grid, scalars)
        assert torch.allclose(e1, e2)

    @pytest.mark.parametrize("decoupled", [False, True])
    def test_continuous_and_gaussian_heads_shapes_clamping_and_gradients(self, decoupled):
        torch.manual_seed(0)
        latent = torch.randn(6, 32)

        det_head = BCContinuousHead(latent_dim=32, action_dim=3, n_mlp_layers=2, mlp_hidden_size=16, decoupled=decoupled)
        raw = det_head(latent)
        assert raw.shape == (6, 3)
        raw.sum().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in det_head.parameters())

        gauss_head = BCGaussianContinuousHead(
            latent_dim=32,
            action_dim=3,
            log_std_min=-3.0,
            log_std_max=-0.5,
            n_mlp_layers=2,
            mlp_hidden_size=16,
            decoupled=decoupled,
            log_std_init_bias=-2.0,
        )
        # Feed extreme latent to exercise log_std clamping
        mean, log_std = gauss_head(latent * 50.0)
        assert mean.shape == (6, 3)
        assert log_std.shape == (6, 3)
        assert float(log_std.min().item()) >= -3.0 - 1e-6
        assert float(log_std.max().item()) <= -0.5 + 1e-6

        # Gradient flow in non-clamped region
        mean2, log_std2 = gauss_head(latent)
        (mean2.sum() + log_std2.sum()).backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in gauss_head.parameters())

    def test_discrete_actor_head_shapes_and_gradients(self):
        torch.manual_seed(0)
        head = DiscreteActorHead(latent_dim=32, n_speed=5, n_turn=4, n_mlp_layers=2, mlp_hidden_size=16)
        latent = torch.randn(4, 32)
        speed_logits, turn_logits = head(latent)
        assert speed_logits.shape == (4, 5)
        assert turn_logits.shape == (4, 4)
        (speed_logits.sum() + turn_logits.sum()).backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters())

    def test_gaussian_head_shared_and_decoupled_init_log_std_to_configured_bias(self):
        """
        Strict contract: both shared and decoupled `BCGaussianContinuousHead` must initialize
        log_std outputs to the configured bias independently of input latent features.
        """
        torch.manual_seed(42)
        init_bias = -2.0
        latent = torch.randn(8, 32) * 5.0

        shared_head = BCGaussianContinuousHead(
            latent_dim=32,
            action_dim=3,
            log_std_min=-4.0,
            log_std_max=1.0,
            n_mlp_layers=2,
            mlp_hidden_size=16,
            decoupled=False,
            log_std_init_bias=init_bias,
        )
        _, shared_log_std = shared_head(latent)
        expected = torch.full_like(shared_log_std, init_bias)
        assert torch.allclose(shared_log_std, expected, atol=1e-6), (
            f"Shared head initial log_std deviated from {init_bias}: "
            f"max_err={(shared_log_std - expected).abs().max().item():.6f}"
        )

        decoupled_head = BCGaussianContinuousHead(
            latent_dim=32,
            action_dim=3,
            log_std_min=-4.0,
            log_std_max=1.0,
            n_mlp_layers=2,
            mlp_hidden_size=16,
            decoupled=True,
            log_std_init_bias=init_bias,
        )
        _, decoupled_log_std = decoupled_head(latent)
        max_err = float((decoupled_log_std - expected).abs().max().item())
        assert torch.allclose(decoupled_log_std, expected, atol=1e-6), (
            f"Decoupled BCGaussianContinuousHead initial log_std is input-dependent "
            f"(max deviation from bias={init_bias} is {max_err:.6f}; speed_logstd/steer_logstd weights not zeroed)"
        )


@pytest.mark.unit
class TestImitationPolicyAndNLL:
    def test_imitation_policy_discrete_and_continuous_bounds_and_gradients(self):
        torch.manual_seed(0)
        grid = torch.randn(4, 5, 25, 11)
        scalars = torch.randn(4, 8)

        disc = ImitationPolicy(
            mode="discrete",
            grid_channels=5,
            scalar_dim=8,
            n_speed=4,
            n_turn=3,
            cnn_channels=[8, 16],
            kernel_sizes=[3, 3],
            latent_dim=32,
            scalar_mlp_hidden_size=16,
            head_mlp_hidden_size=16,
        )
        s_log, t_log = disc(grid, scalars)
        assert s_log.shape == (4, 4)
        assert t_log.shape == (4, 3)

        cont = ImitationPolicy(
            mode="continuous",
            is_gaussian=False,
            grid_channels=5,
            scalar_dim=8,
            cnn_channels=[8, 16],
            kernel_sizes=[3, 3],
            latent_dim=32,
            scalar_mlp_hidden_size=16,
            head_mlp_hidden_size=16,
            action_low=[0.0, 0.0, -1.0],
            action_high=[1.0, 1.0, 1.0],
        )
        # Closed-interval bounds hold even under extreme inputs where float32 tanh saturates to +-1.0
        for scale in (1.0, 100.0, -100.0):
            act = cont(grid * scale, scalars * scale)
            assert act.shape == (4, 3)
            assert torch.isfinite(act).all()
            assert (act[:, 0] >= 0.0).all() and (act[:, 0] <= 1.0).all()
            assert (act[:, 1] >= 0.0).all() and (act[:, 1] <= 1.0).all()
            assert (act[:, 2] >= -1.0).all() and (act[:, 2] <= 1.0).all()

        act_grad = cont(grid, scalars)
        act_grad.sum().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in cont.parameters())

    def test_squashed_gaussian_nll_analytical_formula_and_boundary_stability(self):
        action_low = torch.tensor([0.0, 0.0, -1.0], dtype=torch.float32)
        action_high = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32)
        scale = (action_high - action_low) / 2.0
        bias = (action_high + action_low) / 2.0
        eps = 1e-6

        mean = torch.tensor([[0.2, -0.3, 0.4]], dtype=torch.float32, requires_grad=True)
        log_std = torch.tensor([[-1.0, -1.2, -0.8]], dtype=torch.float32, requires_grad=True)
        target = torch.tensor([[0.6, 0.2, 0.35]], dtype=torch.float32)

        nll = squashed_gaussian_nll(mean, log_std, target, scale, bias, eps=eps)
        assert nll.shape == (1,)

        # Analytical formula check
        y = (target - bias) / scale
        z = torch.atanh(y)
        std = torch.exp(log_std)
        expected_lp = (
            torch.distributions.Normal(mean, std).log_prob(z)
            - torch.log(1.0 - y.pow(2) + eps)
            - torch.log(scale + eps)
        ).sum(dim=1)
        assert torch.allclose(nll, -expected_lp, atol=1e-5)

        # Boundary targets (0.0, 1.0, -1.0) must remain finite with finite gradients
        boundary_target = torch.tensor([[0.0, 1.0, -1.0]], dtype=torch.float32)
        nll_b = squashed_gaussian_nll(mean, log_std, boundary_target, scale, bias, eps=eps)
        assert torch.isfinite(nll_b).all()
        nll_b.sum().backward()
        assert torch.isfinite(mean.grad).all()
        assert torch.isfinite(log_std.grad).all()

    def test_squashed_gaussian_nll_integrates_to_one_over_action_interval(self):
        """
        Numerical quadrature proof of the squashed-Gaussian change-of-variables Jacobian:
        for a 1D action on [0, 1] (scale=0.5, bias=0.5), integral_0^1 exp(-NLL(a)) da == 1.0.
        """
        scale = torch.tensor([0.5], dtype=torch.float32)
        bias = torch.tensor([0.5], dtype=torch.float32)
        a_grid = torch.linspace(1e-4, 1.0 - 1e-4, 4000, dtype=torch.float32).unsqueeze(1)
        mean = torch.full_like(a_grid, 0.35)
        log_std = torch.full_like(a_grid, -0.4)

        nll = squashed_gaussian_nll(mean, log_std, a_grid, scale, bias, eps=1e-6)
        pdf = torch.exp(-nll)
        integral = float(torch.trapz(pdf, a_grid.squeeze(1)).item())
        assert integral == pytest.approx(1.0, abs=2e-3), f"Squashed density integrated to {integral:.5f} != 1.0"


@pytest.mark.unit
class TestGaussianAndDiscreteBCContracts:
    def test_gaussian_bc_pipeline_can_represent_low_throttle_targets(self):
        """
        Strict contract (API-agnostic): the Gaussian BC training + evaluation pipeline
        must apply tanh+affine squashing once so it can fit and predict low-throttle
        targets (e.g., [0.05, 0.0, -0.8]) rather than trapping throttle/brake in [0.5, 0.88].
        """
        torch.manual_seed(0)
        cfg = make_bc_train_cfg(IS_GAUSSIAN=True, USE_WEIGHTED_LOSS=False, MIN_STD=0.05, MAX_STD=1.0)
        ds = make_synthetic_bc_dataset(
            n=16, grid_channels=5, scalar_dim=8, mode="continuous", constant_target=[0.05, 0.0, -0.8], seed=0
        )
        loader = DataLoader(ds, batch_size=8, shuffle=False)

        model = ImitationPolicy(
            mode="continuous",
            is_gaussian=True,
            grid_channels=5,
            scalar_dim=8,
            cnn_channels=cfg.CNN_CHANNELS,
            kernel_sizes=cfg.KERNEL_SIZES,
            head_n_mlp_layers=cfg.HEAD_N_MLP_LAYERS,
            head_mlp_hidden_size=cfg.HEAD_MLP_HIDDEN_SIZE,
            scalar_n_mlp_layers=cfg.SCALAR_N_MLP_LAYERS,
            scalar_mlp_hidden_size=cfg.SCALAR_MLP_HIDDEN_SIZE,
            latent_dim=cfg.LATENT_DIM,
        )
        opt = optim.AdamW(model.parameters(), lr=3e-3)

        for _ in range(40):
            train_epoch_continuous(model, loader, opt, device="cpu", cfg=cfg)

        metrics = evaluate_continuous(model, loader, device="cpu", is_gaussian=True, cfg=cfg)
        assert metrics["mae"] < 0.15, (
            f"Gaussian BC pipeline failed to represent low-throttle target [0.05, 0.0, -0.8]: "
            f"MAE={metrics['mae']:.4f} (double-squashing traps throttle/brake inside [0.5, 0.8808])"
        )

    def test_gaussian_bc_eval_avg_std_respects_configured_std_bounds(self):
        """
        Strict contract: `MIN_STD` and `MAX_STD` in `bc_config` are standard deviation
        bounds, so `evaluate_continuous(..., is_gaussian=True)` must report `avg_std`
        inside [MIN_STD, MAX_STD].
        """
        torch.manual_seed(0)
        cfg = make_bc_train_cfg(IS_GAUSSIAN=True, MIN_STD=0.05, MAX_STD=1.0)
        ds = make_synthetic_bc_dataset(n=8, grid_channels=5, scalar_dim=8, mode="continuous", seed=1)
        loader = DataLoader(ds, batch_size=8, shuffle=False)

        model = ImitationPolicy(
            mode="continuous",
            is_gaussian=True,
            grid_channels=5,
            scalar_dim=8,
            cnn_channels=cfg.CNN_CHANNELS,
            kernel_sizes=cfg.KERNEL_SIZES,
            head_n_mlp_layers=cfg.HEAD_N_MLP_LAYERS,
            head_mlp_hidden_size=cfg.HEAD_MLP_HIDDEN_SIZE,
            scalar_n_mlp_layers=cfg.SCALAR_N_MLP_LAYERS,
            scalar_mlp_hidden_size=cfg.SCALAR_MLP_HIDDEN_SIZE,
            latent_dim=cfg.LATENT_DIM,
        )
        metrics = evaluate_continuous(model, loader, device="cpu", is_gaussian=True, cfg=cfg)
        assert cfg.MIN_STD <= metrics["avg_std"] <= cfg.MAX_STD, (
            f"Gaussian BC avg_std={metrics['avg_std']:.4f} outside [MIN_STD={cfg.MIN_STD}, MAX_STD={cfg.MAX_STD}] "
            f"(log_std clamped with linear std bounds instead of log bounds)"
        )

    def test_gaussian_bc_with_weighted_loss_computes_scalar_loss(self):
        """
        Strict contract: enabling both `IS_GAUSSIAN=True` and `USE_WEIGHTED_LOSS=True`
        in `train_epoch_continuous` must return a finite scalar loss without IndexError.
        """
        torch.manual_seed(0)
        cfg = make_bc_train_cfg(IS_GAUSSIAN=True, USE_WEIGHTED_LOSS=True)
        ds = make_synthetic_bc_dataset(n=8, grid_channels=5, scalar_dim=8, mode="continuous", seed=2)
        loader = DataLoader(ds, batch_size=4, shuffle=False)

        model = ImitationPolicy(
            mode="continuous",
            is_gaussian=True,
            grid_channels=5,
            scalar_dim=8,
            cnn_channels=cfg.CNN_CHANNELS,
            kernel_sizes=cfg.KERNEL_SIZES,
            head_n_mlp_layers=cfg.HEAD_N_MLP_LAYERS,
            head_mlp_hidden_size=cfg.HEAD_MLP_HIDDEN_SIZE,
            scalar_n_mlp_layers=cfg.SCALAR_N_MLP_LAYERS,
            scalar_mlp_hidden_size=cfg.SCALAR_MLP_HIDDEN_SIZE,
            latent_dim=cfg.LATENT_DIM,
        )
        opt = optim.AdamW(model.parameters(), lr=1e-3)
        loss = train_epoch_continuous(model, loader, opt, device="cpu", cfg=cfg)
        assert math.isfinite(loss)

    def test_build_bc_model_discrete_returns_discrete_actor_head(self):
        """
        Strict contract: `train_bc.build_bc_model(mode="discrete", ...)` must construct
        a discrete policy (`DiscreteActorHead`) returning `(speed_logits, turn_logits)`.
        """
        cfg = make_bc_train_cfg(ACTION_MODE="discrete")
        model = build_bc_model(
            mode="discrete",
            is_gaussian=False,
            grid_channels=5,
            scalar_dim=8,
            n_speed=4,
            n_turn=3,
            cfg=cfg,
        )
        assert model.mode == "discrete", f"Expected mode='discrete', got mode={model.mode!r}"
        assert isinstance(model.actor, DiscreteActorHead), (
            f"Expected DiscreteActorHead for discrete BC, got {type(model.actor).__name__}"
        )
        out = model(torch.zeros(2, 5, 25, 11), torch.zeros(2, 8))
        assert isinstance(out, tuple) and len(out) == 2
        assert out[0].shape == (2, 4) and out[1].shape == (2, 3)

    def test_discrete_train_and_eval_epoch_smoke(self):
        torch.manual_seed(0)
        ds = make_synthetic_bc_dataset(n=16, grid_channels=5, scalar_dim=8, mode="discrete", n_speed=4, n_turn=3, seed=3)
        loader = DataLoader(ds, batch_size=8, shuffle=False)

        model = ImitationPolicy(
            mode="discrete",
            grid_channels=5,
            scalar_dim=8,
            n_speed=4,
            n_turn=3,
            cnn_channels=[8, 16],
            kernel_sizes=[3, 3],
            latent_dim=32,
            scalar_mlp_hidden_size=16,
            head_mlp_hidden_size=16,
        )
        opt = optim.AdamW(model.parameters(), lr=1e-3)
        ce = nn.CrossEntropyLoss()

        train_loss = train_epoch_discrete(model, loader, opt, ce, ce, device="cpu")
        metrics = evaluate_discrete(model, loader, device="cpu")
        assert math.isfinite(train_loss)
        assert math.isfinite(metrics["loss"])
        assert 0.0 <= metrics["f1_speed"] <= 1.0
        assert 0.0 <= metrics["f1_turn"] <= 1.0

    def test_compute_class_weights_inverse_frequency_and_unit_mean(self):
        actions = np.array([0, 0, 0, 0, 1, 2], dtype=np.int64)
        w = compute_class_weights(actions)
        assert w.shape == (3,)
        assert float(w.mean().item()) == pytest.approx(1.0, abs=1e-5)
        assert w[1].item() == pytest.approx(w[2].item(), abs=1e-5)
        assert w[1].item() == pytest.approx(4.0 * w[0].item(), rel=1e-5)

    def test_split_dataset_deterministic_and_disjoint(self):
        ds = make_synthetic_bc_dataset(n=20, seed=0)
        tr1, va1 = split_dataset(ds, val_split=0.2, seed=42)
        tr2, va2 = split_dataset(ds, val_split=0.2, seed=42)
        assert len(tr1) == 16 and len(va1) == 4
        assert tr1.indices == tr2.indices
        assert va1.indices == va2.indices
        assert set(tr1.indices).isdisjoint(set(va1.indices))
        assert set(tr1.indices) | set(va1.indices) == set(range(20))

    def test_validate_dataset_config_rejects_mode_mismatch(self):
        validate_dataset_config(None, SimpleNamespace(mode="continuous"))
        validate_dataset_config({"pipeline_config": {"mode": "continuous"}}, SimpleNamespace(mode="continuous"))
        with pytest.raises(ValueError, match="does not match"):
            validate_dataset_config({"pipeline_config": {"mode": "discrete"}}, SimpleNamespace(mode="continuous"))

    def test_import_train_bc_has_no_rng_side_effect(self, repo_root):
        code = (
            "import random, numpy as np, torch; "
            "random.seed(1234); np.random.seed(1234); torch.manual_seed(1234); "
            "r0 = random.getstate(); n0 = np.random.get_state()[1].copy(); t0 = torch.get_rng_state().clone(); "
            "import imitation.train_bc; "
            "assert random.getstate() == r0, 'Python RNG mutated on import'; "
            "assert (np.random.get_state()[1] == n0).all(), 'NumPy RNG mutated on import'; "
            "assert torch.equal(torch.get_rng_state(), t0), 'Torch RNG mutated on import'"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Import side-effect check failed:\n{proc.stderr}"


@pytest.mark.integration
class TestContinuousBCLearningSignal:
    def test_continuous_bc_overfits_synthetic_dataset(self):
        torch.manual_seed(0)
        cfg = make_bc_train_cfg(IS_GAUSSIAN=False, USE_WEIGHTED_LOSS=False)
        ds = make_synthetic_bc_dataset(n=16, grid_channels=5, scalar_dim=8, mode="continuous", seed=7)
        loader = DataLoader(ds, batch_size=8, shuffle=False)

        model = ImitationPolicy(
            mode="continuous",
            is_gaussian=False,
            grid_channels=5,
            scalar_dim=8,
            cnn_channels=cfg.CNN_CHANNELS,
            kernel_sizes=cfg.KERNEL_SIZES,
            head_n_mlp_layers=cfg.HEAD_N_MLP_LAYERS,
            head_mlp_hidden_size=cfg.HEAD_MLP_HIDDEN_SIZE,
            scalar_n_mlp_layers=cfg.SCALAR_N_MLP_LAYERS,
            scalar_mlp_hidden_size=cfg.SCALAR_MLP_HIDDEN_SIZE,
            latent_dim=cfg.LATENT_DIM,
        )
        opt = optim.AdamW(model.parameters(), lr=3e-3)

        init_metrics = evaluate_continuous(model, loader, device="cpu", is_gaussian=False, cfg=cfg)
        for _ in range(30):
            train_epoch_continuous(model, loader, opt, device="cpu", cfg=cfg)
        final_metrics = evaluate_continuous(model, loader, device="cpu", is_gaussian=False, cfg=cfg)

        assert final_metrics["mse"] < 0.2 * init_metrics["mse"], (
            f"BC MSE did not decrease sufficiently: init={init_metrics['mse']:.5f}, final={final_metrics['mse']:.5f}"
        )
        assert final_metrics["mae"] < 0.15, f"BC final MAE too high: {final_metrics['mae']:.4f}"


@pytest.mark.integration
class TestBCTrainingCLIAndEvalRegressions:
    def _write_tiny_bc_npz(self, path: Path, mode: str = "continuous", n: int = 16) -> Path:
        from tests.factories import make_presence_grid, make_sample_norm_stats

        pres = np.stack([make_presence_grid(ego_val=3, npcs=[(15, 5)], wall_cols=()) for _ in range(n)], axis=0)[:, None]
        zeros_g = np.zeros_like(pres, dtype=np.float32)
        base = dict(
            obs_presence=pres.astype(np.float32),
            obs_speed_x=zeros_g,
            obs_speed_y=zeros_g,
            obs_lane_angle=np.zeros((n, 1), dtype=np.float32),
            obs_ego_in_lane_position_x=np.zeros((n, 1), dtype=np.float32),
            obs_ego_speed_x=np.full((n, 1), 6.0, dtype=np.float32),
            obs_ego_speed_y=np.zeros((n, 1), dtype=np.float32),
            obs_dist_front=np.full((n, 1), 3.0, dtype=np.float32),
            obs_dist_back=np.full((n, 1), 12.0, dtype=np.float32),
            obs_dist_left=np.full((n, 1), 5.0, dtype=np.float32),
            obs_dist_right=np.full((n, 1), 5.0, dtype=np.float32),
        )
        if mode == "discrete":
            actions = np.stack(
                [np.arange(n, dtype=np.int64) % 4, np.arange(n, dtype=np.int64) % 3],
                axis=1,
            )
            base["actions"] = actions
        else:
            steer = np.linspace(-0.4, 0.4, n, dtype=np.float32)
            base["actions"] = np.column_stack(
                [np.full(n, 0.35, dtype=np.float32), np.zeros(n, dtype=np.float32), steer]
            )
        np.savez_compressed(path, **base)
        meta = {
            "pipeline_config": {
                "mode": mode,
                "window_size": 1,
                "use_spatial_features": True,
                "simplify_actions": False,
            },
            "normalization_stats": make_sample_norm_stats(),
        }
        path.with_suffix(".meta.json").write_text(json.dumps(meta), encoding="utf-8")
        return path

    def _patch_tiny_bc_config(self, monkeypatch, exp_root: Path, ds_path: Path, **overrides):
        from imitation import train_bc

        defaults = dict(
            BC_EXPERIMENT_FOLDER=exp_root,
            CONTINUOUS_DATASET_PATH=ds_path,
            DISCRETE_DATASET_PATH=ds_path,
            CNN_CHANNELS=[8, 16],
            KERNEL_SIZES=[3, 3],
            SCALAR_N_MLP_LAYERS=1,
            SCALAR_MLP_HIDDEN_SIZE=16,
            HEAD_N_MLP_LAYERS=2,
            HEAD_MLP_HIDDEN_SIZE=16,
            LATENT_DIM=24,
            IS_DECOUPLED=False,
            IS_GAUSSIAN=False,
            USE_ONE_HOT_GRID=True,
            USE_SPATIAL_FEATURES=True,
            USE_CONTINUOUS_UNDERSAMPLING=False,
            USE_WEIGHTED_LOSS=False,
            WEIGHTED_SAMPLING="none",
            MIN_STD=0.05,
            MAX_STD=0.5,
            DEVICE="cpu",
        )
        defaults.update(overrides)
        for k, v in defaults.items():
            monkeypatch.setattr(train_bc.bc_config, k, v, raising=False)

    def test_train_bc_cli_is_gaussian_flag_honored_when_config_false(self, tmp_path, monkeypatch):
        from imitation import train_bc

        exp_root = tmp_path / "bc_exps"
        ds_path = self._write_tiny_bc_npz(tmp_path / "cont.npz", mode="continuous", n=16)
        self._patch_tiny_bc_config(monkeypatch, exp_root, ds_path, IS_GAUSSIAN=False)

        train_bc.main(
            argv=["--mode", "continuous", "--is_gaussian", "--epochs", "1", "--batch", "4", "--device", "cpu"]
        )

        run_dir = next(exp_root.iterdir())
        cfg_json = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        ckpt = torch.load(run_dir / "models" / "best_model.pt", map_location="cpu", weights_only=False)
        assert cfg_json["is_gaussian"] is True
        assert ckpt["is_gaussian"] is True
        assert any("log_std" in k for k in ckpt["model_state_dict"].keys())

    def test_train_bc_cli_weighted_sampling_with_undersampling_stays_aligned(self, tmp_path, monkeypatch):
        from imitation import train_bc

        exp_root = tmp_path / "bc_under"
        ds_path = self._write_tiny_bc_npz(tmp_path / "cont_u.npz", mode="continuous", n=24)
        self._patch_tiny_bc_config(
            monkeypatch,
            exp_root,
            ds_path,
            WEIGHTED_SAMPLING="handmade",
            USE_CONTINUOUS_UNDERSAMPLING=True,
            UNDERSAMPLING_THRESHOLD=0.25,
            UNDERSAMPLING_PROBABILITY=0.5,
        )

        train_bc.main(argv=["--mode", "continuous", "--epochs", "1", "--batch", "4", "--device", "cpu"])
        run_dir = next(exp_root.iterdir())
        assert (run_dir / "models" / "best_model.pt").exists()

    def test_train_bc_cli_discrete_mode_completes_without_is_variance_ok_error(self, tmp_path, monkeypatch):
        from imitation import train_bc

        exp_root = tmp_path / "bc_disc"
        ds_path = self._write_tiny_bc_npz(tmp_path / "disc.npz", mode="discrete", n=16)
        self._patch_tiny_bc_config(monkeypatch, exp_root, ds_path)

        train_bc.main(argv=["--mode", "discrete", "--epochs", "1", "--batch", "4", "--device", "cpu"])
        run_dir = next(exp_root.iterdir())
        ckpt = torch.load(run_dir / "models" / "best_model.pt", map_location="cpu", weights_only=False)
        assert ckpt["mode"] == "discrete"
        assert ckpt["is_gaussian"] is False

    def test_evaluate_imitation_loads_checkpoint_arch_gaussian_and_logs_exp_std(self, tmp_path, monkeypatch):
        from imitation import evaluate_imitation
        from tests.factories import make_raw_obs, make_sample_norm_stats
        from utils.obs_wrapper import CarlaObsWrapper

        exp_dir = tmp_path / "custom_gauss_bc"
        (exp_dir / "models").mkdir(parents=True)
        from config import general_config

        policy = ImitationPolicy(
            mode="continuous",
            is_gaussian=True,
            decoupled=True,
            grid_channels=15,
            scalar_dim=8,
            cnn_channels=[12, 24],
            kernel_sizes=[3, 3],
            head_n_mlp_layers=2,
            head_mlp_hidden_size=24,
            scalar_n_mlp_layers=1,
            scalar_mlp_hidden_size=16,
            latent_dim=40,
            log_std_min=math.log(0.05),
            log_std_max=math.log(0.4),
        )
        ckpt_path = exp_dir / "models" / "best_model.pt"
        torch.save(
            {
                "mode": "continuous",
                "is_gaussian": True,
                "grid_channels": 15,
                "scalar_dim": 8,
                "model_state_dict": policy.state_dict(),
            },
            ckpt_path,
        )
        cfg_json = {
            "mode": "continuous",
            "is_gaussian": True,
            "decoupled": True,
            "cnn_channels": [12, 24],
            "kernel_sizes": [3, 3],
            "head_n_mlp_layers": 2,
            "head_mlp_hidden_size": 24,
            "scalar_n_mlp_layers": 1,
            "scalar_mlp_hidden_size": 16,
            "latent_dim": 40,
            "min_std": 0.05,
            "max_std": 0.4,
            "use_one_hot_grid": True,
            "scaling": "z_score",
            "dataset_meta": {
                "pipeline_config": {"window_size": 3, "use_spatial_features": True, "simplify_actions": False},
                "normalization_stats": make_sample_norm_stats(),
            },
        }
        cfg_path = exp_dir / "config.json"
        cfg_path.write_text(json.dumps(cfg_json), encoding="utf-8")

        monkeypatch.setattr(evaluate_imitation, "DEVICE", "cpu")
        monkeypatch.setattr(evaluate_imitation, "ACTION_MODE", "continuous")
        loaded_policy, loaded_cfg = evaluate_imitation.load_policy_from_checkpoint(ckpt_path, cfg_path)
        assert loaded_policy.is_gaussian is True
        assert loaded_policy.actor.decoupled is True

        wrapper_cfg = evaluate_imitation.build_wrapper_cfg_from_exp_config(loaded_cfg)
        assert wrapper_cfg.WINDOW_SIZE == 3
        wrapper = CarlaObsWrapper(
            norm_stats=make_sample_norm_stats(), device="cpu", action_mode="continuous", cfg=wrapper_cfg
        )
        action, _, uncertainty = evaluate_imitation.predict_action(loaded_policy, make_raw_obs(), wrapper)
        assert action.shape == (3,)
        assert 0.0 <= action[0] <= 1.0 and 0.0 <= action[1] <= 1.0 and -1.0 <= action[2] <= 1.0
        assert uncertainty is not None and np.all(uncertainty > 0.0)
        expected_std = math.exp(
            min(max(general_config.LOG_STD_INIT_BIAS, math.log(0.05)), math.log(0.4))
        )
        np.testing.assert_allclose(uncertainty, np.full(3, expected_std, dtype=np.float32), atol=1e-4)
