"""
Unit, dataset, and integration tests for `networks/critic_heads.py` and
`agents/sac/sac_agent.py` (`SACActor`, `SACCritic`, `SACAgent`), including
real BC -> SAC checkpoint handoff parity, CPU learning signals, and targeted CUDA checks.
"""

import copy
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from agents.bc.imitation_policy import ImitationPolicy
from agents.sac.sac_agent import SACActor, SACAgent, SACCritic
from config import sac_config
from imitation.train_bc import squashed_gaussian_nll
from networks.critic_heads import QCriticHead, TwinQCriticHead
from tests.factories import make_populated_replay_buffer, make_sac_cfg

pytestmark = pytest.mark.usefixtures("seed_test_rng")


def _state_dict_equal(sd_a, sd_b) -> bool:
    if set(sd_a.keys()) != set(sd_b.keys()):
        return False
    for k in sd_a:
        if not torch.equal(sd_a[k], sd_b[k]):
            return False
    return True


def _max_param_diff(mod_a: nn.Module, mod_b: nn.Module) -> float:
    return max(
        float((pa.detach() - pb.detach()).abs().max().item())
        for pa, pb in zip(mod_a.parameters(), mod_b.parameters())
    )


@pytest.mark.unit
class TestCriticAndActorModules:
    def test_q_and_twin_q_critic_heads_shapes_independence_and_gradients(self):
        torch.manual_seed(0)
        latent = torch.randn(6, 32, requires_grad=True)
        action = torch.randn(6, 3, requires_grad=True)

        q_head = QCriticHead(latent_dim=32, action_dim=3, n_mlp_layers=2, mlp_hidden_size=32)
        q = q_head(latent, action)
        assert q.shape == (6, 1)
        assert torch.isfinite(q).all()

        twin = TwinQCriticHead(latent_dim=32, action_dim=3, n_mlp_layers=2, mlp_hidden_size=32)
        q1, q2 = twin(latent, action)
        assert q1.shape == (6, 1) and q2.shape == (6, 1)
        assert not torch.allclose(q1, q2)

        (q1.sum() + q2.sum()).backward()
        assert latent.grad is not None and torch.isfinite(latent.grad).all()
        assert action.grad is not None and torch.isfinite(action.grad).all()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in twin.parameters())

    def test_sac_actor_rejects_invalid_bounds(self):
        cfg = make_sac_cfg()
        with pytest.raises(ValueError, match="Invalid action bounds"):
            SACActor(
                grid_channels=5,
                scalar_dim=8,
                latent_dim=32,
                action_dim=3,
                action_low=[1.0, 0.0, -1.0],
                action_high=[0.0, 1.0, 1.0],
                cfg=cfg,
            )

    def test_sac_actor_sample_bounds_determinism_reparam_grads_and_zero_dropout(self):
        torch.manual_seed(0)
        cfg = make_sac_cfg()
        actor = SACActor(
            grid_channels=5,
            scalar_dim=8,
            latent_dim=32,
            action_dim=3,
            log_std_min=-2.5,
            log_std_max=-1.0,
            action_low=[0.0, 0.0, -1.0],
            action_high=[1.0, 1.0, 1.0],
            cfg=cfg,
        )
        grid = torch.randn(5, 5, 25, 11)
        scalars = torch.randn(5, 8)

        # Zero dropout: forward() is deterministic across seeds even in .train() mode
        actor.train()
        torch.manual_seed(1)
        m1, ls1 = actor(grid, scalars)
        torch.manual_seed(2)
        m2, ls2 = actor(grid, scalars)
        actor.eval()
        me, lse = actor(grid, scalars)
        assert torch.allclose(m1, m2) and torch.allclose(m1, me)
        assert torch.allclose(ls1, ls2) and torch.allclose(ls1, lse)

        # Closed-interval bounds hold even under extreme inputs (float32 tanh may saturate to +-1.0)
        actor.train()
        for scale in (1.0, 100.0, -100.0):
            act, logp, mean_act = actor.sample(grid * scale, scalars * scale)
            assert act.shape == (5, 3)
            assert logp.shape == (5, 1)
            assert mean_act.shape == (5, 3)
            assert torch.isfinite(act).all()
            assert torch.isfinite(logp).all()
            assert torch.isfinite(mean_act).all()
            for tensor in (act, mean_act):
                assert (tensor[:, 0] >= 0.0).all() and (tensor[:, 0] <= 1.0).all()
                assert (tensor[:, 1] >= 0.0).all() and (tensor[:, 1] <= 1.0).all()
                assert (tensor[:, 2] >= -1.0).all() and (tensor[:, 2] <= 1.0).all()

        # Deterministic mean_action matches tanh(mean) * scale + bias
        mean, _ = actor(grid, scalars)
        _, _, mean_act = actor.sample(grid, scalars)
        expected_mean_act = torch.tanh(mean) * actor.action_scale + actor.action_bias
        assert torch.allclose(mean_act, expected_mean_act, atol=1e-6)

        # Reparameterized sample propagates gradients into both mean_head and log_std_head
        actor.zero_grad()
        act_g, logp_g, _ = actor.sample(grid, scalars)
        (act_g.sum() + 0.1 * logp_g.sum()).backward()
        assert actor.head.mean_head.weight.grad is not None
        assert actor.head.mean_head.weight.grad.abs().sum() > 0
        assert actor.head.log_std_head.weight.grad is not None
        assert actor.head.log_std_head.weight.grad.abs().sum() > 0

    def test_sac_actor_log_prob_matches_squashed_gaussian_nll(self):
        """
        In the non-saturated regime (moderate mean and log_std), `SACActor.sample`
        log_prob must match `-squashed_gaussian_nll` on the exact sampled action.
        """
        torch.manual_seed(7)
        cfg = make_sac_cfg(LOG_STD_INIT_BIAS=-1.5, LOG_STD_MIN=-2.5, LOG_STD_MAX=-1.0)
        actor = SACActor(
            grid_channels=5,
            scalar_dim=8,
            latent_dim=32,
            action_dim=3,
            log_std_min=cfg.LOG_STD_MIN,
            log_std_max=cfg.LOG_STD_MAX,
            action_low=[0.0, 0.0, -1.0],
            action_high=[1.0, 1.0, 1.0],
            cfg=cfg,
        )
        grid = torch.randn(16, 5, 25, 11) * 0.2
        scalars = torch.randn(16, 8) * 0.2

        mean, log_std = actor(grid, scalars)
        assert float(mean.abs().max().item()) < 2.0
        torch.manual_seed(99)
        action, log_prob, _ = actor.sample(grid, scalars)

        nll = squashed_gaussian_nll(mean, log_std, action, actor.action_scale, actor.action_bias, eps=1e-6)
        assert torch.allclose(log_prob.squeeze(-1), -nll, atol=1e-4), (
            f"Max |log_prob + nll| = {(log_prob.squeeze(-1) + nll).abs().max().item():.6f}"
        )


@pytest.mark.unit
class TestSACAgentUpdateContracts:
    def test_sac_agent_initialization_and_select_action_modes(self):
        torch.manual_seed(0)
        cfg = make_sac_cfg()
        agent = SACAgent(device="cpu", cfg=cfg)

        assert _state_dict_equal(agent.critic.state_dict(), agent.critic_target.state_dict())
        assert agent.critic_target.training is False
        assert all(not p.requires_grad for p in agent.critic_target.parameters())
        assert all(not p.requires_grad for p in agent.bc_actor.parameters())

        grid = torch.randn(2, 5, 25, 11)
        scalars = torch.randn(2, 8)
        a_eval_1 = agent.select_action(grid, scalars, evaluate=True)
        a_eval_2 = agent.select_action(grid, scalars, evaluate=True)
        np.testing.assert_allclose(a_eval_1, a_eval_2, atol=1e-7)

        torch.manual_seed(1)
        a_stoch_1 = agent.select_action(grid, scalars, evaluate=False)
        torch.manual_seed(2)
        a_stoch_2 = agent.select_action(grid, scalars, evaluate=False)
        assert not np.allclose(a_stoch_1, a_stoch_2)

    def test_sac_warmup_gating_and_update_cadences(self):
        torch.manual_seed(0)
        cfg = make_sac_cfg(
            CRITIC_WARMUP_STEPS=4,
            CRITIC_UPDATE_EVERY=1,
            ACTOR_UPDATE_EVERY=2,
            ALPHA_UPDATE_EVERY=2,
            TARGET_UPDATE_INTERVAL=1,
            FORCE_SKIP_WARMUP=False,
        )
        agent = SACAgent(device="cpu", cfg=cfg)
        buf = make_populated_replay_buffer(n_online=24, device="cpu", seed=0)

        actor_init = copy.deepcopy(agent.actor.state_dict())
        critic_init = copy.deepcopy(agent.critic.state_dict())
        alpha_init = agent.log_alpha.detach().clone()

        # Steps 1..3: warmup active -> critic updates, actor and log_alpha stay frozen
        for _ in range(3):
            out = agent.update(buf)
            assert out["actor_loss"] == 0.0
            assert out["alpha_loss"] == 0.0
        assert not _state_dict_equal(agent.critic.state_dict(), critic_init)
        assert _state_dict_equal(agent.actor.state_dict(), actor_init)
        assert torch.equal(agent.log_alpha.detach(), alpha_init)

        # Step 4: train_step == CRITIC_WARMUP_STEPS (4) and 4 % 2 == 0 -> actor and alpha update
        agent.update(buf)
        assert not _state_dict_equal(agent.actor.state_dict(), actor_init)
        assert not torch.equal(agent.log_alpha.detach(), alpha_init)

        # Step 5: 5 % 2 != 0 -> actor and alpha skipped
        actor_s4 = copy.deepcopy(agent.actor.state_dict())
        alpha_s4 = agent.log_alpha.detach().clone()
        agent.update(buf)
        assert _state_dict_equal(agent.actor.state_dict(), actor_s4)
        assert torch.equal(agent.log_alpha.detach(), alpha_s4)

        # FORCE_SKIP_WARMUP=True enables immediate actor update at step 1
        cfg_skip = make_sac_cfg(CRITIC_WARMUP_STEPS=100, FORCE_SKIP_WARMUP=True, ACTOR_UPDATE_EVERY=1)
        agent_skip = SACAgent(device="cpu", cfg=cfg_skip)
        actor_before = copy.deepcopy(agent_skip.actor.state_dict())
        agent_skip.update(buf)
        assert not _state_dict_equal(agent_skip.actor.state_dict(), actor_before)

    def test_sac_critic_target_soft_updates_during_warmup(self):
        """
        Strict contract: during `CRITIC_WARMUP_STEPS`, the online critic updates on every
        step and `critic_target` must soft-update on `TARGET_UPDATE_INTERVAL` so Bellman
        backups propagate beyond 1 step before actor updates begin.
        """
        torch.manual_seed(0)
        cfg = make_sac_cfg(
            CRITIC_WARMUP_STEPS=10,
            CRITIC_UPDATE_EVERY=1,
            TARGET_UPDATE_INTERVAL=2,
            TAU=0.5,
            FORCE_SKIP_WARMUP=False,
        )
        agent = SACAgent(device="cpu", cfg=cfg)
        buf = make_populated_replay_buffer(n_online=24, device="cpu", seed=1)

        actor_before = copy.deepcopy(agent.actor.state_dict())
        critic_before = copy.deepcopy(agent.critic.state_dict())
        target_before = copy.deepcopy(agent.critic_target.state_dict())

        for _ in range(4):
            agent.update(buf)

        assert not _state_dict_equal(agent.critic.state_dict(), critic_before), "Online critic did not update"
        assert _state_dict_equal(agent.actor.state_dict(), actor_before), "Actor updated during warmup"
        assert not _state_dict_equal(agent.critic_target.state_dict(), target_before), (
            "SAC critic_target remained frozen at random initialization throughout critic warmup "
            "(early return at sac_agent.py skips soft_update)"
        )

    def test_sac_actor_update_does_not_mutate_critic_weights(self):
        """
        Functional contract: on an actor-only update step, critic parameters and critic
        optimizer state must remain bit-for-bit unchanged (unused `.grad` buffers on critic
        are not required to be None because `critic_opt.zero_grad()` clears them before
        any critic step).
        """
        torch.manual_seed(0)
        cfg = make_sac_cfg(
            CRITIC_UPDATE_EVERY=100,
            ACTOR_UPDATE_EVERY=1,
            ALPHA_UPDATE_EVERY=100,
            FORCE_SKIP_WARMUP=True,
        )
        agent = SACAgent(device="cpu", cfg=cfg)
        buf = make_populated_replay_buffer(n_online=24, device="cpu", seed=2)

        critic_before = copy.deepcopy(agent.critic.state_dict())
        opt_before = copy.deepcopy(agent.critic_opt.state_dict())
        actor_before = copy.deepcopy(agent.actor.state_dict())

        agent.update(buf)

        assert not _state_dict_equal(agent.actor.state_dict(), actor_before)
        assert _state_dict_equal(agent.critic.state_dict(), critic_before)
        assert opt_before == agent.critic_opt.state_dict()

    def test_sac_soft_update_exact_ema_formula(self):
        torch.manual_seed(0)
        src = nn.Linear(4, 2)
        tgt = nn.Linear(4, 2)
        tgt_old = copy.deepcopy(tgt.state_dict())
        tau = 0.25

        SACAgent.soft_update(src, tgt, tau)
        for name, p_src in src.named_parameters():
            expected = tau * p_src.data + (1.0 - tau) * tgt_old[name]
            assert torch.allclose(tgt.state_dict()[name], expected, atol=1e-6)

    def test_sac_alpha_max_ceiling_and_fixed_alpha_mode(self):
        torch.manual_seed(0)
        # Unreachable positive target entropy drives log_alpha upward -> must clamp at ALPHA_MAX
        cfg_auto = make_sac_cfg(
            AUTO_ENTROPY=True,
            INIT_ALPHA=0.09,
            ALPHA_MAX=0.1,
            ALPHA_LR=0.5,
            TARGET_ENTROPY_SCALE=-10.0,  # target_entropy = +30 (unreachable)
            FORCE_SKIP_WARMUP=True,
        )
        agent_auto = SACAgent(device="cpu", cfg=cfg_auto)
        buf = make_populated_replay_buffer(n_online=24, device="cpu", seed=3)

        for _ in range(10):
            agent_auto.update(buf)
        assert float(agent_auto.alpha.item()) <= cfg_auto.ALPHA_MAX + 1e-6

        # AUTO_ENTROPY=False keeps alpha fixed at INIT_ALPHA
        cfg_fixed = make_sac_cfg(AUTO_ENTROPY=False, INIT_ALPHA=0.07, FORCE_SKIP_WARMUP=True)
        agent_fixed = SACAgent(device="cpu", cfg=cfg_fixed)
        for _ in range(5):
            out = agent_fixed.update(buf)
            assert out["alpha"] == pytest.approx(0.07, abs=1e-6)

    def test_sac_bc_penalty_linear_decay_and_floor(self):
        torch.manual_seed(0)
        cfg = make_sac_cfg(
            BC_PENALTY_INIT=20.0,
            BC_PENALTY_STEPS=10,
            BC_PENALTY_FLOOR=5.0,
            FORCE_SKIP_WARMUP=True,
            ACTOR_UPDATE_EVERY=1,
        )
        agent = SACAgent(device="cpu", cfg=cfg)
        buf = make_populated_replay_buffer(n_online=24, device="cpu", seed=4)

        betas = []
        for _ in range(12):
            betas.append(agent.update(buf)["beta"])

        # Step 1 -> 20*(1 - 1/10) = 18.0; Step 5 -> 10.0; Steps >= 8 -> clamped to 5.0
        assert betas[0] == pytest.approx(18.0, abs=1e-5)
        assert betas[4] == pytest.approx(10.0, abs=1e-5)
        assert betas[7] == pytest.approx(5.0, abs=1e-5)
        assert betas[11] == pytest.approx(5.0, abs=1e-5)

    @pytest.mark.parametrize("use_huber,use_q_norm", [(True, True), (True, False), (False, True), (False, False)])
    def test_sac_loss_variants_stay_finite(self, use_huber, use_q_norm):
        torch.manual_seed(0)
        cfg = make_sac_cfg(USE_HUBER_LOSS=use_huber, USE_Q_NORM=use_q_norm, FORCE_SKIP_WARMUP=True)
        agent = SACAgent(device="cpu", cfg=cfg)
        buf = make_populated_replay_buffer(n_online=24, device="cpu", seed=5)

        out = agent.update(buf)
        for key in ("critic_loss", "actor_loss", "alpha_loss", "alpha", "bc_mse"):
            assert math.isfinite(out[key]), f"Non-finite {key}: {out[key]}"

    def test_sac_terminal_done_masks_bootstrap_target(self):
        """When done == 1.0, critic target must equal exact reward regardless of critic_target output."""
        torch.manual_seed(0)
        cfg = make_sac_cfg(USE_HUBER_LOSS=False, CRITIC_LR=1e-3, FORCE_SKIP_WARMUP=True)
        agent_a = SACAgent(device="cpu", cfg=cfg)
        agent_b = copy.deepcopy(agent_a)

        # Shift agent_b's critic_target bias wildly (+500)
        with torch.no_grad():
            agent_b.critic_target.head.q1.q_head.bias.add_(500.0)
            agent_b.critic_target.head.q2.q_head.bias.add_(500.0)

        buf = make_populated_replay_buffer(n_online=16, constant_reward=1.5, done_value=1.0, seed=6)
        np.random.seed(123)
        torch.manual_seed(123)
        out_a = agent_a.update(buf)
        np.random.seed(123)
        torch.manual_seed(123)
        out_b = agent_b.update(buf)
        assert out_a["critic_loss"] == pytest.approx(out_b["critic_loss"], rel=1e-6, abs=1e-6)

    def test_sac_save_load_round_trip_preserves_weights_opts_alpha_and_step(self, tmp_path):
        torch.manual_seed(0)
        cfg = make_sac_cfg(FORCE_SKIP_WARMUP=True)
        agent = SACAgent(device="cpu", cfg=cfg)
        buf = make_populated_replay_buffer(n_online=24, device="cpu", seed=7)
        for _ in range(3):
            agent.update(buf)

        ckpt_path = tmp_path / "sac_ckpt.pt"
        agent.save(ckpt_path)

        restored = SACAgent(device="cpu", cfg=cfg)
        restored.load(ckpt_path)

        assert restored.train_step == agent.train_step == 3
        assert _state_dict_equal(restored.actor.state_dict(), agent.actor.state_dict())
        assert _state_dict_equal(restored.critic.state_dict(), agent.critic.state_dict())
        assert _state_dict_equal(restored.critic_target.state_dict(), agent.critic_target.state_dict())
        assert torch.equal(restored.log_alpha.detach(), agent.log_alpha.detach())

        grid = torch.randn(4, 5, 25, 11)
        scalars = torch.randn(4, 8)
        np.testing.assert_allclose(
            agent.select_action(grid, scalars, evaluate=True),
            restored.select_action(grid, scalars, evaluate=True),
            atol=1e-7,
        )


@pytest.mark.dataset
class TestRealBCCheckpointToSACHandoff:
    def test_real_bc_checkpoint_loads_into_sac_with_eval_parity_and_refreshed_anchor(self, record_property):
        bc_ckpt = Path(sac_config.BC_CHECKPOINT_PATH)
        if not bc_ckpt.exists():
            pytest.skip(f"Real BC checkpoint not found: {bc_ckpt}")

        exp_cfg_path = bc_ckpt.parents[1] / "config.json"
        exp_cfg = json.loads(exp_cfg_path.read_text(encoding="utf-8"))
        ckpt = torch.load(bc_ckpt, map_location="cpu", weights_only=False)

        bc_model = ImitationPolicy(
            mode=ckpt["mode"],
            is_gaussian=ckpt["is_gaussian"],
            decoupled=exp_cfg.get("decoupled", False),
            grid_channels=ckpt["grid_channels"],
            scalar_dim=ckpt["scalar_dim"],
            cnn_channels=exp_cfg["cnn_channels"],
            kernel_sizes=sac_config.KERNEL_SIZES,
            head_n_mlp_layers=exp_cfg["head_n_mlp_layers"],
            head_mlp_hidden_size=exp_cfg["head_mlp_hidden_size"],
            scalar_n_mlp_layers=exp_cfg["scalar_n_mlp_layers"],
            scalar_mlp_hidden_size=exp_cfg["scalar_mlp_hidden_size"],
            latent_dim=exp_cfg["latent_dim"],
        )
        bc_model.load_state_dict(ckpt["model_state_dict"])
        bc_model.eval()

        sac_agent = SACAgent(device="cpu")
        random_anchor_before = copy.deepcopy(sac_agent.bc_actor.state_dict())
        sac_agent.load_actor_from_bc(bc_ckpt, strict=False)

        # bc_actor must be refreshed from loaded BC weights, frozen, and in eval mode
        assert not _state_dict_equal(sac_agent.bc_actor.state_dict(), random_anchor_before)
        assert _state_dict_equal(sac_agent.bc_actor.state_dict(), sac_agent.actor.state_dict())
        assert sac_agent.bc_actor.training is False
        assert all(not p.requires_grad for p in sac_agent.bc_actor.parameters())

        torch.manual_seed(0)
        grid = torch.randn(16, ckpt["grid_channels"], 25, 11)
        scalars = torch.randn(16, ckpt["scalar_dim"])

        with torch.no_grad():
            a_bc = bc_model(grid, scalars).cpu().numpy()
        a_sac = sac_agent.select_action(grid, scalars, evaluate=True)
        max_diff = float(np.max(np.abs(a_bc - a_sac)))
        record_property("bc_to_sac_eval_max_abs_diff", round(max_diff, 8))
        np.testing.assert_allclose(a_sac, a_bc, atol=1e-6)


@pytest.mark.integration
class TestSACLearningSignalAndCUDA:
    def test_sac_critic_converges_on_constant_terminal_reward(self):
        """
        Stationary Bellman regression: on transitions with r = +2.0 and done = 1.0,
        exact target is 2.0 (independent of critic_target), so critic MSE drops > 5x.
        """
        torch.manual_seed(0)
        np.random.seed(0)
        cfg = make_sac_cfg(
            BATCH_SIZE=16,
            CRITIC_LR=3e-3,
            USE_HUBER_LOSS=False,
            CRITIC_WARMUP_STEPS=200,
            TARGET_UPDATE_INTERVAL=1,
        )
        agent = SACAgent(device="cpu", cfg=cfg)
        buf = make_populated_replay_buffer(n_online=32, constant_reward=2.0, done_value=1.0, seed=10)

        eval_g, eval_s, eval_a, _, _, _, _ = buf.sample(16)
        with torch.no_grad():
            q1_0, q2_0 = agent.critic(eval_g, eval_s, eval_a)
            init_mse = float(((q1_0 - 2.0).pow(2) + (q2_0 - 2.0).pow(2)).mean().item())

        for _ in range(50):
            agent.update(buf)

        with torch.no_grad():
            q1_f, q2_f = agent.critic(eval_g, eval_s, eval_a)
            final_mse = float(((q1_f - 2.0).pow(2) + (q2_f - 2.0).pow(2)).mean().item())

        assert final_mse < 0.2 * init_mse, f"Critic MSE did not converge: init={init_mse:.4f}, final={final_mse:.4f}"
        assert abs(float(q1_f.mean().item()) - 2.0) < 0.5
        assert abs(float(q2_f.mean().item()) - 2.0) < 0.5

    def test_sac_actor_moves_toward_higher_q_actions(self):
        """
        Initial-vs-final Q-ascent: with a fixed differentiable critic Q(s, a) = 5.0 * steer,
        actor updates must push deterministic mean steering significantly upward.
        """
        torch.manual_seed(0)
        np.random.seed(0)
        cfg = make_sac_cfg(
            BATCH_SIZE=16,
            ACTOR_LR=3e-3,
            CRITIC_UPDATE_EVERY=1000,
            ACTOR_UPDATE_EVERY=1,
            ALPHA_UPDATE_EVERY=1000,
            AUTO_ENTROPY=False,
            INIT_ALPHA=0.0,
            BC_PENALTY_INIT=0.0,
            BC_PENALTY_FLOOR=0.0,
            FORCE_SKIP_WARMUP=True,
            USE_Q_NORM=False,
        )
        agent = SACAgent(device="cpu", cfg=cfg)

        class _SteerPositiveCritic(nn.Module):
            def forward(self, grid, scalars, action):
                val = 5.0 * action[:, 2:3]
                return val, val

        agent.critic = _SteerPositiveCritic()
        buf = make_populated_replay_buffer(n_online=32, seed=11)
        eval_g, eval_s, _, _, _, _, _ = buf.sample(16)

        init_steer = float(agent.select_action(eval_g, eval_s, evaluate=True)[:, 2].mean())
        for _ in range(40):
            agent.update(buf)
        final_steer = float(agent.select_action(eval_g, eval_s, evaluate=True)[:, 2].mean())

        assert final_steer > init_steer + 0.3, (
            f"Actor steer did not improve toward higher-Q actions: init={init_steer:.4f}, final={final_steer:.4f}"
        )
        assert final_steer > 0.4, f"Expected final steer > 0.4, got {final_steer:.4f}"

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
    def test_sac_cuda_update_and_cross_device_checkpoint_roundtrip(self, tmp_path):
        torch.manual_seed(0)
        cfg = make_sac_cfg(FORCE_SKIP_WARMUP=True)
        agent_gpu = SACAgent(device=torch.device("cuda"), cfg=cfg)
        buf_gpu = make_populated_replay_buffer(n_online=24, device="cuda", seed=12)

        g_gpu = torch.randn(4, 5, 25, 11, device="cuda")
        s_gpu = torch.randn(4, 8, device="cuda")
        a_gpu = agent_gpu.select_action(g_gpu, s_gpu, evaluate=True)
        assert a_gpu.shape == (4, 3)

        out = agent_gpu.update(buf_gpu)
        assert math.isfinite(out["critic_loss"]) and math.isfinite(out["actor_loss"])

        ckpt_path = tmp_path / "sac_gpu.pt"
        agent_gpu.save(ckpt_path)

        # Load onto CPU and verify eval parity
        agent_cpu = SACAgent(device=torch.device("cpu"), cfg=cfg)
        agent_cpu.load(ckpt_path)
        a_gpu_after = agent_gpu.select_action(g_gpu, s_gpu, evaluate=True)
        a_cpu_after = agent_cpu.select_action(g_gpu.cpu(), s_gpu.cpu(), evaluate=True)
        np.testing.assert_allclose(a_cpu_after, a_gpu_after, atol=1e-5)

        # Load back onto GPU and verify update still executes without device mismatch
        agent_gpu_2 = SACAgent(device=torch.device("cuda"), cfg=cfg)
        agent_gpu_2.load(ckpt_path)
        out2 = agent_gpu_2.update(buf_gpu)
        assert math.isfinite(out2["critic_loss"])
