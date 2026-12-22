"""
Unit, dataset, and integration tests for Offline RL (`AWACAgent`, `IQLAgent`,
`train_iql.populate_buffer`, `ImitationController`) and `EnsembleDAgger`
(`imitation/train_interactive_dagger.py`).
"""

import copy
import json
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.optim as optim

from agents.awac.awac_agent import AWACAgent, squashed_gaussian_nll as awac_nll
from agents.bc.imitation_policy import ImitationPolicy
from agents.sac.sac_agent import SACAgent
from config import offline_rl_config, sac_config
from imitation.train_bc import squashed_gaussian_nll as bc_nll
from imitation.train_interactive_dagger import EnsembleDAgger
from offline_rl.controllers.imitation_controller import ImitationController
from offline_rl.iql.iql_agent import IQLAgent, IQLValueNet, expectile_loss
from offline_rl.iql.train_iql import populate_buffer
from tests.factories import (
    make_awac_cfg,
    make_bc_train_cfg,
    make_iql_cfg,
    make_populated_replay_buffer,
    make_raw_obs,
    make_sac_cfg,
    make_sample_norm_stats,
    make_synthetic_bc_dataset,
    write_synthetic_continuous_offline_demo,
)
from utils.obs_wrapper import CarlaObsWrapper
from utils.replay_buffer import SACReplayBuffer

pytestmark = pytest.mark.usefixtures("seed_test_rng")


def _state_dict_equal(sd_a, sd_b) -> bool:
    if set(sd_a.keys()) != set(sd_b.keys()):
        return False
    return all(torch.equal(sd_a[k], sd_b[k]) for k in sd_a)


def _load_real_bc_policy_and_path():
    bc_ckpt = Path(sac_config.BC_CHECKPOINT_PATH)
    if not bc_ckpt.exists():
        pytest.skip(f"Real BC checkpoint not found: {bc_ckpt}")
    exp_cfg = json.loads((bc_ckpt.parents[1] / "config.json").read_text(encoding="utf-8"))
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
    return bc_model, bc_ckpt, ckpt


class _FixedBatchBuffer:
    def __init__(self, batch):
        self._batch = batch

    def sample(self, batch_size):
        return self._batch


# ==============================================================================
# AWAC
# ==============================================================================


@pytest.mark.unit
class TestAWACAgentContracts:
    def test_awac_nll_parity_and_outlier_clamping(self):
        scale = torch.tensor([0.5, 0.5, 1.0], dtype=torch.float32)
        bias = torch.tensor([0.5, 0.5, 0.0], dtype=torch.float32)
        mean = torch.tensor([[0.1, -0.2, 0.0]], dtype=torch.float32)
        log_std = torch.tensor([[-1.5, -1.5, -1.5]], dtype=torch.float32)
        target = torch.tensor([[0.55, 0.35, 0.1]], dtype=torch.float32)

        nll_awac = awac_nll(mean, log_std, target, scale, bias, eps=1e-6)
        nll_bc = bc_nll(mean, log_std, target, scale, bias, eps=1e-6)
        assert torch.allclose(nll_awac, nll_bc, atol=1e-4)

        # Extreme outlier log_prob gets clamped to [-100, 100] -> NLL in [-100, 100]
        extreme_nll = awac_nll(
            torch.tensor([[5.0, 5.0, 5.0]]),
            torch.tensor([[-5.0, -5.0, -5.0]]),
            torch.tensor([[0.0, 0.0, -1.0]]),
            scale,
            bias,
        )
        assert float(extreme_nll.item()) <= 100.0 + 1e-5

    def test_awac_update_warmup_gating_and_save_load_roundtrip(self, tmp_path):
        torch.manual_seed(0)
        np.random.seed(0)
        # Use non-clamped log_std bounds so awac_agent's log_prob.clamp(min=-100) cannot zero gradients
        cfg = make_awac_cfg(
            CRITIC_WARMUP_STEPS=3,
            TARGET_UPDATE_INTERVAL=1,
            LOG_STD_MIN=-3.0,
            LOG_STD_MAX=-1.0,
            LOG_STD_INIT_BIAS=-1.2,
        )
        agent = AWACAgent(device="cpu", cfg=cfg)
        buf = make_populated_replay_buffer(n_online=24, device="cpu", seed=0)

        grid = torch.randn(4, 5, 25, 11)
        scalars = torch.randn(4, 8)
        act_eval = agent.select_action(grid, scalars, evaluate=True)
        assert act_eval.shape == (4, 3)
        assert np.all(act_eval[:, 0] >= 0.0) and np.all(act_eval[:, 0] <= 1.0)
        assert np.all(act_eval[:, 1] >= 0.0) and np.all(act_eval[:, 1] <= 1.0)
        assert np.all(act_eval[:, 2] >= -1.0) and np.all(act_eval[:, 2] <= 1.0)

        actor_init = copy.deepcopy(agent.actor.state_dict())
        for _ in range(2):
            out = agent.update(buf)
            assert out["actor_loss"] == 0.0
        assert _state_dict_equal(agent.actor.state_dict(), actor_init)

        # Step 3 hits CRITIC_WARMUP_STEPS -> actor updates with finite loss and bounded weights
        out3 = agent.update(buf)
        assert not _state_dict_equal(agent.actor.state_dict(), actor_init)
        assert math.isfinite(out3["critic_loss"]) and math.isfinite(out3["actor_loss"])
        assert 0.0 < out3["awac_weight"] <= math.exp(3.0) + 1e-4

        ckpt_path = tmp_path / "awac.pt"
        agent.save(ckpt_path)
        restored = AWACAgent(device="cpu", cfg=cfg)
        restored.load(ckpt_path)
        assert restored.train_step == agent.train_step == 3
        assert _state_dict_equal(restored.actor.state_dict(), agent.actor.state_dict())
        assert _state_dict_equal(restored.critic.state_dict(), agent.critic.state_dict())
        assert _state_dict_equal(restored.critic_target.state_dict(), agent.critic_target.state_dict())

    def test_awac_critic_target_soft_updates_during_warmup(self):
        """
        Strict contract: during `CRITIC_WARMUP_STEPS`, the online critic updates on every
        step and `critic_target` must soft-update on `TARGET_UPDATE_INTERVAL`.
        """
        torch.manual_seed(0)
        cfg = make_awac_cfg(CRITIC_WARMUP_STEPS=10, TARGET_UPDATE_INTERVAL=2, TAU=0.5)
        agent = AWACAgent(device="cpu", cfg=cfg)
        buf = make_populated_replay_buffer(n_online=24, device="cpu", seed=1)

        actor_before = copy.deepcopy(agent.actor.state_dict())
        critic_before = copy.deepcopy(agent.critic.state_dict())
        target_before = copy.deepcopy(agent.critic_target.state_dict())

        for _ in range(4):
            agent.update(buf)

        assert not _state_dict_equal(agent.critic.state_dict(), critic_before)
        assert _state_dict_equal(agent.actor.state_dict(), actor_before)
        assert not _state_dict_equal(agent.critic_target.state_dict(), target_before), (
            "AWAC critic_target remained frozen at random initialization throughout critic warmup "
            "(early return at awac_agent.py skips soft_update)"
        )

    def test_awac_online_actor_and_critic_have_zero_dropout_in_train_mode(self):
        """
        Strict contract: consistent with SAC's zero-dropout RL contract, online `AWACActor`
        and `AWACCritic` must produce deterministic forward passes in `.train()` mode
        (zero stochastic dropout masks during training and advantage estimation).
        """
        torch.manual_seed(0)
        cfg = make_awac_cfg()
        agent = AWACAgent(device="cpu", cfg=cfg)
        agent.actor.train()
        agent.critic.train()

        grid = torch.randn(4, 5, 25, 11)
        scalars = torch.randn(4, 8)
        action = torch.tensor([[0.4, 0.0, 0.1]] * 4, dtype=torch.float32)

        torch.manual_seed(11)
        m1, ls1 = agent.actor(grid, scalars)
        q1_a, q2_a = agent.critic(grid, scalars, action)
        torch.manual_seed(22)
        m2, ls2 = agent.actor(grid, scalars)
        q1_b, q2_b = agent.critic(grid, scalars, action)

        assert torch.allclose(m1, m2) and torch.allclose(ls1, ls2), (
            "AWACActor exhibits stochastic dropout noise in .train() mode (expected dropout=0.0)"
        )
        assert torch.allclose(q1_a, q1_b) and torch.allclose(q2_a, q2_b), (
            "AWACCritic exhibits stochastic dropout noise in .train() mode (expected dropout=0.0)"
        )

    def test_awac_critic_target_is_deterministic_eval_mode(self):
        """
        Strict contract: `AWACAgent.critic_target` must be kept in `.eval()` mode and
        produce deterministic TD target Q-values across RNG seeds under `torch.no_grad()`.
        """
        torch.manual_seed(0)
        cfg = make_awac_cfg()
        agent = AWACAgent(device="cpu", cfg=cfg)

        grid = torch.randn(4, 5, 25, 11)
        scalars = torch.randn(4, 8)
        action = torch.tensor([[0.4, 0.0, 0.1]] * 4, dtype=torch.float32)

        assert agent.critic_target.training is False, (
            "AWACAgent.critic_target is in .train() mode instead of .eval()"
        )
        with torch.no_grad():
            torch.manual_seed(11)
            q1_1, q2_1 = agent.critic_target(grid, scalars, action)
            torch.manual_seed(22)
            q1_2, q2_2 = agent.critic_target(grid, scalars, action)
        assert torch.allclose(q1_1, q1_2) and torch.allclose(q2_1, q2_2), (
            "AWACAgent.critic_target produced stochastic Q-targets across RNG seeds"
        )


@pytest.mark.dataset
class TestAWACRealBCHandoff:
    def test_real_bc_checkpoint_loads_into_awac_with_eval_parity(self, record_property):
        bc_model, bc_ckpt, ckpt = _load_real_bc_policy_and_path()
        awac_agent = AWACAgent(device="cpu")
        awac_agent.load_actor_from_bc(bc_ckpt, strict=False)

        torch.manual_seed(0)
        grid = torch.randn(12, ckpt["grid_channels"], 25, 11)
        scalars = torch.randn(12, ckpt["scalar_dim"])

        with torch.no_grad():
            a_bc = bc_model(grid, scalars).cpu().numpy()
        a_awac = awac_agent.select_action(grid, scalars, evaluate=True)
        record_property("bc_to_awac_eval_max_abs_diff", round(float(np.max(np.abs(a_bc - a_awac))), 8))
        np.testing.assert_allclose(a_awac, a_bc, atol=1e-6)


# ==============================================================================
# IQL
# ==============================================================================


@pytest.mark.unit
class TestIQLAgentAndBufferContracts:
    def test_expectile_loss_symmetry_and_asymmetry(self):
        diff = torch.tensor([-2.0, 0.0, 2.0], dtype=torch.float32)

        loss_sym = expectile_loss(diff, tau=0.5)
        expected_sym = torch.tensor([2.0, 0.0, 2.0], dtype=torch.float32)
        assert torch.allclose(loss_sym, expected_sym, atol=1e-6)

        loss_asym = expectile_loss(diff, tau=0.7)
        expected_asym = torch.tensor([0.3 * 4.0, 0.0, 0.7 * 4.0], dtype=torch.float32)
        assert torch.allclose(loss_asym, expected_asym, atol=1e-6)

    def test_iql_update_target_soft_update_save_and_dual_config_injection(self, tmp_path):
        torch.manual_seed(0)
        algo_cfg = make_iql_cfg(TARGET_UPDATE_INTERVAL=2, TAU=0.5, BATCH_SIZE=8)
        net_cfg = SimpleNamespace(
            GRID_CHANNELS=5,
            SCALAR_DIM=8,
            LATENT_DIM=32,
            CNN_CHANNELS=[8, 16],
            KERNEL_SIZES=[3, 3],
            SCALAR_N_MLP_LAYERS=1,
            SCALAR_MLP_HIDDEN_SIZE=12,
            HEAD_N_MLP_LAYERS=2,
            HEAD_MLP_HIDDEN_SIZE=20,
            LOG_STD_INIT_BIAS=-1.8,
        )
        agent = IQLAgent(device="cpu", cfg=algo_cfg, network_cfg=net_cfg)
        assert agent.value_net.v_head[0].out_features == 20
        assert agent.actor.head.shared_net[0].out_features == 20

        buf = make_populated_replay_buffer(n_online=24, device="cpu", seed=2)
        target_0 = copy.deepcopy(agent.critic_target.state_dict())

        # Step 1 (1 % 2 != 0): critic/value/actor update, critic_target unchanged
        out1 = agent.update(buf)
        for key in ("value_loss", "critic_loss", "actor_loss", "mean_weight", "mean_q", "mean_v", "mean_adv"):
            assert math.isfinite(out1[key])
        assert _state_dict_equal(agent.critic_target.state_dict(), target_0)

        # Step 2 (2 % 2 == 0): critic_target soft-updates
        agent.update(buf)
        assert not _state_dict_equal(agent.critic_target.state_dict(), target_0)

        # save() writes actor state_dict loadable directly by another IQLAgent.actor
        ckpt_path = tmp_path / "iql_actor.pt"
        agent.save(ckpt_path)
        restored = IQLAgent(device="cpu", cfg=algo_cfg, network_cfg=net_cfg)
        restored.actor.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
        assert _state_dict_equal(restored.actor.state_dict(), agent.actor.state_dict())

    def test_iql_value_target_computation_is_deterministic(self):
        """
        Strict contract (API-agnostic): inside `IQLAgent.update()`, the `torch.no_grad()`
        Bellman target evaluation `next_v = self.value_net(next_grid, next_scalars)` must
        be deterministic across RNG seeds (passes whether fixed via `dropout=0.0` in
        `IQLValueNet` or toggling `value_net.eval()` around `next_v`).
        """
        torch.manual_seed(0)
        # CRITIC_LR=0.0 keeps value_net weights identical after value_opt.step() so only
        # stochasticity inside the no_grad next_v forward call is measured.
        cfg = make_iql_cfg(CRITIC_LR=0.0, ACTOR_LR=0.0, BATCH_SIZE=8)
        agent_1 = IQLAgent(device="cpu", cfg=cfg)
        agent_2 = copy.deepcopy(agent_1)

        buf = make_populated_replay_buffer(n_online=16, device="cpu", seed=3)
        fixed_buf = _FixedBatchBuffer(buf.sample(8))

        captured_1, captured_2 = [], []

        def _hook(storage):
            def _fn(module, inputs, output):
                if not torch.is_grad_enabled():
                    storage.append(output.detach().clone())
            return _fn

        h1 = agent_1.value_net.register_forward_hook(_hook(captured_1))
        h2 = agent_2.value_net.register_forward_hook(_hook(captured_2))
        try:
            torch.manual_seed(101)
            agent_1.update(fixed_buf)
            torch.manual_seed(202)
            agent_2.update(fixed_buf)
        finally:
            h1.remove()
            h2.remove()

        assert len(captured_1) >= 1 and len(captured_2) >= 1
        max_diff = float((captured_1[0] - captured_2[0]).abs().max().item())
        assert torch.allclose(captured_1[0], captured_2[0], atol=1e-6), (
            f"IQL Bellman target next_v is stochastic across RNG seeds (max_diff={max_diff:.5f}; "
            f"IQLValueNet runs dropout=0.2 in .train() mode during no_grad target computation)"
        )

    def test_iql_populate_buffer_retains_terminal_crash_and_preserves_timeout_bootstrap(self, tmp_path):
        """
        Strict contract (verified episode schema):
          - For a truncated episode (`truncated[-1]=True, terminated[-1]=False`), all retained
            transitions must keep `done=0.0` so Bellman backups still bootstrap.
          - For a crashed episode (`terminated[-1]=True, rewards[-1]=-10.0`), the final transition
            `(s_{T-1}, a_{T-1}, r=-10.0, done=1.0)` must be retained (since `done=1.0` zeroes
            `V(s_T)`, unrecorded `s_T` is not needed).
        """
        stats = make_sample_norm_stats()
        cfg = make_bc_train_cfg()
        wrapper = CarlaObsWrapper(norm_stats=stats, device="cpu", action_mode="continuous", cfg=cfg)

        # 1. Truncated episode: all retained transitions have done == 0.0
        trunc_dir = tmp_path / "trunc"
        trunc_dir.mkdir()
        write_synthetic_continuous_offline_demo(
            trunc_dir / "ep_trunc.npz", T=12, terminated_at_end=False, step_reward=1.0
        )
        buf_trunc = SACReplayBuffer(capacity=100, device="cpu")
        populate_buffer(buf_trunc, wrapper, str(trunc_dir))
        assert len(buf_trunc) == 11
        assert float(buf_trunc.dones[: len(buf_trunc)].max()) == 0.0

        # 2. Crashed episode: terminal crash reward (-10.0) and done=1.0 at t=T-1 must be retained
        crash_dir = tmp_path / "crash"
        crash_dir.mkdir()
        write_synthetic_continuous_offline_demo(
            crash_dir / "ep_crash.npz", T=12, terminated_at_end=True, terminal_reward=-10.0, step_reward=1.0
        )
        buf_crash = SACReplayBuffer(capacity=100, device="cpu")
        populate_buffer(buf_crash, wrapper, str(crash_dir))
        n = len(buf_crash)
        n_dones = int((buf_crash.dones[:n] > 0.5).sum())
        min_r = float(buf_crash.rewards[:n].min())
        assert n_dones == 1 and min_r == pytest.approx(-10.0), (
            f"train_iql.populate_buffer dropped terminal crash frame t=T-1 "
            f"(loaded {n}/12 transitions, done_count={n_dones}, min_reward={min_r:.2f}; expected done_count=1, min_reward=-10.0)"
        )

    def test_iql_critic_target_frozen_eval_and_populate_buffer_validation(self, tmp_path):
        """Regression tests for IQLAgent.critic_target eval/freeze and populate_buffer edge cases."""
        agent = IQLAgent(device="cpu", cfg=make_iql_cfg())
        assert agent.critic_target.training is False
        assert all(not p.requires_grad for p in agent.critic_target.parameters())

        wrapper = CarlaObsWrapper(
            norm_stats=make_sample_norm_stats(), device="cpu", action_mode="continuous", cfg=make_bc_train_cfg()
        )

        # Reject discrete (T, 2) int64 actions with an explicit ValueError
        disc_dir = tmp_path / "disc"
        disc_dir.mkdir()
        write_synthetic_continuous_offline_demo(disc_dir / "bad.npz", T=5, terminated_at_end=False)
        with np.load(disc_dir / "bad.npz") as z:
            d = {k: z[k] for k in z.files}
        d["actions"] = np.zeros((5, 2), dtype=np.int64)
        np.savez_compressed(disc_dir / "bad.npz", **d)
        with pytest.raises(ValueError, match="Incompatible actions"):
            populate_buffer(SACReplayBuffer(capacity=20, device="cpu"), wrapper, str(disc_dir))

        # Handle T=1 terminal crash cleanly
        t1_dir = tmp_path / "t1_crash"
        t1_dir.mkdir()
        write_synthetic_continuous_offline_demo(t1_dir / "ep1.npz", T=1, terminated_at_end=True, terminal_reward=-10.0)
        buf_t1 = SACReplayBuffer(capacity=20, device="cpu")
        populate_buffer(buf_t1, wrapper, str(t1_dir))
        assert len(buf_t1) == 1
        assert float(buf_t1.dones[0, 0]) == 1.0 and float(buf_t1.rewards[0, 0]) == pytest.approx(-10.0)


@pytest.mark.dataset
class TestIQLDatasetContracts:
    def test_iql_configured_data_dir_actions_match_agent_action_dim(self, record_property):
        """
        Strict configuration/data-pipeline contract: `.npz` episodes under
        `offline_rl_config.SAVE_DIR` must supply continuous floating-point actions
        matching `IQLAgent`'s 3-dimensional continuous action space (`ACTION_DIM == 3`).
        """
        data_dir = Path(offline_rl_config.SAVE_DIR)
        if not data_dir.exists():
            pytest.skip(f"Configured IQL data dir does not exist: {data_dir}")

        files = sorted(data_dir.glob("*.npz"))
        assert len(files) > 0, f"No .npz episode files found in offline_rl_config.SAVE_DIR: {data_dir}"

        sample_file = files[0]
        with np.load(sample_file) as d:
            assert "actions" in d.files, f"Missing 'actions' array in {sample_file.name}"
            actions = d["actions"]

        record_property("iql_data_dir", str(data_dir))
        record_property("iql_sample_file", sample_file.name)
        record_property("iql_sample_action_shape", str(actions.shape))
        record_property("iql_sample_action_dtype", str(actions.dtype))

        expected_dim = int(offline_rl_config.ACTION_DIM)
        assert actions.ndim == 2 and actions.shape[1] == expected_dim and np.issubdtype(actions.dtype, np.floating), (
            f"offline_rl_config.SAVE_DIR ({data_dir}) stores actions with shape={actions.shape}, "
            f"dtype={actions.dtype} (discrete manual controls) which is incompatible with IQLAgent's "
            f"continuous ACTION_DIM={expected_dim} (float32) and crashes SACCritic on first update"
        )

    def test_real_bc_checkpoint_loads_into_iql_with_eval_parity(self, record_property):
        bc_model, bc_ckpt, ckpt = _load_real_bc_policy_and_path()
        iql_agent = IQLAgent(device="cpu")
        iql_agent.load_actor_from_bc(bc_ckpt, strict=False)
        iql_agent.actor.eval()

        torch.manual_seed(0)
        grid = torch.randn(12, ckpt["grid_channels"], 25, 11)
        scalars = torch.randn(12, ckpt["scalar_dim"])

        with torch.no_grad():
            a_bc = bc_model(grid, scalars).cpu().numpy()
            _, _, a_iql_t = iql_agent.actor.sample(grid, scalars)
            a_iql = a_iql_t.cpu().numpy()
        record_property("bc_to_iql_eval_max_abs_diff", round(float(np.max(np.abs(a_bc - a_iql))), 8))
        np.testing.assert_allclose(a_iql, a_bc, atol=1e-6)


@pytest.mark.integration
class TestIQLExpectileConvergence:
    def test_iql_value_net_converges_to_analytical_0_7_expectile(self):
        """
        For a 50/50 bimodal Q target taking values {0.0, 10.0}, the analytical tau=0.7
        expectile is 10 * tau = 7.0 (well above the mean 5.0).
        """
        torch.manual_seed(0)
        cfg = make_iql_cfg(IQL_TAU=0.7)
        vnet = IQLValueNet(cfg=cfg)
        vnet.eval()  # isolate expectile math from training dropout
        opt = optim.Adam(vnet.parameters(), lr=5e-3)

        grid = torch.zeros(32, 5, 25, 11)
        scalars = torch.zeros(32, 8)
        q_targets = torch.tensor([[0.0]] * 16 + [[10.0]] * 16, dtype=torch.float32)

        for _ in range(120):
            v = vnet(grid, scalars)
            loss = expectile_loss(q_targets - v, cfg.IQL_TAU).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()

        with torch.no_grad():
            v_pred = float(vnet(grid[:1], scalars[:1]).item())
        assert abs(v_pred - 7.0) < 0.8, f"Expected 0.7-expectile near 7.0 (not mean 5.0), got {v_pred:.3f}"


# ==============================================================================
# IMITATION CONTROLLER & ENSEMBLE DAGGER
# ==============================================================================


@pytest.mark.dataset
class TestImitationControllerOffline:
    def test_imitation_controller_loads_real_bc_checkpoint_and_action_modes(self, tmp_path):
        bc_model, bc_ckpt, ckpt = _load_real_bc_policy_and_path()

        ctrl_det = ImitationController(
            env=None,
            model_path=str(bc_ckpt),
            record_dir=str(tmp_path / "rec_det"),
            epsilon=0.0,
            device="cpu",
        )
        torch.manual_seed(0)
        grid_t = torch.randn(1, ckpt["grid_channels"], 25, 11)
        scal_t = torch.randn(1, ckpt["scalar_dim"])

        with torch.no_grad():
            expected = bc_model(grid_t, scal_t).squeeze(0).cpu().numpy()
        actual = ctrl_det._get_action(grid_t, scal_t)
        np.testing.assert_allclose(actual, expected, atol=1e-6)

        ctrl_rand = ImitationController(
            env=None,
            model_path=str(bc_ckpt),
            record_dir=str(tmp_path / "rec_rand"),
            epsilon=1.0,
            device="cpu",
        )
        np.random.seed(0)
        for _ in range(10):
            rand_a = ctrl_rand._get_action(grid_t, scal_t)
            assert rand_a.shape == (3,)
            assert 0.0 <= rand_a[0] <= 1.0
            assert 0.0 <= rand_a[1] <= 1.0
            assert -1.0 <= rand_a[2] <= 1.0

    def test_imitation_controller_loads_gaussian_custom_arch_and_saves_clean_episodes(self, tmp_path):
        """
        Strict contracts for `ImitationController`:
          1. Must read architecture (`cnn_channels`, `latent_dim`, `decoupled`) and `is_gaussian`
             from the BC checkpoint + `config.json` rather than hardcoding `is_gaussian=False` and `bc_config`.
          2. Must preserve raw ego ID `9` in saved `obs_presence` (no in-place mutation to `3`)
             and write `"dones"` (matching the repo's `.npz` schema).
        """
        exp_dir = tmp_path / "gauss_bc_exp"
        (exp_dir / "models").mkdir(parents=True)
        policy = ImitationPolicy(
            mode="continuous",
            is_gaussian=True,
            decoupled=True,
            grid_channels=5,
            scalar_dim=8,
            cnn_channels=[8, 16],
            kernel_sizes=[3, 3],
            head_n_mlp_layers=2,
            head_mlp_hidden_size=16,
            scalar_n_mlp_layers=1,
            scalar_mlp_hidden_size=12,
            latent_dim=28,
        )
        ckpt_path = exp_dir / "models" / "best_model.pt"
        torch.save(
            {
                "mode": "continuous",
                "is_gaussian": True,
                "grid_channels": 5,
                "scalar_dim": 8,
                "model_state_dict": policy.state_dict(),
            },
            ckpt_path,
        )
        (exp_dir / "config.json").write_text(
            json.dumps(
                {
                    "mode": "continuous",
                    "is_gaussian": True,
                    "decoupled": True,
                    "cnn_channels": [8, 16],
                    "kernel_sizes": [3, 3],
                    "head_n_mlp_layers": 2,
                    "head_mlp_hidden_size": 16,
                    "scalar_n_mlp_layers": 1,
                    "scalar_mlp_hidden_size": 12,
                    "latent_dim": 28,
                    "dataset_meta": {"normalization_stats": make_sample_norm_stats()},
                }
            ),
            encoding="utf-8",
        )

        class _TinyEnv:
            def __init__(self):
                self.t = 0

            def reset(self):
                self.t = 0
                return make_raw_obs(), {}

            def step(self, action):
                self.t += 1
                return make_raw_obs(), 1.0, self.t >= 2, False, {}

        rec_dir = tmp_path / "recorded"
        ctrl = ImitationController(
            env=_TinyEnv(), model_path=str(ckpt_path), record_dir=str(rec_dir), max_steps=5, epsilon=0.0, device="cpu"
        )
        ctrl.run(episodes=1)
        saved = list(rec_dir.glob("*.npz"))
        assert len(saved) == 1
        with np.load(saved[0]) as z:
            assert "dones" in z.files, f"Expected 'dones' key in saved offline demo, got {z.files}"
            assert int(z["obs_presence"][0, 12, 5]) == 9, (
                f"ImitationController mutated saved obs_presence ego from 9 to {z['obs_presence'][0, 12, 5]}"
            )


@pytest.mark.unit
class TestEnsembleDAggerImportSafety:
    def test_import_train_interactive_dagger_has_no_fs_or_rng_side_effects(self, repo_root):
        code = "\n".join(
            [
                "import random, numpy as np, torch",
                "from pathlib import Path",
                "from config import bc_config",
                "target_dir = Path(bc_config.DATA_DIR) / 'interventions_raw'",
                "existed_before = target_dir.exists()",
                "random.seed(1234); np.random.seed(1234); torch.manual_seed(1234)",
                "r0 = random.getstate(); n0 = np.random.get_state()[1].copy(); t0 = torch.get_rng_state().clone()",
                "import imitation.train_interactive_dagger",
                "assert random.getstate() == r0, 'Python RNG mutated on import'",
                "assert (np.random.get_state()[1] == n0).all(), 'NumPy RNG mutated on import'",
                "assert torch.equal(torch.get_rng_state(), t0), 'Torch RNG mutated on import'",
                "if not existed_before:",
                "    assert not target_dir.exists(), 'DAGGER_DATA_DIR created on import'",
            ]
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"DAgger import side-effect check failed:\n{proc.stderr}"


@pytest.mark.integration
class TestEnsembleDAggerOffline:
    def test_ensemble_dagger_init_predict_warmup_save_load_and_dump(self, tmp_path):
        cfg = make_bc_train_cfg()
        d1 = EnsembleDAgger(
            env=None, wrapper=None, device="cpu", grid_channels=5, scalar_dim=8,
            cfg=cfg, ensemble_size=2, data_dir=tmp_path / "intv", seed=42,
        )
        d2 = EnsembleDAgger(
            env=None, wrapper=None, device="cpu", grid_channels=5, scalar_dim=8,
            cfg=cfg, ensemble_size=2, data_dir=tmp_path / "intv", seed=42,
        )
        # Reproducible initialization with identical seed, distinct weights across members
        assert _state_dict_equal(d1.models[0].state_dict(), d2.models[0].state_dict())
        assert not _state_dict_equal(d1.models[0].state_dict(), d1.models[1].state_dict())

        # predict_ensemble exact mean and [steer_var, throttle_var, brake_var] order
        grid_t = torch.randn(1, 5, 25, 11)
        scal_t = torch.randn(1, 8)
        mean_act, variances = d1.predict_ensemble(grid_t, scal_t)
        indiv = []
        for m in d1.models:
            m.eval()
            with torch.no_grad():
                indiv.append(m(grid_t, scal_t).cpu().numpy()[0])
        indiv_arr = np.stack(indiv, axis=0)
        np.testing.assert_allclose(mean_act, np.mean(indiv_arr, axis=0), atol=1e-6)
        np.testing.assert_allclose(
            variances,
            [np.var(indiv_arr[:, 2]), np.var(indiv_arr[:, 0]), np.var(indiv_arr[:, 1])],
            atol=1e-7,
        )

        # Warmup updates all ensemble members
        before_0 = copy.deepcopy(d1.models[0].state_dict())
        before_1 = copy.deepcopy(d1.models[1].state_dict())
        ds = make_synthetic_bc_dataset(n=20, grid_channels=5, scalar_dim=8, mode="continuous", seed=5)
        d1.warmup(ds, epochs=1, batch_size=4)
        assert not _state_dict_equal(d1.models[0].state_dict(), before_0)
        assert not _state_dict_equal(d1.models[1].state_dict(), before_1)

        # save_ensemble / load_ensemble round-trip
        ens_dir = tmp_path / "ens_saved"
        stats = make_sample_norm_stats()
        d1.save_ensemble(ens_dir, norm_stats=stats)
        meta = json.loads((ens_dir / "ensemble_meta.json").read_text(encoding="utf-8"))
        assert meta["ensemble_size"] == 2
        assert meta["normalization_stats"] == stats

        d_reloaded = EnsembleDAgger(
            env=None, wrapper=None, device="cpu", grid_channels=5, scalar_dim=8,
            cfg=cfg, ensemble_size=2, data_dir=tmp_path / "intv", seed=999,
        )
        d_reloaded.load_ensemble(ens_dir)
        assert _state_dict_equal(d_reloaded.models[0].state_dict(), d1.models[0].state_dict())
        assert _state_dict_equal(d_reloaded.models[1].state_dict(), d1.models[1].state_dict())

        # _dump_to_disk writes valid compressed .npz
        raw_buf = [
            {
                "obs": make_raw_obs(),
                "action": np.array([0, 3], dtype=np.int64),
                "reward": 1.0,
                "terminated": False,
                "truncated": (i == 2),
                "done": (i == 2),
                "t": i,
            }
            for i in range(3)
        ]
        out_npz = d1._dump_to_disk(raw_buf, out_dir=tmp_path / "dumped")
        assert out_npz.exists()
        with np.load(out_npz) as dz:
            for key in ("obs_presence", "obs_ego_speed_x", "actions", "rewards", "terminated", "truncated", "dones", "t"):
                assert key in dz.files
            assert dz["actions"].shape == (3, 2)

    def test_dagger_export_for_sac_loads_into_sac_agent_with_eval_parity(self, tmp_path):
        bc_cfg = make_bc_train_cfg()
        sac_cfg = make_sac_cfg(
            GRID_CHANNELS=5,
            SCALAR_DIM=8,
            LATENT_DIM=bc_cfg.LATENT_DIM,
            CNN_CHANNELS=bc_cfg.CNN_CHANNELS,
            KERNEL_SIZES=bc_cfg.KERNEL_SIZES,
            SCALAR_N_MLP_LAYERS=bc_cfg.SCALAR_N_MLP_LAYERS,
            SCALAR_MLP_HIDDEN_SIZE=bc_cfg.SCALAR_MLP_HIDDEN_SIZE,
            HEAD_N_MLP_LAYERS=bc_cfg.HEAD_N_MLP_LAYERS,
            HEAD_MLP_HIDDEN_SIZE=bc_cfg.HEAD_MLP_HIDDEN_SIZE,
        )
        dagger = EnsembleDAgger(
            env=None, wrapper=None, device="cpu", grid_channels=5, scalar_dim=8,
            cfg=bc_cfg, ensemble_size=2, data_dir=tmp_path / "intv", seed=42,
        )
        stats = make_sample_norm_stats()
        export_dir = tmp_path / "sac_handoff"
        dagger.export_for_sac(export_dir, norm_stats=stats, model_index=0)

        exported_ckpt = export_dir / "models" / "best_model.pt"
        exported_cfg = json.loads((export_dir / "config.json").read_text(encoding="utf-8"))
        assert exported_ckpt.exists()
        assert exported_cfg["dataset_meta"]["normalization_stats"] == stats

        sac_agent = SACAgent(device="cpu", cfg=sac_cfg)
        sac_agent.load_actor_from_bc(exported_ckpt, strict=False)

        torch.manual_seed(0)
        grid = torch.randn(8, 5, 25, 11)
        scalars = torch.randn(8, 8)
        dagger.models[0].eval()
        with torch.no_grad():
            a_dagger = dagger.models[0](grid, scalars).cpu().numpy()
        a_sac = sac_agent.select_action(grid, scalars, evaluate=True)
        np.testing.assert_allclose(a_sac, a_dagger, atol=1e-6)

    def test_ensemble_dagger_resets_after_intervention_crash_and_records_clean_controls(self, tmp_path, monkeypatch):
        """
        Strict contracts for `EnsembleDAgger.run_live_dagger()` / `human_intervention()`:
          1. If an episode terminates during `human_intervention()`, `run_live_dagger()` must
             reset `env` before continuing (never stepping a dead episode).
          2. Frame 0 saved by `human_intervention()` must retain raw ego ID `9` (not mutated to `3`).
          3. Saved controls at step `t` must record the post-step applied control (zero 1-step lag).
        """
        from imitation import train_interactive_dagger as dag_mod

        class _FakeControl:
            def __init__(self, throttle=0.0, brake=0.0, steer=0.0, reverse=False):
                self.throttle = throttle
                self.brake = brake
                self.steer = steer
                self.reverse = reverse

        class _FakeEgo:
            def __init__(self):
                self._ctrl = _FakeControl()

            def get_control(self):
                return self._ctrl

        class _FakeDAggerEnv:
            def __init__(self):
                self.reset_calls = 0
                self.stepped_after_terminal = False
                self._terminated = False
                self.ego_vehicle = _FakeEgo()

            def reset(self):
                self.reset_calls += 1
                self._terminated = False
                self.ego_vehicle._ctrl = _FakeControl(0.0, 0.0, 0.0, False)
                return make_raw_obs(throttle=0.0, brake=0.0, steer=0.0), {}

            def step(self, action, action_mode=None):
                if self._terminated:
                    self.stepped_after_terminal = True
                # Human takeover applies distinct post-step control and crashes on step 1
                if action_mode == "discrete":
                    self.ego_vehicle._ctrl = _FakeControl(0.45, 0.0, -0.35, False)
                    self._terminated = True
                    return make_raw_obs(throttle=0.45, brake=0.0, steer=-0.35), -10.0, True, False, {}
                return make_raw_obs(), 1.0, False, False, {}

        cfg = make_bc_train_cfg()
        wrapper = CarlaObsWrapper(norm_stats=make_sample_norm_stats(), device="cpu", action_mode="continuous", cfg=cfg)
        env = _FakeDAggerEnv()
        out_dir = tmp_path / "intv_live"
        dagger = EnsembleDAgger(
            env=env,
            wrapper=wrapper,
            device="cpu",
            grid_channels=5,
            scalar_dim=8,
            cfg=cfg,
            ensemble_size=2,
            data_dir=out_dir,
            seed=42,
            key_pressed_fn=lambda k: k in ("up", "left"),
            key_wait_fn=lambda _k: None,
            sleep_fn=lambda _s: None,
        )
        monkeypatch.setattr(dagger, "_update_spectator", lambda: None)
        monkeypatch.setattr(dag_mod, "UNCERTAINTY_THRESHOLD", -1.0)  # trigger intervention on step 0

        dagger.run_live_dagger(max_steps=2)

        assert env.stepped_after_terminal is False, (
            "run_live_dagger continued stepping a terminated episode after human_intervention crashed"
        )
        assert env.reset_calls >= 2, (
            f"Expected env.reset() after intervention termination (got {env.reset_calls} resets)"
        )
        saved = list(out_dir.glob("intervention_*.npz"))
        assert len(saved) == 1
        with np.load(saved[0]) as z:
            assert int(z["obs_presence"][0, 12, 5]) == 9, (
                f"DAgger frame 0 saved mutated ego={z['obs_presence'][0, 12, 5]} instead of 9"
            )
            assert float(z["obs_steering_angle"][0, 0]) == pytest.approx(-0.35, abs=1e-5), (
                f"DAgger human_intervention saved lagged pre-step steer {z['obs_steering_angle'][0, 0]} instead of -0.35"
            )


# ==============================================================================
# TARGETED CUDA SMOKE FOR AWAC & IQL
# ==============================================================================


@pytest.mark.integration
class TestOfflineRLCUDA:
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
    def test_awac_and_iql_cuda_update_smoke(self):
        torch.manual_seed(0)
        buf_gpu = make_populated_replay_buffer(n_online=24, device="cuda", seed=20)

        awac = AWACAgent(device=torch.device("cuda"), cfg=make_awac_cfg(CRITIC_WARMUP_STEPS=1))
        out_awac = awac.update(buf_gpu)
        assert math.isfinite(out_awac["critic_loss"]) and math.isfinite(out_awac["actor_loss"])

        iql = IQLAgent(device=torch.device("cuda"), cfg=make_iql_cfg())
        out_iql = iql.update(buf_gpu)
        assert (
            math.isfinite(out_iql["value_loss"])
            and math.isfinite(out_iql["critic_loss"])
            and math.isfinite(out_iql["actor_loss"])
        )
