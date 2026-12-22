import copy
import math
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal

from config import sac_config as cfg
_default_cfg = cfg
from networks.feature_extractor import FeatureExtractor
from networks.actor_heads import BCGaussianContinuousHead
from networks.critic_heads import TwinQCriticHead

 
class SACActor(nn.Module):
    """
    Actor = FeatureExtractor + Gaussian Head (mean/log_std)
    Uses tanh-squashed Gaussian policy with action scaling.
    """
    def __init__(
        self,
        grid_channels=5,
        scalar_dim=8,
        latent_dim=128,
        action_dim=3,
        log_std_min=-5,
        log_std_max=2,
        action_low=None,
        action_high=None,
        cfg=None,
    ):
        super().__init__()
        c = cfg if cfg is not None else _default_cfg
        self.feature_extractor = FeatureExtractor(
            grid_channels=grid_channels,
            scalar_dim=scalar_dim,
            latent_dim=latent_dim,
            cnn_channels=getattr(c, "CNN_CHANNELS", _default_cfg.CNN_CHANNELS),
            kernel_sizes=getattr(c, "KERNEL_SIZES", _default_cfg.KERNEL_SIZES),
            n_mlp_layers=getattr(c, "SCALAR_N_MLP_LAYERS", _default_cfg.SCALAR_N_MLP_LAYERS),
            mlp_hidden_size=getattr(c, "SCALAR_MLP_HIDDEN_SIZE", _default_cfg.SCALAR_MLP_HIDDEN_SIZE),
            dropout=0.0,   # no dropout in the RL actor (consistent train/eval, no stochastic latents)
        )
        self.head = BCGaussianContinuousHead(
            latent_dim=latent_dim,
            action_dim=action_dim,
            log_std_min=log_std_min,
            log_std_max=log_std_max,
            n_mlp_layers=getattr(c, "HEAD_N_MLP_LAYERS", _default_cfg.HEAD_N_MLP_LAYERS),
            mlp_hidden_size=getattr(c, "HEAD_MLP_HIDDEN_SIZE", _default_cfg.HEAD_MLP_HIDDEN_SIZE),
            log_std_init_bias=getattr(c, "LOG_STD_INIT_BIAS", None),
        )

        # action scaling buffers
        if action_low is None:
            action_low = [-1.0] * action_dim
        if action_high is None:
            action_high = [1.0] * action_dim

        action_low = torch.tensor(action_low, dtype=torch.float32)
        action_high = torch.tensor(action_high, dtype=torch.float32)

        self.register_buffer("action_low", action_low)
        self.register_buffer("action_high", action_high)

        action_scale = (action_high - action_low) / 2.0
        action_bias = (action_high + action_low) / 2.0
        self.register_buffer("action_scale", action_scale)
        self.register_buffer("action_bias", action_bias)
        if torch.any(action_scale <= 0):
            raise ValueError(f"Invalid action bounds: low={action_low}, high={action_high}")

    def forward(self, grid, scalars):
        latent = self.feature_extractor(grid, scalars)
        mean, log_std = self.head(latent)
        return mean, log_std

    def sample(self, grid, scalars):
        mean, log_std = self.forward(grid, scalars)
        std = log_std.exp()

        normal = Normal(mean, std)
        z = normal.rsample()                # reparameterization
        a = torch.tanh(z)                   # [-1,1]

        # scale to environment bounds
        action = a * self.action_scale + self.action_bias

        # log_prob with tanh correction + scaling correction
        log_prob = normal.log_prob(z).sum(-1, keepdim=True)
        log_prob -= torch.log(1 - a.pow(2) + 1e-6).sum(-1, keepdim=True)
        log_prob -= torch.log(self.action_scale + 1e-6).sum(-1, keepdim=True)

        # deterministic action
        mean_action = torch.tanh(mean) * self.action_scale + self.action_bias

        return action, log_prob, mean_action


class SACCritic(nn.Module):
    """
    Critic = FeatureExtractor + TwinQHead
    """
    def __init__(self, grid_channels=5, scalar_dim=8, latent_dim=128, action_dim=3, cfg=None):
        super().__init__()
        c = cfg if cfg is not None else _default_cfg
        self.feature_extractor = FeatureExtractor(
            grid_channels=grid_channels,
            scalar_dim=scalar_dim,
            latent_dim=latent_dim,
            cnn_channels=getattr(c, "CNN_CHANNELS", _default_cfg.CNN_CHANNELS),
            kernel_sizes=getattr(c, "KERNEL_SIZES", _default_cfg.KERNEL_SIZES),
            n_mlp_layers=getattr(c, "SCALAR_N_MLP_LAYERS", _default_cfg.SCALAR_N_MLP_LAYERS),
            mlp_hidden_size=getattr(c, "SCALAR_MLP_HIDDEN_SIZE", _default_cfg.SCALAR_MLP_HIDDEN_SIZE),
            dropout=0.0,   # no dropout in the Q-network: dropout in the target made TD targets noisy
        )
        self.head = TwinQCriticHead(
            latent_dim=latent_dim,
            action_dim=action_dim,
        )

    def forward(self, grid, scalars, action):
        latent = self.feature_extractor(grid, scalars)
        q1, q2 = self.head(latent, action)
        return q1, q2


class SACAgent:
    def __init__(self, device=None, cfg=None):
        self.cfg = cfg if cfg is not None else _default_cfg
        self.device = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))

        # Actor
        self.actor = SACActor(
            grid_channels=self.cfg.GRID_CHANNELS,
            scalar_dim=self.cfg.SCALAR_DIM,
            latent_dim=self.cfg.LATENT_DIM,
            action_dim=self.cfg.ACTION_DIM,
            log_std_min=self.cfg.LOG_STD_MIN,
            log_std_max=self.cfg.LOG_STD_MAX,
            action_low=self.cfg.ACTION_LOW,
            action_high=self.cfg.ACTION_HIGH,
            cfg=self.cfg,
        ).to(self.device)

        # Critic + target
        self.critic = SACCritic(
            grid_channels=self.cfg.GRID_CHANNELS,
            scalar_dim=self.cfg.SCALAR_DIM,
            latent_dim=self.cfg.LATENT_DIM,
            action_dim=self.cfg.ACTION_DIM,
            cfg=self.cfg,
        ).to(self.device)

        self.critic_target = copy.deepcopy(self.critic).to(self.device)
        self.critic_target.eval()   # never run stochastic layers (e.g. dropout) inside the TD target
        for p in self.critic_target.parameters():
            p.requires_grad = False

        # Optimizers
        self.actor_opt = optim.Adam(self.actor.parameters(), lr=self.cfg.ACTOR_LR, weight_decay=self.cfg.WEIGHT_DECAY)
        self.critic_opt = optim.Adam(self.critic.parameters(), lr=self.cfg.CRITIC_LR, weight_decay=self.cfg.WEIGHT_DECAY)

        # Entropy (alpha)
        self.auto_entropy = self.cfg.AUTO_ENTROPY
        if self.auto_entropy:
            self.target_entropy = -self.cfg.ACTION_DIM * self.cfg.TARGET_ENTROPY_SCALE
            self.log_alpha = torch.tensor(self.cfg.INIT_ALPHA, dtype=torch.float32, device=self.device).log().requires_grad_(True)
            self.alpha_opt = optim.Adam([self.log_alpha], lr=self.cfg.ALPHA_LR)
        else:
            self._alpha = self.cfg.INIT_ALPHA

        self.train_step = 0
        
        # =========================================================
        # BC REGULARIZATION (TRAINING WHEELS)
        # =========================================================
        self.bc_actor = copy.deepcopy(self.actor).to(self.device)
        # Freeze the BC actor completely
        for p in self.bc_actor.parameters():
            p.requires_grad = False

        self.bc_penalty_init = self.cfg.BC_PENALTY_INIT  
        self.bc_penalty_steps = self.cfg.BC_PENALTY_STEPS  # Steps until weight hits 0

        # NEW: State variables to fix TensorBoard zigzags
        self.last_actor_loss = 0.0
        self.last_alpha_loss = 0.0
        self.last_bc_mse = 0.0
        self.last_beta = self.bc_penalty_init
        self.last_actor_grad_norm = 0.0
        self.last_alpha_grad_norm = 0.0

    @property
    def alpha(self):
        if self.auto_entropy:
            return self.log_alpha.exp()
        return torch.tensor(self._alpha, device=self.device)


    def select_action(self, grid, scalars, evaluate=False):
        """
        grid: torch.Tensor [B,C,H,W]
        scalars: torch.Tensor [B,S]
        returns numpy action
        """
        self.actor.eval()
        with torch.no_grad():
            if evaluate:
                _, _, action = self.actor.sample(grid, scalars)
            else:
                action, _, _ = self.actor.sample(grid, scalars)
        self.actor.train()
        return action.cpu().numpy()


    def update(self, replay_buffer):
        """
        One SAC update step with configurable update frequencies
        """
        self.train_step += 1
        c = self.cfg

        grid, scalars, actions, rewards, next_grid, next_scalars, dones = replay_buffer.sample(c.BATCH_SIZE)
        rewards = rewards.view(-1, 1)
        dones = dones.view(-1, 1)
        
        # For storing gradient norms to return
        grad_norms = {}
        
        # Determine which components to update this step

        is_warmed_up = (self.train_step >= c.CRITIC_WARMUP_STEPS) or getattr(c, 'FORCE_SKIP_WARMUP', False)        
        update_critic = (self.train_step % c.CRITIC_UPDATE_EVERY == 0)
        update_actor = (self.train_step % c.ACTOR_UPDATE_EVERY == 0) and is_warmed_up
        update_alpha = (self.train_step % c.ALPHA_UPDATE_EVERY == 0) and is_warmed_up
        
        # ---------------------- Critic update ----------------------
        critic_loss = torch.tensor(0.0)
        if update_critic:
            with torch.no_grad():
                next_action, next_logp, _ = self.actor.sample(next_grid, next_scalars)
                q1_t, q2_t = self.critic_target(next_grid, next_scalars, next_action)
                q_t = torch.min(q1_t, q2_t) - self.alpha * next_logp
                target_q = rewards + (1.0 - dones) * c.GAMMA * q_t

            q1, q2 = self.critic(grid, scalars, actions)
            
            

            if c.USE_HUBER_LOSS: 
                critic1_loss = torch.nn.functional.smooth_l1_loss(q1, target_q, beta=1.0)
                critic2_loss = torch.nn.functional.smooth_l1_loss(q2, target_q, beta=1.0)
                critic_loss = critic1_loss + critic2_loss
            else:
                
                critic_loss = ((q1 - target_q).pow(2) + (q2 - target_q).pow(2)).mean()

            self.critic_opt.zero_grad()
            critic_loss.backward()
            
            # Compute critic gradient norm BEFORE clipping
            critic_grad_norm = self._compute_grad_norm(self.critic.parameters())
            grad_norms["critic_grad_norm"] = critic_grad_norm
            
            torch.nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=1.0)
            self.critic_opt.step()

            # Soft-update critic_target whenever the online critic updates (including during
            # critic warmup so multi-step Bellman backups propagate before actor updates start).
            if self.train_step % c.TARGET_UPDATE_INTERVAL == 0:
                self.soft_update(self.critic, self.critic_target, c.TAU)
        else:
            grad_norms["critic_grad_norm"] = 0.0

        # If still in warmup, return early (but after possible critic update)
        if not is_warmed_up:
            grad_norms["actor_grad_norm"] = 0.0
            grad_norms["alpha_grad_norm"] = 0.0
            return {
                "critic_loss": critic_loss.item() if isinstance(critic_loss, torch.Tensor) else critic_loss,
                "actor_loss": 0.0,
                "alpha_loss": 0.0,
                "alpha": self.alpha.item(),
                "bc_mse": 0.0,
                "beta": self.bc_penalty_init,
                **grad_norms
            }

        # ---------------------- Actor update -----------------------
        if update_actor:
            new_action, logp, mean_action = self.actor.sample(grid, scalars)
            
            # Detach critic to prevent actor gradients from flowing into critic
            q1_pi, q2_pi = self.critic(grid, scalars, new_action)
            q_pi = torch.min(q1_pi, q2_pi)

            # 1. Standard SAC RL Loss
            actor_rl_loss = (self.alpha.detach() * logp - q_pi).mean()

            # 2. Decaying BC Penalty
            with torch.no_grad():
                # Get the expert's deterministic action
                _, _, bc_mean_action = self.bc_actor.sample(grid, scalars)
            
            # Calculate MSE between RL mean and BC mean
            bc_mse = torch.nn.functional.mse_loss(mean_action, bc_mean_action)
            
            # Calculate current beta (decays linearly, but never below BC_PENALTY_FLOOR).
            # The floor is a permanent tether: with beta -> 0 the actor eventually
            # free-maximizes an imperfect critic (extrapolation exploits, stall equilibrium).
            beta_floor = getattr(c, 'BC_PENALTY_FLOOR', 0.0)
            beta = max(beta_floor, self.bc_penalty_init * (1.0 - self.train_step / self.bc_penalty_steps))
            
            if c.USE_Q_NORM:
                q_norm = torch.max(q_pi.abs().mean().detach() , torch.tensor(1.0, device=self.device))
                normalized_rl_loss = actor_rl_loss / q_norm
                actor_loss = normalized_rl_loss + beta * bc_mse
            else:
                actor_loss = actor_rl_loss + beta * bc_mse

            self.actor_opt.zero_grad()
            actor_loss.backward()
            
            # Compute actor gradient norm BEFORE clipping
            actor_grad_norm = self._compute_grad_norm(self.actor.parameters())
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=1.0)
            self.actor_opt.step()

            # Save state for logging
            self.last_actor_loss = actor_loss.item()
            self.last_bc_mse = bc_mse.item()
            self.last_beta = beta
            self.last_actor_grad_norm = actor_grad_norm
            grad_norms["actor_grad_norm"] = actor_grad_norm
        else:
            # Keep previous values for clean TensorBoard logs
            grad_norms["actor_grad_norm"] = self.last_actor_grad_norm
        
        # ---------------------- Alpha update -----------------------
        if update_alpha and self.auto_entropy:
            # Need to recompute logp if we didn't do actor update
            if not update_actor:
                with torch.no_grad():
                    _, logp, _ = self.actor.sample(grid, scalars)
            
            alpha_loss = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean()
            self.alpha_opt.zero_grad()
            alpha_loss.backward()

            # Compute alpha gradient norm
            alpha_grad_norm = self.log_alpha.grad.abs().item() if self.log_alpha.grad is not None else 0.0
            self.alpha_opt.step()

            # Hard ceiling on alpha: a policy whose entropy sits below an unreachable target
            # produces a CONSTANT-sign alpha gradient, which Adam integrates into exponential
            # alpha growth (0.1 -> 1.8 in the 400k run) that then poisons the TD target via
            # -alpha*logpi'. The clamp caps the damage no matter how targets are configured.
            alpha_max = getattr(c, 'ALPHA_MAX', None)
            if alpha_max is not None:
                with torch.no_grad():
                    self.log_alpha.clamp_(max=math.log(alpha_max))

            # Save state for logging
            self.last_alpha_loss = alpha_loss.item()
            self.last_alpha_grad_norm = alpha_grad_norm
            grad_norms["alpha_grad_norm"] = alpha_grad_norm
        else:
            grad_norms["alpha_grad_norm"] = self.last_alpha_grad_norm

        return {
            "critic_loss": critic_loss.item() if isinstance(critic_loss, torch.Tensor) else critic_loss,
            "actor_loss": self.last_actor_loss,
            "alpha_loss": self.last_alpha_loss,
            "alpha": self.alpha.item(),
            "bc_mse": self.last_bc_mse,  
            "beta": self.last_beta,      
            **grad_norms
        }

    def _compute_grad_norm(self, parameters):
        """
        Compute total gradient norm for a set of parameters.
        """
        total_norm = 0.0
        for p in parameters:
            if p.grad is not None:
                param_norm = p.grad.data.norm(2)
                total_norm += param_norm.item() ** 2
        return total_norm ** 0.5


    @staticmethod
    def soft_update(source, target, tau):
        for src_param, tgt_param in zip(source.parameters(), target.parameters()):
            tgt_param.data.copy_(tau * src_param.data + (1.0 - tau) * tgt_param.data)

    def save(self, path):
        torch.save({
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "critic_target": self.critic_target.state_dict(),
            "actor_opt": self.actor_opt.state_dict(),
            "critic_opt": self.critic_opt.state_dict(),
            "log_alpha": self.log_alpha.detach().cpu() if self.auto_entropy else None,
            "alpha_opt": self.alpha_opt.state_dict() if self.auto_entropy else None,
            "train_step": self.train_step,
        }, path)

    def load(self, path):
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        self.critic_target.load_state_dict(ckpt["critic_target"])
        self.actor_opt.load_state_dict(ckpt["actor_opt"])
        self.critic_opt.load_state_dict(ckpt["critic_opt"])
        if self.auto_entropy and ckpt.get("log_alpha") is not None:
            # Copy data into existing tensor instead
            self.log_alpha.data.copy_(ckpt["log_alpha"].to(self.device))
            # Optimizer already exists and points to correct tensor
            if ckpt.get("alpha_opt") is not None:
                self.alpha_opt.load_state_dict(ckpt["alpha_opt"])
                
        if "train_step" in ckpt:
            self.train_step = ckpt["train_step"]


    def load_actor_from_bc(self, bc_checkpoint_path, strict=False):
        """
        Optional: load BC weights into SAC actor.
        Translates keys from ImitationPolicy (BC) to SACActor (RL).
        """

        ckpt = torch.load(bc_checkpoint_path, map_location=self.device, weights_only=False)
        
        if "model_state_dict" in ckpt:
            state = ckpt["model_state_dict"]
        else:
            state = ckpt
            
        translated_state = {}
        for k, v in state.items():
            if k.startswith("extractor."):
                new_key = k.replace("extractor.", "feature_extractor.", 1)
                translated_state[new_key] = v
                
            elif k.startswith("actor.head."):
                new_key = k.replace("actor.head.", "head.mean_head.", 1)
                translated_state[new_key] = v
            # --------------------------------------------------------
                
            elif k.startswith("actor."):
                new_key = k.replace("actor.", "head.", 1)
                translated_state[new_key] = v
            else:
                translated_state[k] = v
                
        missing, unexpected = self.actor.load_state_dict(translated_state, strict=strict)

        # CRITICAL: refresh the frozen BC anchor so bc_mse regularizes toward the REAL BC
        # policy. In __init__ bc_actor was a deepcopy of the still-random actor, so without
        # this the actor was being pulled toward random noise.
        self.bc_actor = copy.deepcopy(self.actor).to(self.device)
        for p in self.bc_actor.parameters():
            p.requires_grad = False
        self.bc_actor.eval()

        print("\n[INFO] BC Weights Loaded into SAC Actor Successfully!")
        if missing:
            print(f"[WARN] Missing keys during load (Usually safe if just log_std): {missing}")
        if unexpected:
            print(f"[WARN] Unexpected keys in BC checkpoint: {unexpected}\n")