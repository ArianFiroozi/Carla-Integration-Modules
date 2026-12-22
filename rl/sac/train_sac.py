import os
import time
import json
import random
import argparse
import datetime
import pickle
import shutil
from pathlib import Path
from utils.seed_utils import seed_everything
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter
from config import general_config
from utils.reward_compiler import compile_reward
from CarlaEnv.env import CarlaEnv
from agents.sac.sac_agent import SACAgent
from utils.replay_buffer import SACReplayBuffer
from utils.obs_wrapper import CarlaObsWrapper
from config import sac_config as cfg
from config import bc_config  # for wrapper settings
from utils.experiment_utils import get_experiment_creator
 
# -------------------------------------------------------------
# Helpers
# -------------------------------------------------------------


def load_norm_stats_from_bc_checkpoint():
    """
    Try to find normalization stats from the BC experiment folder.
    This is optional. If not found, wrapper will use empty stats.
    """
    try:
        bc_ckpt = Path(cfg.BC_CHECKPOINT_PATH)
        exp_dir = bc_ckpt.parents[1]
        config_path = exp_dir / "config.json"
        if config_path.exists():
            with open(config_path, "r") as f:
                data = json.load(f)
            stats = data.get("dataset_meta", {}).get("normalization_stats", {})
            return stats
    except Exception:
        pass
    return {}


def make_experiment_dir(resume_dir=None):
    """Create new experiment dir or use existing one for resume."""
    if resume_dir is not None:
        exp_dir = Path(resume_dir)
        if not exp_dir.exists():
            raise ValueError(f"Resume directory does not exist: {exp_dir}")
        print(f"Resuming experiment from: {exp_dir}")
        return exp_dir
    else:
        creator = get_experiment_creator()
        run_stamp = (
            f"{datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}_{creator}"
        )

        # dynamic path creation remains the same
        exp_dir = Path(cfg.SAVE_DIR) / run_stamp
        (exp_dir / "models").mkdir(parents=True, exist_ok=True)
        (exp_dir / "tb").mkdir(exist_ok=True)
        return exp_dir

def save_config(exp_dir):
    config_path = exp_dir / "config.json"
    cfg_dict = {k: str(v) if isinstance(v, Path) else v for k, v in cfg.__dict__.items() if k.isupper()}
    cfg_dict["creator"] = get_experiment_creator()
    with open(config_path, "w") as f:
        json.dump(cfg_dict, f, indent=2)


def find_latest_checkpoint(exp_dir):
    """Find the latest checkpoint in the experiment directory."""
    models_dir = Path(exp_dir) / "models"
    if not models_dir.exists():
        return None
    
    checkpoints = list(models_dir.glob("checkpoint_step_*.pt"))
    if not checkpoints:
        return None
    
    # Sort by step number
    checkpoints.sort(key=lambda x: int(x.stem.split("_")[-1]))
    return checkpoints[-1]


def find_checkpoint_state(exp_dir):
    """Find the latest checkpoint state file."""
    models_dir = Path(exp_dir) / "models"
    if not models_dir.exists():
        return None
    
    state_files = list(models_dir.glob("checkpoint_state_*.pkl"))
    print(f"Looking for state files in: {models_dir}")
    print(f"Found state files: {state_files}")
    
    if not state_files:
        return None
    state_files.sort(key=lambda x: int(x.stem.split("_")[-1]))
    return state_files[-1]

def save_full_checkpoint(exp_dir, step, agent, replay_buffer=None, optimizer_states=None, extra_info=None):
    """
    Crash-safe full checkpoint. Guarantees:
      - NEVER raises: a failed save (e.g. disk full) logs a loud warning and training continues.
        (The 2026-07-04 run died with [Errno 28] at the step-100k buffer save — never again.)
      - Atomic-ish: the big .pkl is written to a .tmp file and renamed only when complete, so a
        crash mid-write can't leave a truncated file that masquerades as a valid checkpoint.
      - Graceful degradation: if free disk looks too small for a buffer-included save (estimated
        from the newest existing checkpoint), the buffer is skipped for THIS save — weights and
        optimizer states are always worth keeping.
    """
    models_dir = exp_dir / "models"

    # Always save model weights first (small, ~10MB)
    try:
        model_path = models_dir / f"checkpoint_step_{step}.pt"
        agent.save(model_path)
    except Exception as e:
        print(f"[CHECKPOINT WARN] Could not save model weights at step {step}: {e}")
        return None, None

    # Disk preflight: estimate the state-file size from the newest existing one (if any)
    if replay_buffer is not None:
        try:
            existing = sorted(models_dir.glob("checkpoint_state_*.pkl"),
                              key=lambda p: p.stat().st_size)
            if existing:
                est_bytes = existing[-1].stat().st_size * 1.2 + 200 * 1024 * 1024
                free_bytes = shutil.disk_usage(models_dir).free
                if free_bytes < est_bytes:
                    print(f"[CHECKPOINT WARN] Low disk: {free_bytes/1e9:.1f}GB free < "
                          f"~{est_bytes/1e9:.1f}GB needed. Saving WITHOUT replay buffer this time "
                          f"— free up space before the next resume!")
                    replay_buffer = None
        except Exception:
            pass  # preflight is best-effort; the write itself is also guarded

    # Build state dict
    state = {
        'step': step,
        'optimizer_states': optimizer_states,
        'extra_info': extra_info,
        'log_alpha': agent.log_alpha.detach().cpu() if agent.auto_entropy else None,
        'rng_state': {
            'python': random.getstate(),
            'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(),
            'torch_cuda': torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
        }
    }

    if replay_buffer is not None:
        state['replay_buffer'] = replay_buffer
        print("  Including replay buffer in this checkpoint")

    state_path = models_dir / f"checkpoint_state_{step}.pkl"
    tmp_path = models_dir / f"checkpoint_state_{step}.pkl.tmp"
    try:
        with open(tmp_path, 'wb') as f:
            pickle.dump(state, f)
        tmp_path.replace(state_path)   # atomic rename: only complete files get the real name
        size_mb = state_path.stat().st_size / (1024*1024)
        print(f"Saved checkpoint at step {step} ({size_mb:.0f}MB)")
        return model_path, state_path
    except Exception as e:
        print(f"[CHECKPOINT WARN] Failed to save state at step {step}: {e}")
        print("[CHECKPOINT WARN] Training CONTINUES — but fix the disk before relying on --resume.")
        try:
            if tmp_path.exists():
                tmp_path.unlink()   # don't leave multi-GB partial files around
        except Exception:
            pass
        return model_path, None


def load_full_checkpoint(exp_dir, device):
    """
    Load the newest COMPLETE checkpoint: a step whose .pt (weights) and .pkl (state) both
    exist and whose pickle actually deserializes. Walks backwards through older checkpoints
    if the newest is unpaired (a save died halfway) or corrupt (truncated by a crash).
    """
    models_dir = Path(exp_dir) / "models"
    if not models_dir.exists():
        print("No complete checkpoint found.")
        return None

    state_files = sorted(models_dir.glob("checkpoint_state_*.pkl"),
                         key=lambda p: int(p.stem.split("_")[-1]))

    for state_path in reversed(state_files):
        step = int(state_path.stem.split("_")[-1])
        model_path = models_dir / f"checkpoint_step_{step}.pt"
        if not model_path.exists():
            print(f"[RESUME WARN] {state_path.name} has no matching weights file — trying older checkpoint.")
            continue
        try:
            with open(state_path, 'rb') as f:
                checkpoint_state = pickle.load(f)
        except Exception as e:
            print(f"[RESUME WARN] {state_path.name} is unreadable ({e}) — trying older checkpoint.")
            continue

        print(f"Loading model from: {model_path}")
        print(f"Loading state from: {state_path}")
        if checkpoint_state.get('replay_buffer') is None:
            print(f"[RESUME WARN] Checkpoint at step {step} has NO replay buffer — resuming from "
                  f"it will reset the buffer (catastrophic-forgetting risk in off-policy RL).")
        return {
            'model_path': model_path,
            'checkpoint_state': checkpoint_state
        }

    print("No complete checkpoint found.")
    return None


# -------------------------------------------------------------
# Evaluation
# -------------------------------------------------------------
def run_eval_episode(env, agent, wrapper, max_steps):
    obs, _ = env.reset()
    wrapper.reset()

    rewards = []
    terminated_flag = False
    truncated_flag = False
    tick_failed_flag = False

    for t in range(max_steps):
        grid, scalars = wrapper.preprocess(obs)
        grid_t, scalars_t = wrapper.to_tensor(grid, scalars)

        action = agent.select_action(grid_t, scalars_t, evaluate=True)[0]

        obs, reward, terminated, truncated, info = env.step(action)
        if isinstance(info, dict) and info.get("tick_failed_recovery"):
            tick_failed_flag = True
            break

        rewards.append(float(reward))

        if terminated or truncated:
            terminated_flag = terminated
            truncated_flag = truncated
            break

    end_reason = (
        "tick_failed_recovery"
        if tick_failed_flag
        else ("terminated" if terminated_flag else ("truncated" if truncated_flag else "max_steps"))
    )
    return {
        "return": float(np.sum(rewards)),
        "mean_reward": float(np.mean(rewards)) if rewards else 0.0,
        "length": len(rewards),
        "end_reason": end_reason,
    }


def evaluate(agent, env, wrapper, episodes, max_steps):
    all_returns = []
    all_lengths = []
    end_reasons = {}

    for ep in range(episodes):
        result = run_eval_episode(env, agent, wrapper, max_steps)
        all_returns.append(result["return"])
        all_lengths.append(result["length"])
        end_reasons[result["end_reason"]] = end_reasons.get(result["end_reason"], 0) + 1

    return {
        "avg_return": float(np.mean(all_returns)) if all_returns else 0.0,
        "std_return": float(np.std(all_returns)) if all_returns else 0.0,
        "avg_length": float(np.mean(all_lengths)) if all_lengths else 0.0,
        "end_reasons": end_reasons,
    }


def cleanup_old_checkpoints(exp_dir, keep=3):
    """Delete old checkpoints, preserving `best_model.pt` and the `keep` most recent COMPLETE (.pt + .pkl) pairs."""
    models_dir = Path(exp_dir) / "models"
    if not models_dir.exists():
        return

    ckpt_by_step = {}
    for p in models_dir.glob("checkpoint_step_*.pt"):
        suffix = p.stem.split("_")[-1]
        if suffix.isdigit():
            ckpt_by_step[int(suffix)] = p

    state_by_step = {}
    for p in models_dir.glob("checkpoint_state_*.pkl"):
        suffix = p.stem.split("_")[-1]
        if suffix.isdigit():
            state_by_step[int(suffix)] = p

    # Always keep best model
    to_keep = {models_dir / "best_model.pt"}

    # Preserve the `keep` newest COMPLETE paired steps so an unpaired file from a failed
    # save can never displace the last resumable checkpoint pair.
    complete_steps = sorted(set(ckpt_by_step) & set(state_by_step))
    if complete_steps:
        kept_steps = complete_steps[-keep:] if keep > 0 else []
        for s in kept_steps:
            to_keep.add(ckpt_by_step[s])
            to_keep.add(state_by_step[s])
    elif keep > 0:
        # Fallback when only weight-only or state-only files exist
        for s in sorted(ckpt_by_step)[-keep:]:
            to_keep.add(ckpt_by_step[s])
        for s in sorted(state_by_step)[-keep:]:
            to_keep.add(state_by_step[s])

    # Delete everything else (including stale unpaired files and leftover .tmp files)
    for pattern in ["checkpoint_step_*", "checkpoint_state_*"]:
        for f in models_dir.glob(pattern):
            if f not in to_keep:
                f.unlink()
                print(f"  Deleted old: {f.name}")



# ============================================================
# Enhanced TensorBoard Logging
# ============================================================

def log_config_to_tensorboard(tb_writer, config_dict):
    """
    Log all config parameters to TensorBoard as both text and scalars.
    """
    # Full config as formatted JSON in Text tab
    clean_config = {k: str(v) if isinstance(v, Path) else v 
                    for k, v in config_dict.items() 
                    if k.isupper() and not k.startswith('_')}
    
    config_str = json.dumps(clean_config, indent=2, default=str)
    tb_writer.add_text("Config/Hyperparameters", f"```json\n{config_str}\n```", 0)
    
    # Individual parameters as scalars or text
    for k, v in clean_config.items():
        if isinstance(v, (int, float, bool)):
            tb_writer.add_scalar(f"Config/{k}", float(v), 0)
        else:
            tb_writer.add_text(f"Config/{k}", str(v), 0)
    
    print("[TB] Config logged to TensorBoard")


def log_network_info(tb_writer, agent):
    """
    Log network architecture details.
    """
    # Count parameters
    actor_params = sum(p.numel() for p in agent.actor.parameters())
    critic_params = sum(p.numel() for p in agent.critic.parameters())
    total_params = actor_params + critic_params
    
    info_text = (
        f"Actor parameters: {actor_params:,}\n"
        f"Critic parameters: {critic_params:,}\n"
        f"Total parameters: {total_params:,}\n"
        f"Grid channels: {cfg.GRID_CHANNELS}\n"
        f"Scalar dim: {cfg.SCALAR_DIM}\n"
        f"Latent dim: {cfg.LATENT_DIM}\n"
        f"Action dim: {cfg.ACTION_DIM}\n"
        f"CNN channels: {cfg.CNN_CHANNELS}\n"
        f"Kernel sizes: {cfg.KERNEL_SIZES}"
    )
    tb_writer.add_text("Network/Architecture", info_text, 0)
    tb_writer.add_scalar("Network/actor_params", actor_params, 0)
    tb_writer.add_scalar("Network/critic_params", critic_params, 0)
    tb_writer.add_scalar("Network/total_params", total_params, 0)
    
    print(f"[TB] Network info logged ({total_params:,} total params)")


def log_policy_stats(tb_writer, agent, grid_t, scalars_t, step):
    """
    Log detailed policy statistics: log_std, action distribution, etc.
    """
    with torch.no_grad():
        mean, log_std = agent.actor.forward(grid_t, scalars_t)
        std = log_std.exp()
        
        # Log log_std statistics
        tb_writer.add_scalar("policy/log_std_mean", log_std.mean().item(), step)
        tb_writer.add_scalar("policy/log_std_max", log_std.max().item(), step)
        tb_writer.add_scalar("policy/log_std_min", log_std.min().item(), step)
        
        # Log std statistics
        tb_writer.add_scalar("policy/std_mean", std.mean().item(), step)
        tb_writer.add_scalar("policy/std_max", std.max().item(), step)
        
        # Per-dimension log_std
        for i, name in enumerate(["throttle", "brake", "steer"]):
            tb_writer.add_scalar(f"policy/log_std_{name}", log_std[0, i].item(), step)
            tb_writer.add_scalar(f"policy/mean_{name}", mean[0, i].item(), step)
        
        # Sample actions and log their statistics
        actions, logp, mean_actions = agent.actor.sample(grid_t, scalars_t)
        
        tb_writer.add_scalar("policy/action_mean_throttle", actions[:, 0].mean().item(), step)
        tb_writer.add_scalar("policy/action_mean_brake", actions[:, 1].mean().item(), step)
        tb_writer.add_scalar("policy/action_mean_steer", actions[:, 2].mean().item(), step)
        
        
        # Log deterministic action (for comparison)
        tb_writer.add_scalar("policy/action_std_throttle", actions[:, 0].std(unbiased=False).item(), step)
        tb_writer.add_scalar("policy/action_std_brake", actions[:, 1].std(unbiased=False).item(), step)
        tb_writer.add_scalar("policy/action_std_steer", actions[:, 2].std(unbiased=False).item(), step)

        # Log entropy of current policy
        tb_writer.add_scalar("policy/entropy", -logp.mean().item(), step)


def log_critic_stats(tb_writer, agent, grid_t, scalars_t, actions_t, step):
    """
    Log critic Q-value statistics.
    """
    with torch.no_grad():
        q1, q2 = agent.critic(grid_t, scalars_t, actions_t)
        
        tb_writer.add_scalar("critic/q1_mean", q1.mean().item(), step)
        tb_writer.add_scalar("critic/q1_std", q1.std().item(), step)
        tb_writer.add_scalar("critic/q1_min", q1.min().item(), step)
        tb_writer.add_scalar("critic/q1_max", q1.max().item(), step)
        
        tb_writer.add_scalar("critic/q2_mean", q2.mean().item(), step)
        tb_writer.add_scalar("critic/q2_std", q2.std().item(), step)
        
        tb_writer.add_scalar("critic/q_diff_mean", (q1 - q2).abs().mean().item(), step)


def log_replay_buffer_stats(tb_writer, replay_buffer, step, rewards=None):
    """
    Log replay buffer statistics.
    """
    if len(replay_buffer) == 0:
        return
    if rewards is None:
        _, _, _, rewards, _, _, _ = replay_buffer.sample(min(1000, len(replay_buffer)))
        
    tb_writer.add_scalar("replay/buffer_size", len(replay_buffer), step)
    tb_writer.add_scalar("replay/reward_mean", rewards.mean().item(), step)
    tb_writer.add_scalar("replay/reward_std", rewards.std().item(), step)
    tb_writer.add_scalar("replay/reward_min", rewards.min().item(), step)
    tb_writer.add_scalar("replay/reward_max", rewards.max().item(), step)



def load_specific_checkpoint(pkl_path, device):
    """Load a specific checkpoint to branch a new experiment from."""
    state_path = Path(pkl_path)
    step = state_path.stem.split("_")[-1]
    model_path = state_path.parent / f"checkpoint_step_{step}.pt"
    
    if not state_path.exists() or not model_path.exists():
        print(f"Error: Missing files for {state_path}")
        return None
        
    print(f"Branching from model: {model_path}")
    print(f"Branching from state: {state_path}")
    
    with open(state_path, 'rb') as f:
        checkpoint_state = pickle.load(f)
        
    return {
        'model_path': model_path,
        'checkpoint_state': checkpoint_state
    }

def main(argv=None, env_factory=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--map", type=str, default=cfg.CARLA_MAP_PATH)
    parser.add_argument("--vehicles", type=int, default=cfg.CARLA_VEHICLES,
                        help="NPC vehicle count (Scenario B traffic = 30). Defaults to config "
                             "CARLA_VEHICLES; pass explicitly so the scenario is always on record.")
    parser.add_argument("--max-steps", type=int, default=cfg.CARLA_MAX_STEPS)
    parser.add_argument("--device", type=str, default=cfg.DEVICE)
    parser.add_argument("--seed", type=int, default=cfg.GLOBAL_SEED)
    parser.add_argument("--resume", action="store_true",default=cfg.RESUME_CHECKPOINT, help="Resume from latest checkpoint")
    parser.add_argument("--resume-dir", type=str, default=None, help="Specific experiment directory to resume from")
    parser.add_argument("--branch-from", type=str, default=cfg.BRANCH_FROM, help="Path to a specific .pkl state to branch a NEW experiment from")
    args = parser.parse_args(argv)

    # Passing --resume-dir clearly means "resume", so don't also require the separate
    # --resume flag (previously --resume-dir alone was silently ignored -> fresh start).
    if args.resume_dir:
        args.resume = True

    # --------------------------- Assumptions ---------------------------
    # We assume CONTINUOUS ACTIONS ONLY (no discrete mode).
    # We use CarlaObsWrapper for preprocessing.
    # -------------------------------------------------------------------

    seed_everything(args.seed)

    # Fail fast if SAVE_DIR is unreachable (e.g. external drive not plugged in) — a clear
    # message beats a cryptic WinError mkdir crash after CARLA is already running.
    save_root = Path(cfg.SAVE_DIR)
    try:
        save_root.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise SystemExit(
            f"[FATAL] SAVE_DIR is not reachable: {save_root} ({e})\n"
            f"        Is the drive connected? Fix SAVE_DIR in config/sac_config.py."
        )
    free_gb = shutil.disk_usage(save_root).free / 1e9
    print(f"[DISK] Experiments root: {save_root} | free space: {free_gb:.1f} GB")
    if free_gb < 30:
        print(f"[DISK WARN] < 30 GB free. Two rolling buffer checkpoints can need ~25 GB at "
              f"full buffer capacity — consider lowering REPLAY_BUFFER_SIZE or freeing space.")

    # Determine experiment directory
    if args.branch_from:
        print("Branching experiment...")
        exp_dir = make_experiment_dir() # Forces a NEW directory
        save_config(exp_dir)
    elif args.resume and args.resume_dir:
        exp_dir = make_experiment_dir(resume_dir=args.resume_dir)
    elif args.resume:
        # Try to find the latest experiment directory
        save_dir = Path(cfg.SAVE_DIR)
        exp_dirs = sorted([d for d in save_dir.iterdir() if d.is_dir()], reverse=True)
        if exp_dirs:
            exp_dir = make_experiment_dir(resume_dir=str(exp_dirs[0]))
        else:
            print("No experiment directories found to resume from. Starting new experiment.")
            exp_dir = make_experiment_dir()
            save_config(exp_dir)
    else:
        exp_dir = make_experiment_dir()
        save_config(exp_dir)
    
    tb_writer = SummaryWriter(str(exp_dir / "tb"))
    log_config_to_tensorboard(tb_writer, cfg.__dict__)
    print("Experiment dir:", exp_dir)
    print("Device:", args.device)

    # Load norm stats — NOT optional in practice: with empty stats the z-score wrapper
    # zeroes/garbles every observation and the agent trains blind with no error raised.
    # (Risk is real here: the BC experiment folder was deleted and restored from a zip —
    # if config.json didn't make it back, this is the only guard that catches it.)
    norm_stats = load_norm_stats_from_bc_checkpoint()
    if not norm_stats:
        raise SystemExit(
            f"[FATAL] No normalization stats found in the BC experiment's config.json:\n"
            f"        {Path(cfg.BC_CHECKPOINT_PATH).parents[1] / 'config.json'}\n"
            f"        Restore the FULL BC experiment folder (incl. config.json), not just the .pt."
        )

    # Create environment
    print("\n" + "!" * 60)
    print(f"!!  SCENARIO: {args.vehicles} NPC vehicles "
          f"({'A — empty map' if args.vehicles == 0 else 'B — traffic' if args.vehicles >= 30 else 'custom'})")
    print("!" * 60 + "\n")
    tb_writer.add_scalar("Config/carla_vehicles_actual", args.vehicles, 0)

    env_cls = CarlaEnv if env_factory is None else env_factory
    env = env_cls(
        map_path=args.map,
        walkers_count=cfg.CARLA_WALKERS,
        vehicles_count=args.vehicles,
        max_steps=args.max_steps,
        init_speed=cfg.CARLA_INIT_SPEED,
        action_mode="continuous",
        random_ego_spawn=cfg.RANDOM_EGO_START_POS,
        random_vehicle_spawn=cfg.RANDOM_VEHICLE_START_POS
    )

    # Wrapper + Agent + Replay Buffer
    wrapper = CarlaObsWrapper(norm_stats=norm_stats, device=args.device, action_mode="continuous")
    agent = SACAgent(device=args.device)
    log_network_info(tb_writer, agent)
    # Initialize training state variables
    total_steps = 0
    episode = 0
    best_eval_return = -1e9
    
    # Handle resume vs fresh start vs branch
    checkpoint_data = None
    if args.branch_from:
        checkpoint_data = load_specific_checkpoint(args.branch_from, args.device)
    elif args.resume:
        checkpoint_data = load_full_checkpoint(exp_dir, args.device)
        
    if checkpoint_data is not None:
        # Restore the frozen BC anchor FIRST: load_actor_from_bc sets both actor and bc_actor
        # to the BC weights; agent.load() below then overwrites actor/critic with the trained
        # checkpoint, leaving bc_actor = real BC policy. Without this, bc_actor stayed the
        # RANDOM deepcopy from __init__ after every resume, and the BC penalty (beta~25) pulled
        # the policy toward noise — a likely second contributor to the 75k-resume collapse.
        if cfg.LOAD_BC_WEIGHTS and Path(cfg.BC_CHECKPOINT_PATH).exists():
            agent.load_actor_from_bc(cfg.BC_CHECKPOINT_PATH, strict=False)
        elif cfg.LOAD_BC_WEIGHTS:
            raise SystemExit(
                f"[FATAL] Resuming with LOAD_BC_WEIGHTS=True but BC checkpoint not found:\n"
                f"        {cfg.BC_CHECKPOINT_PATH}\n"
                f"        The BC-penalty anchor would be RANDOM weights. Restore the checkpoint first."
            )

        # Load model
        agent.load(checkpoint_data['model_path'])
        
        # Load state
        state = checkpoint_data['checkpoint_state']
        total_steps = state['step']
        
        # Safe buffer loading 
        replay_buffer = state.get('replay_buffer')
        if replay_buffer is None:
            print("[WARN] Replay buffer not found in this checkpoint. Initializing a fresh one.")
            replay_buffer = SACReplayBuffer(capacity=cfg.REPLAY_BUFFER_SIZE, device=args.device)
            if cfg.PRELOAD_EXPERT_DATA:
                replay_buffer.load_offline_dataset(cfg.COMPILED_DATASET_PATH)
        else:
            replay_buffer.device = args.device
            print(f"Restored replay buffer with {len(replay_buffer)} transitions (device={replay_buffer.device}).")
            
        # Restore optimizer states
        opt_states = state.get('optimizer_states', {})
        if 'actor_opt' in opt_states:
            agent.actor_opt.load_state_dict(opt_states['actor_opt'])
            print("Restored actor optimizer state")
        if 'critic_opt' in opt_states:
            agent.critic_opt.load_state_dict(opt_states['critic_opt'])
            print("Restored critic optimizer state")
        if agent.auto_entropy and 'alpha_opt' in opt_states:
            agent.alpha_opt.load_state_dict(opt_states['alpha_opt'])
            print("Restored alpha optimizer state")
        
        # Restore log_alpha (SAC entropy temperature) 
        if agent.auto_entropy and state.get('log_alpha') is not None:
            agent.log_alpha.data.copy_(state['log_alpha'].to(agent.device))
            print(f"Restored log_alpha: {agent.log_alpha.exp().item():.4f}")
        
        # Restore episode info if available
        extra_info = state.get('extra_info', {})
        episode = extra_info.get('episode', 0)
        best_eval_return = extra_info.get('best_eval_return', -1e9)
        
        # Restore RNG states
        rng_state = state.get('rng_state', {})
        if rng_state:
            random.setstate(rng_state['python'])
            np.random.set_state(rng_state['numpy'])
            torch.set_rng_state(rng_state['torch'])
            if rng_state['torch_cuda'] is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state(rng_state['torch_cuda'])
        
        print(f"Resumed training from step {total_steps}, episode {episode}")

    else:
        # Fresh start (or no valid checkpoint found)
        print("Starting fresh.")
        replay_buffer = SACReplayBuffer(capacity=cfg.REPLAY_BUFFER_SIZE, device=args.device)
        
        if cfg.PRELOAD_EXPERT_DATA:
            replay_buffer.load_offline_dataset(cfg.COMPILED_DATASET_PATH)
        
        # Load BC weights if configured
        if cfg.LOAD_BC_WEIGHTS and Path(cfg.BC_CHECKPOINT_PATH).exists():
            print(f"Loading BC weights from: {cfg.BC_CHECKPOINT_PATH}")
            agent.load_actor_from_bc(cfg.BC_CHECKPOINT_PATH, strict=False)
        elif cfg.LOAD_BC_WEIGHTS:
            # Fail fast: silently training a RANDOM actor (and anchoring the BC penalty to
            # random weights) through a 100k warmup is a wasted day, not a run.
            raise SystemExit(
                f"[FATAL] LOAD_BC_WEIGHTS=True but BC checkpoint not found:\n"
                f"        {cfg.BC_CHECKPOINT_PATH}\n"
                f"        Restore the checkpoint (or set LOAD_BC_WEIGHTS=False deliberately)."
            )
    
    # Continue training if not finished
    if total_steps >= cfg.MAX_TRAIN_STEPS:
        print(f"Training already completed! Total steps: {total_steps} >= {cfg.MAX_TRAIN_STEPS}")
        tb_writer.close()
        env.close()
        return

    obs, _ = env.reset()
    wrapper.reset()
    grid, scalars = wrapper.preprocess(obs)

    episode_reward = 0.0
    episode_len = 0
    episode_start = time.time()

    try:
        while total_steps < cfg.MAX_TRAIN_STEPS:
            # Reuse the preprocessed (grid, scalars) from the initial reset or prior step's
            # next_obs so ObsHistory is pushed exactly once per simulator frame (critical when
            # WINDOW_SIZE > 1).
            grid_t, scalars_t = wrapper.to_tensor(grid, scalars)

            # Action selection
            if cfg.USE_RANDOM_POLICY_WARMUP and total_steps < cfg.WARMUP_STEPS:
                # random action in env bounds
                raw_action = np.random.uniform(low=cfg.ACTION_LOW, high=cfg.ACTION_HIGH, size=(cfg.ACTION_DIM,))
            else:
                raw_action = agent.select_action(grid_t, scalars_t, evaluate=False)[0]

            raw_action = np.asarray(raw_action, dtype=np.float32)
            

            # Env step
            next_obs, reward, terminated, truncated, info = env.step(raw_action)

            # Skip spliced transitions when CarlaEnv recovered from a transient tick failure:
            # `next_obs` belongs to a freshly spawned episode, not the post-action state.
            if isinstance(info, dict) and info.get("tick_failed_recovery"):
                print("[WARN] Skipping tick_failed_recovery transition and resetting episode state.")
                obs = next_obs
                wrapper.reset()
                grid, scalars = wrapper.preprocess(obs)
                episode_reward = 0.0
                episode_len = 0
                episode_start = time.time()
                continue

            done = terminated 
            episode_done = terminated or truncated

            # Preprocess next obs
            next_grid, next_scalars = wrapper.preprocess(next_obs)

            # Store the RAW policy action. The actor proposes raw actions, so the critic must be
            # trained on raw actions (actor/critic consistency) AND so the raw pedal-overlap
            # penalty actually teaches the policy not to hedge. The env's exclusivity/floor are
            # part of the deterministic dynamics that produced `reward` and `next_obs`.
            replay_buffer.add(
                grid_obs=grid,
                scalar_obs=scalars,
                action=raw_action,
                reward=reward, # reward is already compiled before so no worries
                next_grid_obs=next_grid,
                next_scalar_obs=next_scalars,
                done=done
            )

            obs = next_obs
            grid, scalars = next_grid, next_scalars
            episode_reward += float(reward)
            episode_len += 1
            total_steps += 1

            # Updates   
            if total_steps >= cfg.UPDATE_AFTER and len(replay_buffer) >= cfg.BATCH_SIZE:
                
                # NEW: Add bc_mse and beta to the aggregator
                agg = {"critic_loss":0.0, "actor_loss":0.0, "alpha_loss":0.0,
                    "critic_grad_norm":0.0, "actor_grad_norm":0.0, "alpha_grad_norm":0.0,
                    "alpha":0.0, "bc_mse": 0.0, "beta": 0.0}

                
                for _ in range(cfg.GRADIENT_UPDATES):
                    losses = agent.update(replay_buffer)
                    for k in agg:
                        agg[k] += losses.get(k, 0)

                # average
                for k in agg:
                    agg[k] /= cfg.GRADIENT_UPDATES

                # log ONCE
                tb_writer.add_scalar("train/critic_loss", agg["critic_loss"], total_steps)
                tb_writer.add_scalar("train/actor_loss",  agg["actor_loss"],  total_steps)
                tb_writer.add_scalar("train/alpha_loss",  agg["alpha_loss"],  total_steps)
                tb_writer.add_scalar("train/alpha",       agg["alpha"],       total_steps)
                
                # Log BC regularization stats
                tb_writer.add_scalar("train/bc_mse",      agg["bc_mse"],      total_steps)
                tb_writer.add_scalar("train/beta",        agg["beta"],        total_steps)

                tb_writer.add_scalar("grad_norms/critic", agg["critic_grad_norm"], total_steps)
                tb_writer.add_scalar("grad_norms/actor",  agg["actor_grad_norm"],  total_steps)
                tb_writer.add_scalar("grad_norms/alpha",  agg["alpha_grad_norm"],  total_steps)

                if total_steps % cfg.LOG_EVERY == 0:
                    g, s, a, r, _, _, _ = replay_buffer.sample(cfg.BATCH_SIZE)
                    log_policy_stats(tb_writer, agent, g, s, total_steps)
                    log_critic_stats(tb_writer, agent, g, s, a, total_steps)
                    log_replay_buffer_stats(tb_writer, replay_buffer, total_steps, rewards=r)

            # End of episode
            if episode_done or episode_len >= args.max_steps:
                ep_time = time.time() - episode_start
                print(f"[Episode {episode+1}] return={episode_reward:.2f} len={episode_len} time={ep_time:.1f}s")
                tb_writer.add_scalar("train/episode_return", episode_reward, episode + 1)
                tb_writer.add_scalar("train/episode_length", episode_len, episode + 1)

                obs, _ = env.reset()
                wrapper.reset()
                grid, scalars = wrapper.preprocess(obs)

                episode += 1
                episode_reward = 0.0
                episode_len = 0
                episode_start = time.time()

            # Evaluation
            if total_steps % cfg.EVAL_INTERVAL == 0:
                eval_result = evaluate(agent, env, wrapper, cfg.EVAL_EPISODES, args.max_steps)
                print(f"[EVAL @ step {total_steps}] avg_return={eval_result['avg_return']:.2f}")
                tb_writer.add_scalar("eval/avg_return", eval_result["avg_return"], total_steps)
                tb_writer.add_scalar("eval/avg_length", eval_result["avg_length"], total_steps)

                # Save best model
                if eval_result["avg_return"] > best_eval_return:
                    best_eval_return = eval_result["avg_return"]
                    best_path = exp_dir / "models" / "best_model.pt"
                    agent.save(best_path)
                    print("Saved best model:", best_path)

                # evaluate() shares `env` and `wrapper` and leaves them at the end of the last
                # eval episode; reset training episode state so the next step never splices a
                # pre-eval observation with a post-eval env.step().
                if total_steps < cfg.MAX_TRAIN_STEPS:
                    obs, _ = env.reset()
                    wrapper.reset()
                    grid, scalars = wrapper.preprocess(obs)
                    episode_reward = 0.0
                    episode_len = 0
                    episode_start = time.time()

            # Checkpoint
            if total_steps % cfg.CHECKPOINT_INTERVAL == 0:
                # Collect optimizer states
                optimizer_states = {
                    'actor_opt': agent.actor_opt.state_dict(),
                    'critic_opt': agent.critic_opt.state_dict(),
                }
                if agent.auto_entropy:
                    optimizer_states['alpha_opt'] = agent.alpha_opt.state_dict()
                
                # Collect extra info for resume
                extra_info = {
                    'episode': episode,
                    'best_eval_return': best_eval_return,
                    'episode_reward': episode_reward,
                    'episode_len': episode_len,
                }
                
                save_buffer_this_time = (total_steps % (cfg.CHECKPOINT_INTERVAL * cfg.SAVE_BUFFER_EVERY) == 0)

                # ROLLING CHECKPOINTS: prune to KEEP-1 BEFORE writing the new one, so peak disk
                # usage during the multi-GB buffer write is (KEEP-1) + 1 checkpoints, and a
                # failed write still leaves the newest good checkpoint intact.
                # e.g. saving 85k: delete 75k (keeping 80k) -> write 85k -> 80k + 85k on disk.
                cleanup_old_checkpoints(exp_dir, keep=max(1, cfg.KEEP_CHECKPOINTS - 1))

                save_full_checkpoint(
                    exp_dir=exp_dir,
                    step=total_steps,
                    agent=agent,
                    replay_buffer=replay_buffer if save_buffer_this_time else None,
                    optimizer_states=optimizer_states,
                    extra_info=extra_info
                )

        print("Training finished.")

    except KeyboardInterrupt:
        print("\nTraining interrupted by user. Saving final checkpoint...")
        # Save checkpoint on interrupt
        optimizer_states = {
            'actor_opt': agent.actor_opt.state_dict(),
            'critic_opt': agent.critic_opt.state_dict(),
        }
        if agent.auto_entropy:
            optimizer_states['alpha_opt'] = agent.alpha_opt.state_dict()
        
        extra_info = {
            'episode': episode,
            'best_eval_return': best_eval_return,
            'episode_reward': episode_reward,
            'episode_len': episode_len,
        }
        
        save_full_checkpoint(
            exp_dir=exp_dir,
            step=total_steps,
            agent=agent,
            replay_buffer=replay_buffer,
            optimizer_states=optimizer_states,
            extra_info=extra_info
        )
        print("Final checkpoint saved.")

    except Exception:
        # CARLA server crash / SSH drop / any runtime error: don't lose the run.
        import traceback
        print("\n[ERROR] Training crashed. Saving emergency checkpoint so you can --resume...")
        traceback.print_exc()
        try:
            optimizer_states = {
                'actor_opt': agent.actor_opt.state_dict(),
                'critic_opt': agent.critic_opt.state_dict(),
            }
            if agent.auto_entropy:
                optimizer_states['alpha_opt'] = agent.alpha_opt.state_dict()
            extra_info = {
                'episode': episode,
                'best_eval_return': best_eval_return,
                'episode_reward': episode_reward,
                'episode_len': episode_len,
            }
            save_full_checkpoint(
                exp_dir=exp_dir,
                step=total_steps,
                agent=agent,
                replay_buffer=replay_buffer,
                optimizer_states=optimizer_states,
                extra_info=extra_info
            )
            print(f"Emergency checkpoint saved at step {total_steps}.")
            print(f"Resume with: python -m rl.sac.train_sac --resume-dir \"{exp_dir}\"")
        except Exception as save_err:
            print(f"[ERROR] Could not save emergency checkpoint: {save_err}")

    finally:
        tb_writer.flush()
        tb_writer.close()
        try:
            env.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()