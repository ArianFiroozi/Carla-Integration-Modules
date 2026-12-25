# File: rl/sac/eval_sac.py

import time
from collections import Counter
from pathlib import Path
import argparse
import json
import math
import numpy as np
import torch
from CarlaEnv.env import CarlaEnv
from agents.sac.sac_agent import SACAgent
from config import sac_config as cfg
from config import bc_config
import datetime
from torch.utils.tensorboard import SummaryWriter
import carla
from config import general_config
from utils.reward_compiler import compile_reward
from utils.obs_wrapper import CarlaObsWrapper
from utils.seed_utils import seed_everything
from utils.hud_renderer import HudFrameData, LivePreviewWindow, render_standalone_dashboard
from utils.eval_recorder import (
    BCAnchorEvaluator,
    EpisodeTelemetryRecorder,
    create_eval_cameras,
    destroy_eval_cameras,
    extract_sac_internals,
    get_git_commit,
    parse_video_res,
    raw_spatial_flrb,
)
import random
import matplotlib.pyplot as plt
from scipy import stats as scipy_stats

DEVICE = cfg.DEVICE


def load_norm_stats_from_bc_checkpoint(bc_checkpoint_path=None):
    """Try to find normalization stats from the BC experiment folder."""
    candidates = []
    if bc_checkpoint_path is not None:
        candidates.append(Path(bc_checkpoint_path))
    default_bc = Path(cfg.BC_CHECKPOINT_PATH)
    if default_bc not in candidates:
        candidates.append(default_bc)

    for bc_ckpt in candidates:
        try:
            exp_dir = bc_ckpt.parents[1]
            config_path = exp_dir / "config.json"
            if config_path.exists():
                with open(config_path, "r") as f:
                    data = json.load(f)
                stats = data.get("dataset_meta", {}).get("normalization_stats", {})
                if stats:
                    return stats
        except Exception:
            pass
    return {}


def _safe_wilcoxon(a, b):
    """Paired Wilcoxon signed-rank test, returning (0.0, 1.0) when all paired diffs are zero."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if diff.size == 0 or np.all(diff == 0.0):
        return 0.0, 1.0
    stat, pval = scipy_stats.wilcoxon(a, b)
    return float(stat), float(pval)


def get_latest_experiment(root):
    """Find the latest experiment directory."""
    folders = [f for f in Path(root).iterdir() if f.is_dir()]
    if not folders:
        raise FileNotFoundError("No experiment folders found.")
    return sorted(folders)[-1]


def get_best_or_last_checkpoint(model_dir):
    """Get best model or latest checkpoint."""
    best = model_dir / "best_model.pt"
    if best.exists():
        return best, "best_model"
    
    ckpts = list(model_dir.glob("checkpoint_step_*.pt"))
    if not ckpts:
        raise FileNotFoundError(f"No checkpoints in {model_dir}")
    ckpts_sorted = sorted(ckpts, key=lambda p: int(p.stem.split("_")[-1]))
    return ckpts_sorted[-1], ckpts_sorted[-1].stem


def resolve_paths(args):
    """Resolve model path and experiment directory."""
    if args.model_path:
        model_path = Path(args.model_path)
        exp_dir = model_path.parents[1]
        config_path = exp_dir / "config.json"
        eval_dir = exp_dir / "eval"
        if not getattr(args, "out_dir", None):
            eval_dir.mkdir(exist_ok=True)
        return model_path, config_path, eval_dir

    root = Path(args.experiments_root)
    exp_dir = root / args.exp_id if args.exp_id else get_latest_experiment(root)
    model_path, _ = get_best_or_last_checkpoint(exp_dir / "models")
    config_path = exp_dir / "config.json"
    eval_dir = exp_dir / "eval"
    if not getattr(args, "out_dir", None):
        eval_dir.mkdir(exist_ok=True)
    return model_path, config_path, eval_dir


def resolve_bc_checkpoint_for_exp(config_path):
    """Find the BC parent checkpoint path from the experiment's config.json or sac_config."""
    try:
        if config_path and Path(config_path).exists():
            with open(config_path, "r") as f:
                exp_cfg = json.load(f)
            bc_path = exp_cfg.get("BC_CHECKPOINT_PATH")
            if bc_path and Path(bc_path).exists():
                return Path(bc_path)
    except Exception:
        pass
    return Path(cfg.BC_CHECKPOINT_PATH)


def update_spectator(env):
    """
    Update the spectator (free camera in CARLA window) to follow the vehicle.
    """
    world = env.world
    ego_vehicle = env.ego_vehicle
    if ego_vehicle is None:
        return

    spectator = world.get_spectator()
    tr = ego_vehicle.get_transform()
    forward = tr.get_forward_vector()

    # Position spectator behind and above
    cam_loc = tr.location - forward * 8.0 + carla.Location(z=3.0)
    cam_rot = carla.Rotation(pitch=-12.0, yaw=tr.rotation.yaw, roll=0.0)
    spectator.set_transform(carla.Transform(cam_loc, cam_rot))


def run_eval_episode(
    env,
    agent,
    wrapper,
    max_steps,
    record_video=False,
    video_path=None,
    telemetry_path=None,
    update_spectator_flag=True,
    seed=None,
    episode_idx=1,
    video_res=(960, 540),
    crf=25,
    show_hud=True,
    top_down=False,
    bc_anchor=None,
    live_window=None,
):
    """Run a single evaluation episode with H.264 HUD recording and full brain telemetry."""
    obs, _ = env.reset(seed=seed)
    wrapper.reset()

    cameras = []
    recorder = None
    if record_video and video_path is not None:
        cameras, recorder = create_eval_cameras(
            env,
            video_path,
            width=video_res[0],
            height=video_res[1],
            fps=20,
            crf=crf,
            show_hud=show_hud,
            show_bev=show_hud,
            top_down=top_down,
        )

    telemetry = EpisodeTelemetryRecorder(target_speed_ms=general_config.TARGET_SPEED_MS)
    rewards = []
    cumulative_return = 0.0
    terminated_flag = False
    truncated_flag = False
    last_info = {}

    for t in range(max_steps):
        pre_obs = obs
        grid, scalars = wrapper.preprocess(pre_obs)
        grid_t, scalars_t = wrapper.to_tensor(grid, scalars)

        # Deterministic mean action for evaluation + Brain X-ray internals
        raw_action = agent.select_action(grid_t, scalars_t, evaluate=True)[0]
        internals = extract_sac_internals(agent, grid_t, scalars_t, raw_action, bc_anchor=bc_anchor)

        obs, raw_reward, terminated, truncated, info = env.step(raw_action)
        if isinstance(info, dict) and info.get("tick_failed_recovery"):
            print(f"[WARN] Episode {episode_idx} step {t + 1}: CARLA tick_failed_recovery — ending episode cleanly.")
            truncated_flag = True
            last_info = info
            break

        reward, reward_metrics = compile_reward(info, general_config, is_tensor=False)
        rewards.append(float(reward))
        cumulative_return += float(reward)
        last_info = info

        executed_action = info.get("executed_action", raw_action)
        spatial_flrb = raw_spatial_flrb(obs.get("presence"))

        ego_z = 0.0
        ego_yaw = None
        if env.ego_vehicle is not None:
            try:
                ego_tr = env.ego_vehicle.get_transform()
                ego_z = float(ego_tr.location.z)
                ego_yaw = float(ego_tr.rotation.yaw)
            except Exception:
                pass

        telemetry.record_step(
            step=t + 1,
            obs=obs,
            info=info,
            raw_action=raw_action,
            executed_action=executed_action,
            reward_total=reward,
            reward_metrics=reward_metrics,
            spatial_dists=spatial_flrb,
            internals=internals,
            ego_z=ego_z,
            ego_yaw_deg=ego_yaw,
        )

        # Build HUD payload for video recording and/or live `--watch` preview
        hud_data = None
        if recorder is not None or (live_window is not None and live_window.enabled):
            vx_w = float(info.get("velocity_x", 0.0))
            vy_w = float(info.get("velocity_y", 0.0))
            vz_w = float(info.get("velocity_z", 0.0))
            speed_ms = math.sqrt(vx_w * vx_w + vy_w * vy_w + vz_w * vz_w)
            raw_la = float(np.asarray(obs.get("lane_angle", [0.0])).reshape(-1)[0])
            lane_angle = ((raw_la + math.pi) % (2.0 * math.pi)) - math.pi
            status_banner = None
            if terminated and info.get("collision_forensics"):
                cf = info["collision_forensics"]
                status_banner = f"CRASH: {cf.get('verdict', 'unknown')} ({cf.get('other_type', '')})"
            hud_data = HudFrameData(
                episode_idx=episode_idx,
                step=t + 1,
                max_steps=max_steps,
                speed_ms=speed_ms,
                target_speed_ms=general_config.TARGET_SPEED_MS,
                raw_action=raw_action,
                executed_action=executed_action,
                reward_total=float(reward),
                cumulative_return=cumulative_return,
                reward_metrics=reward_metrics,
                lane_offset_m=float(np.asarray(obs.get("ego_in_lane_position_x", [0.0])).reshape(-1)[0]),
                lane_angle_rad=lane_angle,
                lead_gap_m=float(reward_metrics.get("lead_gap_m", 999.0)),
                spatial_dists=spatial_flrb,
                presence=obs.get("presence"),
                speed_x=obs.get("speed_x"),
                speed_y=obs.get("speed_y"),
                q1=internals.get("q1"),
                q2=internals.get("q2"),
                action_std=internals.get("action_std"),
                bc_action=internals.get("bc_action"),
                status_banner=status_banner,
            )

        if recorder is not None:
            composited = recorder.write_pending(hud_data=hud_data, timeout=2.0)
            if live_window is not None and composited is not None:
                live_window.show(composited)
        elif live_window is not None and hud_data is not None:
            live_window.show(render_standalone_dashboard(hud_data))

        # Update spectator camera in CARLA window
        if update_spectator_flag:
            update_spectator(env)

        if terminated or truncated:
            terminated_flag = terminated
            truncated_flag = truncated
            break

    # Clean up cameras and finalize H.264 encoder
    destroy_eval_cameras(cameras)
    if recorder is not None:
        recorder.release()

    if telemetry_path is not None:
        telemetry.save_npz(telemetry_path)

    return {
        "return": float(np.sum(rewards)),
        "mean_reward": float(np.mean(rewards)) if rewards else 0.0,
        "length": len(rewards),
        "end_reason": "terminated" if terminated_flag else ("truncated" if truncated_flag else "max_steps"),
        "collision": last_info.get("collision_forensics"),   # None unless the episode crashed
        "telemetry_summary": telemetry.summarize(terminated=terminated_flag),
    }


def main(argv=None, env_factory=None):
    parser = argparse.ArgumentParser(description="Evaluate SAC agent")
    parser.add_argument("--map", type=str, default=cfg.CARLA_MAP_PATH)
    parser.add_argument("--episodes", type=int, default=30, help="Number of evaluation episodes")
    parser.add_argument("--max-steps", type=int, default=cfg.CARLA_MAX_STEPS)
    parser.add_argument("--device", default=cfg.DEVICE)
    parser.add_argument("--exp_id", type=str, default=None, help="Specific experiment ID to evaluate")
    parser.add_argument("--model_path", type=str, default=None, help="Path to specific model checkpoint")
    parser.add_argument("--experiments_root", type=str, default=str(cfg.SAVE_DIR))
    parser.add_argument("--seed", type=int, default=cfg.GLOBAL_SEED)
    parser.add_argument("--record", action="store_true", default=cfg.RECORD_SAC_EVAL_VID,help="Record video of evaluation episodes")
    parser.add_argument("--no-record", action="store_true",
                        help="Disable video recording AND the camera sensor entirely, overriding "
                             "config RECORD_SAC_EVAL_VID. Use on machines where spawning an RGB "
                             "camera segfaults (e.g. remote sessions without a rendering context) "
                             "— metrics-only headless eval, same conditions training ran under.")
    parser.add_argument("--no-spectator", action="store_true", help="Don't update spectator camera")
    parser.add_argument("--watch", action="store_true", help="Render the CARLA window + live HUD dashboard so you can watch the agent")
    parser.add_argument("--top-down", action="store_true", help="Also spawn a top-down bird's-eye RGB camera inset (higher CARLA GPU load)")
    parser.add_argument("--no-hud", action="store_true", help="Record clean camera frames without 2D HUD / BEV PiP overlay")
    parser.add_argument("--no-diagnose", action="store_true", help="Skip auto-generating diagnostics/ pack at the end of eval")
    parser.add_argument("--video-res", type=str, default="960x540", help="Chase camera resolution WxH (default: 960x540)")
    parser.add_argument("--crf", type=int, default=25, help="H.264 CRF quality (lower=higher quality, default: 25)")
    parser.add_argument("--out-dir", type=str, default=None, help="Optional explicit output directory (keeps test/ad-hoc runs separate from experiments/)")
    parser.add_argument("--compare_with", type=str, default=None, help="Path to a second model checkpoint for paired comparison (Wilcoxon test).")
    parser.add_argument("--carla-host", type=str, default="localhost", help="CARLA RPC host (default: localhost)")
    parser.add_argument("--carla-port", type=int, default=2000, help="CARLA RPC port (default: 2000)")
    parser.add_argument("--carla-tm-port", type=int, default=8000, help="CARLA Traffic Manager port (default: 8000)")

    args = parser.parse_args(argv)
    seed_everything(args.seed)

    # --no-record beats the config default (argparse can't turn off a default=True store_true)
    if args.no_record:
        args.record = False
    video_res = parse_video_res(args.video_res, default=(960, 540))

    # Set device
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load model + config
    model_path, config_path, eval_dir = resolve_paths(args)
    print(f"Using model: {model_path}")
    print(f"Using config: {config_path}")

    # Resolve this experiment's parent BC checkpoint once so norm_stats and bc_anchor stay consistent
    bc_ckpt_path = resolve_bc_checkpoint_for_exp(config_path)

    # Load normalization stats
    norm_stats = load_norm_stats_from_bc_checkpoint(bc_ckpt_path)
    if not norm_stats:
        print("[WARN] No normalization stats found. Using empty stats.")

    # Create agent and load weights
    agent = SACAgent(device=device)
    agent.load(model_path)
    agent.actor.eval()  # Set to evaluation mode
    print("Model loaded successfully!")

    # Optional parent BC anchor for Brain X-ray (gracefully skipped if checkpoint missing)
    bc_anchor = BCAnchorEvaluator.try_load(bc_ckpt_path, device=device, bc_cfg=bc_config)

    # Create wrapper
    wrapper = CarlaObsWrapper(
        norm_stats=norm_stats, 
        device=device, 
        action_mode="continuous"
    )

    # Create evaluation directory
    if args.out_dir:
        current_eval_dir = Path(args.out_dir)
        current_eval_dir.mkdir(parents=True, exist_ok=True)
    else:
        run_stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        current_eval_dir = eval_dir / run_stamp
        current_eval_dir.mkdir(parents=True, exist_ok=True)
    (current_eval_dir / "telemetry").mkdir(exist_ok=True)
    if args.record:
        (current_eval_dir / "videos").mkdir(exist_ok=True)
    print(f"Saving eval logs to: {current_eval_dir}")

    # TensorBoard
    tb_dir = current_eval_dir / "tb"
    tb_dir.mkdir(exist_ok=True)
    tb_writer = SummaryWriter(str(tb_dir))

    # Create environment
    env_cls = CarlaEnv if env_factory is None else env_factory
    env = env_cls(
        map_path=args.map,
        walkers_count=cfg.CARLA_WALKERS,
        vehicles_count=cfg.CARLA_VEHICLES,
        max_steps=args.max_steps,
        init_speed=cfg.CARLA_INIT_SPEED,
        action_mode="continuous",
        random_ego_spawn=cfg.RANDOM_EGO_START_POS,
        random_vehicle_spawn=cfg.RANDOM_VEHICLE_START_POS,
        no_rendering=not (args.watch or args.record),  # watching/recording needs the server to render
        host=args.carla_host,
        port=args.carla_port,
        tm_port=args.carla_tm_port,
    )

    # ---- Generate deterministic episode seeds ----
    master_seed = args.seed
    rng = random.Random(master_seed)
    num_episodes = args.episodes
    episode_seeds = [rng.randint(0, 2**32 - 1) for _ in range(num_episodes)]

    all_returns = []
    all_lengths = []
    end_reasons = Counter()
    collision_verdicts = Counter()
    policy_collision_verdicts = Counter()
    spawn_artifacts = 0
    overall_t0 = time.time()
    live_window = LivePreviewWindow("SAC Eval HUD", enabled=args.watch)

    print(f"\n{'='*50}")
    print(f"Starting evaluation: {num_episodes} episodes")
    if args.record:
        print(f"Video recording: ENABLED ({video_res[0]}x{video_res[1]} H.264 crf={args.crf}, hud={not args.no_hud}, top_down={args.top_down})")
    print(f"{'='*50}\n")

    try:
        for ep in range(num_episodes):
            print(f"=== Episode {ep+1}/{num_episodes} ===")
            
            video_path = current_eval_dir / "videos" / f"episode_{ep+1:03d}.mp4" if args.record else None
            telemetry_path = current_eval_dir / "telemetry" / f"episode_{ep+1:03d}.npz"
            
            result = run_eval_episode(
                env=env,
                agent=agent,
                wrapper=wrapper,
                max_steps=args.max_steps,
                record_video=args.record,
                video_path=video_path,
                telemetry_path=telemetry_path,
                update_spectator_flag=not args.no_spectator,
                seed=episode_seeds[ep],
                episode_idx=ep + 1,
                video_res=video_res,
                crf=args.crf,
                show_hud=not args.no_hud,
                top_down=args.top_down,
                bc_anchor=bc_anchor,
                live_window=live_window,
            )

            # Save episode results (preserves all legacy top-level keys + adds telemetry_summary)
            episode_path = current_eval_dir / f"episode_{ep+1:03d}.json"
            with open(episode_path, "w") as f:
                json.dump({
                    "return": result["return"],
                    "mean_reward": result["mean_reward"],
                    "length": result["length"],
                    "end_reason": result["end_reason"],
                    "collision": result["collision"],
                    "seed": episode_seeds[ep],
                    "telemetry_summary": result["telemetry_summary"],
                }, f, indent=2)

            all_returns.append(result["return"])
            all_lengths.append(result["length"])
            end_reasons[result["end_reason"]] += 1
            if result["collision"]:
                verdict = result["collision"].get("verdict", "unknown")
                collision_verdicts[verdict] += 1
                if result["collision"].get("is_spawn_artifact"):
                    spawn_artifacts += 1
                else:
                    policy_collision_verdicts[verdict] += 1

            crash_note = f", crash={result['collision']['verdict']}" if result["collision"] else ""
            if result["collision"] and result["collision"].get("is_spawn_artifact"):
                crash_note += " [spawn_artifact]"
            print(
                f"Episode {ep+1}: return={result['return']:.2f}, "
                f"mean_reward={result['mean_reward']:.3f}, "
                f"length={result['length']}, "
                f"end={result['end_reason']}{crash_note}"
            )
            if args.record:
                print(f"  Video saved: {video_path}")

            # TensorBoard episode metrics
            tb_writer.add_scalar("eval/episode_return", result["return"], ep + 1)
            tb_writer.add_scalar("eval/episode_length", result["length"], ep + 1)

        total_time = time.time() - overall_t0

        # Summary statistics
        primary_returns = np.array(all_returns)
        primary_lengths = np.array(all_lengths)
        print(f"\n{'='*50}")
        print("EVALUATION SUMMARY")
        print(f"{'='*50}")
        print(f"Episodes: {num_episodes}")
        print(f"Avg return: {primary_returns.mean():.2f} ± {primary_returns.std():.2f}")
        print(f"Min return: {primary_returns.min():.2f}")
        print(f"Max return: {primary_returns.max():.2f}")
        print(f"Avg length: {primary_lengths.mean():.1f} ± {primary_lengths.std():.1f}")
        print(f"End reasons: {dict(end_reasons)}")
        print(f"Policy collision verdicts: {dict(policy_collision_verdicts)} (spawn artifacts: {spawn_artifacts})")
        print(f"Wall time: {total_time:.1f}s")
        print(f"Model: {model_path}")

        # Save summary
        summary = {
            "algorithm": "sac",
            "model_path": str(model_path),
            "git_commit": get_git_commit(Path(cfg.REPO_ROOT)),
            "episodes": num_episodes,
            "avg_return": float(primary_returns.mean()),
            "std_return": float(primary_returns.std()),
            "min_return": float(primary_returns.min()),
            "max_return": float(primary_returns.max()),
            "avg_length": float(primary_lengths.mean()),
            "std_length": float(primary_lengths.std()),
            "end_reasons": dict(end_reasons),
            "collision_verdicts": dict(collision_verdicts),
            "policy_collision_verdicts": dict(policy_collision_verdicts),
            "spawn_artifacts": int(spawn_artifacts),
            "wall_time_sec": total_time,
            "carla_vehicles": cfg.CARLA_VEHICLES,
            "carla_walkers": cfg.CARLA_WALKERS,
            "video_recorded": args.record,
            "top_down_recorded": bool(args.record and args.top_down),
            "hud_enabled": bool(args.record and not args.no_hud),
            "telemetry_recorded": True,
            "bc_anchor_enabled": bc_anchor is not None,
        }

        summary_path = current_eval_dir / "eval_summary.json"
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)

        # TensorBoard summary metrics
        tb_writer.add_scalar("eval/avg_return", primary_returns.mean(), 0)
        tb_writer.add_scalar("eval/std_return", primary_returns.std(), 0)
        tb_writer.add_scalar("eval/avg_length", primary_lengths.mean(), 0)
        
        tb_writer.flush()
        tb_writer.close()

        print(f"\nSaved summary to: {summary_path}")

        if not args.no_diagnose:
            try:
                from scripts.diagnose_eval import generate_diagnostics
                diag_dir = generate_diagnostics(current_eval_dir, map_path=args.map)
                print(f"[DIAG] Diagnostics generated -> {diag_dir}")
            except Exception as e:
                print(f"[DIAG WARN] Auto-diagnostics failed (eval data is intact): {e}")

        # ---------- Comparison Model (if requested) ----------
        if args.compare_with:
            print("\n" + "="*50)
            print("COMPARISON MODE")
            print(f"Loading comparison model from: {args.compare_with}")
            compare_model_path = Path(args.compare_with)
            if not compare_model_path.exists():
                print(f"[ERROR] Comparison model not found at {compare_model_path}")
            else:
                # Load second agent (no tensorboard logs, no videos, no per-episode saves)
                compare_agent = SACAgent(device=device)
                compare_agent.load(compare_model_path)
                compare_agent.actor.eval()

                # Resolve comparison model's own BC parent norm_stats so it does not silently
                # inherit the primary model's normalization wrapper.
                compare_config_path = (
                    compare_model_path.parents[1] / "config.json"
                    if len(compare_model_path.parents) > 1
                    else None
                )
                compare_bc_ckpt = resolve_bc_checkpoint_for_exp(compare_config_path)
                compare_norm_stats = load_norm_stats_from_bc_checkpoint(compare_bc_ckpt)
                if not compare_norm_stats:
                    print("[WARN] No normalization stats found for comparison model; falling back to primary norm_stats.")
                    compare_norm_stats = norm_stats
                compare_wrapper = CarlaObsWrapper(
                    norm_stats=compare_norm_stats,
                    device=device,
                    action_mode="continuous",
                )

                compare_returns = []
                compare_lengths = []

                t0_compare = time.time()
                for ep in range(num_episodes):
                    print(f"Comparison Episode {ep+1}/{num_episodes}")
                    # Run same episode seed, no video (unless you want, but we skip)
                    result_cmp = run_eval_episode(
                        env=env,
                        agent=compare_agent,
                        wrapper=compare_wrapper,
                        max_steps=args.max_steps,
                        record_video=False,           # no video for comparison
                        video_path=None,
                        update_spectator_flag=not args.no_spectator,
                        seed=episode_seeds[ep],
                    )
                    compare_returns.append(result_cmp["return"])
                    compare_lengths.append(result_cmp["length"])

                compare_time = time.time() - t0_compare
                compare_returns = np.array(compare_returns)
                compare_lengths = np.array(compare_lengths)

                # Wilcoxon signed-rank test on returns and lengths (guarded against all-zero diffs)
                stat_return, p_return = _safe_wilcoxon(primary_returns, compare_returns)
                stat_length, p_length = _safe_wilcoxon(primary_lengths, compare_lengths)

                print("\n--- Comparison Results ---")
                print(f"Primary model   : mean return={primary_returns.mean():.2f} ± {primary_returns.std():.2f}, mean length={primary_lengths.mean():.1f} ± {primary_lengths.std():.1f}")
                print(f"Comparison model: mean return={compare_returns.mean():.2f} ± {compare_returns.std():.2f}, mean length={compare_lengths.mean():.1f} ± {compare_lengths.std():.1f}")
                print(f"Mean difference (primary - comparison): return={primary_returns.mean()-compare_returns.mean():.2f}, length={primary_lengths.mean()-compare_lengths.mean():.1f}")
                print(f"Wilcoxon test on returns: statistic={stat_return:.2f}, p-value={p_return:.4f}")
                print(f"Wilcoxon test on lengths: statistic={stat_length:.2f}, p-value={p_length:.4f}")

                # Plot distributions side-by-side
                fig, axes = plt.subplots(1, 2, figsize=(12, 5))
                axes[0].hist(primary_returns, alpha=0.7, label="Primary", bins=max(10, num_episodes//3), color="steelblue")
                axes[0].hist(compare_returns, alpha=0.7, label="Comparison", bins=max(10, num_episodes//3), color="darkorange")
                axes[0].axvline(primary_returns.mean(), color="steelblue", linestyle="--", linewidth=1.5)
                axes[0].axvline(compare_returns.mean(), color="darkorange", linestyle="--", linewidth=1.5)
                axes[0].set_xlabel("Return")
                axes[0].set_ylabel("Frequency")
                axes[0].set_title(f"Returns distribution\n(Wilcoxon p={p_return:.3f})")
                axes[0].legend()

                axes[1].hist(primary_lengths, alpha=0.7, label="Primary", bins=max(10, num_episodes//3), color="steelblue")
                axes[1].hist(compare_lengths, alpha=0.7, label="Comparison", bins=max(10, num_episodes//3), color="darkorange")
                axes[1].axvline(primary_lengths.mean(), color="steelblue", linestyle="--", linewidth=1.5)
                axes[1].axvline(compare_lengths.mean(), color="darkorange", linestyle="--", linewidth=1.5)
                axes[1].set_xlabel("Length")
                axes[1].set_ylabel("Frequency")
                axes[1].set_title(f"Lengths distribution\n(Wilcoxon p={p_length:.3f})")
                axes[1].legend()

                plt.tight_layout()
                plot_path = current_eval_dir / "comparison_plot.png"
                plt.savefig(plot_path)
                plt.close()
                print(f"Comparison plot saved to: {plot_path}")

                # Also save a comparison JSON
                comparison_summary = {
                    "primary_model": str(model_path),
                    "comparison_model": str(compare_model_path),
                    "primary_return_mean": float(primary_returns.mean()),
                    "primary_return_std": float(primary_returns.std()),
                    "comparison_return_mean": float(compare_returns.mean()),
                    "comparison_return_std": float(compare_returns.std()),
                    "primary_length_mean": float(primary_lengths.mean()),
                    "primary_length_std": float(primary_lengths.std()),
                    "comparison_length_mean": float(compare_lengths.mean()),
                    "comparison_length_std": float(compare_lengths.std()),
                    "wilcoxon_return_pvalue": float(p_return),
                    "wilcoxon_length_pvalue": float(p_length),
                    "episodes": num_episodes,
                }
                comparison_json_path = current_eval_dir / "comparison_summary.json"
                with open(comparison_json_path, "w") as f:
                    json.dump(comparison_summary, f, indent=2)

    finally:
        live_window.close()
        try:
            tb_writer.flush()
            tb_writer.close()
        except Exception:
            pass
        try:
            env.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()