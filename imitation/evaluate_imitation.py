import time
from collections import Counter
from pathlib import Path
import argparse
import json
import math
import random
from types import SimpleNamespace
import numpy as np
import torch
from CarlaEnv.env import CarlaEnv
from agents.bc.imitation_policy import ImitationPolicy
from config import bc_config
from config import general_config 
import datetime
from torch.utils.tensorboard import SummaryWriter
import carla
from utils.obs_wrapper import CarlaObsWrapper, speed_map, turn_map
from utils.reward_compiler import compile_reward
from utils.seed_utils import seed_everything
from utils.hud_renderer import HudFrameData, LivePreviewWindow, render_standalone_dashboard
from utils.eval_recorder import (
    EpisodeTelemetryRecorder,
    create_eval_cameras,
    destroy_eval_cameras,
    get_git_commit,
    parse_video_res,
    raw_spatial_flrb,
)

ACTION_MODE = bc_config.ACTION_MODE
DEVICE = bc_config.DEVICE
DEBUG_PRINT_STEPS = bc_config.DEBUG_PRINT_STEPS


def update_spectator(env):
    world = env.world
    ego_vehicle = env.ego_vehicle
    if ego_vehicle is None:
        return

    spectator = world.get_spectator()
    tr = ego_vehicle.get_transform()
    forward = tr.get_forward_vector()

    cam_loc = tr.location - forward * 8.0 + carla.Location(z=3.0)
    cam_rot = carla.Rotation(pitch=-12.0, yaw=tr.rotation.yaw, roll=0.0)
    spectator.set_transform(carla.Transform(cam_loc, cam_rot))


debug_counter = 0

def predict_action(policy, obs, wrapper: CarlaObsWrapper):
    global debug_counter

    grid, scalars = wrapper.preprocess(obs)
    grid_t, scalars_t = wrapper.to_tensor(grid, scalars)

    with torch.no_grad():
        if ACTION_MODE == "discrete":
            logits_speed, logits_turn = policy(grid_t, scalars_t)
            speed = torch.argmax(logits_speed, dim=1).item()
            turn  = torch.argmax(logits_turn, dim=1).item()
            env_action = wrapper.map_action_for_env((speed, turn))

            if debug_counter < DEBUG_PRINT_STEPS:
                print(
                    f"lane_angle={obs['lane_angle'][0]:.3f}, "
                    f"lane_pos={obs['ego_in_lane_position_x'][0]:.3f}, "
                    f"vx={obs['ego_speed_x'][0]:.3f}, "
                    f"vy={obs['ego_speed_y'][0]:.3f}"
                )
            debug_counter += 1
            return env_action, (speed, turn), None

        else:
            pred = policy(grid_t, scalars_t)
            if isinstance(pred, tuple):
                raw_mean, log_std = pred
                squashed_mean = (
                    policy.squash_action(raw_mean)
                    if hasattr(policy, "squash_action")
                    else torch.tanh(raw_mean) * policy.action_scale + policy.action_bias
                )
                action = squashed_mean.cpu().numpy()[0]
                uncertainty = log_std.exp().cpu().numpy()[0]
            else:
                action = pred.cpu().numpy()[0]
                uncertainty = None

            if debug_counter < DEBUG_PRINT_STEPS:
                print(
                    f"[DEBUG] raw model output: "
                    f"throttle={action[0]:.3f}, brake={action[1]:.3f}, steer={action[2]:.3f}"
                )
                if uncertainty is not None:
                    print(f"σ_throttle={uncertainty[0]:.3f}, σ_brake={uncertainty[1]:.3f}, σ_steer={uncertainty[2]:.3f}")

            env_action = action

            if debug_counter < DEBUG_PRINT_STEPS:
                print(
                    f"[DEBUG] env action: "
                    f"throttle={env_action[0]:.3f}, brake={env_action[1]:.3f}, steer={env_action[2]:.3f}"
                )
                print(
                    f"lane_angle={obs['lane_angle'][0]:.3f}, "
                    f"lane_pos={obs['ego_in_lane_position_x'][0]:.3f}, "
                    f"vx={obs['ego_speed_x'][0]:.3f}, "
                    f"vy={obs['ego_speed_y'][0]:.3f}"
                )
                print("-" * 40)

            debug_counter += 1
            return env_action, None, uncertainty


def run_episode(
    env,
    policy,
    wrapper,
    max_steps=2000,
    render_log_every=200,
    video_path=None,
    telemetry_path=None,
    update_spectator_flag=True,
    seed=None,
    episode_idx=1,
    video_res=(960, 540),
    crf=25,
    show_hud=True,
    top_down=False,
    live_window=None,
):
    obs, _ = env.reset(seed=seed)
    wrapper.reset()

    cameras = []
    recorder = None
    if video_path is not None:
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
    action_counts = Counter()
    terminated_flag = False
    truncated_flag = False
    last_info = {}

    t0 = time.time()
    for t in range(max_steps):
        env_action, action_log, action_std = predict_action(policy, obs, wrapper)
        obs, _, terminated, truncated, info = env.step(env_action)
        if isinstance(info, dict) and info.get("tick_failed_recovery"):
            print(f"[WARN] Episode {episode_idx} step {t + 1}: CARLA tick_failed_recovery — ending episode cleanly.")
            truncated_flag = True
            last_info = info
            break

        reward, reward_metrics = compile_reward(info, general_config, is_tensor=False)
        rewards.append(float(reward))
        cumulative_return += float(reward)
        last_info = info

        if action_log is not None:
            action_counts[action_log] += 1

        executed_action = info.get("executed_action", env_action if ACTION_MODE == "continuous" else [0.0, 0.0, 0.0])
        raw_act_3 = env_action if ACTION_MODE == "continuous" else executed_action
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

        internals = {"action_std": action_std} if action_std is not None else {}
        telemetry.record_step(
            step=t + 1,
            obs=obs,
            info=info,
            raw_action=raw_act_3,
            executed_action=executed_action,
            reward_total=reward,
            reward_metrics=reward_metrics,
            spatial_dists=spatial_flrb,
            internals=internals,
            ego_z=ego_z,
            ego_yaw_deg=ego_yaw,
        )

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
                raw_action=raw_act_3,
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
                action_std=action_std,
                status_banner=status_banner,
            )

        if recorder is not None:
            composited = recorder.write_pending(hud_data=hud_data, timeout=2.0)
            if live_window is not None and composited is not None:
                live_window.show(composited)
        elif live_window is not None and hud_data is not None:
            live_window.show(render_standalone_dashboard(hud_data))

        if update_spectator_flag:
            update_spectator(env)

        if (t + 1) % render_log_every == 0:
            elapsed = time.time() - t0
            fps = (t + 1) / elapsed if elapsed > 0 else 0.0
            print(f"[t={t+1}] mean_reward(last {render_log_every})={np.mean(rewards[-render_log_every:]):.2f} fps={fps:.1f}")

        if terminated or truncated:
            terminated_flag = terminated
            truncated_flag = truncated
            break

    ep_len = len(rewards)

    destroy_eval_cameras(cameras)
    if recorder is not None:
        recorder.release()

    if telemetry_path is not None:
        telemetry.save_npz(telemetry_path)

    return {
        "return": float(np.sum(rewards)),
        "mean_reward": float(np.mean(rewards)) if len(rewards) > 0 else 0.0,
        "length": ep_len,
        "end_reason": "terminated" if terminated_flag else ("truncated" if truncated_flag else "max_steps"),
        "collision": last_info.get("collision_forensics"),
        "telemetry_summary": telemetry.summarize(terminated=terminated_flag),
        "action_counts": action_counts,
    }


def get_latest_experiment(root):
    folders = [f for f in Path(root).iterdir() if f.is_dir()]
    if not folders:
        raise FileNotFoundError("No experiment folders found.")
    return sorted(folders)[-1]

def get_best_or_last_checkpoint(model_dir):
    best = model_dir / "best_model.pt"
    if best.exists():
        return best
    ckpts = list(model_dir.glob("checkpoint_epoch_*.pt"))
    if not ckpts:
        raise FileNotFoundError(f"No checkpoints in {model_dir}")
    ckpts_sorted = sorted(ckpts, key=lambda p: int(p.stem.split("_")[-1]))
    return ckpts_sorted[-1]

def resolve_paths(args):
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
    model_path = get_best_or_last_checkpoint(exp_dir / "models")
    config_path = exp_dir / "config.json"
    eval_dir = exp_dir / "eval"
    if not getattr(args, "out_dir", None):
        eval_dir.mkdir(exist_ok=True)
    return model_path, config_path, eval_dir

def build_wrapper_cfg_from_exp_config(exp_cfg):
    """Build a CarlaObsWrapper config namespace from a BC experiment's config.json."""
    pipe = exp_cfg.get("dataset_meta", {}).get("pipeline_config", {})
    return SimpleNamespace(
        ACTION_MODE=exp_cfg.get("mode", bc_config.ACTION_MODE),
        USE_ONE_HOT_GRID=bool(exp_cfg.get("use_one_hot_grid", bc_config.USE_ONE_HOT_GRID)),
        WINDOW_SIZE=int(pipe.get("window_size", bc_config.WINDOW_SIZE)),
        SCALING_METHOD=exp_cfg.get("scaling", bc_config.SCALING_METHOD),
        USE_SPATIAL_FEATURES=bool(pipe.get("use_spatial_features", bc_config.USE_SPATIAL_FEATURES)),
        MAX_SPEED=bc_config.MAX_SPEED,
        SIMPLIFY_ACTIONS=bool(pipe.get("simplify_actions", bc_config.SIMPLIFY_ACTIONS)),
    )


def load_policy_from_checkpoint(model_path, config_path):
    ckpt = torch.load(model_path, map_location=DEVICE, weights_only=False)
    cfg = {}
    if config_path and Path(config_path).exists():
        with open(config_path, "r") as f:
            cfg = json.load(f)

    mode = ckpt.get("mode", cfg.get("mode", bc_config.ACTION_MODE))
    is_gaussian = bool(ckpt.get("is_gaussian", cfg.get("is_gaussian", bc_config.IS_GAUSSIAN)))
    scalar_dim = ckpt["scalar_dim"]
    grid_channels = ckpt["grid_channels"]
    min_std = float(cfg.get("min_std", bc_config.MIN_STD))
    max_std = float(cfg.get("max_std", bc_config.MAX_STD))
    kwargs = {
        "grid_channels": grid_channels,
        "scalar_dim": scalar_dim,
        "cnn_channels": cfg.get("cnn_channels", bc_config.CNN_CHANNELS),
        "kernel_sizes": cfg.get("kernel_sizes", bc_config.KERNEL_SIZES),
        "head_n_mlp_layers": cfg.get("head_n_mlp_layers", bc_config.HEAD_N_MLP_LAYERS),
        "head_mlp_hidden_size": cfg.get("head_mlp_hidden_size", bc_config.HEAD_MLP_HIDDEN_SIZE),
        "scalar_n_mlp_layers": cfg.get("scalar_n_mlp_layers", bc_config.SCALAR_N_MLP_LAYERS),
        "scalar_mlp_hidden_size": cfg.get("scalar_mlp_hidden_size", bc_config.SCALAR_MLP_HIDDEN_SIZE),
        "latent_dim": cfg.get("latent_dim", bc_config.LATENT_DIM),
        "decoupled": bool(cfg.get("decoupled", bc_config.IS_DECOUPLED)),
    }

    if mode == "discrete":
        n_speed = ckpt["n_speed"]
        n_turn = ckpt["n_turn"]
        policy = ImitationPolicy(
            mode="discrete",
            n_speed=n_speed,
            n_turn=n_turn,
            **kwargs
        ).to(DEVICE)
    else:
        policy = ImitationPolicy(
            mode="continuous",
            is_gaussian=is_gaussian,
            log_std_min=math.log(min_std),
            log_std_max=math.log(max_std),
            **kwargs
        ).to(DEVICE)

    wrapper_cfg = build_wrapper_cfg_from_exp_config(cfg)
    expected_channels = wrapper_cfg.WINDOW_SIZE * (5 if wrapper_cfg.USE_ONE_HOT_GRID else 3)
    assert expected_channels == grid_channels, \
        f"Grid channel mismatch! model={grid_channels}, expected={expected_channels}"

    policy.load_state_dict(ckpt["model_state_dict"])
    policy.eval()

    print("\nLoaded model:")
    print("  mode:", mode)
    print("  is_gaussian:", is_gaussian)
    print("  grid_channels:", grid_channels)
    print("  scalar_dim:", scalar_dim)
    if mode == "discrete":
        print("  n_speed:", n_speed)
        print("  n_turn:", n_turn)
    return policy, cfg


def main(argv=None, env_factory=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--map", type=str, default=bc_config.CARLA_MAP_PATH)
    parser.add_argument("--episodes", type=int, default=bc_config.EVAL_NUM_EPISODES)
    parser.add_argument("--max-steps", type=int, default=bc_config.EVAL_MAX_STEPS)
    parser.add_argument("--mode", choices=["discrete", "continuous"], default=bc_config.ACTION_MODE)
    parser.add_argument("--device", default=bc_config.DEVICE)
    parser.add_argument("--exp_id", type=str, default=None)
    parser.add_argument("--model_path", type=str, default=None)
    parser.add_argument("--experiments_root", type=str, default=bc_config.BC_EXPERIMENT_FOLDER)
    parser.add_argument("--seed", type=int, default=bc_config.GLOBAL_SEED)
    parser.add_argument("--record", action="store_true", default=bc_config.RECORD_BC_EVAL_VID, help="Record H.264 HUD video of evaluation episodes")
    parser.add_argument("--no-record", action="store_true", help="Disable video recording even if RECORD_BC_EVAL_VID is True")
    parser.add_argument("--no-spectator", action="store_true", help="Don't update spectator camera")
    parser.add_argument("--watch", action="store_true",
                        help="Render the sim + live HUD dashboard so you can WATCH (no_rendering=False). Default is headless.")
    parser.add_argument("--top-down", action="store_true", help="Also spawn a top-down bird's-eye RGB camera inset (higher CARLA GPU load)")
    parser.add_argument("--no-hud", action="store_true", help="Record clean camera frames without 2D HUD / BEV PiP overlay")
    parser.add_argument("--no-diagnose", action="store_true", help="Skip auto-generating diagnostics/ pack at the end of eval")
    parser.add_argument("--video-res", type=str, default="960x540", help="Chase camera resolution WxH (default: 960x540)")
    parser.add_argument("--crf", type=int, default=25, help="H.264 CRF quality (default: 25)")
    parser.add_argument("--out-dir", type=str, default=None, help="Optional explicit output directory (keeps test/ad-hoc runs separate from experiments/)")

    args = parser.parse_args(argv)
    seed_everything(args.seed)
    if args.no_record:
        args.record = False
    video_res = parse_video_res(args.video_res, default=(960, 540))

    global ACTION_MODE, DEVICE
    ACTION_MODE = args.mode
    DEVICE = args.device

    # Load model + config.json
    model_path, config_path, eval_dir = resolve_paths(args)
    print("Using model:", model_path)
    print("Using config:", config_path)

    policy, cfg = load_policy_from_checkpoint(model_path, config_path)
    ACTION_MODE = policy.mode
    wrapper_cfg = build_wrapper_cfg_from_exp_config(cfg)
    norm_stats = cfg.get("dataset_meta", {}).get("normalization_stats", {})
    if not norm_stats:
        print("\n[WARN] No normalization stats found in config.json! Evaluation might fail or behave poorly.\n")

    wrapper = CarlaObsWrapper(norm_stats=norm_stats, device=DEVICE, action_mode=ACTION_MODE, cfg=wrapper_cfg)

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
    print("Saving eval logs to:", current_eval_dir)

    tb_dir = current_eval_dir / "tb"
    tb_dir.mkdir(exist_ok=True)
    tb_writer = SummaryWriter(str(tb_dir))

    env_cls = CarlaEnv if env_factory is None else env_factory
    env = env_cls(
        map_path=args.map,
        walkers_count=bc_config.CARLA_WALKERS,
        vehicles_count=bc_config.CARLA_VEHICLES,
        max_steps=args.max_steps,
        init_speed=bc_config.CARLA_INIT_SPEED,
        action_mode=ACTION_MODE,
        random_ego_spawn=bc_config.RANDOM_EGO_START_POS,
        random_vehicle_spawn=bc_config.RANDOM_VEHICLE_START_POS,
        no_rendering=not (args.watch or args.record),
    )
    print("Action mode:", ACTION_MODE)
    print("Device:", DEVICE)

    rng = random.Random(args.seed)
    num_episodes = args.episodes
    episode_seeds = [rng.randint(0, 2**32 - 1) for _ in range(num_episodes)]

    all_returns = []
    all_lengths = []
    end_reasons = Counter()
    collision_verdicts = Counter()
    policy_collision_verdicts = Counter()
    spawn_artifacts = 0
    global_action_counts = Counter()
    overall_t0 = time.time()
    live_window = LivePreviewWindow("BC Eval HUD", enabled=args.watch)

    try:
        for ep in range(num_episodes):
            print(f"\n=== Episode {ep+1}/{num_episodes} ===")
            video_path = current_eval_dir / "videos" / f"episode_{ep+1:03d}.mp4" if args.record else None
            telemetry_path = current_eval_dir / "telemetry" / f"episode_{ep+1:03d}.npz"

            result = run_episode(
                env,
                policy,
                wrapper=wrapper,
                max_steps=args.max_steps,
                video_path=video_path,
                telemetry_path=telemetry_path,
                update_spectator_flag=not args.no_spectator,
                seed=episode_seeds[ep],
                episode_idx=ep + 1,
                video_res=video_res,
                crf=args.crf,
                show_hud=not args.no_hud,
                top_down=args.top_down,
                live_window=live_window,
            )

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
                    "action_counts": { f"{k[0]}_{k[1]}": v for k, v in result["action_counts"].items() }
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
            global_action_counts.update(result["action_counts"])

            crash_note = f", crash={result['collision']['verdict']}" if result["collision"] else ""
            if result["collision"] and result["collision"].get("is_spawn_artifact"):
                crash_note += " [spawn_artifact]"
            print(
                f"Episode {ep+1}: return={result['return']:.2f}, "
                f"mean_reward={result['mean_reward']:.3f}, "
                f"length={result['length']}, "
                f"end={result['end_reason']}{crash_note}"
            )
            # TensorBoard episode metrics
            tb_writer.add_scalar("eval/episode_return", result["return"], ep + 1)
            tb_writer.add_scalar("eval/episode_length", result["length"], ep + 1)

        total_time = time.time() - overall_t0

        print("\n===== Summary =====")
        print(f"Episodes: {num_episodes}")
        print(f"Avg return: {np.mean(all_returns):.2f} ± {np.std(all_returns):.2f}")
        print(f"Avg length: {np.mean(all_lengths):.1f} ± {np.std(all_lengths):.1f}")
        print(f"End reasons: {dict(end_reasons)}")
        print(f"Policy collision verdicts: {dict(policy_collision_verdicts)} (spawn artifacts: {spawn_artifacts})")
        print(f"Wall time: {total_time:.1f}s")

        if ACTION_MODE == "discrete":
            print("\nTop 10 actions overall:")
            for (speed, turn), v in global_action_counts.most_common(10):
                speed_name = speed_map.get(speed, f"speed_{speed}")
                turn_name = turn_map.get(turn, f"turn_{turn}")
                print(f"{speed_name} | {turn_name} : {v}")

        summary = {
            "algorithm": "bc",
            "model_path": str(model_path),
            "git_commit": get_git_commit(Path(bc_config.REPO_ROOT)),
            "episodes": num_episodes,
            "avg_return": float(np.mean(all_returns)),
            "std_return": float(np.std(all_returns)),
            "min_return": float(np.min(all_returns)),
            "max_return": float(np.max(all_returns)),
            "avg_length": float(np.mean(all_lengths)),
            "std_length": float(np.std(all_lengths)),
            "end_reasons": dict(end_reasons),
            "collision_verdicts": dict(collision_verdicts),
            "policy_collision_verdicts": dict(policy_collision_verdicts),
            "spawn_artifacts": int(spawn_artifacts),
            "wall_time_sec": total_time,
            "action_mode": ACTION_MODE,
            "smooth_steering": bc_config.SMOOTH_STEERING,
            "carla_vehicles": bc_config.CARLA_VEHICLES,
            "number of cars": bc_config.CARLA_VEHICLES,
            "video_recorded": args.record,
            "top_down_recorded": bool(args.record and args.top_down),
            "hud_enabled": bool(args.record and not args.no_hud),
            "telemetry_recorded": True,
        }

        if ACTION_MODE == "discrete":
            summary["global_action_counts"] = {str(k): v for k, v in global_action_counts.items()}

        summary_path = current_eval_dir / "eval_summary.json"
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)

        tb_writer.add_scalar("eval/avg_return", np.mean(all_returns), 0)
        tb_writer.add_scalar("eval/avg_length", np.mean(all_lengths), 0)
        tb_writer.add_scalar("eval/carla_vehicles", bc_config.CARLA_VEHICLES, 0)
        tb_writer.add_scalar("eval/smooth_steering", float(bc_config.SMOOTH_STEERING), 0)
        tb_writer.flush()
        tb_writer.close()

        print("Saved summary to:", summary_path)

        if not args.no_diagnose:
            try:
                from scripts.diagnose_eval import generate_diagnostics
                diag_dir = generate_diagnostics(current_eval_dir, map_path=args.map)
                print(f"[DIAG] Diagnostics generated -> {diag_dir}")
            except Exception as e:
                print(f"[DIAG WARN] Auto-diagnostics failed (eval data is intact): {e}")

    finally:
        live_window.close()
        try:
            env.close()
        except Exception:
            pass

if __name__ == "__main__":
    main()