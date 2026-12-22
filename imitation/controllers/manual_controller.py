import time
from pathlib import Path
import keyboard
import numpy as np
import carla
from config import bc_config

class ManualController:
    """
    Manual driving controller with optional demo recording.
    Keys:
      - Speed:   Up = speed_up, Down = speed_down, Space = stop, R = reverse, else = constant
      - Turning: Left = left, Right = right, else = go_straight (auto-center)
      - Quit:    Q
      - Reset:   U (after episode ends)
    """
    def __init__(self, env,
                 demo_dir=bc_config.MANUAL_RECORD_DIR,
                 sleep_seconds=bc_config.MANUAL_SLEEP_SECONDS,
                 print_every=bc_config.MANUAL_PRINT_EVERY,
                 debug_grids=bc_config.MANUAL_DEBUG_GRIDS,
                 key_pressed_fn=None):

        self.env = env
        self.demo_dir = Path(demo_dir)
        self.demo_dir.mkdir(exist_ok=True)
        self.sleep_seconds = sleep_seconds
        self.print_every = print_every
        self.debug_grids = debug_grids
        self._is_pressed = key_pressed_fn if key_pressed_fn is not None else keyboard.is_pressed

    def _npify_obs(self, obs: dict):
        out = {}
        for k, v in obs.items():
            if isinstance(v, np.ndarray):
                arr = v
            else:
                try:
                    import torch
                    if isinstance(v, torch.Tensor):
                        arr = v.detach().cpu().numpy()
                    else:
                        arr = np.asarray(v)
                except Exception:
                    arr = np.asarray(v)

            if arr.dtype.kind in ("f", "c"):
                arr = arr.astype(np.float32, copy=False)
            elif arr.dtype.kind in ("i", "u"):
                arr = arr.astype(np.int64, copy=False)

            out[k] = arr
        return out
    
    
    
    def _draw_lane(self):
        world = self.env.world
        ego = self.env.ego_vehicle
        waypoint = world.get_map().get_waypoint(ego.get_location())

        prev = waypoint.transform.location

        for i in range(30):
            waypoint = waypoint.next(2.0)[0]
            cur = waypoint.transform.location

            world.debug.draw_line(
                prev,
                cur,
                thickness=0.1,
                color=carla.Color(0,255,0),
                life_time=0.1
            )

            prev = cur

    def _update_spectator(self):
        world = self.env.world
        ego_vehicle = self.env.ego_vehicle

        spectator = world.get_spectator()
        tr = ego_vehicle.get_transform()
        forward = tr.get_forward_vector()

        cam_loc = tr.location - forward * 8.0 + carla.Location(z=3.0)
        cam_rot = carla.Rotation(pitch=-12.0, yaw=tr.rotation.yaw, roll=0.0)
        spectator.set_transform(carla.Transform(cam_loc, cam_rot))
        
        self._draw_lane()

    def _get_action_from_keyboard(self):
        # speed mapping
        if self._is_pressed('up'):
            speed_action = 0  # Accelerate
        elif self._is_pressed('down'):
            speed_action = 1  # Brake
        elif self._is_pressed('space'):
            speed_action = 2  # stop
        elif self._is_pressed('r'):
            speed_action = 3  # reverse
        else :
            speed_action = 4 # constant
            
        if self._is_pressed('left'):
            turn_action = 1   # Steer left
        elif self._is_pressed('right'):
            turn_action = 0   # Steer right
        elif self._is_pressed('f'):
            turn_action = 3  # Go straight
        elif self._is_pressed('t'):
            turn_action = 2 # Do not turn
        else :
            turn_action = 3

        return np.array([speed_action, turn_action], dtype=np.int64)

    def _save_episode(self, ep_idx: int, steps, base_name: str):
        if len(steps) == 0:
            return

        obs_keys = steps[0]["obs"].keys()
        data = {}

        for k in obs_keys:
            data[f"obs_{k}"] = np.stack([s["obs"][k] for s in steps], axis=0)

        data["actions"] = np.stack([s["action"] for s in steps], axis=0).astype(np.int64)
        data["rewards"] = np.array([s["reward"] for s in steps], dtype=np.float32)
        data["terminated"] = np.array([s["terminated"] for s in steps], dtype=np.bool_)
        data["truncated"] = np.array([s["truncated"] for s in steps], dtype=np.bool_)
        data["dones"] = np.array([s["done"] for s in steps], dtype=np.bool_)
        data["t"] = np.array([s["t"] for s in steps], dtype=np.int32)
        scalar_info_keys = []
        seen_info_keys = set()
        for s in steps:
            info_dict = s.get("info")
            if not isinstance(info_dict, dict):
                continue
            for k, v in info_dict.items():
                if k not in seen_info_keys and isinstance(v, (int, float, bool, np.number, np.bool_)):
                    seen_info_keys.add(k)
                    scalar_info_keys.append(k)
        for k in scalar_info_keys:
            vals = []
            for s in steps:
                info_dict = s.get("info")
                v = info_dict.get(k, np.nan) if isinstance(info_dict, dict) else np.nan
                vals.append(float(v) if isinstance(v, (int, float, bool, np.number, np.bool_)) else np.nan)
            data[f"info_{k}"] = np.array(vals, dtype=np.float32)
        ts = time.strftime("%Y%m%d_%H%M%S")
        out_path = self.demo_dir / f"{base_name}_{ts}_ep{ep_idx:04d}.npz"
        np.savez_compressed(out_path, **data)
        print(f"[saved] {out_path}  (T={len(steps)})")

    def _debug_obs(self, obs, prefix=""):
        print(prefix, "keys:", list(obs.keys()))
        for k, v in obs.items():
            arr = np.asarray(v)
            try:
                print(f"{k:24s} shape={arr.shape} dtype={arr.dtype} min={arr.min():.3f} max={arr.max():.3f} mean={arr.mean():.3f}")
            except Exception:
                print(f"{k:24s} shape={arr.shape} dtype={arr.dtype}")

    def _print_grid(self, p):
        p = np.asarray(p)
        for r in range(p.shape[0]):
            row = " ".join(f"{p[r, c]:.0f}" for c in range(p.shape[1]))
            print(row)

    def run(self, record=bc_config.MANUAL_RECORD, base_name=bc_config.MANUAL_BASE_NAME):
        print("Manual control mode activated.")
        print("Keys: Up/Down/Space/R for speed | Left/Right for steer | Q quit | U reset after episode")

        if record:
            print(f"Recording ON -> saving to: {self.demo_dir.resolve()} (base_name={base_name})")
        else:
            print("Recording OFF")

        obs, _ = self.env.reset()
        self._update_spectator()

        ep_idx = 0
        t = 0
        steps = []
        done = False

        while True:
            if self._is_pressed("q"):
                print("Quit pressed.")
                if record and len(steps) > 0:
                    self._save_episode(ep_idx, steps, base_name)
                break

            action = self._get_action_from_keyboard()

            if not done:
                next_obs, reward, terminated, truncated, info = self.env.step(action.tolist() , "discrete")
                done = bool(terminated or truncated)
                self._update_spectator()

                if record:
                    obs_copy = self._npify_obs(obs)
                    # Record the post-step applied control (matching AutopilotController) so
                    # continuous BC targets at frame t align with obs[t] without 1-step lag.
                    ego = getattr(self.env, "ego_vehicle", None)
                    if ego is not None:
                        control = ego.get_control()
                        obs_copy["throttle"] = np.array([control.throttle], dtype=np.float32)
                        obs_copy["brake"] = np.array([control.brake], dtype=np.float32)
                        obs_copy["steering_angle"] = np.array([control.steer], dtype=np.float32)
                        obs_copy["reverse"] = np.array([float(control.reverse)], dtype=np.float32)
                    elif isinstance(next_obs, dict):
                        for ctrl_k in ("throttle", "brake", "steering_angle", "reverse"):
                            if ctrl_k in next_obs:
                                obs_copy[ctrl_k] = np.asarray(next_obs[ctrl_k], dtype=np.float32)

                    steps.append({
                        "obs": obs_copy,
                        "action": action,
                        "reward": float(reward),
                        "terminated": bool(terminated),
                        "truncated": bool(truncated),
                        "done": bool(done),
                        "t": int(t),
                        "info": info
                    })

                obs = next_obs
                t += 1

                if self.print_every and (t % self.print_every == 0):
                    self._debug_obs(obs, prefix=f"[t={t}]")
                    if self.debug_grids and "presence" in obs:
                        self._print_grid(obs["presence"])

            if done:
                if record:
                    self._save_episode(ep_idx, steps, base_name)
                    ep_idx += 1

                print("Episode ended. Press 'u' to reset or 'q' to quit.")
                while True:
                    if self._is_pressed("q"):
                        print("Exiting.")
                        return
                    if self._is_pressed("u"):
                        obs, _ = self.env.reset()
                        self._update_spectator()
                        done = False
                        t = 0
                        steps = []
                        print("Reset.")
                        break
                    time.sleep(0.1)
            time.sleep(self.sleep_seconds)




