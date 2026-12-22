"""
Shared crash-proof evaluation recording and brain-telemetry utilities for SAC and BC.

Provides:
- FFmpegVideoRecorder: thread-safe queue sink piping BGR frames directly into
  imageio_ffmpeg's libx264 encoder (bypasses OpenCV VideoWriter segfaults and shrinks
  episode videos ~5-10x), with HUD + BEV PiP + optional top-down RGB camera compositing.
- create_eval_cameras / destroy_eval_cameras: spawns synced chase (+ optional top-down)
  CARLA RGB sensors attached to the ego vehicle.
- EpisodeTelemetryRecorder: logs per-step kinematics, raw vs executed actions, full 12-key
  reward breakdown, 25x11 BEV presence grid, and neural-network internals (SAC Twin-Q,
  action std, BC anchor action) to compressed `telemetry/episode_XXX.npz`, plus produces a
  compact JSON summary for `episode_XXX.json`.
- BCAnchorEvaluator & extract_sac_internals: non-invasive brain X-ray helpers.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import math
import queue
import subprocess
import cv2
import numpy as np
import torch

from utils.hud_renderer import HudFrameData, render_hud_frame
from utils.obs_wrapper import compute_spatial_distances


def raw_spatial_flrb(presence) -> Optional[np.ndarray]:
    """Return raw spatial distances [front, left, right, back] in BEV cells (2m each)."""
    if presence is None:
        return None
    p = np.asarray(presence)
    if p.ndim == 1 and p.size == 275:
        p = p.reshape(25, 11)
    elif p.ndim == 3:
        p = np.squeeze(p)
    if p.shape != (25, 11):
        return None
    p_fixed = p.copy()
    p_fixed[p_fixed == 9] = 3
    d_fb_lr = compute_spatial_distances(p_fixed)  # [front, back, left, right]
    return np.array([d_fb_lr[0], d_fb_lr[2], d_fb_lr[3], d_fb_lr[1]], dtype=np.float32)


REWARD_METRIC_KEYS = (
    "reward_progress",
    "reward_centering",
    "reward_heading",
    "penalty_steer",
    "penalty_throttle",
    "penalty_pedals",
    "penalty_rolling",
    "penalty_lane",
    "penalty_stall",
    "penalty_proximity",
    "terminal_crash",
)


def parse_video_res(res_str: str, default: Tuple[int, int] = (960, 540)) -> Tuple[int, int]:
    """Parse 'WxH' string into even (width, height) tuple suitable for H.264 yuv420p."""
    try:
        w_s, h_s = res_str.lower().split("x")
        w, h = max(320, int(w_s)), max(180, int(h_s))
        w -= w % 2
        h -= h % 2
        return w, h
    except Exception:
        return default


def get_git_commit(repo_root: Path) -> Optional[str]:
    """Return short git HEAD hash if available, else None."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(repo_root),
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        ).strip()
        return out or None
    except Exception:
        return None


def _carla_image_to_bgr(image) -> np.ndarray:
    """Convert a carla.Image (BGRA uint8 buffer) to contiguous BGR numpy array."""
    arr = np.frombuffer(image.raw_data, dtype=np.uint8)
    arr = arr.reshape((image.height, image.width, 4))
    return np.ascontiguousarray(arr[:, :, :3])


class FFmpegVideoRecorder:
    """
    Crash-proof, thread-safe H.264 video sink for CARLA camera recording.

    Pipes BGR frames directly into imageio_ffmpeg's bundled `ffmpeg` (`libx264`),
    avoiding OpenCV's native VideoWriter DLL segfaults and producing compact MP4s.
    Supports optional HUD + BEV PiP compositing and an optional synchronized top-down
    RGB camera inset on the main thread.
    """

    def __init__(
        self,
        save_path: Path,
        fps: int = 20,
        crf: int = 25,
        preset: str = "fast",
        show_hud: bool = True,
        show_bev: bool = True,
        has_top_down: bool = False,
    ):
        self.save_path = Path(save_path).with_suffix(".mp4")
        self.fps = int(fps)
        self.crf = int(crf)
        self.preset = preset
        self.show_hud = show_hud
        self.show_bev = show_bev
        self.has_top_down = has_top_down

        self._proc: Optional[subprocess.Popen] = None
        self._frames_dir: Optional[Path] = None
        self._size: Optional[Tuple[int, int]] = None
        self.frame_idx = 0
        self.closed = False
        self.final_path: Optional[Path] = None

        self.queue: "queue.Queue[Any]" = queue.Queue()
        self.top_down_queue: "queue.Queue[Any]" = queue.Queue()

    def callback(self, image) -> None:
        """CARLA chase-camera sensor callback (background thread). Non-blocking enqueue."""
        if not self.closed:
            self.queue.put(image)

    def top_down_callback(self, image) -> None:
        """Optional CARLA top-down camera callback (background thread). Non-blocking enqueue."""
        if not self.closed:
            self.top_down_queue.put(image)

    def _start_ffmpeg(self, w: int, h: int) -> bool:
        try:
            import imageio_ffmpeg
            ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception as e:
            print(f"[VIDEO WARN] imageio_ffmpeg unavailable ({e}); falling back to JPG frames.")
            return False

        self.save_path.parent.mkdir(parents=True, exist_ok=True)
        # Ensure even dims for yuv420p
        ew, eh = w - (w % 2), h - (h % 2)
        self._size = (ew, eh)
        cmd = [
            ffmpeg_exe,
            "-y",
            "-hide_banner",
            "-loglevel", "error",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-pix_fmt", "bgr24",
            "-s", f"{ew}x{eh}",
            "-r", str(self.fps),
            "-i", "-",
            "-c:v", "libx264",
            "-preset", self.preset,
            "-crf", str(self.crf),
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            str(self.save_path),
        ]
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            self.final_path = self.save_path
            print(f"[VIDEO] Recording {ew}x{eh}@{self.fps} H.264 (crf={self.crf}) -> {self.save_path.name}")
            return True
        except Exception as e:
            print(f"[VIDEO WARN] Failed to launch ffmpeg ({e}); falling back to JPG frames.")
            self._proc = None
            return False

    def _fallback_to_frames(self) -> None:
        self._frames_dir = self.save_path.parent / (self.save_path.stem + "_frames")
        self._frames_dir.mkdir(parents=True, exist_ok=True)
        self.final_path = self._frames_dir
        print(f"[VIDEO] Dumping JPG frames -> {self._frames_dir}")

    def write_bgr_frame(
        self,
        frame_bgr: np.ndarray,
        hud_data: Optional[HudFrameData] = None,
    ) -> np.ndarray:
        """Composite optional HUD/BEV/top-down onto `frame_bgr`, write it, and return the composited frame."""
        if self.closed:
            return frame_bgr

        composited = frame_bgr
        if hud_data is not None and (self.show_hud or self.show_bev or hud_data.top_down_bgr is not None):
            composited = render_hud_frame(
                frame_bgr,
                hud_data,
                show_hud=self.show_hud,
                show_bev=self.show_bev,
            )

        h, w = composited.shape[:2]
        if self._proc is None and self._frames_dir is None:
            if not self._start_ffmpeg(w, h):
                self._fallback_to_frames()

        if self._proc is not None and self._size is not None:
            ew, eh = self._size
            out = composited[:eh, :ew] if (w != ew or h != eh) else composited
            out = np.ascontiguousarray(out, dtype=np.uint8)
            try:
                assert self._proc.stdin is not None
                self._proc.stdin.write(out.tobytes())
                self.frame_idx += 1
                return out
            except Exception as e:
                print(f"[VIDEO WARN] ffmpeg pipe write failed ({e}); switching to JPG fallback.")
                self._close_ffmpeg_proc()
                self._fallback_to_frames()

        if self._frames_dir is not None:
            try:
                cv2.imwrite(str(self._frames_dir / f"frame_{self.frame_idx:06d}.jpg"), composited)
                self.frame_idx += 1
            except Exception as e:
                print(f"[VIDEO WARN] JPG frame write failed ({e}); disabling recorder.")
                self.closed = True

        return composited

    def write_pending(
        self,
        hud_data: Optional[HudFrameData] = None,
        timeout: float = 2.0,
    ) -> Optional[np.ndarray]:
        """Pull one synchronized frame (+ optional top-down frame) on the main thread and encode it."""
        if self.closed:
            return None
        try:
            image = self.queue.get(timeout=timeout)
        except queue.Empty:
            print(f"[VIDEO WARN] Timeout waiting for chase-camera frame at step {self.frame_idx}")
            return None

        frame_bgr = _carla_image_to_bgr(image)

        if self.has_top_down:
            try:
                td_img = self.top_down_queue.get(timeout=timeout)
                td_bgr = _carla_image_to_bgr(td_img)
                if hud_data is None:
                    hud_data = HudFrameData(top_down_bgr=td_bgr)
                else:
                    hud_data.top_down_bgr = td_bgr
            except queue.Empty:
                pass

        return self.write_bgr_frame(frame_bgr, hud_data=hud_data)

    def drain(self) -> None:
        """Flush any queued camera frames without blocking."""
        while not self.queue.empty():
            try:
                image = self.queue.get_nowait()
                frame_bgr = _carla_image_to_bgr(image)
                td_bgr = None
                if self.has_top_down and not self.top_down_queue.empty():
                    try:
                        td_bgr = _carla_image_to_bgr(self.top_down_queue.get_nowait())
                    except queue.Empty:
                        pass
                hud = HudFrameData(top_down_bgr=td_bgr) if td_bgr is not None else None
                self.write_bgr_frame(frame_bgr, hud_data=hud)
            except queue.Empty:
                break

    def _close_ffmpeg_proc(self) -> None:
        if self._proc is None:
            return
        try:
            if self._proc.stdin is not None:
                self._proc.stdin.flush()
                self._proc.stdin.close()
        except Exception:
            pass
        try:
            self._proc.wait(timeout=20)
        except Exception:
            try:
                self._proc.kill()
            except Exception:
                pass
        self._proc = None

    def release(self) -> None:
        """Drain remaining frames and finalize the H.264 MP4 cleanly."""
        if self.closed:
            return
        self.drain()
        self.closed = True
        if self._proc is not None:
            self._close_ffmpeg_proc()
            if self.final_path and self.final_path.exists():
                sz_mb = self.final_path.stat().st_size / (1024 * 1024)
                print(f"[VIDEO] Saved {self.frame_idx} frames -> {self.final_path.name} ({sz_mb:.2f} MB)")
        elif self._frames_dir is not None:
            print(f"[VIDEO] Dumped {self.frame_idx} JPG frames -> {self._frames_dir}")


def create_eval_cameras(
    env,
    save_path: Path,
    width: int = 960,
    height: int = 540,
    fps: int = 20,
    crf: int = 25,
    show_hud: bool = True,
    show_bev: bool = True,
    top_down: bool = False,
    top_down_size: int = 240,
):
    """
    Spawn a third-person chase camera (plus an optional top-down bird's-eye RGB camera
    when `top_down=True`) attached to `env.ego_vehicle`, wired to an FFmpegVideoRecorder.
    Returns (cameras_list, recorder).
    """
    import carla

    world = env.world
    ego_vehicle = env.ego_vehicle
    bp_lib = world.get_blueprint_library()

    recorder = FFmpegVideoRecorder(
        save_path=save_path,
        fps=fps,
        crf=crf,
        show_hud=show_hud,
        show_bev=show_bev,
        has_top_down=top_down,
    )

    cameras = []

    chase_bp = bp_lib.find("sensor.camera.rgb")
    chase_bp.set_attribute("image_size_x", str(width))
    chase_bp.set_attribute("image_size_y", str(height))
    chase_bp.set_attribute("fov", "90")
    chase_bp.set_attribute("enable_postprocess_effects", "False")  # prevents Unreal bloom glare from 3D debug boxes
    chase_tf = carla.Transform(carla.Location(x=-6.0, z=3.0), carla.Rotation(pitch=-15.0))
    chase_cam = world.spawn_actor(chase_bp, chase_tf, attach_to=ego_vehicle)
    chase_cam.listen(recorder.callback)
    cameras.append(chase_cam)

    if top_down:
        td_bp = bp_lib.find("sensor.camera.rgb")
        td_bp.set_attribute("image_size_x", str(top_down_size))
        td_bp.set_attribute("image_size_y", str(top_down_size))
        td_bp.set_attribute("fov", "90")
        td_bp.set_attribute("enable_postprocess_effects", "False")
        td_tf = carla.Transform(carla.Location(z=22.0), carla.Rotation(pitch=-90.0))
        td_cam = world.spawn_actor(td_bp, td_tf, attach_to=ego_vehicle)
        td_cam.listen(recorder.top_down_callback)
        cameras.append(td_cam)

    return cameras, recorder


def destroy_eval_cameras(cameras) -> None:
    """Safely stop and destroy any spawned CARLA camera sensors."""
    if not cameras:
        return
    for cam in cameras:
        if cam is None:
            continue
        try:
            if cam.is_listening:
                cam.stop()
        except Exception:
            pass
        try:
            cam.destroy()
        except Exception:
            pass


def _to_action3(action) -> np.ndarray:
    if action is None:
        return np.array([np.nan, np.nan, np.nan], dtype=np.float32)
    arr = np.asarray(action, dtype=np.float32).reshape(-1)
    if arr.size >= 3:
        return arr[:3].copy()
    out = np.full(3, np.nan, dtype=np.float32)
    out[: arr.size] = arr
    return out


class EpisodeTelemetryRecorder:
    """
    Collects per-step evaluation telemetry (kinematics, actions, 12-key reward breakdown,
    full 25x11 BEV presence grid, and SAC/BC brain X-ray internals) and saves it to a
    compact compressed `.npz` alongside a structured episode summary dict.
    """

    def __init__(self, target_speed_ms: float = 6.0):
        self.target_speed_ms = float(target_speed_ms)
        self.steps: List[int] = []
        self.x: List[float] = []
        self.y: List[float] = []
        self.z: List[float] = []
        self.yaw_deg: List[float] = []
        self.speed_ms: List[float] = []
        self.vx_local: List[float] = []
        self.vy_local: List[float] = []
        self.lane_offset_m: List[float] = []
        self.lane_angle_rad: List[float] = []
        self.lead_gap_m: List[float] = []
        self.spatial_dists: List[np.ndarray] = []
        self.raw_actions: List[np.ndarray] = []
        self.executed_actions: List[np.ndarray] = []
        self.reward_total: List[float] = []
        self.reward_terms: Dict[str, List[float]] = {k: [] for k in REWARD_METRIC_KEYS}
        self.presence_grids: List[np.ndarray] = []
        self.q1: List[float] = []
        self.q2: List[float] = []
        self.action_std: List[np.ndarray] = []
        self.bc_actions: List[np.ndarray] = []
        self.bc_l2_diff: List[float] = []

    def record_step(
        self,
        step: int,
        obs: Dict[str, Any],
        info: Dict[str, Any],
        raw_action: Sequence[float],
        executed_action: Optional[Sequence[float]],
        reward_total: float,
        reward_metrics: Optional[Dict[str, float]],
        spatial_dists: Optional[Sequence[float]] = None,
        internals: Optional[Dict[str, Any]] = None,
        ego_z: float = 0.0,
        ego_yaw_deg: Optional[float] = None,
    ) -> None:
        m = reward_metrics or {}
        intr = internals or {}

        vx_w = float(info.get("velocity_x", 0.0))
        vy_w = float(info.get("velocity_y", 0.0))
        vz_w = float(info.get("velocity_z", 0.0))
        spd = math.sqrt(vx_w * vx_w + vy_w * vy_w + vz_w * vz_w)

        if ego_yaw_deg is None:
            cfx = float(info.get("car_forward_x", 1.0))
            cfy = float(info.get("car_forward_y", 0.0))
            ego_yaw_deg = math.degrees(math.atan2(cfy, cfx))

        self.steps.append(int(step))
        self.x.append(float(info.get("vehicle_loc_x", np.nan)))
        self.y.append(float(info.get("vehicle_loc_y", np.nan)))
        self.z.append(float(ego_z))
        self.yaw_deg.append(float(ego_yaw_deg))
        self.speed_ms.append(float(spd))
        self.vx_local.append(float(np.asarray(obs.get("ego_speed_x", [0.0])).reshape(-1)[0]))
        self.vy_local.append(float(np.asarray(obs.get("ego_speed_y", [0.0])).reshape(-1)[0]))
        self.lane_offset_m.append(float(np.asarray(obs.get("ego_in_lane_position_x", [0.0])).reshape(-1)[0]))
        raw_la = float(np.asarray(obs.get("lane_angle", [0.0])).reshape(-1)[0])
        self.lane_angle_rad.append(float(((raw_la + math.pi) % (2.0 * math.pi)) - math.pi))
        self.lead_gap_m.append(float(m.get("lead_gap_m", info.get("lead_gap_m", 999.0))))

        if spatial_dists is not None and len(spatial_dists) >= 4:
            self.spatial_dists.append(np.asarray(spatial_dists[:4], dtype=np.float32))
        else:
            self.spatial_dists.append(np.array([np.nan, np.nan, np.nan, np.nan], dtype=np.float32))

        raw_a = _to_action3(raw_action)
        exec_a = _to_action3(executed_action if executed_action is not None else info.get("executed_action", raw_action))
        self.raw_actions.append(raw_a)
        self.executed_actions.append(exec_a)

        self.reward_total.append(float(reward_total))
        for k in REWARD_METRIC_KEYS:
            self.reward_terms[k].append(float(m.get(k, 0.0)))

        p = obs.get("presence")
        if p is not None:
            p_arr = np.asarray(p)
            if p_arr.ndim == 1 and p_arr.size == 275:
                p_arr = p_arr.reshape(25, 11)
            elif p_arr.ndim == 3:
                p_arr = np.squeeze(p_arr)
            p_u8 = np.clip(np.rint(p_arr), 0, 255).astype(np.uint8)
            if p_u8.shape != (25, 11):
                p_u8 = np.zeros((25, 11), dtype=np.uint8)
        else:
            p_u8 = np.zeros((25, 11), dtype=np.uint8)
        self.presence_grids.append(p_u8)

        q1_val = intr.get("q1")
        q2_val = intr.get("q2")
        self.q1.append(float(q1_val) if q1_val is not None else np.nan)
        self.q2.append(float(q2_val) if q2_val is not None else np.nan)
        self.action_std.append(_to_action3(intr.get("action_std")))

        bc_a = _to_action3(intr.get("bc_action"))
        self.bc_actions.append(bc_a)
        if np.all(np.isfinite(bc_a)) and np.all(np.isfinite(raw_a)):
            self.bc_l2_diff.append(float(np.linalg.norm(raw_a - bc_a)))
        else:
            self.bc_l2_diff.append(np.nan)

    def save_npz(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        q1_arr = np.asarray(self.q1, dtype=np.float32)
        q2_arr = np.asarray(self.q2, dtype=np.float32)
        q_diff = np.abs(q1_arr - q2_arr).astype(np.float32)

        arrays = {
            "step": np.asarray(self.steps, dtype=np.int32),
            "x": np.asarray(self.x, dtype=np.float32),
            "y": np.asarray(self.y, dtype=np.float32),
            "z": np.asarray(self.z, dtype=np.float32),
            "yaw_deg": np.asarray(self.yaw_deg, dtype=np.float32),
            "speed_ms": np.asarray(self.speed_ms, dtype=np.float32),
            "vx_local": np.asarray(self.vx_local, dtype=np.float32),
            "vy_local": np.asarray(self.vy_local, dtype=np.float32),
            "lane_offset_m": np.asarray(self.lane_offset_m, dtype=np.float32),
            "lane_angle_rad": np.asarray(self.lane_angle_rad, dtype=np.float32),
            "lead_gap_m": np.asarray(self.lead_gap_m, dtype=np.float32),
            "spatial_dists": np.asarray(self.spatial_dists, dtype=np.float32) if self.spatial_dists else np.zeros((0, 4), dtype=np.float32),
            "raw_action": np.asarray(self.raw_actions, dtype=np.float32) if self.raw_actions else np.zeros((0, 3), dtype=np.float32),
            "executed_action": np.asarray(self.executed_actions, dtype=np.float32) if self.executed_actions else np.zeros((0, 3), dtype=np.float32),
            "reward_total": np.asarray(self.reward_total, dtype=np.float32),
            "presence": np.asarray(self.presence_grids, dtype=np.uint8) if self.presence_grids else np.zeros((0, 25, 11), dtype=np.uint8),
            "q1": q1_arr,
            "q2": q2_arr,
            "q_diff": q_diff,
            "action_std": np.asarray(self.action_std, dtype=np.float32) if self.action_std else np.zeros((0, 3), dtype=np.float32),
            "bc_action": np.asarray(self.bc_actions, dtype=np.float32) if self.bc_actions else np.zeros((0, 3), dtype=np.float32),
            "bc_l2_diff": np.asarray(self.bc_l2_diff, dtype=np.float32),
        }
        for k in REWARD_METRIC_KEYS:
            arrays[k] = np.asarray(self.reward_terms[k], dtype=np.float32)

        np.savez_compressed(str(path), **arrays)
        return path

    def summarize(self, terminated: bool = False) -> Dict[str, Any]:
        """Compute compact, JSON-serializable episode diagnostics summary."""
        n = len(self.steps)
        if n == 0:
            return {}

        spd = np.asarray(self.speed_ms, dtype=np.float32)
        lat = np.asarray(self.lane_offset_m, dtype=np.float32)
        gap = np.asarray(self.lead_gap_m, dtype=np.float32)
        exec_a = np.asarray(self.executed_actions, dtype=np.float32)
        q1_arr = np.asarray(self.q1, dtype=np.float32)
        q2_arr = np.asarray(self.q2, dtype=np.float32)
        bc_diff = np.asarray(self.bc_l2_diff, dtype=np.float32)

        stall_arr = np.asarray(self.reward_terms["penalty_stall"], dtype=np.float32)
        lane_arr = np.asarray(self.reward_terms["penalty_lane"], dtype=np.float32)
        ovlp_arr = np.asarray(self.reward_terms["penalty_pedals"], dtype=np.float32)

        steer_seq = exec_a[:, 2]
        steer_delta_mean = float(np.mean(np.abs(np.diff(steer_seq)))) if n > 1 else 0.0

        summary: Dict[str, Any] = {
            "speed_mean_ms": round(float(np.mean(spd)), 2),
            "speed_max_ms": round(float(np.max(spd)), 2),
            "overspeed_frac": round(float(np.mean(spd > self.target_speed_ms * 1.35)), 3),
            "stall_frac": round(float(np.mean(stall_arr < -1e-4)), 3),
            "lane_invasion_count": int(np.sum(lane_arr < -1e-4)),
            "pedal_overlap_frac": round(float(np.mean(ovlp_arr < -1e-4)), 3),
            "mean_abs_lane_offset_m": round(float(np.mean(np.abs(lat))), 3),
            "steer_delta_mean": round(steer_delta_mean, 4),
            "close_prox_steps": int(np.sum(gap < 10.0)),
            "reward_totals": {
                k: round(float(np.sum(self.reward_terms[k])), 2) for k in REWARD_METRIC_KEYS
            },
        }

        valid_q = np.isfinite(q1_arr) & np.isfinite(q2_arr)
        if np.any(valid_q):
            min_q = np.minimum(q1_arr[valid_q], q2_arr[valid_q])
            dq = np.abs(q1_arr[valid_q] - q2_arr[valid_q])
            summary["q_mean"] = round(float(np.mean(min_q)), 2)
            summary["q_min"] = round(float(np.min(min_q)), 2)
            summary["q_diff_mean"] = round(float(np.mean(dq)), 2)

        valid_bc = np.isfinite(bc_diff)
        if np.any(valid_bc):
            summary["bc_diff_mean"] = round(float(np.mean(bc_diff[valid_bc])), 3)
            summary["bc_diff_max"] = round(float(np.max(bc_diff[valid_bc])), 3)

        if terminated:
            w = min(n, 40)  # final 2.0s at 20 Hz
            w_spd = spd[-w:]
            w_exec = exec_a[-w:]
            w_lat = lat[-w:]
            w_steer = w_exec[:, 2]
            sign_changes = int(np.sum(np.diff(np.sign(w_steer)) != 0)) if w > 1 else 0
            pre: Dict[str, Any] = {
                "window_steps": int(w),
                "mean_speed_ms": round(float(np.mean(w_spd)), 2),
                "max_speed_ms": round(float(np.max(w_spd)), 2),
                "mean_throttle": round(float(np.mean(w_exec[:, 0])), 3),
                "mean_brake": round(float(np.mean(w_exec[:, 1])), 3),
                "brake_attempted": bool(np.any(w_exec[:, 1] > 0.15)),
                "mean_abs_steer": round(float(np.mean(np.abs(w_steer))), 3),
                "steer_reversals": sign_changes,
                "mean_abs_lane_offset_m": round(float(np.mean(np.abs(w_lat))), 3),
                "max_abs_lane_offset_m": round(float(np.max(np.abs(w_lat))), 3),
            }
            w_valid_q = valid_q[-w:]
            if np.any(w_valid_q):
                w_min_q = np.minimum(q1_arr[-w:][w_valid_q], q2_arr[-w:][w_valid_q])
                w_dq = np.abs(q1_arr[-w:][w_valid_q] - q2_arr[-w:][w_valid_q])
                pre["mean_q"] = round(float(np.mean(w_min_q)), 2)
                pre["min_q"] = round(float(np.min(w_min_q)), 2)
                pre["mean_q_diff"] = round(float(np.mean(w_dq)), 2)
            w_valid_bc = valid_bc[-w:]
            if np.any(w_valid_bc):
                pre["mean_bc_diff"] = round(float(np.mean(bc_diff[-w:][w_valid_bc])), 3)
            summary["pre_crash_2s"] = pre

        return summary


class BCAnchorEvaluator:
    """
    Optional frozen parent BC policy evaluator for SAC Brain X-ray.
    Gracefully disables itself if the BC checkpoint is absent or incompatible.
    """

    def __init__(self, policy, device):
        self.policy = policy
        self.device = device

    @classmethod
    def try_load(cls, bc_checkpoint_path: Optional[Path], device, bc_cfg=None) -> Optional["BCAnchorEvaluator"]:
        if not bc_checkpoint_path:
            return None
        p = Path(bc_checkpoint_path)
        if not p.exists():
            print(f"[INFO] BC anchor checkpoint not found at {p}; skipping SAC-vs-BC diff.")
            return None
        try:
            from agents.bc.imitation_policy import ImitationPolicy
            from config import bc_config as default_bc_cfg
            cfg = bc_cfg or default_bc_cfg
            ckpt = torch.load(p, map_location=device, weights_only=False)
            if not isinstance(ckpt, dict) or "model_state_dict" not in ckpt:
                print(f"[INFO] BC anchor checkpoint format unsupported at {p}; skipping.")
                return None
            if ckpt.get("mode", "continuous") != "continuous":
                print(f"[INFO] BC anchor is not continuous mode; skipping.")
                return None
            is_gaussian = bool(ckpt.get("is_gaussian", False))
            policy = ImitationPolicy(
                mode="continuous",
                is_gaussian=is_gaussian,
                grid_channels=ckpt["grid_channels"],
                scalar_dim=ckpt["scalar_dim"],
                cnn_channels=cfg.CNN_CHANNELS,
                kernel_sizes=cfg.KERNEL_SIZES,
                head_n_mlp_layers=cfg.HEAD_N_MLP_LAYERS,
                head_mlp_hidden_size=cfg.HEAD_MLP_HIDDEN_SIZE,
                scalar_n_mlp_layers=cfg.SCALAR_N_MLP_LAYERS,
                scalar_mlp_hidden_size=cfg.SCALAR_MLP_HIDDEN_SIZE,
                latent_dim=cfg.LATENT_DIM,
                decoupled=cfg.IS_DECOUPLED,
            ).to(device)
            policy.load_state_dict(ckpt["model_state_dict"])
            policy.eval()
            for param in policy.parameters():
                param.requires_grad = False
            print(f"[INFO] Loaded BC anchor for Brain X-ray: {p}")
            return cls(policy, device)
        except Exception as e:
            print(f"[INFO] Could not load BC anchor ({e}); skipping SAC-vs-BC diff.")
            return None

    def predict(self, grid_t: torch.Tensor, scalars_t: torch.Tensor) -> Optional[np.ndarray]:
        try:
            with torch.no_grad():
                pred = self.policy(grid_t, scalars_t)
                if isinstance(pred, tuple):
                    raw_mean = pred[0]
                    pred = (
                        self.policy.squash_action(raw_mean)
                        if hasattr(self.policy, "squash_action")
                        else torch.tanh(raw_mean) * self.policy.action_scale + self.policy.action_bias
                    )
                return pred.detach().cpu().numpy()[0].astype(np.float32)
        except Exception:
            return None


def extract_sac_internals(
    agent,
    grid_t: torch.Tensor,
    scalars_t: torch.Tensor,
    action_np: Sequence[float],
    bc_anchor: Optional[BCAnchorEvaluator] = None,
) -> Dict[str, Any]:
    """
    Compute SAC Twin-Q values (q1, q2), policy action std, and optional BC-anchor action
    in a single no-grad pass. Safe against missing critic/bc attributes.
    """
    out: Dict[str, Any] = {}
    try:
        agent.actor.eval()
        if hasattr(agent, "critic"):
            agent.critic.eval()
        with torch.no_grad():
            _, log_std = agent.actor.forward(grid_t, scalars_t)
            out["action_std"] = log_std.exp().detach().cpu().numpy()[0].astype(np.float32)
            if hasattr(agent, "critic"):
                act_t = torch.as_tensor(action_np, dtype=torch.float32, device=grid_t.device).view(1, -1)
                q1, q2 = agent.critic(grid_t, scalars_t, act_t)
                out["q1"] = float(q1.view(-1)[0].item())
                out["q2"] = float(q2.view(-1)[0].item())
    except Exception:
        pass

    if bc_anchor is not None:
        bc_act = bc_anchor.predict(grid_t, scalars_t)
        if bc_act is not None:
            out["bc_action"] = bc_act

    return out
