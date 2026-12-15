"""
Agent-Friendly Post-Evaluation Diagnostic Pack Generator.

Runs automatically at the end of `evaluate_sac.py` and `evaluate_imitation.py` (unless
`--no-diagnose` is passed), or standalone on any evaluation folder — including older
runs that pre-date `.npz` telemetry (such as the Nov 5th SAC evaluation).

Generates `<eval_dir>/diagnostics/`:
  - report.md           Concise AI-agent entry brief (strong points, failure clusters, hotspots, table)
  - manifest.json       Machine-readable mirror of report.md
  - map_heatmap.png     Offline OpenDRIVE road map + trajectories + color-coded crash pins & hotspots
  - cards/*.jpg         X-Ray Crash Cards (4x2 countdown storyboard + synchronized 10s telemetry strip)
  - crash_reel.mp4      Compact H.264 stitched reel of policy crash windows grouped by cluster
  - baseline_reel.mp4   Compact H.264 3x-timelapse reel of top survivors + lowest-return survivor

Usage:
  python scripts/diagnose_eval.py                          # latest eval under experiments/rl/sac
  python scripts/diagnose_eval.py <eval_dir_or_exp_dir>
  python scripts/diagnose_eval.py <eval_dir> --no-reels --include-spawns
"""

import argparse
from collections import Counter, defaultdict
import datetime
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict, List, Optional, Tuple
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MAP_PATH = REPO_ROOT / "CarlaEnv" / "LoadOpenDrive2" / "map1.xodr"

CLUSTER_ORDER = [
    "high_speed_static",
    "low_speed_static",
    "vehicle_front",
    "side_contact",
    "off_map_fall",
    "npc_rear_end",
    "other_crash",
    "spawn_artifact",
]

CLUSTER_LABELS = {
    "high_speed_static": "High-Speed Static Crash",
    "low_speed_static": "Low-Speed Static Crash",
    "vehicle_front": "Front Vehicle Collision",
    "side_contact": "Side Contact Collision",
    "off_map_fall": "Off-Map Fall",
    "npc_rear_end": "NPC Rear-End (Blameless)",
    "other_crash": "Other Crash",
    "spawn_artifact": "Spawn Artifact",
    "survived": "Survived (Truncated)",
}

CLUSTER_HEX = {
    "high_speed_static": "#EF4444",
    "low_speed_static": "#FB7185",
    "vehicle_front": "#F59E0B",
    "side_contact": "#EAB308",
    "off_map_fall": "#A855F7",
    "npc_rear_end": "#38BDF8",
    "other_crash": "#EC4899",
    "spawn_artifact": "#9CA3AF",
}


# =============================================================================
# Path & Data Loading Helpers
# =============================================================================

def resolve_eval_dir(path_arg: Optional[str]) -> Path:
    if path_arg:
        p = Path(path_arg)
        if not p.is_absolute() and not p.exists():
            cand = REPO_ROOT / p
            if cand.exists():
                p = cand
        if not p.exists():
            raise FileNotFoundError(f"Evaluation directory not found: {path_arg}")
        # If user passed an experiment dir containing eval/, pick the latest eval subfolder
        if (p / "eval").is_dir() and not list(p.glob("episode_*.json")):
            subs = sorted([d for d in (p / "eval").iterdir() if d.is_dir()])
            if not subs:
                raise FileNotFoundError(f"No eval runs found under {p / 'eval'}")
            return subs[-1]
        return p

    # Default: latest eval folder under experiments/rl/sac
    sac_root = REPO_ROOT / "experiments" / "rl" / "sac"
    candidates = []
    if sac_root.exists():
        for exp in sac_root.iterdir():
            ev_root = exp / "eval"
            if ev_root.is_dir():
                for ev in ev_root.iterdir():
                    if ev.is_dir() and (list(ev.glob("episode_*.json")) or (ev / "eval_summary.json").exists()):
                        candidates.append(ev)
    if not candidates:
        raise FileNotFoundError(f"No evaluation folders found under {sac_root}")
    return max(candidates, key=lambda d: d.stat().st_mtime)


def _load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _find_episode_video(eval_dir: Path, ep_num: int) -> Optional[Path]:
    for cand in (
        eval_dir / "videos" / f"episode_{ep_num:03d}.mp4",
        eval_dir / f"episode_{ep_num:03d}.mp4",
        eval_dir / "videos" / f"episode_{ep_num:03d}.avi",
    ):
        if cand.exists():
            return cand
    return None


def _probe_video(path: Optional[Path]) -> Dict[str, Any]:
    if path is None or not path.exists():
        return {"exists": False, "frames": 0, "fps": 20.0, "width": 0, "height": 0, "size_mb": 0.0}
    cap = cv2.VideoCapture(str(path))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.isOpened() else 0
    fps = float(cap.get(cv2.CAP_PROP_FPS)) if cap.isOpened() else 20.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) if cap.isOpened() else 0
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) if cap.isOpened() else 0
    cap.release()
    if fps <= 0.1 or not math.isfinite(fps):
        fps = 20.0
    return {
        "exists": True,
        "frames": n_frames,
        "fps": fps,
        "width": w,
        "height": h,
        "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
    }


def _load_telemetry_npz(path: Path) -> Optional[Dict[str, np.ndarray]]:
    if not path.exists():
        return None
    try:
        with np.load(str(path)) as data:
            return {k: data[k].copy() for k in data.files}
    except Exception:
        return None


def _resolve_map_path(map_path_arg: Optional[str], exp_cfg: Dict[str, Any]) -> Optional[Path]:
    candidates = []
    if map_path_arg:
        candidates.append(Path(map_path_arg))
    if exp_cfg.get("CARLA_MAP_PATH"):
        candidates.append(Path(exp_cfg["CARLA_MAP_PATH"]))
    candidates.append(DEFAULT_MAP_PATH)
    for c in candidates:
        if c.exists():
            return c
    return None


# =============================================================================
# Offline OpenDRIVE Parser (line + paramPoly3 + arc)
# =============================================================================

def parse_xodr_roads(xodr_path: Optional[Path]) -> List[Dict[str, Any]]:
    """
    Parse OpenDRIVE road centerlines and total road width offline without CARLA.
    Converts OpenDRIVE right-handed coordinates to CARLA left-handed coordinates via y -> -y.
    """
    if xodr_path is None or not xodr_path.exists():
        return []
    try:
        tree = ET.parse(str(xodr_path))
        root = tree.getroot()
    except Exception:
        return []

    roads = []
    for road in root.findall("road"):
        pv = road.find("planView")
        if pv is None:
            continue
        # Compute approximate left/right driving lane widths
        left_w, right_w = 0.0, 0.0
        lanes = road.find("lanes")
        if lanes is not None:
            ls = lanes.find("laneSection")
            if ls is not None:
                for side_tag, acc in (("left", "l"), ("right", "r")):
                    side = ls.find(side_tag)
                    if side is None:
                        continue
                    w_sum = 0.0
                    for lane in side.findall("lane"):
                        if lane.attrib.get("type") in ("driving", "shoulder", "biking", "parking"):
                            w_el = lane.find("width")
                            if w_el is not None:
                                w_sum += abs(float(w_el.attrib.get("a", 0.0)))
                    if acc == "l":
                        left_w = w_sum
                    else:
                        right_w = w_sum

        xs, ys = [], []
        for g in pv.findall("geometry"):
            x0 = float(g.attrib["x"])
            y0 = float(g.attrib["y"])
            hdg = float(g.attrib["hdg"])
            length = float(g.attrib["length"])
            children = list(g)
            if not children:
                continue
            ch = children[0]
            n_pts = max(4, min(40, int(length / 2.0) + 2))
            if ch.tag == "line":
                for k in range(n_pts):
                    s = length * k / (n_pts - 1)
                    xs.append(x0 + s * math.cos(hdg))
                    ys.append(-(y0 + s * math.sin(hdg)))
            elif ch.tag == "paramPoly3":
                aU = float(ch.attrib.get("aU", 0.0))
                bU = float(ch.attrib.get("bU", 0.0))
                cU = float(ch.attrib.get("cU", 0.0))
                dU = float(ch.attrib.get("dU", 0.0))
                aV = float(ch.attrib.get("aV", 0.0))
                bV = float(ch.attrib.get("bV", 0.0))
                cV = float(ch.attrib.get("cV", 0.0))
                dV = float(ch.attrib.get("dV", 0.0))
                pmax = 1.0 if ch.attrib.get("pRange", "normalized") == "normalized" else length
                ch_c, ch_s = math.cos(hdg), math.sin(hdg)
                for k in range(n_pts):
                    p = pmax * k / (n_pts - 1)
                    u = aU + bU * p + cU * p * p + dU * p * p * p
                    v = aV + bV * p + cV * p * p + dV * p * p * p
                    xs.append(x0 + u * ch_c - v * ch_s)
                    ys.append(-(y0 + u * ch_s + v * ch_c))
            elif ch.tag == "arc":
                curv = float(ch.attrib.get("curvature", 0.0))
                if abs(curv) < 1e-7:
                    for k in range(n_pts):
                        s = length * k / (n_pts - 1)
                        xs.append(x0 + s * math.cos(hdg))
                        ys.append(-(y0 + s * math.sin(hdg)))
                else:
                    r_rad = 1.0 / curv
                    cx = x0 - r_rad * math.sin(hdg)
                    cy = y0 + r_rad * math.cos(hdg)
                    for k in range(n_pts):
                        s = length * k / (n_pts - 1)
                        ang = hdg + s * curv
                        xs.append(cx + r_rad * math.sin(ang))
                        ys.append(-(cy - r_rad * math.cos(ang)))

        if len(xs) >= 2:
            roads.append({
                "id": road.attrib.get("id", ""),
                "junction": road.attrib.get("junction", "-1"),
                "x": np.asarray(xs, dtype=np.float32),
                "y": np.asarray(ys, dtype=np.float32),
                "left_w": left_w,
                "right_w": right_w,
            })
    return roads


# =============================================================================
# Episode Analysis & Failure Clustering
# =============================================================================

def _classify_episode(ep: Dict[str, Any], target_speed_ms: float) -> Tuple[str, bool]:
    end_reason = ep.get("end_reason", "unknown")
    if end_reason == "truncated":
        return "survived", False

    col = ep.get("collision") or {}
    length = int(ep.get("length", 0))
    verdict = col.get("verdict", "unknown")
    other = col.get("other_type", "unknown")
    spd = col.get("ego_speed_ms")

    if "is_spawn_artifact" in col:
        is_spawn = bool(col["is_spawn_artifact"])
    else:
        spd_val = float(spd) if spd is not None else 0.0
        is_spawn = (length <= 3) or (length <= 15 and spd_val < 1.5)

    if is_spawn:
        return "spawn_artifact", True
    if other == "off_map_fall":
        return "off_map_fall", False
    if verdict == "at_fault_static":
        if spd is not None and float(spd) >= target_speed_ms * 1.3:
            return "high_speed_static", False
        return "low_speed_static", False
    if verdict == "at_fault_front":
        return "vehicle_front", False
    if verdict == "side_contact":
        return "side_contact", False
    if verdict == "npc_rear_end":
        return "npc_rear_end", False
    return "other_crash", False


def _detect_hotspots(episodes: List[Dict[str, Any]], radius_m: float = 15.0) -> List[Dict[str, Any]]:
    """Find spatial crash hotspots (>= 2 policy crashes within `radius_m` meters)."""
    pts = []
    for ep in episodes:
        if ep["cluster"] in ("survived", "spawn_artifact"):
            continue
        col = ep.get("collision") or {}
        lx, ly = col.get("loc_x"), col.get("loc_y")
        if lx is not None and ly is not None:
            pts.append((ep["ep_num"], float(lx), float(ly), ep["cluster"]))

    visited = [False] * len(pts)
    hotspots = []
    for i in range(len(pts)):
        if visited[i]:
            continue
        group = [i]
        visited[i] = True
        queue_idx = [i]
        while queue_idx:
            cur = queue_idx.pop()
            _, cx, cy, _ = pts[cur]
            for j in range(len(pts)):
                if not visited[j]:
                    _, jx, jy, _ = pts[j]
                    if math.hypot(cx - jx, cy - jy) <= radius_m:
                        visited[j] = True
                        group.append(j)
                        queue_idx.append(j)
        if len(group) >= 2:
            gx = float(np.mean([pts[k][1] for k in group]))
            gy = float(np.mean([pts[k][2] for k in group]))
            hotspots.append({
                "center_x": round(gx, 1),
                "center_y": round(gy, 1),
                "count": len(group),
                "episodes": [pts[k][0] for k in group],
                "clusters": dict(Counter(pts[k][3] for k in group)),
            })
    hotspots.sort(key=lambda h: (-h["count"], h["episodes"][0]))
    return hotspots


# =============================================================================
# Visual 1: Offline Map Heatmap (`map_heatmap.png`)
# =============================================================================

def render_map_heatmap(
    out_path: Path,
    roads: List[Dict[str, Any]],
    episodes: List[Dict[str, Any]],
    hotspots: List[Dict[str, Any]],
    title: str,
) -> Path:
    fig, ax = plt.subplots(figsize=(13, 8.5), facecolor="#12151B")
    ax.set_facecolor("#12151B")

    # 1. Draw OpenDRIVE roads (offset polygons approximated by thick asphalt strokes)
    for r in roads:
        rx, ry = r["x"], r["y"]
        total_w = max(3.5, r["left_w"] + r["right_w"])
        # Shift visually toward driving lanes if road is one-sided
        shift = (r["right_w"] - r["left_w"]) * 0.5
        if abs(shift) > 0.2 and len(rx) >= 2:
            dx = np.gradient(rx)
            dy = np.gradient(ry)
            norm = np.hypot(dx, dy) + 1e-6
            # CARLA right normal = (-dy/n, dx/n)
            nx, ny = -dy / norm, dx / norm
            cx, cy = rx + nx * shift, ry + ny * shift
        else:
            cx, cy = rx, ry
        lw = max(3.5, min(14.0, total_w * 0.9))
        ax.plot(cx, cy, color="#2D333E", lw=lw, solid_capstyle="round", zorder=1)
        ax.plot(rx, ry, color="#495262", lw=0.7, ls="--", alpha=0.55, zorder=2)

    # 2. Draw full ego trajectories (when telemetry .npz exists)
    has_trajs = False
    for ep in episodes:
        npz = ep.get("_npz")
        if npz is None or "x" not in npz or "y" not in npz:
            continue
        tx, ty = npz["x"], npz["y"]
        valid = np.isfinite(tx) & np.isfinite(ty)
        if np.sum(valid) < 2:
            continue
        has_trajs = True
        if ep["cluster"] == "survived":
            ax.plot(tx[valid], ty[valid], color="#22C55E", lw=1.0, alpha=0.32, zorder=3)
        elif ep["cluster"] != "spawn_artifact":
            ax.plot(tx[valid], ty[valid], color="#F87171", lw=1.0, alpha=0.35, zorder=3)

    # 3. Draw hotspot circles
    for idx, hs in enumerate(hotspots, start=1):
        circ = plt.Circle(
            (hs["center_x"], hs["center_y"]),
            15.0,
            fill=False,
            edgecolor="#22D3EE",
            linestyle="--",
            linewidth=1.5,
            alpha=0.85,
            zorder=5,
        )
        ax.add_patch(circ)
        ax.text(
            hs["center_x"],
            hs["center_y"] + 17.5,
            f"Hotspot #{idx} ({hs['count']}x: Ep {','.join(str(e) for e in hs['episodes'])})",
            color="#22D3EE",
            fontsize=8,
            fontweight="bold",
            ha="center",
            bbox=dict(boxstyle="round,pad=0.2", fc="#0E1722", ec="#22D3EE", alpha=0.85),
            zorder=8,
        )

    # 4. Draw numbered crash pins
    present_clusters = set()
    for ep in episodes:
        cl = ep["cluster"]
        if cl == "survived":
            continue
        col = ep.get("collision") or {}
        lx, ly = col.get("loc_x"), col.get("loc_y")
        if lx is None or ly is None:
            npz = ep.get("_npz")
            if npz is not None and len(npz.get("x", [])) > 0:
                lx, ly = float(npz["x"][-1]), float(npz["y"][-1])
        if lx is None or ly is None or not (math.isfinite(lx) and math.isfinite(ly)):
            continue
        present_clusters.add(cl)
        c_hex = CLUSTER_HEX.get(cl, "#FFFFFF")
        if cl == "spawn_artifact":
            ax.scatter([lx], [ly], s=55, c=c_hex, marker="x", linewidths=1.8, zorder=6)
        else:
            ax.scatter([lx], [ly], s=85, c=c_hex, edgecolors="#FFFFFF", linewidths=0.9, zorder=7)
        ax.annotate(
            f"E{ep['ep_num']:02d}",
            (lx, ly),
            textcoords="offset points",
            xytext=(5, 4),
            fontsize=7.5,
            color="#F8FAFC",
            fontweight="bold",
            zorder=9,
        )

    # Legend
    handles = []
    if has_trajs:
        handles.append(Line2D([0], [0], color="#22C55E", lw=2, alpha=0.7, label="Survived trajectory"))
        handles.append(Line2D([0], [0], color="#F87171", lw=2, alpha=0.7, label="Crashed trajectory"))
    for cl in CLUSTER_ORDER:
        if cl in present_clusters:
            marker = "x" if cl == "spawn_artifact" else "o"
            handles.append(
                Line2D([0], [0], marker=marker, color="none", markerfacecolor=CLUSTER_HEX[cl],
                       markeredgecolor="#FFFFFF" if marker == "o" else CLUSTER_HEX[cl],
                       markersize=7.5, label=CLUSTER_LABELS[cl])
            )
    if hotspots:
        handles.append(Line2D([0], [0], color="#22D3EE", ls="--", lw=1.5, label="Crash hotspot (r=15m)"))

    if handles:
        ax.legend(handles=handles, loc="lower left", facecolor="#1A1F29", edgecolor="#3B4252",
                  labelcolor="#E5E7EB", fontsize=8.5, framealpha=0.92)

    ax.set_aspect("equal", adjustable="datalim")
    # CARLA left-handed Y increases downward/rightward; keep standard Cartesian with clear axis labels
    ax.set_xlabel("CARLA World X (m)", color="#CBD5E1", fontsize=9.5)
    ax.set_ylabel("CARLA World Y (m)", color="#CBD5E1", fontsize=9.5)
    ax.tick_params(colors="#94A3B8", labelsize=8.5)
    for sp in ax.spines.values():
        sp.set_color("#334155")
    ax.grid(color="#1E293B", linestyle=":", linewidth=0.7, alpha=0.7)
    ax.set_title(title, color="#F8FAFC", fontsize=12, fontweight="bold", pad=12)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=135, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


# =============================================================================
# Visual 2: X-Ray Crash Cards (`cards/ep_XXX_crash.jpg`)
# =============================================================================

def _sample_video_frames(video_path: Path, frame_indices: List[int]) -> List[Tuple[int, np.ndarray]]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    results = []
    for idx in frame_indices:
        clamped = max(0, min(total - 1, int(idx)))
        cap.set(cv2.CAP_PROP_POS_FRAMES, clamped)
        ok, frame = cap.read()
        if ok and frame is not None:
            results.append((clamped, frame))
    cap.release()
    return results


def _render_telemetry_strip(
    npz: Dict[str, np.ndarray],
    target_speed_ms: float,
    end_step_idx: int,
    window_steps: int,
    sample_steps: List[int],
    width_px: int = 1480,
) -> np.ndarray:
    """Render synchronized 4-panel telemetry strip chart as a BGR numpy array."""
    n = len(npz["step"])
    s0 = max(0, end_step_idx - window_steps + 1)
    s1 = min(n, end_step_idx + 1)
    sl = slice(s0, s1)

    steps = npz["step"][sl]
    t_rel = (steps - steps[-1]) * 0.05  # seconds relative to end of window (0.0s = impact)
    sample_t_rel = [(st - steps[-1]) * 0.05 for st in sample_steps if steps[0] <= st <= steps[-1]]

    dpi = 100
    fig_w = width_px / dpi
    fig_h = 5.4
    fig, axes = plt.subplots(4, 1, figsize=(fig_w, fig_h), dpi=dpi, sharex=True, facecolor="#141820")

    for ax in axes:
        ax.set_facecolor("#1A1F2B")
        ax.tick_params(colors="#CBD5E1", labelsize=8)
        for sp in ax.spines.values():
            sp.set_color("#334155")
        ax.grid(color="#2A3142", ls=":", lw=0.6)
        for st_t in sample_t_rel:
            ax.axvline(st_t, color="#FACC15", ls="--", lw=0.75, alpha=0.45)

    # Panel 1: Speed vs Target
    spd = npz["speed_ms"][sl]
    axes[0].plot(t_rel, spd, color="#38BDF8", lw=1.8, label="Speed (m/s)")
    axes[0].axhline(target_speed_ms, color="#22C55E", ls="--", lw=1.1, label=f"Target ({target_speed_ms:.1f})")
    axes[0].fill_between(t_rel, target_speed_ms * 1.35, np.maximum(spd, target_speed_ms * 1.35),
                         where=(spd > target_speed_ms * 1.35), color="#F97316", alpha=0.25)
    axes[0].set_ylabel("m/s", color="#CBD5E1", fontsize=8.5)
    axes[0].legend(loc="upper left", ncol=2, fontsize=7.5, facecolor="#141820", edgecolor="#334155", labelcolor="#E5E7EB")

    # Panel 2: Controls (Executed Thr/Brk/Steer + BC Anchor Steer)
    ex = npz["executed_action"][sl]
    axes[1].plot(t_rel, ex[:, 0], color="#22C55E", lw=1.5, label="Throttle")
    axes[1].plot(t_rel, ex[:, 1], color="#EF4444", lw=1.5, label="Brake")
    axes[1].plot(t_rel, ex[:, 2], color="#22D3EE", lw=1.6, label="Steer")
    if "bc_action" in npz:
        bc_s = npz["bc_action"][sl, 2]
        if np.any(np.isfinite(bc_s)):
            axes[1].plot(t_rel, bc_s, color="#E879F9", ls="--", lw=1.3, label="BC Steer")
    axes[1].set_ylim(-1.08, 1.08)
    axes[1].set_ylabel("Action", color="#CBD5E1", fontsize=8.5)
    axes[1].legend(loc="upper left", ncol=4, fontsize=7.5, facecolor="#141820", edgecolor="#334155", labelcolor="#E5E7EB")

    # Panel 3: Lane Offset & Lead Gap
    lat = npz["lane_offset_m"][sl]
    axes[2].plot(t_rel, lat, color="#FACC15", lw=1.5, label="Lane Offset (m)")
    axes[2].axhline(0.0, color="#64748B", lw=0.7)
    if "penalty_lane" in npz:
        inv_mask = npz["penalty_lane"][sl] < -1e-4
        if np.any(inv_mask):
            axes[2].scatter(t_rel[inv_mask], lat[inv_mask], color="#C084FC", s=18, zorder=5, label="Lane Inv")
    axes[2].set_ylabel("Lat (m)", color="#FACC15", fontsize=8.5)

    ax2r = axes[2].twinx()
    gap = np.clip(npz["lead_gap_m"][sl], 0.0, 25.0)
    ax2r.plot(t_rel, gap, color="#FB923C", lw=1.2, alpha=0.8, label="Lead Gap (m, cap 25)")
    ax2r.set_ylim(0, 26)
    ax2r.set_ylabel("Gap (m)", color="#FB923C", fontsize=8.5)
    ax2r.tick_params(colors="#FB923C", labelsize=7.5)
    for sp in ax2r.spines.values():
        sp.set_color("#334155")
    axes[2].legend(loc="upper left", ncol=2, fontsize=7.5, facecolor="#141820", edgecolor="#334155", labelcolor="#E5E7EB")

    # Panel 4: Step Reward + SAC Twin-Q
    rew = npz["reward_total"][sl]
    axes[3].plot(t_rel, rew, color="#4ADE80", lw=1.4, label="Step Reward")
    axes[3].axhline(0.0, color="#64748B", lw=0.7)
    axes[3].set_ylabel("Reward", color="#4ADE80", fontsize=8.5)
    axes[3].set_xlabel("Time relative to episode end (s) — yellow dashed lines match frames above", color="#CBD5E1", fontsize=8.5)

    if "q1" in npz and "q2" in npz:
        q1 = npz["q1"][sl]
        q2 = npz["q2"][sl]
        if np.any(np.isfinite(q1) & np.isfinite(q2)):
            ax3r = axes[3].twinx()
            min_q = np.minimum(q1, q2)
            ax3r.plot(t_rel, min_q, color="#F472B6", lw=1.4, label="min(Q1,Q2)")
            ax3r.fill_between(t_rel, np.minimum(q1, q2), np.maximum(q1, q2), color="#F472B6", alpha=0.22)
            ax3r.set_ylabel("Q-value", color="#F472B6", fontsize=8.5)
            ax3r.tick_params(colors="#F472B6", labelsize=7.5)
            for sp in ax3r.spines.values():
                sp.set_color("#334155")
            ax3r.legend(loc="upper right", fontsize=7.5, facecolor="#141820", edgecolor="#334155", labelcolor="#E5E7EB")

    axes[3].legend(loc="upper left", fontsize=7.5, facecolor="#141820", edgecolor="#334155", labelcolor="#E5E7EB")
    plt.tight_layout(h_pad=0.35)
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    bgr = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)
    plt.close(fig)
    if bgr.shape[1] != width_px:
        scale = width_px / bgr.shape[1]
        bgr = cv2.resize(bgr, (width_px, int(bgr.shape[0] * scale)), interpolation=cv2.INTER_AREA)
    return bgr


def render_episode_card(
    ep: Dict[str, Any],
    out_path: Path,
    target_speed_ms: float,
    mode: str = "crash",
) -> Optional[Path]:
    """
    Build an X-Ray Crash Card (or Low-Return Survivor Card):
      Top: 4x2 grid of 8 labeled video frames
      Bottom (when telemetry .npz exists): synchronized 10s 4-panel telemetry strip chart
    """
    vpath = ep.get("_video_path")
    vinfo = ep.get("_video_info", {})
    if not vpath or not vinfo.get("exists") or vinfo.get("frames", 0) < 2:
        return None

    total_frames = int(vinfo["frames"])
    fps = float(vinfo["fps"])
    npz = ep.get("_npz")

    if mode == "crash":
        # Non-uniform countdown timestamps over final 6s (denser near impact)
        dur = (total_frames - 1) / fps
        if dur >= 6.0:
            offsets = [-6.0, -4.0, -2.5, -1.5, -1.0, -0.5, -0.2, 0.0]
        else:
            offsets = np.linspace(-dur, 0.0, 8).tolist()
        indices = [int(round((total_frames - 1) + off * fps)) for off in offsets]
    else:
        # Evenly spaced across full episode for low-return survivor review
        indices = np.linspace(0, total_frames - 1, 8, dtype=int).tolist()

    frames = _sample_video_frames(vpath, indices)
    if not frames:
        return None

    tile_w, tile_h = 360, 202
    gap = 8
    header_h = 46
    cols, rows = 4, 2
    grid_w = cols * tile_w + (cols + 1) * gap
    grid_h = header_h + rows * tile_h + (rows + 1) * gap

    canvas = np.full((grid_h, grid_w, 3), (20, 24, 32), dtype=np.uint8)

    # Header text
    cl_label = CLUSTER_LABELS.get(ep["cluster"], ep["cluster"]).upper()
    col = ep.get("collision") or {}
    spd_s = f" | crash_v={col['ego_speed_ms']} m/s" if col.get("ego_speed_ms") is not None else ""
    loc_s = f" | loc=({col['loc_x']}, {col['loc_y']})" if col.get("loc_x") is not None else ""
    side_s = f" | side={col['lateral_side']}" if col.get("lateral_side") else ""
    curv_s = f" | curv10m={col['road_curvature_deg_10m']}d" if col.get("road_curvature_deg_10m") is not None else ""
    hdr_title = f"Ep {ep['ep_num']:02d}  [{cl_label}]  len={ep['length']} ({ep['length']*0.05:.1f}s)  ret={ep['return']:.1f}{spd_s}{loc_s}{side_s}{curv_s}"
    cv2.rectangle(canvas, (0, 0), (grid_w, header_h), (28, 34, 46), -1)
    cv2.putText(canvas, hdr_title, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (242, 246, 252), 1, cv2.LINE_AA)

    sample_steps = []
    for i, (fidx, fr) in enumerate(frames[:8]):
        r_i, c_i = divmod(i, cols)
        x0 = gap + c_i * (tile_w + gap)
        y0 = header_h + gap + r_i * (tile_h + gap)
        resized = cv2.resize(fr, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        # Stamp countdown / timestamp tag
        t_rel_s = (fidx - (total_frames - 1)) / fps
        step_est = int(round((fidx + 1) * ep["length"] / max(1, total_frames)))
        sample_steps.append(step_est)
        tag = f"t={t_rel_s:+.2f}s (step {step_est})" if mode == "crash" else f"t={fidx/fps:.1f}s (step {step_est})"
        cv2.rectangle(resized, (0, tile_h - 22), (tile_w, tile_h), (16, 18, 24), -1)
        cv2.putText(resized, tag, (8, tile_h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (60, 225, 250), 1, cv2.LINE_AA)
        canvas[y0 : y0 + tile_h, x0 : x0 + tile_w] = resized

    # Append synchronized 10s telemetry strip if .npz exists
    if npz is not None and len(npz.get("step", [])) >= 5:
        n_steps = len(npz["step"])
        win = min(n_steps, 200 if mode == "crash" else n_steps)
        strip = _render_telemetry_strip(
            npz=npz,
            target_speed_ms=target_speed_ms,
            end_step_idx=n_steps - 1,
            window_steps=win,
            sample_steps=sample_steps,
            width_px=grid_w,
        )
        canvas = np.vstack([canvas, strip])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    return out_path


# =============================================================================
# Visual 3: Compact H.264 Reels (`crash_reel.mp4` & `baseline_reel.mp4`)
# =============================================================================

class _H264ReelWriter:
    def __init__(self, out_path: Path, width: int = 640, height: int = 360, fps: int = 4, crf: int = 27):
        import imageio_ffmpeg
        self.out_path = Path(out_path)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.w = width - (width % 2)
        self.h = height - (height % 2)
        self.fps = fps
        self.frames_written = 0
        exe = imageio_ffmpeg.get_ffmpeg_exe()
        cmd = [
            exe, "-y", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-pix_fmt", "bgr24", "-s", f"{self.w}x{self.h}", "-r", str(fps),
            "-i", "-",
            "-c:v", "libx264", "-preset", "fast", "-crf", str(crf),
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(self.out_path),
        ]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def write(self, frame_bgr: np.ndarray) -> None:
        if frame_bgr.shape[1] != self.w or frame_bgr.shape[0] != self.h:
            frame_bgr = cv2.resize(frame_bgr, (self.w, self.h), interpolation=cv2.INTER_AREA)
        assert self.proc.stdin is not None
        self.proc.stdin.write(np.ascontiguousarray(frame_bgr, dtype=np.uint8).tobytes())
        self.frames_written += 1

    def write_title_card(self, lines: List[str], seconds: float = 1.0, accent_bgr=(45, 165, 250)) -> None:
        card = np.full((self.h, self.w, 3), (18, 22, 30), dtype=np.uint8)
        cv2.rectangle(card, (0, 0), (self.w, 6), accent_bgr, -1)
        y = 85
        for idx, line in enumerate(lines):
            scale = 0.72 if idx == 0 else (0.54 if idx == 1 else 0.45)
            col = accent_bgr if idx == 0 else ((242, 246, 252) if idx == 1 else (180, 190, 205))
            cv2.putText(card, line, (28, y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, 1, cv2.LINE_AA)
            y += 42 if idx == 0 else 32
        for _ in range(max(1, int(round(seconds * self.fps)))):
            self.write(card)

    def close(self) -> None:
        if self.proc is not None:
            try:
                if self.proc.stdin is not None:
                    self.proc.stdin.flush()
                    self.proc.stdin.close()
                self.proc.wait(timeout=30)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
            self.proc = None


def _stamp_reel_banner(frame_bgr: np.ndarray, text: str) -> np.ndarray:
    out = frame_bgr.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 24), (14, 17, 24), -1)
    cv2.putText(out, text, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (245, 248, 252), 1, cv2.LINE_AA)
    return out


def build_crash_reel(
    out_path: Path,
    episodes: List[Dict[str, Any]],
    window_sec: float = 10.0,
    reel_fps: int = 4,
    include_spawns: bool = False,
) -> Optional[Path]:
    crashes = [
        ep for ep in episodes
        if ep["cluster"] != "survived"
        and (include_spawns or ep["cluster"] != "spawn_artifact")
        and ep["_video_info"].get("exists")
        and ep["_video_info"].get("frames", 0) >= 2
    ]
    if not crashes:
        return None

    # Sort by failure cluster order, then episode number
    order_map = {k: i for i, k in enumerate(CLUSTER_ORDER)}
    crashes.sort(key=lambda e: (order_map.get(e["cluster"], 99), e["ep_num"]))

    writer = _H264ReelWriter(out_path, width=640, height=360, fps=reel_fps, crf=27)
    try:
        for ep in crashes:
            vpath = ep["_video_path"]
            vinfo = ep["_video_info"]
            src_fps = float(vinfo["fps"])
            total_f = int(vinfo["frames"])
            col = ep.get("collision") or {}
            cl_lbl = CLUSTER_LABELS.get(ep["cluster"], ep["cluster"]).upper()

            lines = [
                f"{cl_lbl}",
                f"Episode {ep['ep_num']:02d}  |  len={ep['length']} ({ep['length']*0.05:.1f}s)  |  ret={ep['return']:.1f}",
                f"verdict={col.get('verdict', 'unknown')}  other={col.get('other_type', 'unknown')}  v={col.get('ego_speed_ms', '?')} m/s",
                f"loc=({col.get('loc_x', '?')}, {col.get('loc_y', '?')})  side={col.get('lateral_side', '?')}  curv10m={col.get('road_curvature_deg_10m', '?')}d",
            ]
            pre = (ep.get("telemetry_summary") or {}).get("pre_crash_2s")
            if pre:
                lines.append(
                    f"Last 2s: v_max={pre['max_speed_ms']} thr={pre['mean_throttle']:.2f} "
                    f"brk={pre['mean_brake']:.2f} str_rev={pre['steer_reversals']}"
                )
            writer.write_title_card(lines, seconds=1.0)

            start_f = max(0, int(round(total_f - window_sec * src_fps)))
            stride = max(1, int(round(src_fps / reel_fps)))
            cap = cv2.VideoCapture(str(vpath))
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
            fidx = start_f
            while fidx < total_f:
                ok, fr = cap.read()
                if not ok or fr is None:
                    break
                if (fidx - start_f) % stride == 0 or fidx == total_f - 1:
                    t_rem = (fidx - (total_f - 1)) / src_fps
                    step_est = int(round((fidx + 1) * ep["length"] / max(1, total_f)))
                    fr_r = cv2.resize(fr, (640, 360), interpolation=cv2.INTER_AREA)
                    banner = f"Ep {ep['ep_num']:02d} | {ep['cluster']} | t={t_rem:+.1f}s (step {step_est}/{ep['length']}) | v_crash={col.get('ego_speed_ms', '?')}"
                    writer.write(_stamp_reel_banner(fr_r, banner))
                fidx += 1
            cap.release()
    finally:
        writer.close()

    return out_path if writer.frames_written > 0 else None


def build_baseline_reel(
    out_path: Path,
    episodes: List[Dict[str, Any]],
    low_return_ids: List[int],
    reel_fps: int = 6,
    speedup: float = 3.0,
) -> Optional[Path]:
    survivors = [
        ep for ep in episodes
        if ep["cluster"] == "survived"
        and ep["_video_info"].get("exists")
        and ep["_video_info"].get("frames", 0) >= 10
    ]
    if not survivors:
        return None

    survivors_sorted = sorted(survivors, key=lambda e: e["return"], reverse=True)
    selected: List[Tuple[str, Dict[str, Any]]] = []
    seen = set()
    for ep in survivors_sorted[:2]:
        selected.append(("TOP SURVIVOR (STRONG BASELINE)", ep))
        seen.add(ep["ep_num"])
    # Include lowest-return survivor for weak-point comparison
    lowest = survivors_sorted[-1]
    if lowest["ep_num"] not in seen:
        tag = "LOW-RETURN SURVIVOR (ANOMALY)" if lowest["ep_num"] in low_return_ids else "LOWEST-RETURN SURVIVOR"
        selected.append((tag, lowest))
        seen.add(lowest["ep_num"])

    writer = _H264ReelWriter(out_path, width=640, height=360, fps=reel_fps, crf=28)
    try:
        for role_tag, ep in selected:
            vpath = ep["_video_path"]
            vinfo = ep["_video_info"]
            src_fps = float(vinfo["fps"])
            total_f = int(vinfo["frames"])
            accent = (80, 210, 95) if "TOP" in role_tag else (45, 165, 250)
            ts = ep.get("telemetry_summary") or {}
            extra = (
                f"v_mean={ts['speed_mean_ms']} m/s | stall={ts['stall_frac']*100:.0f}% | lane_inv={ts['lane_invasion_count']}"
                if ts else f"mean_reward={ep['mean_reward']:.3f}"
            )
            writer.write_title_card(
                [
                    role_tag,
                    f"Episode {ep['ep_num']:02d}  |  len={ep['length']}  |  return={ep['return']:.1f}",
                    f"{extra}  ({speedup:.0f}x timelapse)",
                ],
                seconds=1.0,
                accent_bgr=accent,
            )

            stride = max(1, int(round(src_fps * speedup / reel_fps)))
            cap = cv2.VideoCapture(str(vpath))
            fidx = 0
            while fidx < total_f:
                ok, fr = cap.read()
                if not ok or fr is None:
                    break
                if fidx % stride == 0:
                    step_est = int(round((fidx + 1) * ep["length"] / max(1, total_f)))
                    fr_r = cv2.resize(fr, (640, 360), interpolation=cv2.INTER_AREA)
                    banner = f"Ep {ep['ep_num']:02d} | {role_tag.split('(')[0].strip()} | step {step_est}/{ep['length']} | ret={ep['return']:.1f} ({speedup:.0f}x)"
                    writer.write(_stamp_reel_banner(fr_r, banner))
                fidx += 1
            cap.release()
    finally:
        writer.close()

    return out_path if writer.frames_written > 0 else None


# =============================================================================
# Main Orchestrator: `generate_diagnostics`
# =============================================================================

def generate_diagnostics(
    eval_dir: Path,
    map_path: Optional[str] = None,
    build_reels: bool = True,
    build_cards: bool = True,
    include_spawns: bool = False,
    crash_window_sec: float = 10.0,
    reel_fps: int = 4,
) -> Path:
    eval_dir = Path(eval_dir)
    diag_dir = eval_dir / "diagnostics"
    cards_dir = diag_dir / "cards"
    diag_dir.mkdir(parents=True, exist_ok=True)

    summary_json = _load_json(eval_dir / "eval_summary.json")
    # Try to load parent experiment config.json
    exp_cfg = _load_json(eval_dir.parent.parent / "config.json")
    target_speed_ms = float(exp_cfg.get("TARGET_SPEED_MS", 6.0))

    ep_files = sorted(eval_dir.glob("episode_*.json"))
    if not ep_files:
        raise FileNotFoundError(f"No episode_*.json files found in {eval_dir}")

    episodes: List[Dict[str, Any]] = []
    has_any_npz = False
    corrupt_videos = []

    for ef in ep_files:
        try:
            ep_num = int(ef.stem.split("_")[-1])
        except ValueError:
            continue
        data = _load_json(ef)
        vpath = _find_episode_video(eval_dir, ep_num)
        vinfo = _probe_video(vpath)
        npz = _load_telemetry_npz(eval_dir / "telemetry" / f"episode_{ep_num:03d}.npz")
        if npz is not None:
            has_any_npz = True
        if vinfo["exists"] and vinfo["frames"] < 3 and int(data.get("length", 0)) > 20:
            corrupt_videos.append(ep_num)

        ep_rec = {
            "ep_num": ep_num,
            "return": float(data.get("return", 0.0)),
            "mean_reward": float(data.get("mean_reward", 0.0)),
            "length": int(data.get("length", 0)),
            "end_reason": data.get("end_reason", "unknown"),
            "collision": data.get("collision"),
            "telemetry_summary": data.get("telemetry_summary") or {},
            "_video_path": vpath,
            "_video_info": vinfo,
            "_npz": npz,
        }
        cluster, is_spawn = _classify_episode(ep_rec, target_speed_ms=target_speed_ms)
        ep_rec["cluster"] = cluster
        ep_rec["is_spawn_artifact"] = is_spawn
        episodes.append(ep_rec)

    episodes.sort(key=lambda e: e["ep_num"])
    n_total = len(episodes)
    survivors = [e for e in episodes if e["cluster"] == "survived"]
    spawns = [e for e in episodes if e["cluster"] == "spawn_artifact"]
    policy_crashes = [e for e in episodes if e["cluster"] not in ("survived", "spawn_artifact")]
    cluster_counts = Counter(e["cluster"] for e in episodes)
    hotspots = _detect_hotspots(episodes, radius_m=15.0)

    # Low-return survivor anomaly detection
    low_return_survivors = []
    median_surv_ret = float(np.median([e["return"] for e in survivors])) if survivors else 0.0
    if len(survivors) >= 2 and median_surv_ret > 0:
        for e in survivors:
            if e["return"] < 0.82 * median_surv_ret:
                low_return_survivors.append(e)
    low_return_ids = [e["ep_num"] for e in low_return_survivors]

    # 1. Offline Map Heatmap
    resolved_map = _resolve_map_path(map_path, exp_cfg)
    roads = parse_xodr_roads(resolved_map)
    map_out = diag_dir / "map_heatmap.png"
    n_clean = max(1, n_total - len(spawns))
    exp_name = eval_dir.parent.parent.name if eval_dir.parent.name == "eval" else eval_dir.name
    run_label = f"{exp_name} / {eval_dir.name}" if eval_dir.parent.name == "eval" else eval_dir.name
    map_title = (
        f"Eval Map Heatmap — {run_label}  "
        f"(Survived {len(survivors)}/{n_total} [{len(survivors)/n_clean*100:.0f}% excl. {len(spawns)} spawn])"
    )
    render_map_heatmap(map_out, roads, episodes, hotspots, map_title)

    # 2. X-Ray Crash Cards + Low-Return Survivor Cards
    generated_cards: Dict[int, str] = {}
    if build_cards:
        for ep in policy_crashes + (spawns if include_spawns else []):
            cpath = cards_dir / f"ep_{ep['ep_num']:03d}_crash.jpg"
            res = render_episode_card(ep, cpath, target_speed_ms=target_speed_ms, mode="crash")
            if res is not None:
                generated_cards[ep["ep_num"]] = f"cards/{res.name}"
        for ep in low_return_survivors:
            cpath = cards_dir / f"ep_{ep['ep_num']:03d}_low_return.jpg"
            res = render_episode_card(ep, cpath, target_speed_ms=target_speed_ms, mode="survivor")
            if res is not None:
                generated_cards[ep["ep_num"]] = f"cards/{res.name}"

    # 3. Compact H.264 Reels
    crash_reel_path = None
    baseline_reel_path = None
    if build_reels:
        crash_reel_path = build_crash_reel(
            diag_dir / "crash_reel.mp4",
            episodes,
            window_sec=crash_window_sec,
            reel_fps=reel_fps,
            include_spawns=include_spawns,
        )
        baseline_reel_path = build_baseline_reel(
            diag_dir / "baseline_reel.mp4",
            episodes,
            low_return_ids=low_return_ids,
        )

    # 4. Aggregate Automated Strong Points & Weak Points
    returns = np.array([e["return"] for e in episodes], dtype=np.float64)
    lengths = np.array([e["length"] for e in episodes], dtype=np.float64)
    total_raw_vid_mb = sum(e["_video_info"].get("size_mb", 0.0) for e in episodes)

    strong_points: List[str] = []
    if survivors:
        top_s = sorted(survivors, key=lambda e: e["return"], reverse=True)[:3]
        top_str = ", ".join(f"Ep {e['ep_num']:02d} ({e['return']:.1f})" for e in top_s)
        strong_points.append(
            f"**Survival:** {len(survivors)}/{n_total} episodes reached the cap "
            f"({len(survivors)/n_clean*100:.1f}% excluding {len(spawns)} spawn artifact(s)). Top runs: {top_str}."
        )
        if has_any_npz:
            surv_ts = [e["telemetry_summary"] for e in survivors if e["telemetry_summary"]]
            if surv_ts:
                avg_lat = float(np.mean([t["mean_abs_lane_offset_m"] for t in surv_ts]))
                avg_spd = float(np.mean([t["speed_mean_ms"] for t in surv_ts]))
                prox_clean = sum(t.get("close_prox_steps", 0) for t in surv_ts)
                strong_points.append(
                    f"**Survivor driving quality:** mean speed `{avg_spd:.2f} m/s` (target `{target_speed_ms:.1f}`), "
                    f"mean |lane offset| `{avg_lat:.2f} m`, handled `{prox_clean}` close-proximity steps (<10 m) without crashing."
                )

    weak_points: List[str] = []
    if policy_crashes:
        by_cl = Counter(e["cluster"] for e in policy_crashes)
        dom_cl, dom_n = by_cl.most_common(1)[0]
        weak_points.append(
            f"**Primary policy failure mode:** `{dom_cl}` ({dom_n}/{len(policy_crashes)} policy crashes — "
            f"{dom_n/len(policy_crashes)*100:.0f}%)."
        )
        static_all = [e for e in policy_crashes if e["cluster"] in ("high_speed_static", "low_speed_static")]
        hs_static = [e for e in static_all if e["cluster"] == "high_speed_static"]
        if hs_static:
            hs_items = [
                f"Ep {e['ep_num']:02d} ({(e['collision'] or {}).get('ego_speed_ms')} m/s)"
                for e in hs_static
            ]
            weak_points.append(
                f"**Overspeeding into static objects:** {len(hs_static)}/{len(static_all)} static crashes occurred above "
                f"`{target_speed_ms*1.3:.1f} m/s` (1.3× target `{target_speed_ms:.1f}`): {', '.join(hs_items)}."
            )
        if has_any_npz:
            pre_list = [e["telemetry_summary"]["pre_crash_2s"] for e in policy_crashes if "pre_crash_2s" in e["telemetry_summary"]]
            if pre_list:
                no_brk = sum(1 for p in pre_list if not p.get("brake_attempted"))
                weak_points.append(
                    f"**Pre-crash 2 s control signature:** No meaningful brake (`>0.15`) was applied in "
                    f"**{no_brk}/{len(pre_list)}** policy crashes (mean 2 s throttle `{np.mean([p['mean_throttle'] for p in pre_list]):.2f}`)."
                )
                bc_vals = [p["mean_bc_diff"] for p in pre_list if "mean_bc_diff" in p]
                all_bc = [e["telemetry_summary"]["bc_diff_mean"] for e in episodes if "bc_diff_mean" in e["telemetry_summary"]]
                if bc_vals and all_bc:
                    weak_points.append(
                        f"**SAC vs. BC anchor divergence:** Mean L2 action diff in final 2 s before crash was "
                        f"`{np.mean(bc_vals):.3f}` vs. overall episode average `{np.mean(all_bc):.3f}`."
                    )
    if hotspots:
        hs_txt = "; ".join(
            f"`({h['center_x']}, {h['center_y']})` ({h['count']}×: Ep {','.join(str(x) for x in h['episodes'])})"
            for h in hotspots
        )
        weak_points.append(f"**Repeating map crash hotspots (r=15 m):** {hs_txt}.")
    if low_return_survivors:
        top_ep = sorted(survivors, key=lambda e: e["return"], reverse=True)[0]
        for le in low_return_survivors:
            attr = ""
            if has_any_npz and le["telemetry_summary"].get("reward_totals") and top_ep["telemetry_summary"].get("reward_totals"):
                lt = le["telemetry_summary"]["reward_totals"]
                tt = top_ep["telemetry_summary"]["reward_totals"]
                diffs = sorted([(lt.get(k, 0) - tt.get(k, 0), k) for k in lt], key=lambda x: x[0])[:3]
                attr = " — main point losses vs Ep {:02d}: ".format(top_ep["ep_num"]) + ", ".join(
                    f"`{k}` ({d:+.0f})" for d, k in diffs if d < -10
                )
            weak_points.append(
                f"**Low-return survivor:** Ep {le['ep_num']:02d} survived all {le['length']} steps but scored "
                f"`{le['return']:.1f}` vs. survivor median `{median_surv_ret:.1f}`{attr}."
            )
    if spawns:
        spawn_items = [f"Ep {e['ep_num']:02d} (step {e['length']})" for e in spawns]
        weak_points.append(
            f"**Environment spawn artifacts (excluded from policy crash counts):** {len(spawns)} episode(s) — "
            f"{', '.join(spawn_items)}."
        )
    if corrupt_videos:
        weak_points.append(
            f"**Broken/1-frame video recordings detected:** {len(corrupt_videos)} episode(s): "
            f"{', '.join(f'Ep {n:02d}' for n in corrupt_videos[:10])}{'...' if len(corrupt_videos) > 10 else ''}."
        )

    # 5. Write `manifest.json`
    artifacts_info: Dict[str, Any] = {
        "report_md": "report.md",
        "map_heatmap": "map_heatmap.png",
        "cards": generated_cards,
        "crash_reel": {
            "path": crash_reel_path.name,
            "size_mb": round(crash_reel_path.stat().st_size / (1024 * 1024), 2),
        } if crash_reel_path and crash_reel_path.exists() else None,
        "baseline_reel": {
            "path": baseline_reel_path.name,
            "size_mb": round(baseline_reel_path.stat().st_size / (1024 * 1024), 2),
        } if baseline_reel_path and baseline_reel_path.exists() else None,
    }

    manifest = {
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "eval_dir": str(eval_dir),
        "experiment": eval_dir.parent.parent.name if eval_dir.parent.name == "eval" else eval_dir.name,
        "algorithm": summary_json.get("algorithm", "sac" if "sac" in str(eval_dir).lower() else "unknown"),
        "model_path": summary_json.get("model_path"),
        "git_commit": summary_json.get("git_commit"),
        "telemetry_mode": "full" if has_any_npz else "legacy",
        "target_speed_ms": target_speed_ms,
        "kpis": {
            "episodes": n_total,
            "survived": len(survivors),
            "policy_crashes": len(policy_crashes),
            "spawn_artifacts": len(spawns),
            "survival_rate_raw": round(len(survivors) / max(1, n_total), 3),
            "survival_rate_excl_spawns": round(len(survivors) / n_clean, 3),
            "return_mean": round(float(returns.mean()), 2),
            "return_std": round(float(returns.std()), 2),
            "return_min": round(float(returns.min()), 2),
            "return_max": round(float(returns.max()), 2),
            "length_mean": round(float(lengths.mean()), 1),
            "raw_videos_total_mb": round(total_raw_vid_mb, 2),
        },
        "cluster_counts": dict(cluster_counts),
        "hotspots": hotspots,
        "low_return_survivors": low_return_ids,
        "artifacts": artifacts_info,
        "episodes": [
            {
                "ep_num": e["ep_num"],
                "return": round(e["return"], 2),
                "mean_reward": round(e["mean_reward"], 4),
                "length": e["length"],
                "end_reason": e["end_reason"],
                "cluster": e["cluster"],
                "is_spawn_artifact": e["is_spawn_artifact"],
                "collision": e["collision"],
                "telemetry_summary": e["telemetry_summary"],
                "card": generated_cards.get(e["ep_num"]),
                "video_mb": e["_video_info"].get("size_mb", 0.0),
            }
            for e in episodes
        ],
    }
    with open(diag_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    # 6. Write `report.md` (Primary AI-Agent Entry Point)
    md: List[str] = [
        f"# Evaluation Diagnostic Report — `{run_label}`",
        "",
        f"- **Telemetry mode:** `{manifest['telemetry_mode']}`"
        + (f" | **Algorithm:** `{manifest['algorithm']}`" if manifest["algorithm"] != "unknown" else "")
        + (f" | **Git commit:** `{manifest['git_commit']}`" if manifest.get("git_commit") else ""),
        f"- **Model:** `{manifest.get('model_path') or 'unknown'}`",
        f"- **Policy perception reminder:** Policy acts on ground-truth **25×11 ego-centric BEV grid + 8 scalars** (NOT camera RGB). Target speed = `{target_speed_ms} m/s`.",
        "",
        "## Executive KPIs",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Episodes | {n_total} ({len(survivors)} survived, {len(policy_crashes)} policy crashes, {len(spawns)} spawn artifacts) |",
        f"| Survival rate | **{len(survivors)}/{n_total} ({len(survivors)/max(1,n_total)*100:.1f}%)** — **{len(survivors)}/{n_clean} ({len(survivors)/n_clean*100:.1f}%)** excl. spawns |",
        f"| Return (mean ± std) | `{returns.mean():.1f} ± {returns.std():.1f}` (min `{returns.min():.1f}`, max `{returns.max():.1f}`) |",
        f"| Length (mean ± std) | `{lengths.mean():.1f} ± {lengths.std():.1f}` steps |",
        f"| Raw videos total | `{total_raw_vid_mb:.1f} MB` → compact reels: "
        + (f"`crash_reel.mp4` ({artifacts_info['crash_reel']['size_mb']} MB), " if artifacts_info["crash_reel"] else "")
        + (f"`baseline_reel.mp4` ({artifacts_info['baseline_reel']['size_mb']} MB)" if artifacts_info["baseline_reel"] else "n/a")
        + " |",
        "",
        "## Strong Points",
        "",
    ]
    for sp in strong_points or ["No surviving episodes recorded in this run."]:
        md.append(f"- {sp}")

    md += ["", "## Weak Points & Failure Clusters", ""]
    for wp in weak_points or ["No failures detected."]:
        md.append(f"- {wp}")

    md += ["", "### Failure Cluster Breakdown", "", "| Cluster | Count | Episodes | Cards |", "|---|---:|---|---|"]
    for cl in CLUSTER_ORDER:
        eps_cl = [e for e in episodes if e["cluster"] == cl]
        if not eps_cl:
            continue
        ep_list = ", ".join(f"Ep {e['ep_num']:02d}" for e in eps_cl)
        card_links = ", ".join(
            f"[Ep {e['ep_num']:02d}]({generated_cards[e['ep_num']]})"
            for e in eps_cl if e["ep_num"] in generated_cards
        ) or "—"
        md.append(f"| `{cl}` ({CLUSTER_LABELS[cl]}) | {len(eps_cl)} | {ep_list} | {card_links} |")

    md += [
        "",
        "## Visual Artifacts (Inspect in This Order)",
        "",
    ]
    vis_idx = 1
    md.append(f"{vis_idx}. **[map_heatmap.png](map_heatmap.png)** — Top-down OpenDRIVE road map, trajectories, crash pins & hotspots.")
    vis_idx += 1
    if artifacts_info["crash_reel"]:
        md.append(
            f"{vis_idx}. **[crash_reel.mp4]({artifacts_info['crash_reel']['path']})** "
            f"(`{artifacts_info['crash_reel']['size_mb']} MB`) — Final {crash_window_sec:.0f} s of all policy crashes grouped by cluster."
        )
        vis_idx += 1
    if artifacts_info["baseline_reel"]:
        md.append(
            f"{vis_idx}. **[baseline_reel.mp4]({artifacts_info['baseline_reel']['path']})** "
            f"(`{artifacts_info['baseline_reel']['size_mb']} MB`) — 3× timelapse of top survivors + lowest-return survivor."
        )
        vis_idx += 1
    if generated_cards:
        md.append(f"{vis_idx}. **Crash / Anomaly Cards (`cards/`)** — {len(generated_cards)} high-resolution X-Ray storyboards (~250 KB each).")
        vis_idx += 1
    if has_any_npz:
        md.append(f"{vis_idx}. **Per-step telemetry (`../telemetry/episode_XXX.npz`)** — Query quantitatively in Python to verify hypotheses.")

    md += [
        "",
        "## Per-Episode Table",
        "",
        "| Ep | Len | Return | Cluster | Crash Speed | Location (x, y) | Other / Side / Curv | Card |",
        "|---:|---:|---:|---|---:|---|---|---|",
    ]
    for e in episodes:
        col = e.get("collision") or {}
        spd_s = f"{col['ego_speed_ms']:.2f}" if col.get("ego_speed_ms") is not None else "—"
        loc_s = f"({col['loc_x']}, {col['loc_y']})" if col.get("loc_x") is not None else "—"
        meta_parts = []
        if col.get("other_type"):
            meta_parts.append(str(col["other_type"]))
        if col.get("lateral_side"):
            meta_parts.append(f"side={col['lateral_side']}")
        if col.get("road_curvature_deg_10m") is not None:
            meta_parts.append(f"curv={col['road_curvature_deg_10m']}d")
        meta_s = ", ".join(meta_parts) if meta_parts else "—"
        card_s = f"[card]({generated_cards[e['ep_num']]})" if e["ep_num"] in generated_cards else "—"
        md.append(
            f"| {e['ep_num']:02d} | {e['length']} | {e['return']:.1f} | `{e['cluster']}` | {spd_s} | {loc_s} | {meta_s} | {card_s} |"
        )

    with open(diag_dir / "report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    return diag_dir


def main():
    ap = argparse.ArgumentParser(description="Generate agent-friendly diagnostic pack for a CARLA evaluation run.")
    ap.add_argument("eval_dir", nargs="?", default=None, help="Path to eval run dir or experiment dir (default: latest SAC eval)")
    ap.add_argument("--map", type=str, default=None, help="Path to .xodr map file for offline heatmap rendering")
    ap.add_argument("--no-reels", action="store_true", help="Skip stitching crash_reel.mp4 and baseline_reel.mp4")
    ap.add_argument("--no-cards", action="store_true", help="Skip generating per-episode X-Ray JPG cards")
    ap.add_argument("--include-spawns", action="store_true", help="Include spawn artifacts in cards and crash_reel.mp4")
    ap.add_argument("--crash-window-sec", type=float, default=10.0, help="Seconds before crash to include in crash_reel.mp4")
    ap.add_argument("--reel-fps", type=int, default=4, help="FPS of crash_reel.mp4 (default: 4)")
    args = ap.parse_args()

    eval_dir = resolve_eval_dir(args.eval_dir)
    print(f"[DIAG] Analyzing evaluation folder: {eval_dir}")
    diag_dir = generate_diagnostics(
        eval_dir=eval_dir,
        map_path=args.map,
        build_reels=not args.no_reels,
        build_cards=not args.no_cards,
        include_spawns=args.include_spawns,
        crash_window_sec=args.crash_window_sec,
        reel_fps=args.reel_fps,
    )
    print(f"[DIAG] Done! Read {diag_dir / 'report.md'} first.")


if __name__ == "__main__":
    main()
