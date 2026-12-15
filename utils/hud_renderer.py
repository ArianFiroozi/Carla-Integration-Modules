"""
Unified 2D HUD, 25x11 BEV mini-map PiP, optional top-down RGB inset, and live preview
renderer for CARLA evaluation videos and real-time `--watch` driving.

Pure OpenCV + NumPy (no CARLA import) so it works both online during rollouts and
offline inside post-processing scripts and unit tests.
"""

from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence, Tuple
import math
import cv2
import numpy as np


# BGR color palette
COL_BG = (22, 24, 28)
COL_BORDER = (80, 86, 96)
COL_TEXT = (240, 242, 245)
COL_MUTED = (165, 172, 182)
COL_GREEN = (85, 210, 95)
COL_YELLOW = (60, 220, 250)
COL_ORANGE = (45, 155, 250)
COL_RED = (70, 75, 235)
COL_CYAN = (245, 225, 45)
COL_MAGENTA = (230, 90, 235)
COL_PURPLE = (210, 95, 175)

# BEV cell colors (BGR)
BEV_ROAD = (42, 46, 52)
BEV_NPC = (80, 215, 75)
BEV_WALL = (60, 62, 185)
BEV_EGO = (245, 225, 45)
BEV_GRIDLINE = (58, 62, 70)


@dataclass
class HudFrameData:
    episode_idx: int = 1
    step: int = 0
    max_steps: int = 2000
    dt: float = 0.05
    speed_ms: float = 0.0
    target_speed_ms: float = 6.0
    raw_action: Optional[Sequence[float]] = None        # [thr, brk, str]
    executed_action: Optional[Sequence[float]] = None   # [thr, brk, str]
    reward_total: float = 0.0
    cumulative_return: float = 0.0
    reward_metrics: Dict[str, float] = field(default_factory=dict)
    lane_offset_m: float = 0.0
    lane_angle_rad: float = 0.0
    lead_gap_m: float = 999.0
    spatial_dists: Optional[Sequence[float]] = None     # [front, left, right, back] in cells (2m each)
    presence: Optional[np.ndarray] = None               # (25, 11)
    speed_x: Optional[np.ndarray] = None                # (25, 11) local forward m/s
    speed_y: Optional[np.ndarray] = None                # (25, 11) local lateral m/s
    q1: Optional[float] = None
    q2: Optional[float] = None
    action_std: Optional[Sequence[float]] = None        # [std_thr, std_brk, std_str]
    bc_action: Optional[Sequence[float]] = None         # [bc_thr, bc_brk, bc_str]
    top_down_bgr: Optional[np.ndarray] = None
    status_banner: Optional[str] = None


def _alpha_rect(img: np.ndarray, x1: int, y1: int, x2: int, y2: int, color: Tuple[int, int, int], alpha: float = 0.72) -> None:
    h, w = img.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return
    roi = img[y1:y2, x1:x2]
    overlay = np.full_like(roi, color, dtype=np.uint8)
    cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0, dst=roi)


def _put_text(
    img: np.ndarray,
    text: str,
    org: Tuple[int, int],
    scale: float = 0.45,
    color: Tuple[int, int, int] = COL_TEXT,
    thickness: int = 1,
) -> None:
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (10, 10, 12), thickness + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def _normalize_presence(presence: np.ndarray) -> np.ndarray:
    p = np.asarray(presence)
    if p.ndim == 1 and p.size == 275:
        p = p.reshape(25, 11)
    elif p.ndim == 3:
        p = np.squeeze(p)
    return p


def render_bev_panel(
    presence: Optional[np.ndarray],
    speed_x: Optional[np.ndarray] = None,
    speed_y: Optional[np.ndarray] = None,
    spatial_dists: Optional[Sequence[float]] = None,
    cell_px: int = 11,
) -> np.ndarray:
    """
    Render the ego-centric 25x11 BEV occupancy grid as a BGR image panel.
    Orientation matches ObjectSpeeds.py:
      - row 24 at TOP (+24m ahead), row 0 at BOTTOM (-24m behind)
      - col 0 at LEFT (-10m), col 10 at RIGHT (+10m), ego at (12, 5)
    """
    rows, cols = 25, 11
    grid_w = cols * cell_px
    grid_h = rows * cell_px
    header_h = 20
    footer_h = 20
    pad = 4
    panel_w = max(grid_w + 2 * pad, 126)
    panel_h = header_h + grid_h + footer_h + 2 * pad

    panel = np.full((panel_h, panel_w, 3), COL_BG, dtype=np.uint8)
    _put_text(panel, "BEV 25x11 (2m)", (pad + 2, 14), scale=0.36, color=COL_CYAN, thickness=1)

    gx0 = (panel_w - grid_w) // 2
    gy0 = header_h + pad

    if presence is not None:
        p = _normalize_presence(presence)
        if p.shape == (rows, cols):
            sx = np.asarray(speed_x) if speed_x is not None and np.asarray(speed_x).shape == (rows, cols) else None
            sy = np.asarray(speed_y) if speed_y is not None and np.asarray(speed_y).shape == (rows, cols) else None

            for r in range(rows):
                disp_r = (rows - 1) - r
                y1 = gy0 + disp_r * cell_px
                y2 = y1 + cell_px
                for c in range(cols):
                    x1 = gx0 + c * cell_px
                    x2 = x1 + cell_px
                    val = int(round(float(p[r, c])))
                    if val == 1:
                        col = BEV_NPC
                    elif val == 2:
                        col = BEV_WALL
                    elif val in (3, 9):
                        col = BEV_EGO
                    else:
                        col = BEV_ROAD
                    panel[y1:y2, x1:x2] = col

            # Subtle cell gridlines
            for r in range(rows + 1):
                yy = gy0 + r * cell_px
                cv2.line(panel, (gx0, yy), (gx0 + grid_w, yy), BEV_GRIDLINE, 1)
            for c in range(cols + 1):
                xx = gx0 + c * cell_px
                cv2.line(panel, (xx, gy0), (xx, gy0 + grid_h), BEV_GRIDLINE, 1)

            # Ego forward-corridor highlight (cols 4..6 ahead of ego row 12)
            corr_x1 = gx0 + 4 * cell_px
            corr_x2 = gx0 + 7 * cell_px
            corr_y2 = gy0 + (rows - 1 - 12) * cell_px
            cv2.rectangle(panel, (corr_x1, gy0), (corr_x2, corr_y2), (110, 140, 155), 1)

            # Draw crisp ego forward triangle
            ego_cx = gx0 + 5 * cell_px + cell_px // 2
            ego_cy = gy0 + (rows - 1 - 12) * cell_px + cell_px // 2
            tri = np.array(
                [
                    [ego_cx, ego_cy - max(3, cell_px // 2 - 1)],
                    [ego_cx - max(3, cell_px // 2 - 2), ego_cy + max(3, cell_px // 2 - 1)],
                    [ego_cx + max(3, cell_px // 2 - 2), ego_cy + max(3, cell_px // 2 - 1)],
                ],
                dtype=np.int32,
            )
            cv2.fillConvexPoly(panel, tri, (15, 25, 35))

            # Draw NPC local velocity arrows if speed grids are supplied
            if sx is not None and sy is not None:
                npc_cells = np.argwhere(p == 1)
                for r, c in npc_cells:
                    vx = float(sx[r, c])
                    vy = float(sy[r, c])
                    if abs(vx) < 0.3 and abs(vy) < 0.3:
                        continue
                    disp_r = (rows - 1) - r
                    cx = gx0 + c * cell_px + cell_px // 2
                    cy = gy0 + disp_r * cell_px + cell_px // 2
                    dx_px = int(np.clip(vy * 1.6, -14, 14))
                    dy_px = int(np.clip(-vx * 1.6, -14, 14))
                    cv2.arrowedLine(panel, (cx, cy), (cx + dx_px, cy + dy_px), COL_YELLOW, 1, tipLength=0.35)
    else:
        cv2.rectangle(panel, (gx0, gy0), (gx0 + grid_w, gy0 + grid_h), BEV_ROAD, -1)
        _put_text(panel, "NO BEV", (gx0 + 20, gy0 + grid_h // 2), scale=0.42, color=COL_MUTED)

    # Footer: spatial obstacle distances (in meters, 2m per cell)
    fy = header_h + pad + grid_h + 15
    if spatial_dists is not None and len(spatial_dists) >= 4:
        df, dl, dr, db = [float(v) * 2.0 for v in spatial_dists[:4]]
        ftxt = f"F{df:02.0f} L{dl:02.0f} R{dr:02.0f} B{db:02.0f}m"
    else:
        ftxt = "G:Car R:Wall C:Ego"
    _put_text(panel, ftxt, (pad + 1, fy), scale=0.32, color=COL_MUTED, thickness=1)
    cv2.rectangle(panel, (0, 0), (panel_w - 1, panel_h - 1), COL_BORDER, 1)
    return panel


def _collect_alert_pills(hud: HudFrameData):
    pills = []
    m = hud.reward_metrics or {}
    if m.get("terminal_crash", 0.0) < -1e-4 or (hud.status_banner and "CRASH" in hud.status_banner.upper()):
        pills.append(("CRASH", COL_RED))
    if hud.target_speed_ms > 0 and hud.speed_ms > hud.target_speed_ms * 1.35:
        pills.append((f"OVERSPEED {hud.speed_ms:.1f}", COL_ORANGE))
    if m.get("penalty_stall", 0.0) < -1e-4 or (hud.step > 15 and hud.speed_ms < 1.0):
        pills.append(("STALL", COL_RED))
    if m.get("penalty_proximity", 0.0) < -1e-4:
        gap_txt = f"PROX {hud.lead_gap_m:.1f}m" if hud.lead_gap_m < 99.0 else "PROX"
        pills.append((gap_txt, COL_ORANGE))
    if m.get("penalty_lane", 0.0) < -1e-4:
        pills.append(("LANE INV", COL_PURPLE))
    if m.get("penalty_pedals", 0.0) < -1e-4:
        pills.append(("OVERLAP", COL_MAGENTA))
    if m.get("penalty_rolling", 0.0) < -1e-4:
        pills.append(("REVERSE", COL_RED))
    return pills


def _draw_control_panel(
    img: np.ndarray,
    x0: int,
    y0: int,
    w: int,
    h: int,
    hud: HudFrameData,
    scale_factor: float = 1.0,
) -> None:
    _alpha_rect(img, x0, y0, x0 + w, y0 + h, COL_BG, alpha=0.76)
    cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), COL_BORDER, 1)

    ex = hud.executed_action if hud.executed_action is not None else hud.raw_action
    rw = hud.raw_action if hud.raw_action is not None else ex
    thr = float(ex[0]) if ex is not None and len(ex) >= 3 else 0.0
    brk = float(ex[1]) if ex is not None and len(ex) >= 3 else 0.0
    st = float(ex[2]) if ex is not None and len(ex) >= 3 else 0.0
    r_thr = float(rw[0]) if rw is not None and len(rw) >= 3 else thr
    r_brk = float(rw[1]) if rw is not None and len(rw) >= 3 else brk
    r_st = float(rw[2]) if rw is not None and len(rw) >= 3 else st

    bc = hud.bc_action
    fs = 0.40 * scale_factor
    pad = int(8 * scale_factor)
    label_w = int(42 * scale_factor)
    bar_x = x0 + pad + label_w
    bar_w = w - 2 * pad - label_w - int(42 * scale_factor)
    bar_h = max(8, int(12 * scale_factor))
    row_gap = max(14, int(21 * scale_factor))

    # Row 1: STEER (-1..+1)
    ry = y0 + int(18 * scale_factor)
    _put_text(img, "STR", (x0 + pad, ry), scale=fs, color=COL_MUTED)
    by = ry - bar_h + 2
    cv2.rectangle(img, (bar_x, by), (bar_x + bar_w, by + bar_h), (48, 52, 60), -1)
    mid_x = bar_x + bar_w // 2
    cv2.line(img, (mid_x, by), (mid_x, by + bar_h), (120, 125, 135), 1)
    st_x = int(mid_x + np.clip(st, -1.0, 1.0) * (bar_w // 2))
    cv2.rectangle(img, (min(mid_x, st_x), by + 1), (max(mid_x, st_x), by + bar_h - 1), COL_CYAN, -1)
    if abs(r_st - st) > 0.02:
        rst_x = int(mid_x + np.clip(r_st, -1.0, 1.0) * (bar_w // 2))
        cv2.line(img, (rst_x, by - 1), (rst_x, by + bar_h + 1), COL_TEXT, 2)
    if bc is not None and len(bc) >= 3:
        bc_x = int(mid_x + np.clip(float(bc[2]), -1.0, 1.0) * (bar_w // 2))
        cv2.line(img, (bc_x, by - 2), (bc_x, by + bar_h + 2), COL_MAGENTA, 2)
    _put_text(img, f"{st:+.2f}", (bar_x + bar_w + 5, ry), scale=fs, color=COL_CYAN)

    # Row 2: THROTTLE (0..1)
    ry += row_gap
    _put_text(img, "THR", (x0 + pad, ry), scale=fs, color=COL_MUTED)
    by = ry - bar_h + 2
    cv2.rectangle(img, (bar_x, by), (bar_x + bar_w, by + bar_h), (48, 52, 60), -1)
    tx = bar_x + int(np.clip(thr, 0.0, 1.0) * bar_w)
    cv2.rectangle(img, (bar_x, by + 1), (tx, by + bar_h - 1), COL_GREEN, -1)
    if abs(r_thr - thr) > 0.03:
        rtx = bar_x + int(np.clip(r_thr, 0.0, 1.0) * bar_w)
        cv2.line(img, (rtx, by - 1), (rtx, by + bar_h + 1), COL_TEXT, 2)
    if bc is not None and len(bc) >= 3:
        btx = bar_x + int(np.clip(float(bc[0]), 0.0, 1.0) * bar_w)
        cv2.line(img, (btx, by - 2), (btx, by + bar_h + 2), COL_MAGENTA, 2)
    _put_text(img, f"{thr:.2f}", (bar_x + bar_w + 5, ry), scale=fs, color=COL_GREEN)

    # Row 3: BRAKE (0..1)
    ry += row_gap
    _put_text(img, "BRK", (x0 + pad, ry), scale=fs, color=COL_MUTED)
    by = ry - bar_h + 2
    cv2.rectangle(img, (bar_x, by), (bar_x + bar_w, by + bar_h), (48, 52, 60), -1)
    bx = bar_x + int(np.clip(brk, 0.0, 1.0) * bar_w)
    cv2.rectangle(img, (bar_x, by + 1), (bx, by + bar_h - 1), COL_RED, -1)
    if abs(r_brk - brk) > 0.03:
        rbx = bar_x + int(np.clip(r_brk, 0.0, 1.0) * bar_w)
        cv2.line(img, (rbx, by - 1), (rbx, by + bar_h + 1), COL_TEXT, 2)
    if bc is not None and len(bc) >= 3:
        bbx = bar_x + int(np.clip(float(bc[1]), 0.0, 1.0) * bar_w)
        cv2.line(img, (bbx, by - 2), (bbx, by + bar_h + 2), COL_MAGENTA, 2)
    _put_text(img, f"{brk:.2f}", (bar_x + bar_w + 5, ry), scale=fs, color=COL_RED)

    # Row 4: Lane & Lead Gap
    ry += row_gap + 2
    side = "R" if hud.lane_offset_m > 0.2 else ("L" if hud.lane_offset_m < -0.2 else "C")
    hdg_deg = math.degrees(hud.lane_angle_rad)
    gap_str = f"{hud.lead_gap_m:.1f}m" if hud.lead_gap_m < 90.0 else "CLR"
    lane_txt = f"Lat:{hud.lane_offset_m:+.2f}m({side})  Hdg:{hdg_deg:+.1f}d  Gap:{gap_str}"
    _put_text(img, lane_txt, (x0 + pad, ry), scale=0.35 * scale_factor, color=COL_TEXT)


def _draw_brain_panel(
    img: np.ndarray,
    x0: int,
    y0: int,
    w: int,
    h: int,
    hud: HudFrameData,
    scale_factor: float = 1.0,
) -> None:
    _alpha_rect(img, x0, y0, x0 + w, y0 + h, COL_BG, alpha=0.76)
    cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), COL_BORDER, 1)
    pad = int(8 * scale_factor)
    fs = 0.38 * scale_factor
    ry = y0 + int(18 * scale_factor)
    gap = int(19 * scale_factor)

    if hud.q1 is not None and hud.q2 is not None and np.isfinite(hud.q1) and np.isfinite(hud.q2):
        min_q = min(hud.q1, hud.q2)
        dq = abs(hud.q1 - hud.q2)
        dq_col = COL_ORANGE if dq > 15.0 else COL_TEXT
        _put_text(img, f"minQ: {min_q:6.1f}   |Q1-Q2|: {dq:4.1f}", (x0 + pad, ry), scale=fs, color=dq_col)
        ry += gap

    if hud.action_std is not None and len(hud.action_std) >= 3:
        s0, s1, s2 = [float(v) for v in hud.action_std[:3]]
        _put_text(img, f"std: T {s0:.2f}  B {s1:.2f}  S {s2:.2f}", (x0 + pad, ry), scale=fs, color=COL_MUTED)
        ry += gap

    if hud.bc_action is not None and hud.raw_action is not None and len(hud.bc_action) >= 3:
        bc_a = np.asarray(hud.bc_action[:3], dtype=np.float32)
        raw_a = np.asarray(hud.raw_action[:3], dtype=np.float32)
        l2 = float(np.linalg.norm(raw_a - bc_a))
        bc_col = COL_RED if l2 > 0.50 else (COL_YELLOW if l2 > 0.25 else COL_MAGENTA)
        _put_text(
            img,
            f"BC d={l2:.2f} (T{bc_a[0]:.2f} B{bc_a[1]:.2f} S{bc_a[2]:+.2f})",
            (x0 + pad, ry),
            scale=0.34 * scale_factor,
            color=bc_col,
        )


def render_hud_frame(
    frame_bgr: np.ndarray,
    hud: HudFrameData,
    show_hud: bool = True,
    show_bev: bool = True,
) -> np.ndarray:
    """
    Composite the 2D telemetry HUD, 25x11 BEV mini-map PiP, and optional top-down RGB
    inset onto a BGR chase-camera frame. Returns a new BGR frame of identical resolution.
    """
    out = frame_bgr.copy()
    if not show_hud and not show_bev and hud.top_down_bgr is None:
        return out

    h, w = out.shape[:2]
    sf = max(0.68, min(1.15, h / 540.0))

    # 1. Top translucent bar
    top_h = int(32 * sf)
    if show_hud:
        _alpha_rect(out, 0, 0, w, top_h, COL_BG, alpha=0.78)
        cv2.line(out, (0, top_h), (w, top_h), COL_BORDER, 1)

        sim_t = hud.step * hud.dt
        ep_txt = f"Ep {hud.episode_idx:02d} | Step {hud.step:04d}/{hud.max_steps} ({sim_t:5.1f}s)"
        _put_text(out, ep_txt, (10, int(22 * sf)), scale=0.48 * sf, color=COL_TEXT, thickness=1)

        # Speed colored relative to target
        if hud.target_speed_ms > 0 and hud.speed_ms > hud.target_speed_ms * 1.35:
            spd_col = COL_ORANGE
        elif hud.step > 15 and hud.speed_ms < 1.0:
            spd_col = COL_RED
        else:
            spd_col = COL_GREEN
        spd_txt = f"Spd {hud.speed_ms:4.1f}/{hud.target_speed_ms:.1f} m/s"
        _put_text(out, spd_txt, (int(w * 0.39), int(22 * sf)), scale=0.48 * sf, color=spd_col, thickness=1)

        rew_col = COL_GREEN if hud.reward_total >= 0.5 else (COL_RED if hud.reward_total < 0.0 else COL_TEXT)
        rew_txt = f"Ret {hud.cumulative_return:7.1f} | r {hud.reward_total:+.2f}"
        _put_text(out, rew_txt, (int(w * 0.65), int(22 * sf)), scale=0.48 * sf, color=rew_col, thickness=1)

        # 2. Active alert pills (top-left below bar)
        pills = _collect_alert_pills(hud)
        px = 10
        py = top_h + 8
        pill_h = int(20 * sf)
        for label, col in pills:
            (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.38 * sf, 1)
            pw = tw + int(14 * sf)
            _alpha_rect(out, px, py, px + pw, py + pill_h, col, alpha=0.82)
            cv2.rectangle(out, (px, py), (px + pw, py + pill_h), (255, 255, 255), 1)
            _put_text(out, label, (px + int(6 * sf), py + int(14 * sf)), scale=0.38 * sf, color=(255, 255, 255))
            px += pw + 6

        if hud.status_banner:
            _put_text(out, hud.status_banner, (10, py + pill_h + int(18 * sf)), scale=0.44 * sf, color=COL_YELLOW)

        # 3. Bottom-left control & lane panel
        ctrl_w = int(286 * sf)
        ctrl_h = int(102 * sf)
        margin = 10
        _draw_control_panel(out, margin, h - ctrl_h - margin, ctrl_w, ctrl_h, hud, scale_factor=sf)

        # 4. Bottom-center Brain X-ray panel (when any neural internals are available)
        has_brain = (
            (hud.q1 is not None and hud.q2 is not None)
            or (hud.action_std is not None)
            or (hud.bc_action is not None)
        )
        if has_brain:
            brain_w = int(265 * sf)
            brain_h = int(72 * sf)
            bx0 = margin + ctrl_w + 10
            if bx0 + brain_w < w - 150:
                _draw_brain_panel(out, bx0, h - brain_h - margin, brain_w, brain_h, hud, scale_factor=sf)

    # 5. Top-right BEV Mini-Map PiP
    bev_bottom_y = top_h + 8
    if show_bev and hud.presence is not None:
        # Pick cell_px so BEV height fits nicely (~55% of frame height, or ~42% if top-down is also shown)
        max_bev_h = int(h * (0.44 if hud.top_down_bgr is not None else 0.58))
        cell_px = max(6, min(12, (max_bev_h - 48) // 25))
        bev_panel = render_bev_panel(
            hud.presence,
            speed_x=hud.speed_x,
            speed_y=hud.speed_y,
            spatial_dists=hud.spatial_dists,
            cell_px=cell_px,
        )
        bh, bw = bev_panel.shape[:2]
        bx = w - bw - 10
        by = top_h + 8
        if bx >= 0 and by + bh <= h:
            out[by : by + bh, bx : bx + bw] = bev_panel
            bev_bottom_y = by + bh + 6

    # 6. Bottom-right optional Top-Down RGB PiP (--top-down)
    if hud.top_down_bgr is not None:
        avail_h = max(80, h - bev_bottom_y - 12)
        inset_sz = min(int(190 * sf), avail_h, int(w * 0.24))
        td = cv2.resize(hud.top_down_bgr, (inset_sz, inset_sz), interpolation=cv2.INTER_AREA)
        tx = w - inset_sz - 10
        ty = h - inset_sz - 10
        if tx >= 0 and ty >= top_h:
            out[ty : ty + inset_sz, tx : tx + inset_sz] = td
            cv2.rectangle(out, (tx, ty), (tx + inset_sz - 1, ty + inset_sz - 1), COL_CYAN, 1)
            _alpha_rect(out, tx + 1, ty + 1, tx + inset_sz - 1, ty + 18, COL_BG, alpha=0.72)
            _put_text(out, "TOP-DOWN RGB", (tx + 6, ty + 13), scale=0.35, color=COL_CYAN)

    return out


def render_standalone_dashboard(hud: HudFrameData) -> np.ndarray:
    """
    Lightweight live dashboard window (620x400) for `--watch --no-record` when no RGB
    camera sensor is spawned. Displays BEV grid, speed, pedals, steering, reward terms,
    alert pills, and Brain X-ray in real time.
    """
    w, h = 620, 400
    canvas = np.full((h, w, 3), COL_BG, dtype=np.uint8)

    # Top header
    cv2.rectangle(canvas, (0, 0), (w, 36), (30, 34, 42), -1)
    cv2.line(canvas, (0, 36), (w, 36), COL_BORDER, 1)
    sim_t = hud.step * hud.dt
    _put_text(
        canvas,
        f"LIVE DASHBOARD | Ep {hud.episode_idx:02d} | Step {hud.step:04d}/{hud.max_steps} ({sim_t:.1f}s)",
        (12, 24),
        scale=0.50,
        color=COL_CYAN,
    )

    # Left column: Speed + Return + Controls + Brain + Reward Breakdown
    spd_col = COL_ORANGE if hud.speed_ms > hud.target_speed_ms * 1.35 else (COL_RED if hud.step > 15 and hud.speed_ms < 1.0 else COL_GREEN)
    _put_text(canvas, f"Speed: {hud.speed_ms:5.2f} m/s  (target {hud.target_speed_ms:.1f})", (14, 64), scale=0.55, color=spd_col)
    _put_text(canvas, f"Return: {hud.cumulative_return:7.1f}   Step r: {hud.reward_total:+.3f}", (14, 88), scale=0.46, color=COL_TEXT)

    # Alert pills
    px, py = 14, 98
    for label, col in _collect_alert_pills(hud):
        (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.36, 1)
        pw = tw + 12
        cv2.rectangle(canvas, (px, py), (px + pw, py + 19), col, -1)
        _put_text(canvas, label, (px + 6, py + 14), scale=0.36, color=(255, 255, 255))
        px += pw + 6

    _draw_control_panel(canvas, 14, 126, 385, 106, hud, scale_factor=1.0)
    _draw_brain_panel(canvas, 14, 240, 385, 76, hud, scale_factor=1.0)

    # Reward breakdown mini-strip
    m = hud.reward_metrics or {}
    if m:
        r_txt1 = (
            f"prog:{m.get('reward_progress', 0):+.2f}  "
            f"cent:{m.get('reward_centering', 0):+.2f}  "
            f"hdg:{m.get('reward_heading', 0):+.2f}  "
            f"str:{m.get('penalty_steer', 0):+.2f}"
        )
        r_txt2 = (
            f"stall:{m.get('penalty_stall', 0):+.2f}  "
            f"prox:{m.get('penalty_proximity', 0):+.2f}  "
            f"lane:{m.get('penalty_lane', 0):+.2f}  "
            f"ovlp:{m.get('penalty_pedals', 0):+.2f}"
        )
        _put_text(canvas, r_txt1, (14, 344), scale=0.38, color=COL_MUTED)
        _put_text(canvas, r_txt2, (14, 368), scale=0.38, color=COL_MUTED)

    # Right column: Large BEV Panel
    bev = render_bev_panel(
        hud.presence,
        speed_x=hud.speed_x,
        speed_y=hud.speed_y,
        spatial_dists=hud.spatial_dists,
        cell_px=12,
    )
    bh, bw = bev.shape[:2]
    bx = w - bw - 14
    by = 46
    if bx >= 0 and by + bh <= h:
        canvas[by : by + bh, bx : bx + bw] = bev

    return canvas


class LivePreviewWindow:
    """Safe, non-blocking OpenCV companion window for `--watch` live driving."""

    def __init__(self, window_name: str = "CARLA Eval HUD", enabled: bool = True):
        self.window_name = window_name
        self.enabled = enabled
        self._opened = False

    def show(self, frame_bgr: np.ndarray) -> None:
        if not self.enabled or frame_bgr is None:
            return
        try:
            cv2.imshow(self.window_name, frame_bgr)
            cv2.waitKey(1)
            self._opened = True
        except Exception:
            # Headless / SSH / missing GUI backend: degrade cleanly to no-op
            self.enabled = False

    def close(self) -> None:
        if self._opened:
            try:
                cv2.destroyWindow(self.window_name)
                cv2.waitKey(1)
            except Exception:
                pass
            self._opened = False
