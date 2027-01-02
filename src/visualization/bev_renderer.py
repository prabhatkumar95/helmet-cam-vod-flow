"""
Dark-mode Rider Surround Bird's-Eye View (BEV) HUD renderer.

Uses an HONEST approximate monocular flat-ground projection from each tracked
actor's bounding-box bottom-center `(cx, y2)` into forward coordinates
`(lat_m, fwd_m)` — clearly labeled `APPROX. MONOCULAR BEV` so no metric 3D
accuracy beyond flat-ground perspective is implied.

Pure NumPy + OpenCV (no torch/ultralytics imports) so unit tests run instantly.
"""

from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

# Dark-mode Rider Surround palette (BGR for OpenCV)
BG_COLOR = (22, 17, 14)          # #0E1116 deep slate
FRUSTUM_COLOR = (34, 27, 22)     # subtle forward cone fill
GRID_COLOR = (60, 50, 44)        # muted distance arcs
AXIS_COLOR = (82, 70, 62)        # subtle dashed forward reference
TEXT_MUTED = (168, 158, 148)
TEXT_BRIGHT = (242, 238, 232)
PILL_BG = (38, 30, 26)
FOCUS_COLOR = (255, 200, 64)     # warm cyan-amber arc (BGR)

TAG_COLORS_BGR: Dict[str, Tuple[int, int, int]] = {
    "approaching": (79, 77, 255),   # coral red
    "crossing_in": (64, 169, 255),  # warm amber
    "receding": (255, 169, 64),     # cool blue
    "parallel": (165, 195, 115),    # soft sage-teal
    "stationary": (122, 112, 102),  # calm muted gray
}

EGO_COLORS_BGR: Dict[str, Tuple[int, int, int]] = {
    "steady_cruise": (155, 230, 120),
    "turning_or_weaving": (64, 195, 255),
    "sustained_head_check": (80, 170, 255),
    "bump_or_shock": (79, 77, 255),
    "stopped": (175, 170, 165),
}


def project_ground_point(
    cx: float,
    y2: float,
    img_w: int,
    img_h: int,
    horizon_frac: float = 0.12,
    min_dist_m: float = 2.0,
    max_dist_m: float = 30.0,
    half_fov_tan: float = 0.48,
    focal_k: float = 5.2,
) -> Tuple[float, float]:
    """
    Approximate flat-ground inverse-perspective projection from image bottom-center
    `(cx, y2)` to `(lat_m, fwd_m)` in rider-frame coordinates:
      - `lat_m < 0` is left, `lat_m > 0` is right
      - `fwd_m` is distance ahead (clamped to `[min_dist_m, max_dist_m]`)
    """
    yn = float(y2) / max(float(img_h), 1.0)
    dy = max(yn - horizon_frac, 0.03)
    # Inverse-perspective distance (points near horizon map farther, near bottom closer)
    fwd_m = float(np.clip(focal_k / dy, min_dist_m, max_dist_m))
    xn = (float(cx) - 0.5 * float(img_w)) / max(0.5 * float(img_w), 1.0)
    lat_m = float(xn * fwd_m * half_fov_tan)
    return lat_m, fwd_m


def bev_to_canvas(
    lat_m: float,
    fwd_m: float,
    canvas_w: int,
    canvas_h: int,
    max_dist_m: float = 28.0,
    max_lat_m: float = 11.0,
    ego_margin_px: int = 56,
    top_margin_px: int = 52,
) -> Tuple[int, int]:
    """Map forward BEV meters `(lat_m, fwd_m)` to dark-mode canvas pixel `(px, py)`."""
    cx = canvas_w * 0.5
    usable_h = max(canvas_h - ego_margin_px - top_margin_px, 1.0)
    usable_half_w = max(canvas_w * 0.46, 1.0)
    px = int(round(cx + (float(lat_m) / max(max_lat_m, 1e-3)) * usable_half_w))
    py = int(round((canvas_h - ego_margin_px) - (float(fwd_m) / max(max_dist_m, 1e-3)) * usable_h))
    return px, py


def _draw_rounded_pill(
    canvas: np.ndarray,
    x: int,
    y: int,
    text: str,
    accent_bgr: Tuple[int, int, int],
    font_scale: float = 0.40,
) -> int:
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
    pad_x, pad_y = 9, 5
    w = tw + pad_x * 2 + 12
    h = th + pad_y * 2
    x2, y2 = x + w, y + h
    cv2.rectangle(canvas, (x, y), (x2, y2), PILL_BG, -1, cv2.LINE_AA)
    cv2.rectangle(canvas, (x, y), (x2, y2), (72, 62, 56), 1, cv2.LINE_AA)
    cv2.circle(canvas, (x + 10, y + h // 2), 4, accent_bgr, -1, cv2.LINE_AA)
    cv2.putText(
        canvas,
        text,
        (x + 19, y + h - pad_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        TEXT_BRIGHT,
        1,
        cv2.LINE_AA,
    )
    return x2 + 8


def _draw_actor_icon(
    canvas: np.ndarray,
    px: int,
    py: int,
    cls_name: str,
    color_bgr: Tuple[int, int, int],
    motion_tag: str,
    yaw_rad: float = 0.0,
) -> None:
    """Draw a clean top-down stylized icon for Indian road-user classes."""
    # Soft intent glow halo for dynamic actors
    if motion_tag in ("approaching", "crossing_in"):
        halo = canvas.copy()
        rad = 18 if cls_name in ("car", "truck", "bus", "auto_rickshaw") else 13
        cv2.circle(halo, (px, py), rad, color_bgr, -1, cv2.LINE_AA)
        cv2.addWeighted(halo, 0.22, canvas, 0.78, 0, canvas)
        cv2.circle(canvas, (px, py), rad, color_bgr, 1, cv2.LINE_AA)

    fill = tuple(int(c * 0.48 + 28) for c in color_bgr)
    if cls_name in ("truck", "bus"):
        hw, hh = 11, 20
        cv2.rectangle(canvas, (px - hw, py - hh), (px + hw, py + hh), fill, -1, cv2.LINE_AA)
        cv2.rectangle(canvas, (px - hw, py - hh), (px + hw, py + hh), color_bgr, 2, cv2.LINE_AA)
        cv2.rectangle(canvas, (px - hw + 2, py - hh + 4), (px + hw - 2, py - hh + 10), (40, 34, 30), -1)
    elif cls_name == "car":
        hw, hh = 9, 14
        cv2.rectangle(canvas, (px - hw, py - hh), (px + hw, py + hh), fill, -1, cv2.LINE_AA)
        cv2.rectangle(canvas, (px - hw, py - hh), (px + hw, py + hh), color_bgr, 2, cv2.LINE_AA)
        cv2.rectangle(canvas, (px - hw + 2, py - 6), (px + hw - 2, py + 4), (42, 34, 30), -1)
    elif cls_name == "auto_rickshaw":
        # Iconic compact 3-wheel cab silhouette (nose forward)
        pts = np.array(
            [
                [px, py - 11],
                [px + 8, py - 3],
                [px + 8, py + 9],
                [px - 8, py + 9],
                [px - 8, py - 3],
            ],
            dtype=np.int32,
        )
        cv2.fillConvexPoly(canvas, pts, fill, cv2.LINE_AA)
        cv2.polylines(canvas, [pts], True, color_bgr, 2, cv2.LINE_AA)
        # Signature yellow/green accent stripe across roof
        cv2.line(canvas, (px - 6, py + 1), (px + 6, py + 1), (0, 220, 255), 2, cv2.LINE_AA)
    elif cls_name in ("motorcycle", "bicycle"):
        cv2.ellipse(canvas, (px, py), (4, 9), 0, 0, 360, fill, -1, cv2.LINE_AA)
        cv2.ellipse(canvas, (px, py), (4, 9), 0, 0, 360, color_bgr, 2, cv2.LINE_AA)
        cv2.line(canvas, (px - 7, py - 3), (px + 7, py - 3), color_bgr, 1, cv2.LINE_AA)
    elif cls_name == "handcart":
        cv2.rectangle(canvas, (px - 10, py - 7), (px + 10, py + 7), fill, -1, cv2.LINE_AA)
        cv2.rectangle(canvas, (px - 10, py - 7), (px + 10, py + 7), color_bgr, 2, cv2.LINE_AA)
    else:
        # Pedestrian / dog / cow
        cv2.circle(canvas, (px, py), 5, fill, -1, cv2.LINE_AA)
        cv2.circle(canvas, (px, py), 5, color_bgr, 2, cv2.LINE_AA)


def _draw_ego_motorcycle(
    canvas: np.ndarray,
    ego_px: int,
    ego_py: int,
    focus_offset_x: float,
    ego_regime: str,
) -> None:
    """Draw ego motorcycle silhouette + glowing focus-direction arc at bottom-center."""
    accent = EGO_COLORS_BGR.get(ego_regime, (155, 230, 120))
    # Smooth directional focus arc steering toward focus_offset_x in [-1, 1]
    center_deg = -90.0 + float(np.clip(focus_offset_x, -1.0, 1.0)) * 38.0
    for radius, alpha, thick in ((58, 0.22, 16), (48, 0.35, 8)):
        overlay = canvas.copy()
        cv2.ellipse(
            overlay,
            (ego_px, ego_py - 2),
            (radius, radius),
            0.0,
            center_deg - 24.0,
            center_deg + 24.0,
            (255, 210, 72),
            thick,
            cv2.LINE_AA,
        )
        cv2.addWeighted(overlay, alpha, canvas, 1.0 - alpha, 0, canvas)

    # Projected curved forward path ribbon leaning toward focus direction
    lean_px = int(round(np.clip(focus_offset_x, -1.0, 1.0) * 95.0))
    ribbon_pts = []
    for s in np.linspace(0.0, 1.0, 18):
        rx = ego_px + int(round(lean_px * (s ** 1.65)))
        ry = ego_py - 16 - int(round(135.0 * s))
        ribbon_pts.append([rx, ry])
    rib = canvas.copy()
    for width_l, alpha_l in ((26, 0.14), (10, 0.22)):
        cv2.polylines(rib, [np.asarray(ribbon_pts, dtype=np.int32)], False, accent, width_l, cv2.LINE_AA)
        cv2.addWeighted(rib, alpha_l, canvas, 1.0 - alpha_l, 0, canvas)
        rib = canvas.copy()

    # Crisp ego motorcycle icon
    cv2.ellipse(canvas, (ego_px, ego_py), (7, 16), 0, 0, 360, (240, 240, 245), -1, cv2.LINE_AA)
    cv2.ellipse(canvas, (ego_px, ego_py), (7, 16), 0, 0, 360, accent, 2, cv2.LINE_AA)
    # Handlebars + headlight cone tip
    cv2.line(canvas, (ego_px - 13, ego_py - 7), (ego_px + 13, ego_py - 7), (245, 245, 245), 2, cv2.LINE_AA)
    cv2.circle(canvas, (ego_px, ego_py - 14), 3, (180, 245, 255), -1, cv2.LINE_AA)


def render_bev_panel(
    canvas_w: int,
    canvas_h: int,
    actors: Sequence[Dict],
    ego_regime: str,
    traffic_regime: str,
    focus_com_x_norm: float = 0.0,
    max_dist_m: float = 28.0,
    max_lat_m: float = 11.0,
    show_approx_badge: bool = True,
    badge_text: str = "APPROX. MONOCULAR BEV  |  RED: closing  AMBER: crossing  BLUE: receding",
) -> np.ndarray:
    """
    Render a single Dark-mode Rider Surround BEV HUD frame.

    Each item in `actors` is a dict:
      `{"cls_name": str, "motion_tag": str, "lat_m": float, "fwd_m": float,
        "trail_bev": Optional[List[Tuple[float, float]]], "proj_bev": Optional[Tuple[float, float]]}`
    `focus_com_x_norm` is in `[-1.0, 1.0]` (`-1` = far left, `0` = straight, `+1` = far right).
    """
    canvas = np.full((canvas_h, canvas_w, 3), BG_COLOR, dtype=np.uint8)
    ego_px, ego_py = bev_to_canvas(0.0, 0.0, canvas_w, canvas_h, max_dist_m=max_dist_m, max_lat_m=max_lat_m)

    # Subtle camera frustum triangle
    tl = bev_to_canvas(-max_dist_m * 0.56, max_dist_m, canvas_w, canvas_h, max_dist_m=max_dist_m, max_lat_m=max_lat_m)
    tr = bev_to_canvas(max_dist_m * 0.56, max_dist_m, canvas_w, canvas_h, max_dist_m=max_dist_m, max_lat_m=max_lat_m)
    cv2.fillConvexPoly(canvas, np.array([tl, tr, (ego_px, ego_py)], dtype=np.int32), FRUSTUM_COLOR, cv2.LINE_AA)
    cv2.line(canvas, (ego_px, ego_py), tl, GRID_COLOR, 1, cv2.LINE_AA)
    cv2.line(canvas, (ego_px, ego_py), tr, GRID_COLOR, 1, cv2.LINE_AA)

    # Distance grid rings (5 m .. 25 m)
    for dm in (5, 10, 15, 20, 25):
        if dm > max_dist_m:
            continue
        _, ry = bev_to_canvas(0.0, float(dm), canvas_w, canvas_h, max_dist_m=max_dist_m, max_lat_m=max_lat_m)
        rad = ego_py - ry
        if rad <= 0:
            continue
        cv2.ellipse(canvas, (ego_px, ego_py), (rad, rad), 0.0, 232.0, 308.0, GRID_COLOR, 1, cv2.LINE_AA)
        cv2.putText(canvas, f"{dm}m", (ego_px + int(rad * 0.58), ry + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.34, TEXT_MUTED, 1, cv2.LINE_AA)

    # Subtle dashed forward reference axis (NOT painted lane markings)
    for yy in range(ego_py - 28, 56, -22):
        cv2.line(canvas, (ego_px, yy), (ego_px, max(54, yy - 10)), AXIS_COLOR, 1, cv2.LINE_AA)

    # Draw trails + velocity arrows first, then actor silhouettes sorted far -> near
    sorted_actors = sorted(actors, key=lambda a: float(a.get("fwd_m", 0.0)), reverse=True)
    for act in sorted_actors:
        col = TAG_COLORS_BGR.get(act.get("motion_tag", "stationary"), (122, 112, 102))
        px, py = bev_to_canvas(act["lat_m"], act["fwd_m"], canvas_w, canvas_h, max_dist_m=max_dist_m, max_lat_m=max_lat_m)
        if not (12 <= px < canvas_w - 12 and 48 <= py < canvas_h - 24):
            continue
        trail = act.get("trail_bev") or []
        if len(trail) >= 2:
            pts = np.array(
                [bev_to_canvas(la, fw, canvas_w, canvas_h, max_dist_m=max_dist_m, max_lat_m=max_lat_m) for la, fw in trail],
                dtype=np.int32,
            )
            pts[:, 0] = np.clip(pts[:, 0], 10, canvas_w - 10)
            pts[:, 1] = np.clip(pts[:, 1], 48, canvas_h - 24)
            cv2.polylines(canvas, [pts], False, col, 2, cv2.LINE_AA)
        proj = act.get("proj_bev")
        if proj is not None and act.get("motion_tag") in ("approaching", "crossing_in"):
            qx, qy = bev_to_canvas(proj[0], proj[1], canvas_w, canvas_h, max_dist_m=max_dist_m, max_lat_m=max_lat_m)
            dx, dy = qx - px, qy - py
            dlen = float(np.hypot(dx, dy))
            if dlen > 4.0:
                if dlen > 42.0:
                    scale = 42.0 / dlen
                    qx, qy = int(round(px + dx * scale)), int(round(py + dy * scale))
                qx = int(np.clip(qx, 10, canvas_w - 10))
                qy = int(np.clip(qy, 48, canvas_h - 24))
                cv2.arrowedLine(canvas, (px, py), (qx, qy), col, 2, cv2.LINE_AA, tipLength=0.35)

    for act in sorted_actors:
        col = TAG_COLORS_BGR.get(act.get("motion_tag", "stationary"), (122, 112, 102))
        px, py = bev_to_canvas(act["lat_m"], act["fwd_m"], canvas_w, canvas_h, max_dist_m=max_dist_m, max_lat_m=max_lat_m)
        if not (12 <= px < canvas_w - 12 and 48 <= py < canvas_h - 24):
            continue
        _draw_actor_icon(canvas, px, py, str(act.get("cls_name", "person")), col, str(act.get("motion_tag", "stationary")))

    # Ego motorcycle + focus arc on top
    _draw_ego_motorcycle(canvas, ego_px, ego_py, focus_com_x_norm, ego_regime)

    # Clean top HUD status pills
    x_cur = 12
    x_cur = _draw_rounded_pill(canvas, x_cur, 10, ego_regime.replace("_", " ").upper(), EGO_COLORS_BGR.get(ego_regime, (155, 230, 120)))
    x_cur = _draw_rounded_pill(canvas, x_cur, 10, traffic_regime.replace("_", " ").upper(), (255, 200, 90))
    _draw_rounded_pill(canvas, x_cur, 10, f"{len(actors)} ACTORS", (195, 195, 205))

    # Honest disclaimer footer + compact legend
    if show_approx_badge:
        cv2.putText(
            canvas,
            badge_text,
            (12, canvas_h - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.34,
            TEXT_MUTED,
            1,
            cv2.LINE_AA,
        )
    return canvas


# Backwards-compatible alias: keep the pre-rename name working for existing callers.
render_tesla_bev_panel = render_bev_panel


def _draw_ghost_icon(
    canvas: np.ndarray,
    px: int,
    py: int,
    cls_name: str,
    confidence: float,
) -> None:
    """Draw a translucent fading memory-only icon outside the live forward camera cone."""
    alpha = float(np.clip(0.18 + 0.55 * confidence, 0.12, 0.72))
    overlay = canvas.copy()
    col = (180, 190, 210)
    rad = 10 if cls_name in ("car", "truck", "bus", "auto_rickshaw") else 6
    cv2.circle(overlay, (px, py), rad, col, 1, cv2.LINE_AA)
    cv2.circle(overlay, (px, py), max(2, rad - 4), (110, 120, 140), -1, cv2.LINE_AA)
    cv2.addWeighted(overlay, alpha, canvas, 1.0 - alpha, 0, canvas)


def render_surround_360_hud(
    canvas_w: int,
    canvas_h: int,
    actors: Sequence[Dict],
    ego_regime: str,
    traffic_regime: str,
    focus_com_x_norm: float = 0.0,
    warning_state=None,
    max_fwd_m: float = 28.0,
    max_rear_m: float = 10.0,
    max_lat_m: float = 11.5,
    road_edges_bev: Optional[Tuple[Sequence[Tuple[float, float]], Sequence[Tuple[float, float]]]] = None,
) -> np.ndarray:
    """
    Render an ego-centered approximate 360-degree Rider Surround HUD:
      - Bright forward cone = live camera observations (`is_memory=False`)
      - Shaded side/rear zone = decaying temporal memory ghosts (`is_memory=True`)
      - Directional 3-tier warning arcs (`LEFT` / `CENTER` / `RIGHT`) around ego bike
    """
    canvas = np.full((canvas_h, canvas_w, 3), BG_COLOR, dtype=np.uint8)
    ego_px = canvas_w // 2
    top_pad, bot_pad = 48, 28
    usable_h = max(canvas_h - top_pad - bot_pad, 1.0)
    total_m = max_fwd_m + max_rear_m
    px_per_m_y = usable_h / max(total_m, 1.0)
    px_per_m_x = (canvas_w * 0.45) / max(max_lat_m, 1.0)
    ego_py = int(round(top_pad + max_fwd_m * px_per_m_y))

    def to_px(lat_m: float, fwd_m: float) -> Tuple[int, int]:
        return int(round(ego_px + lat_m * px_per_m_x)), int(round(ego_py - fwd_m * px_per_m_y))

    # Bright live forward camera frustum cone vs dark rear/side memory zone
    tl = to_px(-max_fwd_m * 0.50, max_fwd_m)
    tr = to_px(max_fwd_m * 0.50, max_fwd_m)
    cv2.fillConvexPoly(canvas, np.array([tl, tr, (ego_px, ego_py)], dtype=np.int32), (34, 27, 22), cv2.LINE_AA)
    cv2.line(canvas, (ego_px, ego_py), tl, (68, 56, 48), 1, cv2.LINE_AA)
    cv2.line(canvas, (ego_px, ego_py), tr, (68, 56, 48), 1, cv2.LINE_AA)

    # Dark-mode BEV road surface + crisp road-boundary lines & dashed ego-lane guides
    if road_edges_bev is not None:
        left_bev, right_bev = road_edges_bev
        if len(left_bev) >= 2 and len(right_bev) >= 2:
            left_px = [to_px(float(lm), float(fm)) for lm, fm in left_bev]
            right_px = [to_px(float(lm), float(fm)) for lm, fm in right_bev]
            slab_pts = np.asarray(left_px + right_px[::-1], dtype=np.int32)
            road_ov = canvas.copy()
            cv2.fillPoly(road_ov, [slab_pts], (58, 52, 48), cv2.LINE_AA)
            cv2.addWeighted(road_ov, 0.55, canvas, 0.45, 0, canvas)
            # Crisp outer road-edge boundaries (light cool-slate)
            cv2.polylines(canvas, [np.asarray(left_px, dtype=np.int32)], False, (195, 198, 205), 2, cv2.LINE_AA)
            cv2.polylines(canvas, [np.asarray(right_px, dtype=np.int32)], False, (195, 198, 205), 2, cv2.LINE_AA)
            # Subtle dashed ego-lane lines flanking the bike (+/- 1.75 m offset from road center)
            n_pair = min(len(left_bev), len(right_bev))
            for lane_off in (-1.75, 1.75):
                lane_pts = []
                for idx in range(n_pair):
                    cx_m = 0.5 * (float(left_bev[idx][0]) + float(right_bev[idx][0]))
                    fm = 0.5 * (float(left_bev[idx][1]) + float(right_bev[idx][1]))
                    lx_m = float(np.clip(cx_m + lane_off, float(left_bev[idx][0]) + 0.3, float(right_bev[idx][0]) - 0.3))
                    lane_pts.append(to_px(lx_m, fm))
                for idx in range(0, len(lane_pts) - 1, 2):
                    cv2.line(canvas, lane_pts[idx], lane_pts[idx + 1], (125, 130, 140), 1, cv2.LINE_AA)

    # Full 360-degree distance rings (5 m / 10 m / 18 m / 25 m)
    for dm in (5, 10, 18, 25):
        ry = int(round(dm * px_per_m_y))
        rx = int(round(dm * px_per_m_x))
        if dm <= 10:
            cv2.ellipse(canvas, (ego_px, ego_py), (rx, ry), 0.0, 0.0, 360.0, (54, 46, 40), 1, cv2.LINE_AA)
        else:
            cv2.ellipse(canvas, (ego_px, ego_py), (rx, ry), 0.0, 215.0, 325.0, (54, 46, 40), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"{dm}m", (ego_px + int(rx * 0.52), ego_py - int(ry * 0.82)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, TEXT_MUTED, 1, cv2.LINE_AA)

    # Rear memory label
    cv2.putText(canvas, "APPROX. 360 MEMORY", (ego_px - 58, canvas_h - 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.30, (120, 114, 108), 1, cv2.LINE_AA)

    # 3-tier directional warning arcs around ego bike
    if warning_state is not None:
        sec_angles = {"LEFT": (150.0, 232.0), "CENTER": (235.0, 305.0), "RIGHT": (308.0, 390.0)}
        for sec, (a1, a2) in sec_angles.items():
            tier = int(warning_state.active_sectors.get(sec, 0))
            if tier <= 0:
                continue
            wcol = (64, 175, 255) if tier == 1 else (70, 70, 255)
            thick = 5 if tier == 1 else 9
            alpha = 0.45 if tier == 1 else 0.72
            ov = canvas.copy()
            cv2.ellipse(ov, (ego_px, ego_py), (46, 46), 0.0, a1, a2, wcol, thick, cv2.LINE_AA)
            cv2.addWeighted(ov, alpha, canvas, 1.0 - alpha, 0, canvas)

    # Split live actors vs fading memory ghosts
    ghosts = [a for a in actors if a.get("is_memory", False)]
    live = sorted([a for a in actors if not a.get("is_memory", False)], key=lambda a: float(a.get("fwd_m", 0.0)), reverse=True)

    for act in ghosts:
        px, py = to_px(float(act["lat_m"]), float(act["fwd_m"]))
        if 12 <= px < canvas_w - 12 and top_pad <= py < canvas_h - bot_pad:
            _draw_ghost_icon(canvas, px, py, str(act.get("cls_name", "person")), float(act.get("confidence", 0.4)))

    for act in live:
        col = TAG_COLORS_BGR.get(act.get("motion_tag", "stationary"), (122, 112, 102))
        px, py = to_px(float(act["lat_m"]), float(act["fwd_m"]))
        if not (12 <= px < canvas_w - 12 and top_pad <= py < canvas_h - bot_pad):
            continue
        proj = act.get("proj_bev")
        if proj is not None and act.get("motion_tag") in ("approaching", "crossing_in"):
            qx, qy = to_px(float(proj[0]), float(proj[1]))
            dx, dy = qx - px, qy - py
            dlen = float(np.hypot(dx, dy))
            if dlen > 4.0:
                if dlen > 36.0:
                    sc = 36.0 / dlen
                    qx, qy = int(round(px + dx * sc)), int(round(py + dy * sc))
                qx = int(np.clip(qx, 10, canvas_w - 10))
                qy = int(np.clip(qy, top_pad, canvas_h - bot_pad))
                cv2.arrowedLine(canvas, (px, py), (qx, qy), col, 2, cv2.LINE_AA, tipLength=0.35)
        _draw_actor_icon(canvas, px, py, str(act.get("cls_name", "person")), col, str(act.get("motion_tag", "stationary")))

    _draw_ego_motorcycle(canvas, ego_px, ego_py, focus_com_x_norm, ego_regime)

    # Top status pills + active warning banner
    x_cur = 10
    x_cur = _draw_rounded_pill(canvas, x_cur, 10, ego_regime.replace("_", " ").upper(), EGO_COLORS_BGR.get(ego_regime, (155, 230, 120)), font_scale=0.36)
    x_cur = _draw_rounded_pill(canvas, x_cur, 10, f"{len(live)}+{len(ghosts)}G", (210, 205, 195), font_scale=0.36)
    if warning_state is not None and warning_state.tier > 0:
        wcol = (64, 175, 255) if warning_state.tier == 1 else (70, 70, 255)
        _draw_rounded_pill(canvas, x_cur, 10, warning_state.message, wcol, font_scale=0.38)
    else:
        _draw_rounded_pill(canvas, x_cur, 10, "CLEAR", (130, 220, 130), font_scale=0.36)

    cv2.putText(
        canvas,
        "SOLID: live camera  |  GHOST: decaying memory  |  AMBER: check  RED: alert",
        (12, canvas_h - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.31,
        TEXT_MUTED,
        1,
        cv2.LINE_AA,
    )
    return canvas
