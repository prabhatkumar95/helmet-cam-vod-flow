"""
ALL-STUDENT Indian-stack demo: the full real-time path runs on distilled
Indian student models ONLY — zero `yolo11x`, zero `yolov8x-worldv2`.

  - Actor detection + instance masks: `weights/student/yolo11s_seg_indian.pt`
    (10 Indian classes, `classes=None` — no COCO `TRAFFIC_ROAD_CLASSES` filter)
  - Drivable road: `weights/student/segformer_b0_indian_drivable/`
    (binary `SegFormer-B0`, class 1 = `drivable_road`), inferred every
    `--drivable-stride` frames; the student's own instance masks are carved
    out per frame on CPU so the carpet + L/C/R corridor bar stay frame-synced
  - Ego comp: `analyze_pyrlk_pair` + `RollingEgoState` (+ RANSAC-H warping of
    the track buffer when the homography background consensus is healthy)
  - Tracking: `fuse_and_pack_detections(..., merge_riders=True)` -> `BYTETracker`
    -> `TrackBuffer` / `classify_track_trend`
  - 360 memory + warnings: `SurroundMemory360` / `WarningEngine` /
    `filter_rider_focus` -> right pane `render_surround_360_hud()` Rider Focus
    Bubble with 3-tier directional warnings

Outputs (under `runs/indian_stack_demo/`, gitignored):
  - `indian_stack_demo.mp4`
  - `preview_grid.png` (up to 4 evenly spaced snapshots)
  - `summary.json`

NOTE: `torch` / `ultralytics` / `transformers` are imported lazily inside
`main()` / wrapper classes, so `--help` exits 0 with zero ML imports
(CPU-only, no weights needed).
"""

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# All 5 mined stress slices (test-split clips preferred)
DEMO_SLICES = (
    "steady_day",
    "head_turn_day_or_any",
    "shake_or_bump",
    "night_glare_traffic",
    "dense_mixed_traffic",
)

HEADER_TEXT = "ALL-STUDENT: YOLO11s-Seg-Indian + SegFormer-B0 Drivable"
DEGREE_CHAR = "\u00b0"

PW, PH = 640, 360
HUD_W = 540
HEADER_H = 36
OUT_W = PW + HUD_W
OUT_H = PH + HEADER_H
BG_BGR = (20, 16, 14)


def pick_test_clips(candidates_path: Path, n_clips: int = 4) -> List[Dict]:
    """First test-split clip per stress slice (deduped by video), up to `n_clips`."""
    rc = json.loads(candidates_path.read_text())
    picked, seen = [], set()
    for sl in DEMO_SLICES:
        if len(picked) >= n_clips:
            break
        items = [x for x in rc.get(sl, []) if x["split"] == "test" and x["video_name"] not in seen]
        if items:
            row = dict(items[0])
            row["slice"] = sl
            picked.append(row)
            seen.add(row["video_name"])
    return picked


class IndianDrivableSegmenter:
    """Distilled binary Indian drivable-road SegFormer (class 1 = `drivable_road`).

    Loads fully offline from the local export dir; `torch` / `transformers`
    stay lazy so importing this module never pulls ML frameworks.
    """

    def __init__(self, local_dir: str, device: str = "cuda"):
        import torch
        from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

        self._torch = torch
        self.device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        self.processor = AutoImageProcessor.from_pretrained(local_dir)
        self.model = SegformerForSemanticSegmentation.from_pretrained(local_dir).to(self.device)
        if self.device == "cuda":
            self.model = self.model.half()
        self.model.eval()

    def predict_drivable_mask(self, bgr: np.ndarray) -> np.ndarray:
        """Return a binary uint8 `(H, W)` drivable-road mask for `bgr`."""
        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        inputs = self.processor(images=rgb, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self.device)
        if self.device == "cuda":
            pixel_values = pixel_values.half()

        with self._torch.no_grad():
            logits = self.model(pixel_values=pixel_values).logits
            up = self._torch.nn.functional.interpolate(
                logits, size=(h, w), mode="bilinear", align_corners=False
            )
            pred = up.argmax(dim=1)[0].detach().cpu().numpy()
        return (pred == 1).astype(np.uint8)


def actor_polys_from_masks(res, pw: int, ph: int, min_area_px: float = 120.0, max_polys: int = 24) -> List[np.ndarray]:
    """Contour polygons from the student's OWN instance masks (carve + outline)."""
    polys: List[np.ndarray] = []
    masks = getattr(res, "masks", None)
    if masks is None or getattr(masks, "data", None) is None or len(masks.data) == 0:
        return polys
    data = masks.data.detach().cpu().numpy()
    for raw in data:
        mask = (np.asarray(raw) > 0.5).astype(np.uint8)
        if mask.shape != (ph, pw):
            mask = cv2.resize(mask, (pw, ph), interpolation=cv2.INTER_NEAREST)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            if cv2.contourArea(c) < min_area_px:
                continue
            approx = cv2.approxPolyDP(c, 0.012 * cv2.arcLength(c, True), True)
            if len(approx) >= 3:
                polys.append(approx.reshape(-1, 2))
            if len(polys) >= max_polys:
                return polys
    return polys


def _degree_text_width(text: str, scale: float, thickness: int = 1) -> float:
    parts = text.split(DEGREE_CHAR)
    n_circles = len(parts) - 1
    r = max(2, int(round(6.0 * scale)))
    total = 0.0
    for p in parts:
        if p:
            (tw, _), _ = cv2.getTextSize(p, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
            total += tw
    return total + n_circles * (2 * r + 4)


def _draw_degree_text(img: np.ndarray, text: str, org, scale: float, color, thickness: int = 1) -> None:
    """`cv2.putText` cannot draw '°' — render a small circle glyph between parts."""
    parts = text.split(DEGREE_CHAR)
    x, y = float(org[0]), float(org[1])
    r = max(2, int(round(6.0 * scale)))
    for i, part in enumerate(parts):
        if part:
            cv2.putText(img, part, (int(round(x)), int(y)), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)
            (tw, _), _ = cv2.getTextSize(part, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
            x += tw
        if i < len(parts) - 1:
            cv2.circle(img, (int(round(x + r + 1)), int(round(y - 14.0 * scale))), r, color, -1, cv2.LINE_AA)
            x += 2 * r + 4


def draw_header_strip(canvas: np.ndarray) -> None:
    avail = canvas.shape[1] - 24
    scale = 0.52
    while scale > 0.28 and _degree_text_width(HEADER_TEXT, scale) > avail:
        scale -= 0.02
    _draw_degree_text(canvas, HEADER_TEXT, (12, 24), scale, (225, 228, 232))


def draw_corridor_bar(img: np.ndarray, corridor: Dict[str, float], x0: int = 10, y0: int = 10,
                      cell_w: int = 84, cell_h: int = 16, gap: int = 6) -> None:
    """L/C/R open-corridor mini-bar: fill width ∝ ratio, 3 color thresholds."""
    for i, key in enumerate(("LEFT", "CENTER", "RIGHT")):
        ratio = float(np.clip(corridor.get(key, 0.0), 0.0, 1.0))
        x = x0 + i * (cell_w + gap)
        cv2.rectangle(img, (x, y0), (x + cell_w, y0 + cell_h), (36, 32, 28), -1)
        fill = int(round(ratio * cell_w))
        if ratio >= 0.50:
            col = (86, 204, 96)
        elif ratio >= 0.25:
            col = (66, 178, 236)
        else:
            col = (66, 92, 226)
        if fill > 0:
            cv2.rectangle(img, (x, y0), (x + fill, y0 + cell_h), col, -1)
        cv2.rectangle(img, (x, y0), (x + cell_w, y0 + cell_h), (96, 92, 86), 1)
        cv2.putText(
            img, f"{key[0]} {int(round(ratio * 100))}%", (x + 4, y0 + cell_h - 5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (235, 235, 235), 1, cv2.LINE_AA,
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="ALL-STUDENT Indian stack demo: YOLO11s-Seg-Indian + distilled SegFormer-B0 "
                    "drivable segmentation + 360° Rider Focus Bubble (no teachers, no CLIP)."
    )
    parser.add_argument("--candidates", type=str, default=str(REPO_ROOT / "runs/full_mining/raft_refined_candidates.json"))
    parser.add_argument("--out-dir", type=str, default=str(REPO_ROOT / "runs/indian_stack_demo"))
    parser.add_argument("--yolo11s-seg", type=str, default=str(REPO_ROOT / "weights/student/yolo11s_seg_indian.pt"))
    parser.add_argument("--drivable-dir", type=str, default=str(REPO_ROOT / "weights/student/segformer_b0_indian_drivable"))
    parser.add_argument("--n-clips", type=int, default=4)
    parser.add_argument("--clip-seconds", type=int, default=15)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--pair-step", type=int, default=2)
    parser.add_argument("--drivable-stride", type=int, default=2, help="Run the SegFormer drivable pass every N frames (CPU carve/corridor stay per-frame).")
    parser.add_argument("--use-depth", action="store_true", help="Optional Depth-Anything-V2 refinement of BEV ranges (off by default).")
    parser.add_argument("--depth-stride", type=int, default=2)
    parser.add_argument("--max-fwd-m", type=float, default=15.0, help="Focus bubble forward range (m).")
    parser.add_argument("--max-live", type=int, default=6, help="Focus bubble max live actors.")
    parser.add_argument("--max-ghosts", type=int, default=5, help="Focus bubble max memory ghosts.")
    parser.add_argument("--ema-alpha", type=float, default=0.35)
    parser.add_argument("--bottom-mask-frac", type=float, default=0.18)
    parser.add_argument("--show-boxes", action="store_true", help="Overlay debug bounding boxes on RGB pane.")
    parser.add_argument("--show-actor-polys", action="store_true", help="Overlay magenta actor mask outlines on RGB pane.")
    parser.add_argument("--show-corridor-bar", action="store_true", help="Overlay L/C/R open-corridor text bar on RGB pane.")
    parser.add_argument("--show-free-space", action="store_true", help="Backwards-compatible shortcut for --road-style free (carve actor masks out of road overlay).")
    parser.add_argument("--road-style", type=str, default="none", choices=["none", "ribbon", "surface", "free"],
                        help="none = clean camera feed with road lanes in the BEV HUD (default); ribbon/surface/free = RGB overlay.")
    parser.add_argument("--road-alpha", type=float, default=0.16, help="Road overlay opacity (lower = cleaner).")
    args = parser.parse_args()

    road_style = "free" if args.show_free_space else args.road_style

    # ---- Heavy imports ONLY here: --help above exits before any of this ----
    import torch
    from ultralytics import YOLO

    from src.evaluation.direction_metrics import center_of_mass
    from src.features.drivable_area import (
        BEVRoadCorridorSmoother,
        RoadRibbonSmoother,
        compute_corridor_open_ratio,
        fit_bev_road_corridor,
        fit_road_ribbon,
        render_drivable_overlay,
        render_road_ribbon,
        subtract_actor_masks,
    )
    from src.features.ego_motion_comp import make_ego_mask
    from src.features.fused_tracker import (
        FUSED_ID_TO_NAME,
        NON_COCO_TRACK_NAMES,
        fuse_and_pack_detections,
        make_bytetracker,
    )
    from src.features.mine_full_corpus import analyze_pyrlk_pair, resolve_raw_video_path
    from src.features.surround_memory import SurroundMemory360, WarningEngine, filter_rider_focus
    from src.features.traffic_dynamics import (
        EMAAttentionSmoother,
        RollingEgoState,
        TrackBuffer,
        build_trajectory_attention_map,
        classify_track_trend,
        classify_traffic_regime,
    )
    from src.visualization.bev_renderer import TAG_COLORS_BGR, project_ground_point, render_surround_360_hud

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    clips = pick_test_clips(Path(args.candidates), n_clips=args.n_clips)

    device = 0 if torch.cuda.is_available() else "cpu"
    use_half = device != "cpu"

    student_p = Path(args.yolo11s_seg)
    drivable_p = Path(args.drivable_dir)
    if not student_p.exists():
        raise SystemExit(f"Student seg weights not found: {student_p}")
    if not drivable_p.exists():
        raise SystemExit(f"Distilled drivable SegFormer dir not found: {drivable_p}")

    model = YOLO(str(student_p))  # all 10 Indian classes, classes=None below
    segformer = IndianDrivableSegmenter(str(drivable_p), device="cuda" if use_half else "cpu")

    depth_model = None
    cached_depth = None
    if args.use_depth:
        from src.features.monocular_depth import (
            DepthAnythingEstimator,
            sample_box_depth_m,
            project_depth_actor_bev,
        )

        depth_model = DepthAnythingEstimator(device="cuda" if use_half else "cpu")

    video_path = out_dir / "indian_stack_demo.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (OUT_W, OUT_H))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter: {video_path}")

    n_steps = args.clip_seconds * args.fps
    hm_w, hm_h = 160, 90
    ego_mask = make_ego_mask(PH, PW, bottom_frac=args.bottom_mask_frac)
    mask_y = int(PH * (1.0 - args.bottom_mask_frac))

    tier_total = Counter()
    corridor_acc = {"LEFT": 0.0, "CENTER": 0.0, "RIGHT": 0.0}
    auto_obs_total = 0
    auto_frames_total = 0
    total_frames = 0
    clip_metrics = []
    preview_rows = []

    t_start = time.perf_counter()
    for clip in clips:
        vpath = resolve_raw_video_path(clip["video_path"])
        if not vpath.exists():
            print(f"[skip] missing video: {clip['video_name']}")
            continue

        tracker = make_bytetracker(frame_rate=args.fps)
        ego_state = RollingEgoState(window_size=15)
        track_buf = TrackBuffer(max_age_s=1.5)
        smoother = EMAAttentionSmoother(alpha=args.ema_alpha)
        ribbon_smoother = RoadRibbonSmoother(alpha=0.25)
        bev_corridor_smoother = BEVRoadCorridorSmoother(alpha=0.18, hold_frames=8)
        memory = SurroundMemory360(max_age_s=3.2)
        warner = WarningEngine(persist_frames=3, cooldown_s=2.5)
        if depth_model is not None:
            depth_model.reset()
            cached_depth = None

        cap = cv2.VideoCapture(str(vpath))
        total_raw = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        peak = int(clip.get("raft_peak_frame", total_raw // 2))
        span = n_steps * args.pair_step
        start = max(5, min(peak - span // 2, total_raw - span - args.pair_step - 5))
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)

        ok, prev_full = cap.read()
        if not ok:
            cap.release()
            continue
        prev_gray = cv2.cvtColor(cv2.resize(prev_full, (PW, PH)), cv2.COLOR_BGR2GRAY)

        cached_drivable = np.zeros((PH, PW), dtype=np.uint8)
        cached_depth = np.full((PH, PW), 12.0, dtype=np.float32)
        tier_counts = Counter()
        clip_corridor = {"LEFT": 0.0, "CENTER": 0.0, "RIGHT": 0.0}
        auto_obs, auto_frames = 0, 0
        best_preview = None
        best_score = -1
        clip_frames = 0

        print(f"all-student [{clip['slice']:22s}] {clip['video_name'][:28]} (test) frames {start}..{start + span}...")
        for k in range(n_steps):
            t_s = k / float(args.fps)
            ok2, next_full = False, None
            for _ in range(args.pair_step):
                ok2, next_full = cap.read()
                if not ok2:
                    break
            if not ok2 or next_full is None:
                break

            bgr = cv2.resize(next_full, (PW, PH))
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

            # ---- Ego compensation (PyrLK + RANSAC-H) ----
            lk = analyze_pyrlk_pair(prev_gray, gray, ego_mask, return_H=True)
            pan_px = 0.0
            if lk is not None:
                pan_px = float(lk["pan_px"])
                ego_reg = ego_state.update(lk["pan_px"], lk["tilt_px"], lk["roll_deg"], lk["raw_mag"], lk["f_inl"])
                if lk.get("h_inl", 0.0) >= 0.25 and "H" in lk:
                    track_buf.apply_ego_homography(lk["H"])
            else:
                ego_reg = ego_state.regime()

            # ---- Student actor detection + instance masks (all 10 classes) ----
            res11 = model.predict(
                bgr, classes=None, conf=0.25, imgsz=640,
                device=device, half=use_half, verbose=False,
            )[0]
            dets11 = [
                {"class": str(model.names[int(cid)]), "conf": float(c), "xyxy": [float(v) for v in b]}
                for b, c, cid in (
                    zip(res11.boxes.xyxy.cpu().numpy(), res11.boxes.conf.cpu().numpy(), res11.boxes.cls.int().cpu().numpy())
                    if res11.boxes is not None and len(res11.boxes) > 0
                    else []
                )
            ]
            polys = actor_polys_from_masks(res11, PW, PH)

            # ---- Road surface: strided SegFormer pass; keep free_mask for metrics ----
            if k % max(1, args.drivable_stride) == 0:
                cached_drivable = segformer.predict_drivable_mask(bgr)
            free_mask = subtract_actor_masks(cached_drivable, polys)
            corridor = compute_corridor_open_ratio(free_mask)
            for key in corridor_acc:
                corridor_acc[key] += corridor[key]
                clip_corridor[key] += corridor[key]

            # BEV road edges: parallel corridor fitted directly in meters
            # (image-space projection flared into a V-cone). Smoothed + held.
            road_edges_bev = bev_corridor_smoother.update(
                fit_bev_road_corridor(cached_drivable, PW, PH)
            )
            # The image-space ribbon is only needed for the "ribbon" style.
            ribbon_poly = (
                ribbon_smoother.update(fit_road_ribbon(cached_drivable))
                if road_style == "ribbon"
                else None
            )
            if road_style == "none":
                rgb_overlay = bgr.copy()
            elif road_style == "ribbon":
                # Calm geometric road envelope flowing smoothly behind vehicles.
                rgb_overlay = render_road_ribbon(bgr, ribbon_poly, alpha=args.road_alpha)
            else:
                display_mask = free_mask if road_style == "free" else cached_drivable
                if road_style == "surface":
                    # Close small interior gaps so the road surface reads as a calm, continuous ribbon.
                    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
                    display_mask = cv2.morphologyEx((display_mask > 0).astype(np.uint8), cv2.MORPH_CLOSE, kern)
                rgb_overlay = render_drivable_overlay(
                    bgr,
                    display_mask,
                    polys if args.show_actor_polys else None,
                    alpha=args.road_alpha,
                )

            # ---- Fuse (empty world list: student passes through cleanly) + ByteTrack ----
            _, packed = fuse_and_pack_detections(dets11, [], bottom_mask_y=mask_y, merge_riders=True)
            tracked = tracker.update(packed, img=bgr)

            if depth_model is not None and k % max(1, args.depth_stride) == 0:
                cached_depth = depth_model.predict_meters(bgr, min_dist_m=2.0, max_dist_m=30.0)

            active_states = []
            live_actors = []
            for trow in tracked:
                x1, y1, x2, y2 = [float(v) for v in trow[:4]]
                tid = int(trow[4])
                cname = FUSED_ID_TO_NAME.get(int(trow[6]), str(int(trow[6])))
                track_buf.update(tid, t_s, (x1, y1, x2, y2), cname)
                st = classify_track_trend(tid, track_buf.tracks[tid], PW, PH, horizon_s=0.7)
                active_states.append(st)

                cx_b = 0.5 * (x1 + x2)
                flat_lat, flat_fwd = project_ground_point(cx_b, y2, PW, PH)
                if depth_model is not None and cached_depth is not None:
                    fwd_m = sample_box_depth_m(cached_depth, (x1, y1, x2, y2), fallback_m=flat_fwd)
                    lat_m, fwd_m, proj_bev = project_depth_actor_bev(
                        cx_b, st.proj_x, fwd_m, PW, area_growth_rate=st.area_growth_rate, horizon_s=0.7)
                else:
                    lat_m, fwd_m = flat_lat, flat_fwd
                    proj_bev = project_ground_point(st.proj_x, min(PH - 1.0, st.proj_y + 0.5 * (y2 - y1)), PW, PH)

                live_actors.append(
                    {
                        "track_id": tid,
                        "cls_name": cname,
                        "motion_tag": st.motion_tag,
                        "area_growth_rate": st.area_growth_rate,
                        "lat_m": lat_m,
                        "fwd_m": fwd_m,
                        "proj_bev": proj_bev,
                    }
                )
                if args.show_boxes:
                    col = (129, 59, 255) if cname in NON_COCO_TRACK_NAMES else TAG_COLORS_BGR.get(st.motion_tag, (140, 140, 140))
                    thick = 2 if st.motion_tag in ("approaching", "crossing_in") or cname in NON_COCO_TRACK_NAMES else 1
                    cv2.rectangle(rgb_overlay, (int(x1), int(y1)), (int(x2), int(y2)), col, thick, cv2.LINE_AA)
            track_buf.prune(t_s)

            # ---- Focus direction ribbon (160x90 EMA attention) ----
            sx, sy = hm_w / float(PW), hm_h / float(PH)
            hm_states = [type(st)(**{**st.__dict__, "proj_x": st.proj_x * sx, "proj_y": st.proj_y * sy}) for st in active_states]
            ema_low = smoother.update(build_trajectory_attention_map(hm_h, hm_w, hm_states, sigma_frac=0.09))
            com_x, _ = center_of_mass(ema_low)
            focus_x_norm = float(np.clip((com_x - 0.5 * hm_w) / (0.35 * hm_w), -1.0, 1.0))

            n_dyn = sum(1 for s in active_states if s.motion_tag in ("approaching", "crossing_in"))
            t_reg = classify_traffic_regime(len(active_states), n_dyn, ego_reg)

            # ---- 360° memory + calm 3-tier warning engine + rider focus bubble ----
            all_actors = memory.update(t_s, live_actors, pan_px=pan_px, ego_regime=ego_reg)
            n_ghosts = sum(1 for a in all_actors if a.get("is_memory", False))
            focus_actors = filter_rider_focus(
                all_actors,
                max_fwd_m=args.max_fwd_m,
                max_live=args.max_live,
                max_ghosts=args.max_ghosts,
            )
            wstate = warner.update(t_s, live_actors, ego_regime=ego_reg, traffic_regime=t_reg)
            tier_counts[wstate.tier] += 1
            tier_total[wstate.tier] += 1

            n_auto = sum(1 for a in live_actors if a.get("cls_name") == "auto_rickshaw")
            auto_obs += n_auto
            auto_obs_total += n_auto
            if n_auto > 0:
                auto_frames += 1
                auto_frames_total += 1

            # ---- Directional warning bar (bottom edge of RGB feed) ----
            if wstate.tier > 0:
                bcol = (64, 175, 255) if wstate.tier == 1 else (70, 70, 255)
                seg_w = PW // 3
                s_idx = {"LEFT": 0, "CENTER": 1, "RIGHT": 2}.get(wstate.sector, 1)
                cv2.rectangle(rgb_overlay, (s_idx * seg_w, PH - 8), ((s_idx + 1) * seg_w, PH), bcol, -1)

            # ---- Pane furniture (minimal by default) ----
            if args.show_corridor_bar:
                draw_corridor_bar(rgb_overlay, corridor)
            short_sl = clip["slice"].replace("_day_or_any", "").upper()
            info = f"{short_sl}  t={t_s:4.1f}s"
            (iw, _), _ = cv2.getTextSize(info, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
            cv2.putText(rgb_overlay, info, (PW - 12 - iw, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 205, 210), 1, cv2.LINE_AA)

            hud_panel = render_surround_360_hud(
                HUD_W, PH, focus_actors, ego_reg, t_reg,
                focus_com_x_norm=focus_x_norm, warning_state=wstate,
                road_edges_bev=road_edges_bev,
            )

            canvas = np.full((OUT_H, OUT_W, 3), BG_BGR, dtype=np.uint8)
            draw_header_strip(canvas)
            canvas[HEADER_H:, :PW] = rgb_overlay
            cv2.putText(
                canvas, "RIDER FOCUS BUBBLE (ALL-STUDENT)",
                (PW + 12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (150, 225, 255), 1, cv2.LINE_AA,
            )
            canvas[HEADER_H:, PW:] = hud_panel
            writer.write(canvas)

            # Preview candidate: rich ghosts + active warning preferred
            score = wstate.tier * 20 + min(n_ghosts, 8) * 3 + len(live_actors)
            if k >= 35 and score > best_score:
                best_score = score
                best_preview = canvas.copy()

            total_frames += 1
            clip_frames += 1
            prev_gray = gray

        cap.release()
        if best_preview is not None:
            preview_rows.append(best_preview)
        clip_metrics.append(
            {
                "slice": clip["slice"],
                "video_name": clip["video_name"],
                "frames": clip_frames,
                "warning_tiers": {f"tier_{t}": int(tier_counts.get(t, 0)) for t in (0, 1, 2)},
                "auto_rickshaw": {"track_observations": auto_obs, "frames_with": auto_frames},
                "mean_corridor_open": {
                    key: round(clip_corridor[key] / max(clip_frames, 1), 3) for key in ("LEFT", "CENTER", "RIGHT")
                },
            }
        )

    elapsed_s = max(1e-6, time.perf_counter() - t_start)
    writer.release()

    if len(preview_rows) > 4:
        idx = np.linspace(0, len(preview_rows) - 1, 4).astype(int)
        preview_rows = [preview_rows[i] for i in idx]
    if preview_rows:
        cv2.imwrite(str(out_dir / "preview_grid.png"), np.vstack(preview_rows))

    summary = {
        "stack": {
            "actor_segmenter": str(student_p),
            "actor_classes": "all 10 Indian classes (classes=None)",
            "drivable_segmenter": str(drivable_p),
            "teachers_used": "none (ALL-STUDENT: zero yolo11x, zero yolov8x-worldv2)",
            "use_depth": bool(args.use_depth),
            "drivable_stride": int(args.drivable_stride),
        },
        "clips": [c["video_name"] for c in clip_metrics],
        "total_frames": int(total_frames),
        "mean_fps": round(total_frames / elapsed_s, 2),
        "warning_tiers": {f"tier_{t}": int(tier_total.get(t, 0)) for t in (0, 1, 2)},
        "auto_rickshaw": {"track_observations": int(auto_obs_total), "frames_with": int(auto_frames_total)},
        "mean_corridor_open": {key: round(corridor_acc[key] / max(total_frames, 1), 3) for key in ("LEFT", "CENTER", "RIGHT")},
        "clip_metrics": clip_metrics,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    print(f"Saved all-student demo -> {video_path}")
    print(json.dumps({k: summary[k] for k in ("total_frames", "mean_fps", "warning_tiers", "auto_rickshaw", "mean_corridor_open")}, indent=2))


if __name__ == "__main__":
    main()
