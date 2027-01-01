"""
Render a 60-second (4 x 15 s) approximate 360-degree Rider Surround HUD demo with:
  - Processing-level rider+two-wheeler merging (`--merge-riders`)
  - Fused `YOLO11x + yolov8x-worldv2` (`--world-stride 3`) -> ByteTrack
  - `Depth Anything V2 Small` pseudo-metric depth (`--depth-stride 2`)
  - `SurroundMemory360` (decaying side/rear ghosts rotated by PyrLK head-yaw)
  - `WarningEngine` (calm 3-tier directional warnings with hysteresis & cooldown)

Outputs (under `runs/surround_360_demo/`, gitignored):
  - `surround_360_demo.mp4`
  - `preview_grid.png`
  - `metrics.json`
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import torch
from ultralytics import YOLO, YOLOWorld

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.direction_metrics import center_of_mass
from src.features.ego_motion_comp import make_ego_mask
from src.features.fused_tracker import (
    FUSED_ID_TO_NAME,
    INDIAN_WORLD_PROMPTS,
    NON_COCO_TRACK_NAMES,
    fuse_and_pack_detections,
    make_bytetracker,
)
from src.features.mine_full_corpus import analyze_pyrlk_pair, resolve_raw_video_path
from src.features.monocular_depth import DepthAnythingEstimator, sample_box_depth_m
from src.features.surround_memory import SurroundMemory360, WarningEngine, filter_rider_focus
from src.features.traffic_dynamics import (
    EMAAttentionSmoother,
    RollingEgoState,
    TRAFFIC_ROAD_CLASSES,
    TrackBuffer,
    build_trajectory_attention_map,
    classify_track_trend,
    classify_traffic_regime,
)
from src.visualization.bev_renderer import TAG_COLORS_BGR, project_ground_point, render_surround_360_hud

DEMO_SLICES = ("steady_day", "head_turn_day_or_any", "night_glare_traffic", "dense_mixed_traffic")


def pick_test_clips(candidates_path: Path, n_clips: int = 4) -> List[Dict]:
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Render 360-degree approximate Rider Surround HUD with 3-tier warnings.")
    parser.add_argument("--candidates", type=str, default=str(REPO_ROOT / "runs/full_mining/raft_refined_candidates.json"))
    parser.add_argument("--out-dir", type=str, default=str(REPO_ROOT / "runs/surround_360_demo"))
    parser.add_argument("--n-clips", type=int, default=4)
    parser.add_argument("--clip-seconds", type=int, default=15)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--pair-step", type=int, default=2)
    parser.add_argument("--world-stride", type=int, default=3)
    parser.add_argument("--depth-stride", type=int, default=2)
    parser.add_argument("--no-depth", action="store_true")
    parser.add_argument("--compare-focus", action="store_true", help="3-pane view: RGB | Full 360 | Rider Focus Bubble (top-6 live, <=15m, <=5 ghosts).")
    parser.add_argument("--max-fwd-m", type=float, default=15.0, help="Focus bubble forward range (m).")
    parser.add_argument("--max-live", type=int, default=6, help="Focus bubble max live actors.")
    parser.add_argument("--max-ghosts", type=int, default=5, help="Focus bubble max memory ghosts.")
    parser.add_argument("--ema-alpha", type=float, default=0.35)
    parser.add_argument("--bottom-mask-frac", type=float, default=0.18)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    clips = pick_test_clips(Path(args.candidates), n_clips=args.n_clips)

    device = 0 if torch.cuda.is_available() else "cpu"
    use_half = device != "cpu"
    depth_model = None if args.no_depth else DepthAnythingEstimator(device="cuda" if use_half else "cpu")

    yolo11x_p = REPO_ROOT / "weights/teachers/yolo11x.pt"
    world_p = REPO_ROOT / "weights/teachers/yolov8x-worldv2.pt"
    world_model = YOLOWorld(str(world_p))
    world_model.set_classes(INDIAN_WORLD_PROMPTS)

    # Load YOLO once per process (dedupe: reused across every clip)
    model = YOLO(str(yolo11x_p))

    pw, ph = 640, 360
    hud_w = 460 if args.compare_focus else 540
    header_h = 36
    out_w = (pw + hud_w * 2) if args.compare_focus else (pw + hud_w)
    out_h = ph + header_h
    video_path = out_dir / "surround_360_demo.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (out_w, out_h))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter: {video_path}")

    n_steps = args.clip_seconds * args.fps
    hm_w, hm_h = 160, 90
    ego_mask = make_ego_mask(ph, pw, bottom_frac=args.bottom_mask_frac)
    mask_y = int(ph * (1.0 - args.bottom_mask_frac))

    clip_metrics = []
    preview_rows = []

    for clip in clips:
        vpath = resolve_raw_video_path(clip["video_path"])
        if not vpath.exists():
            continue

        tracker = make_bytetracker(frame_rate=args.fps)
        ego_state = RollingEgoState(window_size=15)
        track_buf = TrackBuffer(max_age_s=1.5)
        smoother = EMAAttentionSmoother(alpha=args.ema_alpha)
        memory = SurroundMemory360(max_age_s=3.2)
        warner = WarningEngine(persist_frames=3, cooldown_s=2.5)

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
        prev_gray = cv2.cvtColor(cv2.resize(prev_full, (pw, ph)), cv2.COLOR_BGR2GRAY)

        cached_detsw: List[Dict] = []
        cached_depth: np.ndarray = np.full((ph, pw), 12.0, dtype=np.float32)
        tier_counts = Counter()
        sector_counts = Counter()
        ghost_counts: List[int] = []
        best_preview = None
        best_score = -1

        print(f"360 [{clip['slice']:20s}] {clip['video_name'][:28]} (test) frames {start}..{start + span}...")
        for k in range(n_steps):
            t_s = k / float(args.fps)
            ok2, next_full = False, None
            for _ in range(args.pair_step):
                ok2, next_full = cap.read()
                if not ok2:
                    break
            if not ok2 or next_full is None:
                break

            bgr = cv2.resize(next_full, (pw, ph))
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

            lk = analyze_pyrlk_pair(prev_gray, gray, ego_mask, return_H=True)
            pan_px = 0.0
            if lk is not None:
                pan_px = float(lk["pan_px"])
                ego_reg = ego_state.update(lk["pan_px"], lk["tilt_px"], lk["roll_deg"], lk["raw_mag"], lk["f_inl"])
                if lk.get("h_inl", 0.0) >= 0.25 and "H" in lk:
                    track_buf.apply_ego_homography(lk["H"])
            else:
                ego_reg = ego_state.regime()

            res11 = model.predict(
                bgr, classes=list(TRAFFIC_ROAD_CLASSES), conf=0.25, imgsz=640,
                device=device, half=use_half, verbose=False,
            )[0]
            if k % max(1, args.world_stride) == 0:
                resw = world_model.predict(
                    bgr, conf=0.25, imgsz=640, device=device, half=use_half, verbose=False,
                )[0]
                cached_detsw = [
                    {"class": str(world_model.names[int(cid)]), "conf": float(c), "xyxy": [float(v) for v in b]}
                    for b, c, cid in (
                        zip(resw.boxes.xyxy.cpu().numpy(), resw.boxes.conf.cpu().numpy(), resw.boxes.cls.int().cpu().numpy())
                        if resw.boxes is not None and len(resw.boxes) > 0
                        else []
                    )
                ]
            dets11 = [
                {"class": str(model.names[int(cid)]), "conf": float(c), "xyxy": [float(v) for v in b]}
                for b, c, cid in (
                    zip(res11.boxes.xyxy.cpu().numpy(), res11.boxes.conf.cpu().numpy(), res11.boxes.cls.int().cpu().numpy())
                    if res11.boxes is not None and len(res11.boxes) > 0
                    else []
                )
            ]

            _, packed = fuse_and_pack_detections(dets11, cached_detsw, bottom_mask_y=mask_y, merge_riders=True)
            tracked = tracker.update(packed, img=bgr)

            if depth_model is not None and k % max(1, args.depth_stride) == 0:
                cached_depth = depth_model.predict_meters(bgr, min_dist_m=2.0, max_dist_m=30.0)

            active_states = []
            live_actors = []
            rgb_overlay = bgr.copy()
            for trow in tracked:
                x1, y1, x2, y2 = [float(v) for v in trow[:4]]
                tid = int(trow[4])
                cname = FUSED_ID_TO_NAME.get(int(trow[6]), str(int(trow[6])))
                track_buf.update(tid, t_s, (x1, y1, x2, y2), cname)
                st = classify_track_trend(tid, track_buf.tracks[tid], pw, ph, horizon_s=0.7)
                active_states.append(st)

                cx_b = 0.5 * (x1 + x2)
                flat_lat, flat_fwd = project_ground_point(cx_b, y2, pw, ph)
                if depth_model is not None:
                    fwd_m = sample_box_depth_m(cached_depth, (x1, y1, x2, y2), fallback_m=flat_fwd)
                    lat_m = float(((cx_b - 0.5 * pw) / (0.5 * pw)) * fwd_m * 0.48)
                    proj_lat = float(((st.proj_x - 0.5 * pw) / (0.5 * pw)) * fwd_m * 0.48)
                    proj_bev = (proj_lat, fwd_m)
                else:
                    lat_m, fwd_m = flat_lat, flat_fwd
                    proj_bev = project_ground_point(st.proj_x, min(ph - 1.0, st.proj_y + 0.5 * (y2 - y1)), pw, ph)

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
                col = (129, 59, 255) if cname in NON_COCO_TRACK_NAMES else TAG_COLORS_BGR.get(st.motion_tag, (140, 140, 140))
                thick = 2 if st.motion_tag in ("approaching", "crossing_in") or cname in NON_COCO_TRACK_NAMES else 1
                cv2.rectangle(rgb_overlay, (int(x1), int(y1)), (int(x2), int(y2)), col, thick, cv2.LINE_AA)
            track_buf.prune(t_s)

            # Focus direction ribbon (160x90 EMA)
            sx, sy = hm_w / float(pw), hm_h / float(ph)
            hm_states = [type(st)(**{**st.__dict__, "proj_x": st.proj_x * sx, "proj_y": st.proj_y * sy}) for st in active_states]
            ema_low = smoother.update(build_trajectory_attention_map(hm_h, hm_w, hm_states, sigma_frac=0.09))
            com_x, _ = center_of_mass(ema_low)
            focus_x_norm = float(np.clip((com_x - 0.5 * hm_w) / (0.35 * hm_w), -1.0, 1.0))

            n_dyn = sum(1 for s in active_states if s.motion_tag in ("approaching", "crossing_in"))
            t_reg = classify_traffic_regime(len(active_states), n_dyn, ego_reg)

            # Update 360° approximate memory + calm 3-tier warning engine
            all_actors = memory.update(t_s, live_actors, pan_px=pan_px, ego_regime=ego_reg)
            n_ghosts = sum(1 for a in all_actors if a.get("is_memory", False))
            ghost_counts.append(n_ghosts)
            focus_actors = filter_rider_focus(
                all_actors,
                max_fwd_m=args.max_fwd_m,
                max_live=args.max_live,
                max_ghosts=args.max_ghosts,
            )
            wstate = warner.update(t_s, live_actors, ego_regime=ego_reg, traffic_regime=t_reg)
            tier_counts[wstate.tier] += 1
            if wstate.tier > 0:
                sector_counts[wstate.sector] += 1

            # Subtle directional warning bar along bottom edge of RGB feed
            if wstate.tier > 0:
                bcol = (64, 175, 255) if wstate.tier == 1 else (70, 70, 255)
                seg_w = pw // 3
                s_idx = {"LEFT": 0, "CENTER": 1, "RIGHT": 2}.get(wstate.sector, 1)
                cv2.rectangle(rgb_overlay, (s_idx * seg_w, ph - 8), ((s_idx + 1) * seg_w, ph), bcol, -1)

            canvas = np.full((out_h, out_w, 3), (20, 16, 14), dtype=np.uint8)
            short_sl = clip["slice"].replace("_day_or_any", "").upper()
            cv2.putText(
                canvas,
                f"HELMET-CAM  |  {short_sl}  |  t={t_s:4.1f}s  (merged units)",
                (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (220, 224, 228), 1, cv2.LINE_AA,
            )
            canvas[header_h:, :pw] = rgb_overlay
            if args.compare_focus:
                hud_full = render_surround_360_hud(
                    hud_w, ph, all_actors, ego_reg, t_reg, focus_com_x_norm=focus_x_norm, warning_state=wstate
                )
                hud_focus = render_surround_360_hud(
                    hud_w, ph, focus_actors, ego_reg, t_reg, focus_com_x_norm=focus_x_norm,
                    warning_state=wstate, max_fwd_m=18.0, max_rear_m=7.0, max_lat_m=8.0,
                )
                cv2.putText(
                    canvas,
                    "FULL 360 (ALL ACTORS, 28m)",
                    (pw + 12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (195, 200, 208), 1, cv2.LINE_AA,
                )
                cv2.putText(
                    canvas,
                    f"RIDER FOCUS BUBBLE (<= {int(args.max_fwd_m)}m, TOP-{args.max_live}+{args.max_ghosts}G)",
                    (pw + hud_w + 12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (140, 235, 190), 1, cv2.LINE_AA,
                )
                canvas[header_h:, pw : pw + hud_w] = hud_full
                canvas[header_h:, pw + hud_w :] = hud_focus
            else:
                hud_panel = render_surround_360_hud(
                    hud_w, ph, all_actors, ego_reg, t_reg, focus_com_x_norm=focus_x_norm, warning_state=wstate
                )
                cv2.putText(
                    canvas,
                    "APPROX. 360 SURROUND + 3-TIER WARNINGS",
                    (pw + 12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (150, 225, 255), 1, cv2.LINE_AA,
                )
                canvas[header_h:, pw:] = hud_panel
            writer.write(canvas)

            # Pick frame showing rich ghosts + active warning if present
            score = wstate.tier * 20 + min(n_ghosts, 8) * 3 + len(live_actors)
            if k >= 35 and score > best_score:
                best_score = score
                best_preview = canvas.copy()

            prev_gray = gray

        cap.release()
        if best_preview is not None:
            preview_rows.append(best_preview)
        clip_metrics.append(
            {
                "slice": clip["slice"],
                "video_name": clip["video_name"],
                "frames": n_steps,
                "warning_tiers": {f"tier_{k}": int(v) for k, v in sorted(tier_counts.items())},
                "warning_sectors": dict(sector_counts),
                "mean_ghosts": round(float(np.mean(ghost_counts)), 2) if ghost_counts else 0.0,
                "max_ghosts": int(max(ghost_counts)) if ghost_counts else 0,
            }
        )

    writer.release()
    if preview_rows:
        cv2.imwrite(str(out_dir / "preview_grid.png"), np.vstack(preview_rows))
    (out_dir / "metrics.json").write_text(json.dumps({"clips": clip_metrics}, indent=2))
    print(f"Saved 360 surround demo -> {video_path}")
    print(json.dumps({"clips": clip_metrics}, indent=2))


if __name__ == "__main__":
    main()
