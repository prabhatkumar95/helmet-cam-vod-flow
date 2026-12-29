"""
Render a side-by-side Tesla-style dark-mode BEV Rider Surround HUD demo across
3 held-out `test` clips (`head_turn`, `night_glare`, `dense_mixed`) using our
fast locked pipeline:
  - Sparse PyrLK homography ego-compensation + rolling 15-frame ego state
  - Fused `YOLO11x + yolov8x-worldv2` (`--world-stride 3`) -> ByteTrack
  - Ego-compensated `TrackBuffer` trails (`1.5 s`)
  - Compact `160x90` EMA-smoothed focus-direction arc steering the ego ribbon

Outputs (under `runs/tesla_bev_demo/`, gitignored):
  - `tesla_bev_demo.mp4` (1180x400, 15 FPS, 30.0 s)
  - `preview_grid.png` (3 rows, 1 keyframe per clip)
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
from src.features.traffic_dynamics import (
    EMAAttentionSmoother,
    RollingEgoState,
    TRAFFIC_ROAD_CLASSES,
    TrackBuffer,
    build_trajectory_attention_map,
    classify_track_trend,
    classify_traffic_regime,
)
from src.visualization.bev_renderer import TAG_COLORS_BGR, project_ground_point, render_tesla_bev_panel

DEMO_SLICES = ("steady_day", "head_turn_day_or_any", "night_glare_traffic", "dense_mixed_traffic", "shake_or_bump")


def pick_test_clips(candidates_path: Path, n_clips: int = 3) -> List[Dict]:
    rc = json.loads(candidates_path.read_text())
    picked = []
    seen = set()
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
    parser = argparse.ArgumentParser(description="Render Tesla-style dark-mode BEV Rider Surround HUD demo.")
    parser.add_argument("--candidates", type=str, default=str(REPO_ROOT / "runs/full_mining/raft_refined_candidates.json"))
    parser.add_argument("--out-dir", type=str, default=str(REPO_ROOT / "runs/tesla_bev_demo"))
    parser.add_argument("--clip-seconds", type=int, default=10)
    parser.add_argument("--n-clips", type=int, default=3)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--pair-step", type=int, default=2)
    parser.add_argument("--world-stride", type=int, default=3)
    parser.add_argument("--depth-stride", type=int, default=2, help="Run Depth Anything V2 every N frames when depth enabled.")
    parser.add_argument("--use-depth", action="store_true", help="Single BEV mode using Depth Anything V2 Small.")
    parser.add_argument("--compare-depth", action="store_true", help="3-pane view: RGB | Flat-Ground BEV | Depth-Enhanced BEV.")
    parser.add_argument("--merge-riders", action="store_true", help="Merge rider/pillion person boxes into their motorcycle/bicycle unit.")
    parser.add_argument("--ema-alpha", type=float, default=0.35)
    parser.add_argument("--trail-seconds", type=float, default=1.5)
    parser.add_argument("--bottom-mask-frac", type=float, default=0.18)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    clips = pick_test_clips(Path(args.candidates), n_clips=args.n_clips)

    device = 0 if torch.cuda.is_available() else "cpu"
    use_half = device != "cpu"
    need_depth = bool(args.use_depth or args.compare_depth)
    depth_model = DepthAnythingEstimator(device="cuda" if use_half else "cpu") if need_depth else None

    yolo11x_p = REPO_ROOT / "weights/teachers/yolo11x.pt"
    world_p = REPO_ROOT / "weights/teachers/yolov8x-worldv2.pt"
    world_model = YOLOWorld(str(world_p))
    world_model.set_classes(INDIAN_WORLD_PROMPTS)

    pw, ph = 640, 360
    bev_w = 460 if args.compare_depth else 540
    header_h = 36
    out_w = (pw + bev_w * 2) if args.compare_depth else (pw + bev_w)
    out_h = ph + header_h
    video_path = out_dir / "tesla_bev_demo.mp4"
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

        model = YOLO(str(yolo11x_p))
        tracker = make_bytetracker(frame_rate=args.fps)
        ego_state = RollingEgoState(window_size=15)
        track_buf = TrackBuffer(max_age_s=args.trail_seconds)
        smoother = EMAAttentionSmoother(alpha=args.ema_alpha)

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
        cls_counts = Counter()
        ego_counts = Counter()
        traffic_counts = Counter()
        best_preview = None
        best_score = -1

        print(f"BEV [{clip['slice']:20s}] {clip['video_name'][:28]} (test) frames {start}..{start + span}...")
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

            # 1. Ego motion + homography warp
            lk = analyze_pyrlk_pair(prev_gray, gray, ego_mask, return_H=True)
            if lk is not None:
                ego_reg = ego_state.update(lk["pan_px"], lk["tilt_px"], lk["roll_deg"], lk["raw_mag"], lk["f_inl"])
                if lk.get("h_inl", 0.0) >= 0.25 and "H" in lk:
                    track_buf.apply_ego_homography(lk["H"])
            else:
                ego_reg = ego_state.regime()
            ego_counts[ego_reg] += 1

            # 2. Fused YOLO11x + YOLOWorld-X (stride-3) -> ByteTrack
            res11 = model.predict(
                bgr, classes=list(TRAFFIC_ROAD_CLASSES), conf=0.25, imgsz=640,
                device=device, half=use_half, verbose=False,
            )[0]
            if k % max(1, args.world_stride) == 0:
                resw = world_model.predict(
                    bgr, conf=0.25, imgsz=640, device=device, half=use_half, verbose=False,
                )[0]
                cached_detsw = []
                if resw.boxes is not None and len(resw.boxes) > 0:
                    for b, c, cid in zip(
                        resw.boxes.xyxy.cpu().numpy(),
                        resw.boxes.conf.cpu().numpy(),
                        resw.boxes.cls.int().cpu().numpy(),
                    ):
                        cached_detsw.append({"class": str(world_model.names[int(cid)]), "conf": float(c), "xyxy": [float(v) for v in b]})
            dets11 = []
            if res11.boxes is not None and len(res11.boxes) > 0:
                for b, c, cid in zip(
                    res11.boxes.xyxy.cpu().numpy(),
                    res11.boxes.conf.cpu().numpy(),
                    res11.boxes.cls.int().cpu().numpy(),
                ):
                    dets11.append({"class": str(model.names[int(cid)]), "conf": float(c), "xyxy": [float(v) for v in b]})

            _, packed = fuse_and_pack_detections(
                dets11, cached_detsw, bottom_mask_y=mask_y, merge_riders=args.merge_riders
            )
            tracked = tracker.update(packed, img=bgr)

            if depth_model is not None and k % max(1, args.depth_stride) == 0:
                cached_depth = depth_model.predict_meters(bgr, min_dist_m=2.0, max_dist_m=30.0)

            active_states = []
            bev_actors_flat = []
            bev_actors_depth = []
            rgb_overlay = bgr.copy()
            for trow in tracked:
                x1, y1, x2, y2 = [float(v) for v in trow[:4]]
                tid = int(trow[4])
                cname = FUSED_ID_TO_NAME.get(int(trow[6]), str(int(trow[6])))
                track_buf.update(tid, t_s, (x1, y1, x2, y2), cname)
                cls_counts[cname] += 1
                st = classify_track_trend(tid, track_buf.tracks[tid], pw, ph, horizon_s=0.7)
                active_states.append(st)

                # Project bottom-center (ground contact) + trail into approximate BEV meters (flat-ground mode)
                cx_box = 0.5 * (x1 + x2)
                lat_m, fwd_m = project_ground_point(cx_box, y2, pw, ph)
                half_h = 0.5 * (y2 - y1)
                trail_bev = [
                    project_ground_point(tx, min(ph - 1.0, ty + half_h), pw, ph)
                    for tx, ty in track_buf.trail_xy(tid)[-10:]
                ]
                proj_bev = project_ground_point(st.proj_x, min(ph - 1.0, st.proj_y + half_h), pw, ph)
                bev_actors_flat.append(
                    {
                        "cls_name": cname,
                        "motion_tag": st.motion_tag,
                        "lat_m": lat_m,
                        "fwd_m": fwd_m,
                        "trail_bev": trail_bev,
                        "proj_bev": proj_bev,
                    }
                )

                if need_depth:
                    d_fwd = sample_box_depth_m(cached_depth, (x1, y1, x2, y2), fallback_m=fwd_m)
                    xn = (cx_box - 0.5 * pw) / (0.5 * pw)
                    d_lat = float(xn * d_fwd * 0.48)
                    d_proj_xn = (st.proj_x - 0.5 * pw) / (0.5 * pw)
                    d_proj_lat = float(d_proj_xn * d_fwd * 0.48)
                    bev_actors_depth.append(
                        {
                            "cls_name": cname,
                            "motion_tag": st.motion_tag,
                            "lat_m": d_lat,
                            "fwd_m": d_fwd,
                            "trail_bev": trail_bev[-6:],
                            "proj_bev": (d_proj_lat, d_fwd),
                        }
                    )

                # Subtle clean boxes on left RGB pane (minimal clutter)
                col = (129, 59, 255) if cname in NON_COCO_TRACK_NAMES else TAG_COLORS_BGR.get(st.motion_tag, (140, 140, 140))
                thick = 2 if st.motion_tag in ("approaching", "crossing_in") or cname in NON_COCO_TRACK_NAMES else 1
                cv2.rectangle(rgb_overlay, (int(x1), int(y1)), (int(x2), int(y2)), col, thick, cv2.LINE_AA)
            track_buf.prune(t_s)

            # 3. Compact 160x90 EMA focus direction -> steer BEV ego arc
            sx, sy = hm_w / float(pw), hm_h / float(ph)
            hm_states = [
                type(st)(**{**st.__dict__, "proj_x": st.proj_x * sx, "proj_y": st.proj_y * sy})
                for st in active_states
            ]
            ema_low = smoother.update(build_trajectory_attention_map(hm_h, hm_w, hm_states, sigma_frac=0.09))
            com_x, _ = center_of_mass(ema_low)
            focus_x_norm = float(np.clip((com_x - 0.5 * hm_w) / (0.35 * hm_w), -1.0, 1.0))

            n_dyn = sum(1 for s in active_states if s.motion_tag in ("approaching", "crossing_in"))
            t_reg = classify_traffic_regime(len(active_states), n_dyn, ego_reg)
            traffic_counts[t_reg] += 1

            bev_flat = render_tesla_bev_panel(
                bev_w, ph, bev_actors_flat, ego_reg, t_reg, focus_com_x_norm=focus_x_norm,
                badge_text="FAST FLAT-GROUND BEV  |  RED:closing AMBER:crossing BLUE:receding",
            )
            bev_depth = (
                render_tesla_bev_panel(
                    bev_w, ph, bev_actors_depth, ego_reg, t_reg, focus_com_x_norm=focus_x_norm,
                    badge_text="DEPTH ANYTHING V2 BEV (APPROX. RELATIVE DEPTH)",
                )
                if need_depth
                else None
            )

            canvas = np.full((out_h, out_w, 3), (20, 16, 14), dtype=np.uint8)
            short_sl = clip["slice"].replace("_day_or_any", "").upper()
            cv2.putText(
                canvas,
                f"HELMET-CAM  |  {short_sl}  |  t={t_s:4.1f}s  (magenta=auto)",
                (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (220, 224, 228), 1, cv2.LINE_AA,
            )
            canvas[header_h:, :pw] = rgb_overlay
            if args.compare_depth and bev_depth is not None:
                cv2.putText(
                    canvas,
                    "FAST BEV (FLAT-GROUND, 53.9 FPS)",
                    (pw + 12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (175, 225, 195), 1, cv2.LINE_AA,
                )
                cv2.putText(
                    canvas,
                    "DEPTH-ENHANCED BEV (DEPTH ANYTHING V2)",
                    (pw + bev_w + 12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (150, 215, 255), 1, cv2.LINE_AA,
                )
                canvas[header_h:, pw : pw + bev_w] = bev_flat
                canvas[header_h:, pw + bev_w :] = bev_depth
            elif args.use_depth and bev_depth is not None:
                cv2.putText(
                    canvas,
                    "RIDER SURROUND BEV  (DEPTH ANYTHING V2)",
                    (pw + 12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (150, 215, 255), 1, cv2.LINE_AA,
                )
                canvas[header_h:, pw:] = bev_depth
            else:
                cv2.putText(
                    canvas,
                    "RIDER SURROUND BEV  (TESLA-STYLE HUD, APPROX. MONOCULAR)",
                    (pw + 12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (150, 225, 255), 1, cv2.LINE_AA,
                )
                canvas[header_h:, pw:] = bev_flat
            writer.write(canvas)

            # Save sharpest mid-clip frame with rich Indian-traffic activity
            score = n_dyn * 3 + sum(1 for a in bev_actors_flat if a["cls_name"] == "auto_rickshaw") * 5 + len(bev_actors_flat)
            if k >= 25 and score > best_score:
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
                "top_classes": dict(cls_counts.most_common(6)),
                "ego_regimes": dict(ego_counts),
                "traffic_regimes": dict(traffic_counts),
            }
        )

    writer.release()
    if preview_rows:
        cv2.imwrite(str(out_dir / "preview_grid.png"), np.vstack(preview_rows))
    (out_dir / "metrics.json").write_text(json.dumps({"clips": clip_metrics}, indent=2))
    print(f"Saved Tesla-style BEV demo -> {video_path}")
    print(json.dumps({"clips": clip_metrics}, indent=2))


if __name__ == "__main__":
    main()
