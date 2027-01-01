"""
Render long, privacy-blurred 2x2 portfolio showcase videos (H.264 `+faststart`
for smooth Google Drive streaming) displaying ALL visualization modes together:
  - Top-Left:     Helmet-Cam RGB (merged rider+bike units, faces & plates BLURRED)
  - Top-Right:    EMA Focus-Direction Heatmap (`160x90`, smooth Inferno overlay)
  - Bottom-Left:  Fast Flat-Ground Tesla-Style BEV (`53.9 FPS` mode)
  - Bottom-Right: 360° Rider Focus Bubble (`Depth Anything V2`, <=15m, Top-6+5G, 3-tier warnings)

Also saves 4 individual 30-second H.264 clips + 1 combined 2-minute showcase reel
under `runs/portfolio_showcase_blurred/` (gitignored).
"""

import argparse
import json
import subprocess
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
from src.features.privacy_blur import FacePlateAnonymizer, anchored_privacy_boxes, blur_boxes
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
from src.visualization.bev_renderer import (
    TAG_COLORS_BGR,
    project_ground_point,
    render_surround_360_hud,
    render_tesla_bev_panel,
)
from src.utils.io import resolve_ffmpeg_bin

DEMO_SLICES = ("steady_day", "head_turn_day_or_any", "night_glare_traffic", "dense_mixed_traffic")


def _open_h264_writer(out_path: Path, width: int, height: int, fps: int):
    cmd = [
        resolve_ffmpeg_bin(),
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-crf",
        "23",
        "-preset",
        "fast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out_path),
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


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
    parser = argparse.ArgumentParser(description="Render long privacy-blurred 2x2 portfolio showcase videos.")
    parser.add_argument("--candidates", type=str, default=str(REPO_ROOT / "runs/full_mining/raft_refined_candidates.json"))
    parser.add_argument("--out-dir", type=str, default=str(REPO_ROOT / "runs/portfolio_showcase_blurred"))
    parser.add_argument("--n-clips", type=int, default=4)
    parser.add_argument("--clip-seconds", type=int, default=30)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--pair-step", type=int, default=2)
    parser.add_argument("--world-stride", type=int, default=3)
    parser.add_argument("--depth-stride", type=int, default=3)
    parser.add_argument("--privacy-stride", type=int, default=1, help="Run privacy anonymizer every N frames.")
    parser.add_argument("--no-blur", action="store_true")
    parser.add_argument(
        "--privacy-world",
        action="store_true",
        help=(
            "Enable world-model face/plate blur by reusing the already loaded "
            "YOLOWorld instance (no second YOLOWorld-X load)."
        ),
    )
    parser.add_argument("--ema-alpha", type=float, default=0.35)
    parser.add_argument("--bottom-mask-frac", type=float, default=0.18)
    args = parser.parse_args()

    resolve_ffmpeg_bin()  # fail fast if no usable ffmpeg binary is available

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    clips = pick_test_clips(Path(args.candidates), n_clips=args.n_clips)

    device = 0 if torch.cuda.is_available() else "cpu"
    use_half = device != "cpu"
    yolo11x_p = REPO_ROOT / "weights/teachers/yolo11x.pt"
    world_p = REPO_ROOT / "weights/teachers/yolov8x-worldv2.pt"

    world_model = YOLOWorld(str(world_p))
    world_model.set_classes(INDIAN_WORLD_PROMPTS)
    depth_model = DepthAnythingEstimator(device="cuda" if use_half else "cpu")
    anonymizer = None
    if not args.no_blur:
        if args.privacy_world:
            # Reuse the already-loaded YOLOWorld instance for face/plate blur
            # (no second YOLOWorld-X load; zero extra VRAM/weights).
            anonymizer = FacePlateAnonymizer(
                use_world=True,
                world_weights=str(world_p),
                world_model=world_model,
                device="cuda" if use_half else "cpu",
            )
        else:
            # Default: Haar-only privacy blur (zero neural-network overhead).
            anonymizer = FacePlateAnonymizer(use_world=False)

    # Load YOLO once per process (dedupe: reused across every clip)
    model = YOLO(str(yolo11x_p))

    # 2x2 grid: each pane 640x360 with 28px label strip -> 1280x776 total
    pw, ph = 640, 360
    hdr_h = 28
    out_w, out_h = pw * 2, (ph + hdr_h) * 2
    hm_w, hm_h = 160, 90
    n_steps = args.clip_seconds * args.fps
    ego_mask = make_ego_mask(ph, pw, bottom_frac=args.bottom_mask_frac)
    mask_y = int(ph * (1.0 - args.bottom_mask_frac))

    reel_path = out_dir / "full_showcase_2x2_blurred.mp4"
    reel_proc = _open_h264_writer(reel_path, out_w, out_h, args.fps)

    summary_clips = []
    preview_frames = []

    for ci, clip in enumerate(clips, start=1):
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

        short_sl = clip["slice"].replace("_day_or_any", "")
        clip_out_p = out_dir / f"showcase_{ci:02d}_{short_sl}_blurred.mp4"
        clip_proc = _open_h264_writer(clip_out_p, out_w, out_h, args.fps)

        cached_detsw: List[Dict] = []
        cached_depth: np.ndarray = np.full((ph, pw), 12.0, dtype=np.float32)
        cached_priv_boxes = []
        total_blurs = 0
        tier_counts = Counter()
        frames_written = 0
        mid_preview = None

        print(f"Showcase {ci}/{len(clips)} [{short_sl:14s}] frames {start}..{start + span} ({args.clip_seconds}s)...", flush=True)
        for k in range(n_steps):
            t_s = k / float(args.fps)
            ok2, next_full = False, None
            for _ in range(args.pair_step):
                ok2, next_full = cap.read()
                if not ok2:
                    break
            if not ok2 or next_full is None:
                break

            bgr_raw = cv2.resize(next_full, (pw, ph))
            gray = cv2.cvtColor(bgr_raw, cv2.COLOR_BGR2GRAY)

            # 2. Ego motion + PyrLK homography warp (on unblurred frame for clean features)
            lk = analyze_pyrlk_pair(prev_gray, gray, ego_mask, return_H=True)
            pan_px = 0.0
            if lk is not None:
                pan_px = float(lk["pan_px"])
                ego_reg = ego_state.update(lk["pan_px"], lk["tilt_px"], lk["roll_deg"], lk["raw_mag"], lk["f_inl"])
                if lk.get("h_inl", 0.0) >= 0.25 and "H" in lk:
                    track_buf.apply_ego_homography(lk["H"])
            else:
                ego_reg = ego_state.regime()

            # 3. Fused YOLO11x + YOLOWorld-X (stride-3) + rider merging -> ByteTrack
            res11 = model.predict(
                bgr_raw, classes=list(TRAFFIC_ROAD_CLASSES), conf=0.25, imgsz=640,
                device=device, half=use_half, verbose=False,
            )[0]
            if k % max(1, args.world_stride) == 0:
                resw = world_model.predict(
                    bgr_raw, conf=0.25, imgsz=640, device=device, half=use_half, verbose=False,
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
            tracked = tracker.update(packed, img=bgr_raw)

            # 3b. Multi-layer privacy blur (Haar + YOLOWorld-X + tracked-actor head/plate bands)
            if anonymizer is not None:
                if k % max(1, args.privacy_stride) == 0:
                    cached_priv_boxes = anonymizer.detect_privacy_boxes(bgr_raw, conf=0.08)
                tracked_for_blur = [
                    {"class": FUSED_ID_TO_NAME.get(int(tr[6]), ""), "xyxy": [float(v) for v in tr[:4]]}
                    for tr in tracked
                ]
                all_blur_boxes = list(cached_priv_boxes) + anchored_privacy_boxes(tracked_for_blur)
                bgr_disp, n_b = blur_boxes(bgr_raw, all_blur_boxes)
                total_blurs += n_b
            else:
                bgr_disp = bgr_raw.copy()

            if k % max(1, args.depth_stride) == 0:
                cached_depth = depth_model.predict_meters(bgr_raw, min_dist_m=2.0, max_dist_m=30.0)

            active_states = []
            flat_actors = []
            depth_actors = []
            pane_rgb = bgr_disp.copy()

            for trow in tracked:
                x1, y1, x2, y2 = [float(v) for v in trow[:4]]
                tid = int(trow[4])
                cname = FUSED_ID_TO_NAME.get(int(trow[6]), str(int(trow[6])))
                track_buf.update(tid, t_s, (x1, y1, x2, y2), cname)
                st = classify_track_trend(tid, track_buf.tracks[tid], pw, ph, horizon_s=0.7)
                active_states.append(st)

                cx_b = 0.5 * (x1 + x2)
                half_h = 0.5 * (y2 - y1)
                lat_f, fwd_f = project_ground_point(cx_b, y2, pw, ph)
                proj_f = project_ground_point(st.proj_x, min(ph - 1.0, st.proj_y + half_h), pw, ph)
                trail_f = [project_ground_point(tx, min(ph - 1.0, ty + half_h), pw, ph) for tx, ty in track_buf.trail_xy(tid)[-8:]]
                flat_actors.append(
                    {"track_id": tid, "cls_name": cname, "motion_tag": st.motion_tag, "lat_m": lat_f, "fwd_m": fwd_f, "trail_bev": trail_f, "proj_bev": proj_f}
                )

                fwd_d = sample_box_depth_m(cached_depth, (x1, y1, x2, y2), fallback_m=fwd_f)
                lat_d = float(((cx_b - 0.5 * pw) / (0.5 * pw)) * fwd_d * 0.48)
                proj_d = (float(((st.proj_x - 0.5 * pw) / (0.5 * pw)) * fwd_d * 0.48), fwd_d)
                depth_actors.append(
                    {"track_id": tid, "cls_name": cname, "motion_tag": st.motion_tag, "area_growth_rate": st.area_growth_rate, "lat_m": lat_d, "fwd_m": fwd_d, "proj_bev": proj_d}
                )

                col = (129, 59, 255) if cname in NON_COCO_TRACK_NAMES else TAG_COLORS_BGR.get(st.motion_tag, (140, 140, 140))
                thick = 2 if st.motion_tag in ("approaching", "crossing_in") or cname in NON_COCO_TRACK_NAMES else 1
                cv2.rectangle(pane_rgb, (int(x1), int(y1)), (int(x2), int(y2)), col, thick, cv2.LINE_AA)
            track_buf.prune(t_s)

            # 4. EMA focus-direction heatmap (160x90 upsampled)
            sx, sy = hm_w / float(pw), hm_h / float(ph)
            hm_states = [type(st)(**{**st.__dict__, "proj_x": st.proj_x * sx, "proj_y": st.proj_y * sy}) for st in active_states]
            ema_low = smoother.update(build_trajectory_attention_map(hm_h, hm_w, hm_states, sigma_frac=0.09))
            com_x, _ = center_of_mass(ema_low)
            focus_x_norm = float(np.clip((com_x - 0.5 * hm_w) / (0.35 * hm_w), -1.0, 1.0))
            ema_up = cv2.resize(ema_low, (pw, ph), interpolation=cv2.INTER_LINEAR)
            hm_u8 = np.clip(ema_up / max(float(ema_up.max()), 1e-8) * 255.0, 0, 255).astype(np.uint8)
            pane_hm = cv2.addWeighted(bgr_disp, 0.48, cv2.applyColorMap(hm_u8, cv2.COLORMAP_INFERNO), 0.52, 0)

            n_dyn = sum(1 for s in active_states if s.motion_tag in ("approaching", "crossing_in"))
            t_reg = classify_traffic_regime(len(active_states), n_dyn, ego_reg)

            # 5. Fast BEV + 360 Focus Bubble + Calm 3-tier warnings
            all_360 = memory.update(t_s, depth_actors, pan_px=pan_px, ego_regime=ego_reg)
            focus_360 = filter_rider_focus(all_360, max_fwd_m=15.0, max_live=6, max_ghosts=5)
            wstate = warner.update(t_s, depth_actors, ego_regime=ego_reg, traffic_regime=t_reg)
            tier_counts[wstate.tier] += 1

            pane_bev_fast = render_tesla_bev_panel(
                pw, ph, flat_actors, ego_reg, t_reg, focus_com_x_norm=focus_x_norm,
                badge_text="FAST FLAT-GROUND BEV (53.9 FPS MODE)",
            )
            pane_360_focus = render_surround_360_hud(
                pw, ph, focus_360, ego_reg, t_reg, focus_com_x_norm=focus_x_norm,
                warning_state=wstate, max_fwd_m=18.0, max_rear_m=7.0, max_lat_m=8.0,
            )

            # Assemble crisp 2x2 canvas
            canvas = np.full((out_h, out_w, 3), (20, 16, 14), dtype=np.uint8)
            titles = [
                (0, 0, f"1. HELMET-CAM RGB ({short_sl.upper()}, t={t_s:4.1f}s) | PRIVACY BLURRED", (230, 232, 235)),
                (pw, 0, "2. EMA FOCUS-DIRECTION HEATMAP (160x90)", (255, 210, 110)),
                (0, ph + hdr_h, "3. FAST SURROUND BEV (FLAT-GROUND, MERGED UNITS)", (170, 230, 190)),
                (pw, ph + hdr_h, "4. 360 RIDER FOCUS BUBBLE (DEPTH V2 + 3-TIER WARNINGS)", (150, 220, 255)),
            ]
            for tx, ty, txt, tcol in titles:
                cv2.rectangle(canvas, (tx, ty), (tx + pw, ty + hdr_h), (26, 22, 20), -1)
                cv2.putText(canvas, txt, (tx + 10, ty + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.44, tcol, 1, cv2.LINE_AA)

            canvas[hdr_h : hdr_h + ph, 0:pw] = pane_rgb
            canvas[hdr_h : hdr_h + ph, pw : pw * 2] = pane_hm
            canvas[hdr_h * 2 + ph :, 0:pw] = pane_bev_fast
            canvas[hdr_h * 2 + ph :, pw : pw * 2] = pane_360_focus

            raw_bytes = canvas.tobytes()
            clip_proc.stdin.write(raw_bytes)
            reel_proc.stdin.write(raw_bytes)
            frames_written += 1

            if k == n_steps // 2:
                mid_preview = canvas.copy()

            prev_gray = gray

        cap.release()
        clip_proc.stdin.close()
        clip_proc.wait()
        if mid_preview is not None:
            preview_frames.append(mid_preview)

        summary_clips.append(
            {
                "clip": clip_out_p.name,
                "slice": clip["slice"],
                "frames": frames_written,
                "duration_s": round(frames_written / float(args.fps), 1),
                "total_privacy_blurs": int(total_blurs),
                "mean_blurs_per_frame": round(total_blurs / max(frames_written, 1), 2),
                "warning_tiers": {f"tier_{k}": int(v) for k, v in sorted(tier_counts.items())},
            }
        )

    reel_proc.stdin.close()
    reel_proc.wait()
    if preview_frames:
        # Save clip 2 (head_turn with auto-rickshaws) as representative 2x2 snapshot
        rep = preview_frames[min(1, len(preview_frames) - 1)]
        cv2.imwrite(str(out_dir / "showcase_preview.png"), rep)

    (out_dir / "metrics.json").write_text(json.dumps({"reel": reel_path.name, "clips": summary_clips}, indent=2))
    print(f"\nSaved full 2x2 showcase reel -> {reel_path}")
    print(json.dumps({"clips": summary_clips}, indent=2))


if __name__ == "__main__":
    main()
