"""
Prototype demo for long-term temporal traffic-movement understanding over 10-second
held-out test windows using:
  - Rolling PyrLK multi-second ego state (stopped / steady_cruise / sustained_head_check / bump_or_shock)
  - YOLO11x + ByteTrack persistent actor trajectories (2.5 s fading trails + 0.7 s projected arrows)
  - Track-level trend tags (approaching / crossing_in / parallel / stationary / receding)
  - EMA-smoothed trajectory focus-direction heatmap (measuring stability lift vs. raw unsmoothed maps)

Outputs (under `runs/traffic_tracker_demo/`, gitignored):
  - `traffic_understanding_demo.mp4` (1280x400, 15 FPS, 30.0 s across 3 test clips)
  - `preview_grid.png` (3 rows, keyframe per clip)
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

from src.evaluation.direction_metrics import center_of_mass, pearson_cc
from src.features.ego_motion_comp import make_ego_mask
from src.features.fused_tracker import (
    FUSED_ID_TO_NAME,
    INDIAN_WORLD_PROMPTS,
    NON_COCO_TRACK_NAMES,
    fuse_and_pack_detections,
    make_bytetracker,
)
from src.features.mine_full_corpus import analyze_pyrlk_pair, resolve_raw_video_path
from src.features.traffic_dynamics import (
    EMAAttentionSmoother,
    RollingEgoState,
    TRAFFIC_ROAD_CLASSES,
    TrackBuffer,
    build_trajectory_attention_map,
    classify_track_trend,
    classify_traffic_regime,
)

TAG_COLORS_BGR = {
    "approaching": (48, 59, 255),  # red
    "crossing_in": (0, 140, 255),  # orange
    "parallel": (0, 215, 255),     # yellow
    "stationary": (170, 170, 170), # gray
    "receding": (255, 160, 60),    # blue
}

DEMO_SLICES = ("head_turn_day_or_any", "night_glare_traffic", "dense_mixed_traffic")


def pick_test_clips(candidates_path: Path) -> List[Dict]:
    rc = json.loads(candidates_path.read_text())
    picked = []
    for sl in DEMO_SLICES:
        items = [x for x in rc.get(sl, []) if x["split"] == "test"]
        if items:
            row = dict(items[0])
            row["slice"] = sl
            picked.append(row)
    return picked


def main():
    parser = argparse.ArgumentParser(description="Run 10s x 3-clip long-term traffic tracker demo.")
    parser.add_argument("--candidates", type=str, default=str(REPO_ROOT / "runs/full_mining/raft_refined_candidates.json"))
    parser.add_argument("--out-dir", type=str, default=str(REPO_ROOT / "runs/traffic_tracker_demo"))
    parser.add_argument("--clip-seconds", type=int, default=10)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--pair-step", type=int, default=2)
    parser.add_argument("--ema-alpha", type=float, default=0.35)
    parser.add_argument("--bottom-mask-frac", type=float, default=0.18)
    parser.add_argument("--conf", type=float, default=0.30)
    parser.add_argument("--trail-seconds", type=float, default=1.5)
    parser.add_argument("--max-labels", type=int, default=6, help="Draw text labels only for top-K salient actors.")
    parser.add_argument("--world-stride", type=int, default=1, help="Run YOLOWorld-X every N frames (reuse cached boxes between).")
    parser.add_argument("--heatmap-size", type=str, default="640x360", help="Trajectory heatmap grid size WxH (e.g. 160x90 for 14.7x speedup).")
    parser.add_argument("--merge-riders", action="store_true", help="Merge rider/pillion person boxes into their motorcycle/bicycle unit before tracking.")
    parser.add_argument(
        "--ego-comp-tracks",
        action="store_true",
        help="Warp TrackBuffer history by PyrLK homography so camera pan/tilt/roll does not inflate motion tags.",
    )
    parser.add_argument(
        "--fuse-indian-classes",
        action="store_true",
        help="Fuse yolov8x-worldv2 Indian classes (auto_rickshaw, handcart, cow, dog) into ByteTrack.",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    clips = pick_test_clips(Path(args.candidates))

    device = "0" if torch.cuda.is_available() else "cpu"
    weights_p = REPO_ROOT / "weights" / "teachers" / "yolo11x.pt"
    if not weights_p.exists():
        weights_p = REPO_ROOT / "data" / "yolov8n.pt"
    world_weights_p = REPO_ROOT / "weights" / "teachers" / "yolov8x-worldv2.pt"
    use_fused = bool(args.fuse_indian_classes and world_weights_p.exists())
    world_model = None
    if use_fused:
        print(f"Fusing {weights_p.name} + {world_weights_p.name} (Indian classes) on device={device}...")
        world_model = YOLOWorld(str(world_weights_p))
        world_model.set_classes(INDIAN_WORLD_PROMPTS)
    else:
        print(f"Using detector: {weights_p.name} on device={device} for {len(clips)} test clips...")

    pw, ph = 640, 360
    hm_w, hm_h = [int(v) for v in args.heatmap_size.lower().split("x")]
    header_h = 40
    out_w, out_h = pw * 2, ph + header_h
    video_path = out_dir / "traffic_understanding_demo.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (out_w, out_h))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter: {video_path}")

    n_steps = args.clip_seconds * args.fps
    ego_mask = make_ego_mask(ph, pw, bottom_frac=args.bottom_mask_frac)

    clip_metrics = []
    preview_rows = []
    raw_adj_cc_all: List[float] = []
    ema_adj_cc_all: List[float] = []
    raw_jitter_all: List[float] = []
    ema_jitter_all: List[float] = []

    for clip in clips:
        vpath = resolve_raw_video_path(clip["video_path"])
        if not vpath.exists():
            print(f"Skipping missing: {vpath}")
            continue

        # Fresh model tracker state per clip
        model = YOLO(str(weights_p))
        fused_tracker = make_bytetracker(frame_rate=args.fps) if use_fused else None
        ego_state = RollingEgoState(window_size=15)
        track_buf = TrackBuffer(max_age_s=args.trail_seconds)
        smoother = EMAAttentionSmoother(alpha=args.ema_alpha)

        cap = cv2.VideoCapture(str(vpath))
        total_raw = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        peak = int(clip.get("raft_peak_frame", total_raw // 2))
        span = n_steps * args.pair_step
        start = max(5, min(peak - span // 2, total_raw - span - args.pair_step - 5))
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(start))

        ok, prev_bgr_full = cap.read()
        if not ok:
            cap.release()
            continue
        prev_bgr = cv2.resize(prev_bgr_full, (pw, ph))
        prev_gray = cv2.cvtColor(prev_bgr, cv2.COLOR_BGR2GRAY)

        ego_counts = Counter()
        traffic_counts = Counter()
        tag_counts = Counter()
        class_counts = Counter()
        unique_tracks = set()
        raw_prev_map = ema_prev_map = None
        raw_prev_com = ema_prev_com = None
        cached_detsw: List[Dict] = []
        best_preview = None
        best_preview_score = -1

        print(f"Tracking [{clip['slice']:20s}] {clip['video_name'][:28]} (test) frames {start}..{start + span}...")

        for k in range(n_steps):
            t_s = k / float(args.fps)
            ok2, next_bgr_full = False, None
            for _ in range(args.pair_step):
                ok2, next_bgr_full = cap.read()
                if not ok2:
                    break
            if not ok2 or next_bgr_full is None:
                break

            bgr = cv2.resize(next_bgr_full, (pw, ph))
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

            # 1. Multi-second rolling PyrLK ego behavior
            lk = analyze_pyrlk_pair(prev_gray, gray, ego_mask, return_H=args.ego_comp_tracks)
            if lk is not None:
                ego_reg = ego_state.update(lk["pan_px"], lk["tilt_px"], lk["roll_deg"], lk["raw_mag"], lk["f_inl"])
                if args.ego_comp_tracks and lk.get("h_inl", 0.0) >= 0.25 and "H" in lk:
                    track_buf.apply_ego_homography(lk["H"])
            else:
                ego_reg = ego_state.regime()
            ego_counts[ego_reg] += 1

            # 2. ByteTrack persistent actor trajectories
            active_states = []
            mask_y = int(ph * (1.0 - args.bottom_mask_frac))
            if use_fused and world_model is not None and fused_tracker is not None:
                res11 = model.predict(
                    bgr,
                    classes=list(TRAFFIC_ROAD_CLASSES),
                    conf=min(args.conf, 0.25),
                    imgsz=640,
                    device=device,
                    half=(device != "cpu"),
                    verbose=False,
                )[0]
                if k % max(1, args.world_stride) == 0:
                    resw = world_model.predict(
                        bgr,
                        conf=0.25,
                        imgsz=640,
                        device=device,
                        half=(device != "cpu"),
                        verbose=False,
                    )[0]
                    cached_detsw = []
                    if resw.boxes is not None and len(resw.boxes) > 0:
                        for b, c, cid in zip(
                            resw.boxes.xyxy.cpu().numpy(),
                            resw.boxes.conf.cpu().numpy(),
                            resw.boxes.cls.int().cpu().numpy(),
                        ):
                            cached_detsw.append({"class": str(world_model.names[int(cid)]), "conf": float(c), "xyxy": [float(v) for v in b]})
                detsw = cached_detsw
                dets11 = []
                if res11.boxes is not None and len(res11.boxes) > 0:
                    for b, c, cid in zip(
                        res11.boxes.xyxy.cpu().numpy(),
                        res11.boxes.conf.cpu().numpy(),
                        res11.boxes.cls.int().cpu().numpy(),
                    ):
                        dets11.append({"class": str(model.names[int(cid)]), "conf": float(c), "xyxy": [float(v) for v in b]})
                _, packed_boxes = fuse_and_pack_detections(
                    dets11, detsw, bottom_mask_y=mask_y, merge_riders=args.merge_riders
                )
                tracked = fused_tracker.update(packed_boxes, img=bgr)
                # tracked rows: [x1, y1, x2, y2, track_id, score, cls_id, idx]
                for row in tracked:
                    x1, y1, x2, y2 = [float(v) for v in row[:4]]
                    tid_i = int(row[4])
                    cid_i = int(row[6])
                    cname = FUSED_ID_TO_NAME.get(cid_i, str(cid_i))
                    track_buf.update(tid_i, t_s, (x1, y1, x2, y2), cname)
                    unique_tracks.add(tid_i)
                    class_counts[cname] += 1
                    st = classify_track_trend(tid_i, track_buf.tracks[tid_i], pw, ph, horizon_s=0.7)
                    active_states.append(st)
                    tag_counts[st.motion_tag] += 1
            else:
                res = model.track(
                    bgr,
                    persist=True,
                    tracker="bytetrack.yaml",
                    classes=list(TRAFFIC_ROAD_CLASSES),
                    conf=args.conf,
                    imgsz=640,
                    device=device,
                    half=(device != "cpu"),
                    verbose=False,
                )[0]
                if res.boxes is not None and res.boxes.id is not None and len(res.boxes) > 0:
                    xyxys = res.boxes.xyxy.cpu().numpy()
                    ids = res.boxes.id.int().cpu().numpy()
                    clss = res.boxes.cls.int().cpu().numpy()
                    for xyxy, tid, cid in zip(xyxys, ids, clss):
                        x1, y1, x2, y2 = [float(v) for v in xyxy]
                        if y1 >= mask_y:
                            continue
                        tid_i = int(tid)
                        cname = str(model.names[int(cid)])
                        track_buf.update(tid_i, t_s, (x1, y1, x2, y2), cname)
                        unique_tracks.add(tid_i)
                        class_counts[cname] += 1
                        st = classify_track_trend(tid_i, track_buf.tracks[tid_i], pw, ph, horizon_s=0.7)
                        active_states.append(st)
                        tag_counts[st.motion_tag] += 1
            track_buf.prune(t_s)

            n_dyn = sum(1 for s in active_states if s.motion_tag in ("approaching", "crossing_in"))
            t_reg = classify_traffic_regime(len(active_states), n_dyn, ego_reg)
            traffic_counts[t_reg] += 1

            # 3. Trajectory-driven focus-direction heatmap (raw vs EMA-smoothed)
            if (hm_w, hm_h) != (pw, ph):
                sx_hm, sy_hm = hm_w / float(pw), hm_h / float(ph)
                hm_states = [
                    type(st)(
                        **{
                            **st.__dict__,
                            "proj_x": st.proj_x * sx_hm,
                            "proj_y": st.proj_y * sy_hm,
                        }
                    )
                    for st in active_states
                ]
                raw_low = build_trajectory_attention_map(hm_h, hm_w, hm_states, sigma_frac=0.09)
                ema_low = smoother.update(raw_low)
                raw_map = cv2.resize(raw_low, (pw, ph), interpolation=cv2.INTER_LINEAR)
                ema_map = cv2.resize(ema_low, (pw, ph), interpolation=cv2.INTER_LINEAR)
            else:
                raw_map = build_trajectory_attention_map(ph, pw, active_states, sigma_frac=0.09)
                ema_map = smoother.update(raw_map)

            raw_com = center_of_mass(raw_map)
            ema_com = center_of_mass(ema_map)
            if raw_prev_map is not None:
                raw_adj_cc_all.append(pearson_cc(raw_prev_map, raw_map))
                ema_adj_cc_all.append(pearson_cc(ema_prev_map, ema_map))
                raw_jitter_all.append(float(np.hypot(raw_com[0] - raw_prev_com[0], raw_com[1] - raw_prev_com[1])))
                ema_jitter_all.append(float(np.hypot(ema_com[0] - ema_prev_com[0], ema_com[1] - ema_prev_com[1])))
            raw_prev_map, ema_prev_map = raw_map, ema_map
            raw_prev_com, ema_prev_com = raw_com, ema_com

            # Render Left Pane: RGB + trails + projected arrows + motion tags
            p_left = bgr.copy()
            ov = p_left.copy()
            cv2.rectangle(ov, (0, mask_y), (pw, ph), (0, 0, 0), -1)
            cv2.addWeighted(ov, 0.5, p_left, 0.5, 0, p_left)

            # Choose top-K most salient tracks for readable text labels
            ranked_label_ids = {
                s.track_id
                for s in sorted(
                    active_states,
                    key=lambda x: (
                        x.motion_tag in ("approaching", "crossing_in"),
                        x.cls_name in NON_COCO_TRACK_NAMES,
                        x.salience,
                    ),
                    reverse=True,
                )[: max(0, args.max_labels)]
            }

            for st in active_states:
                col = (129, 59, 255) if st.cls_name in NON_COCO_TRACK_NAMES else TAG_COLORS_BGR.get(st.motion_tag, (200, 200, 200))
                trail = track_buf.trail_xy(st.track_id)
                if len(trail) >= 2:
                    pts = np.array([[int(px), int(py)] for px, py in trail], dtype=np.int32)
                    cv2.polylines(p_left, [pts], isClosed=False, color=col, thickness=2, lineType=cv2.LINE_AA)
                cv2.circle(p_left, (int(st.cx), int(st.cy)), 3, col, -1)
                if st.motion_tag in ("approaching", "crossing_in", "parallel"):
                    cv2.arrowedLine(
                        p_left,
                        (int(st.cx), int(st.cy)),
                        (int(st.proj_x), int(st.proj_y)),
                        col,
                        2,
                        tipLength=0.25,
                    )
                if st.track_id in ranked_label_ids:
                    label_txt = f"#{st.track_id} {st.cls_name[:4]}:{st.motion_tag[:5]}"
                    tx, ty = int(st.cx) - 20, max(16, int(st.cy) - 8)
                    cv2.putText(p_left, label_txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (0, 0, 0), 3, cv2.LINE_AA)
                    cv2.putText(p_left, label_txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.39, col, 1, cv2.LINE_AA)

            # Render Right Pane: EMA-smoothed trajectory focus-direction heatmap
            hm_norm = np.clip(ema_map / max(float(ema_map.max()), 1e-8) * 255.0, 0, 255).astype(np.uint8)
            hm_col = cv2.applyColorMap(hm_norm, cv2.COLORMAP_INFERNO)
            p_right = cv2.addWeighted(bgr, 0.50, hm_col, 0.50, 0)
            cv2.drawMarker(p_right, (int(ema_com[0]), int(ema_com[1])), (255, 220, 0), cv2.MARKER_CROSS, 18, 2)
            cv2.rectangle(p_right, (0, 0), (pw, 24), (20, 20, 24), -1)
            cv2.putText(
                p_right,
                f"EMA Focus Direction (alpha={args.ema_alpha}) | red=approaching orange=crossing",
                (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255, 255, 255), 1, cv2.LINE_AA,
            )

            canvas = np.zeros((out_h, out_w, 3), dtype=np.uint8)
            cv2.rectangle(canvas, (0, 0), (out_w, header_h), (24, 24, 28), -1)
            short_sl = clip["slice"].replace("_day_or_any", "").upper()
            banner = (
                f"[{short_sl}] t={t_s:4.1f}s | EGO: {ego_reg.upper()} | "
                f"TRAFFIC: {t_reg.upper()} | tracks={len(active_states)} (closing/crossing={n_dyn})"
            )
            cv2.putText(canvas, banner, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (120, 235, 180), 1, cv2.LINE_AA)
            canvas[header_h:, 0:pw] = p_left
            canvas[header_h:, pw:] = p_right
            writer.write(canvas)

            # Save most informative mid-clip frame for preview grid (after >=1 s warm trail)
            if k >= 20 and n_dyn * 3 + len(active_states) > best_preview_score:
                best_preview_score = n_dyn * 3 + len(active_states)
                best_preview = canvas.copy()

            prev_gray = gray

        cap.release()
        if best_preview is not None:
            preview_rows.append(best_preview)

        clip_metrics.append(
            {
                "slice": clip["slice"],
                "video_name": clip["video_name"],
                "unique_track_ids": len(unique_tracks),
                "class_counts": dict(class_counts.most_common()),
                "ego_regimes": dict(ego_counts),
                "traffic_regimes": dict(traffic_counts),
                "motion_tags": dict(tag_counts),
            }
        )

    writer.release()

    if preview_rows:
        grid_p = out_dir / "preview_grid.png"
        cv2.imwrite(str(grid_p), np.vstack(preview_rows))
        print(f"Saved preview grid -> {grid_p}")

    summary = {
        "n_clips": len(clip_metrics),
        "detector": f"{weights_p.name}+{world_weights_p.name}" if use_fused else weights_p.name,
        "fuse_indian_classes": use_fused,
        "ego_comp_tracks": bool(args.ego_comp_tracks),
        "merge_riders": bool(args.merge_riders),
        "world_stride": int(args.world_stride),
        "heatmap_size": f"{hm_w}x{hm_h}",
        "trail_seconds": args.trail_seconds,
        "max_labels": args.max_labels,
        "ema_alpha": args.ema_alpha,
        "temporal_stability": {
            "raw_mean_adj_cc": round(float(np.mean(raw_adj_cc_all)), 4) if raw_adj_cc_all else None,
            "ema_mean_adj_cc": round(float(np.mean(ema_adj_cc_all)), 4) if ema_adj_cc_all else None,
            "raw_mean_com_jitter_px": round(float(np.mean(raw_jitter_all)), 2) if raw_jitter_all else None,
            "ema_mean_com_jitter_px": round(float(np.mean(ema_jitter_all)), 2) if ema_jitter_all else None,
        },
        "clips": clip_metrics,
    }
    json_p = out_dir / "metrics.json"
    json_p.write_text(json.dumps(summary, indent=2))
    print(f"Saved demo video -> {video_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
