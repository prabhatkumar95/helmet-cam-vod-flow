"""
Build a leak-free, randomized blind A/B review bundle comparing:
  - `gazeahead_traj`:      GazeAhead + ego-compensated fused tracks (working baseline)
  - `gazeahead_traj_raft`: + reliability-gated out-of-box RAFT-Small residual

Uses 6 held-out `test` clips across all 5 stress slices (distinct from `span-01..03`
which are `val`), with identical EMA smoothing (`alpha=0.35`) and randomly swapped
left/right (`A`/`B`) labels per clip. The secret mapping is stored in `blind_key.json`
and must NOT be shown to the reviewer until after votes are collected.

Actions:
  1. `prepare`   (CPU): extract 6 x 4s (120 frames @ 30 FPS, 960x540) test clips + manifest.json
  2. `gazeahead` (GPU): run GazeAhead (16 keyframes/clip, 0.5 s forecast window) -> .npz
  3. `render`    (GPU): run fused tracker + PyrLK + RAFT-Small, randomize A/B, encode H.264 reel
"""

import argparse
import json
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

FFMPEG_BIN = Path.home() / ".local/share/cvat-rider-review/local-tools/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v9.0.2"
GAZE_CACHE = Path.home() / ".cache/rider-attention"
ASSISTED_DIR = REPO_ROOT / "runs/cvat_attention_assisted"

TARGET_W, TARGET_H = 960, 540
TARGET_FPS = 30
CLIP_FRAMES = 120
TARGET_STEP = 6
FIRST_TARGET = 30
LAST_FRAME = 119

# 6 diverse held-out test clips across all 5 stress slices
SLICE_QUOTAS = [
    ("steady_day", 1),
    ("head_turn_day_or_any", 1),
    ("shake_or_bump", 1),
    ("night_glare_traffic", 2),
    ("dense_mixed_traffic", 1),
]


def _encode_h264_bgr_frames(frames_bgr: List[np.ndarray], out_path: Path, fps: int = TARGET_FPS) -> None:
    if not frames_bgr:
        raise ValueError(f"No frames to encode for {out_path}")
    h, w = frames_bgr[0].shape[:2]
    cmd = [
        str(FFMPEG_BIN),
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{w}x{h}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out_path),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for fr in frames_bgr:
            proc.stdin.write(fr.tobytes())
        proc.stdin.close()
        rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed ({rc}) for {out_path}")


def _target_frames() -> List[int]:
    frames = list(range(FIRST_TARGET, LAST_FRAME, TARGET_STEP))
    if frames[-1] != LAST_FRAME:
        frames.append(LAST_FRAME)
    return frames


def select_test_clips(candidates_path: Path) -> List[Dict]:
    from src.features.mine_full_corpus import resolve_raw_video_path

    rc = json.loads(candidates_path.read_text())
    picked: List[Dict] = []
    seen_videos = set()
    for sl, quota in SLICE_QUOTAS:
        items = [x for x in rc.get(sl, []) if x.get("split") == "test" and x["video_name"] not in seen_videos]
        count = 0
        for row in items:
            if count >= quota:
                break
            vpath = resolve_raw_video_path(row["video_path"])
            if not vpath.exists():
                continue
            item = dict(row)
            item["slice"] = sl
            item["resolved_path"] = str(vpath)
            picked.append(item)
            seen_videos.add(row["video_name"])
            count += 1
    return picked


def do_prepare(args) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    clips = select_test_clips(Path(args.candidates))
    if not clips:
        raise RuntimeError("No held-out test clips found.")

    manifest = []
    for idx, clip in enumerate(clips, start=1):
        task = f"blind-{idx:02d}"
        cap = cv2.VideoCapture(clip["resolved_path"])
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        src_fps = float(cap.get(cv2.CAP_PROP_FPS) or TARGET_FPS)
        peak = int(clip.get("raft_peak_frame", total // 2))
        start = max(0, min(peak - CLIP_FRAMES // 2, total - CLIP_FRAMES - 1))
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)

        frames_bgr = []
        for _ in range(CLIP_FRAMES):
            ok, bgr = cap.read()
            if not ok:
                break
            frames_bgr.append(cv2.resize(bgr, (TARGET_W, TARGET_H), interpolation=cv2.INTER_AREA))
        cap.release()
        if len(frames_bgr) != CLIP_FRAMES:
            raise RuntimeError(f"Expected {CLIP_FRAMES} frames for {task}, got {len(frames_bgr)}")

        clip_file = f"{task}.mp4"
        _encode_h264_bgr_frames(frames_bgr, out_dir / clip_file, fps=TARGET_FPS)
        manifest.append(
            {
                "task": task,
                "file": clip_file,
                "slice": clip["slice"],
                "split": clip["split"],
                "video_name": clip["video_name"],
                "source_start_frame": start,
                "source_fps": round(src_fps, 3),
                "fps": TARGET_FPS,
                "frames": CLIP_FRAMES,
                "width": TARGET_W,
                "height": TARGET_H,
            }
        )
        print(f"Prepared {task} [{clip['slice']:20s}] {clip['video_name'][:28]} frames {start}..{start + CLIP_FRAMES - 1}")

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Wrote manifest ({len(manifest)} test clips) -> {out_dir / 'manifest.json'}")


def do_gazeahead(args) -> None:
    import torch
    from torchvision import transforms

    sys.path.insert(0, str(ASSISTED_DIR))
    from infer_gazeahead import frame_clip, model_for

    code = GAZE_CACHE / "gazeahead"
    sys.path.insert(0, str(code))
    from common.config import load_config
    from datasets.bdda import IMAGENET_MEAN, IMAGENET_STD

    out_dir = Path(args.out_dir).resolve()
    manifest = json.loads((out_dir / "manifest.json").read_text())

    torch.set_num_threads(6)
    torch.manual_seed(0)
    cv2.setNumThreads(1)
    config = load_config(str(code / "configs/bdda.yaml"))
    if config.step_offsets[0] != 15:
        raise ValueError(f"Expected 15-frame horizon, got {config.step_offsets[0]}")

    model_args = argparse.Namespace(cache=GAZE_CACHE, checkpoint=GAZE_CACHE / "bdda_gazeahead_best.pt")
    model = model_for(model_args, config, args.device)
    transform = transforms.Compose(
        [
            transforms.Resize(tuple(config.img_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    horizon = config.step_offsets[0]
    frames = _target_frames()

    for row in manifest:
        task = row["task"]
        video = out_dir / row["file"]
        contexts = {t: sorted(t - horizon - off for off in config.context_offsets) for t in frames}
        needed = sorted({f for ctx in contexts.values() for f in ctx})
        clip, (h, w) = frame_clip(video, needed, transform)
        clip = clip.to(args.device)
        pos = {f: i for i, f in enumerate(needed)}
        maps = []
        t0 = time.perf_counter()
        for t in frames:
            window = clip[:, :, [pos[f] for f in contexts[t]]].contiguous()
            with torch.inference_mode():
                out_map = torch.sigmoid(model(window)[0, 0, 0]).cpu().numpy()
            if not np.isfinite(out_map).all() or float(np.ptp(out_map)) <= 1e-6:
                raise ValueError(f"Invalid GazeAhead heatmap for {task} frame {t}")
            maps.append(out_map.astype(np.float16))
        npz_path = out_dir / f"temporal_heatmaps_{task}.npz"
        meta = json.dumps({"task": task, "horizon_seconds": 0.5, "src_size": [h, w], "keyframes": frames})
        np.savez_compressed(
            npz_path,
            frames=np.asarray(frames, dtype=np.int32),
            heatmaps=np.stack(maps, axis=0),
            meta=meta,
        )
        print(f"GazeAhead {task}: {len(maps)} heatmaps in {time.perf_counter() - t0:.2f}s -> {npz_path.name}", flush=True)


def do_render(args) -> None:
    import torch
    from torchvision.models.optical_flow import Raft_Small_Weights, raft_small
    from ultralytics import YOLO, YOLOWorld

    from src.evaluation.compare_focus_direction_variants import (
        build_attention_gate_mask,
        dominant_bin,
        fuse_gated_residual,
        interpolate_cached_maps,
        pick_residual_source,
        smooth_residual_map,
    )

    def normalize_heat_for_display(m: np.ndarray) -> np.ndarray:
        lo, hi = float(m.min()), float(m.max())
        if hi - lo <= 1e-9:
            return np.zeros_like(m, dtype=np.float32)
        return ((m - lo) / (hi - lo)).astype(np.float32)
    from src.evaluation.direction_metrics import center_of_mass, normalize_distribution, pearson_cc
    from src.features.ego_motion_comp import compute_ego_compensated_flow, make_ego_mask
    from src.features.fused_tracker import (
        FUSED_ID_TO_NAME,
        INDIAN_WORLD_PROMPTS,
        fuse_and_pack_detections,
        make_bytetracker,
    )
    from src.features.mine_full_corpus import analyze_pyrlk_pair
    from src.features.sector_hazard import CONFIDENCE_BY_FLAG
    from src.features.traffic_dynamics import (
        EMAAttentionSmoother,
        TRAFFIC_ROAD_CLASSES,
        TrackBuffer,
        build_trajectory_attention_map,
        classify_track_trend,
    )

    out_dir = Path(args.out_dir).resolve()
    manifest = json.loads((out_dir / "manifest.json").read_text())
    dev = torch.device(args.device)

    yolo11x_p = REPO_ROOT / "weights/teachers/yolo11x.pt"
    world_p = REPO_ROOT / "weights/teachers/yolov8x-worldv2.pt"
    world_model = YOLOWorld(str(world_p))
    world_model.set_classes(INDIAN_WORLD_PROMPTS)

    raft_weights = Raft_Small_Weights.DEFAULT
    raft_tf = raft_weights.transforms()
    raft = raft_small(weights=raft_weights, progress=False).to(dev).eval()

    rng = random.Random(args.seed)
    pane_w, pane_h = 480, 270
    header_h = 32
    gap = 4

    blind_key = {}
    clip_stats = []
    reel_frames: List[np.ndarray] = []
    preview_rows: List[np.ndarray] = []

    for row in manifest:
        task = row["task"]
        clip_path = out_dir / row["file"]
        with np.load(out_dir / f"temporal_heatmaps_{task}.npz") as data:
            kfs = data["frames"]
            raw_gaze = data["heatmaps"].astype(np.float32)

        # Randomly assign A/B left vs right per clip
        swap = rng.random() < 0.5
        if swap:
            left_key, right_key = "gazeahead_traj_raft", "gazeahead_traj"
        else:
            left_key, right_key = "gazeahead_traj", "gazeahead_traj_raft"
        blind_key[task] = {
            "slice": row["slice"],
            "video_name": row["video_name"],
            "A": left_key,
            "B": right_key,
        }

        det_model = YOLO(str(yolo11x_p))
        tracker = make_bytetracker(frame_rate=TARGET_FPS)
        track_buf = TrackBuffer(max_age_s=args.trail_seconds)
        smoothers = {
            "gazeahead_traj": EMAAttentionSmoother(alpha=args.ema_alpha),
            "gazeahead_traj_raft": EMAAttentionSmoother(alpha=args.ema_alpha),
        }
        ego_mask = make_ego_mask(TARGET_H, TARGET_W, bottom_frac=args.bottom_mask_frac)
        mask_y = int(TARGET_H * (1.0 - args.bottom_mask_frac))

        cap = cv2.VideoCapture(str(clip_path))
        prev_gray = None
        prev_bgr = None
        prev_tilt = None
        prev_maps = {"gazeahead_traj": None, "gazeahead_traj_raft": None}
        prev_coms = {"gazeahead_traj": None, "gazeahead_traj_raft": None}
        adj_cc = {"gazeahead_traj": [], "gazeahead_traj_raft": []}
        jitter = {"gazeahead_traj": [], "gazeahead_traj_raft": []}
        dom_bin_diff = 0
        applied_frames = 0
        n_scored = 0
        max_cc_gap = -1.0
        best_preview = None
        ab_frames: List[np.ndarray] = []

        for fidx in range(CLIP_FRAMES):
            ok, bgr = cap.read()
            if not ok:
                break
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            t_s = fidx / float(TARGET_FPS)

            # PyrLK homography warp on consecutive frames
            if prev_gray is not None:
                lk = analyze_pyrlk_pair(prev_gray, gray, ego_mask, return_H=True)
                if lk is not None and lk.get("h_inl", 0.0) >= 0.25 and "H" in lk:
                    track_buf.apply_ego_homography(lk["H"])

            # Fused YOLO11x + YOLOWorld-X -> ByteTrack
            res11 = det_model.predict(
                bgr,
                classes=list(TRAFFIC_ROAD_CLASSES),
                conf=0.25,
                imgsz=640,
                device=0 if dev.type == "cuda" else "cpu",
                half=(dev.type == "cuda"),
                verbose=False,
            )[0]
            resw = world_model.predict(
                bgr,
                conf=0.25,
                imgsz=640,
                device=0 if dev.type == "cuda" else "cpu",
                half=(dev.type == "cuda"),
                verbose=False,
            )[0]
            dets11 = [
                {"class": str(det_model.names[int(cid)]), "conf": float(c), "xyxy": [float(v) for v in b]}
                for b, c, cid in (
                    zip(res11.boxes.xyxy.cpu().numpy(), res11.boxes.conf.cpu().numpy(), res11.boxes.cls.int().cpu().numpy())
                    if res11.boxes is not None and len(res11.boxes) > 0
                    else []
                )
            ]
            detsw = [
                {"class": str(world_model.names[int(cid)]), "conf": float(c), "xyxy": [float(v) for v in b]}
                for b, c, cid in (
                    zip(resw.boxes.xyxy.cpu().numpy(), resw.boxes.conf.cpu().numpy(), resw.boxes.cls.int().cpu().numpy())
                    if resw.boxes is not None and len(resw.boxes) > 0
                    else []
                )
            ]
            _, packed = fuse_and_pack_detections(dets11, detsw, bottom_mask_y=mask_y)
            tracked = tracker.update(packed, img=bgr)

            states = []
            cur_boxes = {}
            for trow in tracked:
                x1, y1, x2, y2 = [float(v) for v in trow[:4]]
                tid_i = int(trow[4])
                cname = FUSED_ID_TO_NAME.get(int(trow[6]), str(int(trow[6])))
                track_buf.update(tid_i, t_s, (x1, y1, x2, y2), cname)
                cur_boxes[tid_i] = (x1, y1, x2, y2)
                states.append(classify_track_trend(tid_i, track_buf.tracks[tid_i], TARGET_W, TARGET_H, horizon_s=0.7))
            track_buf.prune(t_s)

            if fidx >= FIRST_TARGET and prev_bgr is not None:
                # 1. Interpolated GazeAhead map
                g_low = interpolate_cached_maps(raw_gaze, kfs, fidx)
                gaze_map = normalize_distribution(cv2.resize(g_low, (TARGET_W, TARGET_H), interpolation=cv2.INTER_LINEAR))

                # 2. Ego-compensated trajectory map
                traj_map = build_trajectory_attention_map(TARGET_H, TARGET_W, states, sigma_frac=0.09)
                base_map = normalize_distribution(
                    (1.0 - args.traj_weight) * gaze_map + args.traj_weight * traj_map
                )

                # 3. Current -> previous RAFT-Small residual (640x360, divisible by 8) gated outside contributing track boxes
                cur_raft = cv2.resize(bgr, (640, 360), interpolation=cv2.INTER_AREA)
                prev_raft = cv2.resize(prev_bgr, (640, 360), interpolation=cv2.INTER_AREA)
                t_cur = torch.from_numpy(cv2.cvtColor(cur_raft, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)
                t_prev = torch.from_numpy(cv2.cvtColor(prev_raft, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)
                rt_cur, rt_prev = raft_tf(t_cur.unsqueeze(0), t_prev.unsqueeze(0))
                with torch.no_grad(), torch.amp.autocast("cuda", enabled=(dev.type == "cuda")):
                    flow_t = raft(rt_cur.to(dev), rt_prev.to(dev), num_flow_updates=8)[-1]
                flow = flow_t[0].permute(1, 2, 0).float().cpu().numpy()
                est = compute_ego_compensated_flow(
                    flow, grid_step=16, ignore_bottom_frac=args.bottom_mask_frac, prev_tilt_px=prev_tilt
                )
                prev_tilt = est.tilt_px
                flag = est.disturbance_flag
                conf_mult = float(CONFIDENCE_BY_FLAG.get(flag, 0.5))
                uses_h = flag == "head_turn" and est.inlier_ratio >= 0.50
                inl_ratio = float(est.inlier_ratio if uses_h else est.epipolar_inlier_ratio)
                res_source = smooth_residual_map(pick_residual_source(est), TARGET_H, TARGET_W, sigma_frac=0.08)

                gate_items = [
                    {"xyxy": cur_boxes[st.track_id], "salience": st.salience, "motion_tag": st.motion_tag}
                    for st in states
                    if st.track_id in cur_boxes
                ]
                box_mask = build_attention_gate_mask(
                    gate_items, TARGET_H, TARGET_W, ref_w=TARGET_W, ref_h=TARGET_H, pad_frac=0.20, min_salience=0.50
                )
                eligible = 1.0 - box_mask
                raft_map, gate_info = fuse_gated_residual(
                    base_map,
                    res_source,
                    eligible,
                    motion_weight=args.motion_weight,
                    confidence=conf_mult,
                    inlier_ratio=inl_ratio,
                )

                ema_base = smoothers["gazeahead_traj"].update(base_map)
                ema_raft = smoothers["gazeahead_traj_raft"].update(raft_map)
                smoothed = {"gazeahead_traj": ema_base, "gazeahead_traj_raft": ema_raft}

                for k in ("gazeahead_traj", "gazeahead_traj_raft"):
                    com = center_of_mass(smoothed[k])
                    if prev_maps[k] is not None:
                        adj_cc[k].append(pearson_cc(prev_maps[k], smoothed[k]))
                        jitter[k].append(float(np.hypot(com[0] - prev_coms[k][0], com[1] - prev_coms[k][1])))
                    prev_maps[k], prev_coms[k] = smoothed[k], com

                if dominant_bin(ema_base) != dominant_bin(ema_raft):
                    dom_bin_diff += 1
                if gate_info["applied"]:
                    applied_frames += 1
                n_scored += 1

                # Render blinded A | B canvas (NO model names, NO scores)
                rgb_small = cv2.resize(bgr, (pane_w, pane_h), interpolation=cv2.INTER_AREA)
                canvas = np.zeros((pane_h + header_h, pane_w * 2 + gap, 3), dtype=np.uint8)
                canvas[:] = (16, 16, 20)
                for col_idx, (side_label, model_key) in enumerate((("A", left_key), ("B", right_key))):
                    hm = normalize_heat_for_display(cv2.resize(smoothed[model_key], (pane_w, pane_h), interpolation=cv2.INTER_LINEAR))
                    hm_col = cv2.applyColorMap((hm * 255.0).astype(np.uint8), cv2.COLORMAP_INFERNO)
                    alpha = (0.55 * hm)[..., None]
                    pane = (rgb_small.astype(np.float32) * (1.0 - alpha) + hm_col.astype(np.float32) * alpha).astype(np.uint8)
                    x0 = col_idx * (pane_w + gap)
                    canvas[header_h:, x0 : x0 + pane_w] = pane
                    cv2.rectangle(canvas, (x0, 0), (x0 + pane_w, header_h), (24, 24, 28), -1)
                    cv2.putText(
                        canvas,
                        f"{task}  |  Option {side_label}",
                        (x0 + 12, 22),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.58,
                        (235, 240, 245),
                        1,
                        cv2.LINE_AA,
                    )
                ab_frames.append(canvas)
                reel_frames.append(canvas)

                # Save preview frame where A and B differ most (1.0 - CC) for quick glance
                diff_score = 1.0 - pearson_cc(ema_base, ema_raft)
                if diff_score > max_cc_gap:
                    max_cc_gap = diff_score
                    best_preview = canvas.copy()

            prev_gray = gray
            prev_bgr = bgr

        cap.release()
        _encode_h264_bgr_frames(ab_frames, out_dir / f"{task}-ab.mp4", fps=TARGET_FPS)
        if best_preview is not None:
            preview_rows.append(best_preview)

        clip_stats.append(
            {
                "task": task,
                "slice": row["slice"],
                "frames_scored": n_scored,
                "dom_bin_diff": dom_bin_diff,
                "raft_applied_frames": applied_frames,
                "gazeahead_traj_adj_cc": round(float(np.mean(adj_cc["gazeahead_traj"])), 4) if adj_cc["gazeahead_traj"] else None,
                "gazeahead_traj_raft_adj_cc": round(float(np.mean(adj_cc["gazeahead_traj_raft"])), 4) if adj_cc["gazeahead_traj_raft"] else None,
                "gazeahead_traj_jitter_px": round(float(np.mean(jitter["gazeahead_traj"])), 2) if jitter["gazeahead_traj"] else None,
                "gazeahead_traj_raft_jitter_px": round(float(np.mean(jitter["gazeahead_traj_raft"])), 2) if jitter["gazeahead_traj_raft"] else None,
            }
        )
        print(
            f"Rendered {task} [{row['slice']:20s}] | frames={n_scored} | dom_bin_diff={dom_bin_diff} | raft_applied={applied_frames}",
            flush=True,
        )

    _encode_h264_bgr_frames(reel_frames, out_dir / "blind_review_reel.mp4", fps=TARGET_FPS)
    if preview_rows:
        cv2.imwrite(str(out_dir / "blind_preview_grid.png"), np.vstack(preview_rows))

    (out_dir / "blind_key.json").write_text(json.dumps(blind_key, indent=2))
    (out_dir / "metrics_hidden.json").write_text(json.dumps({"clips": clip_stats}, indent=2))

    # Write reviewer-facing guide WITHOUT leaking the A/B key
    lines = [
        "# Blind Focus-Direction Review (6 Held-Out Test Clips)",
        "",
        "Each clip shows two smoothed focus-direction overlays (**Option A** vs **Option B**).",
        "The left/right assignment is randomized per clip.",
        "",
        "**Question:** After watching each 3-second clip, which option highlights the more useful **general direction** to monitor?",
        "",
        "Reply with one choice per clip (`A`, `B`, `Tie`, or `Unclear`), e.g.:",
        "`blind-01: A, blind-02: Tie, blind-03: B, blind-04: A, blind-05: Unclear, blind-06: B`",
        "",
        "## Clips",
        "- Full reel (18 s, all 6 clips): `blind_review_reel.mp4`",
        "- Max-difference snapshot grid: `blind_preview_grid.png`",
        "",
    ]
    for row in manifest:
        t = row["task"]
        lines.append(f"- **{t}** (`{row['slice']}`): `{t}-ab.mp4`")
    (out_dir / "REVIEW.md").write_text("\n".join(lines) + "\n")
    print(f"Done! Blind review bundle ready at {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build blind A/B focus-direction review bundle.")
    parser.add_argument("--action", choices=("prepare", "gazeahead", "render"), required=True)
    parser.add_argument("--candidates", type=str, default=str(REPO_ROOT / "runs/full_mining/raft_refined_candidates.json"))
    parser.add_argument("--out-dir", type=str, default=str(REPO_ROOT / "runs/blind_focus_review"))
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--ema-alpha", type=float, default=0.35)
    parser.add_argument("--traj-weight", type=float, default=0.50)
    parser.add_argument("--motion-weight", type=float, default=0.35)
    parser.add_argument("--bottom-mask-frac", type=float, default=0.18)
    parser.add_argument("--trail-seconds", type=float, default=1.5)
    parser.add_argument("--seed", type=int, default=20261229)
    args = parser.parse_args()

    {"prepare": do_prepare, "gazeahead": do_gazeahead, "render": do_render}[args.action](args)


if __name__ == "__main__":
    main()
