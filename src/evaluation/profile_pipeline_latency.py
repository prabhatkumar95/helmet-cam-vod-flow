"""
Profile per-stage latency of the perception pipeline on real held-out frames,
covering both deployment paths:

  * **Real-Time Trajectory Perception Path** (`53.9–88.9 FPS`):
    PyrLK homography + fused/distilled detector + rider merge + ByteTrack +
    160x90 trajectory focus map (+ optional Depth Anything V2 Small at
    stride 2–3). This is the production path; it does NOT run GazeAhead.
  * **Offline GazeAhead+Traj Research Path** (`~22 FPS` amortized):
    the same real-time backbone plus `GazeAhead` forecast keyframes run at
    stride 6 (~`26.7 ms/frame` amortized from ~`160 ms/keyframe`), blended
    50/50 with the trajectory map. Reported here as an estimated mode
    (`research_gazeahead_stride6_world_stride3_est`) so the ~`53.9 FPS` vs
    ~`22.1 FPS` trade-off is transparent in the JSON output.

Stages measured (mean / p50 / p95 ms over `n_frames` after `warmup` frames):
  1. `pyrlk_homography`        (CPU, 640x360, `return_H=True`)
  2. `yolo11x_fp16`            (GPU FP16, imgsz=640)
  3. `yoloworld_x_fp16`        (GPU FP16, imgsz=640, Indian-road classes)
  4. `fuse_and_bytetrack`      (CPU, silver override + BYTETracker.update)
  5. `ego_comp_and_trend`      (CPU, TrackBuffer homography warp + trend fit)
  6. `traj_heatmap_640x360`    (CPU, full-res mgrid)
  7. `traj_heatmap_160x90`     (CPU, 1/4-res heatmap + EMA + bilinear upsample)
  8. `yolov8n_fp16`            (optional lightweight deployment detector, if present)
  9. `depth_anything_v2_fp16`  (optional, `--with-depth`; DepthAnythingEstimator.predict_meters)

Saves JSON report to `runs/latency_profile/profile.json` (gitignored).
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import torch
from ultralytics import YOLO, YOLOWorld

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Documented offline cost of GazeAhead forecast keyframes (research branch only):
# ~160 ms per keyframe, run every 6th frame -> amortized to ~26.7 ms per frame.
GAZEHEAD_KEYFRAME_STRIDE = 6
GAZEHEAD_AMORTIZED_MS = 26.7

from src.features.ego_motion_comp import make_ego_mask
from src.features.fused_tracker import (
    FUSED_ID_TO_NAME,
    INDIAN_WORLD_PROMPTS,
    fuse_and_pack_detections,
    make_bytetracker,
)
from src.features.mine_full_corpus import analyze_pyrlk_pair
from src.features.traffic_dynamics import (
    EMAAttentionSmoother,
    TRAFFIC_ROAD_CLASSES,
    TrackBuffer,
    build_trajectory_attention_map,
    classify_track_trend,
)


def _stats(samples_ms: List[float]) -> Dict[str, float]:
    arr = np.asarray(samples_ms, dtype=np.float64)
    return {
        "mean_ms": round(float(arr.mean()), 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
    }


def _extract_dets(res, names: Dict[int, str]) -> List[Dict]:
    if res.boxes is None or len(res.boxes) == 0:
        return []
    return [
        {"class": str(names[int(cid)]), "conf": float(c), "xyxy": [float(v) for v in b]}
        for b, c, cid in zip(
            res.boxes.xyxy.cpu().numpy(),
            res.boxes.conf.cpu().numpy(),
            res.boxes.cls.int().cpu().numpy(),
        )
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile per-stage latency of locked focus-direction pipeline.")
    parser.add_argument("--video", type=str, default=str(REPO_ROOT / "runs/blind_focus_review/blind-06.mp4"))
    parser.add_argument("--out-json", type=str, default=str(REPO_ROOT / "runs/latency_profile/profile.json"))
    parser.add_argument("--warmup", type=int, default=15)
    parser.add_argument("--frames", type=int, default=90)
    parser.add_argument(
        "--with-depth", action="store_true",
        help="Also profile Depth Anything V2 Small (DepthAnythingEstimator.predict_meters) latency.",
    )
    args = parser.parse_args()

    vpath = Path(args.video)
    if not vpath.exists():
        raise FileNotFoundError(f"Video not found: {vpath}")

    cap = cv2.VideoCapture(str(vpath))
    raw_frames: List[np.ndarray] = []
    need = args.warmup + args.frames + 1
    while len(raw_frames) < need:
        ok, bgr = cap.read()
        if not ok:
            break
        raw_frames.append(cv2.resize(bgr, (640, 360), interpolation=cv2.INTER_AREA))
    cap.release()
    if len(raw_frames) < args.warmup + 10:
        raise RuntimeError(f"Too few frames decoded ({len(raw_frames)}) from {vpath}")

    device = 0 if torch.cuda.is_available() else "cpu"
    use_half = device != "cpu"
    pw, ph = 640, 360
    ego_mask = make_ego_mask(ph, pw, bottom_frac=0.18)
    mask_y = int(ph * 0.82)

    yolo11x = YOLO(str(REPO_ROOT / "weights/teachers/yolo11x.pt"))
    world = YOLOWorld(str(REPO_ROOT / "weights/teachers/yolov8x-worldv2.pt"))
    world.set_classes(INDIAN_WORLD_PROMPTS)
    yolov8n_p = REPO_ROOT / "data/yolov8n.pt"
    yolov8n = YOLO(str(yolov8n_p)) if yolov8n_p.exists() else None

    depth_model = None
    if args.with_depth:
        # Lazy import: only pull in transformers / Depth-Anything-V2 when explicitly requested.
        from src.features.monocular_depth import DepthAnythingEstimator

        depth_model = DepthAnythingEstimator(device="cuda" if use_half else "cpu")

    tracker = make_bytetracker(frame_rate=15)
    track_buf = TrackBuffer(max_age_s=1.5)
    ema_full = EMAAttentionSmoother(alpha=0.35)
    ema_low = EMAAttentionSmoother(alpha=0.35)

    timings: Dict[str, List[float]] = {
        "pyrlk_homography": [],
        "yolo11x_fp16": [],
        "yoloworld_x_fp16": [],
        "fuse_and_bytetrack": [],
        "ego_comp_and_trend": [],
        "traj_heatmap_640x360": [],
        "traj_heatmap_160x90": [],
    }
    if yolov8n is not None:
        timings["yolov8n_fp16"] = []
    if depth_model is not None:
        timings["depth_anything_v2_fp16"] = []

    prev_gray = cv2.cvtColor(raw_frames[0], cv2.COLOR_BGR2GRAY)
    for i in range(1, len(raw_frames)):
        bgr = raw_frames[i]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        t_s = i / 15.0
        rec = i > args.warmup

        # 1. PyrLK + H
        t0 = time.perf_counter()
        lk = analyze_pyrlk_pair(prev_gray, gray, ego_mask, return_H=True)
        t1 = time.perf_counter()
        if rec:
            timings["pyrlk_homography"].append((t1 - t0) * 1000.0)

        # 2. YOLO11x FP16
        if use_half:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        res11 = yolo11x.predict(
            bgr, classes=list(TRAFFIC_ROAD_CLASSES), conf=0.25, imgsz=640,
            device=device, half=use_half, verbose=False,
        )[0]
        if use_half:
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        if rec:
            timings["yolo11x_fp16"].append((t1 - t0) * 1000.0)

        # 3. YOLOWorld-X FP16
        if use_half:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        resw = world.predict(
            bgr, conf=0.25, imgsz=640,
            device=device, half=use_half, verbose=False,
        )[0]
        if use_half:
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        if rec:
            timings["yoloworld_x_fp16"].append((t1 - t0) * 1000.0)

        # Optional lightweight YOLOv8n FP16
        if yolov8n is not None:
            if use_half:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            yolov8n.predict(
                bgr, classes=list(TRAFFIC_ROAD_CLASSES), conf=0.25, imgsz=640,
                device=device, half=use_half, verbose=False,
            )
            if use_half:
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            if rec:
                timings["yolov8n_fp16"].append((t1 - t0) * 1000.0)

        # Optional Depth Anything V2 Small FP16 (only profiled with --with-depth)
        if depth_model is not None:
            if use_half:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            depth_model.predict_meters(bgr, min_dist_m=2.0, max_dist_m=30.0)
            if use_half:
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            if rec:
                timings["depth_anything_v2_fp16"].append((t1 - t0) * 1000.0)

        # 4. Fuse + ByteTrack
        t0 = time.perf_counter()
        dets11 = _extract_dets(res11, yolo11x.names)
        detsw = _extract_dets(resw, world.names)
        _, packed = fuse_and_pack_detections(dets11, detsw, bottom_mask_y=mask_y, merge_riders=True)
        tracked = tracker.update(packed, img=bgr)
        t1 = time.perf_counter()
        if rec:
            timings["fuse_and_bytetrack"].append((t1 - t0) * 1000.0)

        # 5. Ego-comp warp + trend classification
        t0 = time.perf_counter()
        if lk is not None and lk.get("h_inl", 0.0) >= 0.25 and "H" in lk:
            track_buf.apply_ego_homography(lk["H"])
        states = []
        for trow in tracked:
            x1, y1, x2, y2 = [float(v) for v in trow[:4]]
            tid = int(trow[4])
            cname = FUSED_ID_TO_NAME.get(int(trow[6]), str(int(trow[6])))
            track_buf.update(tid, t_s, (x1, y1, x2, y2), cname)
            states.append(classify_track_trend(tid, track_buf.tracks[tid], pw, ph, horizon_s=0.7))
        track_buf.prune(t_s)
        t1 = time.perf_counter()
        if rec:
            timings["ego_comp_and_trend"].append((t1 - t0) * 1000.0)

        # 6. Trajectory heatmap full-res (640x360) + EMA
        t0 = time.perf_counter()
        hm_f = build_trajectory_attention_map(ph, pw, states, sigma_frac=0.09)
        ema_full.update(hm_f)
        t1 = time.perf_counter()
        if rec:
            timings["traj_heatmap_640x360"].append((t1 - t0) * 1000.0)

        # 7. Trajectory heatmap 1/4-res (160x90) + EMA + upsample
        t0 = time.perf_counter()
        hm_l = build_trajectory_attention_map(90, 160, states, sigma_frac=0.09)
        sm_l = ema_low.update(hm_l)
        _ = cv2.resize(sm_l, (pw, ph), interpolation=cv2.INTER_LINEAR)
        t1 = time.perf_counter()
        if rec:
            timings["traj_heatmap_160x90"].append((t1 - t0) * 1000.0)

        prev_gray = gray

    stages = {k: _stats(v) for k, v in timings.items() if v}

    # Compute projected E2E totals for realistic deployment configurations
    m = lambda k: stages[k]["mean_ms"]
    modes = {
        "teacher_full_res_every_frame": round(
            m("pyrlk_homography") + m("yolo11x_fp16") + m("yoloworld_x_fp16")
            + m("fuse_and_bytetrack") + m("ego_comp_and_trend") + m("traj_heatmap_640x360"), 2
        ),
        "teacher_world_stride3_hm160": round(
            m("pyrlk_homography") + m("yolo11x_fp16") + m("yoloworld_x_fp16") / 3.0
            + m("fuse_and_bytetrack") + m("ego_comp_and_trend") + m("traj_heatmap_160x90"), 2
        ),
        "teacher_world_stride5_hm160": round(
            m("pyrlk_homography") + m("yolo11x_fp16") + m("yoloworld_x_fp16") / 5.0
            + m("fuse_and_bytetrack") + m("ego_comp_and_trend") + m("traj_heatmap_160x90"), 2
        ),
        # Real-Time Trajectory Perception Path (production): 360° HUD backbone with
        # world stride 3 + 160x90 focus map; adds Depth Anything V2 / stride 3 when
        # --with-depth was measured (otherwise identical to teacher_world_stride3_hm160).
        "realtime_360_hud_depth_stride3_world_stride3": round(
            m("pyrlk_homography") + m("yolo11x_fp16") + m("yoloworld_x_fp16") / 3.0
            + (m("depth_anything_v2_fp16") / 3.0 if "depth_anything_v2_fp16" in stages else 0.0)
            + m("fuse_and_bytetrack") + m("ego_comp_and_trend") + m("traj_heatmap_160x90"), 2
        ),
        # Offline GazeAhead+Traj Research Path (estimate): same real-time backbone plus
        # the documented amortized GazeAhead keyframe cost (stride 6 -> +26.7 ms/frame),
        # so ~53.9 FPS (traj-only) vs ~22.1 FPS (with GazeAhead) is transparent here.
        "research_gazeahead_stride6_world_stride3_est": round(
            m("pyrlk_homography") + m("yolo11x_fp16") + m("yoloworld_x_fp16") / 3.0
            + m("fuse_and_bytetrack") + m("ego_comp_and_trend") + m("traj_heatmap_160x90")
            + GAZEHEAD_AMORTIZED_MS, 2
        ),
    }
    if "yolov8n_fp16" in stages:
        modes["lightweight_v8n_hm160"] = round(
            m("pyrlk_homography") + m("yolov8n_fp16")
            + m("fuse_and_bytetrack") + m("ego_comp_and_trend") + m("traj_heatmap_160x90"), 2
        )

    out = {
        "video": str(vpath),
        "frames_profiled": len(timings["pyrlk_homography"]),
        "warmup_frames": args.warmup,
        "device": "cuda" if use_half else "cpu",
        "stages": stages,
        "modes_mean_ms": modes,
        "modes_fps": {k: round(1000.0 / max(v, 1e-6), 1) for k, v in modes.items()},
        "gazeahead_estimate": {
            "applies_to": "research_gazeahead_stride6_world_stride3_est",
            "keyframe_stride": GAZEHEAD_KEYFRAME_STRIDE,
            "amortized_ms_per_frame": GAZEHEAD_AMORTIZED_MS,
            "note": (
                "Offline research branch only: ~160 ms/keyframe GazeAhead forecast run "
                "every 6th frame amortizes to ~26.7 ms/frame. The real-time production "
                "path does not run GazeAhead."
            ),
        },
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
