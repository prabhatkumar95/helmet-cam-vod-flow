"""
SOTA offline pre-annotation for the 20 held-out leak-free `test` clips
(silver labels -> human spot-verification for the gold eval set).

Compares 3 detectors head-to-head on the exact same 300 test frames:
  1. `yolov8n.pt` (COCO baseline)
  2. `yolo11x.pt` (SOTA closed-set COCO)
  3. `yolov8x-worldv2.pt` (SOTA open-vocabulary with Indian-road prompt classes)

Outputs (under `runs/gold_preannotations/`, gitignored):
  - `test_silver_annotations.json`: per-frame boxes, classes, and confidences
  - `comparison_summary.json`: per-model & per-slice detection counts (incl. non-COCO classes)
  - `sota_vs_yolov8n_grid.png`: 4-row visual side-by-side comparison grid
"""

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm
from ultralytics import YOLO, YOLOWorld

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.features.mine_full_corpus import resolve_raw_video_path

# COCO road-user classes
COCO_ROAD_CLASSES = [0, 1, 2, 3, 5, 7]  # person, bicycle, car, motorcycle, bus, truck
COCO_VRU_NAMES = {"person", "bicycle", "motorcycle"}

# Open-vocabulary Indian-road classes for YOLO-World
INDIAN_WORLD_CLASSES = [
    "person",
    "pedestrian",
    "bicycle",
    "cyclist",
    "motorcycle",
    "scooter",
    "auto rickshaw",
    "tuk tuk",
    "e-rickshaw",
    "handcart",
    "car",
    "bus",
    "truck",
    "cow",
    "dog",
]
NON_COCO_LABELS = {"auto rickshaw", "tuk tuk", "e-rickshaw", "handcart", "cow", "dog"}


def extract_dets(res, names: Dict[int, str], bottom_mask_y: int) -> List[Dict]:
    dets = []
    if res.boxes is None or len(res.boxes) == 0:
        return dets
    xyxy = res.boxes.xyxy.cpu().numpy()
    confs = res.boxes.conf.cpu().numpy()
    clss = res.boxes.cls.cpu().numpy()
    for box, conf, cid in zip(xyxy, confs, clss):
        x1, y1, x2, y2 = [float(v) for v in box]
        # Suppress ego-bike handlebar/mirror false detections strictly inside bottom mask
        if y1 >= bottom_mask_y:
            continue
        cls_name = str(names[int(cid)])
        dets.append(
            {
                "class": cls_name,
                "conf": round(float(conf), 4),
                "xyxy": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
            }
        )
    return dets


def draw_dets_ax(ax, img_rgb: np.ndarray, dets: List[Dict], bottom_mask_frac: float = 0.18):
    ax.imshow(img_rgb)
    h, w = img_rgb.shape[:2]
    my = int(h * (1.0 - bottom_mask_frac))
    ax.add_patch(patches.Rectangle((0, my), w, h - my, facecolor="black", alpha=0.45, edgecolor="#ff9500", linewidth=1))
    for d in dets:
        x1, y1, x2, y2 = d["xyxy"]
        cls = d["class"]
        if cls in NON_COCO_LABELS:
            col = "#ff3b81"  # magenta for non-COCO Indian-road actors!
        elif cls in COCO_VRU_NAMES or cls in {"pedestrian", "cyclist", "scooter"}:
            col = "#00ff88"  # green for VRUs
        else:
            col = "#4da6ff"  # blue for cars/buses/trucks
        ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=1.4, edgecolor=col, facecolor="none"))
        ax.text(x1, max(2, y1 - 3), f"{cls} {d['conf']:.2f}", color=col, fontsize=5.8, backgroundcolor="black")
    ax.set_xticks([])
    ax.set_yticks([])


def main():
    parser = argparse.ArgumentParser(description="Run SOTA pre-annotation on the 20 held-out test clips.")
    parser.add_argument("--candidates", type=str, default=str(REPO_ROOT / "runs/full_mining/raft_refined_candidates.json"))
    parser.add_argument("--out-dir", type=str, default=str(REPO_ROOT / "runs/gold_preannotations"))
    parser.add_argument("--frames-per-clip", type=int, default=15)
    parser.add_argument("--pair-step", type=int, default=2)
    parser.add_argument("--bottom-mask-frac", type=float, default=0.18)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    weights_dir = REPO_ROOT / "weights" / "teachers"
    weights_dir.mkdir(parents=True, exist_ok=True)

    rc = json.loads(Path(args.candidates).read_text())
    test_clips = []
    for sl, items in rc.items():
        for item in items:
            if item["split"] == "test":
                row = dict(item)
                row["slice"] = sl
                test_clips.append(row)

    device = "0" if torch.cuda.is_available() else "cpu"
    use_half = device != "cpu"
    print(f"Loading 3 detectors on device={device} (half={use_half}) for {len(test_clips)} test clips...")

    m_v8n = YOLO(str(REPO_ROOT / "data" / "yolov8n.pt"))
    m_11x = YOLO(str(weights_dir / "yolo11x.pt"))
    m_world = YOLOWorld(str(weights_dir / "yolov8x-worldv2.pt"))
    m_world.set_classes(INDIAN_WORLD_CLASSES)

    # Collect frames
    records = []
    total_counts = {k: 0 for k in ("yolov8n", "yolo11x", "yoloworld_x")}
    per_slice_counts = defaultdict(lambda: {"frames": 0, "yolov8n": 0, "yolo11x": 0, "yoloworld_x": 0, "non_coco": 0})
    world_class_counter = Counter()
    v8n_class_counter = Counter()
    y11x_class_counter = Counter()
    timings = defaultdict(list)

    # Track best visual frame per target slice
    vis_slices = ("steady_day", "head_turn_day_or_any", "night_glare_traffic", "dense_mixed_traffic")
    best_vis: Dict[str, Dict] = {}

    for item in tqdm(test_clips, desc="Pre-annotating test clips"):
        vpath = resolve_raw_video_path(item["video_path"])
        if not vpath.exists():
            continue
        cap = cv2.VideoCapture(str(vpath))
        total_raw = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        peak = int(item.get("raft_peak_frame", total_raw // 2))
        span = args.frames_per_clip * args.pair_step
        start = max(5, min(peak - span // 2, total_raw - span - args.pair_step - 5))

        cap.set(cv2.CAP_PROP_POS_FRAMES, int(start))
        sl = item["slice"]
        bottom_mask_y = int(480 * (1.0 - args.bottom_mask_frac))

        for k in range(args.frames_per_clip):
            raw_idx = start + k * args.pair_step
            ok, frame = cap.read()
            if not ok:
                break
            bgr = cv2.resize(frame, (640, 480))
            for _ in range(args.pair_step - 1):
                cap.read()

            # 1. YOLOv8n
            t0 = time.perf_counter()
            r8 = m_v8n.predict(bgr, classes=COCO_ROAD_CLASSES, conf=args.conf, imgsz=args.imgsz, device=device, half=use_half, verbose=False)[0]
            timings["yolov8n"].append((time.perf_counter() - t0) * 1000.0)
            d8 = extract_dets(r8, m_v8n.names, bottom_mask_y)

            # 2. YOLO11x
            t0 = time.perf_counter()
            r11 = m_11x.predict(bgr, classes=COCO_ROAD_CLASSES, conf=args.conf, imgsz=args.imgsz, device=device, half=use_half, verbose=False)[0]
            timings["yolo11x"].append((time.perf_counter() - t0) * 1000.0)
            d11 = extract_dets(r11, m_11x.names, bottom_mask_y)

            # 3. YOLOv8x-WorldV2 (open-vocab Indian road classes)
            t0 = time.perf_counter()
            rw = m_world.predict(bgr, conf=args.conf, imgsz=args.imgsz, device=device, half=use_half, verbose=False)[0]
            timings["yoloworld_x"].append((time.perf_counter() - t0) * 1000.0)
            dw = extract_dets(rw, rw.names, bottom_mask_y)

            non_coco_n = sum(1 for d in dw if d["class"] in NON_COCO_LABELS)
            total_counts["yolov8n"] += len(d8)
            total_counts["yolo11x"] += len(d11)
            total_counts["yoloworld_x"] += len(dw)

            sc = per_slice_counts[sl]
            sc["frames"] += 1
            sc["yolov8n"] += len(d8)
            sc["yolo11x"] += len(d11)
            sc["yoloworld_x"] += len(dw)
            sc["non_coco"] += non_coco_n

            for d in d8:
                v8n_class_counter[d["class"]] += 1
            for d in d11:
                y11x_class_counter[d["class"]] += 1
            for d in dw:
                world_class_counter[d["class"]] += 1

            records.append(
                {
                    "video_name": item["video_name"],
                    "slice": sl,
                    "light_cond": item["light_cond"],
                    "frame_idx": raw_idx,
                    "yolov8n": d8,
                    "yolo11x": d11,
                    "yoloworld_x": dw,
                }
            )

            if sl in vis_slices:
                vis_score = 3.0 * non_coco_n + (len(d11) - len(d8)) + 0.5 * len(dw)
                prev_best = best_vis.get(sl)
                if prev_best is None or vis_score > prev_best["score"]:
                    best_vis[sl] = {
                        "score": vis_score,
                        "video_name": item["video_name"],
                        "frame_idx": raw_idx,
                        "rgb": cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
                        "yolov8n": d8,
                        "yolo11x": d11,
                        "yoloworld_x": dw,
                    }

        cap.release()

    # Save silver annotations
    ann_path = out_dir / "test_silver_annotations.json"
    ann_path.write_text(json.dumps({"conf": args.conf, "imgsz": args.imgsz, "world_classes": INDIAN_WORLD_CLASSES, "records": records}))

    summary = {
        "n_clips": len(test_clips),
        "n_frames": len(records),
        "conf": args.conf,
        "total_detections": total_counts,
        "avg_ms_per_frame": {k: round(float(np.mean(v)), 2) for k, v in timings.items()},
        "per_slice": dict(per_slice_counts),
        "class_counts": {
            "yolov8n": dict(v8n_class_counter.most_common()),
            "yolo11x": dict(y11x_class_counter.most_common()),
            "yoloworld_x": dict(world_class_counter.most_common()),
        },
        "non_coco_total": int(sum(world_class_counter[c] for c in NON_COCO_LABELS)),
    }
    sum_path = out_dir / "comparison_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2))

    # Render 4x3 comparison grid
    rows = [sl for sl in vis_slices if sl in best_vis]
    fig, axes = plt.subplots(len(rows), 3, figsize=(18, 4.3 * len(rows)))
    if len(rows) == 1:
        axes = np.expand_dims(axes, 0)
    col_titles = [
        "YOLOv8n (COCO baseline)",
        "YOLO11x (SOTA COCO)",
        "YOLOv8x-WorldV2 (Open-Vocab Indian)",
    ]
    for ci, t in enumerate(col_titles):
        axes[0, ci].set_title(t, fontsize=11.5, fontweight="bold", pad=8)

    for ri, sl in enumerate(rows):
        b = best_vis[sl]
        draw_dets_ax(axes[ri, 0], b["rgb"], b["yolov8n"], args.bottom_mask_frac)
        axes[ri, 0].set_ylabel(f"{sl.replace('_day_or_any','')}\n(f={b['frame_idx']})", fontsize=10, fontweight="bold")
        axes[ri, 0].set_xlabel(f"{len(b['yolov8n'])} boxes", fontsize=9)

        draw_dets_ax(axes[ri, 1], b["rgb"], b["yolo11x"], args.bottom_mask_frac)
        axes[ri, 1].set_xlabel(f"{len(b['yolo11x'])} boxes", fontsize=9)

        draw_dets_ax(axes[ri, 2], b["rgb"], b["yoloworld_x"], args.bottom_mask_frac)
        nc = sum(1 for d in b["yoloworld_x"] if d["class"] in NON_COCO_LABELS)
        axes[ri, 2].set_xlabel(f"{len(b['yoloworld_x'])} boxes ({nc} non-COCO magenta)", fontsize=9)

    plt.tight_layout()
    fig_path = out_dir / "sota_vs_yolov8n_grid.png"
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"\n=== SOTA PRE-ANNOTATION SUMMARY ({len(records)} held-out test frames, conf={args.conf}) ===")
    for m in ("yolov8n", "yolo11x", "yoloworld_x"):
        print(f"  {m:12s}: {total_counts[m]:5d} boxes ({total_counts[m]/max(len(records),1):.2f}/frame) | {summary['avg_ms_per_frame'][m]:.2f} ms/frame")
    print(f"  Non-COCO Indian-road actors (magenta): {summary['non_coco_total']}")
    print("  Top YOLOWorld classes:", world_class_counter.most_common(12))
    print(f"Saved annotations: {ann_path}")
    print(f"Saved summary:     {sum_path}")
    print(f"Saved grid:        {fig_path}")


if __name__ == "__main__":
    main()
