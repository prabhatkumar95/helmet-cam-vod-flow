"""
Fuse `yolo11x` (best dense COCO recall) and `yolov8x-worldv2` (open-vocab Indian-road
classes) into a single clean silver annotation manifest for the 300 held-out test frames.

Rules:
  1. Normalize synonyms:
       - {"tuk tuk", "auto rickshaw", "e-rickshaw"} -> "auto_rickshaw"
       - "pedestrian" -> "person"
       - "cyclist" -> "bicycle"
       - "scooter" -> "motorcycle"
  2. Prefer `yoloworld_x` non-COCO detections (`auto_rickshaw`, `handcart`, `cow`, `dog`):
       - When a `yoloworld_x` `auto_rickshaw` box overlaps a `yolo11x` `truck`/`bus`/`car`
         box with IoU >= `override_iou`, replace that mislabeled COCO box with `auto_rickshaw`.
  3. Keep all remaining `yolo11x` detections (best box tightness & night recall).
  4. Export:
       - `runs/gold_preannotations/fused_silver_test.json`
       - `runs/gold_preannotations/verify_sheet.csv` (1 row per held-out test clip, human-editable)
"""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parents[2]

LABEL_SYNONYMS: Dict[str, str] = {
    "tuk tuk": "auto_rickshaw",
    "auto rickshaw": "auto_rickshaw",
    "e-rickshaw": "auto_rickshaw",
    "pedestrian": "person",
    "cyclist": "bicycle",
    "scooter": "motorcycle",
}
NON_COCO_CANONICAL = {"auto_rickshaw", "handcart", "cow", "dog"}
VRU_CANONICAL = {"person", "bicycle", "motorcycle", "auto_rickshaw", "handcart"}


def canonicalize_label(cls_name: str) -> str:
    return LABEL_SYNONYMS.get(cls_name, cls_name)


def box_iou(a: List[float], b: List[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = area_a + area_b - inter
    return inter / denom if denom > 0.0 else 0.0


def fuse_frame_detections(
    yolo11x_dets: List[Dict],
    world_dets: List[Dict],
    override_iou: float = 0.50,
    dedup_iou: float = 0.55,
    min_non_coco_conf: float = 0.25,
) -> List[Dict]:
    """
    Fuse closed-set `yolo11x` detections with open-vocab `yolov8x-worldv2`
    non-COCO Indian-road detections.
    """
    non_coco_keep: List[Dict] = []
    for d in world_dets:
        canon = canonicalize_label(d["class"])
        if canon in NON_COCO_CANONICAL and float(d["conf"]) >= min_non_coco_conf:
            non_coco_keep.append(
                {
                    "class": canon,
                    "conf": round(float(d["conf"]), 4),
                    "xyxy": list(d["xyxy"]),
                    "source": "yoloworld_x",
                    "is_non_coco": True,
                }
            )

    # Deduplicate non-COCO boxes (e.g. overlapping `tuk tuk` + `auto rickshaw`) by keeping higher conf
    non_coco_keep.sort(key=lambda x: x["conf"], reverse=True)
    dedup_non_coco: List[Dict] = []
    for cand in non_coco_keep:
        if any(box_iou(cand["xyxy"], kept["xyxy"]) >= dedup_iou for kept in dedup_non_coco):
            continue
        dedup_non_coco.append(cand)

    # Keep yolo11x detections unless overridden by a non-COCO auto_rickshaw/handcart box
    fused: List[Dict] = list(dedup_non_coco)
    overridden = 0
    for d in yolo11x_dets:
        canon = canonicalize_label(d["class"])
        box = list(d["xyxy"])
        if canon in {"truck", "bus", "car"} and any(
            nc["class"] in {"auto_rickshaw", "handcart"} and box_iou(box, nc["xyxy"]) >= override_iou
            for nc in dedup_non_coco
        ):
            overridden += 1
            continue
        fused.append(
            {
                "class": canon,
                "conf": round(float(d["conf"]), 4),
                "xyxy": box,
                "source": "yolo11x",
                "is_non_coco": False,
            }
        )

    return fused


def main():
    parser = argparse.ArgumentParser(description="Fuse yolo11x and yoloworld_x silver annotations.")
    parser.add_argument(
        "--input",
        type=str,
        default=str(REPO_ROOT / "runs/gold_preannotations/test_silver_annotations.json"),
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(REPO_ROOT / "runs/gold_preannotations"),
    )
    args = parser.parse_args()

    in_path = Path(args.input)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw = json.loads(in_path.read_text())
    records = raw["records"]

    fused_records = []
    cls_counter = Counter()
    src_counter = Counter()
    per_clip: Dict[str, Dict] = {}

    for rec in records:
        fused_dets = fuse_frame_detections(rec["yolo11x"], rec["yoloworld_x"])
        for d in fused_dets:
            cls_counter[d["class"]] += 1
            src_counter[d["source"]] += 1
        n_vru = sum(1 for d in fused_dets if d["class"] in VRU_CANONICAL)
        n_nc = sum(1 for d in fused_dets if d["is_non_coco"])

        fused_records.append(
            {
                "video_name": rec["video_name"],
                "slice": rec["slice"],
                "light_cond": rec["light_cond"],
                "frame_idx": rec["frame_idx"],
                "detections": fused_dets,
                "num_total": len(fused_dets),
                "num_vru": n_vru,
                "num_non_coco": n_nc,
            }
        )

        vn = rec["video_name"]
        if vn not in per_clip:
            per_clip[vn] = {
                "video_name": vn,
                "slice": rec["slice"],
                "light_cond": rec["light_cond"],
                "frames": 0,
                "sum_total": 0,
                "sum_vru": 0,
                "sum_non_coco": 0,
                "peak_frame_idx": rec["frame_idx"],
                "peak_score": -1,
            }
        pc = per_clip[vn]
        pc["frames"] += 1
        pc["sum_total"] += len(fused_dets)
        pc["sum_vru"] += n_vru
        pc["sum_non_coco"] += n_nc
        sc = 3 * n_nc + n_vru
        if sc > pc["peak_score"]:
            pc["peak_score"] = sc
            pc["peak_frame_idx"] = rec["frame_idx"]

    fused_payload = {
        "n_frames": len(fused_records),
        "n_clips": len(per_clip),
        "total_boxes": int(sum(cls_counter.values())),
        "source_counts": dict(src_counter),
        "class_counts": dict(cls_counter.most_common()),
        "records": fused_records,
    }
    fused_path = out_dir / "fused_silver_test.json"
    fused_path.write_text(json.dumps(fused_payload))

    # Export human-in-the-loop verification CSV (1 row per held-out test clip)
    sheet_path = out_dir / "verify_sheet.csv"
    fieldnames = [
        "video_name",
        "slice",
        "light_cond",
        "peak_frame_idx",
        "frames",
        "avg_boxes",
        "avg_vru",
        "total_non_coco",
        "verified_hazard_sectors",
        "has_missed_actor",
        "has_false_alarm",
        "notes",
    ]
    with open(sheet_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for pc in sorted(per_clip.values(), key=lambda x: (x["slice"], x["video_name"])):
            nf = max(pc["frames"], 1)
            w.writerow(
                {
                    "video_name": pc["video_name"],
                    "slice": pc["slice"],
                    "light_cond": pc["light_cond"],
                    "peak_frame_idx": pc["peak_frame_idx"],
                    "frames": pc["frames"],
                    "avg_boxes": round(pc["sum_total"] / nf, 2),
                    "avg_vru": round(pc["sum_vru"] / nf, 2),
                    "total_non_coco": pc["sum_non_coco"],
                    "verified_hazard_sectors": "",
                    "has_missed_actor": "",
                    "has_false_alarm": "",
                    "notes": "",
                }
            )

    print(f"Fused {len(fused_records)} frames across {len(per_clip)} clips -> {fused_path}")
    print(f"Total boxes: {fused_payload['total_boxes']} | sources={fused_payload['source_counts']}")
    print("Class counts:", dict(cls_counter.most_common()))
    print(f"Verification CSV -> {sheet_path}")


if __name__ == "__main__":
    main()
