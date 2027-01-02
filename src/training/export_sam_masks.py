"""SAM 2.1 box-prompted instance mask exporter (COCO + YOLO-Seg).

Reads an existing YOLO-detection dataset (e.g. ``data/cache/distill_indian_10cls``),
prompts Ultralytics ``SAM`` (``sam2.1_t.pt`` / ``sam2.1_s.pt`` / ``sam2.1_b.pt``)
with those teacher boxes, and exports BOTH:
  - YOLO-Seg polygon labels (``labels/{train,val,test}/*.txt``) +
    ``indian_helmet_10cls_seg.yaml`` (for ``yolo11s-seg.pt``)
  - COCO instance-segmentation JSON (``annotations/instances_{train,val,test}.json``)
    (ready for torchvision Mask R-CNN / Detectron2 / MMDetection)

Images are symlinked into ``out_dir/images/<split>`` to avoid duplicating JPEGs.
``torch`` and ``ultralytics`` are imported lazily inside the GPU pass so pure-CPU
helpers, ``--dry-run``, and unit tests run with zero ML imports.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.features.fused_tracker import FUSED_ID_TO_NAME

SPLITS: Tuple[str, ...] = ("train", "val", "test")
DEFAULT_DATA_DIR = "data/cache/distill_indian_10cls"
DEFAULT_OUT_DIR = "data/cache/distill_indian_10cls_seg"
DEFAULT_SAM_WEIGHTS = "sam2.1_t.pt"


def is_ego_speedo_box(
    xyxy: Sequence[float],
    img_w: int,
    img_h: int,
    y2_frac: float = 0.96,
    min_w_frac: float = 0.35,
    min_cy_frac: float = 0.78,
) -> bool:
    """Return True for wide bottom-touching ego motorcycle/speedometer boxes."""
    x1, y1, x2, y2 = [float(v) for v in xyxy]
    w = max(0.0, x2 - x1)
    cy = 0.5 * (y1 + y2)
    return (
        y2 >= y2_frac * img_h
        and w >= min_w_frac * img_w
        and cy >= min_cy_frac * img_h
    )


def parse_yolo_det_label(
    label_path: Path,
    img_w: int,
    img_h: int,
    filter_ego_speedo: bool = True,
) -> List[Tuple[int, List[float]]]:
    """Read normalized YOLO det lines into ``[(cls_id, [x1, y1, x2, y2]), ...]``."""
    if not label_path.exists():
        return []
    out: List[Tuple[int, List[float]]] = []
    for raw in label_path.read_text(encoding="utf-8").splitlines():
        parts = raw.strip().split()
        if len(parts) != 5:
            continue
        cls_id = int(parts[0])
        cx, cy, bw, bh = (float(p) for p in parts[1:])
        x1 = max(0.0, min(float(img_w), (cx - 0.5 * bw) * img_w))
        y1 = max(0.0, min(float(img_h), (cy - 0.5 * bh) * img_h))
        x2 = max(0.0, min(float(img_w), (cx + 0.5 * bw) * img_w))
        y2 = max(0.0, min(float(img_h), (cy + 0.5 * bh) * img_h))
        if (x2 - x1) <= 1.0 or (y2 - y1) <= 1.0:
            continue
        if filter_ego_speedo and is_ego_speedo_box((x1, y1, x2, y2), img_w, img_h):
            continue
        out.append((cls_id, [x1, y1, x2, y2]))
    return out


def simplify_polygon(
    poly_xy: np.ndarray,
    img_w: int,
    img_h: int,
    epsilon_frac: float = 0.004,
    max_points: int = 80,
) -> Optional[np.ndarray]:
    """Clamp, simplify (Douglas-Peucker), and validate a polygon ``(N, 2)``."""
    pts = np.asarray(poly_xy, dtype=np.float32).reshape(-1, 2)
    if len(pts) < 3:
        return None
    pts[:, 0] = np.clip(pts[:, 0], 0.0, float(img_w))
    pts[:, 1] = np.clip(pts[:, 1], 0.0, float(img_h))

    if len(pts) > 12:
        import cv2  # lazy CPU OpenCV import

        peri = float(cv2.arcLength(pts.reshape(-1, 1, 2), closed=True))
        eps = max(1.0, epsilon_frac * peri)
        approx = cv2.approxPolyDP(pts.reshape(-1, 1, 2), eps, closed=True)
        pts = approx.reshape(-1, 2).astype(np.float32)

    if len(pts) > max_points:
        idxs = np.linspace(0, len(pts) - 1, max_points, dtype=int)
        pts = pts[idxs]

    if len(pts) < 3:
        return None
    if polygon_area(pts) < 4.0:
        return None
    return pts


def polygon_area(pts: np.ndarray) -> float:
    """Shoelace polygon area in pixel^2."""
    p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    if len(p) < 3:
        return 0.0
    x, y = p[:, 0], p[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def polygon_to_yolo_seg_line(
    cls_id: int,
    pts: np.ndarray,
    img_w: int,
    img_h: int,
) -> str:
    """Format a polygon as a normalized YOLO-Seg label line."""
    inv_w = 1.0 / max(float(img_w), 1.0)
    inv_h = 1.0 / max(float(img_h), 1.0)
    coords = []
    for x, y in np.asarray(pts, dtype=np.float32).reshape(-1, 2):
        xn = min(1.0, max(0.0, float(x) * inv_w))
        yn = min(1.0, max(0.0, float(y) * inv_h))
        coords.append(f"{xn:.6f} {yn:.6f}")
    return f"{int(cls_id)} " + " ".join(coords)


def polygon_to_coco_annotation(
    ann_id: int,
    image_id: int,
    cls_id: int,
    pts: np.ndarray,
) -> Dict:
    """Build one COCO instance-segmentation annotation (``category_id = cls_id + 1``)."""
    p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    x1, y1 = float(p[:, 0].min()), float(p[:, 1].min())
    x2, y2 = float(p[:, 0].max()), float(p[:, 1].max())
    return {
        "id": int(ann_id),
        "image_id": int(image_id),
        "category_id": int(cls_id) + 1,  # COCO categories are 1-indexed
        "segmentation": [[round(float(v), 2) for v in p.reshape(-1)]],
        "area": round(polygon_area(p), 2),
        "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
        "iscrowd": 0,
    }


def coco_categories() -> List[Dict]:
    """Return 1-indexed COCO category records matching ``FUSED_ID_TO_NAME``."""
    return [
        {"id": int(cid) + 1, "name": str(name), "supercategory": "road_user"}
        for cid, name in sorted(FUSED_ID_TO_NAME.items())
    ]


def _coco_anns_from_seg_label(
    label_path: Path,
    image_id: int,
    img_w: int,
    img_h: int,
    ann_id_start: int,
) -> Tuple[List[Dict], int, Counter]:
    """Re-read an existing YOLO-Seg label file into COCO instance annotations.

    Keeps the COCO JSON 100% complete under ``--resume``: previously exported
    polygons are restored without re-running SAM. Returns
    ``(annotations, next_ann_id, per-class counts)``.
    """
    anns: List[Dict] = []
    counts: Counter = Counter()
    ann_id = int(ann_id_start)
    if not label_path.exists():
        return anns, ann_id, counts
    for raw in label_path.read_text(encoding="utf-8").splitlines():
        parts = raw.strip().split()
        if len(parts) < 7 or len(parts) % 2 != 1:
            continue  # need cls id + >= 3 (x, y) pairs
        cls_id = int(parts[0])
        xs = np.asarray([float(v) for v in parts[1::2]], dtype=np.float64)
        ys = np.asarray([float(v) for v in parts[2::2]], dtype=np.float64)
        pts = np.column_stack((xs * float(img_w), ys * float(img_h)))
        pts[:, 0] = np.clip(pts[:, 0], 0.0, float(img_w))
        pts[:, 1] = np.clip(pts[:, 1], 0.0, float(img_h))
        if polygon_area(pts) < 4.0:
            continue
        anns.append(polygon_to_coco_annotation(ann_id, image_id, cls_id, pts))
        ann_id += 1
        counts[FUSED_ID_TO_NAME.get(cls_id, str(cls_id))] += 1
    return anns, ann_id, counts


def write_seg_dataset_yaml(dataset_root: Path) -> Path:
    """Write ``indian_helmet_10cls_seg.yaml`` matching ``FUSED_ID_TO_NAME``."""
    yaml_path = Path(dataset_root) / "indian_helmet_10cls_seg.yaml"
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"path: {Path(dataset_root).resolve()}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "names:",
    ]
    for cid, name in sorted(FUSED_ID_TO_NAME.items()):
        lines.append(f"  {int(cid)}: {name}")
    yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return yaml_path


def _ensure_image_symlink(src_dir: Path, dst_dir: Path) -> None:
    """Create per-file symlinks in ``dst_dir`` pointing to JPEGs in ``src_dir``.

    Avoids directory-level symlinks because Ultralytics resolves them before
    mapping ``/images/`` -> ``/labels/``, which would read detection labels
    instead of the exported seg polygon labels.
    """
    if dst_dir.is_symlink():
        dst_dir.unlink()
    dst_dir.mkdir(parents=True, exist_ok=True)
    for img in sorted(src_dir.glob("*.jpg")):
        link = dst_dir / img.name
        if not link.exists():
            os.symlink(img.resolve(), link)


def _resolve_path(raw: str) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else REPO_ROOT / p


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prompt SAM 2.1 with teacher boxes and export COCO + YOLO-Seg masks."
    )
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--sam-weights", default=DEFAULT_SAM_WEIGHTS, help="e.g. sam2.1_t.pt, sam2.1_s.pt")
    parser.add_argument("--splits", nargs="+", choices=list(SPLITS), default=list(SPLITS),
                        help="Splits to process (default: all three).")
    parser.add_argument("--resume", action="store_true", default=False,
                        help="Skip SAM for images whose YOLO-Seg label already exists under "
                             "out_dir/labels/<split>/; existing polygons are re-read into the "
                             "COCO JSON so it stays 100%% complete.")
    parser.add_argument("--max-images-per-split", type=int, default=0, help="0 = all images")
    parser.add_argument("--epsilon-frac", type=float, default=0.004, help="Polygon simplification ratio")
    parser.add_argument("--max-points", type=int, default=80, help="Max polygon vertices per mask")
    parser.add_argument("--no-filter-ego-speedo", action="store_true", help="Disable wide bottom ego-box filter")
    parser.add_argument("--dry-run", action="store_true", help="Print plan and exit 0 with zero GPU imports")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    data_dir = _resolve_path(args.data_dir)
    out_dir = _resolve_path(args.out_dir)

    if not data_dir.exists():
        print(f"error: data dir not found: {data_dir}", file=sys.stderr)
        return 1

    split_images: Dict[str, List[Path]] = {}
    splits_active = [s for s in SPLITS if s in set(args.splits)]
    for split in splits_active:
        imgs = sorted((data_dir / "images" / split).glob("*.jpg"))
        if args.max_images_per_split > 0:
            imgs = imgs[: args.max_images_per_split]
        split_images[split] = imgs

    total_imgs = sum(len(v) for v in split_images.values())
    if args.dry_run:
        plan = {
            "mode": "dry-run",
            "data_dir": str(data_dir),
            "out_dir": str(out_dir),
            "sam_weights": args.sam_weights,
            "splits": {s: len(v) for s, v in split_images.items()},
            "total_images": total_imgs,
            "filter_ego_speedo": not args.no_filter_ego_speedo,
            "resume": bool(args.resume),
            "exports": ["YOLO-Seg labels + yaml", "COCO instances_{split}.json"],
        }
        print(json.dumps(plan, indent=2))
        return 0

    # ---- Lazy ML imports ONLY here (dry-run & unit tests stay GPU-free) ----
    import cv2
    import torch
    from ultralytics import SAM

    device = "0" if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t_start = time.perf_counter()
    print(f"[sam-export] loading {args.sam_weights} on device={device} | {total_imgs} images")
    sam = SAM(args.sam_weights)

    filter_ego = not args.no_filter_ego_speedo
    out_dir.mkdir(parents=True, exist_ok=True)
    ann_dir = out_dir / "annotations"
    ann_dir.mkdir(parents=True, exist_ok=True)

    summary_counts: Dict[str, Dict] = {}
    total_masks = 0
    total_boxes_prompted = 0
    total_dropped_ego = 0
    total_skipped_poly = 0
    total_resumed = 0

    for split in splits_active:
        imgs = split_images[split]
        _ensure_image_symlink(data_dir / "images" / split, out_dir / "images" / split)
        lbl_out_dir = out_dir / "labels" / split
        lbl_out_dir.mkdir(parents=True, exist_ok=True)

        coco_images: List[Dict] = []
        coco_anns: List[Dict] = []
        class_counts: Counter = Counter()
        ann_id = 1
        split_masks = 0

        for idx, img_p in enumerate(imgs, start=1):
            lbl_out = lbl_out_dir / f"{img_p.stem}.txt"
            if args.resume and lbl_out.exists():
                # Resume: skip SAM prompting; re-read the existing YOLO-Seg
                # polygons into COCO so instances_<split>.json stays complete.
                frame = cv2.imread(str(img_p))
                if frame is None:
                    continue
                h, w = frame.shape[:2]
                coco_images.append({
                    "id": idx,
                    "file_name": img_p.name,
                    "width": int(w),
                    "height": int(h),
                })
                resumed_anns, ann_id, resumed_counts = _coco_anns_from_seg_label(
                    lbl_out, idx, w, h, ann_id
                )
                coco_anns.extend(resumed_anns)
                class_counts.update(resumed_counts)
                split_masks += len(resumed_anns)
                total_masks += len(resumed_anns)
                total_resumed += 1
                continue

            frame = cv2.imread(str(img_p))
            if frame is None:
                continue
            h, w = frame.shape[:2]
            lbl_in = data_dir / "labels" / split / f"{img_p.stem}.txt"

            raw_unfiltered = parse_yolo_det_label(lbl_in, w, h, filter_ego_speedo=False)
            det_items = parse_yolo_det_label(lbl_in, w, h, filter_ego_speedo=filter_ego)
            total_dropped_ego += max(0, len(raw_unfiltered) - len(det_items))

            coco_images.append({
                "id": idx,
                "file_name": img_p.name,
                "width": int(w),
                "height": int(h),
            })

            seg_lines: List[str] = []
            if det_items:
                bboxes = [box for _, box in det_items]
                total_boxes_prompted += len(bboxes)
                res = sam.predict(frame, bboxes=bboxes, device=device, verbose=False)[0]
                polys = res.masks.xy if (res.masks is not None and res.masks.xy is not None) else []
                for (cls_id, _), poly_xy in zip(det_items, polys):
                    pts = simplify_polygon(
                        poly_xy,
                        w,
                        h,
                        epsilon_frac=args.epsilon_frac,
                        max_points=args.max_points,
                    )
                    if pts is None:
                        total_skipped_poly += 1
                        continue
                    seg_lines.append(polygon_to_yolo_seg_line(cls_id, pts, w, h))
                    coco_anns.append(polygon_to_coco_annotation(ann_id, idx, cls_id, pts))
                    ann_id += 1
                    split_masks += 1
                    total_masks += 1
                    class_counts[FUSED_ID_TO_NAME.get(cls_id, str(cls_id))] += 1

            lbl_out.write_text(
                ("\n".join(seg_lines) + "\n") if seg_lines else "",
                encoding="utf-8",
            )

            if idx % 200 == 0 or idx == len(imgs):
                elapsed = time.perf_counter() - t_start
                print(f"  [{split}] {idx}/{len(imgs)} imgs | masks={split_masks} | {elapsed:.1f}s")

        coco_payload = {
            "info": {
                "description": "Indian Helmet-Cam 10-Class SAM 2.1 Proxy Instance Masks",
                "sam_weights": args.sam_weights,
                "source_dataset": str(data_dir),
            },
            "categories": coco_categories(),
            "images": coco_images,
            "annotations": coco_anns,
        }
        coco_path = ann_dir / f"instances_{split}.json"
        coco_path.write_text(json.dumps(coco_payload), encoding="utf-8")
        summary_counts[split] = {
            "images": len(coco_images),
            "masks": split_masks,
            "class_counts": dict(class_counts.most_common()),
            "coco_json": str(coco_path),
        }

    yaml_path = write_seg_dataset_yaml(out_dir)
    peak_vram_mib = (
        round(torch.cuda.max_memory_allocated() / 1024 ** 2, 1)
        if torch.cuda.is_available()
        else 0.0
    )
    elapsed_s = round(time.perf_counter() - t_start, 2)

    del sam
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    summary = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "sam_weights": args.sam_weights,
        "source_data_dir": str(data_dir),
        "out_dir": str(out_dir),
        "seg_yaml": str(yaml_path),
        "total_images": total_imgs,
        "total_boxes_prompted": total_boxes_prompted,
        "total_masks_exported": total_masks,
        "total_dropped_ego_speedo": total_dropped_ego,
        "total_skipped_degenerate_polys": total_skipped_poly,
        "resume": bool(args.resume),
        "total_resumed": total_resumed,
        "elapsed_s": elapsed_s,
        "peak_vram_mib": peak_vram_mib,
        "splits": summary_counts,
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[sam-export] DONE in {elapsed_s}s | masks={total_masks}/{total_boxes_prompted} | "
          f"ego_dropped={total_dropped_ego} | peak_vram={peak_vram_mib} MiB")
    print(f"[sam-export] summary -> {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
