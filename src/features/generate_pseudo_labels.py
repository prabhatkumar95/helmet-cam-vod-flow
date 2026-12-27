import argparse
import json
from pathlib import Path
from typing import List

import torch
from tqdm import tqdm
from ultralytics import YOLO


# COCO vulnerable road user (VRU) classes: person, bicycle, motorcycle
DEFAULT_VRU_CLASSES = [0, 1, 3]


def generate_labels_for_video(
    model: YOLO,
    video_dir: Path,
    vru_classes: List[int],
    conf_thresh: float,
    imgsz: int,
    batch_size: int,
    device: str,
    output_name: str,
    overwrite: bool = False,
) -> dict:
    meta_path = video_dir / "metadata.json"
    out_path = video_dir / output_name
    if not meta_path.exists():
        return {"status": "no_metadata", "frames": 0, "positives": 0}
    if out_path.exists() and not overwrite:
        data = json.loads(out_path.read_text())
        return {
            "status": "skipped",
            "frames": data.get("num_frames", 0),
            "positives": data.get("num_positive_frames", 0),
        }

    meta = json.loads(meta_path.read_text())
    extracted = int(meta.get("extracted_frames", 0))
    if extracted == 0:
        return {"status": "empty", "frames": 0, "positives": 0}

    frames_dir = video_dir / "frames"
    frame_paths = sorted(frames_dir.glob("frame_*.jpg"))
    if not frame_paths:
        return {"status": "empty", "frames": 0, "positives": 0}

    frames_out = {}
    positive_count = 0

    for start in range(0, len(frame_paths), batch_size):
        chunk = [str(p) for p in frame_paths[start : start + batch_size]]
        results = model.predict(
            source=chunk,
            classes=vru_classes,
            conf=conf_thresh,
            imgsz=imgsz,
            device=device,
            half=(device != "cpu"),
            verbose=False,
        )
        for p_str, res in zip(chunk, results):
            frame_stem = Path(p_str).stem  # e.g. frame_0000
            frame_idx = int(frame_stem.split("_")[-1])
            boxes_xyxy = []
            max_conf = 0.0
            if res.boxes is not None and len(res.boxes) > 0:
                xyxy = res.boxes.xyxy.cpu().tolist()
                confs = res.boxes.conf.cpu().tolist()
                clss = res.boxes.cls.cpu().tolist()
                for box, c, cls_id in zip(xyxy, confs, clss):
                    boxes_xyxy.append(
                        [int(cls_id), round(float(c), 4), *[round(float(v), 1) for v in box]]
                    )
                    if c > max_conf:
                        max_conf = float(c)
            label = 1 if boxes_xyxy else 0
            positive_count += label
            frames_out[str(frame_idx)] = {
                "label": label,
                "num_vru": len(boxes_xyxy),
                "max_conf": round(max_conf, 4),
                "boxes": boxes_xyxy,
            }

    payload = {
        "model": str(model.ckpt_path) if hasattr(model, "ckpt_path") else "yolov8n.pt",
        "vru_classes": vru_classes,
        "conf_thresh": conf_thresh,
        "imgsz": imgsz,
        "num_frames": len(frames_out),
        "num_positive_frames": positive_count,
        "frames": frames_out,
    }
    with open(out_path, "w") as f:
        json.dump(payload, f)

    return {"status": "done", "frames": len(frames_out), "positives": positive_count}


def main():
    parser = argparse.ArgumentParser(description="Generate YOLOv8 VRU pseudo-labels for cached frames.")
    parser.add_argument("--subset", type=str, default="100", choices=["100", "500"])
    parser.add_argument("--weights", type=str, default=None, help="Path to YOLO weights.")
    parser.add_argument("--output-name", type=str, default="labels_yolov8n.json")
    parser.add_argument("--classes", type=int, nargs="+", default=DEFAULT_VRU_CLASSES)
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", type=str, default="0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[2]
    cache_root = project_root / "data" / "cache" / args.subset
    weights_path = Path(args.weights) if args.weights else project_root / "data" / "yolov8n.pt"

    if not cache_root.exists():
        raise FileNotFoundError(f"Cache directory not found: {cache_root}")
    if not weights_path.exists():
        raise FileNotFoundError(f"YOLO weights not found: {weights_path}")

    video_dirs = sorted(d for d in cache_root.iterdir() if d.is_dir())
    print(f"Generating pseudo-labels for {len(video_dirs)} cached videos in {cache_root}")
    print(f"Weights: {weights_path} | classes={args.classes} | conf={args.conf} | device={args.device} | bs={args.batch_size}")

    model = YOLO(str(weights_path))

    total_frames = 0
    total_pos = 0
    done = skipped = empty = 0

    for vdir in tqdm(video_dirs, desc="Pseudo-labeling"):
        res = generate_labels_for_video(
            model=model,
            video_dir=vdir,
            vru_classes=args.classes,
            conf_thresh=args.conf,
            imgsz=args.imgsz,
            batch_size=args.batch_size,
            device=args.device,
            output_name=args.output_name,
            overwrite=args.overwrite,
        )
        total_frames += res["frames"]
        total_pos += res["positives"]
        if res["status"] == "done":
            done += 1
        elif res["status"] == "skipped":
            skipped += 1
        else:
            empty += 1

    pct = (100.0 * total_pos / total_frames) if total_frames else 0.0
    print(f"Complete: done={done}, skipped={skipped}, empty={empty}")
    print(f"Frames: {total_frames} | positive (VRU present): {total_pos} ({pct:.1f}%)")


if __name__ == "__main__":
    main()
