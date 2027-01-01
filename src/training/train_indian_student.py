"""T13: Distill the Indian 10-class student detector (RTX 3090 co-tenancy safe).

Sequential 2-pass recipe (pass 1 = `src/training/extract_distill_dataset.py`,
pass 2 = this script):

    python src/training/train_indian_student.py --dry-run   # CPU-only plan, zero GPU imports
    python src/training/train_indian_student.py             # real train + test eval + export

`torch` / `ultralytics` are imported strictly lazily inside the real-mode branch
of `main()` so CPU unit tests and `--dry-run` run with zero GPU imports.
Default kwargs are tuned to co-run on a shared RTX 3090 (AMP + cosine LR, no
cache, deterministic, modest batch/VRAM footprint).
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]

# Canonical 10-class student label order (mirrors src.features.fused_tracker.FUSED_CLASSES).
FUSED_CLASSES: List[str] = [
    "person", "bicycle", "car", "motorcycle", "bus", "truck",
    "auto_rickshaw", "handcart", "cow", "dog",
]

# Classes whose AP@50 we always call out explicitly in metrics.json.
HIGHLIGHT_CLASSES: List[str] = ["auto_rickshaw", "motorcycle", "person", "handcart", "cow", "dog"]

# Transparent VRAM heuristic anchors (GB, fp16 AMP, RTX 3090): yolo11n ~ half of yolo11s.
_BASE_VRAM_GB: Dict[str, float] = {"yolo11n": 2.6, "yolo11s": 4.8, "yolo11m": 8.9}


def build_train_kwargs(data_yaml: Path, out_project: Path, epochs: int = 25, batch: int = 16,
                       imgsz: int = 640, workers: int = 4, patience: int = 6,
                       device: str = "0") -> Dict:
    """Ultralytics `model.train(...)` kwargs with RTX 3090 co-tenancy-safe defaults.

    Pure CPU helper: no torch/ultralytics imports, safe for unit tests and --dry-run.
    """
    return {
        "data": str(data_yaml),
        "project": str(out_project),
        "name": "train",
        "exist_ok": True,
        "epochs": int(epochs),
        "batch": int(batch),
        "imgsz": int(imgsz),
        "workers": int(workers),
        "patience": int(patience),
        "device": device,
        "amp": True,
        "cos_lr": True,
        "close_mosaic": 5,
        "cache": False,
        "seed": 42,
        "deterministic": True,
    }


def estimate_vram_gb(base_model: str, batch: int, imgsz: int) -> float:
    """Transparent VRAM heuristic for co-tenancy budgeting (NOT a measurement).

    Anchored at ~4.8 GB for `yolo11s` @ batch=16, imgsz=640 (fp16 AMP), then
    scaled linearly with `batch`, quadratically with `(imgsz/640)**2`, and by a
    per-model factor (`yolo11n` ~ 2.6 GB, i.e. ~0.54x of yolo11s).
    """
    stem = Path(str(base_model)).stem.lower()
    base = _BASE_VRAM_GB.get(stem, _BASE_VRAM_GB["yolo11s"])
    scale = (float(batch) / 16.0) * (float(imgsz) / 640.0) ** 2
    return round(base * scale, 2)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Distill/train the Indian 10-class student detector (RTX 3090 co-tenancy safe).")
    p.add_argument("--data-yaml", default="data/cache/distill_indian_10cls/indian_helmet_10cls.yaml",
                   help="YOLO dataset yaml produced by extract_distill_dataset.py (pass 1).")
    p.add_argument("--base-model", default="yolo11s.pt",
                   help="Pretrained backbone to fine-tune, e.g. yolo11s.pt or yolo11n.pt.")
    p.add_argument("--out-dir", default="runs/indian_student",
                   help="Run directory; training lands in <out-dir>/train/, metrics.json in <out-dir>/.")
    p.add_argument("--export-best", default="weights/student/yolo11s_indian.pt",
                   help="Where best.pt is copied for the real-time pipeline to auto-detect.")
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--device", default="0", help='Ultralytics device string, e.g. "0" or "cpu".')
    p.add_argument("--eval-only", action="store_true",
                   help="Skip training; evaluate the existing best.pt under --out-dir and re-export.")
    p.add_argument("--dry-run", action="store_true",
                   help="Print the exact training plan JSON + estimated VRAM and exit 0 (no GPU/weights/data needed).")
    return p


def _find_best_pt(out_dir: Path) -> Path:
    """Locate the freshest best.pt under the run dir (works for <out>/train/weights/best.pt layouts)."""
    candidates = list(out_dir.rglob("best.pt"))
    if not candidates:
        raise FileNotFoundError(
            f"No best.pt found under {out_dir}; run without --eval-only first "
            f"(or point --out-dir at a previous run).")
    return max(candidates, key=lambda p: p.stat().st_mtime)


def _per_class_ap50(val_metrics) -> Dict[str, float]:
    """Per-class AP@50 from an ultralytics DetMetrics object (class name -> AP)."""
    out: Dict[str, float] = {}
    box = getattr(val_metrics, "box", None)
    names = getattr(val_metrics, "names", {}) or {}
    all_ap = getattr(box, "all_ap", None) if box is not None else None
    if all_ap is not None and len(all_ap):
        for cid in range(len(all_ap)):
            out[str(names.get(cid, cid))] = round(float(all_ap[cid][0]), 4)
    return out


def _measure_fp16_latency(model, device: str, imgsz: int, warmup: int = 10, runs: int = 50) -> Dict:
    """FP16 inference latency on a synthetic frame (throughput proxy, no dataset I/O)."""
    import numpy as np
    import torch

    frame = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
    for _ in range(warmup):
        model.predict(frame, imgsz=imgsz, device=device, half=True, verbose=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(runs):
        model.predict(frame, imgsz=imgsz, device=device, half=True, verbose=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / max(runs, 1)
    return {"ms_per_frame": round(dt * 1000.0, 2), "fps": round(1.0 / dt, 1) if dt > 0 else 0.0}


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    data_yaml = Path(args.data_yaml)
    out_dir = Path(args.out_dir)
    train_kwargs = build_train_kwargs(
        data_yaml, out_dir, epochs=args.epochs, batch=args.batch, imgsz=args.imgsz,
        workers=args.workers, patience=args.patience, device=args.device)
    est_vram_gb = estimate_vram_gb(args.base_model, args.batch, args.imgsz)

    if args.dry_run:
        plan = {
            "mode": "dry-run",
            "note": "CPU-only plan; no GPU, weights, or extracted images required.",
            "base_model": args.base_model,
            "data_yaml": str(data_yaml),
            "out_dir": str(out_dir),
            "export_best": args.export_best,
            "train_kwargs": train_kwargs,
            "estimated_vram_gb": est_vram_gb,
            "vram_budget_gb": 5.5,
            "fp16": True,
            "fused_classes": FUSED_CLASSES,
        }
        print("[dry-run] Indian student distillation plan (ultralytics model.train kwargs):")
        print(json.dumps(plan, indent=2))
        print(f"[dry-run] estimated RTX 3090 VRAM: ~{est_vram_gb} GB "
              f"(budget < 5.5 GB for co-tenancy; yolo11s@16@640 anchor = 4.8 GB)")
        return 0

    # ---- Real mode: lazy ML imports ONLY here (CPU dry-run/tests never reach this). ----
    import shutil

    import torch
    from ultralytics import YOLO

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    if not args.eval_only:
        model = YOLO(args.base_model)
        real_kwargs = {**train_kwargs, "project": str(out_dir.resolve())}
        model.train(**real_kwargs)

    try:
        best_pt = _find_best_pt(out_dir)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    model = YOLO(str(best_pt))  # always evaluate/export the best checkpoint, not `last`

    val_metrics = model.val(data=str(data_yaml), split="test", imgsz=args.imgsz,
                            batch=args.batch, device=args.device, verbose=False)
    box = getattr(val_metrics, "box", None)
    per_class_ap50 = _per_class_ap50(val_metrics)

    export_path = Path(args.export_best)
    export_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_pt, export_path)

    # Reload fresh before predict() because Ultralytics val() leaves fused inference tensors.
    latency = _measure_fp16_latency(YOLO(str(export_path)), device=args.device, imgsz=args.imgsz)
    peak_vram_mib = (round(torch.cuda.max_memory_allocated() / 1024 ** 2, 1)
                     if torch.cuda.is_available() else None)

    metrics_out = {
        "base_model": args.base_model,
        "data_yaml": str(data_yaml),
        "best_pt": str(best_pt),
        "export_best": str(export_path),
        "train_plan": train_kwargs,
        "eval_split": "test",
        "test": {
            "mAP50": round(float(box.map50), 4) if box is not None else None,
            "mAP50_95": round(float(box.map), 4) if box is not None else None,
            "precision": round(float(box.mp), 4) if box is not None else None,
            "recall": round(float(box.mr), 4) if box is not None else None,
            "per_class_AP50": per_class_ap50,
            "highlight_AP50": {c: per_class_ap50.get(c) for c in HIGHLIGHT_CLASSES},
        },
        "fp16_latency": latency,
        "peak_vram_mib": peak_vram_mib,
        "device": args.device,
        "epochs": args.epochs,
        "batch": args.batch,
        "imgsz": args.imgsz,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics_out, indent=2))

    t = metrics_out["test"]
    print(f"best.pt: {best_pt} -> exported {export_path}")
    print(f"TEST mAP@50={t['mAP50']} | mAP@50-95={t['mAP50_95']}")
    for c in HIGHLIGHT_CLASSES:
        print(f"  AP@50 {c}: {t['highlight_AP50'][c]}")
    print(f"FP16 latency: {latency['ms_per_frame']} ms/frame ({latency['fps']} FPS)")
    if peak_vram_mib is not None:
        print(f"Peak VRAM: {peak_vram_mib} MiB")
    print(f"Metrics written to {metrics_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
