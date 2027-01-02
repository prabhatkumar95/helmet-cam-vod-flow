"""T12: VRAM-safe 3-stage distillation-dataset extraction (RTX 3090 co-tenancy safe).

Builds the 10-class (`FUSED_CLASSES`) YOLO training set used by
`src/training/train_indian_student.py` (pass 2) from the grouped leak-free
split CSVs in `data/dataset_splits/grouped/all/`:

  Stage A (`--stage extract`): decode + frame-sample the selected clips with
    OpenCV at ORIGINAL resolution (resumable via `frames_manifest.json`).
  Stage B (`--stage pass1` / `pass2`): teacher inference on frames pre-resized
    to the fixed detection size (`--img-size WxH`):
      pass1 = `yolo11x`      (closed-set COCO road users, `COCO_ROAD_CLASSES`)
      pass2 = `yolov8x-worldv2` (open-vocab `INDIAN_WORLD_PROMPTS`)
    Raw per-frame detections land in `teacher/<pass>_raw.json` (incremental).
  Stage C (`--stage fuse`): `fuse_frame_detections` (+ optional rider merge),
    YOLO-format labels under `labels/<split>/`, `indian_helmet_10cls.yaml`,
    and `summary.json`.

`torch` / `ultralytics` are imported STRICTLY lazily inside the Stage B
functions, and `cv2` only inside Stage A, so importing this module, `--dry-run`
and the unit tests run GPU-free (0 MB VRAM) and fast.

Usage (repo root):
    python -m src.training.extract_distill_dataset --dry-run --max-clips-per-split 50
    python -m src.training.extract_distill_dataset            # all 3 stages
"""

import argparse
import csv
import gc
import json
import os
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.features.fused_tracker import (
    FUSED_CLASSES,
    FUSED_ID_TO_NAME,
    FUSED_NAME_TO_ID,
    INDIAN_WORLD_PROMPTS,
    merge_rider_with_twowheeler,
)
from src.features.fuse_silver_labels import fuse_frame_detections
from src.training.export_sam_masks import is_ego_speedo_box
from src.utils.io import resolve_video_path

SPLITS: Tuple[str, ...] = ("train", "val", "test")
MANIFEST_NAME = "frames_manifest.json"
DATASET_YAML_NAME = "indian_helmet_10cls.yaml"  # T13 `--data-yaml` default expects this name
SUMMARY_NAME = "summary.json"
TEACHER_SUBDIR = "teacher"

YOLO11X_WEIGHTS = REPO_ROOT / "weights" / "teachers" / "yolo11x.pt"
WORLD_WEIGHTS = REPO_ROOT / "weights" / "teachers" / "yolov8x-worldv2.pt"

# COCO road-user classes (same convention as src/features/preannotate_gold_set.py).
COCO_ROAD_CLASSES = [0, 1, 2, 3, 5, 7]  # person, bicycle, car, motorcycle, bus, truck

FALLBACK_FPS = 15.0  # assumed when a container reports no/NaN fps
RARE_CLASS_TEST_BOX_THRESHOLD = 30  # warn per fused class with fewer test boxes than this

# Transparent VRAM heuristic for the teacher passes (fp16, RTX 3090 co-tenancy).
VRAM_BASE_GB = 1.9
VRAM_PER_BATCH_GB = 0.06
VRAM_BUDGET_GB = 4.5


# ---------------------------------------------------------------------------
# Pure helpers (stdlib/numpy only; safe for tests and --dry-run)
# ---------------------------------------------------------------------------

def _ceil32(v: int) -> int:
    """Round up to the next multiple of 32 (Ultralytics stride-32 input rounding)."""
    return ((int(v) + 31) // 32) * 32


def parse_img_size(raw: str) -> Optional[Tuple[int, int]]:
    """Parse a 'WxH' detection size string; return None when invalid."""
    try:
        w_str, h_str = str(raw).strip().lower().split("x")
        w, h = int(w_str), int(h_str)
    except Exception:
        return None
    if w <= 0 or h <= 0:
        return None
    return w, h


def dets_to_yolo_lines(
    dets: List[Dict],
    img_w: int,
    img_h: int,
    bottom_mask_y: int,
    filter_ego_speedo: bool = False,
) -> List[str]:
    """Convert fused detection dicts (xyxy in pixel space) to YOLO label lines.

    Skips unknown classes, degenerate boxes (raw width/height <= 1 px or
    degenerate after clamping), and boxes whose top edge falls inside the
    ego-bike bottom mask (`y1 >= bottom_mask_y`). With `filter_ego_speedo`,
    also drops wide bottom-touching ego speedometer boxes
    (`is_ego_speedo_box`). Coordinates are clamped to the image bounds and
    normalized to [0, 1].
    """
    lines: List[str] = []
    for d in dets:
        cls_id = FUSED_NAME_TO_ID.get(d["class"])
        if cls_id is None:
            continue  # unknown class (not in the fused 10-class map)
        x1, y1, x2, y2 = (float(v) for v in d["xyxy"])
        if x2 - x1 <= 1 or y2 - y1 <= 1:
            continue  # degenerate raw box
        if y1 >= bottom_mask_y:
            continue  # ego-bike false detection inside the bottom mask
        if filter_ego_speedo and is_ego_speedo_box((x1, y1, x2, y2), img_w, img_h):
            continue  # wide bottom-touching ego speedometer false detection
        x1 = max(0.0, min(float(img_w), x1))
        x2 = max(0.0, min(float(img_w), x2))
        y1 = max(0.0, min(float(img_h), y1))
        y2 = max(0.0, min(float(img_h), y2))
        if x2 - x1 <= 1 or y2 - y1 <= 1:
            continue  # degenerate after clamping
        cx = min(1.0, max(0.0, 0.5 * (x1 + x2) / img_w))
        cy = min(1.0, max(0.0, 0.5 * (y1 + y2) / img_h))
        w = min(1.0, max(0.0, (x2 - x1) / img_w))
        h = min(1.0, max(0.0, (y2 - y1) / img_h))
        lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    return lines


def write_dataset_yaml(out_dir: Path) -> Path:
    """Hand-write the YOLO dataset yaml for the fused 10-class layout.

    Layout produced by this script: `<out_dir>/images/<split>/*.jpg` +
    `<out_dir>/labels/<split>/*.txt`, so `path:` points at `out_dir`.
    Returns the yaml Path.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = [f"path: {json.dumps(str(out_dir))}"]
    for split in SPLITS:
        lines.append(f"{split}: images/{split}")
    lines.append("names:")
    for cid in sorted(FUSED_ID_TO_NAME):
        lines.append(f"  {cid}: {FUSED_ID_TO_NAME[cid]}")
    yaml_path = out_dir / DATASET_YAML_NAME
    yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return yaml_path


def select_stratified_rows(
    rows: Sequence[Dict],
    max_clips: int,
    seed: int,
) -> List[Dict]:
    """Deterministically select up to `max_clips` rows, stratified by
    (light_cond, traffic_cond) via round-robin over shuffled strata.

    Returns all rows unchanged when `max_clips <= 0` or the input is smaller
    than the cap.
    """
    rows = list(rows)
    if max_clips <= 0 or len(rows) <= max_clips:
        return rows

    strata: Dict[Tuple[str, str], List[Dict]] = defaultdict(list)
    for r in rows:
        key = (r.get("light_cond") or "unknown", r.get("traffic_cond") or "unknown")
        strata[key].append(r)

    rng = random.Random(seed)
    groups = []
    for key in sorted(strata):
        group = list(strata[key])
        rng.shuffle(group)
        groups.append(group)

    selected: List[Dict] = []
    idx = 0
    while len(selected) < max_clips:
        added = False
        for group in groups:
            if idx < len(group):
                selected.append(group[idx])
                added = True
                if len(selected) >= max_clips:
                    break
        if not added:
            break
        idx += 1
    return selected


def assert_zero_date_overlap(rows_by_split: Dict[str, Sequence[Dict]]) -> None:
    """Raise ValueError if any two splits share a `ride_date` (leak-free check)."""
    dates = {split: {r.get("ride_date") for r in rows} for split, rows in rows_by_split.items()}
    for i, a in enumerate(SPLITS):
        for b in SPLITS[i + 1:]:
            overlap = dates.get(a, set()) & dates.get(b, set())
            overlap.discard(None)
            if overlap:
                sample = sorted(overlap)[:3]
                raise ValueError(
                    f"ride_date overlap between '{a}' and '{b}' splits "
                    f"({len(overlap)} shared dates, e.g. {sample}); "
                    "splits must be leak-free"
                )


def _plan_frame_indices(
    total_frames: int,
    fps: float,
    sample_every_sec: float,
    max_frames_per_clip: int,
) -> List[int]:
    """Plan evenly spaced frame indices: every `sample_every_sec` seconds,
    evenly thinned to at most `max_frames_per_clip` frames per clip."""
    try:
        fps = float(fps)
    except (TypeError, ValueError):
        fps = 0.0
    if not (fps > 0) or fps != fps:  # NaN guard
        fps = FALLBACK_FPS
    if total_frames <= 0:
        return []
    step = max(1, int(round(fps * float(sample_every_sec))))
    idxs = list(range(0, int(total_frames), step))
    if max_frames_per_clip > 0 and len(idxs) > max_frames_per_clip:
        n = len(idxs)
        m = int(max_frames_per_clip)
        if m == 1:
            idxs = [idxs[n // 2]]
        else:
            idxs = [idxs[round(i * (n - 1) / (m - 1))] for i in range(m)]
    return idxs


def _load_json(path: Path) -> Optional[Dict]:
    """Load a JSON file, returning None when missing or unparsable."""
    path = Path(path)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def _write_json_atomic(path: Path, payload: Dict) -> None:
    """Write JSON atomically (.tmp + os.replace) so partial writes never corrupt."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(tmp, path)


def load_split_rows(split_csv_dir: Path) -> Dict[str, List[Dict]]:
    """Load the grouped split CSVs (`<split>.csv`) for all SPLITS."""
    rows_by_split: Dict[str, List[Dict]] = {}
    for split in SPLITS:
        csv_path = Path(split_csv_dir) / f"{split}.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"missing split CSV: {csv_path}")
        with open(csv_path, newline="", encoding="utf-8") as f:
            rows_by_split[split] = list(csv.DictReader(f))
    return rows_by_split


def _resolve_cli_path(raw: str) -> Path:
    """Resolve a CLI path: absolute paths pass through; relative paths are
    resolved against REPO_ROOT (established repo convention)."""
    p = Path(raw)
    return p if p.is_absolute() else REPO_ROOT / p


def _estimate_clip_frames(row: Dict, sample_every_sec: float, max_frames_per_clip: int) -> int:
    """Dry-run frame estimate per clip: duration_sec * fallback-fps planning."""
    duration = 0.0
    try:
        duration = float(row.get("duration_sec") or 0.0)
    except (TypeError, ValueError):
        duration = 0.0
    total = int(round(duration * FALLBACK_FPS))
    return len(_plan_frame_indices(total, FALLBACK_FPS, sample_every_sec, max_frames_per_clip))


# ---------------------------------------------------------------------------
# Stage A: frame extraction (lazy cv2; resumable; original resolution)
# ---------------------------------------------------------------------------

def run_stage_a(
    args: argparse.Namespace,
    selected_by_split: Dict[str, List[Dict]],
    out_dir: Path,
) -> Dict:
    """Stage A: decode + sample frames into `images/<split>/` at original
    resolution, tracking everything in `frames_manifest.json` (resumable).

    Only the splits in `--splits` (via `selected_by_split`) are extracted;
    frames of other splits already in the manifest are never touched. Per-clip
    decode/seek/write work runs on a `ThreadPoolExecutor` (OpenCV VideoCapture
    releases the GIL, so threads scale without pickling overhead); `workers <= 1`
    falls back to a plain sequential loop. Workers collect new-frame metadata
    locally; the main thread merges every result into `manifest["frames"]` and
    flushes it atomically every 25 clips (and at the end).
    """
    import cv2  # lazy: CPU-only, but keeps module import GPU/CV-free

    images_root = out_dir / "images"
    manifest_path = out_dir / MANIFEST_NAME
    manifest = _load_json(manifest_path) or {"frames": {}}
    manifest.setdefault("frames", {})

    # Dedupe stems per split; seed from the manifest so resumes never duplicate.
    seen_stems: Dict[str, set] = {split: set() for split in SPLITS}
    for rel, meta in manifest["frames"].items():
        split = meta.get("split") or rel.split("/", 1)[0]
        stem = meta.get("stem") or Path(rel).stem
        seen_stems.setdefault(split, set()).add(stem)

    splits_active = [s for s in SPLITS if s in set(getattr(args, "splits", None) or SPLITS)]
    # Frozen snapshot of already-extracted frames: workers only read this, so
    # concurrent main-thread manifest merges can never race the workers.
    existing_rels = set(manifest["frames"].keys())

    def _extract_one(split: str, row: Dict) -> Dict:
        """Worker body for one clip: decode + sample + imwrite. New-frame
        metadata is collected locally and merged on the main thread only."""
        stem = Path(row["video_path"]).stem
        vpath = resolve_video_path(row["video_path"])
        if not vpath.exists():
            return {"status": "skip", "warn": f"  [stage-a] warn: video not found, skipping: {vpath}"}
        cap = cv2.VideoCapture(str(vpath))
        if not cap.isOpened():
            return {"status": "skip", "warn": f"  [stage-a] warn: cannot open video, skipping: {vpath}"}
        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
            try:
                fps = float(fps)
            except (TypeError, ValueError):
                fps = 0.0
            if not (fps > 0) or fps != fps:
                fps = FALLBACK_FPS
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            if total <= 0:
                # Frame count unknown: fall back to duration_sec * fps.
                duration = 0.0
                try:
                    duration = float(row.get("duration_sec") or 0.0)
                except (TypeError, ValueError):
                    duration = 0.0
                total = int(round(duration * fps))
            idxs = _plan_frame_indices(total, fps, args.sample_every_sec, args.max_frames_per_clip)

            new_frames: Dict[str, Dict] = {}
            for idx in idxs:
                rel = f"{split}/{stem}_f{idx:05d}.jpg"
                if rel in existing_rels:
                    continue  # already extracted in an earlier run
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)  # per-frame seek (VFR-safe)
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                img_path = images_root / rel
                img_path.parent.mkdir(parents=True, exist_ok=True)
                if not cv2.imwrite(str(img_path), frame):
                    print(f"  [stage-a] warn: imwrite failed: {img_path}")
                    continue
                new_frames[rel] = {
                    "rel_image": rel,
                    "split": split,
                    "stem": stem,
                    "frame_idx": int(idx),
                    "video": str(vpath),
                    "ride_date": row.get("ride_date"),
                    "light_cond": row.get("light_cond"),
                    "traffic_cond": row.get("traffic_cond"),
                }
            return {
                "status": "ok",
                "split": split,
                "stem": stem,
                "idxs": idxs,
                "new_frames": new_frames,
                "n_written": len(new_frames),
            }
        finally:
            cap.release()

    n_new = 0
    n_skipped = 0
    n_done = 0

    def _merge_result(res: Dict) -> None:
        """Main-thread-only merge of one clip result into the shared manifest."""
        nonlocal n_new, n_skipped
        if res.get("status") != "ok":
            n_skipped += 1
            if res.get("warn"):
                print(res["warn"])
            return
        for rel, meta in res["new_frames"].items():
            manifest["frames"][rel] = meta
        n_new += res["n_written"]
        # Mark the stem done only when every planned frame is on disk.
        if not res["idxs"] or all(
            f"{res['split']}/{res['stem']}_f{idx:05d}.jpg" in manifest["frames"]
            for idx in res["idxs"]
        ):
            seen_stems[res["split"]].add(res["stem"])

    def _save_progress() -> None:
        manifest["generated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        _write_json_atomic(manifest_path, manifest)

    # Build the task list for the requested splits only (val/test untouched).
    tasks: List[Tuple[str, Dict]] = []
    for split in splits_active:
        for row in selected_by_split.get(split, []):
            stem = Path(row["video_path"]).stem
            if stem in seen_stems[split]:
                continue  # duplicate stem within the split
            tasks.append((split, row))

    workers = max(1, int(getattr(args, "workers", 1)))
    if not tasks or workers <= 1:
        # Sequential fallback (workers <= 1).
        for split, row in tasks:
            n_done += 1
            try:
                _merge_result(_extract_one(split, row))
            except Exception as exc:  # keep the run alive on a bad clip
                n_skipped += 1
                print(f"  [stage-a] warn: clip extraction failed ({split}/{row.get('video_path')}): {exc}")
            if n_done % 25 == 0:
                _save_progress()
    else:
        from concurrent.futures import ThreadPoolExecutor, as_completed

        with ThreadPoolExecutor(max_workers=workers) as ex:
            futures = {ex.submit(_extract_one, split, row): (split, row) for split, row in tasks}
            for fut in as_completed(futures):
                n_done += 1
                try:
                    _merge_result(fut.result())
                except Exception as exc:  # keep the run alive on a bad clip
                    split, row = futures[fut]
                    n_skipped += 1
                    print(
                        f"  [stage-a] warn: clip extraction failed "
                        f"({split}/{row.get('video_path')}): {exc}"
                    )
                if n_done % 25 == 0:
                    _save_progress()  # atomic manifest flush every 25 clips

    if n_new:
        _save_progress()  # final atomic save (covers the tail < 25 clips)

    print(
        f"[stage-a] frames: +{n_new} new, {len(manifest['frames'])} total in manifest"
        + (f" | {n_skipped} videos skipped (missing/unreadable)" if n_skipped else "")
        + (f" | workers={workers}" if workers > 1 else "")
    )
    return manifest


# ---------------------------------------------------------------------------
# Stage B: teacher inference (lazy torch/ultralytics; batched; incremental)
# ---------------------------------------------------------------------------

def _extract_teacher_dets(res, names: Dict[int, str], bottom_mask_y: int) -> List[Dict]:
    """Mirror `preannotate_gold_set.extract_dets`: drop boxes whose top edge
    is inside the bottom mask; round conf to 4 and xyxy to 1 decimal."""
    dets: List[Dict] = []
    if res.boxes is None or len(res.boxes) == 0:
        return dets
    xyxy = res.boxes.xyxy.cpu().numpy()
    confs = res.boxes.conf.cpu().numpy()
    clss = res.boxes.cls.cpu().numpy()
    for box, conf, cid in zip(xyxy, confs, clss):
        x1, y1, x2, y2 = [float(v) for v in box]
        if y1 >= bottom_mask_y:
            continue
        dets.append(
            {
                "class": str(names[int(cid)]),
                "conf": round(float(conf), 4),
                "xyxy": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
            }
        )
    return dets


def run_teacher_pass(
    args: argparse.Namespace,
    manifest: Dict,
    pass_name: str,
    out_dir: Path,
) -> int:
    """Stage B: run one teacher model over every manifest frame.

    `pass_name` is either "yolo11x" (closed-set COCO road classes) or
    "yolov8x_world" (YOLO-World with INDIAN_WORLD_PROMPTS). Frames are
    pre-resized to the fixed detection size, so returned boxes are already in
    detection space. Imports torch/ultralytics lazily; records peak VRAM and
    frees the model between passes. Returns 0 on success, 1 on error.
    """
    import cv2  # lazy
    import torch
    from ultralytics import YOLOWorld, YOLO

    det = parse_img_size(args.img_size)
    if det is None:
        print(f"error: --img-size must be 'WxH', got {args.img_size!r}", file=sys.stderr)
        return 1
    det_w, det_h = det
    bottom_mask_y = int(det_h * (1.0 - args.bottom_mask_frac))
    # Ultralytics tuple imgsz is [h, w], rounded up to stride-32 multiples.
    imgsz = (_ceil32(det_h), _ceil32(det_w))

    device = "0" if torch.cuda.is_available() else "cpu"
    use_half = device != "cpu"

    if pass_name == "yolo11x":
        weights = YOLO11X_WEIGHTS
        model_name = "yolo11x"
        classes = COCO_ROAD_CLASSES
    elif pass_name == "yolov8x_world":
        weights = WORLD_WEIGHTS
        model_name = "yolov8x-worldv2"
        classes = None
    else:
        print(f"error: unknown teacher pass {pass_name!r}", file=sys.stderr)
        return 1

    if not weights.exists():
        print(f"error: teacher weights not found: {weights}", file=sys.stderr)
        return 1

    images_root = out_dir / "images"
    raw_path = out_dir / TEACHER_SUBDIR / f"{pass_name}_raw.json"
    raw = _load_json(raw_path) or {"frames": {}}
    raw.setdefault("frames", {})

    entries = manifest.get("frames", {})
    todo = sorted(rel for rel in entries if rel not in raw["frames"])
    n_missing_img = 0

    print(
        f"[stage-b/{pass_name}] model={model_name} device={device} half={use_half} "
        f"imgsz={imgsz} det={det_w}x{det_h} bottom_mask_y={bottom_mask_y} "
        f"conf={args.conf} batch={args.batch_size} | {len(todo)} frames to run "
        f"({len(raw['frames'])} cached)"
    )

    if todo:
        if use_half and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        model = YOLOWorld(str(weights)) if classes is None else YOLO(str(weights))
        if classes is None:
            model.set_classes(INDIAN_WORLD_PROMPTS)

        n_done = 0
        n_chunks = 0
        batch = max(1, args.batch_size)
        for i in range(0, len(todo), batch):
            chunk = todo[i: i + batch]
            n_chunks += 1
            imgs: List = []
            valid_rels: List[str] = []
            for rel in chunk:
                frame = cv2.imread(str(images_root / rel))
                if frame is None:
                    n_missing_img += 1
                    raw["frames"][rel] = []  # keep frame accounted for
                    continue
                imgs.append(cv2.resize(frame, (det_w, det_h)))
                valid_rels.append(rel)
            if imgs:
                predict_kwargs = dict(
                    imgsz=imgsz, conf=args.conf, device=device, half=use_half, verbose=False
                )
                if classes is not None:
                    predict_kwargs["classes"] = classes
                results = model.predict(imgs, **predict_kwargs)
                for rel, res in zip(valid_rels, results):
                    raw["frames"][rel] = _extract_teacher_dets(res, res.names, bottom_mask_y)
            n_done += len(chunk)
            if n_done % (20 * batch) < batch:
                print(f"  [stage-b/{pass_name}] {n_done}/{len(todo)} frames")
            # Incremental save every 10 chunks (and on the final chunk) so large
            # runs stay resumable without 10x disk churn on every single chunk.
            if n_chunks % 10 == 0 or i + batch >= len(todo):
                raw["n_frames"] = len(raw["frames"])
                _write_json_atomic(raw_path, raw)

        peak_vram_mib = 0.0
        if torch.cuda.is_available():
            peak_vram_mib = round(torch.cuda.max_memory_allocated() / 1024 ** 2, 1)
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    else:
        peak_vram_mib = float(raw.get("peak_vram_mib") or 0.0)

    raw["model"] = model_name
    raw["weights"] = str(weights)
    raw["img_size"] = [det_w, det_h]
    raw["conf"] = args.conf
    raw["bottom_mask_y"] = bottom_mask_y
    raw["peak_vram_mib"] = peak_vram_mib
    raw["n_frames"] = len(raw["frames"])
    _write_json_atomic(raw_path, raw)

    msg = f"[stage-b/{pass_name}] done: {raw['n_frames']} frames -> {raw_path} | peak VRAM {peak_vram_mib} MiB"
    if n_missing_img:
        msg += f" | {n_missing_img} missing images stored as empty"
    print(msg)
    return 0


# ---------------------------------------------------------------------------
# Stage C: fuse + YOLO label export (pure CPU; stdlib + fused_tracker helpers)
# ---------------------------------------------------------------------------

def run_stage_c(args: argparse.Namespace, manifest: Dict, out_dir: Path) -> int:
    """Stage C: fuse teacher detections per frame, write YOLO labels, the
    dataset yaml, and `summary.json`. Returns 0 on success, 1 on error."""
    det = parse_img_size(args.img_size)
    if det is None:
        print(f"error: --img-size must be 'WxH', got {args.img_size!r}", file=sys.stderr)
        return 1
    det_w, det_h = det
    bottom_mask_y = int(det_h * (1.0 - args.bottom_mask_frac))

    raw11 = _load_json(out_dir / TEACHER_SUBDIR / "yolo11x_raw.json")
    raw_world = _load_json(out_dir / TEACHER_SUBDIR / "yolov8x_world_raw.json")
    if raw11 is None or raw_world is None:
        print(
            "error: --stage fuse requires both teacher raw JSONs "
            f"(yolo11x_raw.json{' found' if raw11 else ' MISSING'}, "
            f"yolov8x_world_raw.json{' found' if raw_world else ' MISSING'}) under "
            f"{out_dir / TEACHER_SUBDIR}; run --stage pass1 and pass2 first",
            file=sys.stderr,
        )
        return 1

    frames11 = raw11.get("frames", {})
    frames_world = raw_world.get("frames", {})
    if raw11.get("img_size") != [det_w, det_h] or raw_world.get("img_size") != [det_w, det_h]:
        print(
            f"  [stage-c] warn: raw JSONs were written at a different det size "
            f"({raw11.get('img_size')}/{raw_world.get('img_size')} vs current "
            f"{[det_w, det_h]}); labels may be misaligned",
            file=sys.stderr,
        )

    entries = manifest.get("frames", {})
    labels_root = out_dir / "labels"
    n_missing_teacher = 0
    class_counts: Dict[str, Counter] = {split: Counter() for split in SPLITS}
    light_counts: Dict[str, Counter] = {split: Counter() for split in SPLITS}
    clips_per_split: Dict[str, set] = {split: set() for split in SPLITS}

    for rel, meta in sorted(entries.items()):
        split = meta.get("split") or rel.split("/", 1)[0]
        stem = Path(rel).stem
        d11 = frames11.get(rel)
        dw = frames_world.get(rel)
        if d11 is None or dw is None:
            n_missing_teacher += 1
            d11 = d11 or []
            dw = dw or []
        fused = fuse_frame_detections(d11, dw, override_iou=0.50)
        if args.merge_riders:
            fused = merge_rider_with_twowheeler(fused)
        lines = dets_to_yolo_lines(
            fused, det_w, det_h, bottom_mask_y,
            filter_ego_speedo=args.filter_ego_speedo,
        )
        label_path = labels_root / split / f"{stem}.txt"
        label_path.parent.mkdir(parents=True, exist_ok=True)
        label_path.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")
        for line in lines:
            class_counts[split][FUSED_ID_TO_NAME[int(line.split(" ", 1)[0])]] += 1
        light_counts[split][meta.get("light_cond") or "unknown"] += 1
        clips_per_split[split].add(meta.get("stem") or stem)

    yaml_path = write_dataset_yaml(out_dir)

    # Leak-free re-check straight from the manifest (defense in depth).
    dates_by_split = {
        split: {m.get("ride_date") for m in entries.values() if (m.get("split") or "") == split}
        for split in SPLITS
    }
    for i, a in enumerate(SPLITS):
        for b in SPLITS[i + 1:]:
            if (dates_by_split[a] & dates_by_split[b]) - {None}:
                raise ValueError(f"manifest ride_date overlap between '{a}' and '{b}'")

    rare_warnings = {
        name: class_counts["test"].get(name, 0)
        for name in FUSED_CLASSES
        if class_counts["test"].get(name, 0) < RARE_CLASS_TEST_BOX_THRESHOLD
    }

    summary = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "config": {
            "out_dir": str(out_dir),
            "img_size": args.img_size,
            "det_size": [det_w, det_h],
            "conf": args.conf,
            "bottom_mask_frac": args.bottom_mask_frac,
            "bottom_mask_y": bottom_mask_y,
            "batch_size": args.batch_size,
            "sample_every_sec": args.sample_every_sec,
            "max_frames_per_clip": args.max_frames_per_clip,
            "max_clips_per_split": args.max_clips_per_split,
            "seed": args.seed,
            "merge_riders": bool(args.merge_riders),
            "filter_ego_speedo": bool(args.filter_ego_speedo),
        },
        "splits": {
            split: {"clips": len(clips_per_split[split]), "frames": sum(1 for m in entries.values() if (m.get("split") or "") == split)}
            for split in SPLITS
        },
        "class_box_counts": {split: dict(class_counts[split].most_common()) for split in SPLITS},
        "light_cond_breakdown": {split: dict(light_counts[split].most_common()) for split in SPLITS},
        "rare_class_warnings_test": {
            "threshold": RARE_CLASS_TEST_BOX_THRESHOLD,
            "classes": rare_warnings,
        },
        "peak_vram_mib": {
            "yolo11x": raw11.get("peak_vram_mib"),
            "yolov8x_world": raw_world.get("peak_vram_mib"),
        },
        "zero_date_overlap": True,
        "data_yaml": str(yaml_path),
    }
    summary_path = out_dir / SUMMARY_NAME
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"[stage-c] fused {len(entries)} frames -> labels under {labels_root}")
    for split in SPLITS:
        s = summary["splits"][split]
        print(
            f"  {split}: {s['clips']} clips / {s['frames']} frames | "
            f"boxes={sum(class_counts[split].values())} | light={dict(light_counts[split])}"
        )
    if n_missing_teacher:
        print(f"  warn: {n_missing_teacher} frames missing teacher dets (stored as empty)")
    if rare_warnings:
        print(f"  rare-class warning (test < {RARE_CLASS_TEST_BOX_THRESHOLD} boxes): {rare_warnings}")
    print(f"[stage-c] dataset yaml -> {yaml_path}")
    print(f"[stage-c] summary -> {summary_path}")
    return 0


# ---------------------------------------------------------------------------
# Dry-run plan (zero GPU imports, writes nothing)
# ---------------------------------------------------------------------------

def _print_dry_run_plan(
    args: argparse.Namespace,
    out_dir: Path,
    split_csv_dir: Path,
    rows_by_split: Dict[str, List[Dict]],
    selected_by_split: Dict[str, List[Dict]],
    det: Tuple[int, int],
) -> None:
    det_w, det_h = det
    bottom_mask_y = int(det_h * (1.0 - args.bottom_mask_frac))
    # Only the requested splits appear in the extraction selection.
    splits_active = [s for s in SPLITS if s in selected_by_split]
    print("[dry-run] distill-dataset extraction plan (writes nothing; zero GPU imports)")
    print(f"  out-dir:        {out_dir}")
    print(f"  split CSVs:     {split_csv_dir}")
    print(f"  splits:         {', '.join(splits_active)}")
    print("  stage flow:     all = extract -> pass1(yolo11x) -> pass2(yolov8x-worldv2) -> fuse")
    print(
        f"  detection size: {det_w}x{det_h} (ultralytics imgsz={(_ceil32(det_h), _ceil32(det_w))}, "
        f"stride-32) | conf={args.conf} | bottom-mask-frac={args.bottom_mask_frac} "
        f"(bottom_mask_y={bottom_mask_y}) | filter-ego-speedo={bool(args.filter_ego_speedo)}"
    )
    print(
        f"  sampling:       every {args.sample_every_sec}s, max {args.max_frames_per_clip} frames/clip "
        f"(fps<=15 assumed) | batch={args.batch_size} | seed={args.seed} | merge-riders={bool(args.merge_riders)} "
        f"| stage-a-workers={max(1, int(args.workers))}"
    )
    total_est_frames = 0
    for split in splits_active:
        rows = selected_by_split[split]
        est = sum(_estimate_clip_frames(r, args.sample_every_sec, args.max_frames_per_clip) for r in rows)
        total_est_frames += est
        light = Counter((r.get("light_cond") or "unknown") for r in rows)
        traffic = Counter((r.get("traffic_cond") or "unknown") for r in rows)
        print(
            f"    {split}: {len(rows)}/{len(rows_by_split[split])} clips selected | "
            f"~{est} frames | light={dict(light.most_common())} | traffic={dict(traffic.most_common())}"
        )
    print(f"  total est frames: ~{total_est_frames}")
    print("  date overlap check: OK (0 shared ride_dates across train/val/test)")
    n_ok = 0
    n_missing = 0
    missing_samples: List[str] = []
    for split in splits_active:
        for r in selected_by_split[split]:
            vp = resolve_video_path(r["video_path"])
            if vp.exists():
                n_ok += 1
            else:
                n_missing += 1
                if len(missing_samples) < 3:
                    missing_samples.append(str(vp))
    path_msg = f"  video paths:     {n_ok}/{n_ok + n_missing} selected clips resolve on disk"
    if n_missing:
        path_msg += f" | missing e.g. {missing_samples}"
    print(path_msg)
    est_gb = VRAM_BASE_GB + VRAM_PER_BATCH_GB * args.batch_size
    status = "OK" if est_gb <= VRAM_BUDGET_GB else "OVER BUDGET"
    print(
        f"  est VRAM:         ~{est_gb:.2f} GB ({VRAM_BASE_GB} + {VRAM_PER_BATCH_GB}*batch "
        f"= batch {args.batch_size}) vs {VRAM_BUDGET_GB} GB budget -> {status}"
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="VRAM-safe 3-stage distillation-dataset extraction (Indian 10-class YOLO set).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--stage",
        choices=("all", "extract", "pass1", "pass2", "fuse"),
        default="all",
        help="Pipeline stage: 'all' = extract -> pass1 -> pass2 -> fuse.",
    )
    p.add_argument(
        "--out-dir",
        default=str(REPO_ROOT / "data" / "cache" / "distill_indian_10cls"),
        help="Output directory (images/, labels/, teacher/, manifest, yaml, summary).",
    )
    p.add_argument(
        "--split-csv-dir",
        default=str(REPO_ROOT / "data" / "dataset_splits" / "grouped" / "all"),
        help="Directory holding the grouped leak-free split CSVs (train/val/test.csv).",
    )
    p.add_argument("--max-clips-per-split", type=int, default=300,
                   help="Max clips per split (<=0 = use all rows). Stratified by light/traffic.")
    p.add_argument("--splits", nargs="+", choices=SPLITS, default=list(SPLITS),
                   help="Splits to extract/add in Stage A (others are left untouched; "
                        "the leak-free date-overlap check still covers all 3 CSVs).")
    p.add_argument("--workers", type=int, default=8,
                   help="Stage A decode worker threads (<=1 = sequential loop).")
    p.add_argument("--seed", type=int, default=42, help="Selection RNG seed.")
    p.add_argument("--sample-every-sec", type=float, default=2.0,
                   help="Frame sampling interval in seconds.")
    p.add_argument("--max-frames-per-clip", type=int, default=20,
                   help="Even-thinning cap on frames per clip (<=0 = no cap).")
    p.add_argument("--img-size", default="640x360",
                   help="Fixed detection space 'WxH' frames are pre-resized to for teacher inference.")
    p.add_argument("--batch-size", type=int, default=8, help="Teacher inference batch size.")
    p.add_argument("--conf", type=float, default=0.25, help="Teacher inference confidence threshold.")
    p.add_argument("--bottom-mask-frac", type=float, default=0.18,
                   help="Fraction of image height masked at the bottom (ego-bike suppression).")
    p.add_argument("--merge-riders", action="store_true",
                   help="Merge riders into their two-wheelers before writing labels.")
    p.add_argument("--filter-ego-speedo", action=argparse.BooleanOptionalAction, default=True,
                   help="Drop wide bottom-touching ego speedometer boxes from detection labels.")
    p.add_argument("--dry-run", action="store_true",
                   help="Print the extraction plan and exit 0 (writes nothing; zero GPU imports).")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    out_dir = _resolve_cli_path(args.out_dir)
    split_csv_dir = _resolve_cli_path(args.split_csv_dir)

    det = parse_img_size(args.img_size)
    if det is None:
        print(f"error: --img-size must be 'WxH' with positive ints, got {args.img_size!r}", file=sys.stderr)
        return 1

    try:
        rows_by_split = load_split_rows(split_csv_dir)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    try:
        assert_zero_date_overlap(rows_by_split)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    # Select clips for the requested splits only (the date-overlap check above
    # still covers all 3 CSVs, so leak-free guarantees hold regardless).
    selected_by_split = {
        split: select_stratified_rows(rows_by_split[split], args.max_clips_per_split, args.seed)
        for split in SPLITS
        if split in set(args.splits)
    }

    if args.dry_run:
        _print_dry_run_plan(args, out_dir, split_csv_dir, rows_by_split, selected_by_split, det)
        return 0

    manifest_path = out_dir / MANIFEST_NAME
    manifest: Optional[Dict] = None
    if args.stage in ("all", "extract"):
        manifest = run_stage_a(args, selected_by_split, out_dir)
    else:
        if not manifest_path.exists():
            print(
                f"error: --stage {args.stage} requires {manifest_path}; "
                "run --stage extract (or --stage all) first",
                file=sys.stderr,
            )
            return 1
        manifest = _load_json(manifest_path)
        if manifest is None:
            print(f"error: could not parse {manifest_path}", file=sys.stderr)
            return 1

    if args.stage in ("all", "pass1"):
        rc = run_teacher_pass(args, manifest, "yolo11x", out_dir)
        if rc != 0:
            return rc
    if args.stage in ("all", "pass2"):
        rc = run_teacher_pass(args, manifest, "yolov8x_world", out_dir)
        if rc != 0:
            return rc

    if args.stage in ("all", "fuse"):
        return run_stage_c(args, manifest, out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())