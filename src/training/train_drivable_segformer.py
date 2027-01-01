"""Distill a single fast Indian drivable-region SegFormer-B0 (Step 2).

Sequential VRAM-safe pipeline on the existing ``distill_indian_10cls`` frames:
  1. Pass 1 (GPU): ``SAM 2.1`` (``sam2.1_t.pt``) point-prompted road masks -> free VRAM
  2. Pass 2 (GPU): ``SegFormer-B0`` (Cityscapes) road masks -> free VRAM
  3. Pass 3 (CPU): Fuse via ``fuse_drivable_masks()`` (handles both night glare
     and painted-stripe collapse), save uint8 PNG masks under ``out_dir/masks/``
  4. Pass 4 (GPU): Fine-tune binary ``SegFormer-B0`` (``background`` / ``drivable``)
     with FP16 AMP on the fused silver masks, evaluate IoU/Dice on held-out ``test``,
     save best checkpoint under ``weights/student/segformer_b0_indian_drivable/``.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.features.drivable_area import (
    DEFAULT_CITYSCAPES_SEGFORMER,
    SAMRoadSegmenter,
    SegFormerRoadSegmenter,
    fuse_drivable_masks,
)


def _iou_and_dice(pred: np.ndarray, gt: np.ndarray) -> Tuple[float, float]:
    p = pred > 0
    g = gt > 0
    inter = float((p & g).sum())
    union = float((p | g).sum())
    denom = float(p.sum() + g.sum())
    iou = inter / union if union > 0 else 1.0
    dice = (2.0 * inter) / denom if denom > 0 else 1.0
    return iou, dice


def main() -> int:
    parser = argparse.ArgumentParser(description="Distill fused SAM+SegFormer drivable SegFormer-B0.")
    parser.add_argument("--data-dir", default="data/cache/distill_indian_10cls")
    parser.add_argument("--out-dir", default="data/cache/drivable_fused_segformer")
    parser.add_argument("--runs-dir", default="runs/drivable_segformer")
    parser.add_argument("--export-dir", default="weights/student/segformer_b0_indian_drivable")
    parser.add_argument("--max-train", type=int, default=1373)
    parser.add_argument("--max-val", type=int, default=300)
    parser.add_argument("--max-test", type=int, default=300)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=6e-5)
    parser.add_argument("--proc-w", type=int, default=512)
    parser.add_argument("--proc-h", type=int, default=288)
    args = parser.parse_args()

    import cv2
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    runs_dir = Path(args.runs_dir)
    export_dir = Path(args.export_dir)
    masks_root = out_dir / "masks"
    runs_dir.mkdir(parents=True, exist_ok=True)
    export_dir.mkdir(parents=True, exist_ok=True)

    caps = {"train": args.max_train, "val": args.max_val, "test": args.max_test}
    split_imgs: Dict[str, List[Path]] = {}
    for s in ("train", "val", "test"):
        imgs = sorted((data_dir / "images" / s).glob("*.jpg"))
        if caps[s] > 0:
            imgs = imgs[: caps[s]]
        split_imgs[s] = imgs

    total = sum(len(v) for v in split_imgs.values())
    print(f"[drivable-distill] total={total} ({ {s: len(v) for s, v in split_imgs.items()} })")

    # ---- Pass 1: SAM 2.1 masks (resumable if npz exists) ----
    sam_dir = out_dir / "raw_sam"
    sf_dir = out_dir / "raw_sf"
    sam_todo = [
        (s, p) for s, imgs in split_imgs.items() for p in imgs
        if not (sam_dir / s / f"{p.stem}.png").exists()
    ]
    if sam_todo:
        t0 = time.perf_counter()
        print(f"[pass-1/sam2.1] {len(sam_todo)} frames...")
        sam_seg = SAMRoadSegmenter("sam2.1_t.pt", device="0")
        for i, (s, p) in enumerate(sam_todo, 1):
            im = cv2.resize(cv2.imread(str(p)), (args.proc_w, args.proc_h))
            m = sam_seg.predict_road_mask(im)
            dst = sam_dir / s / f"{p.stem}.png"
            dst.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(dst), m * 255)
            if i % 250 == 0 or i == len(sam_todo):
                print(f"  [sam2.1] {i}/{len(sam_todo)} ({time.perf_counter()-t0:.1f}s)")
        del sam_seg
        gc.collect()
        torch.cuda.empty_cache()

    # ---- Pass 2: SegFormer-B0 Cityscapes masks (resumable) ----
    sf_todo = [
        (s, p) for s, imgs in split_imgs.items() for p in imgs
        if not (sf_dir / s / f"{p.stem}.png").exists()
    ]
    if sf_todo:
        t0 = time.perf_counter()
        print(f"[pass-2/segformer] {len(sf_todo)} frames...")
        sf_seg = SegFormerRoadSegmenter(device="cuda", include_sidewalk=False)
        for i, (s, p) in enumerate(sf_todo, 1):
            im = cv2.resize(cv2.imread(str(p)), (args.proc_w, args.proc_h))
            m = sf_seg.predict_road_mask(im)
            dst = sf_dir / s / f"{p.stem}.png"
            dst.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(dst), m * 255)
            if i % 250 == 0 or i == len(sf_todo):
                print(f"  [segformer] {i}/{len(sf_todo)} ({time.perf_counter()-t0:.1f}s)")
        del sf_seg
        gc.collect()
        torch.cuda.empty_cache()

    # ---- Pass 3: Fuse silver masks ----
    fuse_stats: Dict[str, Counter] = {s: Counter() for s in ("train", "val", "test")}
    usable_pairs: Dict[str, List[Tuple[Path, Path]]] = {s: [] for s in ("train", "val", "test")}
    for s, imgs in split_imgs.items():
        (masks_root / s).mkdir(parents=True, exist_ok=True)
        for p in imgs:
            sm_p = sam_dir / s / f"{p.stem}.png"
            sf_p = sf_dir / s / f"{p.stem}.png"
            if not (sm_p.exists() and sf_p.exists()):
                continue
            sm = cv2.imread(str(sm_p), cv2.IMREAD_GRAYSCALE) > 127
            sf = cv2.imread(str(sf_p), cv2.IMREAD_GRAYSCALE) > 127
            fused, tag = fuse_drivable_masks(sm, sf)
            fuse_stats[s][tag] += 1
            if fused is None:
                continue
            mp = masks_root / s / f"{p.stem}.png"
            cv2.imwrite(str(mp), fused * 255)
            usable_pairs[s].append((p, mp))
        print(f"[pass-3/fuse] {s}: usable={len(usable_pairs[s])} | {dict(fuse_stats[s])}")

    # ---- Pass 4: Fine-tune binary SegFormer-B0 (background=0, drivable=1) ----
    processor = AutoImageProcessor.from_pretrained(DEFAULT_CITYSCAPES_SEGFORMER)
    mean = np.array(processor.image_mean, dtype=np.float32)
    std = np.array(processor.image_std, dtype=np.float32)

    class DrivableDataset(Dataset):
        def __init__(self, pairs: List[Tuple[Path, Path]], train: bool = False):
            self.pairs = pairs
            self.train = train

        def __len__(self) -> int:
            return len(self.pairs)

        def __getitem__(self, idx: int):
            ip, mp = self.pairs[idx]
            im = cv2.resize(cv2.imread(str(ip)), (args.proc_w, args.proc_h))
            m = (cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE) > 127).astype(np.int64)
            if self.train and np.random.rand() < 0.5:
                im = im[:, ::-1, :].copy()
                m = m[:, ::-1].copy()
            rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            rgb = (rgb - mean) / std
            x = torch.from_numpy(rgb.transpose(2, 0, 1))
            y = torch.from_numpy(m)
            return x, y

    train_loader = DataLoader(
        DrivableDataset(usable_pairs["train"], train=True),
        batch_size=args.batch, shuffle=True, num_workers=4, pin_memory=True,
    )
    val_loader = DataLoader(
        DrivableDataset(usable_pairs["val"], train=False),
        batch_size=args.batch, shuffle=False, num_workers=4, pin_memory=True,
    )
    test_loader = DataLoader(
        DrivableDataset(usable_pairs["test"], train=False),
        batch_size=args.batch, shuffle=False, num_workers=4, pin_memory=True,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.cuda.reset_peak_memory_stats()
    model = SegformerForSemanticSegmentation.from_pretrained(
        DEFAULT_CITYSCAPES_SEGFORMER,
        num_labels=2,
        id2label={0: "background", 1: "drivable_road"},
        label2id={"background": 0, "drivable_road": 1},
        ignore_mismatched_sizes=True,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    def evaluate(loader) -> Tuple[float, float, float]:
        model.eval()
        ious, dices, losses = [], [], []
        with torch.no_grad():
            for x, y in loader:
                x, y = x.to(device), y.to(device)
                with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                    logits = model(pixel_values=x).logits
                    up = F.interpolate(logits, size=y.shape[-2:], mode="bilinear", align_corners=False)
                    loss = F.cross_entropy(up, y)
                losses.append(float(loss.item()))
                preds = up.argmax(dim=1).cpu().numpy()
                gts = y.cpu().numpy()
                for pr, gt in zip(preds, gts):
                    iou, dice = _iou_and_dice(pr, gt)
                    ious.append(iou)
                    dices.append(dice)
        return float(np.mean(ious)), float(np.mean(dices)), float(np.mean(losses))

    best_iou = -1.0
    history = []
    t_train = time.perf_counter()
    for ep in range(1, args.epochs + 1):
        model.train()
        tr_losses = []
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device == "cuda")):
                logits = model(pixel_values=x).logits
                up = F.interpolate(logits, size=y.shape[-2:], mode="bilinear", align_corners=False)
                loss = F.cross_entropy(up, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tr_losses.append(float(loss.item()))
        v_iou, v_dice, v_loss = evaluate(val_loader)
        row = {
            "epoch": ep,
            "train_loss": round(float(np.mean(tr_losses)), 4),
            "val_loss": round(v_loss, 4),
            "val_iou": round(v_iou, 4),
            "val_dice": round(v_dice, 4),
        }
        history.append(row)
        print(f"[ep {ep}/{args.epochs}] loss={row['train_loss']:.4f} | val_loss={row['val_loss']:.4f} | "
              f"val_IoU={row['val_iou']:.4f} | val_Dice={row['val_dice']:.4f}")
        if v_iou > best_iou:
            best_iou = v_iou
            model.save_pretrained(str(export_dir))
            processor.save_pretrained(str(export_dir))

    train_s = round(time.perf_counter() - t_train, 1)
    peak_vram_mib = round(torch.cuda.max_memory_allocated() / 1024 ** 2, 1) if torch.cuda.is_available() else 0.0

    # Reload best and evaluate on held-out test split
    best_model = SegformerForSemanticSegmentation.from_pretrained(str(export_dir)).to(device).eval()
    model = best_model
    test_iou, test_dice, test_loss = evaluate(test_loader)

    # Single-frame FP16 latency @ 640x360
    model = model.half()
    dummy = torch.zeros((1, 3, args.proc_h, args.proc_w), dtype=torch.float16, device=device)
    for _ in range(10):
        with torch.no_grad():
            _ = model(pixel_values=dummy).logits
    torch.cuda.synchronize()
    tl0 = time.perf_counter()
    for _ in range(50):
        with torch.no_grad():
            _ = model(pixel_values=dummy).logits
    torch.cuda.synchronize()
    dt = (time.perf_counter() - tl0) / 50.0

    metrics = {
        "base_model": DEFAULT_CITYSCAPES_SEGFORMER,
        "export_dir": str(export_dir),
        "fuse_stats": {s: dict(c) for s, c in fuse_stats.items()},
        "usable_counts": {s: len(v) for s, v in usable_pairs.items()},
        "epochs": args.epochs,
        "batch": args.batch,
        "proc_size": [args.proc_w, args.proc_h],
        "train_time_s": train_s,
        "peak_vram_mib": peak_vram_mib,
        "best_val_iou": round(best_iou, 4),
        "test": {
            "iou": round(test_iou, 4),
            "dice": round(test_dice, 4),
            "loss": round(test_loss, 4),
        },
        "fp16_latency": {
            "ms_per_frame": round(dt * 1000.0, 2),
            "fps": round(1.0 / dt, 1),
        },
        "history": history,
    }
    (runs_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("\n=== DISTILLED SEGFORMER-B0 TEST METRICS ===")
    print(json.dumps({k: metrics[k] for k in ("usable_counts", "best_val_iou", "test", "fp16_latency", "peak_vram_mib", "train_time_s")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
