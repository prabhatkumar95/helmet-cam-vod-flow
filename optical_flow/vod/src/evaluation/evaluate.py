import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision.transforms as T
from torch.utils.data import DataLoader
from tqdm import tqdm

VOD_ROOT = Path(__file__).resolve().parents[2]
if str(VOD_ROOT) not in sys.path:
    sys.path.insert(0, str(VOD_ROOT))

from src.data_utils.cached_dataset import CachedVODDataset
from src.evaluation.metrics import compute_binary_metrics
from src.models.vod_model import VODFusionModel


def resolve_path(path_str: str, base_dir: Path) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (base_dir / p).resolve()


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description="Evaluate a VODFusionModel checkpoint with per-condition breakdown.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg = ckpt["config"]

    cache_dir = resolve_path(cfg["paths"]["cache_dir"], VOD_ROOT)
    splits_dir = resolve_path(cfg["paths"]["splits_dir"], VOD_ROOT)
    subset = str(cfg["data"]["subset"])
    img_h, img_w = cfg["data"]["image_size"]
    use_optical_flow = bool(cfg["features"].get("use_optical_flow", True))
    amp_enabled = device.type == "cuda"

    ds = CachedVODDataset(
        cache_root=cache_dir,
        splits_root=splits_dir,
        subset=subset,
        split=args.split,
        transform=T.Compose([T.Resize((img_h, img_w)), T.ToTensor()]),
        label_file=cfg["data"].get("label_file", "labels_yolov8n.json"),
        frame_stride=args.stride,
    )
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=(device.type == "cuda"))

    yolo_weights = str(resolve_path(cfg["model"]["yolo_model"], VOD_ROOT))
    model = VODFusionModel(
        yolo_model_name=yolo_weights,
        num_classes=int(cfg["model"].get("num_classes", 2)),
        freeze_backbone=True,
        dropout=float(cfg["model"].get("dropout", 0.2)),
        use_optical_flow=use_optical_flow,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # Load video-level metadata for condition breakdown
    split_df = pd.read_csv(splits_dir / subset / f"{args.split}.csv")
    meta_by_name = {}
    for _, row in split_df.iterrows():
        p = Path(row["video_path"])
        vn = f"{p.parent.name}_{p.stem}"
        meta_by_name[vn] = {
            "light_cond": str(row.get("light_cond", "unknown")),
            "movement_cond": str(row.get("movement_cond", "unknown")),
            "traffic_cond": str(row.get("traffic_cond", "unknown")),
        }

    all_y, all_p = [], []
    by_cond = defaultdict(lambda: ([], []))

    for batch in tqdm(loader, desc=f"Evaluating {args.split}"):
        rgb = batch["img1"].to(device, non_blocking=True)
        flow = batch["flow"].to(device, non_blocking=True) if use_optical_flow else None
        labels = batch["label"].numpy()
        vnames = batch["video_name"]

        with torch.amp.autocast("cuda", enabled=amp_enabled):
            logits = model(rgb, flow)
        probs = torch.softmax(logits.float(), dim=1)[:, 1].cpu().numpy()

        for y, prob, vn in zip(labels, probs, vnames):
            if y < 0:
                continue
            all_y.append(int(y))
            all_p.append(float(prob))
            conds = meta_by_name.get(vn, {})
            for key in ("light_cond", "movement_cond", "traffic_cond"):
                val = conds.get(key, "unknown")
                by_cond[f"{key}={val}"][0].append(int(y))
                by_cond[f"{key}={val}"][1].append(float(prob))

    overall = compute_binary_metrics(np.array(all_y), np.array(all_p))
    breakdown = {
        k: compute_binary_metrics(np.array(v[0]), np.array(v[1]))
        for k, v in sorted(by_cond.items())
    }

    report = {
        "checkpoint": str(args.checkpoint),
        "epoch": int(ckpt.get("epoch", -1)),
        "split": args.split,
        "stride": args.stride,
        "overall": overall,
        "breakdown": breakdown,
    }

    print(f"\nOverall ({args.split}): acc={overall['accuracy']:.4f} P={overall['precision']:.4f} R={overall['recall']:.4f} F1={overall['f1']:.4f} AUC={overall['roc_auc']}")
    print(f"Confusion matrix: {overall['confusion_matrix']}")
    for k, m in breakdown.items():
        print(f"  {k:32s} n={m['n']:5d} pos={m['pos_rate']:.2f} F1={m['f1']:.4f} AUC={m['roc_auc']}")

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(report, f, indent=2)
        print(f"Saved report to {out_path}")


if __name__ == "__main__":
    main()
