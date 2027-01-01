import argparse
import json
import random
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as T
import yaml
from torch.utils.data import DataLoader
try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:
    SummaryWriter = None
from tqdm import tqdm

VOD_ROOT = Path(__file__).resolve().parents[2]
if str(VOD_ROOT) not in sys.path:
    sys.path.insert(0, str(VOD_ROOT))

from src.data_utils.cached_dataset import CachedVODDataset
from src.evaluation.metrics import compute_binary_metrics
from src.models.vod_model import VODFusionModel


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_path(path_str: str, base_dir: Path) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (base_dir / p).resolve()


def build_loaders(cfg: Dict, vod_root: Path) -> Tuple[DataLoader, DataLoader, DataLoader, CachedVODDataset]:
    data_cfg = cfg["data"]
    paths_cfg = cfg["paths"]
    train_cfg = cfg["training"]

    cache_dir = resolve_path(paths_cfg["cache_dir"], vod_root)
    splits_dir = resolve_path(paths_cfg["splits_dir"], vod_root)
    img_h, img_w = data_cfg["image_size"]

    transform = T.Compose([
        T.Resize((img_h, img_w)),
        T.ToTensor(),
    ])

    common_kwargs = dict(
        cache_root=cache_dir,
        splits_root=splits_dir,
        subset=str(data_cfg["subset"]),
        transform=transform,
        label_file=data_cfg.get("label_file", "labels_yolov8n.json"),
        frame_stride=int(data_cfg.get("frame_stride", 1)),
        load_img2=False,
    )

    train_ds = CachedVODDataset(split="train", **common_kwargs)
    val_ds = CachedVODDataset(split="val", **common_kwargs)
    test_ds = CachedVODDataset(split="test", **common_kwargs)

    bs = int(train_cfg["batch_size"])
    nw = int(data_cfg.get("num_workers", 4))
    pin = torch.cuda.is_available()

    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=nw, pin_memory=pin, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=nw, pin_memory=pin)
    test_loader = DataLoader(test_ds, batch_size=bs, shuffle=False, num_workers=nw, pin_memory=pin)
    return train_loader, val_loader, test_loader, train_ds


def compute_class_weights(dataset: CachedVODDataset, device: torch.device) -> torch.Tensor:
    labels = [s["label"] for s in dataset.samples if s["label"] in (0, 1)]
    if not labels:
        raise RuntimeError(
            "Dataset has no valid labels (0/1). Run src/features/generate_pseudo_labels.py first."
        )
    neg = sum(1 for y in labels if y == 0)
    pos = sum(1 for y in labels if y == 1)
    total = neg + pos
    w0 = total / (2.0 * max(neg, 1))
    w1 = total / (2.0 * max(pos, 1))
    return torch.tensor([w0, w1], dtype=torch.float32, device=device)


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_optical_flow: bool,
    amp_enabled: bool,
) -> Tuple[float, Dict]:
    model.eval()
    total_loss = 0.0
    total_n = 0
    all_y = []
    all_p = []

    for batch in tqdm(loader, desc="Eval", leave=False):
        rgb = batch["img1"].to(device, non_blocking=True)
        flow = batch["flow"].to(device, non_blocking=True) if use_optical_flow else None
        labels = batch["label"].to(device, non_blocking=True)

        valid = labels >= 0
        if not valid.any():
            continue
        rgb = rgb[valid]
        labels = labels[valid]
        if flow is not None:
            flow = flow[valid]

        with torch.amp.autocast("cuda", enabled=amp_enabled):
            logits = model(rgb, flow)
            loss = criterion(logits, labels)

        probs = torch.softmax(logits.float(), dim=1)[:, 1]
        bs = labels.size(0)
        total_loss += float(loss.item()) * bs
        total_n += bs
        all_y.append(labels.cpu().numpy())
        all_p.append(probs.cpu().numpy())

    avg_loss = total_loss / max(total_n, 1)
    y_true = np.concatenate(all_y) if all_y else np.array([], dtype=np.int64)
    y_prob = np.concatenate(all_p) if all_p else np.array([], dtype=np.float64)
    return avg_loss, compute_binary_metrics(y_true, y_prob)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_optical_flow: bool,
    amp_enabled: bool,
) -> float:
    model.train()
    total_loss = 0.0
    total_n = 0

    for batch in tqdm(loader, desc="Train", leave=False):
        rgb = batch["img1"].to(device, non_blocking=True)
        flow = batch["flow"].to(device, non_blocking=True) if use_optical_flow else None
        labels = batch["label"].to(device, non_blocking=True)

        valid = labels >= 0
        if not valid.any():
            continue
        rgb = rgb[valid]
        labels = labels[valid]
        if flow is not None:
            flow = flow[valid]

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=amp_enabled):
            logits = model(rgb, flow)
            loss = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        bs = labels.size(0)
        total_loss += float(loss.item()) * bs
        total_n += bs

    return total_loss / max(total_n, 1)


def main():
    parser = argparse.ArgumentParser(description="Train VODFusionModel baseline.")
    parser.add_argument("--config", type=str, default=str(VOD_ROOT / "config" / "base" / "default.yaml"))
    parser.add_argument("--exp-name", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--stride", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--no-flow", action="store_true", help="Ablation: disable optical flow branch.")
    parser.add_argument("--unfreeze-backbone", action="store_true")
    parser.add_argument("--no-class-weights", action="store_true")
    parser.add_argument(
        "--patience", type=int, default=4,
        help="Early-stopping patience in epochs; 0 disables early stopping.",
    )
    parser.add_argument(
        "--select-by", type=str, choices=["roc_auc", "val_loss", "f1"], default="roc_auc",
        help="Criterion used to select best.pt (higher is better; roc_auc falls back to -val_loss when AUC is undefined).",
    )
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    cfg_path = Path(args.config).resolve()
    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f)

    if args.exp_name:
        cfg["experiment_name"] = args.exp_name
    if args.epochs is not None:
        cfg["training"]["num_epochs"] = args.epochs
    if args.batch_size is not None:
        cfg["training"]["batch_size"] = args.batch_size
    if args.stride is not None:
        cfg["data"]["frame_stride"] = args.stride
    if args.lr is not None:
        cfg["training"]["learning_rate"] = args.lr
    if args.no_flow:
        cfg["features"]["use_optical_flow"] = False
    if args.unfreeze_backbone:
        cfg["model"]["freeze_backbone"] = False

    exp_name = cfg["experiment_name"]
    seed_everything(int(cfg["training"].get("seed", 42)))

    device = torch.device(args.device)
    amp_enabled = bool(cfg["training"].get("amp", True)) and device.type == "cuda"
    use_optical_flow = bool(cfg["features"].get("use_optical_flow", True))

    runs_dir = resolve_path(cfg["paths"]["runs_dir"], VOD_ROOT) / exp_name
    weights_dir = resolve_path(cfg["paths"]["weights_dir"], VOD_ROOT) / exp_name
    runs_dir.mkdir(parents=True, exist_ok=True)
    weights_dir.mkdir(parents=True, exist_ok=True)

    # Freeze exact run config for reproducibility (GEMINI.md Level 3)
    with open(runs_dir / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    print(f"Experiment: {exp_name} | device={device} | amp={amp_enabled} | flow={use_optical_flow}")
    train_loader, val_loader, test_loader, train_ds = build_loaders(cfg, VOD_ROOT)

    yolo_weights = str(resolve_path(cfg["model"]["yolo_model"], VOD_ROOT))
    model = VODFusionModel(
        yolo_model_name=yolo_weights,
        num_classes=int(cfg["model"].get("num_classes", 2)),
        freeze_backbone=bool(cfg["model"].get("freeze_backbone", True)),
        dropout=float(cfg["model"].get("dropout", 0.2)),
        use_optical_flow=use_optical_flow,
    ).to(device)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    print(f"Trainable params: {sum(p.numel() for p in trainable_params):,}")

    class_weights = None if args.no_class_weights else compute_class_weights(train_ds, device)
    if class_weights is not None:
        print(f"Using class weights: {class_weights.tolist()}")
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    opt_name = cfg["training"].get("optimizer", "adamw").lower()
    lr = float(cfg["training"]["learning_rate"])
    wd = float(cfg["training"].get("weight_decay", 1e-4))
    if opt_name == "adamw":
        optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=wd)
    else:
        optimizer = torch.optim.Adam(trainable_params, lr=lr, weight_decay=wd)

    num_epochs = int(cfg["training"]["num_epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(num_epochs, 1))
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    writer = SummaryWriter(log_dir=str(runs_dir)) if SummaryWriter is not None else None
    if writer is None:
        print("Note: tensorboard not installed; logging to metrics.json only.")

    best_f1 = -1.0
    best_score = float("-inf")
    epochs_without_improvement = 0
    stopped_early_epoch = None
    patience = int(args.patience)
    select_by = str(args.select_by)
    history = []

    for epoch in range(1, num_epochs + 1):
        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device, use_optical_flow, amp_enabled
        )
        val_loss, val_metrics = evaluate_loader(
            model, val_loader, criterion, device, use_optical_flow, amp_enabled
        )
        scheduler.step()

        cur_lr = optimizer.param_groups[0]["lr"]
        if writer is not None:
            writer.add_scalar("loss/train", train_loss, epoch)
            writer.add_scalar("loss/val", val_loss, epoch)
            writer.add_scalar("metrics/val_f1", val_metrics["f1"], epoch)
            writer.add_scalar("metrics/val_acc", val_metrics["accuracy"], epoch)
            if val_metrics["roc_auc"] is not None:
                writer.add_scalar("metrics/val_roc_auc", val_metrics["roc_auc"], epoch)
            writer.add_scalar("lr", cur_lr, epoch)

        print(
            f"Epoch {epoch:02d}/{num_epochs} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f} "
            f"| acc={val_metrics['accuracy']:.4f} | P={val_metrics['precision']:.4f} "
            f"| R={val_metrics['recall']:.4f} | F1={val_metrics['f1']:.4f} "
            f"| AUC={val_metrics['roc_auc'] if val_metrics['roc_auc'] is not None else 'n/a'}"
        )

        record = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "val": val_metrics, "lr": cur_lr}
        history.append(record)

        ckpt = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "config": cfg,
            "val_metrics": val_metrics,
        }
        torch.save(ckpt, weights_dir / "last.pt")

        # best.pt selection criterion (higher is better):
        #   roc_auc  -> val AUC (falls back to -val_loss when AUC is undefined, e.g. single-class val labels)
        #   val_loss -> -val_loss
        #   f1       -> val F1
        if select_by == "roc_auc":
            cur_score = (
                float(val_metrics["roc_auc"]) if val_metrics["roc_auc"] is not None else -float(val_loss)
            )
        elif select_by == "val_loss":
            cur_score = -float(val_loss)
        else:
            cur_score = float(val_metrics["f1"])

        if cur_score > best_score:
            best_score = cur_score
            best_f1 = float(val_metrics["f1"])
            epochs_without_improvement = 0
            torch.save(ckpt, weights_dir / "best.pt")
        else:
            epochs_without_improvement += 1

        if patience > 0 and epochs_without_improvement >= patience:
            stopped_early_epoch = epoch
            print(
                f"Early stopping: no improvement on '{select_by}' for {patience} epoch(s); "
                f"stopping after epoch {epoch}."
            )
            break

    if writer is not None:
        writer.close()

    # Final evaluation on test set using best checkpoint
    best_ckpt = torch.load(weights_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    test_loss, test_metrics = evaluate_loader(
        model, test_loader, criterion, device, use_optical_flow, amp_enabled
    )
    print(
        f"Best (epoch {best_ckpt['epoch']}) TEST | loss={test_loss:.4f} "
        f"| acc={test_metrics['accuracy']:.4f} | P={test_metrics['precision']:.4f} "
        f"| R={test_metrics['recall']:.4f} | F1={test_metrics['f1']:.4f} "
        f"| AUC={test_metrics['roc_auc'] if test_metrics['roc_auc'] is not None else 'n/a'}"
    )

    summary = {
        "experiment_name": exp_name,
        "best_epoch": int(best_ckpt["epoch"]),
        "best_val_f1": float(best_f1),
        "best_criterion": select_by,
        "best_score": float(best_score),
        "stopped_early_epoch": stopped_early_epoch,
        "test_loss": float(test_loss),
        "test": test_metrics,
        "history": history,
    }
    with open(runs_dir / "metrics.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved logs/metrics to {runs_dir} and checkpoints to {weights_dir}")


if __name__ == "__main__":
    main()
