import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset


class CachedVODDataset(Dataset):
    """
    Dataset for loading pre-extracted RGB frame pairs, Farneback optical flow,
    and optional per-frame pseudo-labels from `data/cache/<subset>/`.
    """

    def __init__(
        self,
        cache_root,
        subset: str = "100",
        split: str = "train",
        transform=None,
        label_file: Optional[str] = "labels_yolov8n.json",
        frame_stride: int = 1,
        load_img2: bool = False,
        splits_root=None,
    ):
        self.cache_root = Path(cache_root) / subset
        self.split = split
        self.transform = transform
        self.label_file = label_file
        self.frame_stride = max(1, int(frame_stride))
        self.load_img2 = load_img2

        base_splits = Path(splits_root) if splits_root else self.cache_root.parent.parent / "dataset_splits"
        split_csv = base_splits / subset / f"{split}.csv"
        if not split_csv.exists():
            raise FileNotFoundError(f"Split CSV not found at {split_csv}")

        self.video_list = pd.read_csv(split_csv)["video_path"].tolist()
        self.video_names = [f"{Path(p).parent.name}_{Path(p).stem}" for p in self.video_list]

        self.samples = []
        self._labels_cache = {}
        self.has_labels = False
        self._build_index()

    def _build_index(self):
        """Build index of (video_dir, frame_idx, label) tuples."""
        positive_count = 0
        labeled_count = 0

        for video_name in self.video_names:
            video_dir = self.cache_root / video_name
            metadata_path = video_dir / "metadata.json"
            if not metadata_path.exists():
                continue

            with open(metadata_path, "r") as f:
                meta = json.load(f)

            num_frames = int(meta.get("extracted_frames", 0))
            if num_frames < 2:
                continue

            frame_labels = None
            if self.label_file:
                label_path = video_dir / self.label_file
                if label_path.exists():
                    with open(label_path, "r") as f:
                        frame_labels = json.load(f).get("frames", {})
                    self._labels_cache[video_name] = frame_labels
                    self.has_labels = True

            # Pair (frame_i, frame_{i+1}, flow_i) exists for i in [0, num_frames - 2]
            for i in range(0, num_frames - 1, self.frame_stride):
                label = -1
                if frame_labels is not None:
                    entry = frame_labels.get(str(i))
                    if entry is not None:
                        label = int(entry["label"])
                        labeled_count += 1
                        positive_count += label
                self.samples.append(
                    {
                        "video_dir": video_dir,
                        "frame_idx": i,
                        "label": label,
                    }
                )

        if labeled_count > 0:
            pct = 100.0 * positive_count / labeled_count
            print(
                f"Loaded {len(self.samples)} samples for {self.split} split "
                f"({labeled_count} labeled, {positive_count} positive / {pct:.1f}%)."
            )
        else:
            print(f"Loaded {len(self.samples)} unlabeled samples for {self.split} split.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        video_dir = sample["video_dir"]
        i = sample["frame_idx"]

        img1 = Image.open(video_dir / "frames" / f"frame_{i:04d}.jpg").convert("RGB")
        if self.load_img2:
            img2 = Image.open(video_dir / "frames" / f"frame_{i+1:04d}.jpg").convert("RGB")
        else:
            img2 = None

        flow_data = np.load(video_dir / "flow" / f"flow_{i:04d}.npz")["flow"].astype(np.float32)
        orig_h, orig_w = flow_data.shape[:2]
        flow = torch.from_numpy(flow_data).permute(2, 0, 1)  # (2, H, W)

        if self.transform is not None:
            img1 = self.transform(img1)
            if img2 is not None:
                img2 = self.transform(img2)

            if isinstance(img1, torch.Tensor):
                target_h, target_w = img1.shape[-2:]
                if (orig_h, orig_w) != (target_h, target_w):
                    flow = F.interpolate(
                        flow.unsqueeze(0),
                        size=(target_h, target_w),
                        mode="bilinear",
                        align_corners=False,
                    ).squeeze(0)
                    # Scale horizontal (u) and vertical (v) displacements proportionally
                    flow[0] *= target_w / orig_w
                    flow[1] *= target_h / orig_h

        out = {
            "img1": img1,
            "flow": flow,
            "label": torch.tensor(sample["label"], dtype=torch.long),
            "video_name": video_dir.name,
            "frame_idx": i,
        }
        if img2 is not None:
            out["img2"] = img2
        return out


if __name__ == "__main__":
    import torchvision.transforms as T

    project_root = Path(__file__).resolve().parents[2]
    cache_path = project_root / "data" / "cache"
    if cache_path.exists():
        ds = CachedVODDataset(
            cache_path,
            subset="100",
            split="train",
            transform=T.Compose([T.Resize((640, 640)), T.ToTensor()]),
            frame_stride=10,
        )
        if len(ds) > 0:
            s = ds[0]
            print(f"Keys: {list(s.keys())}")
            print(f"img1: {tuple(s['img1'].shape)} | flow: {tuple(s['flow'].shape)} ({s['flow'].dtype}) | label: {s['label'].item()}")
