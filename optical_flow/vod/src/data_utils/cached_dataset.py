import os
import json
import torch
import numpy as np
from pathlib import Path
from torch.utils.data import Dataset
from PIL import Image

class CachedVODDataset(Dataset):
    """
    Dataset for loading pre-extracted frames and optical flow from the cache.
    """
    def __init__(self, cache_root, subset="100", split="train", transform=None):
        self.cache_root = Path(cache_root) / subset
        self.split = split
        self.transform = transform
        
        # Load the split CSV to know which videos belong to this split
        split_csv = self.cache_root.parent.parent / "dataset_splits" / subset / f"{split}.csv"
        if not split_csv.exists():
            raise FileNotFoundError(f"Split CSV not found at {split_csv}")
        
        import pandas as pd
        self.video_list = pd.read_csv(split_csv)['video_path'].tolist()
        # Convert absolute paths to our cache folder naming convention
        self.video_names = [f"{Path(p).parent.name}_{Path(p).stem}" for p in self.video_list]
        
        self.samples = []
        self._build_index()

    def _build_index(self):
        """Builds a global index mapping index -> (video_dir, frame_idx)."""
        for video_name in self.video_names:
            video_dir = self.cache_root / video_name
            metadata_path = video_dir / "metadata.json"
            
            if not metadata_path.exists():
                continue
                
            with open(metadata_path, 'r') as f:
                meta = json.load(f)
            
            num_frames = meta['extracted_frames']
            # We have num_frames - 1 flow files
            for i in range(num_frames - 1):
                self.samples.append({
                    'video_dir': video_dir,
                    'frame_idx': i
                })
        
        print(f"Loaded {len(self.samples)} samples for {self.split} split.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        video_dir = sample['video_dir']
        i = sample['frame_idx']
        
        # 1. Load Frames (Current and Next)
        img1_path = video_dir / "frames" / f"frame_{i:04d}.jpg"
        img2_path = video_dir / "frames" / f"frame_{i+1:04d}.jpg"
        
        img1 = Image.open(img1_path).convert("RGB")
        img2 = Image.open(img2_path).convert("RGB")
        
        # 2. Load Optical Flow
        flow_path = video_dir / "flow" / f"flow_{i:04d}.npz"
        flow_data = np.load(flow_path)['flow'] # Shape: (H, W, 2)
        
        # Convert flow to torch tensor (C, H, W)
        flow = torch.from_numpy(flow_data).permute(2, 0, 1)
        
        # Apply transforms if any
        if self.transform:
            img1 = self.transform(img1)
            img2 = self.transform(img2)
            
            # Ensure flow matches the transformed image resolution
            target_size = img1.shape[-2:] # (H, W)
            if flow.shape[-2:] != target_size:
                # Use interpolate for tensors (add batch dim and remove)
                flow = torch.nn.functional.interpolate(flow.unsqueeze(0), 
                                                       size=target_size, 
                                                       mode='bilinear', 
                                                       align_corners=False).squeeze(0)
            
        return {
            'img1': img1,
            'img2': img2,
            'flow': flow,
            'video_name': video_dir.name,
            'frame_idx': i
        }

if __name__ == "__main__":
    # Quick test
    import torchvision.transforms as T
    
    cache_path = "/mnt/internal_ssd/Projects/data/cache"
    if os.path.exists(cache_path):
        ds = CachedVODDataset(cache_path, subset="100", split="train", 
                             transform=T.Compose([T.Resize((640, 480)), T.ToTensor()]))
        if len(ds) > 0:
            sample = ds[0]
            print(f"Sample keys: {sample.keys()}")
            print(f"Img shape: {sample['img1'].shape}")
            print(f"Flow shape: {sample['flow'].shape}")
