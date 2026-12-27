import os
import cv2
import numpy as np
import json
from pathlib import Path
from tqdm import tqdm
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed

def get_video_paths(split_root):
    """Collect deduplicated (resolved_video_path, video_name) pairs from split CSVs."""
    import pandas as pd

    seen = set()
    unique_entries = []
    for split in ['train', 'val', 'test']:
        csv_path = split_root / f"{split}.csv"
        if not csv_path.exists():
            continue
        df = pd.read_csv(csv_path)
        for raw_path in df['video_path'].tolist():
            orig_path = Path(raw_path)
            video_name = f"{orig_path.parent.name}_{orig_path.stem}"
            if video_name in seen:
                continue
            seen.add(video_name)

            local_path = split_root / split / f"{orig_path.parent.name}_{orig_path.name}"
            if local_path.exists():
                resolved_path = str(local_path)
            elif raw_path.startswith("/media/prabhat-kumar/Data/"):
                remapped = "/mnt/Data/" + raw_path[len("/media/prabhat-kumar/Data/"):]
                resolved_path = remapped if Path(remapped).exists() else raw_path
            else:
                resolved_path = raw_path

            unique_entries.append((resolved_path, video_name))

    unique_entries.sort(key=lambda x: x[1])
    return unique_entries

def extract_features(video_path, cache_root, video_name=None, target_fps=15, rgb_size=(1280, 720), flow_size=(640, 480), show_progress=True):
    video_path = Path(video_path)
    
    # Default video_name if not provided
    if video_name is None:
        video_name = f"{video_path.parent.name}_{video_path.stem}"

    video_cache_dir = cache_root / video_name
    
    metadata_path = video_cache_dir / "metadata.json"
    if metadata_path.exists():
        return # Skip if already processed

    frames_dir = video_cache_dir / "frames"
    flow_dir = video_cache_dir / "flow"
    frames_dir.mkdir(parents=True, exist_ok=True)
    flow_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"Failed to open {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Calculate skip interval to reach target_fps
    skip_interval = max(1, int(round(fps / target_fps)))
    
    prev_gray = None
    frame_idx = 0
    extracted_count = 0
    
    pbar = tqdm(total=total_frames, desc=f"Processing {video_name}", leave=False) if show_progress else None
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        if frame_idx % skip_interval == 0:
            # 1. Save RGB Frame (720p)
            frame_rgb = cv2.resize(frame, rgb_size)
            cv2.imwrite(str(frames_dir / f"frame_{extracted_count:04d}.jpg"), frame_rgb, [cv2.IMWRITE_JPEG_QUALITY, 90])
            
            # 2. Compute and Save Optical Flow (640x480)
            frame_flow_input = cv2.resize(frame, flow_size)
            gray = cv2.cvtColor(frame_flow_input, cv2.COLOR_BGR2GRAY)
            
            if prev_gray is not None:
                # Farneback Optical Flow
                flow = cv2.calcOpticalFlowFarneback(prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
                # Save as float16 to save space
                np.savez_compressed(flow_dir / f"flow_{extracted_count-1:04d}.npz", flow=flow.astype(np.float16))
            
            prev_gray = gray
            extracted_count += 1
            
        frame_idx += 1
        if pbar is not None:
            pbar.update(1)
        
    cap.release()
    if pbar is not None:
        pbar.close()
    
    # Save metadata
    metadata = {
        "original_path": str(video_path),
        "video_name": video_name,
        "original_fps": fps,
        "target_fps": target_fps,
        "extracted_frames": extracted_count,
        "rgb_resolution": rgb_size,
        "flow_resolution": flow_size
    }
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=4)

def _process_entry(args):
    v_path, cache_root, v_name = args
    cv2.setNumThreads(1)
    try:
        extract_features(v_path, cache_root, video_name=v_name, show_progress=False)
        return v_name, None
    except Exception as e:
        return v_name, f"Error processing {v_path}: {e}"

def main():
    parser = argparse.ArgumentParser(description="Batch extract frames and optical flow to cache.")
    parser.add_argument("--subset", type=str, choices=["100", "500"], default="100", help="Which subset to process.")
    parser.add_argument("--workers", type=int, default=1, help="Number of parallel worker processes.")
    args = parser.parse_args()

    project_root = Path(__file__).parents[4] # Adjust based on src/features/ location
    split_root = project_root / "data" / "dataset_splits" / args.subset
    cache_root = project_root / "data" / "cache" / args.subset
    
    print(f"Starting feature extraction for subset: {args.subset} (workers={args.workers})")
    video_entries = get_video_paths(split_root)
    pending = [(p, cache_root, n) for p, n in video_entries if not (cache_root / n / "metadata.json").exists()]
    print(f"Found {len(video_entries)} unique videos ({len(video_entries) - len(pending)} already cached, {len(pending)} pending).")

    if args.workers <= 1:
        for v_path, _, v_name in tqdm(pending, desc="Total Progress"):
            try:
                extract_features(v_path, cache_root, video_name=v_name)
            except Exception as e:
                print(f"Error processing {v_path}: {e}")
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = [executor.submit(_process_entry, entry) for entry in pending]
            for fut in tqdm(as_completed(futures), total=len(futures), desc="Total Progress"):
                _, err = fut.result()
                if err:
                    print(err)

if __name__ == "__main__":
    main()
