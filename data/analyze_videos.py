import os
import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO
from tqdm import tqdm
from pathlib import Path
import warnings

warnings.filterwarnings("ignore")

# Paths
SCRIPT_DIR = Path(__file__).parent.absolute()
DATASET_PATH = "/media/prabhat-kumar/Data/wsl_home/Datasets/Helment_Cam_Dataset/Drive_Recordings/"
OUTPUT_CSV = SCRIPT_DIR / "video_stats.csv"
MODEL_PATH = SCRIPT_DIR / "yolov8n.pt"

# Load YOLO model
model = YOLO(str(MODEL_PATH))

# COCO classes for vehicles
VEHICLE_CLASSES = [2, 3, 5, 7]  # car, motorcycle, bus, truck

def analyze_video(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Failed to open {video_path}")
        return None
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30 # default fallback
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # We sample every 5 seconds to speed up the process for huge datasets,
    # but we will take consecutive frames at the sample point to compute optical flow.
    frame_interval = int(fps * 5)
    
    brightness_list = []
    flow_mag_list = []
    traffic_count_list = []
    
    for frame_idx in range(0, total_frames - 5, frame_interval):
        # Read frame 1
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret1, frame1 = cap.read()
        if not ret1:
            continue
            
        # Read frame 2 (5 frames later for small displacement)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx + 5)
        ret2, frame2 = cap.read()
        if not ret2:
            continue
            
        # Resize for faster processing
        frame1_resized = cv2.resize(frame1, (640, 480))
        frame2_resized = cv2.resize(frame2, (640, 480))
        
        gray1 = cv2.cvtColor(frame1_resized, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(frame2_resized, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(frame1_resized, cv2.COLOR_BGR2HSV)
        
        # 1. Brightness
        v_channel = hsv[:,:,2]
        avg_brightness = np.mean(v_channel)
        brightness_list.append(avg_brightness)
        
        # 2. Optical Flow (Movement)
        # Using Farneback
        flow = cv2.calcOpticalFlowFarneback(gray1, gray2, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        avg_mag = np.mean(mag)
        flow_mag_list.append(avg_mag)
            
        # 3. Traffic count (YOLOv8)
        results = model(frame1_resized, classes=VEHICLE_CLASSES, verbose=False)
        traffic_count = 0
        for r in results:
            traffic_count += len(r.boxes)
        traffic_count_list.append(traffic_count)
        
    cap.release()
    
    return {
        'video_path': video_path,
        'avg_brightness': np.mean(brightness_list) if brightness_list else 0,
        'avg_movement': np.mean(flow_mag_list) if flow_mag_list else 0,
        'avg_traffic': np.mean(traffic_count_list) if traffic_count_list else 0,
        'duration_sec': total_frames / fps
    }

def main():
    print(f"Scanning directory: {DATASET_PATH}")
    video_files = list(Path(DATASET_PATH).rglob("*.mp4"))
    print(f"Found {len(video_files)} video files.")
    
    if len(video_files) == 0:
        print("No videos found. Please check the dataset path.")
        return

    results = []
    # If resuming, load existing CSV
    processed_files = set()
    if os.path.exists(OUTPUT_CSV):
        existing_df = pd.read_csv(OUTPUT_CSV)
        processed_files = set(existing_df['video_path'].tolist())
        video_files = [v for v in video_files if str(v) not in processed_files]
        print(f"Resuming... {len(video_files)} videos remaining to process.")
        results = existing_df.to_dict('records')
    
    new_results = []
    for i, v_path in enumerate(tqdm(video_files)):
        stats = analyze_video(str(v_path))
        if stats:
            new_results.append(stats)
            
            # Save progressively every 5 videos completed
            if len(new_results) % 5 == 0:
                all_results = results + new_results
                pd.DataFrame(all_results).to_csv(OUTPUT_CSV, index=False)
                
    # Final save
    if new_results:
        all_results = results + new_results
        pd.DataFrame(all_results).to_csv(OUTPUT_CSV, index=False)
    print(f"Analysis complete. Results saved to {OUTPUT_CSV}")

if __name__ == "__main__":
    main()
