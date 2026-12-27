"""
Render a portfolio-ready side-by-side annotated demo video (MP4) showcasing
multi-axis ego-motion compensation on Indian helmet-cam stress slices:

  Top-Left:     RGB + YOLOv8n VRU boxes + ego-bike mask (bottom 18%)
  Top-Right:    Raw Farneback flow (fixed 15 px scale)
  Bottom-Left:  8-DoF RANSAC homography residual (catches moving actors during head turns)
  Bottom-Right: Fundamental-matrix epipolar Sampson error + 5x2 hazard sectors (handles parallax)

Each slice runs for `--clip-seconds` centered around its peak disturbance frame,
with a compact live telemetry banner (pan, tilt, roll, inliers, disturbance flag).
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.features.ego_motion_comp import (
    compute_ego_compensated_flow,
    compute_hazard_sectors,
    flow_to_rgb,
)

COCO_VRU_NAMES = {0: "person", 1: "bike", 3: "moto"}
SLICE_ORDER = ["steady_day", "head_turn_or_shake", "night_glare", "dense_mixed_traffic"]


def draw_label_bar(img: np.ndarray, text: str, color=(255, 255, 255), bg=(15, 15, 15)):
    cv2.rectangle(img, (0, 0), (img.shape[1], 28), bg, -1)
    cv2.putText(img, text, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)


def draw_sectors_cv(img: np.ndarray, energy: np.ndarray):
    h, w = img.shape[:2]
    y0, y1 = int(h * 0.25), int(h * 0.82)
    rh, rw = y1 - y0, w
    for di in range(energy.shape[0]):
        ry0 = y0 + int(di * rh / energy.shape[0])
        ry1 = y0 + int((di + 1) * rh / energy.shape[0])
        for ai in range(energy.shape[1]):
            rx0 = int(ai * rw / energy.shape[1])
            rx1 = int((ai + 1) * rw / energy.shape[1])
            e = float(energy[di, ai])
            # BGR colors
            if e >= 0.65:
                col, thick = (48, 59, 255), 2
            elif e >= 0.35:
                col, thick = (0, 204, 255), 2
            else:
                col, thick = (180, 180, 180), 1
            cv2.rectangle(img, (rx0, ry0), (rx1, ry1), col, thick)
            cv2.putText(img, f"{e:.2f}", (rx0 + 5, ry0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)


def main():
    parser = argparse.ArgumentParser(description="Render 4-slice ego-comp portfolio demo video.")
    parser.add_argument("--candidates", type=str, default=str(REPO_ROOT / "runs/stress_mining/subset100_candidates.json"))
    parser.add_argument("--cache-root", type=str, default=str(REPO_ROOT / "data/cache/100"))
    parser.add_argument("--output", type=str, default=str(REPO_ROOT / "runs/ego_comp_demo/indian_helmet_cam_demo.mp4"))
    parser.add_argument("--clip-seconds", type=int, default=8)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--bottom-mask-frac", type=float, default=0.18)
    args = parser.parse_args()

    candidates = json.loads(Path(args.candidates).read_text())
    cache_root = Path(args.cache_root)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    pw, ph = 640, 360  # 1280x720 output (2x2 grid)
    header_h = 40
    frame_w, frame_h = pw * 2, ph * 2 + header_h

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, args.fps, (frame_w, frame_h))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter for {out_path}")

    win_len = args.clip_seconds * args.fps
    total_written = 0

    for slice_name in SLICE_ORDER:
        items = candidates.get(slice_name, [])
        if not items:
            continue
        item = items[0]
        vname = item["video_name"]
        vdir = cache_root / vname
        num_frames = int(item["extracted_frames"])
        peak = int(item.get("peak_disturb_frame", num_frames // 2))

        start = max(0, min(peak - win_len // 2, num_frames - 1 - win_len))
        end = min(num_frames - 1, start + win_len)

        labels_p = vdir / "labels_yolov8n.json"
        frame_labels = json.loads(labels_p.read_text()).get("frames", {}) if labels_p.exists() else {}

        print(f"Rendering [{slice_name}] {vname} frames {start}..{end} ({end - start} frames)...")

        for idx in range(start, end):
            img_p = vdir / "frames" / f"frame_{idx:04d}.jpg"
            flow_p = vdir / "flow" / f"flow_{idx:04d}.npz"
            if not img_p.exists() or not flow_p.exists():
                continue

            bgr_full = cv2.imread(str(img_p))
            flow = np.load(flow_p)["flow"].astype(np.float32)
            est = compute_ego_compensated_flow(
                flow, grid_step=16, ignore_bottom_frac=args.bottom_mask_frac
            )

            # Panel 1: RGB + YOLO + ego mask
            p1 = cv2.resize(bgr_full, (pw, ph))
            mask_y = int(ph * (1.0 - args.bottom_mask_frac))
            overlay = p1.copy()
            cv2.rectangle(overlay, (0, mask_y), (pw, ph), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.55, p1, 0.45, 0, p1)
            cv2.line(p1, (0, mask_y), (pw, mask_y), (0, 165, 255), 1)
            sx, sy = pw / bgr_full.shape[1], ph / bgr_full.shape[0]
            for box in frame_labels.get(str(idx), {}).get("boxes", []):
                cls_id, conf, x1, y1, x2, y2 = box
                if y2 * sy <= mask_y + 15:  # suppress ego-bike mirror hits inside mask
                    cv2.rectangle(p1, (int(x1 * sx), int(y1 * sy)), (int(x2 * sx), int(y2 * sy)), (136, 255, 0), 2)
                    cv2.putText(
                        p1,
                        f"{COCO_VRU_NAMES.get(cls_id, str(cls_id))} {conf:.2f}",
                        (int(x1 * sx), max(38, int(y1 * sy) - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (136, 255, 0),
                        1,
                        cv2.LINE_AA,
                    )
            draw_label_bar(p1, "RGB + YOLOv8n VRUs + Ego-Bike Mask")

            # Panel 2: Raw flow
            p2 = cv2.cvtColor(cv2.resize(flow_to_rgb(flow, max_mag=15.0), (pw, ph)), cv2.COLOR_RGB2BGR)
            draw_label_bar(p2, f"Raw Farneback Flow | median={est.raw_median_mag:.1f} px")

            # Panel 3: Homography residual
            p3 = cv2.cvtColor(cv2.resize(flow_to_rgb(est.residual_flow, max_mag=15.0), (pw, ph)), cv2.COLOR_RGB2BGR)
            h_pct = 100.0 * (1.0 - est.homography_res_median_mag / max(est.raw_median_mag, 1e-6))
            draw_label_bar(p3, f"8-DoF Homography Residual | {est.homography_res_median_mag:.1f} px ({h_pct:+.0f}%) | inl={est.inlier_ratio:.2f}")

            # Panel 4: Epipolar Sampson + 5x2 sectors
            epi_norm = np.clip(est.epipolar_residual / 8.0 * 255.0, 0, 255).astype(np.uint8)
            p4 = cv2.applyColorMap(cv2.resize(epi_norm, (pw, ph)), cv2.COLORMAP_INFERNO)
            epi_energy, _ = compute_hazard_sectors(
                est.epipolar_residual, num_azimuth=5, num_depth=2, y_end_frac=(1.0 - args.bottom_mask_frac), mag_scale=8.0
            )
            draw_sectors_cv(p4, epi_energy)
            draw_label_bar(p4, f"Epipolar Sampson + 5x2 Sectors | {est.epipolar_median_err:.2f} px | inl={est.epipolar_inlier_ratio:.2f}")

            # Compose frame with top banner
            canvas = np.zeros((frame_h, frame_w, 3), dtype=np.uint8)
            flag_color = {
                "steady": (120, 230, 120),
                "head_turn": (0, 210, 255),
                "severe_shake_or_bump": (60, 100, 255),
                "high_parallax": (255, 190, 50),
                "unreliable_fit": (80, 80, 255),
            }.get(est.disturbance_flag, (255, 255, 255))

            banner = (
                f"[{slice_name.upper()}] {vname[:24]} (h={item['hour']:02d}, f={idx:04d})  |  "
                f"pan={est.pan_px:+.1f}px  tilt={est.tilt_px:+.1f}px  roll={est.roll_deg:+.1f}deg  |  "
                f"STATE: {est.disturbance_flag.upper()}"
            )
            cv2.rectangle(canvas, (0, 0), (frame_w, header_h), (24, 24, 28), -1)
            cv2.putText(canvas, banner, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, flag_color, 2, cv2.LINE_AA)

            canvas[header_h : header_h + ph, 0:pw] = p1
            canvas[header_h : header_h + ph, pw : pw * 2] = p2
            canvas[header_h + ph : header_h + ph * 2, 0:pw] = p3
            canvas[header_h + ph : header_h + ph * 2, pw : pw * 2] = p4

            writer.write(canvas)
            total_written += 1

    writer.release()
    print(f"Saved demo video: {out_path} ({total_written} frames, {total_written / args.fps:.1f}s)")


if __name__ == "__main__":
    main()
