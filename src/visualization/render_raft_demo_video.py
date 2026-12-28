"""
Render a portfolio-ready 2x2 demo video (MP4) using the validated two-stage pipeline:
  Stage 1: Sparse PyrLK on CPU (camera ego-motion + temporal-jerk disturbance flag)
  Stage 2: GPU RAFT-Small dense flow (FP16 autocast) -> Homography + Epipolar Sampson residual + 5x2 sectors

Reads directly from raw `.mp4` videos listed in `runs/full_mining/raft_refined_candidates.json`
(zero video cache dependency).

Layout (1280x760, 15 FPS):
  Top Banner:   [SLICE] clip | pan/tilt/jerk/roll | STATE (jerk-based, mount-pitch immune!)
  Top-Left:     RGB + ego-bike mask (bottom 18%) + PyrLK feature tracks (green=bg, red=moving/parallax)
  Top-Right:    RAFT-Small raw flow (fixed 15 px scale)
  Bottom-Left:  8-DoF Homography residual flow
  Bottom-Right: Epipolar Sampson residual + 5x2 lane-free hazard sectors
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision.models.optical_flow as of_models

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.features.ego_motion_comp import (
    compute_ego_compensated_flow,
    compute_hazard_sectors,
    flow_to_rgb,
    make_ego_mask,
)
from src.features.mine_full_corpus import analyze_pyrlk_pair, resolve_raw_video_path

SLICE_ORDER = [
    "steady_day",
    "head_turn_day_or_any",
    "shake_or_bump",
    "night_glare_traffic",
    "dense_mixed_traffic",
]


def draw_label_bar(img: np.ndarray, text: str, color=(255, 255, 255), bg=(15, 15, 15)):
    cv2.rectangle(img, (0, 0), (img.shape[1], 26), bg, -1)
    cv2.putText(img, text, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.50, color, 1, cv2.LINE_AA)


def draw_sectors_cv(img: np.ndarray, energy: np.ndarray, bottom_mask_frac: float = 0.18):
    h, w = img.shape[:2]
    y0, y1 = int(h * 0.25), int(h * (1.0 - bottom_mask_frac))
    rh, rw = y1 - y0, w
    for di in range(energy.shape[0]):
        ry0 = y0 + int(di * rh / energy.shape[0])
        ry1 = y0 + int((di + 1) * rh / energy.shape[0])
        for ai in range(energy.shape[1]):
            rx0 = int(ai * rw / energy.shape[1])
            rx1 = int((ai + 1) * rw / energy.shape[1])
            e = float(energy[di, ai])
            if e >= 0.65:
                col, thick = (48, 59, 255), 2
            elif e >= 0.35:
                col, thick = (0, 204, 255), 2
            else:
                col, thick = (180, 180, 180), 1
            cv2.rectangle(img, (rx0, ry0), (rx1, ry1), col, thick)
            cv2.putText(img, f"{e:.2f}", (rx0 + 5, ry0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 1, cv2.LINE_AA)


def draw_pyrlk_tracks(img_bgr: np.ndarray, gray1: np.ndarray, gray2: np.ndarray, ego_mask: np.ndarray) -> np.ndarray:
    """Overlay sparse PyrLK tracks (green = epipolar bg inlier, red = moving/parallax outlier)."""
    out = img_bgr.copy()
    feat_mask = ego_mask.astype(np.uint8) * 255
    p0 = cv2.goodFeaturesToTrack(gray1, maxCorners=250, qualityLevel=0.01, minDistance=14, mask=feat_mask)
    if p0 is None or len(p0) < 16:
        return out
    p1, st, _ = cv2.calcOpticalFlowPyrLK(
        gray1, gray2, p0, None, winSize=(21, 21), maxLevel=4,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )
    ok = st.ravel() == 1
    pts1, pts2 = p0[ok, 0, :], p1[ok, 0, :]
    inliers = np.ones(len(pts1), dtype=bool)
    disp = pts2 - pts1
    if len(pts1) >= 16 and float(np.std(disp[:, 0]) + np.std(disp[:, 1])) > 1e-3:
        try:
            F, mf = cv2.findFundamentalMat(pts1, pts2, cv2.FM_RANSAC, 1.5, 0.99, 500)
            if F is not None and F.shape == (3, 3) and mf is not None:
                inliers = mf.ravel().astype(bool)
        except cv2.error:
            pass
    for (x1, y1), (x2, y2), is_in in zip(pts1, pts2, inliers):
        col = (80, 230, 100) if is_in else (60, 60, 255)  # BGR
        cv2.line(out, (int(x1), int(y1)), (int(x2), int(y2)), col, 1, cv2.LINE_AA)
        cv2.circle(out, (int(x2), int(y2)), 2, col, -1)
    return out


def main():
    parser = argparse.ArgumentParser(description="Render RAFT-Small + PyrLK 5-slice demo video.")
    parser.add_argument("--candidates", type=str, default=str(REPO_ROOT / "runs/full_mining/raft_refined_candidates.json"))
    parser.add_argument("--output", type=str, default=str(REPO_ROOT / "runs/ego_comp_demo/indian_raft_pyrlk_demo.mp4"))
    parser.add_argument("--clip-seconds", type=int, default=6)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--pair-step", type=int, default=2, help="Frame gap (~15 FPS on 30 FPS raw video).")
    parser.add_argument("--bottom-mask-frac", type=float, default=0.18)
    parser.add_argument("--tilt-jerk-thresh", type=float, default=12.0)
    args = parser.parse_args()

    candidates = json.loads(Path(args.candidates).read_text())
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading RAFT-Small on {device} (FP16 autocast for low VRAM)...")
    weights = of_models.Raft_Small_Weights.DEFAULT
    raft = of_models.raft_small(weights=weights, progress=False).to(device).eval()
    tf = weights.transforms()

    # Warmup
    dummy = torch.zeros(1, 3, 480, 640, device=device)
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
        raft(dummy, dummy, num_flow_updates=8)

    pw, ph = 640, 360
    header_h = 40
    frame_w, frame_h = pw * 2, ph * 2 + header_h
    ego_mask_flow = make_ego_mask(480, 640, bottom_frac=args.bottom_mask_frac)

    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (frame_w, frame_h))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter for {out_path}")

    n_steps = args.clip_seconds * args.fps
    total_written = 0
    stats = {"old_bump_flags": 0, "jerk_bump_flags": 0, "frames": 0, "raft_ms": [], "pyrlk_ms": []}
    preview_frames = []

    for slice_name in SLICE_ORDER:
        items = candidates.get(slice_name, [])
        if not items:
            continue
        item = items[0]
        vpath = resolve_raw_video_path(item["video_path"])
        if not vpath.exists():
            print(f"Skipping missing video: {vpath}")
            continue

        cap = cv2.VideoCapture(str(vpath))
        total_raw = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        peak = int(item.get("raft_peak_frame", total_raw // 2))
        span = n_steps * args.pair_step
        start = max(5, min(peak - span // 2, total_raw - span - args.pair_step - 5))

        print(f"Rendering [{slice_name:20s}] {item['video_name'][:28]} ({item['split']}) raw {start}..{start + span}...")

        prev_tilt = None
        slice_mid = start + (n_steps // 2) * args.pair_step
        saved_preview = False

        # Read sequentially from `start` for speed (no repeated HEVC keyframe seeks)
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(start))
        ret, prev_bgr_full = cap.read()
        if not ret:
            cap.release()
            continue

        for k in range(n_steps):
            raw_idx = start + k * args.pair_step
            ok_next, next_bgr_full = False, None
            for _ in range(args.pair_step):
                ok_next, next_bgr_full = cap.read()
                if not ok_next:
                    break
            if not ok_next or next_bgr_full is None:
                break

            b1 = cv2.resize(prev_bgr_full, (640, 480))
            b2 = cv2.resize(next_bgr_full, (640, 480))
            g1 = cv2.cvtColor(b1, cv2.COLOR_BGR2GRAY)
            g2 = cv2.cvtColor(b2, cv2.COLOR_BGR2GRAY)
            rgb1 = cv2.cvtColor(b1, cv2.COLOR_BGR2RGB)
            rgb2 = cv2.cvtColor(b2, cv2.COLOR_BGR2RGB)

            # Stage 1: CPU Sparse PyrLK timing + ego-motion sanity check
            t0 = time.perf_counter()
            lk_res = analyze_pyrlk_pair(g1, g2, ego_mask_flow)
            stats["pyrlk_ms"].append((time.perf_counter() - t0) * 1000.0)

            # Stage 2: GPU RAFT-Small dense flow (FP16)
            t1 = torch.from_numpy(rgb1).permute(2, 0, 1).unsqueeze(0)
            t2 = torch.from_numpy(rgb2).permute(2, 0, 1).unsqueeze(0)
            rt1, rt2 = tf(t1, t2)
            t0 = time.perf_counter()
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                flow_t = raft(rt1.to(device), rt2.to(device), num_flow_updates=8)[-1]
            if device.type == "cuda":
                torch.cuda.synchronize()
            stats["raft_ms"].append((time.perf_counter() - t0) * 1000.0)
            flow = flow_t[0].permute(1, 2, 0).float().cpu().numpy()

            # Compare old absolute-tilt flag vs new temporal-jerk flag
            est_old = compute_ego_compensated_flow(flow, grid_step=16, ignore_bottom_frac=args.bottom_mask_frac)
            est = compute_ego_compensated_flow(
                flow,
                grid_step=16,
                ignore_bottom_frac=args.bottom_mask_frac,
                prev_tilt_px=prev_tilt,
                tilt_jerk_thresh=args.tilt_jerk_thresh,
            )
            prev_tilt = est.tilt_px

            stats["frames"] += 1
            if est_old.disturbance_flag == "severe_shake_or_bump":
                stats["old_bump_flags"] += 1
            if est.disturbance_flag == "severe_shake_or_bump":
                stats["jerk_bump_flags"] += 1

            # Panel 1: RGB + PyrLK tracks + ego-bike mask
            p1_full = draw_pyrlk_tracks(b1, g1, g2, ego_mask_flow)
            p1 = cv2.resize(p1_full, (pw, ph))
            mask_y = int(ph * (1.0 - args.bottom_mask_frac))
            overlay = p1.copy()
            cv2.rectangle(overlay, (0, mask_y), (pw, ph), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.55, p1, 0.45, 0, p1)
            cv2.line(p1, (0, mask_y), (pw, mask_y), (0, 165, 255), 1)
            lk_inl = lk_res["f_inl"] if lk_res is not None else 0.0
            draw_label_bar(p1, f"RGB + PyrLK (green=bg, red=out) | F_inl={lk_inl:.2f}")

            # Panel 2: RAFT-Small raw flow
            p2 = cv2.cvtColor(cv2.resize(flow_to_rgb(flow, max_mag=15.0), (pw, ph)), cv2.COLOR_RGB2BGR)
            draw_label_bar(p2, f"RAFT-Small Flow | median={est.raw_median_mag:.1f} px")

            # Panel 3: Homography residual
            p3 = cv2.cvtColor(cv2.resize(flow_to_rgb(est.residual_flow, max_mag=15.0), (pw, ph)), cv2.COLOR_RGB2BGR)
            h_pct = 100.0 * (1.0 - est.homography_res_median_mag / max(est.raw_median_mag, 1e-6))
            draw_label_bar(p3, f"8-DoF Homography Res | {est.homography_res_median_mag:.1f} px ({h_pct:+.0f}%) | inl={est.inlier_ratio:.2f}")

            # Panel 4: Epipolar Sampson + 5x2 sectors
            epi_norm = np.clip(est.epipolar_residual / 8.0 * 255.0, 0, 255).astype(np.uint8)
            p4 = cv2.applyColorMap(cv2.resize(epi_norm, (pw, ph)), cv2.COLORMAP_INFERNO)
            epi_energy, _ = compute_hazard_sectors(
                est.epipolar_residual, num_azimuth=5, num_depth=2,
                y_end_frac=(1.0 - args.bottom_mask_frac), mag_scale=8.0,
            )
            draw_sectors_cv(p4, epi_energy, bottom_mask_frac=args.bottom_mask_frac)
            draw_label_bar(p4, f"Epipolar Sampson + 5x2 | {est.epipolar_median_err:.2f} px | inl={est.epipolar_inlier_ratio:.2f}")

            # Fixed-width non-clipping header banner
            canvas = np.zeros((frame_h, frame_w, 3), dtype=np.uint8)
            flag_color = {
                "steady": (120, 230, 120),
                "head_turn": (0, 210, 255),
                "severe_shake_or_bump": (60, 100, 255),
                "high_parallax": (255, 190, 50),
                "unreliable_fit": (80, 80, 255),
            }.get(est.disturbance_flag, (255, 255, 255))
            jerk_str = f"{est.tilt_jerk_px:.1f}" if est.tilt_jerk_px is not None else "n/a"
            short_slice = slice_name.replace("_day_or_any", "").upper()
            banner = (
                f"[{short_slice}] {item['video_name'][:20]} ({item['split']}, f={raw_idx:04d}) | "
                f"pan={est.pan_px:+.1f} tilt={est.tilt_px:+.1f} jerk={jerk_str} roll={est.roll_deg:+.1f}deg | "
                f"STATE: {est.disturbance_flag.upper()}"
            )
            cv2.rectangle(canvas, (0, 0), (frame_w, header_h), (24, 24, 28), -1)
            cv2.putText(canvas, banner, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.48, flag_color, 1, cv2.LINE_AA)

            canvas[header_h : header_h + ph, 0:pw] = p1
            canvas[header_h : header_h + ph, pw : pw * 2] = p2
            canvas[header_h + ph : header_h + ph * 2, 0:pw] = p3
            canvas[header_h + ph : header_h + ph * 2, pw : pw * 2] = p4

            writer.write(canvas)
            total_written += 1

            if not saved_preview and raw_idx >= slice_mid:
                preview_frames.append(cv2.resize(canvas, (640, 380)))
                saved_preview = True

            prev_bgr_full = next_bgr_full

        cap.release()

    writer.release()

    # Save 2x2 preview grid (first 4 slices) for quick visual inspection
    if len(preview_frames) >= 4:
        grid = np.vstack([np.hstack(preview_frames[:2]), np.hstack(preview_frames[2:4])])
        grid_path = out_path.parent / "raft_demo_preview.png"
        cv2.imwrite(str(grid_path), grid)
        print(f"Saved preview grid: {grid_path}")

    n = max(stats["frames"], 1)
    summary = {
        "output_video": str(out_path),
        "frames": total_written,
        "duration_sec": round(total_written / args.fps, 1),
        "pyrlk_ms_mean": round(float(np.mean(stats["pyrlk_ms"])), 2) if stats["pyrlk_ms"] else None,
        "raft_ms_mean": round(float(np.mean(stats["raft_ms"])), 2) if stats["raft_ms"] else None,
        "old_abs_tilt_bump_count": stats["old_bump_flags"],
        "old_abs_tilt_bump_pct": round(100.0 * stats["old_bump_flags"] / n, 1),
        "new_jerk_bump_count": stats["jerk_bump_flags"],
        "new_jerk_bump_pct": round(100.0 * stats["jerk_bump_flags"] / n, 1),
    }
    summary_path = out_path.parent / "raft_demo_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"Saved demo video: {out_path} ({total_written} frames, {summary['duration_sec']}s)")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
