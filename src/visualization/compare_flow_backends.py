"""
Head-to-head benchmark comparing optical flow backends on hard Indian helmet-cam clips:
  1. Cached Farneback (CPU dense baseline, 640x480)
  2. Sparse PyrLK (Shi-Tomasi + Lucas-Kanade, fast CPU ego-motion tracker)
  3. GPU RAFT-Small (learned dense flow, torchvision)
  4. GPU RAFT-Large (learned dense flow, torchvision)

Quantitative metrics (across 8 frame pairs per clip = 40 pairs total, no GT labels needed):
  - Runtime per pair (ms) and effective FPS
  - Photometric warp MAE (mean |I_t(x,y) - I_{t+1}(x+u, y+v)| in 0..255 gray, lower = truer tracking!)
  - RANSAC homography inlier ratio (higher = cleaner background consensus)
  - Epipolar fundamental-matrix inlier ratio & median Sampson error (lower = less flicker/noise)

Visual comparison PNG:
  runs/flow_backend_cmp/flow_backends_grid.png
"""

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision.models.optical_flow as of_models

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.features.ego_motion_comp import (
    compute_ego_compensated_flow,
    flow_to_rgb,
    make_ego_mask,
)

# 5 hard, diverse clips from subset 100 (day head turn, fast parallax, speed breaker, 2 active night clips)
SAMPLE_CLIPS: List[Tuple[str, str, int]] = [
    ("head_turn_day", "27-Sep-2024_H_VIDEO_27092024080742_1727404662963", 609),
    ("high_parallax_day", "19-Sep-2024_H_VIDEO_19092024151822_1726739302622", 667),
    ("bump_morning", "22-Nov-2024_H_VIDEO_22112024082834_1732244314002", 377),
    ("night_turn_2124", "26-Sep-2024_H_VIDEO_26092024212449_1727366089172", 60),
    ("night_traffic_2000", "11-Oct-2024_H_VIDEO_11102024200007_1728657007970", 330),
]


def resolve_clip_dirs(cache_root: Path) -> List[Tuple[str, str, Path, int]]:
    """Verify exact clip directory names (prefix-match fallback if timestamp differs)."""
    all_dirs = {d.name: d for d in cache_root.iterdir() if d.is_dir()}
    resolved = []
    for label, vname, peak in SAMPLE_CLIPS:
        if vname in all_dirs:
            resolved.append((label, vname, all_dirs[vname], peak))
            continue
        prefix = "_".join(vname.split("_")[:4])
        matches = sorted(name for name in all_dirs if name.startswith(prefix))
        if matches:
            resolved.append((label, matches[0], all_dirs[matches[0]], peak))
        else:
            # Fallback to same date + recording hour
            date_prefix = vname.split("_")[0]
            hh_prefix = vname.split("_")[3][:10]
            matches = sorted(name for name in all_dirs if name.startswith(date_prefix) and hh_prefix in name)
            if matches:
                resolved.append((label, matches[0], all_dirs[matches[0]], peak))
            else:
                print(f"WARNING: clip not found for {label} ({vname})")
    return resolved


def photometric_warp_mae(img1_gray: np.ndarray, img2_gray: np.ndarray, flow: np.ndarray, mask: np.ndarray) -> float:
    """Mean absolute error between I_t and I_{t+1} warped back using flow (u, v)."""
    h, w = img1_gray.shape[:2]
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    map_x = x + flow[..., 0]
    map_y = y + flow[..., 1]
    in_bounds = (map_x >= 0) & (map_x <= w - 1) & (map_y >= 0) & (map_y <= h - 1) & mask
    if not np.any(in_bounds):
        return float("nan")
    warped = cv2.remap(img2_gray, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    diff = np.abs(img1_gray.astype(np.float32) - warped.astype(np.float32))
    return float(diff[in_bounds].mean())


def run_sparse_pyrlk(gray1: np.ndarray, gray2: np.ndarray, mask: np.ndarray) -> Dict:
    t0 = time.perf_counter()
    feat_mask = (mask.astype(np.uint8)) * 255
    p0 = cv2.goodFeaturesToTrack(gray1, maxCorners=400, qualityLevel=0.01, minDistance=12, mask=feat_mask)
    if p0 is None or len(p0) < 16:
        return {"ms": (time.perf_counter() - t0) * 1000.0, "h_inl": 0.0, "f_inl": 0.0, "epi_err": 0.0, "vis": None}

    p1, st, _ = cv2.calcOpticalFlowPyrLK(
        gray1, gray2, p0, None, winSize=(21, 21), maxLevel=4,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )
    ok = (st.ravel() == 1)
    pts1 = p0[ok, 0, :]
    pts2 = p1[ok, 0, :]

    h_inl = 0.0
    f_inl = 0.0
    epi_err = 0.0
    inlier_mask_f = np.ones(len(pts1), dtype=bool)
    if len(pts1) >= 16:
        try:
            H, mh = cv2.findHomography(pts1, pts2, cv2.RANSAC, 2.5, maxIters=1000, confidence=0.99)
            if H is not None and mh is not None:
                h_inl = float(mh.mean())
        except cv2.error:
            pass
        try:
            F, mf = cv2.findFundamentalMat(pts1, pts2, cv2.FM_RANSAC, 1.5, 0.99, 1000)
            if F is not None and F.shape == (3, 3) and mf is not None:
                f_inl = float(mf.mean())
                inlier_mask_f = mf.ravel().astype(bool)
                # Compute Sampson error at tracked points
                ones = np.ones((len(pts1), 1), dtype=np.float64)
                x1 = np.hstack([pts1, ones])
                x2 = np.hstack([pts2, ones])
                Fx1 = (F @ x1.T).T
                FTx2 = (F.T @ x2.T).T
                num = np.sum(x2 * Fx1, axis=1)
                denom = Fx1[:, 0] ** 2 + Fx1[:, 1] ** 2 + FTx2[:, 0] ** 2 + FTx2[:, 1] ** 2
                denom = np.maximum(denom, 1e-6)
                epi_err = float(np.median(np.abs(num) / np.sqrt(denom)))
        except cv2.error:
            pass

    ms = (time.perf_counter() - t0) * 1000.0
    return {
        "ms": ms,
        "h_inl": h_inl,
        "f_inl": f_inl,
        "epi_err": epi_err,
        "pts1": pts1,
        "pts2": pts2,
        "inliers": inlier_mask_f,
        "n_pts": int(len(pts1)),
    }


def draw_lk_overlay(img_rgb: np.ndarray, lk: Dict, bottom_frac: float = 0.18) -> np.ndarray:
    out = img_rgb.copy()
    h, w = out.shape[:2]
    cv2.rectangle(out, (0, int(h * (1.0 - bottom_frac))), (w, h), (0, 0, 0), -1)
    if lk.get("pts1") is None:
        return out
    for (x1, y1), (x2, y2), is_in in zip(lk["pts1"], lk["pts2"], lk["inliers"]):
        col = (0, 230, 110) if is_in else (255, 60, 60)
        cv2.line(out, (int(x1), int(y1)), (int(x2), int(y2)), col, 1, cv2.LINE_AA)
        cv2.circle(out, (int(x2), int(y2)), 2, col, -1)
    return out


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache_root = REPO_ROOT / "data" / "cache" / "100"
    out_dir = REPO_ROOT / "runs" / "flow_backend_cmp"
    out_dir.mkdir(parents=True, exist_ok=True)

    clips = resolve_clip_dirs(cache_root)
    print(f"Resolved {len(clips)} hard clips on device={device}:")
    for label, vn, _, peak in clips:
        print(f"  {label:18s}: {vn} (peak f={peak})")

    # Load torchvision RAFT models (inputs resized cleanly to 640x480, already divisible by 8)
    print("Loading RAFT-Small and RAFT-Large weights...")
    w_small = of_models.Raft_Small_Weights.DEFAULT
    raft_small = of_models.raft_small(weights=w_small, progress=False).to(device).eval()
    tf_small = w_small.transforms()

    w_large = of_models.Raft_Large_Weights.DEFAULT
    raft_large = of_models.raft_large(weights=w_large, progress=False).to(device).eval()
    tf_large = w_large.transforms()

    # Warmup GPU
    dummy = torch.zeros(1, 3, 480, 640, device=device)
    with torch.no_grad():
        raft_small(dummy, dummy, num_flow_updates=8)
        raft_large(dummy, dummy, num_flow_updates=8)
    if device.type == "cuda":
        torch.cuda.synchronize()

    mask = make_ego_mask(480, 640, bottom_frac=0.18)

    backends = ["farneback", "pyrlk", "raft_small", "raft_large"]
    agg = {b: {"ms": [], "warp_mae": [], "h_inl": [], "f_inl": [], "epi_err": []} for b in backends}
    per_clip = {}

    fig, axes = plt.subplots(len(clips), 6, figsize=(28, 4.0 * len(clips)))
    col_titles = [
        "RGB (peak frame)",
        "Farneback Raw (15px)",
        "RAFT-Small Raw (15px)",
        "RAFT-Large Raw (15px)",
        "RAFT-Large Epipolar + Mask",
        "Sparse PyrLK (green=bg, red=out)",
    ]
    for ci, t in enumerate(col_titles):
        axes[0, ci].set_title(t, fontsize=11, fontweight="bold", pad=8)

    for ri, (label, vn, vdir, peak) in enumerate(clips):
        meta = json.loads((vdir / "metadata.json").read_text())
        n_frames = int(meta["extracted_frames"])
        # 8 evenly spaced pairs centered on peak frame (stride 5 within +/- 20 frames)
        start = max(5, min(peak - 18, n_frames - 40))
        pair_indices = [start + i * 5 for i in range(8)]
        clip_stats = {b: {"ms": [], "warp_mae": [], "h_inl": [], "f_inl": [], "epi_err": []} for b in backends}

        vis_idx = min(pair_indices, key=lambda idx: abs(idx - peak))
        vis_bundle = None

        for idx in pair_indices:
            p1 = vdir / "frames" / f"frame_{idx:04d}.jpg"
            p2 = vdir / "frames" / f"frame_{idx+1:04d}.jpg"
            if not p1.exists() or not p2.exists():
                continue

            bgr1 = cv2.resize(cv2.imread(str(p1)), (640, 480))
            bgr2 = cv2.resize(cv2.imread(str(p2)), (640, 480))
            rgb1 = cv2.cvtColor(bgr1, cv2.COLOR_BGR2RGB)
            rgb2 = cv2.cvtColor(bgr2, cv2.COLOR_BGR2RGB)
            g1 = cv2.cvtColor(bgr1, cv2.COLOR_BGR2GRAY)
            g2 = cv2.cvtColor(bgr2, cv2.COLOR_BGR2GRAY)

            # 1. Farneback (timed live on CPU for apples-to-apples speed comparison)
            t0 = time.perf_counter()
            fb_flow = cv2.calcOpticalFlowFarneback(g1, g2, None, 0.5, 3, 15, 3, 5, 1.2, 0).astype(np.float32)
            fb_ms = (time.perf_counter() - t0) * 1000.0
            fb_est = compute_ego_compensated_flow(fb_flow, grid_step=16, ignore_bottom_frac=0.18)
            fb_mae = photometric_warp_mae(g1, g2, fb_flow, mask)
            for d in (clip_stats["farneback"], agg["farneback"]):
                d["ms"].append(fb_ms); d["warp_mae"].append(fb_mae); d["h_inl"].append(fb_est.inlier_ratio); d["f_inl"].append(fb_est.epipolar_inlier_ratio); d["epi_err"].append(fb_est.epipolar_median_err)

            # 2. Sparse PyrLK
            lk = run_sparse_pyrlk(g1, g2, mask)
            for d in (clip_stats["pyrlk"], agg["pyrlk"]):
                d["ms"].append(lk["ms"]); d["h_inl"].append(lk["h_inl"]); d["f_inl"].append(lk["f_inl"]); d["epi_err"].append(lk["epi_err"])

            # 3. GPU RAFT-Small
            t1 = torch.from_numpy(rgb1).permute(2, 0, 1).unsqueeze(0)
            t2 = torch.from_numpy(rgb2).permute(2, 0, 1).unsqueeze(0)
            rs_1, rs_2 = tf_small(t1, t2)
            rs_1, rs_2 = rs_1.to(device), rs_2.to(device)
            if device.type == "cuda": torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                rs_flow_t = raft_small(rs_1, rs_2, num_flow_updates=8)[-1]
            if device.type == "cuda": torch.cuda.synchronize()
            rs_ms = (time.perf_counter() - t0) * 1000.0
            rs_flow = rs_flow_t[0].permute(1, 2, 0).cpu().numpy().astype(np.float32)
            rs_est = compute_ego_compensated_flow(rs_flow, grid_step=16, ignore_bottom_frac=0.18)
            rs_mae = photometric_warp_mae(g1, g2, rs_flow, mask)
            for d in (clip_stats["raft_small"], agg["raft_small"]):
                d["ms"].append(rs_ms); d["warp_mae"].append(rs_mae); d["h_inl"].append(rs_est.inlier_ratio); d["f_inl"].append(rs_est.epipolar_inlier_ratio); d["epi_err"].append(rs_est.epipolar_median_err)

            # 4. GPU RAFT-Large
            rl_1, rl_2 = tf_large(t1, t2)
            rl_1, rl_2 = rl_1.to(device), rl_2.to(device)
            if device.type == "cuda": torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                rl_flow_t = raft_large(rl_1, rl_2, num_flow_updates=12)[-1]
            if device.type == "cuda": torch.cuda.synchronize()
            rl_ms = (time.perf_counter() - t0) * 1000.0
            rl_flow = rl_flow_t[0].permute(1, 2, 0).cpu().numpy().astype(np.float32)
            rl_est = compute_ego_compensated_flow(rl_flow, grid_step=16, ignore_bottom_frac=0.18)
            rl_mae = photometric_warp_mae(g1, g2, rl_flow, mask)
            for d in (clip_stats["raft_large"], agg["raft_large"]):
                d["ms"].append(rl_ms); d["warp_mae"].append(rl_mae); d["h_inl"].append(rl_est.inlier_ratio); d["f_inl"].append(rl_est.epipolar_inlier_ratio); d["epi_err"].append(rl_est.epipolar_median_err)

            if idx == vis_idx:
                vis_bundle = (rgb1, fb_flow, fb_est, fb_mae, rs_flow, rs_est, rs_mae, rl_flow, rl_est, rl_mae, lk)

        per_clip[label] = {
            "video_name": vn,
            "vis_frame": vis_idx,
            **{
                b: {
                    k: round(float(np.mean(v)), 3) if v else None
                    for k, v in clip_stats[b].items()
                }
                for b in backends
            },
        }

        rgb1, fb_flow, fb_est, fb_mae, rs_flow, rs_est, rs_mae, rl_flow, rl_est, rl_mae, lk = vis_bundle
        axes[ri, 0].imshow(rgb1)
        axes[ri, 0].set_ylabel(f"{label}\n(f={vis_idx})", fontsize=9.5, fontweight="bold")
        axes[ri, 1].imshow(flow_to_rgb(fb_flow, max_mag=15.0))
        axes[ri, 1].set_xlabel(f"MAE={fb_mae:.2f} | H_inl={fb_est.inlier_ratio:.2f} | F_inl={fb_est.epipolar_inlier_ratio:.2f}", fontsize=8)
        axes[ri, 2].imshow(flow_to_rgb(rs_flow, max_mag=15.0))
        axes[ri, 2].set_xlabel(f"MAE={rs_mae:.2f} | H_inl={rs_est.inlier_ratio:.2f} | F_inl={rs_est.epipolar_inlier_ratio:.2f}", fontsize=8)
        axes[ri, 3].imshow(flow_to_rgb(rl_flow, max_mag=15.0))
        axes[ri, 3].set_xlabel(f"MAE={rl_mae:.2f} | H_inl={rl_est.inlier_ratio:.2f} | F_inl={rl_est.epipolar_inlier_ratio:.2f}", fontsize=8)
        axes[ri, 4].imshow(np.clip(rl_est.epipolar_residual, 0, 8.0), cmap="inferno", vmin=0.0, vmax=8.0)
        axes[ri, 4].set_xlabel(f"sampson={rl_est.epipolar_median_err:.2f} px [{rl_est.disturbance_flag}]", fontsize=8)
        axes[ri, 5].imshow(draw_lk_overlay(rgb1, lk))
        axes[ri, 5].set_xlabel(f"n={lk['n_pts']} | H_inl={lk['h_inl']:.2f} | F_inl={lk['f_inl']:.2f}", fontsize=8)
        for ci in range(6):
            axes[ri, ci].set_xticks([]); axes[ri, ci].set_yticks([])

    plt.tight_layout()
    fig_path = out_dir / "flow_backends_grid.png"
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "n_pairs_total": len(agg["farneback"]["ms"]),
        "overall": {
            b: {
                "ms_per_pair": round(float(np.mean(agg[b]["ms"])), 2),
                "fps": round(1000.0 / max(float(np.mean(agg[b]["ms"])), 1e-6), 1),
                "warp_mae": round(float(np.mean(agg[b]["warp_mae"])), 2) if agg[b]["warp_mae"] else None,
                "hom_inlier_ratio": round(float(np.mean(agg[b]["h_inl"])), 3),
                "epi_inlier_ratio": round(float(np.mean(agg[b]["f_inl"])), 3),
                "epi_median_err_px": round(float(np.mean(agg[b]["epi_err"])), 3),
            }
            for b in backends
        },
        "per_clip": per_clip,
    }
    json_path = out_dir / "metrics.json"
    json_path.write_text(json.dumps(summary, indent=2))

    print("\n=== OVERALL BENCHMARK (40 hard pairs, 640x480) ===")
    for b in backends:
        m = summary["overall"][b]
        mae_s = f"{m['warp_mae']:5.2f}" if m["warp_mae"] is not None else "  n/a"
        print(
            f"  {b:12s} | {m['ms_per_pair']:6.1f} ms ({m['fps']:5.1f} FPS) | warp_MAE={mae_s} "
            f"| H_inl={m['hom_inlier_ratio']:.3f} | F_inl={m['epi_inlier_ratio']:.3f} | epi_err={m['epi_median_err_px']:.2f} px"
        )
    print(f"\nSaved figure: {fig_path}")
    print(f"Saved metrics: {json_path}")


if __name__ == "__main__":
    main()
