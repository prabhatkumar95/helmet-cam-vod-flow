"""
Visual & quantitative prototype comparing:
  1. Raw Farneback flow
  2. Translation-only median-subtracted residual flow
  3. Multi-axis RANSAC-homography ego-compensated residual flow + 5x2 hazard sectors

Saves a 4-clip comparison figure and summary JSON under `runs/ego_comp_demo/`.
"""

import json
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.features.ego_motion_comp import (
    compute_ego_compensated_flow,
    compute_hazard_sectors,
    flow_to_rgb,
)


TARGET_CATEGORIES = [
    ("steady_day_traffic", "day_low_movement_high_traffic"),
    ("high_motion_day", "day_high_movement_high_traffic"),
    ("high_motion_night", "night_or_dark_high_movement_low_traffic"),
    ("night_traffic", "night_or_dark_low_movement_high_traffic"),
]

COCO_VRU_NAMES = {0: "person", 1: "bike", 3: "moto"}


def pick_clips(stats_csv: Path, cache_root: Path):
    df = pd.read_csv(stats_csv)
    chosen = []
    for label, cat in TARGET_CATEGORIES:
        sub = df[df["category"] == cat].sort_values(
            by="avg_movement" if "high_motion" in label else "avg_traffic",
            ascending=False,
        )
        for _, row in sub.iterrows():
            p = Path(row["video_path"])
            vname = f"{p.parent.name}_{p.stem}"
            vdir = cache_root / vname
            meta_p = vdir / "metadata.json"
            if meta_p.exists():
                n = json.loads(meta_p.read_text()).get("extracted_frames", 0)
                if n >= 300:
                    chosen.append((label, cat, vname, vdir, n))
                    break
    return chosen


def main():
    stats_csv = REPO_ROOT / "data" / "dataset_splits" / "100" / "full_subset_stats.csv"
    cache_root = REPO_ROOT / "data" / "cache" / "100"
    out_dir = REPO_ROOT / "runs" / "ego_comp_demo"
    out_dir.mkdir(parents=True, exist_ok=True)

    clips = pick_clips(stats_csv, cache_root)
    print(f"Selected {len(clips)} representative clips:")

    summary = {}
    fig, axes = plt.subplots(len(clips), 4, figsize=(20, 4.2 * len(clips)))
    if len(clips) == 1:
        axes = np.expand_dims(axes, 0)

    col_titles = [
        "RGB + YOLOv8n VRU Boxes",
        "Raw Farneback Flow (scale=15 px)",
        "Median-Subtracted Residual (2-DoF)",
        "RANSAC Homography Residual + 5x2 Sectors",
    ]
    for ci, t in enumerate(col_titles):
        axes[0, ci].set_title(t, fontsize=12, fontweight="bold", pad=10)

    for ri, (label, cat, vname, vdir, num_frames) in enumerate(clips):
        labels_p = vdir / "labels_yolov8n.json"
        frame_labels = json.loads(labels_p.read_text()).get("frames", {}) if labels_p.exists() else {}

        # Sample 30 frame pairs evenly across clip to measure stats & pick most informative frame
        indices = np.linspace(30, num_frames - 30, 30, dtype=int)
        stats_rows = []
        best_score = -1.0
        best_idx = int(indices[0])
        best_est = None
        best_flow = None

        for idx in indices:
            flow_p = vdir / "flow" / f"flow_{idx:04d}.npz"
            if not flow_p.exists():
                continue
            flow = np.load(flow_p)["flow"].astype(np.float32)
            est = compute_ego_compensated_flow(flow)
            d = est.to_dict()
            d["frame_idx"] = int(idx)
            stats_rows.append(d)

            # Pick a frame with strong ego-motion (or high traffic) and valid RANSAC fit
            score = est.raw_median_mag * est.inlier_ratio + (1.5 if frame_labels.get(str(idx), {}).get("num_vru", 0) > 0 else 0.0)
            if score > best_score:
                best_score = score
                best_idx = int(idx)
                best_est = est
                best_flow = flow

        raw_mean = float(np.mean([r["raw_median_mag"] for r in stats_rows]))
        med_mean = float(np.mean([r["median_res_median_mag"] for r in stats_rows]))
        hom_mean = float(np.mean([r["homography_res_median_mag"] for r in stats_rows]))
        inl_mean = float(np.mean([r["inlier_ratio"] for r in stats_rows]))
        flags = {}
        for r in stats_rows:
            flags[r["disturbance_flag"]] = flags.get(r["disturbance_flag"], 0) + 1

        med_red = 100.0 * (1.0 - med_mean / max(raw_mean, 1e-6))
        hom_red = 100.0 * (1.0 - hom_mean / max(raw_mean, 1e-6))

        summary[label] = {
            "video_name": vname,
            "category": cat,
            "n_sampled_pairs": len(stats_rows),
            "raw_median_mag_avg": round(raw_mean, 2),
            "median_res_mag_avg": round(med_mean, 2),
            "homography_res_mag_avg": round(hom_mean, 2),
            "median_reduction_pct": round(med_red, 1),
            "homography_reduction_pct": round(hom_red, 1),
            "inlier_ratio_avg": round(inl_mean, 3),
            "disturbance_flags": flags,
            "displayed_frame": best_idx,
            "displayed_metrics": best_est.to_dict(),
        }
        print(
            f"  [{label}] {vname[:26]} | raw={raw_mean:.2f} -> med={med_mean:.2f} ({med_red:+.1f}%) "
            f"-> hom={hom_mean:.2f} ({hom_red:+.1f}%) | inl={inl_mean:.2f} | flags={flags}"
        )

        # Render chosen frame
        img_bgr = cv2.imread(str(vdir / "frames" / f"frame_{best_idx:04d}.jpg"))
        img_rgb = cv2.cvtColor(cv2.resize(img_bgr, (640, 480)), cv2.COLOR_BGR2RGB)
        sx, sy = 640.0 / img_bgr.shape[1], 480.0 / img_bgr.shape[0]

        # Panel 0: RGB + YOLO boxes
        ax0 = axes[ri, 0]
        ax0.imshow(img_rgb)
        for box in frame_labels.get(str(best_idx), {}).get("boxes", []):
            cls_id, conf, x1, y1, x2, y2 = box
            rect = patches.Rectangle(
                (x1 * sx, y1 * sy),
                (x2 - x1) * sx,
                (y2 - y1) * sy,
                linewidth=1.5,
                edgecolor="#00ff88",
                facecolor="none",
            )
            ax0.add_patch(rect)
            ax0.text(
                x1 * sx,
                max(0, y1 * sy - 3),
                f"{COCO_VRU_NAMES.get(cls_id, str(cls_id))} {conf:.2f}",
                color="#00ff88",
                fontsize=7,
                backgroundcolor="black",
            )
        ax0.set_ylabel(f"{label}\n(f={best_idx})", fontsize=10, fontweight="bold")
        ax0.set_xticks([])
        ax0.set_yticks([])

        # Panel 1: Raw flow
        ax1 = axes[ri, 1]
        ax1.imshow(flow_to_rgb(best_flow, max_mag=15.0))
        ax1.set_xlabel(f"median={best_est.raw_median_mag:.2f} px", fontsize=9)
        ax1.set_xticks([])
        ax1.set_yticks([])

        # Panel 2: Median-subtracted residual
        ax2 = axes[ri, 2]
        ax2.imshow(flow_to_rgb(best_est.median_residual_flow, max_mag=15.0))
        m_pct = 100.0 * (1.0 - best_est.median_res_median_mag / max(best_est.raw_median_mag, 1e-6))
        ax2.set_xlabel(f"median={best_est.median_res_median_mag:.2f} px ({m_pct:+.0f}%)", fontsize=9)
        ax2.set_xticks([])
        ax2.set_yticks([])

        # Panel 3: Homography residual + 5x2 hazard sectors
        ax3 = axes[ri, 3]
        ax3.imshow(flow_to_rgb(best_est.residual_flow, max_mag=15.0))
        energy, _ = compute_hazard_sectors(best_est.residual_flow, num_azimuth=5, num_depth=2)
        h, w = 480, 640
        y0, y1 = int(h * 0.25), int(h * 0.90)
        rh, rw = y1 - y0, w
        for di in range(2):
            ry0 = y0 + int(di * rh / 2)
            cell_h = int((di + 1) * rh / 2) - int(di * rh / 2)
            for ai in range(5):
                rx0 = int(ai * rw / 5)
                cell_w = int((ai + 1) * rw / 5) - rx0
                e = float(energy[di, ai])
                color = "#ff3b30" if e >= 0.65 else ("#ffcc00" if e >= 0.35 else "#ffffff")
                lw = 2.0 if e >= 0.35 else 0.7
                ax3.add_patch(
                    patches.Rectangle((rx0, ry0), cell_w, cell_h, linewidth=lw, edgecolor=color, facecolor="none", alpha=0.85)
                )
                ax3.text(rx0 + 4, ry0 + 14, f"{e:.2f}", color=color, fontsize=7.5, fontweight="bold")
        h_pct = 100.0 * (1.0 - best_est.homography_res_median_mag / max(best_est.raw_median_mag, 1e-6))
        ax3.set_xlabel(
            f"res={best_est.homography_res_median_mag:.2f} px ({h_pct:+.0f}%) | "
            f"pan={best_est.pan_px:+.1f} tilt={best_est.tilt_px:+.1f} roll={best_est.roll_deg:+.1f}° | "
            f"inl={best_est.inlier_ratio:.2f} [{best_est.disturbance_flag}]",
            fontsize=8.2,
        )
        ax3.set_xticks([])
        ax3.set_yticks([])

    plt.tight_layout()
    fig_path = out_dir / "ego_comp_4clip_grid.png"
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    json_path = out_dir / "summary.json"
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved figure: {fig_path}")
    print(f"Saved summary: {json_path}")


if __name__ == "__main__":
    main()
