"""
Visual & quantitative prototype comparing:
  1. RGB + YOLOv8n VRU boxes (with bottom 12% ego-bike mask drawn)
  2. Raw Farneback flow
  3. 2-DoF median-subtracted residual flow
  4. 8-DoF RANSAC-homography residual flow (handles 3D rotation / planar ground)
  5. Fundamental-matrix Epipolar Sampson residual (handles 3D forward-translation parallax!)

Picks 4 diverse clips from `data/cache/100/`, including a TRUE night clip (recording hour 19..05).
"""

import json
import re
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

COCO_VRU_NAMES = {0: "person", 1: "bike", 3: "moto"}
HOUR_RE = re.compile(r"H_VIDEO_\d{8}(\d{2})\d{4}_")


def parse_hour(path_str: str):
    m = HOUR_RE.search(path_str)
    return int(m.group(1)) if m else None


def pick_clips(stats_csv: Path, cache_root: Path):
    df = pd.read_csv(stats_csv).copy()
    df["hour"] = df["video_path"].apply(parse_hour)
    df["is_nonzero"] = (df["avg_brightness"] > 0) | (df["avg_movement"] > 0) | (df["avg_traffic"] > 0)
    df = df[df["is_nonzero"]].copy()

    def first_cached(sub_df, label, cat_desc):
        for _, row in sub_df.iterrows():
            p = Path(row["video_path"])
            vname = f"{p.parent.name}_{p.stem}"
            vdir = cache_root / vname
            meta_p = vdir / "metadata.json"
            if meta_p.exists():
                n = json.loads(meta_p.read_text()).get("extracted_frames", 0)
                if n >= 300:
                    return (label, cat_desc, vname, vdir, n, row["hour"], float(row["avg_brightness"]))
        return None

    chosen = []
    specs = [
        ("head_turn_day", "day_low_movement_high_traffic", df[df["category"] == "day_low_movement_high_traffic"].sort_values("avg_traffic", ascending=False)),
        ("high_parallax_day", "day_high_movement_high_traffic", df[df["category"] == "day_high_movement_high_traffic"].sort_values("avg_movement", ascending=False)),
        ("bump_morning", "morning_high_movement_ramp", df[df["category"] == "night_or_dark_high_movement_low_traffic"].sort_values("avg_movement", ascending=False)),
        ("true_night", "true_night_19_to_05", df[df["hour"].apply(lambda h: h is not None and (h >= 19 or h <= 5))].sort_values("avg_brightness", ascending=True)),
    ]
    for label, cat_desc, sub in specs:
        picked = first_cached(sub, label, cat_desc)
        if picked is not None:
            chosen.append(picked)
    return chosen


def draw_sectors(ax, energy, h=480, w=640):
    y0, y1 = int(h * 0.25), int(h * 0.88)
    rh, rw = y1 - y0, w
    for di in range(energy.shape[0]):
        ry0 = y0 + int(di * rh / energy.shape[0])
        cell_h = int((di + 1) * rh / energy.shape[0]) - int(di * rh / energy.shape[0])
        for ai in range(energy.shape[1]):
            rx0 = int(ai * rw / energy.shape[1])
            cell_w = int((ai + 1) * rw / energy.shape[1]) - rx0
            e = float(energy[di, ai])
            color = "#ff3b30" if e >= 0.65 else ("#ffcc00" if e >= 0.35 else "#dddddd")
            lw = 1.8 if e >= 0.35 else 0.6
            ax.add_patch(
                patches.Rectangle((rx0, ry0), cell_w, cell_h, linewidth=lw, edgecolor=color, facecolor="none", alpha=0.85)
            )
            ax.text(rx0 + 4, ry0 + 13, f"{e:.2f}", color=color, fontsize=7, fontweight="bold")


def main():
    stats_csv = REPO_ROOT / "data" / "dataset_splits" / "100" / "full_subset_stats.csv"
    cache_root = REPO_ROOT / "data" / "cache" / "100"
    out_dir = REPO_ROOT / "runs" / "ego_comp_demo"
    out_dir.mkdir(parents=True, exist_ok=True)

    clips = pick_clips(stats_csv, cache_root)
    print(f"Selected {len(clips)} clips (with ego-bike mask + epipolar Sampson residual):")

    summary = {}
    fig, axes = plt.subplots(len(clips), 5, figsize=(24, 4.1 * len(clips)))
    if len(clips) == 1:
        axes = np.expand_dims(axes, 0)

    col_titles = [
        "RGB + YOLO Boxes + Ego Mask",
        "Raw Farneback Flow (15 px)",
        "Median Residual (2-DoF)",
        "Homography Residual (8-DoF)",
        "Epipolar Sampson Error (Parallax-Free)",
    ]
    for ci, t in enumerate(col_titles):
        axes[0, ci].set_title(t, fontsize=11.5, fontweight="bold", pad=10)

    for ri, (label, cat_desc, vname, vdir, num_frames, hour, avg_br) in enumerate(clips):
        labels_p = vdir / "labels_yolov8n.json"
        frame_labels = json.loads(labels_p.read_text()).get("frames", {}) if labels_p.exists() else {}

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

            score = est.raw_median_mag * max(est.inlier_ratio, est.epipolar_inlier_ratio) + (
                1.5 if frame_labels.get(str(idx), {}).get("num_vru", 0) > 0 else 0.0
            )
            if score > best_score:
                best_score = score
                best_idx = int(idx)
                best_est = est
                best_flow = flow

        raw_mean = float(np.mean([r["raw_median_mag"] for r in stats_rows]))
        med_mean = float(np.mean([r["median_res_median_mag"] for r in stats_rows]))
        hom_mean = float(np.mean([r["homography_res_median_mag"] for r in stats_rows]))
        epi_mean = float(np.mean([r["epipolar_median_err"] for r in stats_rows]))
        h_inl = float(np.mean([r["inlier_ratio"] for r in stats_rows]))
        f_inl = float(np.mean([r["epipolar_inlier_ratio"] for r in stats_rows]))
        flags = {}
        for r in stats_rows:
            flags[r["disturbance_flag"]] = flags.get(r["disturbance_flag"], 0) + 1

        summary[label] = {
            "video_name": vname,
            "hour": hour,
            "avg_brightness": round(avg_br, 1),
            "raw_median_mag_avg": round(raw_mean, 2),
            "median_res_mag_avg": round(med_mean, 2),
            "homography_res_mag_avg": round(hom_mean, 2),
            "epipolar_median_err_avg": round(epi_mean, 2),
            "homography_inlier_avg": round(h_inl, 3),
            "epipolar_inlier_avg": round(f_inl, 3),
            "disturbance_flags": flags,
            "displayed_frame": best_idx,
            "displayed_metrics": best_est.to_dict(),
        }
        print(
            f"  [{label:17s}] h={hour:02d} br={avg_br:5.1f} | raw={raw_mean:.2f} -> med={med_mean:.2f} "
            f"-> hom={hom_mean:.2f} (inl={h_inl:.2f}) | epi={epi_mean:.2f} (inl={f_inl:.2f}) | {flags}"
        )

        img_bgr = cv2.imread(str(vdir / "frames" / f"frame_{best_idx:04d}.jpg"))
        img_rgb = cv2.cvtColor(cv2.resize(img_bgr, (640, 480)), cv2.COLOR_BGR2RGB)
        sx, sy = 640.0 / img_bgr.shape[1], 480.0 / img_bgr.shape[0]

        ax0 = axes[ri, 0]
        ax0.imshow(img_rgb)
        # Shade bottom 12% ego-bike mask
        ax0.add_patch(patches.Rectangle((0, int(480 * 0.88)), 640, int(480 * 0.12), facecolor="black", alpha=0.45, edgecolor="#ff9500", linewidth=1))
        for box in frame_labels.get(str(best_idx), {}).get("boxes", []):
            cls_id, conf, x1, y1, x2, y2 = box
            ax0.add_patch(patches.Rectangle((x1 * sx, y1 * sy), (x2 - x1) * sx, (y2 - y1) * sy, linewidth=1.4, edgecolor="#00ff88", facecolor="none"))
            ax0.text(x1 * sx, max(0, y1 * sy - 3), f"{COCO_VRU_NAMES.get(cls_id, str(cls_id))} {conf:.2f}", color="#00ff88", fontsize=6.5, backgroundcolor="black")
        ax0.set_ylabel(f"{label}\n(h={hour:02d}, br={avg_br:.0f}, f={best_idx})", fontsize=9.5, fontweight="bold")
        ax0.set_xticks([]); ax0.set_yticks([])

        axes[ri, 1].imshow(flow_to_rgb(best_flow, max_mag=15.0))
        axes[ri, 1].set_xlabel(f"median={best_est.raw_median_mag:.2f} px", fontsize=8.5)
        axes[ri, 1].set_xticks([]); axes[ri, 1].set_yticks([])

        m_pct = 100.0 * (1.0 - best_est.median_res_median_mag / max(best_est.raw_median_mag, 1e-6))
        axes[ri, 2].imshow(flow_to_rgb(best_est.median_residual_flow, max_mag=15.0))
        axes[ri, 2].set_xlabel(f"median={best_est.median_res_median_mag:.2f} px ({m_pct:+.0f}%)", fontsize=8.5)
        axes[ri, 2].set_xticks([]); axes[ri, 2].set_yticks([])

        h_pct = 100.0 * (1.0 - best_est.homography_res_median_mag / max(best_est.raw_median_mag, 1e-6))
        axes[ri, 3].imshow(flow_to_rgb(best_est.residual_flow, max_mag=15.0))
        axes[ri, 3].set_xlabel(
            f"res={best_est.homography_res_median_mag:.2f} px ({h_pct:+.0f}%) | inl={best_est.inlier_ratio:.2f} | "
            f"pan={best_est.pan_px:+.1f} tilt={best_est.tilt_px:+.1f} roll={best_est.roll_deg:+.1f}°",
            fontsize=8,
        )
        axes[ri, 3].set_xticks([]); axes[ri, 3].set_yticks([])

        ax4 = axes[ri, 4]
        ax4.imshow(np.clip(best_est.epipolar_residual, 0, 10.0), cmap="inferno", vmin=0.0, vmax=8.0)
        epi_energy, _ = compute_hazard_sectors(best_est.epipolar_residual, mag_scale=8.0)
        draw_sectors(ax4, epi_energy)
        e_pct = 100.0 * (1.0 - best_est.epipolar_median_err / max(best_est.raw_median_mag, 1e-6))
        ax4.set_xlabel(
            f"sampson={best_est.epipolar_median_err:.2f} px ({e_pct:+.0f}%) | inl={best_est.epipolar_inlier_ratio:.2f} [{best_est.disturbance_flag}]",
            fontsize=8,
        )
        ax4.set_xticks([]); ax4.set_yticks([])

    plt.tight_layout()
    fig_path = out_dir / "ego_comp_epipolar_grid.png"
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    json_path = out_dir / "summary_epipolar.json"
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved figure: {fig_path}")
    print(f"Saved summary: {json_path}")


if __name__ == "__main__":
    main()
