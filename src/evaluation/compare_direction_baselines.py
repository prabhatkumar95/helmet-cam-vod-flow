"""
3-way general focus-direction comparison across the 3 temporal CVAT spans
(`span-01`, `span-02`, `span-03` = `verify-01`, `verify-02`, `verify-05`):

  1. Frame-center Gaussian baseline
  2. GazeAhead temporal heatmap (RGB-only BDD-A prior)
  3. GazeAhead + ego-compensated RAFT-Small motion cue (SOTIF-gated)

Reports:
  - Coarse 3x3 direction accuracy (top-1 / top-2) & center-of-mass error (% diag)
    against the user's saved human-verified anchor points at frame 60
  - Full-span (16 keyframes/clip) temporal stability (adjacent-frame CC & CoM jitter)
  - Distribution similarity (SIM, CC) between GazeAhead and motion-augmented maps

Outputs (under `runs/direction_comparison/`, gitignored):
  - `metrics.json`
  - `direction_comparison_grid.png`
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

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

from src.evaluation.direction_metrics import (
    center_of_mass,
    direction_summary,
    fuse_attention_with_motion,
    grid_distribution,
    make_center_gaussian,
    normalize_distribution,
    pearson_cc,
    similarity_sim,
)
from src.features.ego_motion_comp import compute_ego_compensated_flow
from src.features.sector_hazard import CONFIDENCE_BY_FLAG


def smooth_motion_map(res_map: np.ndarray, h: int, w: int, sigma_frac: float = 0.08) -> np.ndarray:
    """Resize and Gaussian-smooth a residual motion map into a broad direction cue."""
    resized = cv2.resize(np.maximum(res_map.astype(np.float32), 0.0), (w, h), interpolation=cv2.INTER_LINEAR)
    kx = max(3, int(round(w * sigma_frac)) | 1)
    ky = max(3, int(round(h * sigma_frac)) | 1)
    return cv2.GaussianBlur(resized, (kx, ky), 0)


def main():
    parser = argparse.ArgumentParser(description="3-way directional attention comparison on temporal CVAT spans.")
    parser.add_argument("--temporal-dir", type=str, default=str(REPO_ROOT / "runs/cvat_attention_temporal"))
    parser.add_argument("--review-json", type=str, default=str(REPO_ROOT / "runs/cvat_attention_assisted/review_results.json"))
    parser.add_argument("--out-dir", type=str, default=str(REPO_ROOT / "runs/direction_comparison"))
    parser.add_argument("--motion-weight", type=float, default=0.35)
    parser.add_argument("--pair-step", type=int, default=2)
    args = parser.parse_args()

    tdir = Path(args.temporal_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((tdir / "manifest.json").read_text())
    review_data = json.loads(Path(args.review_json).read_text())
    human_by_task = {r["task"]: r for r in review_data["reviews"]}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading RAFT-Small on {device} (FP16)...")
    weights = of_models.Raft_Small_Weights.DEFAULT
    raft = of_models.raft_small(weights=weights, progress=False).to(device).eval()
    tf = weights.transforms()

    # Warmup
    dummy = torch.zeros(1, 3, 480, 640, device=device)
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
        raft(dummy, dummy, num_flow_updates=8)

    methods = ("center", "gazeahead", "gazeahead_plus_motion")
    agg_anchor = {m: [] for m in methods}
    agg_stability = {m: {"adj_cc": [], "com_jitter_px": []} for m in methods}
    clip_reports: List[Dict] = []

    fig, axes = plt.subplots(len(manifest), 4, figsize=(18, 4.0 * len(manifest)))
    if len(manifest) == 1:
        axes = np.expand_dims(axes, 0)
    col_titles = [
        "Frame 60 + Human Point (3x3 Grid)",
        "Center Gaussian Baseline",
        "GazeAhead Heatmap",
        f"GazeAhead + RAFT Motion (w={args.motion_weight})",
    ]
    for ci, t in enumerate(col_titles):
        axes[0, ci].set_title(t, fontsize=11, fontweight="bold", pad=8)

    for ri, item in enumerate(manifest):
        span_id = item["task"]
        reused = item["reused_from"]
        slice_name = item["source_slice"]
        human_xy = tuple(human_by_task[reused]["saved_xy"])  # in 960x540

        video_path = tdir / item["file"]
        npz = np.load(tdir / f"temporal_heatmaps_{span_id}.npz")
        hmaps = np.asarray(npz["heatmaps"], dtype=np.float32)  # (16, 256, 512)
        hframes = [int(f) for f in npz["frames"]]

        cap = cv2.VideoCapture(str(video_path))
        prev_tilt = None
        h_out, w_out = 540, 960
        center_map = make_center_gaussian(h_out, w_out, sigma_frac=0.20)

        prev_maps = {m: None for m in methods}
        prev_coms = {m: None for m in methods}
        anchor_row = {}
        anchor_vis = None

        sim_att_mot = []
        cc_att_mot = []
        flags_seen: Dict[str, int] = {}

        for k, fidx in enumerate(hframes):
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, fidx - args.pair_step))
            r1, bgr1 = cap.read()
            if not r1:
                continue
            r2, bgr2 = False, None
            for _ in range(args.pair_step):
                r2, bgr2 = cap.read()
                if not r2:
                    break
            if not r2 or bgr2 is None:
                continue

            rgb_disp = cv2.cvtColor(cv2.resize(bgr2, (w_out, h_out)), cv2.COLOR_BGR2RGB)
            rgb1_f = cv2.cvtColor(cv2.resize(bgr1, (640, 480)), cv2.COLOR_BGR2RGB)
            rgb2_f = cv2.cvtColor(cv2.resize(bgr2, (640, 480)), cv2.COLOR_BGR2RGB)

            t1 = torch.from_numpy(rgb1_f).permute(2, 0, 1).unsqueeze(0)
            t2 = torch.from_numpy(rgb2_f).permute(2, 0, 1).unsqueeze(0)
            rt1, rt2 = tf(t1, t2)
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                flow_t = raft(rt1.to(device), rt2.to(device), num_flow_updates=8)[-1]
            flow = flow_t[0].permute(1, 2, 0).float().cpu().numpy()

            est = compute_ego_compensated_flow(
                flow, grid_step=16, ignore_bottom_frac=0.18, prev_tilt_px=prev_tilt
            )
            prev_tilt = est.tilt_px
            flags_seen[est.disturbance_flag] = flags_seen.get(est.disturbance_flag, 0) + 1
            conf = CONFIDENCE_BY_FLAG.get(est.disturbance_flag, 0.5)

            # Use homography residual during pure head turns (avoids epipolar degeneracy)
            if est.disturbance_flag == "head_turn" and est.inlier_ratio >= 0.50:
                mot_raw = np.hypot(est.residual_flow[..., 0], est.residual_flow[..., 1])
            else:
                mot_raw = est.epipolar_residual

            att_map = normalize_distribution(cv2.resize(hmaps[k], (w_out, h_out), interpolation=cv2.INTER_LINEAR))
            mot_map = smooth_motion_map(mot_raw, h_out, w_out, sigma_frac=0.08)
            fused_map = fuse_attention_with_motion(
                att_map, mot_map, motion_weight=args.motion_weight, confidence_multiplier=conf
            )

            cur_maps = {
                "center": center_map,
                "gazeahead": att_map,
                "gazeahead_plus_motion": fused_map,
            }
            sim_att_mot.append(similarity_sim(att_map, fused_map))
            cc_att_mot.append(pearson_cc(att_map, fused_map))

            for m in methods:
                com = center_of_mass(cur_maps[m])
                if prev_maps[m] is not None:
                    agg_stability[m]["adj_cc"].append(pearson_cc(prev_maps[m], cur_maps[m]))
                    agg_stability[m]["com_jitter_px"].append(float(np.hypot(com[0] - prev_coms[m][0], com[1] - prev_coms[m][1])))
                prev_maps[m] = cur_maps[m]
                prev_coms[m] = com

            if fidx == int(item["cvat_anchor_frame"]):
                for m in methods:
                    s = direction_summary(cur_maps[m], human_xy, rows=3, cols=3)
                    anchor_row[m] = s
                    agg_anchor[m].append(s)
                anchor_vis = (rgb_disp, cur_maps, est.disturbance_flag)

        cap.release()

        clip_reports.append(
            {
                "span": span_id,
                "reused_from": reused,
                "slice": slice_name,
                "human_xy": list(human_xy),
                "disturbance_flags": flags_seen,
                "anchor_metrics": anchor_row,
                "mean_sim_att_vs_fused": round(float(np.mean(sim_att_mot)), 4) if sim_att_mot else None,
                "mean_cc_att_vs_fused": round(float(np.mean(cc_att_mot)), 4) if cc_att_mot else None,
            }
        )

        # Render visual row for anchor frame 60
        rgb_disp, cur_maps, flag = anchor_vis
        ax0 = axes[ri, 0]
        ax0.imshow(rgb_disp)
        for gi in (1, 2):
            ax0.axvline(w_out * gi / 3, color="white", linestyle="--", alpha=0.5, linewidth=1)
            ax0.axhline(h_out * gi / 3, color="white", linestyle="--", alpha=0.5, linewidth=1)
        ax0.scatter([human_xy[0]], [human_xy[1]], s=110, c="#00ff88", marker="o", edgecolors="black", linewidths=1.5, label="human")
        ax0.set_ylabel(f"{span_id} ({slice_name.replace('_day_or_any','')})\n[{flag}]", fontsize=9.5, fontweight="bold")
        ax0.set_xticks([]); ax0.set_yticks([])

        for ci, m in enumerate(methods, start=1):
            ax = axes[ri, ci]
            ax.imshow(rgb_disp)
            hm = cur_maps[m]
            hm_norm = hm / max(float(hm.max()), 1e-8)
            ax.imshow(hm_norm, cmap="inferno", alpha=0.52, vmin=0.0, vmax=1.0)
            com = anchor_row[m]["com_xy"]
            ax.scatter([human_xy[0]], [human_xy[1]], s=80, c="#00ff88", marker="o", edgecolors="black", linewidths=1.2)
            ax.scatter([com[0]], [com[1]], s=90, c="#00d4ff", marker="x", linewidths=2.2)
            t1h = "HIT" if anchor_row[m]["top1_hit_3x3"] else "miss"
            t2h = "HIT" if anchor_row[m]["top2_hit_3x3"] else "miss"
            ax.set_xlabel(f"CoM err={anchor_row[m]['com_error_pct_diag']:.1f}% | top1={t1h} top2={t2h}", fontsize=8.5)
            ax.set_xticks([]); ax.set_yticks([])

    plt.tight_layout()
    fig_path = out_dir / "direction_comparison_grid.png"
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "n_clips": len(clip_reports),
        "motion_weight": args.motion_weight,
        "overall": {
            m: {
                "median_com_error_pct_diag": round(float(np.median([x["com_error_pct_diag"] for x in agg_anchor[m]])), 2),
                "top1_3x3_hits": f"{sum(x['top1_hit_3x3'] for x in agg_anchor[m])}/{len(agg_anchor[m])}",
                "top2_3x3_hits": f"{sum(x['top2_hit_3x3'] for x in agg_anchor[m])}/{len(agg_anchor[m])}",
                "mean_adj_cc": round(float(np.mean(agg_stability[m]["adj_cc"])), 4),
                "mean_com_jitter_px": round(float(np.mean(agg_stability[m]["com_jitter_px"])), 1),
            }
            for m in methods
        },
        "clips": clip_reports,
    }
    json_path = out_dir / "metrics.json"
    json_path.write_text(json.dumps(summary, indent=2))

    print("\n=== 3-WAY DIRECTION COMPARISON (3 temporal spans, 48 frames) ===")
    for m in methods:
        s = summary["overall"][m]
        print(
            f"  {m:22s} | CoM err={s['median_com_error_pct_diag']:5.2f}% diag "
            f"| top1={s['top1_3x3_hits']} | top2={s['top2_3x3_hits']} "
            f"| adj_CC={s['mean_adj_cc']:.3f} | jitter={s['mean_com_jitter_px']:.1f} px"
        )
    print(f"\nSaved metrics: {json_path}\nSaved grid:    {fig_path}")


if __name__ == "__main__":
    main()
