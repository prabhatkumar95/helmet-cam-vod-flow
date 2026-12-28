"""
Re-score the 5x2 lane-free sector-hazard baseline against the fused SOTA teacher
(`yolo11x` + `yolov8x-worldv2` non-COCO Indian-road actors) across the 300 held-out
`test` frames, sweeping thresholds [0..1] for ROC-AUC and PR curves.

Also renders a 20-clip visual verification contact sheet (1 peak frame per test clip)
with fused boxes + 5x2 sector IDs (`M0..M4` mid, `N0..N4` near) so the user can
quickly fill in `runs/gold_preannotations/verify_sheet.csv`.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision.models.optical_flow as of_models
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, roc_curve
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.features.ego_motion_comp import compute_ego_compensated_flow, compute_hazard_sectors
from src.features.fuse_silver_labels import NON_COCO_CANONICAL, VRU_CANONICAL
from src.features.mine_full_corpus import resolve_raw_video_path
from src.features.sector_hazard import boxes_to_sector_mask, build_sector_hazard_grid


def best_f1_threshold(y_true: np.ndarray, y_score: np.ndarray) -> Dict:
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.05, 0.95, 37):
        f1 = float(f1_score(y_true, (y_score >= t).astype(np.int64), zero_division=0))
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return {"best_threshold": round(best_t, 3), "best_f1": round(best_f1, 4)}


def main():
    parser = argparse.ArgumentParser(description="Re-score 5x2 sector baseline against fused SOTA teacher.")
    parser.add_argument("--fused", type=str, default=str(REPO_ROOT / "runs/gold_preannotations/fused_silver_test.json"))
    parser.add_argument("--candidates", type=str, default=str(REPO_ROOT / "runs/full_mining/raft_refined_candidates.json"))
    parser.add_argument("--out-dir", type=str, default=str(REPO_ROOT / "runs/gold_preannotations"))
    parser.add_argument("--pair-step", type=int, default=2)
    parser.add_argument("--bottom-mask-frac", type=float, default=0.18)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fused = json.loads(Path(args.fused).read_text())
    records_by_clip: Dict[str, List[Dict]] = {}
    for rec in fused["records"]:
        records_by_clip.setdefault(rec["video_name"], []).append(rec)

    rc = json.loads(Path(args.candidates).read_text())
    vpath_by_name = {
        item["video_name"]: resolve_raw_video_path(item["video_path"])
        for items in rc.values()
        for item in items
        if item["split"] == "test"
    }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading RAFT-Small on {device} (FP16) for {len(records_by_clip)} test clips...")
    weights = of_models.Raft_Small_Weights.DEFAULT
    raft = of_models.raft_small(weights=weights, progress=False).to(device).eval()
    tf = weights.transforms()

    y_vru = []
    y_all = []
    scores = {m: [] for m in ("raw", "median", "homography", "hybrid", "hybrid_eff")}
    contact_tiles = []

    for vname, recs in tqdm(sorted(records_by_clip.items()), desc="Re-scoring"):
        vpath = vpath_by_name.get(vname)
        if vpath is None or not vpath.exists():
            continue
        recs = sorted(recs, key=lambda r: r["frame_idx"])
        cap = cv2.VideoCapture(str(vpath))
        prev_tilt = None

        # Pick peak non-COCO / VRU frame for the human verification contact sheet
        peak_rec = max(recs, key=lambda r: 3 * r["num_non_coco"] + r["num_vru"])

        for rec in recs:
            idx = int(rec["frame_idx"])
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            r1, f1 = cap.read()
            if not r1:
                continue
            r2, f2 = False, None
            for _ in range(args.pair_step):
                r2, f2 = cap.read()
                if not r2:
                    break
            if not r2 or f2 is None:
                continue

            b1 = cv2.resize(f1, (640, 480))
            b2 = cv2.resize(f2, (640, 480))
            rgb1 = cv2.cvtColor(b1, cv2.COLOR_BGR2RGB)
            rgb2 = cv2.cvtColor(b2, cv2.COLOR_BGR2RGB)

            t1 = torch.from_numpy(rgb1).permute(2, 0, 1).unsqueeze(0)
            t2 = torch.from_numpy(rgb2).permute(2, 0, 1).unsqueeze(0)
            rt1, rt2 = tf(t1, t2)
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                flow_t = raft(rt1.to(device), rt2.to(device), num_flow_updates=8)[-1]
            flow = flow_t[0].permute(1, 2, 0).float().cpu().numpy()

            est = compute_ego_compensated_flow(
                flow, grid_step=16, ignore_bottom_frac=args.bottom_mask_frac, prev_tilt_px=prev_tilt
            )
            prev_tilt = est.tilt_px
            grid = build_sector_hazard_grid(est, y_end_frac=(1.0 - args.bottom_mask_frac))

            raw_s, _ = compute_hazard_sectors(flow, y_end_frac=(1.0 - args.bottom_mask_frac), mag_scale=12.0)
            med_s, _ = compute_hazard_sectors(est.median_residual_flow, y_end_frac=(1.0 - args.bottom_mask_frac), mag_scale=12.0)
            hom_s, _ = compute_hazard_sectors(est.residual_flow, y_end_frac=(1.0 - args.bottom_mask_frac), mag_scale=12.0)

            dets = rec["detections"]
            vru_boxes = np.array([d["xyxy"] for d in dets if d["class"] in VRU_CANONICAL], dtype=np.float32) if dets else np.empty((0, 4))
            all_boxes = np.array([d["xyxy"] for d in dets], dtype=np.float32) if dets else np.empty((0, 4))

            vru_occ = boxes_to_sector_mask(vru_boxes, 480, 640, y_end_frac=(1.0 - args.bottom_mask_frac))
            all_occ = boxes_to_sector_mask(all_boxes, 480, 640, y_end_frac=(1.0 - args.bottom_mask_frac))

            y_vru.append(vru_occ.ravel())
            y_all.append(all_occ.ravel())
            scores["raw"].append(raw_s.ravel())
            scores["median"].append(med_s.ravel())
            scores["homography"].append(hom_s.ravel())
            scores["hybrid"].append(grid.scores.ravel())
            scores["hybrid_eff"].append(grid.effective_scores.ravel())

            if rec["frame_idx"] == peak_rec["frame_idx"]:
                tile = b1.copy()
                # Draw bottom ego mask
                my = int(480 * (1.0 - args.bottom_mask_frac))
                ov = tile.copy()
                cv2.rectangle(ov, (0, my), (640, 480), (0, 0, 0), -1)
                cv2.addWeighted(ov, 0.5, tile, 0.5, 0, tile)
                # Draw 5x2 sectors labeled M0..M4, N0..N4
                y0, y1 = int(480 * 0.25), my
                rh = y1 - y0
                for di, dp in enumerate(("M", "N")):
                    ry0 = y0 + int(di * rh / 2)
                    ry1 = y0 + int((di + 1) * rh / 2)
                    for ai in range(5):
                        rx0, rx1 = int(ai * 640 / 5), int((ai + 1) * 640 / 5)
                        sc = float(grid.scores[di, ai])
                        col = (48, 59, 255) if sc >= 0.45 else ((0, 204, 255) if sc >= 0.25 else (180, 180, 180))
                        cv2.rectangle(tile, (rx0, ry0), (rx1, ry1), col, 1)
                        cv2.putText(tile, f"{dp}{ai}:{sc:.2f}", (rx0 + 4, ry0 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
                # Draw fused boxes
                for d in dets:
                    x1, yt, x2, yb = [int(v) for v in d["xyxy"]]
                    col = (129, 59, 255) if d["class"] in NON_COCO_CANONICAL else ((136, 255, 0) if d["class"] in VRU_CANONICAL else (255, 166, 77))
                    cv2.rectangle(tile, (x1, yt), (x2, yb), col, 1)
                cv2.rectangle(tile, (0, 0), (640, 24), (20, 20, 24), -1)
                cv2.putText(
                    tile,
                    f"{rec['slice'].replace('_day_or_any','')} | {vname[:18]} f={idx} | nc={rec['num_non_coco']} [{est.disturbance_flag}]",
                    (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA,
                )
                contact_tiles.append(cv2.resize(tile, (480, 360)))

        cap.release()

    y_vru_arr = np.concatenate(y_vru).astype(np.int64)
    y_all_arr = np.concatenate(y_all).astype(np.int64)
    score_arrs = {k: np.concatenate(v).astype(np.float64) for k, v in scores.items()}

    report = {
        "n_sectors": int(len(y_vru_arr)),
        "vru_sector_pos_rate": round(float(y_vru_arr.mean()), 4),
        "all_actor_sector_pos_rate": round(float(y_all_arr.mean()), 4),
        "vs_fused_vru": {},
        "vs_fused_all_actors": {},
    }

    for target_name, y_t in (("vs_fused_vru", y_vru_arr), ("vs_fused_all_actors", y_all_arr)):
        for m, s in score_arrs.items():
            auc = float(roc_auc_score(y_t, s))
            ap = float(average_precision_score(y_t, s))
            bf = best_f1_threshold(y_t, s)
            report[target_name][m] = {
                "roc_auc": round(auc, 4),
                "avg_precision": round(ap, 4),
                **bf,
            }

    json_p = out_dir / "sota_rescore_report.json"
    json_p.write_text(json.dumps(report, indent=2))

    # Plot ROC curves (left: VRU sectors, right: All-actor sectors incl. cars/buses/autos)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    colors = {"raw": "#d9534f", "median": "#f0ad4e", "homography": "#5bc0de", "hybrid": "#2ca02c", "hybrid_eff": "#1f77b4"}
    for ax, (tname, title, y_t) in zip(
        axes,
        [
            ("vs_fused_vru", f"vs. Fused SOTA VRU+Auto (pos={y_vru_arr.mean()*100:.1f}%)", y_vru_arr),
            ("vs_fused_all_actors", f"vs. Fused All Road Users (pos={y_all_arr.mean()*100:.1f}%)", y_all_arr),
        ],
    ):
        for m, s in score_arrs.items():
            fpr, tpr, _ = roc_curve(y_t, s)
            auc = report[tname][m]["roc_auc"]
            ax.plot(fpr, tpr, label=f"{m} (AUC={auc:.3f})", color=colors[m], linewidth=1.8)
        ax.plot([0, 1], [0, 1], "k--", alpha=0.35, linewidth=1)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.legend(fontsize=8.5, loc="lower right")
        ax.grid(alpha=0.3)

    plt.tight_layout()
    roc_p = out_dir / "sota_roc_curves.png"
    plt.savefig(roc_p, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Render 20-clip (5x4) contact sheet for fast human verification
    if contact_tiles:
        cols = 4
        rows = (len(contact_tiles) + cols - 1) // cols
        blank = np.zeros_like(contact_tiles[0])
        grid_rows = []
        for r in range(rows):
            row_imgs = contact_tiles[r * cols : (r + 1) * cols]
            while len(row_imgs) < cols:
                row_imgs.append(blank)
            grid_rows.append(np.hstack(row_imgs))
        cs_p = out_dir / "verify_contact_sheet.png"
        cv2.imwrite(str(cs_p), np.vstack(grid_rows))
        print(f"Saved 20-clip verification contact sheet -> {cs_p}")

    print(f"\n=== SOTA TEACHER RE-SCORE ({len(y_vru_arr)} sectors, 300 test frames) ===")
    for tname in ("vs_fused_vru", "vs_fused_all_actors"):
        print(f"\n[{tname}]")
        for m, st in report[tname].items():
            print(f"  {m:12s} | AUC={st['roc_auc']:.4f} | AP={st['avg_precision']:.4f} | best_F1={st['best_f1']:.4f} @ t={st['best_threshold']:.3f}")
    print(f"\nSaved report: {json_p}\nSaved ROC:    {roc_p}")


if __name__ == "__main__":
    main()
