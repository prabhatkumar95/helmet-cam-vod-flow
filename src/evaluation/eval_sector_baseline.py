"""
Evaluate the 5x2 lane-free sector-hazard baseline + full end-to-end latency breakdown
on the 20 held-out leak-free `test` clips from `runs/full_mining/raft_refined_candidates.json`.

Metrics reported:
  1. High-hazard sector firing rate (`score >= 0.65`) comparing:
       - Raw RAFT-Small flow (no ego-motion comp)
       - 2-DoF median-subtracted residual
       - 8-DoF RANSAC homography residual
       - Hybrid 5x2 SectorHazardGrid (Epipolar + Homography on head turns + SOTIF gating)
  2. Weak-reference alignment against YOLOv8n VRU boxes (person, bicycle, motorcycle):
       - VRU-sector recall proxy & unclassified high-energy sector count
         (open-set Indian-road moving hazards missed by COCO)
  3. Per-stage latency (mean / p50 / p95 ms & FPS) on RTX 3090.
"""

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision.models.optical_flow as of_models
from tqdm import tqdm
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.features.ego_motion_comp import (
    compute_ego_compensated_flow,
    compute_hazard_sectors,
    make_ego_mask,
)
from src.features.mine_full_corpus import analyze_pyrlk_pair, resolve_raw_video_path
from src.features.sector_hazard import boxes_to_sector_mask, build_sector_hazard_grid

VRU_CLASSES = [0, 1, 3]  # person, bicycle, motorcycle


def lat_stats(samples: List[float]) -> Dict:
    arr = np.asarray(samples, dtype=np.float64)
    if len(arr) == 0:
        return {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "fps": 0.0}
    mean_ms = float(arr.mean())
    return {
        "mean_ms": round(mean_ms, 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "fps": round(1000.0 / max(mean_ms, 1e-6), 1),
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate 5x2 sector-hazard baseline on held-out test clips.")
    parser.add_argument("--candidates", type=str, default=str(REPO_ROOT / "runs/full_mining/raft_refined_candidates.json"))
    parser.add_argument("--out-dir", type=str, default=str(REPO_ROOT / "runs/sector_baseline"))
    parser.add_argument("--pairs-per-clip", type=int, default=15)
    parser.add_argument("--pair-step", type=int, default=2)
    parser.add_argument("--bottom-mask-frac", type=float, default=0.18)
    parser.add_argument("--high-thresh", type=float, default=0.65)
    parser.add_argument("--yolo-conf", type=float, default=0.35)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rc = json.loads(Path(args.candidates).read_text())
    test_clips = []
    for sl, items in rc.items():
        for item in items:
            if item["split"] == "test":
                row = dict(item)
                row["slice"] = sl
                test_clips.append(row)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluating {len(test_clips)} held-out test clips on {device} (FP16)...")

    weights = of_models.Raft_Small_Weights.DEFAULT
    raft = of_models.raft_small(weights=weights, progress=False).to(device).eval()
    tf = weights.transforms()
    yolo_path = REPO_ROOT / "data" / "yolov8n.pt"
    yolo = YOLO(str(yolo_path))
    ego_mask = make_ego_mask(480, 640, bottom_frac=args.bottom_mask_frac)

    # Warmup
    dummy = torch.zeros(1, 3, 480, 640, device=device)
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
        raft(dummy, dummy, num_flow_updates=8)

    timings: Dict[str, List[float]] = defaultdict(list)
    fire_counts = defaultdict(lambda: {"raw": 0, "median": 0, "homography": 0, "hybrid": 0, "hybrid_eff": 0, "sectors": 0})
    tag_counts: Dict[str, int] = defaultdict(int)
    flag_counts: Dict[str, int] = defaultdict(int)

    vru_total_sectors = 0
    vru_hit_raw = vru_hit_med = vru_hit_hom = vru_hit_hyb = 0
    non_vru_sectors = 0
    non_vru_fire_raw = non_vru_fire_med = non_vru_fire_hom = non_vru_fire_hyb = 0
    total_frames = 0

    for item in tqdm(test_clips, desc="Test clips"):
        vpath = resolve_raw_video_path(item["video_path"])
        if not vpath.exists():
            continue
        cap = cv2.VideoCapture(str(vpath))
        total_raw = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        peak = int(item.get("raft_peak_frame", total_raw // 2))
        span = args.pairs_per_clip * args.pair_step
        start = max(5, min(peak - span // 2, total_raw - span - args.pair_step - 5))

        cap.set(cv2.CAP_PROP_POS_FRAMES, int(start))
        ok, prev_bgr = cap.read()
        if not ok:
            cap.release()
            continue

        prev_tilt = None
        sl = item["slice"]

        for _ in range(args.pairs_per_clip):
            t_dec0 = time.perf_counter()
            ok2, next_bgr = False, None
            for _ in range(args.pair_step):
                ok2, next_bgr = cap.read()
                if not ok2:
                    break
            if not ok2 or next_bgr is None:
                break
            b1 = cv2.resize(prev_bgr, (640, 480))
            b2 = cv2.resize(next_bgr, (640, 480))
            g1 = cv2.cvtColor(b1, cv2.COLOR_BGR2GRAY)
            g2 = cv2.cvtColor(b2, cv2.COLOR_BGR2GRAY)
            rgb1 = cv2.cvtColor(b1, cv2.COLOR_BGR2RGB)
            rgb2 = cv2.cvtColor(b2, cv2.COLOR_BGR2RGB)
            timings["decode_resize"].append((time.perf_counter() - t_dec0) * 1000.0)

            # Stage 1: CPU Sparse PyrLK
            t0 = time.perf_counter()
            analyze_pyrlk_pair(g1, g2, ego_mask)
            timings["pyrlk_cpu"].append((time.perf_counter() - t0) * 1000.0)

            # Stage 2: GPU RAFT-Small (FP16)
            t1 = torch.from_numpy(rgb1).permute(2, 0, 1).unsqueeze(0)
            t2 = torch.from_numpy(rgb2).permute(2, 0, 1).unsqueeze(0)
            rt1, rt2 = tf(t1, t2)
            t0 = time.perf_counter()
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                flow_t = raft(rt1.to(device), rt2.to(device), num_flow_updates=8)[-1]
            if device.type == "cuda":
                torch.cuda.synchronize()
            timings["raft_small_gpu"].append((time.perf_counter() - t0) * 1000.0)
            flow = flow_t[0].permute(1, 2, 0).float().cpu().numpy()

            # Stage 3: RANSAC H + F + Sampson + Sector grid
            t0 = time.perf_counter()
            est = compute_ego_compensated_flow(
                flow, grid_step=16, ignore_bottom_frac=args.bottom_mask_frac, prev_tilt_px=prev_tilt
            )
            prev_tilt = est.tilt_px
            grid = build_sector_hazard_grid(est, y_end_frac=(1.0 - args.bottom_mask_frac))
            timings["ego_comp_and_sectors"].append((time.perf_counter() - t0) * 1000.0)

            timings["total_e2e"].append(
                timings["decode_resize"][-1]
                + timings["pyrlk_cpu"][-1]
                + timings["raft_small_gpu"][-1]
                + timings["ego_comp_and_sectors"][-1]
            )

            raw_s, _ = compute_hazard_sectors(flow, y_end_frac=(1.0 - args.bottom_mask_frac), mag_scale=12.0)
            med_s, _ = compute_hazard_sectors(est.median_residual_flow, y_end_frac=(1.0 - args.bottom_mask_frac), mag_scale=12.0)
            hom_s, _ = compute_hazard_sectors(est.residual_flow, y_end_frac=(1.0 - args.bottom_mask_frac), mag_scale=12.0)

            th = args.high_thresh
            raw_b = raw_s >= th
            med_b = med_s >= th
            hom_b = hom_s >= th
            hyb_b = grid.scores >= th
            eff_b = grid.effective_scores >= th

            for bucket in ("overall", sl):
                fc = fire_counts[bucket]
                fc["raw"] += int(raw_b.sum())
                fc["median"] += int(med_b.sum())
                fc["homography"] += int(hom_b.sum())
                fc["hybrid"] += int(hyb_b.sum())
                fc["hybrid_eff"] += int(eff_b.sum())
                fc["sectors"] += int(hyb_b.size)

            flag_counts[est.disturbance_flag] += 1
            for row_t in grid.motion_tags:
                for tag in row_t:
                    tag_counts[tag] += 1

            # Weak-reference YOLOv8n VRU boxes
            res = yolo.predict(b1, classes=VRU_CLASSES, conf=args.yolo_conf, imgsz=640, half=(device.type == "cuda"), verbose=False)[0]
            boxes = res.boxes.xyxy.cpu().numpy() if (res.boxes is not None and len(res.boxes) > 0) else np.empty((0, 4))
            vru_occ = boxes_to_sector_mask(boxes, img_h=480, img_w=640, y_end_frac=(1.0 - args.bottom_mask_frac))

            vru_total_sectors += int(vru_occ.sum())
            vru_hit_raw += int((raw_b & vru_occ).sum())
            vru_hit_med += int((med_b & vru_occ).sum())
            vru_hit_hom += int((hom_b & vru_occ).sum())
            vru_hit_hyb += int((hyb_b & vru_occ).sum())

            non_vru = ~vru_occ
            non_vru_sectors += int(non_vru.sum())
            non_vru_fire_raw += int((raw_b & non_vru).sum())
            non_vru_fire_med += int((med_b & non_vru).sum())
            non_vru_fire_hom += int((hom_b & non_vru).sum())
            non_vru_fire_hyb += int((hyb_b & non_vru).sum())

            total_frames += 1
            prev_bgr = next_bgr

        cap.release()

    def rate(a, b):
        return round(100.0 * a / max(b, 1), 1)

    fire_rates = {
        k: {m: rate(v[m], v["sectors"]) for m in ("raw", "median", "homography", "hybrid", "hybrid_eff")}
        | {"n_sectors": v["sectors"]}
        for k, v in fire_counts.items()
    }

    report = {
        "n_test_clips": len(test_clips),
        "n_frames": total_frames,
        "high_hazard_thresh": args.high_thresh,
        "sector_fire_rate_pct": fire_rates,
        "weak_vru_reference": {
            "vru_sectors": vru_total_sectors,
            "non_vru_sectors": non_vru_sectors,
            "vru_recall_pct": {
                "raw": rate(vru_hit_raw, vru_total_sectors),
                "median": rate(vru_hit_med, vru_total_sectors),
                "homography": rate(vru_hit_hom, vru_total_sectors),
                "hybrid": rate(vru_hit_hyb, vru_total_sectors),
            },
            "non_vru_alert_rate_pct": {
                "raw": rate(non_vru_fire_raw, non_vru_sectors),
                "median": rate(non_vru_fire_med, non_vru_sectors),
                "homography": rate(non_vru_fire_hom, non_vru_sectors),
                "hybrid": rate(non_vru_fire_hyb, non_vru_sectors),
            },
        },
        "disturbance_flags": dict(sorted(flag_counts.items())),
        "motion_tags": dict(sorted(tag_counts.items())),
        "latency": {k: lat_stats(v) for k, v in timings.items()},
    }

    json_p = out_dir / "report.json"
    json_p.write_text(json.dumps(report, indent=2))

    # Crisp 2-panel portfolio chart
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

    # Panel 1: Sector alert rate by stress slice (Raw vs 2-DoF vs 8-DoF vs Hybrid SOTIF)
    slices = [s for s in ("overall", "steady_day", "head_turn_day_or_any", "shake_or_bump", "night_glare_traffic", "dense_mixed_traffic") if s in fire_rates]
    x = np.arange(len(slices))
    bw = 0.2
    methods = [("raw", "Raw Flow", "#d9534f"), ("median", "2-DoF Median", "#f0ad4e"), ("homography", "8-DoF Homography", "#5bc0de"), ("hybrid_eff", "Hybrid + SOTIF", "#2ca02c")]
    for mi, (key, label, col) in enumerate(methods):
        vals = [fire_rates[s][key] for s in slices]
        axes[0].bar(x + (mi - 1.5) * bw, vals, width=bw, label=label, color=col)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([s.replace("_day_or_any", "").replace("_traffic", "").replace("_", "\n") for s in slices], fontsize=8.5)
    axes[0].set_ylabel("High-hazard sector alert rate (%)")
    axes[0].set_title("Alert Rate Suppression (score >= 0.65, 20 Test Clips)")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    # Panel 2: End-to-end latency breakdown (mean vs p95)
    stages = ["decode_resize", "pyrlk_cpu", "raft_small_gpu", "ego_comp_and_sectors", "total_e2e"]
    stage_labels = ["Decode\n+Resize", "PyrLK\n(CPU)", "RAFT-Small\n(GPU FP16)", "RANSAC H+F\n+Sectors", "Total\nEnd-to-End"]
    means = [report["latency"][s]["mean_ms"] for s in stages]
    p95s = [report["latency"][s]["p95_ms"] for s in stages]
    xs = np.arange(len(stages))
    axes[1].bar(xs - 0.18, means, width=0.35, label="Mean (ms)", color="#1f77b4")
    axes[1].bar(xs + 0.18, p95s, width=0.35, label="p95 (ms)", color="#ff7f0e")
    for xi, m in zip(xs, means):
        axes[1].text(xi - 0.18, m + 1.0, f"{m:.1f}", ha="center", va="bottom", fontsize=7.5)
    axes[1].set_xticks(xs)
    axes[1].set_xticklabels(stage_labels, fontsize=8.5)
    axes[1].set_ylabel("Latency (ms / pair)")
    e2e_fps = report["latency"]["total_e2e"]["fps"]
    axes[1].set_title(f"End-to-End Latency Breakdown ({e2e_fps:.1f} FPS mean)")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    fig_p = out_dir / "latency_and_suppression.png"
    plt.savefig(fig_p, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"\n=== SECTOR HAZARD BASELINE ({total_frames} held-out test frames) ===")
    for s in slices:
        fr = fire_rates[s]
        print(f"  {s:22s} | raw={fr['raw']:5.1f}%  med={fr['median']:5.1f}%  hom={fr['homography']:5.1f}%  hyb={fr['hybrid']:5.1f}%  hyb_sotif={fr['hybrid_eff']:5.1f}%")
    print(f"\nWeak VRU reference (COCO person/bike/moto): {vru_total_sectors} VRU sectors, {non_vru_sectors} non-VRU sectors")
    print("  VRU recall:       ", report["weak_vru_reference"]["vru_recall_pct"])
    print("  Non-VRU alert:    ", report["weak_vru_reference"]["non_vru_alert_rate_pct"])
    print("  Disturbance flags:", report["disturbance_flags"])
    print("  Motion tags:      ", report["motion_tags"])
    print("\nLatency (ms / pair):")
    for st in stages:
        l = report["latency"][st]
        print(f"  {st:22s}: mean={l['mean_ms']:5.2f} ms | p50={l['p50_ms']:5.2f} | p95={l['p95_ms']:5.2f} | {l['fps']:5.1f} FPS")
    print(f"\nSaved report: {json_p}\nSaved chart:  {fig_p}")


if __name__ == "__main__":
    main()
