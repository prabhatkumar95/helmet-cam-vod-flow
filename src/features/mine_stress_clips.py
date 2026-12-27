"""
Mine candidate Indian-road stress-test clips across the cached subset using
multi-axis ego-motion telemetry (homography + epipolar Sampson residual),
YOLOv8n VRU stats, and recording-hour lighting metadata.

Outputs (under `runs/stress_mining/`, gitignored):
  - `subset100_telemetry.csv`: per-clip summary metrics
  - `candidates.json`: top candidate clips for each of the 4 stress slices
"""

import argparse
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.features.ego_motion_comp import compute_ego_compensated_flow

HOUR_RE = re.compile(r"H_VIDEO_\d{8}(\d{2})\d{4}_")


def parse_hour(path_str: str) -> Optional[int]:
    m = HOUR_RE.search(str(path_str))
    return int(m.group(1)) if m else None


def light_bucket(hour: Optional[int], avg_brightness: float) -> str:
    if hour is not None:
        if hour >= 19 or hour <= 5:
            return "night"
        if hour in (6, 18):
            return "twilight"
        return "day"
    return "night" if avg_brightness < 70.0 else "day"


def _analyze_clip(args: Tuple[Dict, str, int]) -> Optional[Dict]:
    row, cache_root_str, stride = args
    cv2.setNumThreads(1)

    p = Path(row["video_path"])
    vname = f"{p.parent.name}_{p.stem}"
    vdir = Path(cache_root_str) / vname
    meta_p = vdir / "metadata.json"
    if not meta_p.exists():
        return None

    meta = json.loads(meta_p.read_text())
    num_frames = int(meta.get("extracted_frames", 0))
    if num_frames < 60:
        return None

    indices = list(range(0, num_frames - 1, stride))
    pans, tilts, rolls = [], [], []
    raw_mags, hom_mags, epi_errs = [], [], []
    h_inls, f_inls = [], []
    flag_counts: Dict[str, int] = {}
    best_disturb_score = -1.0
    best_disturb_idx = indices[0]

    for idx in indices:
        fp = vdir / "flow" / f"flow_{idx:04d}.npz"
        if not fp.exists():
            continue
        flow = np.load(fp)["flow"].astype(np.float32)
        est = compute_ego_compensated_flow(flow, grid_step=20, ignore_bottom_frac=0.18)
        pans.append(abs(est.pan_px))
        tilts.append(abs(est.tilt_px))
        rolls.append(abs(est.roll_deg))
        raw_mags.append(est.raw_median_mag)
        hom_mags.append(est.homography_res_median_mag)
        epi_errs.append(est.epipolar_median_err)
        h_inls.append(est.inlier_ratio)
        f_inls.append(est.epipolar_inlier_ratio)
        flag_counts[est.disturbance_flag] = flag_counts.get(est.disturbance_flag, 0) + 1

        d_score = abs(est.pan_px) + 1.5 * abs(est.tilt_px) + 4.0 * abs(est.roll_deg)
        if d_score > best_disturb_score:
            best_disturb_score = d_score
            best_disturb_idx = idx

    if not raw_mags:
        return None

    n = len(raw_mags)
    labels_p = vdir / "labels_yolov8n.json"
    vru_rate = 0.0
    avg_vru = 0.0
    if labels_p.exists():
        ldata = json.loads(labels_p.read_text())
        nf = int(ldata.get("num_frames", 0))
        if nf > 0:
            vru_rate = float(ldata.get("num_positive_frames", 0)) / nf
            avg_vru = float(
                np.mean([f.get("num_vru", 0) for f in ldata.get("frames", {}).values()])
            )

    hour = parse_hour(row["video_path"])
    avg_br = float(row["avg_brightness"])

    return {
        "video_name": vname,
        "ride_date": p.parent.name,
        "hour": hour if hour is not None else -1,
        "light_cond": light_bucket(hour, avg_br),
        "avg_brightness": round(avg_br, 2),
        "avg_movement": round(float(row["avg_movement"]), 2),
        "avg_traffic": round(float(row["avg_traffic"]), 2),
        "extracted_frames": num_frames,
        "sampled_pairs": n,
        "vru_frame_rate": round(vru_rate, 3),
        "avg_vru_count": round(avg_vru, 2),
        "pan_p90": round(float(np.percentile(pans, 90)), 2),
        "tilt_p90": round(float(np.percentile(tilts, 90)), 2),
        "roll_p90": round(float(np.percentile(rolls, 90)), 2),
        "raw_mag_mean": round(float(np.mean(raw_mags)), 2),
        "hom_res_mean": round(float(np.mean(hom_mags)), 2),
        "epi_err_mean": round(float(np.mean(epi_errs)), 2),
        "hom_inlier_mean": round(float(np.mean(h_inls)), 3),
        "epi_inlier_mean": round(float(np.mean(f_inls)), 3),
        "steady_frac": round(flag_counts.get("steady", 0) / n, 3),
        "head_turn_frac": round(flag_counts.get("head_turn", 0) / n, 3),
        "shake_bump_frac": round(flag_counts.get("severe_shake_or_bump", 0) / n, 3),
        "high_parallax_frac": round(flag_counts.get("high_parallax", 0) / n, 3),
        "unreliable_frac": round(flag_counts.get("unreliable_fit", 0) / n, 3),
        "peak_disturb_frame": int(best_disturb_idx),
    }


def select_candidates(df: pd.DataFrame, top_k: int = 5) -> Dict[str, List[Dict]]:
    # Exclude nearly static/parked clips for active riding slices
    active = df[df["avg_movement"] >= 1.5].copy()

    # 1. steady_day: high steady_frac, daytime, active riding with VRUs visible
    steady = active[
        (active["light_cond"] == "day") & (active["vru_frame_rate"] >= 0.4) & (active["steady_frac"] >= 0.7)
    ].sort_values(["steady_frac", "hom_inlier_mean", "avg_traffic"], ascending=[False, False, False])

    # 2. head_turn_or_shake: highest multi-axis camera disturbance rate & amplitude
    disturb = active.copy()
    disturb["disturb_rank"] = (
        disturb["head_turn_frac"] + disturb["shake_bump_frac"] + 0.02 * (disturb["pan_p90"] + disturb["tilt_p90"])
    )
    disturb = disturb.sort_values("disturb_rank", ascending=False)

    # 3. night_glare: true night or dark twilight with active motion & traffic
    night = active[
        (active["light_cond"] == "night") | ((active["light_cond"] == "twilight") & (active["avg_brightness"] < 75.0))
    ].sort_values(["avg_traffic", "vru_frame_rate", "avg_movement"], ascending=[False, False, False])

    # 4. dense_mixed_traffic: highest combined traffic + VRU density in active scenes
    dense = active.copy()
    dense["density_rank"] = dense["avg_traffic"] + 2.0 * dense["avg_vru_count"]
    dense = dense.sort_values("density_rank", ascending=False)

    used = set()

    def take_unique(sub: pd.DataFrame) -> List[Dict]:
        picks = []
        for _, r in sub.iterrows():
            vn = r["video_name"]
            if vn in used and len(sub) > top_k:
                continue
            picks.append(r.to_dict())
            used.add(vn)
            if len(picks) >= top_k:
                break
        return picks

    return {
        "steady_day": take_unique(steady),
        "head_turn_or_shake": take_unique(disturb),
        "night_glare": take_unique(night),
        "dense_mixed_traffic": take_unique(dense),
    }


def main():
    parser = argparse.ArgumentParser(description="Mine stress-test clip candidates from cached subset.")
    parser.add_argument("--subset", type=str, default="100")
    parser.add_argument("--stride", type=int, default=15, help="Frame-pair stride (15 => 1 Hz at 15 FPS).")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    stats_csv = REPO_ROOT / "data" / "dataset_splits" / args.subset / "full_subset_stats.csv"
    cache_root = REPO_ROOT / "data" / "cache" / args.subset
    out_dir = REPO_ROOT / "runs" / "stress_mining"
    out_dir.mkdir(parents=True, exist_ok=True)

    df_in = pd.read_csv(stats_csv)
    rows = df_in.to_dict("records")
    tasks = [(r, str(cache_root), args.stride) for r in rows]

    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_analyze_clip, t) for t in tasks]
        for fut in tqdm(as_completed(futs), total=len(futs), desc=f"Mining subset {args.subset}"):
            res = fut.result()
            if res is not None:
                results.append(res)

    df_out = pd.DataFrame(results).sort_values("video_name").reset_index(drop=True)
    csv_path = out_dir / f"subset{args.subset}_telemetry.csv"
    df_out.to_csv(csv_path, index=False)

    candidates = select_candidates(df_out, top_k=args.top_k)
    json_path = out_dir / f"subset{args.subset}_candidates.json"
    json_path.write_text(json.dumps(candidates, indent=2))

    print(f"\nMined {len(df_out)} valid clips -> {csv_path}")
    print(f"Light distribution: {df_out['light_cond'].value_counts().to_dict()}")
    print("\nTop candidate per stress slice:")
    for slice_name, items in candidates.items():
        if items:
            t = items[0]
            print(
                f"  [{slice_name:20s}] {t['video_name'][:26]} | h={t['hour']:02d} ({t['light_cond']}) "
                f"br={t['avg_brightness']:5.1f} traf={t['avg_traffic']:.2f} vru={t['avg_vru_count']:.2f} "
                f"pan90={t['pan_p90']:.1f} tilt90={t['tilt_p90']:.1f} roll90={t['roll_p90']:.1f} "
                f"turn={t['head_turn_frac']:.2f} shake={t['shake_bump_frac']:.2f}"
            )
    print(f"Saved candidates -> {json_path}")


if __name__ == "__main__":
    main()
