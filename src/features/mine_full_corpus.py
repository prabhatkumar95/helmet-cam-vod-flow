"""
Resumable, disk-free two-stage stress-clip miner over the full 4,270-clip (70h)
leak-free ride-date-grouped dataset directly from raw `.mp4` videos.

Stage 1 (CPU, parallel, resumable):
  On-the-fly Sparse PyrLK (Shi-Tomasi + Lucas-Kanade) + RANSAC Homography &
  Fundamental-Matrix consensus across evenly spaced pairs in every clip.
  Saves `runs/full_mining/pyrlk_telemetry.csv` progressively every N clips.

Stage 2 (GPU, targeted):
  Selects top active on-road candidate clips per stress slice (enforcing traffic
  and movement floors to avoid parked/walk-out clips) and runs on-the-fly
  GPU RAFT-Small around each clip's peak frame to score dense residual hazard
  sectors, warp MAE, and camera disturbance flags.
  Saves `runs/full_mining/raft_refined_candidates.{json,csv}`.
"""

import argparse
import json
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

from src.features.ego_motion_comp import (
    classify_disturbance,
    compute_ego_compensated_flow,
    compute_hazard_sectors,
    make_ego_mask,
)
from src.utils.io import resolve_video_path


def resolve_raw_video_path(raw_path: str) -> Path:
    """Resolve a raw manifest video path (delegates to `src.utils.io.resolve_video_path`)."""
    return resolve_video_path(raw_path)


def load_grouped_manifest(grouped_dir: Path) -> pd.DataFrame:
    """Load train/val/test grouped CSVs with an explicit `split` column."""
    frames = []
    for split in ("train", "val", "test"):
        csv_p = grouped_dir / f"{split}.csv"
        if not csv_p.exists():
            raise FileNotFoundError(f"Grouped split CSV not found: {csv_p}")
        part = pd.read_csv(csv_p)
        part["split"] = split
        frames.append(part)
    df = pd.concat(frames, ignore_index=True)
    df["video_name"] = df["video_path"].apply(lambda s: f"{Path(s).parent.name}_{Path(s).stem}")
    return df


def analyze_pyrlk_pair(
    gray1: np.ndarray,
    gray2: np.ndarray,
    ego_mask: np.ndarray,
    max_corners: int = 300,
    return_H: bool = False,
    prev_tilt_px: Optional[float] = None,
) -> Optional[Dict]:
    """
    Run Sparse PyrLK + RANSAC H and F on one (gray_t, gray_{t+dt}) pair.

    When `prev_tilt_px` is supplied (sequential video mode), the disturbance
    flag uses temporal pitch jerk `|tilt_t - tilt_{t-1}|` instead of raw
    `abs(tilt_px)`, suppressing false `severe_shake_or_bump` alarms caused by
    a steady downward helmet-cam mount angle.
    """
    feat_mask = ego_mask.astype(np.uint8) * 255
    p0 = cv2.goodFeaturesToTrack(
        gray1, maxCorners=max_corners, qualityLevel=0.01, minDistance=12, mask=feat_mask
    )
    if p0 is None or len(p0) < 16:
        return None

    p1, st, _ = cv2.calcOpticalFlowPyrLK(
        gray1,
        gray2,
        p0,
        None,
        winSize=(21, 21),
        maxLevel=4,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )
    ok = st.ravel() == 1
    pts1 = p0[ok, 0, :]
    pts2 = p1[ok, 0, :]
    if len(pts1) < 16:
        return None

    h, w = gray1.shape[:2]
    disp = pts2 - pts1
    raw_med = float(np.median(np.hypot(disp[:, 0], disp[:, 1])))

    H = np.eye(3, dtype=np.float64)
    h_inl = 0.0
    try:
        H_est, mh = cv2.findHomography(pts1, pts2, cv2.RANSAC, 2.5, maxIters=500, confidence=0.99)
        if H_est is not None and mh is not None and np.all(np.isfinite(H_est)):
            H = H_est
            h_inl = float(mh.mean())
    except cv2.error:
        pass

    cx, cy = w * 0.5, h * 0.5
    cd = H[2, 0] * cx + H[2, 1] * cy + H[2, 2]
    cd = cd if abs(cd) > 1e-6 else 1e-6
    pan_px = float((H[0, 0] * cx + H[0, 1] * cy + H[0, 2]) / cd - cx)
    tilt_px = float((H[1, 0] * cx + H[1, 1] * cy + H[1, 2]) / cd - cy)
    roll_deg = float(np.degrees(np.arctan2(H[1, 0], H[0, 0])))

    f_inl = 0.0
    epi_err = 0.0
    epi_p90 = 0.0
    if float(np.std(disp[:, 0]) + np.std(disp[:, 1])) > 1e-3:
        try:
            F, mf = cv2.findFundamentalMat(pts1, pts2, cv2.FM_RANSAC, 1.5, 0.99, 500)
            if F is not None and F.shape == (3, 3) and mf is not None and np.all(np.isfinite(F)):
                f_inl = float(mf.mean())
                ones = np.ones((len(pts1), 1), dtype=np.float64)
                x1 = np.hstack([pts1, ones])
                x2 = np.hstack([pts2, ones])
                Fx1 = (F @ x1.T).T
                FTx2 = (F.T @ x2.T).T
                num = np.sum(x2 * Fx1, axis=1)
                denom = np.maximum(
                    Fx1[:, 0] ** 2 + Fx1[:, 1] ** 2 + FTx2[:, 0] ** 2 + FTx2[:, 1] ** 2, 1e-6
                )
                sampson = np.abs(num) / np.sqrt(denom)
                epi_err = float(np.median(sampson))
                epi_p90 = float(np.percentile(sampson, 90))
        except cv2.error:
            pass
    else:
        f_inl = 1.0

    flag = classify_disturbance(pan_px, tilt_px, roll_deg, h_inl, f_inl, prev_tilt_px=prev_tilt_px)
    out = {
        "raw_mag": raw_med,
        "pan_px": pan_px,
        "tilt_px": tilt_px,
        "roll_deg": roll_deg,
        "h_inl": h_inl,
        "f_inl": f_inl,
        "epi_err": epi_err,
        "epi_p90": epi_p90,
        "flag": flag,
        "n_pts": int(len(pts1)),
    }
    if return_H:
        out["H"] = H
    return out


def _stage1_worker(args: Tuple[Dict, int, int, float]) -> Dict:
    row, samples_per_clip, pair_step, bottom_mask_frac = args
    cv2.setNumThreads(1)

    vpath = resolve_raw_video_path(row["video_path"])
    base_out = {
        "video_name": row["video_name"],
        "video_path": str(vpath),
        "split": row["split"],
        "ride_date": row["ride_date"],
        "light_cond": row["light_cond"],
        "avg_brightness": float(row["avg_brightness"]),
        "avg_movement": float(row["avg_movement"]),
        "avg_traffic": float(row["avg_traffic"]),
        "duration_sec": float(row.get("duration_sec", 0.0)),
    }

    if not vpath.exists():
        base_out["status"] = "missing"
        return base_out

    cap = cv2.VideoCapture(str(vpath))
    if not cap.isOpened():
        base_out["status"] = "open_failed"
        return base_out

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames < pair_step + 10:
        cap.release()
        base_out["status"] = "too_short"
        return base_out

    ego_mask = make_ego_mask(480, 640, bottom_frac=bottom_mask_frac)
    indices = np.linspace(10, total_frames - pair_step - 10, samples_per_clip, dtype=int)

    pairs = []
    peak_score = -1.0
    peak_idx = int(indices[0])
    peak_flag = "steady"

    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret0, f0 = cap.read()
        if not ret0:
            continue
        # Advance sequentially instead of re-seeking (avoids double HEVC keyframe decode)
        ret1, f1 = False, None
        for _ in range(pair_step):
            ret1, f1 = cap.read()
            if not ret1:
                break
        if not ret1 or f1 is None:
            continue

        # Third frame of the micro-triplet (may be unavailable near clip end)
        ret2, f2 = False, None
        for _ in range(pair_step):
            ret2, f2 = cap.read()
            if not ret2:
                break

        g0 = cv2.cvtColor(cv2.resize(f0, (640, 480)), cv2.COLOR_BGR2GRAY)
        g1 = cv2.cvtColor(cv2.resize(f1, (640, 480)), cv2.COLOR_BGR2GRAY)
        prev_tilt_px = None
        if ret2 and f2 is not None:
            # Micro-triplet: the previous pair supplies tilt so classify_disturbance
            # uses temporal jerk |tilt_t - tilt_{t-1}| instead of raw abs(tilt).
            res0 = analyze_pyrlk_pair(g0, g1, ego_mask)
            if res0 is not None:
                prev_tilt_px = res0["tilt_px"]
            g2 = cv2.cvtColor(cv2.resize(f2, (640, 480)), cv2.COLOR_BGR2GRAY)
            res = analyze_pyrlk_pair(g1, g2, ego_mask, prev_tilt_px=prev_tilt_px)
        else:
            # Near clip end: fall back to the single pair without previous tilt
            res = analyze_pyrlk_pair(g0, g1, ego_mask)
        if res is None:
            continue
        pairs.append(res)

        score = abs(res["pan_px"]) + 1.5 * abs(res["tilt_px"]) + 4.0 * abs(res["roll_deg"]) + 3.0 * res["epi_p90"]
        if score > peak_score:
            peak_score = score
            peak_idx = int(idx)
            peak_flag = res["flag"]

    cap.release()
    if not pairs:
        base_out["status"] = "no_valid_pairs"
        return base_out

    n = len(pairs)
    flags: Dict[str, int] = {}
    for p in pairs:
        flags[p["flag"]] = flags.get(p["flag"], 0) + 1

    pans = [abs(p["pan_px"]) for p in pairs]
    tilts = [abs(p["tilt_px"]) for p in pairs]
    rolls = [abs(p["roll_deg"]) for p in pairs]

    base_out.update(
        {
            "status": "ok",
            "total_frames": total_frames,
            "sampled_pairs": n,
            "raw_mag_mean": round(float(np.mean([p["raw_mag"] for p in pairs])), 3),
            "pan_p90": round(float(np.percentile(pans, 90)), 2),
            "tilt_p90": round(float(np.percentile(tilts, 90)), 2),
            "roll_p90": round(float(np.percentile(rolls, 90)), 2),
            "max_pan": round(float(np.max(pans)), 2),
            "max_tilt": round(float(np.max(tilts)), 2),
            "max_roll": round(float(np.max(rolls)), 2),
            "h_inl_mean": round(float(np.mean([p["h_inl"] for p in pairs])), 3),
            "f_inl_mean": round(float(np.mean([p["f_inl"] for p in pairs])), 3),
            "epi_err_mean": round(float(np.mean([p["epi_err"] for p in pairs])), 3),
            "epi_p90_mean": round(float(np.mean([p["epi_p90"] for p in pairs])), 3),
            "steady_frac": round(flags.get("steady", 0) / n, 3),
            "head_turn_frac": round(flags.get("head_turn", 0) / n, 3),
            "shake_bump_frac": round(flags.get("severe_shake_or_bump", 0) / n, 3),
            "high_parallax_frac": round(flags.get("high_parallax", 0) / n, 3),
            "unreliable_frac": round(flags.get("unreliable_fit", 0) / n, 3),
            "peak_frame_idx": peak_idx,
            "peak_flag": peak_flag,
        }
    )
    return base_out


def select_stage2_candidates(df: pd.DataFrame, per_slice: int = 20) -> Dict[str, List[Dict]]:
    """Select active ON-ROAD top candidates per slice (no parked/walk-out clips)."""
    ok = df[(df["status"] == "ok") & (df["avg_movement"] >= 2.5) & (df["avg_traffic"] >= 2.0)].copy()

    # Prefer test/val diversity? Rank purely by physical signal; keep split visible!
    steady_day = ok[
        (ok["light_cond"] == "day") & (ok["steady_frac"] >= 0.75) & (ok["f_inl_mean"] >= 0.80)
    ].sort_values(["avg_traffic", "h_inl_mean"], ascending=[False, False])

    head_turn = ok[
        (ok["head_turn_frac"] > 0) & (ok["avg_traffic"] >= 2.5)
    ].sort_values(["head_turn_frac", "pan_p90", "avg_traffic"], ascending=[False, False, False])

    shake_bump = ok[
        (ok["shake_bump_frac"] > 0) & (ok["avg_traffic"] >= 2.0)
    ].sort_values(["shake_bump_frac", "tilt_p90", "roll_p90"], ascending=[False, False, False])

    night_glare = ok[
        (ok["light_cond"] == "night") & (ok["avg_traffic"] >= 3.0)
    ].sort_values(["avg_traffic", "avg_movement"], ascending=[False, False])

    dense_mixed = ok.copy()
    dense_mixed["hazard_rank"] = dense_mixed["avg_traffic"] + 0.5 * dense_mixed["epi_p90_mean"]
    dense_mixed = dense_mixed.sort_values("hazard_rank", ascending=False)

    used = set()

    def take(sub: pd.DataFrame) -> List[Dict]:
        out = []
        for _, r in sub.iterrows():
            vn = r["video_name"]
            if vn in used:
                continue
            out.append(r.to_dict())
            used.add(vn)
            if len(out) >= per_slice:
                break
        return out

    return {
        "steady_day": take(steady_day),
        "head_turn_day_or_any": take(head_turn),
        "shake_or_bump": take(shake_bump),
        "night_glare_traffic": take(night_glare),
        "dense_mixed_traffic": take(dense_mixed),
    }


def run_stage2_raft(
    candidates: Dict[str, List[Dict]],
    out_dir: Path,
    pairs_per_clip: int = 12,
    pair_step: int = 2,
    bottom_mask_frac: float = 0.18,
) -> Dict:
    import torch
    import torchvision.models.optical_flow as of_models

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nStage 2: Loading GPU RAFT-Small on device={device}...")
    weights = of_models.Raft_Small_Weights.DEFAULT
    model = of_models.raft_small(weights=weights, progress=False).to(device).eval()
    transforms = weights.transforms()
    ego_mask = make_ego_mask(480, 640, bottom_frac=bottom_mask_frac)

    # Warmup
    dummy = torch.zeros(1, 3, 480, 640, device=device)
    with torch.no_grad():
        model(dummy, dummy, num_flow_updates=8)

    y_grid, x_grid = np.mgrid[0:480, 0:640].astype(np.float32)

    refined: Dict[str, List[Dict]] = {}
    flat_rows = []
    total_clips = sum(len(v) for v in candidates.values())
    pbar = tqdm(total=total_clips, desc="Stage 2 RAFT-Small")

    for slice_name, items in candidates.items():
        slice_out = []
        for item in items:
            pbar.update(1)
            vpath = resolve_raw_video_path(item["video_path"])
            if not vpath.exists():
                continue
            cap = cv2.VideoCapture(str(vpath))
            if not cap.isOpened():
                continue

            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            peak = int(item["peak_frame_idx"])
            step_between = 4
            span = pairs_per_clip * step_between
            start = max(5, min(peak - span // 2, total_frames - span - pair_step - 5))
            idxs = [start + k * step_between for k in range(pairs_per_clip)]

            maes, h_inls, f_inls, epi_errs, sec_peaks = [], [], [], [], []
            best_frame = peak
            best_sec = -1.0
            best_flag = "steady"
            pans, tilts, rolls = [], [], []

            for idx in idxs:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                r1, f1 = cap.read()
                if not r1:
                    continue
                r2, f2 = False, None
                for _ in range(pair_step):
                    r2, f2 = cap.read()
                    if not r2:
                        break
                if not r2 or f2 is None:
                    continue

                b1 = cv2.resize(f1, (640, 480))
                b2 = cv2.resize(f2, (640, 480))
                rgb1 = cv2.cvtColor(b1, cv2.COLOR_BGR2RGB)
                rgb2 = cv2.cvtColor(b2, cv2.COLOR_BGR2RGB)
                g1 = cv2.cvtColor(b1, cv2.COLOR_BGR2GRAY)
                g2 = cv2.cvtColor(b2, cv2.COLOR_BGR2GRAY)

                t1 = torch.from_numpy(rgb1).permute(2, 0, 1).unsqueeze(0)
                t2 = torch.from_numpy(rgb2).permute(2, 0, 1).unsqueeze(0)
                rt1, rt2 = transforms(t1, t2)
                with torch.no_grad():
                    flow_t = model(rt1.to(device), rt2.to(device), num_flow_updates=8)[-1]
                flow = flow_t[0].permute(1, 2, 0).cpu().numpy().astype(np.float32)

                # Photometric warp MAE
                mx = x_grid + flow[..., 0]
                my = y_grid + flow[..., 1]
                ib = (mx >= 0) & (mx <= 639) & (my >= 0) & (my <= 479) & ego_mask
                if np.any(ib):
                    warped = cv2.remap(g2, mx, my, cv2.INTER_LINEAR)
                    maes.append(float(np.abs(g1.astype(np.float32) - warped.astype(np.float32))[ib].mean()))

                est = compute_ego_compensated_flow(
                    flow, grid_step=16, ignore_bottom_frac=bottom_mask_frac
                )
                energy, _ = compute_hazard_sectors(
                    est.epipolar_residual, num_azimuth=5, num_depth=2,
                    y_end_frac=(1.0 - bottom_mask_frac), mag_scale=8.0,
                )
                sec_max = float(energy.max())
                h_inls.append(est.inlier_ratio)
                f_inls.append(est.epipolar_inlier_ratio)
                epi_errs.append(est.epipolar_median_err)
                sec_peaks.append(sec_max)
                pans.append(abs(est.pan_px))
                tilts.append(abs(est.tilt_px))
                rolls.append(abs(est.roll_deg))

                if sec_max > best_sec:
                    best_sec = sec_max
                    best_frame = int(idx)
                    best_flag = est.disturbance_flag

            cap.release()
            if not h_inls:
                continue

            rec = {
                "slice": slice_name,
                "video_name": item["video_name"],
                "video_path": str(vpath),
                "split": item["split"],
                "ride_date": item["ride_date"],
                "light_cond": item["light_cond"],
                "avg_brightness": item["avg_brightness"],
                "avg_traffic": item["avg_traffic"],
                "avg_movement": item["avg_movement"],
                "raft_warp_mae": round(float(np.mean(maes)), 2) if maes else None,
                "raft_h_inl": round(float(np.mean(h_inls)), 3),
                "raft_f_inl": round(float(np.mean(f_inls)), 3),
                "raft_epi_err": round(float(np.mean(epi_errs)), 3),
                "raft_sector_max_mean": round(float(np.mean(sec_peaks)), 3),
                "raft_pan_max": round(float(np.max(pans)), 1),
                "raft_tilt_max": round(float(np.max(tilts)), 1),
                "raft_roll_max": round(float(np.max(rolls)), 1),
                "raft_peak_frame": best_frame,
                "raft_peak_sector_score": round(best_sec, 3),
                "raft_peak_flag": best_flag,
            }
            slice_out.append(rec)
            flat_rows.append(rec)

        slice_out.sort(key=lambda r: (r["raft_peak_sector_score"], r["avg_traffic"]), reverse=True)
        refined[slice_name] = slice_out

    pbar.close()

    json_p = out_dir / "raft_refined_candidates.json"
    csv_p = out_dir / "raft_refined_candidates.csv"
    json_p.write_text(json.dumps(refined, indent=2))
    pd.DataFrame(flat_rows).to_csv(csv_p, index=False)
    print(f"Saved RAFT-refined candidates -> {json_p} ({len(flat_rows)} clips)")
    return refined


def main():
    parser = argparse.ArgumentParser(description="Two-stage disk-free PyrLK + RAFT-Small stress-clip miner.")
    parser.add_argument("--grouped-dir", type=str, default=str(REPO_ROOT / "data/dataset_splits/grouped/all"))
    parser.add_argument("--out-dir", type=str, default=str(REPO_ROOT / "runs/full_mining"))
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--samples-per-clip", type=int, default=12)
    parser.add_argument("--pair-step", type=int, default=2, help="Frame gap (~15 FPS step on 30 FPS videos).")
    parser.add_argument("--bottom-mask-frac", type=float, default=0.18)
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--limit", type=int, default=0, help="Optional limit for quick smoke test.")
    parser.add_argument("--per-slice", type=int, default=20, help="Top candidates per slice for Stage 2 RAFT.")
    parser.add_argument("--skip-stage2", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "pyrlk_telemetry.csv"

    manifest = load_grouped_manifest(Path(args.grouped_dir))
    if args.limit > 0:
        manifest = manifest.head(args.limit).copy()
    print(f"Loaded {len(manifest)} clips from grouped split ({manifest['split'].value_counts().to_dict()})")

    # Resume support
    done_names = set()
    existing_rows: List[Dict] = []
    if csv_path.exists():
        prev = pd.read_csv(csv_path)
        existing_rows = prev.to_dict("records")
        done_names = set(prev["video_name"].astype(str).tolist())
        print(f"Resuming Stage 1: {len(done_names)} already scanned, {len(manifest) - len(done_names)} remaining.")

    todo_df = manifest[~manifest["video_name"].isin(done_names)]
    if len(todo_df) > 0:
        tasks = [
            (r, args.samples_per_clip, args.pair_step, args.bottom_mask_frac)
            for r in todo_df.to_dict("records")
        ]
        new_rows: List[Dict] = []
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(_stage1_worker, t) for t in tasks]
            for fut in tqdm(as_completed(futs), total=len(futs), desc="Stage 1 PyrLK"):
                new_rows.append(fut.result())
                if len(new_rows) % args.save_every == 0:
                    pd.DataFrame(existing_rows + new_rows).to_csv(csv_path, index=False)

        existing_rows.extend(new_rows)
        pd.DataFrame(existing_rows).to_csv(csv_path, index=False)

    df_tel = pd.read_csv(csv_path)
    status_counts = df_tel["status"].value_counts().to_dict()
    print(f"\nStage 1 complete: {len(df_tel)} clips | status={status_counts}")
    ok = df_tel[df_tel["status"] == "ok"]
    print(f"  light={ok['light_cond'].value_counts().to_dict()} | splits={ok['split'].value_counts().to_dict()}")
    print(
        f"  avg pan90={ok['pan_p90'].mean():.2f} tilt90={ok['tilt_p90'].mean():.2f} "
        f"roll90={ok['roll_p90'].mean():.2f} | H_inl={ok['h_inl_mean'].mean():.3f} "
        f"F_inl={ok['f_inl_mean'].mean():.3f}"
    )

    if not args.skip_stage2:
        candidates = select_stage2_candidates(df_tel, per_slice=args.per_slice)
        for s, lst in candidates.items():
            print(f"  Stage 2 slice [{s:20s}]: {len(lst)} clips")
        refined = run_stage2_raft(
            candidates, out_dir=out_dir, pairs_per_clip=12, pair_step=args.pair_step,
            bottom_mask_frac=args.bottom_mask_frac,
        )
        print("\nTop RAFT-refined candidate per slice:")
        for s, lst in refined.items():
            if lst:
                t = lst[0]
                print(
                    f"  [{s:20s}] {t['video_name'][:26]} ({t['split']}) h={t['light_cond']} "
                    f"traf={t['avg_traffic']:.1f} mae={t['raft_warp_mae']} H_inl={t['raft_h_inl']:.2f} "
                    f"F_inl={t['raft_f_inl']:.2f} sec={t['raft_peak_sector_score']:.2f} [{t['raft_peak_flag']}]"
                )


if __name__ == "__main__":
    main()
