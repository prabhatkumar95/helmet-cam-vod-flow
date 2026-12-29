"""
Focus-direction variant comparison on the 3 cached GazeAhead temporal spans
(`span-01`..`span-03` = `verify-01`, `verify-02`, `verify-05`).

Variants compared on the *same* frames of the same clips, each with its own
independent `EMAAttentionSmoother` (identical alpha, identical frame sequence):

  1. `center`              - frame-center Gaussian reference
  2. `gazeahead`           - cached GazeAhead temporal heatmap (interpolated
                             between the 16 sparse keyframes, backward-looking
                             0.5 s forecast windows ending at frame - 15)
  3. `gazeahead_traj`      - GazeAhead blended with ego-compensated trajectory
                             attention (fused YOLO + ByteTrack tracks warped by
                             the PyrLK prev->curr homography before trend fit)
  4. `gazeahead_traj_raft` - variant 3 + reliability-gated RAFT-Small residual,
                             applied only where tracks do NOT already explain the
                             scene: the residual is restricted to pixels *outside*
                             the dilated boxes of tracks that contribute attention
                             (salience >= threshold, non-stationary tags) -- the
                             "unexplained" region -- and *downweighted* by the
                             SOTIF disturbance confidence + homography inlier gate.
                             No contributing boxes -> all unexplained residual is
                             eligible; boxes covering the whole frame -> nothing is.

No future leakage:
  - GazeAhead maps at keyframe f cover forecast windows ending at f - 15
    (strictly past); interpolation between adjacent cached keyframes follows
    the accepted `temporal_pilot.py` render convention.
  - The RAFT residual at frame f is computed on the current -> previous pair
    (RAFT inputs swapped so the dense residual is indexed on the *current* frame,
    matching the current-frame gate boxes) with gap `pair_step`, and paired with
    the ego fit of that *same* pair via `compute_ego_compensated_flow`, so the
    camera compensation and the residual share one timestamp.
  - Track trends use only observations up to and including frame f.
  - Tracks are warmed from frame 0 (detection + ByteTrack + PyrLK homography
    warp on every frame before scoring) so frame 30 does not start cold;
    `pair_step` only controls the RAFT gap, while the PyrLK history warp always
    uses consecutive frames (non-overlapping accumulation).

Human anchor labels (`review_results.json`, saved_xy in 960x540 at clip frame
60) are time-aligned with these clips and used only as a *descriptive*
direction reference (n=1 point/clip); no accuracy claim is made.

Outputs (under `runs/focus_direction_variants/`, gitignored):
  - `focus_direction_variants.mp4` (side-by-side 2x2 grid, 960x576 @ clip fps)
  - `metrics.json` (temporal stability, descriptive anchor direction, gating stats)

Usage (GPU job, left to the parent orchestrator):
  python src/evaluation/compare_focus_direction_variants.py \
      --out-dir runs/focus_direction_variants
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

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
)
from src.features.ego_motion_comp import compute_ego_compensated_flow, make_ego_mask
from src.features.fused_tracker import (
    FUSED_ID_TO_NAME,
    INDIAN_WORLD_PROMPTS,
    fuse_and_pack_detections,
    make_bytetracker,
)
from src.features.mine_full_corpus import analyze_pyrlk_pair
from src.features.sector_hazard import CONFIDENCE_BY_FLAG
from src.features.traffic_dynamics import (
    EMAAttentionSmoother,
    TrackBuffer,
    build_trajectory_attention_map,
    classify_track_trend,
)

VARIANTS = ("center", "gazeahead", "gazeahead_traj", "gazeahead_traj_raft")

# Motion tags treated as "already contributing" track attention for the
# RAFT residual gate. `stationary` (salience 0.30) and `receding` (0.25) are
# excluded by the default salience threshold; this set is a secondary guard.
CONTRIBUTING_TAGS = ("approaching", "crossing_in", "parallel")

VARIANT_TITLES = {
    "center": "1. Center Reference",
    "gazeahead": "2. GazeAhead (cached)",
    "gazeahead_traj": "3. GazeAhead + traffic tracks",
    "gazeahead_traj_raft": "4. + Unexplained RAFT motion",
}


# ---------------------------------------------------------------------------
# Pure helpers (CPU-testable, no torch / ultralytics imports)
# ---------------------------------------------------------------------------

def interpolate_cached_maps(maps: np.ndarray, keyframes: np.ndarray, frame: int) -> np.ndarray:
    """Linearly interpolate normalized cached maps (T, H, W) at clip `frame`.

    Clamps outside the cached keyframe range (no extrapolation, so no cached
    *future* keyframe can leak into an earlier frame).
    """
    frames = np.asarray(keyframes, dtype=np.int64)
    if frame <= frames[0]:
        return maps[0]
    if frame >= frames[-1]:
        return maps[-1]
    idx = int(np.searchsorted(frames, frame))
    lo, hi = idx - 1, idx
    w = (frame - frames[lo]) / float(frames[hi] - frames[lo])
    return (1.0 - w) * maps[lo] + w * maps[hi]


def smooth_residual_map(res_map: np.ndarray, h: int, w: int, sigma_frac: float = 0.08) -> np.ndarray:
    """Resize and Gaussian-smooth a residual motion map into a broad direction cue."""
    resized = cv2.resize(np.maximum(np.asarray(res_map, dtype=np.float32), 0.0), (w, h), interpolation=cv2.INTER_LINEAR)
    kx = max(3, int(round(w * sigma_frac)) | 1)
    ky = max(3, int(round(h * sigma_frac)) | 1)
    return cv2.GaussianBlur(resized, (kx, ky), 0)


def build_attention_gate_mask(
    items: List[Dict],
    h: int,
    w: int,
    ref_w: int,
    ref_h: int,
    pad_frac: float = 0.20,
    min_salience: float = 0.50,
    contributing_tags: Tuple[str, ...] = CONTRIBUTING_TAGS,
) -> np.ndarray:
    """
    Float32 mask (h, w) over the *boxes that already contribute track
    attention*: union of detection boxes (rescaled ref -> (h, w), dilated by
    `pad_frac` of box size) whose salience >= `min_salience` and whose motion
    tag is in `contributing_tags`.

    Each `item` is a dict with keys: `xyxy` (floats in ref resolution),
    `salience` (float), `motion_tag` (str). Returns all-zeros when no item
    qualifies -- callers invert this mask to obtain the *unexplained* region
    eligible for the RAFT residual (empty box mask -> everything eligible).
    """
    gate = np.zeros((h, w), dtype=np.float32)
    sx = float(w) / max(float(ref_w), 1.0)
    sy = float(h) / max(float(ref_h), 1.0)
    for it in items:
        if float(it.get("salience", 0.0)) < min_salience:
            continue
        if it.get("motion_tag") not in contributing_tags:
            continue
        x1, y1, x2, y2 = [float(v) for v in it["xyxy"]]
        bw, bh = (x2 - x1) * sx, (y2 - y1) * sy
        px, py = pad_frac * bw, pad_frac * bh
        cx1 = int(np.clip(round((x1 * sx) - px), 0, w - 1))
        cy1 = int(np.clip(round((y1 * sy) - py), 0, h - 1))
        cx2 = int(np.clip(round((x2 * sx) + px), 0, w - 1))
        cy2 = int(np.clip(round((y2 * sy) + py), 0, h - 1))
        if cx2 > cx1 and cy2 > cy1:
            gate[cy1 : cy2 + 1, cx1 : cx2 + 1] = 1.0
    return gate


def dominant_bin(heatmap: np.ndarray, rows: int = 3, cols: int = 3) -> Tuple[int, int]:
    """Index (row, col) of the dominant coarse 3x3 direction bin of a heatmap."""
    grid = grid_distribution(heatmap, rows=rows, cols=cols)
    idx = int(np.argmax(grid))
    return divmod(idx, cols)


def fuse_gated_residual(
    base_map: np.ndarray,
    residual_map: np.ndarray,
    gate_mask: np.ndarray,
    motion_weight: float = 0.35,
    confidence: float = 1.0,
    inlier_ratio: float = 1.0,
    min_inlier_ratio: float = 0.35,
    min_peak_residual: float = 0.5,
) -> Tuple[np.ndarray, Dict]:
    """
    Blend a reliability-gated residual cue into a base attention distribution.

    - `gate_mask` marks the *eligible* region: pixels where tracks do NOT
      already explain the scene (1 - dilated contributing boxes). Residual
      energy inside contributing boxes is dropped. An empty box mask means all
      unexplained residual is eligible; a full-frame box mask leaves nothing.
    - The effective weight scales with confidence and unexplained residual share,
      and is zeroed when
      any of these degenerate cases hold (base map returned unchanged, so a
      zero/weak residual is never normalized into a full mixing weight):
        * the eligible region is empty,
        * the ego fit is unreliable (`inlier_ratio < min_inlier_ratio`),
        * the gated residual is essentially zero or below `min_peak_residual`
          (peak magnitude in pixels; area-invariant weak-cue guard).

    Returns `(fused_map, info)` where `info` records the effective weight,
    eligible coverage and inside/outside residual energy for the JSON report.
    """
    base_p = normalize_distribution(base_map)
    gate = np.asarray(gate_mask, dtype=np.float32)
    res = np.maximum(np.asarray(residual_map, dtype=np.float32), 0.0)
    if gate.shape != res.shape:
        raise ValueError(f"gate/residual shape mismatch: {gate.shape} vs {res.shape}")

    gated_res_raw = res * gate
    gate_cov = float(gate.mean())
    res_in = float(gated_res_raw.sum())
    res_out = float((res * (1.0 - gate)).sum())
    peak_in = float(gated_res_raw.max()) if gated_res_raw.size else 0.0
    unexplained_share = res_in / max(res_in + res_out, 1e-8)
    eff_w = float(np.clip(motion_weight * confidence * unexplained_share, 0.0, 1.0))
    if gate_cov <= 1e-6 or inlier_ratio < min_inlier_ratio or peak_in < max(min_peak_residual, 1e-8):
        eff_w = 0.0

    if eff_w > 0.0:
        gated_res = normalize_distribution(gated_res_raw)
        fused = normalize_distribution((1.0 - eff_w) * base_p + eff_w * gated_res)
    else:
        fused = base_p

    info = {
        "effective_weight": round(eff_w, 4),
        "eligible_coverage": round(gate_cov, 4),
        "residual_energy_eligible": round(res_in, 2),
        "residual_energy_in_boxes": round(res_out, 2),
        "residual_peak_eligible": round(peak_in, 3),
        "applied": eff_w > 0.0,
    }
    return fused, info


def pick_residual_source(est) -> np.ndarray:
    """Same selection as `compare_direction_baselines.py`: homography residual
    magnitude during reliable head turns (avoids epipolar degeneracy), else the
    epipolar Sampson residual."""
    if est.disturbance_flag == "head_turn" and est.inlier_ratio >= 0.50:
        return np.hypot(est.residual_flow[..., 0], est.residual_flow[..., 1])
    return est.epipolar_residual


# ---------------------------------------------------------------------------
# Pipeline (GPU: YOLO + RAFT; run left to the parent orchestrator)
# ---------------------------------------------------------------------------

def _load_models(args, device: str):
    import torch
    import torchvision.models.optical_flow as of_models
    from ultralytics import YOLO, YOLOWorld

    weights_p = REPO_ROOT / "weights" / "teachers" / "yolo11x.pt"
    world_p = REPO_ROOT / "weights" / "teachers" / "yolov8x-worldv2.pt"
    if not world_p.exists():
        raise FileNotFoundError(f"Missing world model checkpoint: {world_p}")
    detector = YOLO(str(weights_p))
    world_model = YOLOWorld(str(world_p))
    world_model.set_classes(INDIAN_WORLD_PROMPTS)

    raft_device = torch.device(device)
    raft = None
    if not args.no_raft:
        raft_weights = of_models.Raft_Small_Weights.DEFAULT
        raft = of_models.raft_small(weights=raft_weights, progress=False).to(raft_device).eval()
        dummy = torch.zeros(1, 3, 360, 640, device=raft_device)
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=(raft_device.type == "cuda")):
            raft(dummy, dummy, num_flow_updates=8)
    return detector, world_model, raft


def _detect_dets(model_or_world, img: np.ndarray, names: Dict[int, str], conf: float, device: str) -> List[Dict]:
    res = model_or_world.predict(
        img, conf=conf, imgsz=640, device=device, half=(device != "cpu"), verbose=False
    )[0]
    dets = []
    if res.boxes is not None and len(res.boxes) > 0:
        for b, c, cid in zip(
            res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy(), res.boxes.cls.int().cpu().numpy()
        ):
            dets.append({"class": str(names[int(cid)]), "conf": float(c), "xyxy": [float(v) for v in b]})
    return dets


def run_clip(
    item: Dict,
    tdir: Path,
    human_xy: Optional[Tuple[float, float]],
    args,
    detector,
    world_model,
    raft,
    device: str,
    writer: Optional[cv2.VideoWriter],
    pane_w: int,
    pane_h: int,
) -> Dict:
    import torch

    span_id = item["task"]
    npz = np.load(tdir / f"temporal_heatmaps_{span_id}.npz")
    hmaps = np.asarray(npz["heatmaps"], dtype=np.float32)  # (16, 256, 512)
    keyframes = np.asarray(npz["frames"], dtype=np.int64)
    meta = json.loads(str(npz["meta"]))
    if meta.get("task") != span_id:
        raise ValueError(f"{span_id}: npz metadata task mismatch ({meta.get('task')})")

    first_kf, last_kf = int(keyframes[0]), int(keyframes[-1])
    h_out, w_out = 540, 960
    pw, ph = w_out, h_out  # process at native full-image coordinates
    center_map = make_center_gaussian(ph, pw, sigma_frac=0.20)
    ego_mask = make_ego_mask(ph, pw, bottom_frac=args.bottom_mask_frac)
    mask_y = int(ph * (1.0 - args.bottom_mask_frac))

    # One independent EMA per variant; identical alpha and frame sequence.
    smoothers = {m: EMAAttentionSmoother(alpha=args.ema_alpha) for m in VARIANTS}
    prev_maps = {m: None for m in VARIANTS}
    prev_coms = {m: None for m in VARIANTS}
    adj_cc = {m: [] for m in VARIANTS}
    jitter = {m: [] for m in VARIANTS}

    video_path = tdir / item["file"]
    cap = cv2.VideoCapture(str(video_path))
    total_raw = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(item.get("fps", 30.0))

    # Warm tracks from frame 0: every frame before the first cached keyframe
    # runs detection + ByteTrack + PyrLK history warp (no RAFT / EMA / video /
    # metrics), so frame 30 does not start with a cold track buffer.
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    buf: List[np.ndarray] = []  # rolling frames, oldest = f - pair_step
    track_buf = TrackBuffer(max_age_s=args.trail_seconds)
    fused_tracker = make_bytetracker(frame_rate=int(round(fps)))
    prev_tilt: Optional[float] = None
    prev_consec_gray: Optional[np.ndarray] = None

    flags_seen: Dict[str, int] = {}
    gating_stats = {"applied_frames": 0, "active_gate_frames": 0, "eff_weight_sum": 0.0,
                    "elig_cov_sum": 0.0, "n_frames": 0}
    shift_stats = {"traj_vs_gaze_dom_bin_diff": 0, "raft_vs_traj_dom_bin_diff": 0}
    anchor_row: Dict[str, Dict] = {}
    anchor_vis: Optional[Dict] = None
    n_scored = 0
    n_warmup = 0

    cur_frame_idx = -1
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        cur_frame_idx += 1
        buf.append(frame)
        if len(buf) > args.pair_step + 1:
            buf.pop(0)

        bgr = cv2.resize(frame, (pw, ph))
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        t_s = cur_frame_idx / fps

        # --- Ego: PyrLK on *consecutive* frames (f-1 -> f) to warp track
        # history into the current frame; independent of the RAFT pair gap.
        if prev_consec_gray is not None:
            lk = analyze_pyrlk_pair(prev_consec_gray, gray, ego_mask, return_H=True)
            if lk is not None and lk.get("h_inl", 0.0) >= 0.25 and "H" in lk:
                track_buf.apply_ego_homography(lk["H"])
        prev_consec_gray = gray

        # --- Fused detection + ByteTrack + ego-compensated track trends
        dets11 = _detect_dets(detector, bgr, detector.names, min(args.conf, 0.25), device)
        detsw = _detect_dets(world_model, bgr, world_model.names, args.conf, device)
        _fused_dets, packed = fuse_and_pack_detections(dets11, detsw, bottom_mask_y=mask_y)

        states = []
        cur_boxes: Dict[int, Tuple[float, float, float, float]] = {}
        tracked = fused_tracker.update(packed, img=bgr)
        for row in tracked:
            x1, y1, x2, y2 = [float(v) for v in row[:4]]
            tid_i = int(row[4])
            cname = FUSED_ID_TO_NAME.get(int(row[6]), str(int(row[6])))
            track_buf.update(tid_i, t_s, (x1, y1, x2, y2), cname)
            cur_boxes[tid_i] = (x1, y1, x2, y2)
            states.append(classify_track_trend(tid_i, track_buf.tracks[tid_i], pw, ph, horizon_s=0.7))
        track_buf.prune(t_s)

        # --- Warmup: tracks only, no scoring / EMA / video before first keyframe
        if cur_frame_idx < first_kf:
            n_warmup += 1
            continue

        # --- Per-variant maps on identical frames / full-image coordinates
        gaze_map = normalize_distribution(
            cv2.resize(interpolate_cached_maps(hmaps, keyframes, cur_frame_idx), (w_out, h_out),
                       interpolation=cv2.INTER_LINEAR)
        )
        if states:
            traj_map = build_trajectory_attention_map(ph, pw, states, sigma_frac=0.09)
            # attention_map = GazeAhead (primary), motion cue = trajectory
            base_map = fuse_attention_with_motion(gaze_map, traj_map, motion_weight=args.traj_weight)
        else:
            # No eligible track history: bypass the trajectory mix instead of
            # adding a center-Gaussian prior from an empty track set.
            base_map = gaze_map

        # --- RAFT residual on the (f - pair_step) -> f pair, inputs swapped so
        # the dense residual is indexed on the *current* frame (matches the
        # current-frame gate boxes). PyrLK above stays previous -> current.
        res_source = np.zeros((ph, pw), dtype=np.float32)
        conf_mult, inlier_ratio = 1.0, 1.0
        flag = "no_flow"
        if raft is not None and len(buf) >= 2:
            rgb_cur = cv2.cvtColor(cv2.resize(bgr, (640, 360)), cv2.COLOR_BGR2RGB)
            rgb_prev = cv2.cvtColor(cv2.resize(buf[0], (640, 360)), cv2.COLOR_BGR2RGB)
            t_cur = torch.from_numpy(rgb_cur).permute(2, 0, 1).unsqueeze(0)
            t_prev = torch.from_numpy(rgb_prev).permute(2, 0, 1).unsqueeze(0)
            tf = raft_tf_cache(args)
            rt_cur, rt_prev = tf(t_cur, t_prev)
            dev = torch.device(device)
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=(dev.type == "cuda")):
                flow_t = raft(rt_cur.to(dev), rt_prev.to(dev), num_flow_updates=args.num_flow_updates)[-1]
            flow = flow_t[0].permute(1, 2, 0).float().cpu().numpy()
            est = compute_ego_compensated_flow(
                flow, grid_step=16, ignore_bottom_frac=args.bottom_mask_frac, prev_tilt_px=prev_tilt
            )
            prev_tilt = est.tilt_px
            flag = est.disturbance_flag
            flags_seen[flag] = flags_seen.get(flag, 0) + 1
            conf_mult = float(CONFIDENCE_BY_FLAG.get(flag, 0.5))
            uses_homography = flag == "head_turn" and est.inlier_ratio >= 0.50
            inlier_ratio = float(est.inlier_ratio if uses_homography else est.epipolar_inlier_ratio)
            res_source = smooth_residual_map(pick_residual_source(est), ph, pw, sigma_frac=0.08)

        # --- Reliability-gated residual fusion (variant 4): residual applies
        # only *outside* boxes that already contribute track attention.
        gate_items = [
            {"xyxy": cur_boxes[st.track_id], "salience": st.salience, "motion_tag": st.motion_tag}
            for st in states if st.track_id in cur_boxes
        ]
        box_mask = build_attention_gate_mask(
            gate_items, ph, pw, ref_w=pw, ref_h=ph,
            pad_frac=args.gate_pad_frac, min_salience=args.min_salience,
        )
        eligible = 1.0 - box_mask
        raft_map, gate_info = fuse_gated_residual(
            base_map, res_source, eligible,
            motion_weight=args.motion_weight, confidence=conf_mult, inlier_ratio=inlier_ratio,
            min_peak_residual=args.min_peak_residual,
        )

        cur_maps = {"center": center_map, "gazeahead": gaze_map, "gazeahead_traj": base_map,
                    "gazeahead_traj_raft": raft_map}

        # --- Identical EMA per variant with independent state
        for m in VARIANTS:
            ema_map = smoothers[m].update(cur_maps[m])
            com = center_of_mass(ema_map)
            if prev_maps[m] is not None:
                adj_cc[m].append(pearson_cc(prev_maps[m], ema_map))
                jitter[m].append(float(np.hypot(com[0] - prev_coms[m][0], com[1] - prev_coms[m][1])))
            prev_maps[m], prev_coms[m] = ema_map, com

        # Compare the same smoothed directions displayed in the video.
        gaze_bin = dominant_bin(prev_maps["gazeahead"])
        track_bin = dominant_bin(prev_maps["gazeahead_traj"])
        residual_bin = dominant_bin(prev_maps["gazeahead_traj_raft"])
        shift_stats["traj_vs_gaze_dom_bin_diff"] += int(track_bin != gaze_bin)
        shift_stats["raft_vs_traj_dom_bin_diff"] += int(residual_bin != track_bin)

        # --- Descriptive anchor check at the human-labeled frame (if aligned);
        # reported on the *smoothed* maps (source policy: descriptive only).
        if human_xy is not None and cur_frame_idx == int(item.get("cvat_anchor_frame", -1)):
            smoothed = {m: smoothers[m]._state for m in VARIANTS}
            for m in VARIANTS:
                anchor_row[m] = direction_summary(smoothed[m], human_xy, rows=3, cols=3)
            anchor_vis = {"bgr": bgr, "maps": dict(smoothed), "flag": flag, "gate_info": gate_info}

        # --- Gating stats
        gating_stats["n_frames"] += 1
        if gate_info["applied"]:
            gating_stats["applied_frames"] += 1
            gating_stats["eff_weight_sum"] += gate_info["effective_weight"]
        if gate_info["eligible_coverage"] > 0.0:
            gating_stats["active_gate_frames"] += 1
            gating_stats["elig_cov_sum"] += gate_info["eligible_coverage"]
        n_scored += 1

        # --- Video pane (2x2 grid of variant overlays)
        if writer is not None:
            canvas = _render_canvas(bgr, smoothers, span_id,
                                    cur_frame_idx, pane_w, pane_h)
            writer.write(canvas)

        if args.max_frames_per_clip and n_scored >= args.max_frames_per_clip:
            break

    cap.release()

    clip_report = {
        "span": span_id,
        "slice": item["source_slice"],
        "frames_warmed": n_warmup,
        "frames_scored": n_scored,
        "first_keyframe": first_kf,
        "last_keyframe": last_kf,
        "excluded_frames": f"0..{first_kf - 1} (no cached GazeAhead map; tracks warmed only)",
        "disturbance_flags": flags_seen,
        "human_anchor_xy": list(human_xy) if human_xy is not None else None,
        "anchor_metrics_descriptive": anchor_row,
        "dominant_bin_shifts": shift_stats,
        "residual_gating": {
            **gating_stats,
            "mean_eff_weight_when_applied": (
                round(gating_stats["eff_weight_sum"] / gating_stats["applied_frames"], 4)
                if gating_stats["applied_frames"] else None
            ),
            "mean_eligible_coverage_when_active": (
                round(gating_stats["elig_cov_sum"] / gating_stats["active_gate_frames"], 4)
                if gating_stats["active_gate_frames"] else None
            ),
        },
        "temporal": {
            m: {
                "mean_adj_cc": round(float(np.mean(adj_cc[m])), 4) if adj_cc[m] else None,
                "mean_com_jitter_px": round(float(np.mean(jitter[m])), 2) if jitter[m] else None,
            }
            for m in VARIANTS
        },
    }
    return {"report": clip_report, "anchor_vis": anchor_vis}


_RAFT_TF = None


def raft_tf_cache(args):
    """Cached RAFT transforms (built once per process)."""
    global _RAFT_TF
    if _RAFT_TF is None:
        import torchvision.models.optical_flow as of_models
        _RAFT_TF = of_models.Raft_Small_Weights.DEFAULT.transforms()
    return _RAFT_TF


def _render_canvas(bgr, smoothers, span_id, fidx,
                   pane_w: int, pane_h: int) -> np.ndarray:
    """2x2 grid: each pane = frame + EMA heat overlay + title."""
    header_h = 32
    pane_h_full = pane_h + header_h
    canvas = np.zeros((pane_h_full * 2, pane_w * 2 + 4, 3), dtype=np.uint8)
    canvas[:, pane_w] = 255
    canvas[pane_h_full, :] = 255

    for vi, m in enumerate(VARIANTS):
        r, c = divmod(vi, 2)
        ema_map = smoothers[m]._state  # smoothed map currently displayed
        small = cv2.resize(bgr, (pane_w, pane_h))
        hm = ema_map / max(float(ema_map.max()), 1e-8)
        hm_norm = np.clip(hm * 255.0, 0, 255).astype(np.uint8)
        hm_col = cv2.resize(cv2.applyColorMap(hm_norm, cv2.COLORMAP_INFERNO), (pane_w, pane_h))
        pane = cv2.addWeighted(small, 0.50, hm_col, 0.50, 0)
        title = VARIANT_TITLES[m]
        y0 = r * pane_h_full
        cv2.rectangle(canvas, (c * (pane_w + 4), y0), (c * (pane_w + 4) + pane_w, y0 + header_h),
                      (24, 24, 28), -1)
        cv2.putText(canvas, f"[{span_id}] f={fidx} | {title}",
                    (c * (pane_w + 4) + 6, y0 + 21), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (120, 235, 180), 1, cv2.LINE_AA)
        canvas[y0 + header_h : y0 + header_h + pane_h, c * (pane_w + 4) : c * (pane_w + 4) + pane_w] = pane
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--temporal-dir", type=str, default=str(REPO_ROOT / "runs/cvat_attention_temporal"))
    parser.add_argument("--review-json", type=str, default=str(REPO_ROOT / "runs/cvat_attention_assisted/review_results.json"))
    parser.add_argument("--out-dir", type=str, default=str(REPO_ROOT / "runs/focus_direction_variants"))
    parser.add_argument("--device", type=str, default="cuda" if __import__("torch").cuda.is_available() else "cpu")
    parser.add_argument("--ema-alpha", type=float, default=0.35)
    parser.add_argument("--traj-weight", type=float, default=0.5, help="Weight of trajectory attention vs GazeAhead in variant 3.")
    parser.add_argument("--motion-weight", type=float, default=0.35, help="RAFT residual weight ceiling in variant 4.")
    parser.add_argument("--min-salience", type=float, default=0.50, help="Min track salience for a box to block the residual (contributing track).")
    parser.add_argument("--min-peak-residual", type=float, default=0.5, help="Weak-cue guard: zero the residual mix below this peak (px) in the eligible region.")
    parser.add_argument("--gate-pad-frac", type=float, default=0.20, help="Box dilation for the contributing-track mask (fraction of box size).")
    parser.add_argument("--pair-step", type=int, default=1, help="Frame gap for the RAFT residual pair (PyrLK history warp always uses consecutive frames).")
    parser.add_argument("--num-flow-updates", type=int, default=8)
    parser.add_argument("--bottom-mask-frac", type=float, default=0.18)
    parser.add_argument("--conf", type=float, default=0.30)
    parser.add_argument("--trail-seconds", type=float, default=1.5)
    parser.add_argument("--no-raft", action="store_true", help="Skip RAFT (variant 4 degenerates to variant 3).")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--max-frames-per-clip", type=int, default=0, help="Debug cap on scored frames.")
    args = parser.parse_args()

    tdir = Path(args.temporal_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((tdir / "manifest.json").read_text())

    # Human anchors: only used if time-aligned (same span clips, frame 60, 960x540 coords).
    human_by_task = {}
    review_p = Path(args.review_json)
    if review_p.exists():
        review_data = json.loads(review_p.read_text())
        human_by_task = {r["task"]: r for r in review_data["reviews"]}

    device = args.device
    detector, world_model, raft = _load_models(args, device)

    pane_w, pane_h = 480, 270
    writer = None
    if not args.no_video:
        import torch  # noqa: F401  (keep import order consistent with ultralytics usage)
        writer = cv2.VideoWriter(
            str(out_dir / "focus_direction_variants.mp4"),
            cv2.VideoWriter_fourcc(*"mp4v"), 30, (pane_w * 2 + 4, (pane_h + 32) * 2),
        )
        if not writer.isOpened():
            raise RuntimeError(f"Failed to open VideoWriter: {out_dir / 'focus_direction_variants.mp4'}")

    clip_reports = []
    for item in manifest:
        reused = item["reused_from"]
        human_xy = None
        if reused in human_by_task:
            xy = human_by_task[reused]["saved_xy"]
            if human_by_task[reused].get("frame") == item.get("cvat_anchor_frame"):
                human_xy = tuple(xy)  # 960x540 full-image coords, aligned with span clip
        print(f"Processing [{item['task']}] {item['source_slice']} (anchor={'yes' if human_xy else 'no'})...")
        res = run_clip(item, tdir, human_xy, args, detector, world_model, raft,
                       device, writer, pane_w, pane_h)
        clip_reports.append(res["report"])

    if writer is not None:
        writer.release()

    summary = {
        "n_clips": len(clip_reports),
        "variants": list(VARIANTS),
        "config": {
            "ema_alpha": args.ema_alpha,
            "traj_weight": args.traj_weight,
            "motion_weight": args.motion_weight,
            "min_salience": args.min_salience,
            "gate_pad_frac": args.gate_pad_frac,
            "pair_step": args.pair_step,
            "min_peak_residual": args.min_peak_residual,
            "fuse_indian_classes": True,
            "raft": not args.no_raft,
        },
        "notes": [
            "Human anchor labels (review_results.json, n=1 point/clip at frame 60) are model-assisted, time-aligned and reported descriptively only; no accuracy claim.",
            "Cached GazeAhead maps cover keyframes 30..119 (backward-looking 0.5 s forecast windows); frames 0..29 are track-warmup only (no scoring).",
            "RAFT residual uses the current -> previous pair (gap = pair_step) so the dense residual is indexed on the current frame; PyrLK history warp uses consecutive frames. No future leakage.",
            "Each variant has an independent EMAAttentionSmoother with identical alpha over the identical frame sequence.",
            "Variant 4 residual applies only outside dilated boxes of contributing tracks (unexplained region); empty track set -> all residual eligible, full-frame boxes -> none.",
        ],
        "clips": clip_reports,
        "overall": {
            m: {
                "mean_adj_cc": round(float(np.mean([c["temporal"][m]["mean_adj_cc"] for c in clip_reports if c["temporal"][m]["mean_adj_cc"] is not None])), 4),
                "mean_com_jitter_px": round(float(np.mean([c["temporal"][m]["mean_com_jitter_px"] for c in clip_reports if c["temporal"][m]["mean_com_jitter_px"] is not None])), 2),
                "median_anchor_com_error_pct_diag": (
                    round(float(np.median([c["anchor_metrics_descriptive"][m]["com_error_pct_diag"] for c in clip_reports if m in c["anchor_metrics_descriptive"]])), 2)
                    if any(m in c["anchor_metrics_descriptive"] for c in clip_reports) else None
                ),
            }
            for m in VARIANTS
        },
    }
    json_p = out_dir / "metrics.json"
    json_p.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved metrics -> {json_p}")
    if writer is not None:
        print(f"Saved video   -> {out_dir / 'focus_direction_variants.mp4'}")
    for m in VARIANTS:
        s = summary["overall"][m]
        print(f"  {m:22s} | adj_CC={s['mean_adj_cc']} | jitter={s['mean_com_jitter_px']} px | anchorCoMerr={s['median_anchor_com_error_pct_diag']}%")


if __name__ == "__main__":
    main()
