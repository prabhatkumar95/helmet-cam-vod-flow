"""Unified helmet perception pipeline (T04): PyrLK ego -> fused detections (rider
merging) -> tracks -> flat/depth BEV -> EMA focus heatmap -> SurroundMemory360 +
warnings. torch/torchvision/ultralytics/transformers stay strictly lazy (only
inside `_load_models`), so injected detector_fn mocks run the stack ML-import-free."""

import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.evaluation.direction_metrics import center_of_mass
from src.features.ego_motion_comp import make_ego_mask
from src.features.fused_tracker import (
    FUSED_ID_TO_NAME, INDIAN_WORLD_PROMPTS, fuse_and_pack_detections, make_bytetracker)
from src.features.mine_full_corpus import analyze_pyrlk_pair
from src.features.monocular_depth import project_depth_actor_bev, sample_box_depth_m
from src.features.surround_memory import SurroundMemory360, WarningEngine, WarningState, filter_rider_focus
from src.features.traffic_dynamics import (
    EMAAttentionSmoother, RollingEgoState, TRAFFIC_ROAD_CLASSES, TrackBuffer, TrackState,
    build_trajectory_attention_map, classify_traffic_regime, classify_track_trend)
from src.visualization.bev_renderer import project_ground_point

REPO_ROOT = Path(__file__).resolve().parents[2]
VALID_PRESETS: Tuple[str, ...] = ("fast", "balanced", "teacher")


def _is_indian_10cls_model(model) -> bool:
    """True when `model` is the distilled Indian 10-class student detector.

    Detected by checking whether `auto_rickshaw` (fused id 6, non-COCO) appears in
    the model's class names; handles both dict-style (`{0: "person", ...}`) and
    list-style (`.names == [...]`) name maps.
    """
    names = getattr(model, "names", None)
    if isinstance(names, dict):
        return "auto_rickshaw" in names.values()
    if isinstance(names, (list, tuple)):
        return "auto_rickshaw" in names
    return False


@dataclass
class PerceptionConfig:
    preset: str = "fast"  # "fast" | "balanced" | "teacher"
    proc_size: Tuple[int, int] = (640, 360)  # (W, H)
    heatmap_size: Tuple[int, int] = (160, 90)  # (hm_w, hm_h)
    fps: float = 15.0
    conf: float = 0.25
    world_stride: int = 3
    depth_stride: int = 3
    merge_riders: bool = True
    ego_comp_tracks: bool = True
    ema_alpha: float = 0.35
    trail_seconds: float = 1.5
    bottom_mask_frac: float = 0.18
    device: str = "auto"
    detector_weights: Optional[str] = None
    world_weights: Optional[str] = None
@dataclass
class FrameResult:
    bgr: np.ndarray
    ego_regime: str
    traffic_regime: str
    pan_px: float
    active_states: List[TrackState]
    flat_actors: List[Dict]
    depth_actors: List[Dict]
    all_360_actors: List[Dict]
    focus_360_actors: List[Dict]
    warning_state: WarningState
    ema_heatmap_low: np.ndarray
    focus_x_norm: float
    stage_ms: Dict[str, float]
def _pair_iou(box: np.ndarray, dets: np.ndarray) -> np.ndarray:
    ax1, ay1, ax2, ay2 = [float(v) for v in box]
    inter = np.maximum(np.minimum(dets[:, 2], ax2) - np.maximum(dets[:, 0], ax1), 0.0) * \
        np.maximum(np.minimum(dets[:, 3], ay2) - np.maximum(dets[:, 1], ay1), 0.0)
    areas = np.maximum(dets[:, 2] - dets[:, 0], 0.0) * np.maximum(dets[:, 3] - dets[:, 1], 0.0)
    return inter / np.maximum((ax2 - ax1) * (ay2 - ay1) + areas - inter, 1e-6)
class _SimpleIoUTracker:
    """CPU greedy IoU tracker for mock mode; mirrors BYTETracker rows [x1,y1,x2,y2,tid,conf,cls,ind]."""

    def __init__(self, max_lost_frames: int = 30, iou_thresh: float = 0.05):
        self.max_lost_frames, self.iou_thresh = int(max_lost_frames), float(iou_thresh)
        self._tracks: Dict[int, Dict] = {}
        self._next_tid = 1

    def update(self, packed, img=None) -> np.ndarray:
        xyxy = np.asarray(packed.xyxy, dtype=np.float32).reshape(-1, 4)
        confs = np.asarray(packed.conf, dtype=np.float32).reshape(-1)
        clss = np.asarray(packed.cls, dtype=np.float32).reshape(-1)
        rows, used = [], np.zeros(len(xyxy), dtype=bool)
        for tid, tr in self._tracks.items():
            best_j = -1
            if len(xyxy):
                ious = np.where(used, -1.0, _pair_iou(tr["xyxy"], xyxy))
                if float(ious.max()) >= self.iou_thresh:
                    best_j = int(ious.argmax())
            if best_j < 0:
                tr["lost"] += 1
                continue
            used[best_j] = True
            box, c, k = xyxy[best_j].copy(), float(confs[best_j]), float(clss[best_j])
            tr["xyxy"], tr["conf"], tr["cls"], tr["lost"] = box, c, k, 0
            rows.append([*box.tolist(), tid, c, k, 0.0])
        for j in range(len(xyxy)):
            if used[j]:
                continue
            tid = self._next_tid
            self._next_tid += 1
            box, c, k = xyxy[j].copy(), float(confs[j]), float(clss[j])
            self._tracks[tid] = {"xyxy": box, "conf": c, "cls": k, "lost": 0}
            rows.append([*box.tolist(), tid, c, k, 0.0])
        self._tracks = {t: tr for t, tr in self._tracks.items() if tr["lost"] <= self.max_lost_frames}
        return np.asarray(rows, dtype=np.float32) if rows else np.zeros((0, 8), dtype=np.float32)

class HelmetPerceptionPipeline:
    """Per-frame helmet-cam perception; inject fn mocks to run ML-free, else models load lazily on GPU."""

    def __init__(self, cfg: PerceptionConfig,
                 detector_fn: Optional[Callable[[np.ndarray], List[Dict]]] = None,
                 world_fn: Optional[Callable[[np.ndarray], List[Dict]]] = None,
                 depth_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None):
        if cfg.preset not in VALID_PRESETS:
            raise ValueError(f"Unknown preset {cfg.preset!r}; expected one of {VALID_PRESETS}")
        self.cfg, self.detector_fn, self.world_fn, self.depth_fn = cfg, detector_fn, world_fn, depth_fn
        self.model = self.world_model = self.depth_model = None
        self._use_all_classes: bool = False  # True only for the 10-class Indian student detector
        self.device, self.use_half = "cpu", False
        pw, ph = cfg.proc_size
        self.ego_mask = make_ego_mask(ph, pw, bottom_frac=cfg.bottom_mask_frac)
        self.mask_y = int(ph * (1.0 - cfg.bottom_mask_frac))
        if detector_fn is None:
            self._load_models()
        self.reset_clip_state()

    @staticmethod
    def _resolve_weights(candidates: List[Path]) -> str:
        return next((str(c) for c in candidates if c.exists()), str(candidates[-1]))

    def _load_models(self) -> None:
        """Load preset models ONCE (the only place torch/ultralytics/transformers load)."""
        from ultralytics import YOLO, YOLOWorld
        cfg = self.cfg
        if cfg.device == "auto":
            import torch
            self.device = 0 if torch.cuda.is_available() else "cpu"
        else:
            self.device = cfg.device
        self.use_half = self.device != "cpu"
        if cfg.preset == "teacher":
            det_p = cfg.detector_weights or self._resolve_weights(
                [REPO_ROOT / "weights/teachers/yolo11x.pt", Path("yolo11x.pt")])
            world_p = cfg.world_weights or self._resolve_weights(
                [REPO_ROOT / "weights/teachers/yolov8x-worldv2.pt", Path("yolov8x-worldv2.pt")])
        else:  # fast / balanced: single lightweight detector
            det_p = cfg.detector_weights or self._resolve_weights(
                [REPO_ROOT / "weights/student/yolo11s_indian.pt", REPO_ROOT / "data/yolov8n.pt", Path("yolov8n.pt")])
            world_p = None
        self.model = YOLO(det_p)
        # 10-class Indian student (auto_rickshaw in names): all FUSED_CLASSES (0..9) come from
        # this single model, so skip the COCO class restriction and run with world_model=None.
        self._use_all_classes = _is_indian_10cls_model(self.model)
        if world_p is not None:
            self.world_model = YOLOWorld(world_p)
            self.world_model.set_classes(INDIAN_WORLD_PROMPTS)
        if cfg.preset in ("balanced", "teacher"):
            from src.features.monocular_depth import DepthAnythingEstimator
            self.depth_model = DepthAnythingEstimator(device="cuda" if self.use_half else "cpu")

    @staticmethod
    def _box_dicts(res, names) -> List[Dict]:
        if res.boxes is None or len(res.boxes) == 0:
            return []
        xy, cf, cl = (t.cpu().numpy() for t in (res.boxes.xyxy, res.boxes.conf, res.boxes.cls.int()))
        return [{"class": str(names[int(cid)]), "conf": float(c), "xyxy": [float(v) for v in b]}
                for b, c, cid in zip(xy, cf, cl)]

    def _predict(self, model, bgr: np.ndarray, classes: Optional[List[int]] = None) -> List[Dict]:
        kw = dict(conf=self.cfg.conf, imgsz=640, device=self.device, half=self.use_half, verbose=False)
        if classes is not None:
            kw["classes"] = classes
        return self._box_dicts(model.predict(bgr, **kw)[0], model.names)

    def _run_detector(self, bgr: np.ndarray) -> List[Dict]:
        if self.detector_fn is not None:
            return list(self.detector_fn(bgr))
        if self._use_all_classes:
            # 10-class Indian student: do NOT restrict to COCO TRAFFIC_ROAD_CLASSES; all 10
            # FUSED_CLASSES (incl. auto_rickshaw=6, handcart=7, cow=8, dog=9) pass through.
            return self._predict(self.model, bgr, classes=None)
        return self._predict(self.model, bgr, classes=list(TRAFFIC_ROAD_CLASSES))

    def _run_world(self, bgr: np.ndarray) -> List[Dict]:
        if self.world_fn is not None:
            return list(self.world_fn(bgr))
        return self._predict(self.world_model, bgr) if self.world_model is not None else []

    def _run_depth(self, bgr: np.ndarray) -> np.ndarray:
        if self.depth_fn is not None:
            return np.asarray(self.depth_fn(bgr), dtype=np.float32)
        if self.depth_model is None:
            return None
        return self.depth_model.predict_meters(bgr, min_dist_m=2.0, max_dist_m=30.0)

    def _create_tracker(self):
        if self.detector_fn is not None:  # mock mode: keep the stack ML-import-free
            return _SimpleIoUTracker()
        return make_bytetracker(frame_rate=max(1, int(round(self.cfg.fps))))

    def reset_clip_state(self) -> None:
        """Reset all per-clip state WITHOUT reloading any neural network."""
        if self.depth_model is not None and hasattr(self.depth_model, "reset"):
            self.depth_model.reset()
        self.prev_gray: Optional[np.ndarray] = None
        self.frame_idx = 0
        self.cached_world_dets: List[Dict] = []
        self.cached_depth: Optional[np.ndarray] = None
        self.tracker = self._create_tracker()
        self.ego_state = RollingEgoState(window_size=15)
        self.track_buf = TrackBuffer(max_age_s=self.cfg.trail_seconds)
        self.smoother = EMAAttentionSmoother(alpha=self.cfg.ema_alpha)
        self.memory = SurroundMemory360(max_age_s=3.2)
        self.warner = WarningEngine(persist_frames=3, cooldown_s=2.5)

    def step(self, frame_bgr: np.ndarray, t_s: Optional[float] = None) -> FrameResult:
        cfg = self.cfg
        pw, ph = cfg.proc_size
        t_s = t_s if t_s is not None else self.frame_idx / max(cfg.fps, 1e-6)
        stage_ms: Dict[str, float] = {}
        t_total = time.perf_counter()
        if frame_bgr.shape[:2] != (ph, pw):
            frame_bgr = cv2.resize(frame_bgr, (pw, ph))
        bgr = np.ascontiguousarray(frame_bgr)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        t0 = time.perf_counter()
        pan_px, ego_reg = 0.0, self.ego_state.regime()
        if self.prev_gray is not None:
            lk = analyze_pyrlk_pair(self.prev_gray, gray, self.ego_mask, return_H=cfg.ego_comp_tracks)
            if lk is not None:
                pan_px = float(lk["pan_px"])
                ego_reg = self.ego_state.update(lk["pan_px"], lk["tilt_px"], lk["roll_deg"], lk["raw_mag"], lk["f_inl"])
                if cfg.ego_comp_tracks and lk.get("h_inl", 0.0) >= 0.25 and "H" in lk:
                    self.track_buf.apply_ego_homography(lk["H"])
        stage_ms["ego"] = (time.perf_counter() - t0) * 1000.0
        t0 = time.perf_counter()
        dets_main = self._run_detector(bgr)
        if (self.world_fn or self.world_model) and self.frame_idx % max(1, cfg.world_stride) == 0:
            self.cached_world_dets = self._run_world(bgr)
        stage_ms["detect"] = (time.perf_counter() - t0) * 1000.0
        t0 = time.perf_counter()
        _, packed = fuse_and_pack_detections(
            dets_main, self.cached_world_dets, bottom_mask_y=self.mask_y, merge_riders=cfg.merge_riders)
        tracked = np.asarray(self.tracker.update(packed, img=bgr)).reshape(-1, 8)
        stage_ms["fuse_track"] = (time.perf_counter() - t0) * 1000.0
        t0 = time.perf_counter()
        if (self.depth_fn or self.depth_model) and self.frame_idx % max(1, cfg.depth_stride) == 0:
            self.cached_depth = self._run_depth(bgr)
        active_states, flat_actors, depth_actors = [], [], []
        for trow in tracked:
            x1, y1, x2, y2 = [float(v) for v in trow[:4]]
            tid = int(trow[4])
            cname = FUSED_ID_TO_NAME.get(int(trow[6]), str(int(trow[6])))
            self.track_buf.update(tid, t_s, (x1, y1, x2, y2), cname)
            st = classify_track_trend(tid, self.track_buf.tracks[tid], pw, ph, horizon_s=0.7)
            active_states.append(st)
            cx_b = 0.5 * (x1 + x2)
            flat_lat, flat_fwd = project_ground_point(cx_b, y2, pw, ph)
            flat_proj = project_ground_point(st.proj_x, min(ph - 1.0, st.proj_y + 0.5 * (y2 - y1)), pw, ph)
            flat_actors.append({"track_id": tid, "cls_name": cname, "motion_tag": st.motion_tag,
                                "area_growth_rate": st.area_growth_rate, "lat_m": flat_lat, "fwd_m": flat_fwd,
                                "proj_bev": flat_proj})
            if self.cached_depth is not None:
                fwd_m = sample_box_depth_m(self.cached_depth, (x1, y1, x2, y2), fallback_m=flat_fwd)
                lat_m, fwd_m, proj_bev = project_depth_actor_bev(
                    cx_b, st.proj_x, fwd_m, pw, area_growth_rate=st.area_growth_rate, horizon_s=0.7)
                depth_actors.append({"track_id": tid, "cls_name": cname, "motion_tag": st.motion_tag,
                                     "area_growth_rate": st.area_growth_rate, "lat_m": lat_m, "fwd_m": fwd_m,
                                     "proj_bev": proj_bev})
        self.track_buf.prune(t_s)
        stage_ms["bev_project"] = (time.perf_counter() - t0) * 1000.0
        t0 = time.perf_counter()
        hm_w, hm_h = cfg.heatmap_size
        sx, sy = hm_w / float(pw), hm_h / float(ph)
        hm_states = [replace(st, proj_x=st.proj_x * sx, proj_y=st.proj_y * sy) for st in active_states]
        ema_low = self.smoother.update(build_trajectory_attention_map(hm_h, hm_w, hm_states, sigma_frac=0.09))
        com_x, _ = center_of_mass(ema_low)
        focus_x_norm = float(np.clip((com_x - 0.5 * hm_w) / (0.35 * hm_w), -1.0, 1.0))
        stage_ms["attention"] = (time.perf_counter() - t0) * 1000.0
        t0 = time.perf_counter()
        n_dyn = sum(1 for s in active_states if s.motion_tag in ("approaching", "crossing_in"))
        t_reg = classify_traffic_regime(len(active_states), n_dyn, ego_reg)
        live_actors = depth_actors if depth_actors else flat_actors
        all_360_actors = self.memory.update(t_s, live_actors, pan_px=pan_px, ego_regime=ego_reg)
        focus_360_actors = filter_rider_focus(all_360_actors)
        wstate = self.warner.update(t_s, live_actors, ego_regime=ego_reg, traffic_regime=t_reg)
        stage_ms["memory360"] = (time.perf_counter() - t0) * 1000.0
        self.prev_gray = gray
        self.frame_idx += 1
        stage_ms["total"] = (time.perf_counter() - t_total) * 1000.0
        return FrameResult(bgr=bgr, ego_regime=ego_reg, traffic_regime=t_reg, pan_px=pan_px,
                           active_states=active_states, flat_actors=flat_actors, depth_actors=depth_actors,
                           all_360_actors=all_360_actors, focus_360_actors=focus_360_actors, warning_state=wstate,
                           ema_heatmap_low=ema_low, focus_x_norm=focus_x_norm, stage_ms=stage_ms)