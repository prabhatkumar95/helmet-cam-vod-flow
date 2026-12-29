"""
Fused Indian-road multi-object tracker helper.

Combines closed-set `yolo11x` detections with open-vocabulary `yolov8x-worldv2`
non-COCO Indian-road classes (`auto_rickshaw`, `handcart`, `cow`, `dog`) via
`fuse_frame_detections`, then feeds the single unified detection stream into
Ultralytics `BYTETracker` so track IDs remain consistent across class overrides.
"""

from types import SimpleNamespace
from typing import Dict, List, Tuple

import numpy as np

from src.features.fuse_silver_labels import fuse_frame_detections

# Canonical class ID mapping for the fused tracker stream
FUSED_CLASSES: List[str] = [
    "person",        # 0
    "bicycle",       # 1
    "car",           # 2
    "motorcycle",    # 3
    "bus",           # 5-equivalent slot -> index 4 here
    "truck",         # 5
    "auto_rickshaw", # 6
    "handcart",      # 7
    "cow",           # 8
    "dog",           # 9
]
FUSED_NAME_TO_ID: Dict[str, int] = {name: idx for idx, name in enumerate(FUSED_CLASSES)}
FUSED_ID_TO_NAME: Dict[int, str] = {idx: name for idx, name in enumerate(FUSED_CLASSES)}
NON_COCO_TRACK_NAMES = {"auto_rickshaw", "handcart", "cow", "dog"}

INDIAN_WORLD_PROMPTS: List[str] = [
    "person",
    "pedestrian",
    "bicycle",
    "cyclist",
    "motorcycle",
    "scooter",
    "auto rickshaw",
    "tuk tuk",
    "e-rickshaw",
    "handcart",
    "car",
    "bus",
    "truck",
    "cow",
    "dog",
]


class TrackerBoxesAdapter:
    """Lightweight numpy-backed adapter implementing the interface `BYTETracker.update` expects."""

    def __init__(self, xyxy: np.ndarray, conf: np.ndarray, cls_ids: np.ndarray):
        self.xyxy = np.asarray(xyxy, dtype=np.float32).reshape(-1, 4)
        self.conf = np.asarray(conf, dtype=np.float32).reshape(-1)
        self.cls = np.asarray(cls_ids, dtype=np.float32).reshape(-1)
        w = np.maximum(0.0, self.xyxy[:, 2] - self.xyxy[:, 0])
        h = np.maximum(0.0, self.xyxy[:, 3] - self.xyxy[:, 1])
        cx = self.xyxy[:, 0] + 0.5 * w
        cy = self.xyxy[:, 1] + 0.5 * h
        self.xywh = np.stack([cx, cy, w, h], axis=1).astype(np.float32) if len(self.conf) else np.zeros((0, 4), dtype=np.float32)

    def __len__(self) -> int:
        return int(self.conf.shape[0])

    def __getitem__(self, item) -> "TrackerBoxesAdapter":
        return TrackerBoxesAdapter(self.xyxy[item], self.conf[item], self.cls[item])


def fused_dets_to_tracker_boxes(
    fused_dets: List[Dict],
    bottom_mask_y: int = 10**9,
) -> TrackerBoxesAdapter:
    """
    Convert fused detection dicts into a `TrackerBoxesAdapter` for `BYTETracker`.
    Suppresses ego-bike detections whose top edge falls inside the bottom mask and
    ignores any class outside `FUSED_NAME_TO_ID`.
    """
    boxes: List[List[float]] = []
    confs: List[float] = []
    clss: List[int] = []
    for d in fused_dets:
        cname = d["class"]
        if cname not in FUSED_NAME_TO_ID:
            continue
        x1, y1, x2, y2 = [float(v) for v in d["xyxy"]]
        if y1 >= bottom_mask_y:
            continue
        boxes.append([x1, y1, x2, y2])
        confs.append(float(d["conf"]))
        clss.append(FUSED_NAME_TO_ID[cname])

    if not boxes:
        return TrackerBoxesAdapter(
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
        )
    return TrackerBoxesAdapter(
        np.asarray(boxes, dtype=np.float32),
        np.asarray(confs, dtype=np.float32),
        np.asarray(clss, dtype=np.float32),
    )


def merge_rider_with_twowheeler(
    dets: List[Dict],
    min_x_overlap: float = 0.40,
) -> List[Dict]:
    """
    Merge `person` detections that are riding a `motorcycle` or `bicycle`
    (driver or pillion passenger) into a single combined two-wheeler union box.

    Pedestrians clearly beside or well above/below the two-wheeler are kept separate.
    """
    twowheelers: List[Dict] = []
    persons: List[Dict] = []
    others: List[Dict] = []
    for d in dets:
        c = d["class"]
        if c in ("motorcycle", "bicycle"):
            twowheelers.append({**d, "xyxy": list(d["xyxy"]), "occupants": int(d.get("occupants", 0))})
        elif c == "person":
            persons.append(d)
        else:
            others.append(d)

    if not twowheelers or not persons:
        return dets

    used_person = [False] * len(persons)
    for tw in twowheelers:
        bx1, by1, bx2, by2 = [float(v) for v in tw["xyxy"]]
        bw = max(bx2 - bx1, 1.0)
        bh = max(by2 - by1, 1.0)
        ux1, uy1, ux2, uy2 = bx1, by1, bx2, by2
        for i, p in enumerate(persons):
            if used_person[i]:
                continue
            px1, py1, px2, py2 = [float(v) for v in p["xyxy"]]
            pw = max(px2 - px1, 1.0)
            pcx = 0.5 * (px1 + px2)
            # Horizontal alignment: strong overlap or rider center inside slightly padded bike width
            ix = max(0.0, min(bx2, px2) - max(bx1, px1))
            horiz_ok = (ix / min(bw, pw) >= min_x_overlap) or (bx1 - 0.15 * bw <= pcx <= bx2 + 0.15 * bw)
            # Vertical riding check: rider top above/near bike top, rider bottom seated on/inside bike
            vert_ok = (py1 <= by1 + 0.35 * bh) and (by1 - 0.15 * bh <= py2 <= by2 + 0.18 * bh)
            if horiz_ok and vert_ok:
                used_person[i] = True
                tw["occupants"] += 1
                ux1 = min(ux1, px1)
                uy1 = min(uy1, py1)
                ux2 = max(ux2, px2)
                uy2 = max(uy2, py2)
        tw["xyxy"] = [round(ux1, 1), round(uy1, 1), round(ux2, 1), round(uy2, 1)]

    kept_persons = [p for i, p in enumerate(persons) if not used_person[i]]
    return twowheelers + kept_persons + others


def fuse_and_pack_detections(
    yolo11x_dets: List[Dict],
    world_dets: List[Dict],
    bottom_mask_y: int = 10**9,
    override_iou: float = 0.50,
    dedup_iou: float = 0.55,
    min_non_coco_conf: float = 0.25,
    merge_riders: bool = False,
) -> Tuple[List[Dict], TrackerBoxesAdapter]:
    """Fuse `yolo11x` + `yolov8x-worldv2` detections and pack them for `BYTETracker`."""
    fused = fuse_frame_detections(
        yolo11x_dets,
        world_dets,
        override_iou=override_iou,
        dedup_iou=dedup_iou,
        min_non_coco_conf=min_non_coco_conf,
    )
    if merge_riders:
        fused = merge_rider_with_twowheeler(fused)
    return fused, fused_dets_to_tracker_boxes(fused, bottom_mask_y=bottom_mask_y)


def make_bytetracker(
    frame_rate: int = 15,
    track_high_thresh: float = 0.40,
    track_low_thresh: float = 0.10,
    new_track_thresh: float = 0.45,
    track_buffer: int = 30,
    match_thresh: float = 0.80,
    fuse_score: bool = True,
):
    """Instantiate an Ultralytics `BYTETracker` with clean defaults for fused detections."""
    from ultralytics.trackers.byte_tracker import BYTETracker

    args = SimpleNamespace(
        track_high_thresh=track_high_thresh,
        track_low_thresh=track_low_thresh,
        new_track_thresh=new_track_thresh,
        track_buffer=track_buffer,
        match_thresh=match_thresh,
        fuse_score=fuse_score,
    )
    return BYTETracker(args=args, frame_rate=frame_rate)
