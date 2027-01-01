"""
Privacy anonymization helper for blurring faces and vehicle number plates in
public portfolio showcase videos.

Multi-layer strategy (robust on angled, small, yellow/green Indian plates):
  1. OpenCV Haar cascades (`sys.prefix/share/opencv4/haarcascades/` fallback when
     `cv2.data` is absent) for frontal/profile faces and rectangular plates.
  2. Optional zero-shot `YOLOWorld-X` detections (`face`, `license plate`, `number plate`).
  3. Detector-anchored fallback boxes (`anchored_privacy_boxes`) for close tracked
     `person` heads and close vehicle front/rear plate bands so no readable face
     or Indian registration plate leaks even in glare or side profiles.
"""

import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

PRIVACY_WORLD_PROMPTS = ["face", "license plate", "number plate"]


def _resolve_haar_dir() -> Optional[Path]:
    cv_data = getattr(cv2, "data", None)
    if cv_data is not None and getattr(cv_data, "haarcascades", None):
        p = Path(cv_data.haarcascades)
        if p.exists():
            return p
    cand = Path(sys.prefix) / "share" / "opencv4" / "haarcascades"
    return cand if cand.exists() else None


def blur_boxes(
    bgr: np.ndarray,
    boxes_xyxy: Sequence[Tuple[float, float, float, float]],
    pad_frac: float = 0.08,
) -> Tuple[np.ndarray, int]:
    """Apply strong adaptive Gaussian blur inside each `(x1, y1, x2, y2)` box."""
    out = bgr.copy()
    h, w = out.shape[:2]
    count = 0
    for box in boxes_xyxy:
        x1, y1, x2, y2 = [float(v) for v in box]
        bw, bh = x2 - x1, y2 - y1
        if bw < 4.0 or bh < 4.0:
            continue
        px, py = bw * pad_frac, bh * pad_frac
        ix1 = int(np.clip(round(x1 - px), 0, w - 1))
        iy1 = int(np.clip(round(y1 - py), 0, h - 1))
        ix2 = int(np.clip(round(x2 + px), ix1 + 1, w))
        iy2 = int(np.clip(round(y2 + py), iy1 + 1, h))
        roi = out[iy1:iy2, ix1:ix2]
        if roi.size == 0:
            continue
        k = max(15, int(max(roi.shape[0], roi.shape[1]) * 0.65))
        if k % 2 == 0:
            k += 1
        out[iy1:iy2, ix1:ix2] = cv2.GaussianBlur(roi, (k, k), 0)
        count += 1
    return out, count


def anchored_privacy_boxes(
    tracked_items: Sequence[Dict],
    min_vehicle_h: float = 44.0,
    min_person_h: float = 36.0,
) -> List[Tuple[float, float, float, float]]:
    """
    Generate conservative privacy blur boxes anchored to tracked actors:
      - `person`: upper head strip (`y1 .. y1 + 0.24*h`)
      - close `car`/`auto_rickshaw`/`motorcycle`/`truck`/`bus`: narrow centered
        plate band in lower portion of the vehicle box
    """
    boxes: List[Tuple[float, float, float, float]] = []
    for item in tracked_items:
        cname = str(item.get("class", ""))
        x1, y1, x2, y2 = [float(v) for v in item["xyxy"]]
        bw, bh = x2 - x1, y2 - y1
        if cname == "person" and bh >= min_person_h:
            boxes.append((x1 + 0.15 * bw, y1, x2 - 0.15 * bw, y1 + 0.24 * bh))
        elif cname in ("car", "auto_rickshaw", "truck", "bus") and bh >= min_vehicle_h:
            boxes.append((x1 + 0.26 * bw, y1 + 0.58 * bh, x2 - 0.26 * bw, y1 + 0.84 * bh))
        elif cname == "motorcycle" and bh >= min_vehicle_h:
            boxes.append((x1 + 0.22 * bw, y1 + 0.62 * bh, x2 - 0.22 * bw, y1 + 0.88 * bh))
    return boxes


class FacePlateAnonymizer:
    """Haar face/plate detector + optional `YOLOWorld-X` plate/face detector."""

    def __init__(
        self,
        use_world: bool = False,
        world_weights: Optional[str] = None,
        device: str = "cuda",
        world_model=None,
    ):
        haar_dir = _resolve_haar_dir()
        self.face_frontal = cv2.CascadeClassifier(str(haar_dir / "haarcascade_frontalface_default.xml")) if haar_dir else cv2.CascadeClassifier()
        self.face_profile = cv2.CascadeClassifier(str(haar_dir / "haarcascade_profileface.xml")) if haar_dir else cv2.CascadeClassifier()
        self.plate_haar = cv2.CascadeClassifier(str(haar_dir / "haarcascade_russian_plate_number.xml")) if haar_dir else cv2.CascadeClassifier()
        self.device = 0 if (device == "cuda") else "cpu"
        self.use_half = device == "cuda"
        if world_model is not None:
            # Reuse an already-loaded YOLOWorld(-X) instance (zero extra VRAM/weights).
            self.world_model = world_model
        else:
            # Haar-only path: `use_world=False` (default or explicit) loads NO neural
            # network, so it costs zero extra VRAM alongside `anchored_privacy_boxes()`.
            self.world_model = None
            if use_world and world_weights:
                from ultralytics import YOLOWorld

                self.world_model = YOLOWorld(str(world_weights))
                self.world_model.set_classes(PRIVACY_WORLD_PROMPTS)

    def detect_privacy_boxes(
        self,
        bgr: np.ndarray,
        conf: float = 0.08,
    ) -> List[Tuple[float, float, float, float]]:
        boxes: List[Tuple[float, float, float, float]] = []
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

        if not self.face_frontal.empty():
            for (x, y, fw, fh) in self.face_frontal.detectMultiScale(gray, 1.12, 3, minSize=(14, 14)):
                boxes.append((float(x), float(y), float(x + fw), float(y + fh)))
        if not self.face_profile.empty():
            for (x, y, fw, fh) in self.face_profile.detectMultiScale(gray, 1.12, 3, minSize=(14, 14)):
                boxes.append((float(x), float(y), float(x + fw), float(y + fh)))
        if not self.plate_haar.empty():
            for (x, y, pw, ph) in self.plate_haar.detectMultiScale(gray, 1.08, 2, minSize=(16, 8)):
                boxes.append((float(x), float(y), float(x + pw), float(y + ph)))

        if self.world_model is not None:
            res = self.world_model.predict(
                bgr,
                conf=conf,
                imgsz=640,
                device=self.device,
                half=self.use_half,
                verbose=False,
            )[0]
            if res.boxes is not None and len(res.boxes) > 0:
                for xyxy in res.boxes.xyxy.cpu().numpy():
                    boxes.append((float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])))
        return boxes

    def anonymize(self, bgr: np.ndarray, conf: float = 0.08) -> Tuple[np.ndarray, int]:
        return blur_boxes(bgr, self.detect_privacy_boxes(bgr, conf=conf))
