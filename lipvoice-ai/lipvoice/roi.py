"""Deteksi wajah + facial landmark (MediaPipe Face Landmarker) dan ekstraksi Mouth ROI.

Output per frame:
- roi : citra mulut grayscale (roi_size x roi_size, uint8), sudah disejajarkan (rotasi mata = horizontal)
- lm  : 40 titik bibir ternormalisasi -> vektor 80 dim (float32)
- mar : mouth aspect ratio (bukaan mulut), dipakai untuk segmentasi ucapan real-time

Mendukung mode hybrid opsional: YOLO (Ultralytics) mendeteksi wajah terlebih dahulu,
lalu MediaPipe dijalankan pada crop wajah (eksperimen YOLO + MediaPipe).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# Indeks landmark bibir MediaPipe Face Mesh (478 titik)
LIPS_OUTER = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
LIPS_INNER = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191]
LIPS = LIPS_OUTER + LIPS_INNER
_MIRROR_PAIRS = [(61, 291), (146, 375), (91, 321), (181, 405), (84, 314), (17, 17), (0, 0),
                 (37, 267), (39, 269), (40, 270), (185, 409), (78, 308), (95, 324), (88, 318),
                 (178, 402), (87, 317), (14, 14), (13, 13), (82, 312), (81, 311), (80, 310), (191, 415)]
_m = {}
for a, b in _MIRROR_PAIRS:
    _m[a], _m[b] = b, a
# permutasi indeks dalam vektor LIPS saat citra di-flip horizontal
LIPS_MIRROR_PERM = np.array([LIPS.index(_m[i]) for i in LIPS])

LEFT_EYE, RIGHT_EYE = 33, 263
MOUTH_LEFT, MOUTH_RIGHT, LIP_TOP, LIP_BOTTOM = 61, 291, 13, 14
LM_DIM = len(LIPS) * 2


@dataclass
class FrameResult:
    roi: np.ndarray | None
    lm: np.ndarray | None
    mar: float
    face_box: tuple[int, int, int, int] | None = None


def apply_clahe(gray: np.ndarray, clip: float = 2.0) -> np.ndarray:
    """Normalisasi pencahayaan adaptif (gelap/backlight)."""
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(4, 4)).apply(gray)


def mouth_aspect_ratio(pts: np.ndarray) -> float:
    """pts: (478, 2) piksel. Rasio bukaan vertikal bibir dalam / lebar mulut."""
    w = np.linalg.norm(pts[MOUTH_RIGHT] - pts[MOUTH_LEFT]) + 1e-6
    return float(np.linalg.norm(pts[LIP_BOTTOM] - pts[LIP_TOP]) / w)


def extract_mouth(frame_bgr: np.ndarray, pts: np.ndarray, roi_size: int = 96,
                  scale: float = 1.9, clahe: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Crop mulut yang disejajarkan + fitur landmark ternormalisasi.

    pts: (N, 2) koordinat piksel seluruh landmark wajah.
    """
    le, re_ = pts[LEFT_EYE], pts[RIGHT_EYE]
    angle = np.degrees(np.arctan2(re_[1] - le[1], re_[0] - le[0]))
    lips = pts[LIPS]
    center = lips.mean(0)
    width = np.linalg.norm(pts[MOUTH_RIGHT] - pts[MOUTH_LEFT])
    side = max(8.0, width * scale)

    # rotasi + skala + translasi dalam satu affine -> output roi_size x roi_size
    s = roi_size / side
    M = cv2.getRotationMatrix2D((float(center[0]), float(center[1])), angle, s)
    M[0, 2] += roi_size / 2 - center[0]
    M[1, 2] += roi_size / 2 - center[1]
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    roi = cv2.warpAffine(gray, M, (roi_size, roi_size), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)
    if clahe:
        roi = apply_clahe(roi)

    # landmark: pusat di mulut, rotasi sejajar mata, skala oleh lebar mulut
    th = np.radians(-angle)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    lm = ((lips - center) @ R.T) / (width + 1e-6)
    return roi, lm.astype(np.float32).reshape(-1)


class FaceMouthExtractor:
    """Wrapper MediaPipe Face Landmarker (Tasks API) + YOLO opsional.

    mode: "video" (timestamp monoton, lebih stabil untuk file/webcam) atau "image".
    """

    def __init__(self, model_path: str = "models/face_landmarker.task", roi_size: int = 96,
                 scale: float = 1.9, clahe: bool = True, mode: str = "video",
                 yolo_weights: str | None = None, yolo_conf: float = 0.4):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self._mp = mp
        running = vision.RunningMode.VIDEO if mode == "video" else vision.RunningMode.IMAGE
        opts = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model_path),
            running_mode=running, num_faces=1,
            min_face_detection_confidence=0.5, min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5)
        self.landmarker = vision.FaceLandmarker.create_from_options(opts)
        self.mode = mode
        self.roi_size, self.scale, self.clahe = roi_size, scale, clahe
        self._ts = 0
        self.yolo = None
        self.yolo_conf = yolo_conf
        if yolo_weights:
            from ultralytics import YOLO  # opsional
            self.yolo = YOLO(yolo_weights)

    def _detect_face_yolo(self, frame):
        res = self.yolo.predict(frame, conf=self.yolo_conf, verbose=False)[0]
        if res.boxes is None or len(res.boxes) == 0:
            return None
        b = res.boxes.xyxy.cpu().numpy()
        i = int(((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])).argmax())  # wajah terbesar
        x1, y1, x2, y2 = b[i]
        h, w = frame.shape[:2]
        pad = 0.25 * max(x2 - x1, y2 - y1)
        return (int(max(0, x1 - pad)), int(max(0, y1 - pad)),
                int(min(w, x2 + pad)), int(min(h, y2 + pad)))

    def landmarks(self, frame_bgr: np.ndarray, timestamp_ms: int | None = None):
        """Return (pts (478,2) piksel, face_box) atau (None, None)."""
        offset = np.zeros(2)
        img = frame_bgr
        box = None
        if self.yolo is not None:
            box = self._detect_face_yolo(frame_bgr)
            if box is None:
                return None, None
            x1, y1, x2, y2 = box
            img = np.ascontiguousarray(frame_bgr[y1:y2, x1:x2])
            offset = np.array([x1, y1], dtype=np.float64)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mp_img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        if self.mode == "video":
            ts = self._ts + 1 if timestamp_ms is None else max(int(timestamp_ms), self._ts + 1)
            self._ts = ts
            res = self.landmarker.detect_for_video(mp_img, ts)
        else:
            res = self.landmarker.detect(mp_img)
        if not res.face_landmarks:
            return None, None
        h, w = img.shape[:2]
        pts = np.array([[p.x * w, p.y * h] for p in res.face_landmarks[0]]) + offset
        if box is None:
            mn, mx = pts.min(0), pts.max(0)
            box = (int(mn[0]), int(mn[1]), int(mx[0]), int(mx[1]))
        return pts, box

    def process(self, frame_bgr: np.ndarray, timestamp_ms: int | None = None) -> FrameResult:
        pts, box = self.landmarks(frame_bgr, timestamp_ms)
        if pts is None:
            return FrameResult(None, None, 0.0, None)
        roi, lm = extract_mouth(frame_bgr, pts, self.roi_size, self.scale, self.clahe)
        return FrameResult(roi, lm, mouth_aspect_ratio(pts), box)

    def close(self):
        self.landmarker.close()


def fill_missing(rois: list, lms: list, roi_size: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Isi frame yang gagal terdeteksi dengan frame valid terdekat (interpolasi sederhana).

    Return (rois (T,H,W) uint8, lms (T,80) float32, rasio frame valid).
    """
    T = len(rois)
    valid = [i for i in range(T) if rois[i] is not None]
    if not valid:
        return (np.zeros((T, roi_size, roi_size), np.uint8),
                np.zeros((T, LM_DIM), np.float32), 0.0)
    valid_arr = np.array(valid)
    out_r, out_l = [], []
    for i in range(T):
        j = valid_arr[np.abs(valid_arr - i).argmin()]
        out_r.append(rois[j])
        out_l.append(lms[j])
    return np.stack(out_r), np.stack(out_l).astype(np.float32), len(valid) / T
