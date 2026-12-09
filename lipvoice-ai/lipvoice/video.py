"""Utilitas video: baca frame dan resample ke FPS target (default 25 fps)."""
from __future__ import annotations

import cv2
import numpy as np


def read_video(path: str, target_fps: float = 25.0) -> tuple[list[np.ndarray], list[int]]:
    """Return (frames BGR, timestamps_ms) yang sudah di-resample ke target_fps."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise IOError(f"Tidak bisa membuka video: {path}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or target_fps
    if not np.isfinite(src_fps) or src_fps <= 1:
        src_fps = target_fps
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    if not frames:
        return [], []
    duration = len(frames) / src_fps
    n_out = max(1, int(round(duration * target_fps)))
    idx = np.minimum((np.arange(n_out) * src_fps / target_fps).round().astype(int), len(frames) - 1)
    out = [frames[i] for i in idx]
    ts = [int(i * 1000 / target_fps) for i in range(n_out)]
    return out, ts


def write_video(path: str, frames: list[np.ndarray], fps: float = 25.0):
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        vw.write(f)
    vw.release()
