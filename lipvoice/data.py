"""Dataset, augmentasi, dan pembagian data speaker-independent.

Format hasil preprocessing (lihat scripts/preprocess.py):
    data/processed/manifest.csv  -> kolom: path,speaker,text,n_frames,valid_ratio
    data/processed/<speaker>/<clip>.npz -> roi (T,96,96) uint8, lm (T,80) float32, text
"""
from __future__ import annotations

import csv
import hashlib
import os
import random

import numpy as np
import torch
from torch.utils.data import Dataset

from .roi import LIPS_MIRROR_PERM
from .text import CharTokenizer, normalize_text

MEAN, STD = 0.421, 0.165  # statistik umum ROI grayscale (LRW); cukup untuk normalisasi


def read_manifest(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["n_frames"] = int(r["n_frames"])
        r["valid_ratio"] = float(r.get("valid_ratio", 1.0))
    return rows


def _bucket(s: str) -> float:
    return int(hashlib.md5(s.encode()).hexdigest(), 16) % 10_000 / 10_000


def split_rows(rows: list[dict], cfg: dict) -> dict[str, list[dict]]:
    """Speaker-independent split untuk mencegah data leakage.

    - Jika cfg['val_speakers'] / cfg['test_speakers'] diisi -> pakai daftar itu.
    - Jika tidak -> pembagian deterministik berbasis hash ID pembicara.
    - mode 'sentence' -> split berdasarkan kalimat (uji generalisasi ke kalimat baru).
    """
    mode = cfg.get("mode", "speaker")
    vs, ts = set(cfg.get("val_speakers") or []), set(cfg.get("test_speakers") or [])
    vf, tf = cfg.get("val_frac", 0.1), cfg.get("test_frac", 0.1)
    out = {"train": [], "val": [], "test": []}
    for r in rows:
        if mode == "speaker" and (vs or ts):
            key = "val" if r["speaker"] in vs else "test" if r["speaker"] in ts else "train"
        else:
            b = _bucket(r["speaker"] if mode == "speaker" else normalize_text(r["text"]))
            key = "test" if b < tf else "val" if b < tf + vf else "train"
        out[key].append(r)
    return out


class LipDataset(Dataset):
    def __init__(self, rows: list[dict], root: str, tok: CharTokenizer, train: bool,
                 crop: int = 88, aug: dict | None = None, min_valid: float = 0.6,
                 max_frames: int = 400):
        self.rows = [r for r in rows if r["valid_ratio"] >= min_valid and 0 < r["n_frames"] <= max_frames]
        self.root, self.tok, self.train, self.crop = root, tok, train, crop
        self.aug = aug or {}

    def __len__(self):
        return len(self.rows)

    # ---------- augmentasi (mendukung novelty: adaptive lighting & occlusion robustness) ----------
    def _augment(self, roi: np.ndarray, lm: np.ndarray):
        a = self.aug
        T, H, W = roi.shape
        c = self.crop
        y0, x0 = random.randint(0, H - c), random.randint(0, W - c)
        roi = roi[:, y0:y0 + c, x0:x0 + c].astype(np.float32) / 255.0

        if random.random() < a.get("flip", 0.5):
            roi = roi[:, :, ::-1]
            lm = lm.reshape(T, -1, 2)[:, LIPS_MIRROR_PERM].copy()
            lm[..., 0] *= -1
            lm = lm.reshape(T, -1)
        if random.random() < a.get("lighting", 0.8):  # kecerahan, kontras, gamma
            gamma = np.exp(random.uniform(-0.5, 0.5))
            roi = np.clip(roi, 0, 1) ** gamma
            roi = roi * random.uniform(0.6, 1.4) + random.uniform(-0.15, 0.15)
        if random.random() < a.get("occlusion", 0.3):  # tutup sebagian mulut (tangan/masker)
            oh, ow = random.randint(c // 6, c // 2), random.randint(c // 6, c // 2)
            oy, ox = random.randint(0, c - oh), random.randint(0, c - ow)
            t0 = random.randint(0, T - 1)
            t1 = min(T, t0 + random.randint(max(1, T // 4), T))
            roi[t0:t1, oy:oy + oh, ox:ox + ow] = random.random()
        if random.random() < a.get("noise", 0.3):
            roi = roi + np.random.normal(0, 0.03, roi.shape)
            lm = lm + np.random.normal(0, 0.01, lm.shape)
        if random.random() < a.get("speed", 0.5):  # variasi kecepatan bicara
            rate = random.uniform(0.85, 1.15)
            n = max(2, int(round(T / rate)))
            idx = np.minimum((np.arange(n) * rate).astype(int), T - 1)
            roi, lm = roi[idx], lm[idx]
        if random.random() < a.get("time_mask", 0.5):
            T2 = roi.shape[0]
            w = random.randint(1, max(1, int(T2 * 0.1)))
            s = random.randint(0, max(0, T2 - w))
            roi[s:s + w] = roi.mean()
        return np.ascontiguousarray(roi, dtype=np.float32), np.ascontiguousarray(lm, dtype=np.float32)

    def _center(self, roi: np.ndarray):
        H, W = roi.shape[1:]
        c = self.crop
        y0, x0 = (H - c) // 2, (W - c) // 2
        return roi[:, y0:y0 + c, x0:x0 + c].astype(np.float32) / 255.0

    def __getitem__(self, i):
        r = self.rows[i]
        d = np.load(os.path.join(self.root, r["path"]))
        roi, lm = d["roi"], d["lm"].astype(np.float32)
        if self.train:
            roi, lm = self._augment(roi, lm)
        else:
            roi = self._center(roi)
        roi = (roi - MEAN) / STD
        text = normalize_text(r["text"])
        return {"video": torch.from_numpy(roi), "lm": torch.from_numpy(lm),
                "target": torch.tensor(self.tok.encode(text), dtype=torch.long),
                "text": text, "speaker": r["speaker"]}


def collate(batch):
    B = len(batch)
    lens = torch.tensor([b["video"].shape[0] for b in batch])
    T = int(lens.max())
    _, H, W = batch[0]["video"].shape
    video = torch.zeros(B, T, H, W)
    lm = torch.zeros(B, T, batch[0]["lm"].shape[1])
    for i, b in enumerate(batch):
        t = b["video"].shape[0]
        video[i, :t], lm[i, :t] = b["video"], b["lm"]
    targets = torch.cat([b["target"] for b in batch])
    tlens = torch.tensor([len(b["target"]) for b in batch])
    return {"video": video, "lm": lm, "lengths": lens, "targets": targets,
            "target_lengths": tlens, "texts": [b["text"] for b in batch],
            "speakers": [b["speaker"] for b in batch]}


def preprocess_live(roi_seq: np.ndarray, crop: int = 88) -> np.ndarray:
    """Normalisasi ROI saat inferensi (sama dengan validasi)."""
    H, W = roi_seq.shape[1:]
    y0, x0 = (H - crop) // 2, (W - crop) // 2
    x = roi_seq[:, y0:y0 + crop, x0:x0 + crop].astype(np.float32) / 255.0
    return (x - MEAN) / STD
