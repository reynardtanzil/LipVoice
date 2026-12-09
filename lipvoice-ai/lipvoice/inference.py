"""Inferensi end-to-end: urutan Mouth ROI + landmark -> kalimat (+ confidence)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .data import preprocess_live
from .decoding import CharNgramLM, PhraseCorrector, greedy_decode, prefix_beam_search
from .model import build_model
from .text import CharTokenizer


@dataclass
class Prediction:
    text: str          # hasil akhir (setelah koreksi)
    raw: str           # hasil decoder mentah
    confidence: float  # rata-rata probabilitas frame non-blank (0..1)
    snapped: bool      # True jika di-snap ke frasa yang dikenal


class LipReader:
    def __init__(self, checkpoint: str, device: str | None = None, lm_path: str | None = None,
                 phrases: list[str] | None = None, beam: int = 16, alpha: float = 0.5,
                 beta: float = 1.0, snap: bool = True):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(checkpoint, map_location=self.device, weights_only=False)
        self.cfg = ckpt["config"]
        self.tok = CharTokenizer(ckpt.get("chars"))
        self.model = build_model(self.cfg, len(self.tok)).to(self.device).eval()
        self.model.load_state_dict(ckpt["model"])
        self.crop = self.cfg["data"]["crop"]
        self.lm = CharNgramLM.from_json(lm_path) if lm_path else None
        self.corrector = PhraseCorrector(phrases) if phrases else None
        self.beam, self.alpha, self.beta, self.snap = beam, alpha, beta, snap

    @torch.no_grad()
    def log_probs(self, rois: np.ndarray, lms: np.ndarray) -> np.ndarray:
        v = torch.from_numpy(preprocess_live(rois, self.crop))[None].to(self.device)
        l = torch.from_numpy(lms.astype(np.float32))[None].to(self.device)
        lengths = torch.tensor([v.shape[1]], device=self.device)
        return self.model(v, l, lengths)[0].cpu().numpy()

    def predict(self, rois: np.ndarray, lms: np.ndarray) -> Prediction:
        lp = self.log_probs(rois, lms)
        raw, conf = greedy_decode(lp, self.tok)
        text = raw
        if self.beam > 1:
            nbest = prefix_beam_search(lp, self.tok, self.lm, self.beam, self.alpha, self.beta)
            if nbest:
                text = self.corrector.rerank(nbest) if self.corrector else nbest[0][0]
        snapped = False
        if self.corrector:
            hit = self.corrector.snap_sentence(text) if self.snap else None
            if hit:
                text, snapped = hit[0], True
            else:
                text = self.corrector.correct_words(text)
        return Prediction(text=text, raw=raw, confidence=conf, snapped=snapped)
