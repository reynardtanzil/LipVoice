"""Arsitektur Visual Speech Recognition (VSR).

Mouth ROI (B,1,T,H,W)
  -> Front-end 3D CNN (menangkap gerak jangka pendek antar-frame)
  -> ResNet-18 2D per frame (fitur spasial bentuk bibir)       -> (B,T,512)
  [+ cabang landmark bibir MediaPipe (posisi + kecepatan)]      -> (B,T,128)   opsional
  -> Temporal encoder: BiGRU | Transformer | TCN               -> (B,T,D)
  -> Linear + log_softmax  (CTC, karakter Bahasa Indonesia)
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm2d(cout)
        self.down = None
        if stride != 1 or cin != cout:
            self.down = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        return F.relu(y + (x if self.down is None else self.down(x)))


class VisualFrontend(nn.Module):
    """3D conv stem + ResNet-18 2D (standar di literatur lip reading, mis. LRW/LRS3)."""

    def __init__(self, width: int = 64, out_dim: int = 512):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv3d(1, width, (5, 7, 7), (1, 2, 2), (2, 3, 3), bias=False),
            nn.BatchNorm3d(width), nn.ReLU(inplace=True),
            nn.MaxPool3d((1, 3, 3), (1, 2, 2), (0, 1, 1)))
        chans = [width, width * 2, width * 4, out_dim]
        layers, cin = [], width
        for i, c in enumerate(chans):
            s = 1 if i == 0 else 2
            layers += [BasicBlock(cin, c, s), BasicBlock(c, c)]
            cin = c
        self.trunk = nn.Sequential(*layers)
        self.out_dim = out_dim

    def forward(self, x):  # x: (B,1,T,H,W)
        x = self.stem(x)
        B, C, T, H, W = x.shape
        x = x.transpose(1, 2).reshape(B * T, C, H, W)
        x = self.trunk(x)
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return x.view(B, T, -1)


class LandmarkBranch(nn.Module):
    """Fitur geometri bibir: posisi + delta antar-frame (dinamika gerak bibir)."""

    def __init__(self, in_dim: int = 80, out_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim * 2, 256), nn.LayerNorm(256), nn.GELU(),
                                 nn.Linear(256, out_dim), nn.GELU())

    def forward(self, lm):  # (B,T,80)
        delta = torch.diff(lm, dim=1, prepend=lm[:, :1])
        return self.net(torch.cat([lm, delta * 5.0], -1))


class PositionalEncoding(nn.Module):
    def __init__(self, d, max_len=2000):
        super().__init__()
        pe = torch.zeros(max_len, d)
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d, 2) * (-math.log(10000.0) / d))
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x):
        return x + self.pe[: x.size(1)]


class TCN(nn.Module):
    def __init__(self, d, layers=4, k=5, dropout=0.1):
        super().__init__()
        self.blocks = nn.ModuleList([nn.Sequential(
            nn.Conv1d(d, d, k, padding=(k // 2) * (2 ** i), dilation=2 ** i),
            nn.BatchNorm1d(d), nn.GELU(), nn.Dropout(dropout)) for i in range(layers)])

    def forward(self, x):  # (B,T,D)
        x = x.transpose(1, 2)
        for b in self.blocks:
            x = x + b(x)
        return x.transpose(1, 2)


class LipReadingModel(nn.Module):
    def __init__(self, vocab_size: int, temporal: str = "bigru", d_model: int = 256,
                 num_layers: int = 3, nhead: int = 4, dropout: float = 0.2,
                 use_video: bool = True, use_landmarks: bool = True, lm_dim: int = 80,
                 frontend_width: int = 64):
        super().__init__()
        if not (use_video or use_landmarks):
            raise ValueError("Minimal satu input (video atau landmark) harus aktif")
        self.use_video, self.use_landmarks, self.temporal = use_video, use_landmarks, temporal
        in_dim = 0
        if use_video:
            self.frontend = VisualFrontend(frontend_width)
            in_dim += self.frontend.out_dim
        if use_landmarks:
            self.lm_branch = LandmarkBranch(lm_dim)
            in_dim += 128
        self.proj = nn.Sequential(nn.Linear(in_dim, d_model), nn.LayerNorm(d_model), nn.Dropout(dropout))

        if temporal == "bigru":
            self.encoder = nn.GRU(d_model, d_model // 2, num_layers, batch_first=True,
                                  bidirectional=True, dropout=dropout if num_layers > 1 else 0)
        elif temporal == "transformer":
            self.pos = PositionalEncoding(d_model)
            layer = nn.TransformerEncoderLayer(d_model, nhead, d_model * 4, dropout,
                                               batch_first=True, norm_first=True, activation="gelu")
            self.encoder = nn.TransformerEncoder(layer, num_layers)
        elif temporal == "tcn":
            self.encoder = TCN(d_model, num_layers, dropout=dropout)
        else:
            raise ValueError(f"temporal tidak dikenal: {temporal}")
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, video=None, landmarks=None, lengths=None):
        """video: (B,T,H,W) float ternormalisasi; landmarks: (B,T,80); lengths: (B,)
        Return log_probs (B,T,V)."""
        feats = []
        if self.use_video:
            feats.append(self.frontend(video.unsqueeze(1)))
        if self.use_landmarks:
            feats.append(self.lm_branch(landmarks))
        x = self.proj(torch.cat(feats, -1))
        T = x.size(1)
        mask = None
        if lengths is not None:
            mask = torch.arange(T, device=x.device)[None] >= lengths[:, None]  # True = padding

        if self.temporal == "bigru":
            if lengths is not None:
                packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu().clamp(min=1),
                                                           batch_first=True, enforce_sorted=False)
                x, _ = self.encoder(packed)
                x, _ = nn.utils.rnn.pad_packed_sequence(x, batch_first=True, total_length=T)
            else:
                x, _ = self.encoder(x)
        elif self.temporal == "transformer":
            x = self.encoder(self.pos(x), src_key_padding_mask=mask)
        else:
            x = self.encoder(x)
        return F.log_softmax(self.head(x), -1)


def build_model(cfg: dict, vocab_size: int) -> LipReadingModel:
    m = cfg["model"]
    return LipReadingModel(vocab_size=vocab_size, temporal=m["temporal"], d_model=m["d_model"],
                           num_layers=m["num_layers"], nhead=m.get("nhead", 4),
                           dropout=m["dropout"], use_video=m["use_video"],
                           use_landmarks=m["use_landmarks"],
                           frontend_width=m.get("frontend_width", 64))


def load_partial(model: nn.Module, state: dict) -> tuple[list, list]:
    """Muat bobot yang bentuknya cocok saja (untuk transfer dari pretraining LRS3/LRW)."""
    own = model.state_dict()
    ok = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape}
    model.load_state_dict(ok, strict=False)
    skipped = [k for k in state if k not in ok]
    missing = [k for k in own if k not in ok]
    return skipped, missing
