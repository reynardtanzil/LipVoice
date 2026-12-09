"""Ekspor model ke ONNX (panjang video dinamis) untuk deployment ringan / mobile.

Contoh:
    python scripts/export_onnx.py --checkpoint runs/baseline/best.pt --out models/lipvoice.onnx
Catatan: export paling stabil dengan model.temporal=transformer atau tcn.
"""
import _bootstrap  # noqa: F401
import argparse

import torch

from lipvoice.model import build_model
from lipvoice.text import CharTokenizer


class Wrapper(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, video, landmarks):
        return self.m(video, landmarks, None)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", default="models/lipvoice.onnx")
    a = ap.parse_args()
    ckpt = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    tok = CharTokenizer(ckpt.get("chars"))
    model = build_model(cfg, len(tok)).eval()
    model.load_state_dict(ckpt["model"])
    c = cfg["data"]["crop"]
    v, l = torch.randn(1, 50, c, c), torch.randn(1, 50, 80)
    torch.onnx.export(Wrapper(model), (v, l), a.out, input_names=["video", "landmarks"],
                      output_names=["log_probs"], opset_version=17,
                      dynamic_axes={"video": {1: "T"}, "landmarks": {1: "T"}, "log_probs": {1: "T"}})
    print(f"ONNX tersimpan: {a.out}  | vocab: {tok.itos}")
