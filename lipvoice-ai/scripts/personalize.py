"""Personalized Lip-Speech Adaptation: fine-tune model umum ke satu pengguna.

Langkah:
  1. Rekam 50–200 klip pengguna:  python scripts/record_dataset.py --speaker user_budi --repeats 2
  2. Preprocess:                  python scripts/preprocess.py
  3. Adaptasi:                    python scripts/personalize.py --checkpoint runs/baseline/best.pt --speaker user_budi

Strategi: front-end visual dibekukan (fitur umum bibir dipertahankan), encoder temporal + head
dilatih dengan learning rate kecil. 20% klip pengguna dipakai validasi.
Bandingkan WER sebelum vs sesudah adaptasi -> bukti eksperimen untuk novelty personalisasi.
"""
import _bootstrap  # noqa: F401
import argparse
import os
import random

import torch

from lipvoice.data import read_manifest
from lipvoice.model import build_model
from lipvoice.text import CharTokenizer
from lipvoice.trainer import evaluate, fit, make_loader, set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--speaker", required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--unfreeze_frontend", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(a.checkpoint, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    set_seed(cfg["seed"])
    tok = CharTokenizer(ckpt.get("chars"))
    model = build_model(cfg, len(tok)).to(device)
    model.load_state_dict(ckpt["model"])

    rows = [r for r in read_manifest(os.path.join(cfg["paths"]["processed_dir"], "manifest.csv"))
            if r["speaker"] == a.speaker]
    if len(rows) < 10:
        raise SystemExit(f"Klip untuk {a.speaker} terlalu sedikit ({len(rows)}). Rekam minimal ~50.")
    random.Random(0).shuffle(rows)
    n_val = max(2, len(rows) // 5)
    val, train = rows[:n_val], rows[n_val:]

    before = evaluate(model, make_loader(val, cfg, tok, False), tok, device)
    print(f"Sebelum adaptasi: WER {before['wer']:.3f} CER {before['cer']:.3f}")

    cfg["train"].update({"epochs": a.epochs, "lr": a.lr, "warmup_epochs": 1, "patience": 8,
                         "batch_size": min(cfg["train"]["batch_size"], 8),
                         "freeze_frontend_epochs": 0 if a.unfreeze_frontend else a.epochs,
                         "init_checkpoint": None})
    out = a.out or os.path.join(os.path.dirname(a.checkpoint), f"personal_{a.speaker}")
    os.makedirs(out, exist_ok=True)
    best = fit(model, cfg, tok, train, val, out, device, frozen_prefixes=("frontend.",))

    model.load_state_dict(torch.load(best, map_location=device, weights_only=False)["model"])
    after = evaluate(model, make_loader(val, cfg, tok, False), tok, device)
    print(f"Sesudah adaptasi: WER {after['wer']:.3f} CER {after['cer']:.3f} "
          f"(Δ WER {after['wer'] - before['wer']:+.3f})")
    print(f"Model personal: {best}")


if __name__ == "__main__":
    main()
