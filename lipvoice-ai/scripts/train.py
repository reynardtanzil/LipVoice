"""Training model Visual Speech Recognition (CTC).

Contoh:
    python scripts/train.py
    python scripts/train.py model.temporal=transformer paths.output_dir=runs/transformer
    python scripts/train.py model.use_video=false paths.output_dir=runs/landmark_only   # ablation
    python scripts/train.py train.init_checkpoint=runs/pretrain_lrs3/best.pt          # transfer
"""
import _bootstrap  # noqa: F401
import argparse
import json
import os

import torch
import yaml

from lipvoice.config import load_config
from lipvoice.data import read_manifest, split_rows
from lipvoice.model import build_model, load_partial
from lipvoice.text import CharTokenizer
from lipvoice.trainer import fit, set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("overrides", nargs="*", help="contoh: model.temporal=transformer train.epochs=50")
    a = ap.parse_args()
    cfg = load_config(a.config, a.overrides)
    set_seed(cfg["seed"])
    out = cfg["paths"]["output_dir"]
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "config.yaml"), "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    rows = read_manifest(os.path.join(cfg["paths"]["processed_dir"], "manifest.csv"))
    splits = split_rows(rows, cfg["data"]["split"])
    with open(os.path.join(out, "split.json"), "w") as f:
        json.dump({k: sorted({r["speaker"] for r in v}) for k, v in splits.items()}, f, indent=2)
    print({k: len(v) for k, v in splits.items()})

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = CharTokenizer()
    model = build_model(cfg, len(tok)).to(device)
    print(f"Parameter: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M | device: {device}")

    init = cfg["train"].get("init_checkpoint")
    if init:
        state = torch.load(init, map_location=device, weights_only=False)
        skipped, missing = load_partial(model, state.get("model", state))
        print(f"Init dari {init}: dilewati {len(skipped)}, tidak dimuat {len(missing)}")

    best = fit(model, cfg, tok, splits["train"], splits["val"], out, device,
               frozen_prefixes=("frontend.",))
    print(f"Selesai. Checkpoint terbaik: {best}")
    if splits["test"]:
        print("Jalankan evaluasi test: python scripts/evaluate.py --checkpoint", best)


if __name__ == "__main__":
    main()
