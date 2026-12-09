"""Evaluasi checkpoint pada split test/val: WER, CER, sentence accuracy, latensi, FPS, ukuran model.

Membandingkan beberapa mode decoding sekaligus:
    greedy | beam (tanpa LM) | beam + LM | beam + LM + koreksi frasa

Contoh:
    python scripts/evaluate.py --checkpoint runs/baseline/best.pt --split test
"""
import _bootstrap  # noqa: F401
import argparse
import json
import os
import time

import numpy as np
import torch

from lipvoice.config import load_config
from lipvoice.data import read_manifest, split_rows
from lipvoice.decoding import CharNgramLM, PhraseCorrector, greedy_decode, prefix_beam_search
from lipvoice.model import build_model
from lipvoice.text import CharTokenizer, load_sentences
from lipvoice.trainer import evaluate, make_loader


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--processed_dir", default=None, help="override lokasi data (opsional)")
    ap.add_argument("--no_beam", action="store_true", help="hanya greedy (lebih cepat)")
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(a.checkpoint, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    if a.processed_dir:
        cfg["paths"]["processed_dir"] = a.processed_dir
    cfg["train"]["num_workers"] = min(2, cfg["train"]["num_workers"])
    tok = CharTokenizer(ckpt.get("chars"))
    model = build_model(cfg, len(tok)).to(device).eval()
    model.load_state_dict(ckpt["model"])

    rows = read_manifest(os.path.join(cfg["paths"]["processed_dir"], "manifest.csv"))
    rows = split_rows(rows, cfg["data"]["split"])[a.split]
    if not rows:
        raise SystemExit(f"Split '{a.split}' kosong. Atur data.split.*_speakers di config.")
    dl = make_loader(rows, cfg, tok, False, batch_size=4)

    D = cfg["decode"]
    lm = CharNgramLM.from_json(cfg["paths"]["lm"]) if os.path.exists(cfg["paths"]["lm"]) else None
    phrases = load_sentences(cfg["paths"]["phrases"]) if os.path.exists(cfg["paths"]["phrases"]) else []
    corr = PhraseCorrector(phrases) if phrases else None

    def beam_nolm(x):
        r = prefix_beam_search(x, tok, None, D["beam"], 0.0, 0.0)
        return r[0][0] if r else ""

    def beam_lm(x):
        r = prefix_beam_search(x, tok, lm, D["beam"], D["alpha"], D["beta"])
        return r[0][0] if r else ""

    def beam_lm_corr(x):
        r = prefix_beam_search(x, tok, lm, D["beam"], D["alpha"], D["beta"])
        hyp = corr.rerank(r) if r else ""
        hit = corr.snap_sentence(hyp)
        return hit[0] if hit else corr.correct_words(hyp)

    modes = {"greedy": lambda x: greedy_decode(x, tok)[0]}
    if not a.no_beam:
        modes["beam"] = beam_nolm
        if lm:
            modes["beam+lm"] = beam_lm
        if lm and corr:
            modes["beam+lm+phrase"] = beam_lm_corr

    report = {"checkpoint": a.checkpoint, "split": a.split, "n": len(dl.dataset)}
    for name, fn in modes.items():
        r = evaluate(model, dl, tok, device, decode_fn=fn, max_print=3)
        report[name] = {k: round(v, 4) for k, v in r.items() if isinstance(v, float)}
        print(f"[{name:>15}] WER {r['wer']:.3f} | CER {r['cer']:.3f} | SentAcc {r['sent_acc']:.3f}")
        for ref, hyp in r["samples"]:
            print(f"     REF: {ref}\n     HYP: {hyp}")
        if name == "greedy":
            report["per_speaker"] = {k: {m: round(v[m], 4) for m in ("wer", "cer")}
                                     for k, v in r["per_speaker"].items()}

    # latensi & FPS (klip 3 detik @25 fps)
    T = 75
    v = torch.randn(1, T, cfg["data"]["crop"], cfg["data"]["crop"], device=device)
    l = torch.randn(1, T, 80, device=device)
    with torch.no_grad():
        for _ in range(3):
            model(v, l)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(10):
            model(v, l)
        if device.type == "cuda":
            torch.cuda.synchronize()
    lat = (time.time() - t0) / 10
    n_params = sum(p.numel() for p in model.parameters())
    report["efficiency"] = {"latency_ms_3s_clip": round(lat * 1000, 1), "model_fps": round(T / lat, 1),
                            "params_M": round(n_params / 1e6, 2),
                            "size_MB_fp32": round(n_params * 4 / 1e6, 1), "device": device.type}
    print(json.dumps(report["efficiency"]))

    out = os.path.join(os.path.dirname(a.checkpoint), f"eval_{a.split}.json")
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Laporan: {out}")


if __name__ == "__main__":
    main()
