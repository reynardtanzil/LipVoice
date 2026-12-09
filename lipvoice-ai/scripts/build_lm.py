"""Bangun language model n-gram karakter dari korpus kalimat Bahasa Indonesia.

Tambahkan teks lain (mis. percakapan sehari-hari, transkrip) lewat --extra agar LM lebih kaya.

Contoh:
    python scripts/build_lm.py
    python scripts/build_lm.py --extra data/korpus_tambahan.txt --order 6
"""
import _bootstrap  # noqa: F401
import argparse
import os

from lipvoice.decoding import CharNgramLM
from lipvoice.text import load_sentences

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="data/sentences_id.txt")
    ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--order", type=int, default=5)
    ap.add_argument("--out", default="models/char_lm.json")
    a = ap.parse_args()
    sents = load_sentences(a.corpus)
    for p in a.extra:
        sents += load_sentences(p)
    lm = CharNgramLM(order=a.order).fit(sents)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    lm.to_json(a.out)
    print(f"LM orde-{a.order} dari {len(sents)} kalimat -> {a.out}")
