"""Metrik evaluasi: WER, CER, sentence accuracy."""
from __future__ import annotations


def edit_distance(a, b) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(ref: str, hyp: str) -> float:
    return edit_distance(ref, hyp) / max(1, len(ref))


def wer(ref: str, hyp: str) -> float:
    r = ref.split()
    return edit_distance(r, hyp.split()) / max(1, len(r))


class ErrorAccumulator:
    """Menjumlahkan error secara korpus (bukan rata-rata per kalimat)."""

    def __init__(self):
        self.char_err = self.char_tot = self.word_err = self.word_tot = 0
        self.sent_ok = self.n = 0

    def add(self, ref: str, hyp: str):
        self.char_err += edit_distance(ref, hyp)
        self.char_tot += max(1, len(ref))
        rw = ref.split()
        self.word_err += edit_distance(rw, hyp.split())
        self.word_tot += max(1, len(rw))
        self.sent_ok += int(ref.strip() == hyp.strip())
        self.n += 1

    def summary(self) -> dict:
        return {
            "cer": self.char_err / max(1, self.char_tot),
            "wer": self.word_err / max(1, self.word_tot),
            "sent_acc": self.sent_ok / max(1, self.n),
            "n": self.n,
        }
