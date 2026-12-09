"""Decoder CTC + rekonstruksi kalimat berbasis konteks (tanpa dependensi torch).

- greedy_decode           : argmax per frame lalu collapse CTC.
- prefix_beam_search      : beam search CTC + language model n-gram karakter.
- CharNgramLM             : LM karakter sederhana (add-k smoothing + backoff) dari korpus.
- PhraseCorrector         : snapping ke kalimat/kata terdekat dari leksikon (mode frasa cepat).
"""
from __future__ import annotations

import json
import math
from collections import defaultdict

import numpy as np

from .metrics import edit_distance
from .text import CharTokenizer, normalize_text


def _logsumexp(*xs: float) -> float:
    m = max(xs)
    if m == -math.inf:
        return -math.inf
    return m + math.log(sum(math.exp(x - m) for x in xs))


def greedy_decode(log_probs: np.ndarray, tok: CharTokenizer) -> tuple[str, float]:
    """log_probs: (T, V). Return (teks, confidence 0..1)."""
    ids = log_probs.argmax(-1)
    text = tok.decode(tok.ctc_collapse(ids))
    probs = np.exp(log_probs.max(-1))
    non_blank = probs[ids != tok.blank_id]
    conf = float(non_blank.mean()) if len(non_blank) else 0.0
    return text, conf


class CharNgramLM:
    """LM n-gram karakter dengan interpolated backoff sederhana."""

    BOS = "^"

    def __init__(self, order: int = 5, k: float = 0.1):
        self.order, self.k = order, k
        self.counts: list[dict] = [defaultdict(lambda: defaultdict(int)) for _ in range(order)]
        self.vocab: set[str] = set()

    def fit(self, sentences):
        for s in sentences:
            s = normalize_text(s)
            if not s:
                continue
            seq = self.BOS * (self.order - 1) + s + "$"
            self.vocab.update(seq)
            for i in range(self.order - 1, len(seq)):
                for n in range(self.order):
                    ctx = seq[i - n:i]
                    self.counts[n][ctx][seq[i]] += 1
        return self

    def logprob(self, context: str, ch: str) -> float:
        context = (self.BOS * (self.order - 1) + context)[-(self.order - 1):] if self.order > 1 else ""
        V = max(1, len(self.vocab))
        p = 1.0 / V
        for n in range(self.order):  # dari unigram ke orde tertinggi
            ctx = context[len(context) - n:] if n else ""
            table = self.counts[n].get(ctx)
            if not table:
                continue
            tot = sum(table.values())
            lam = tot / (tot + 3.0)
            p = lam * (table.get(ch, 0) + self.k * p * V) / (tot + self.k * V) + (1 - lam) * p
        return math.log(max(p, 1e-12))

    def to_json(self, path: str):
        data = {"order": self.order, "k": self.k, "vocab": sorted(self.vocab),
                "counts": [{c: dict(t) for c, t in lvl.items()} for lvl in self.counts]}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)

    @classmethod
    def from_json(cls, path: str) -> "CharNgramLM":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        lm = cls(data["order"], data["k"])
        lm.vocab = set(data["vocab"])
        for n, lvl in enumerate(data["counts"]):
            for ctx, t in lvl.items():
                lm.counts[n][ctx].update(t)
        return lm


def prefix_beam_search(log_probs: np.ndarray, tok: CharTokenizer, lm: CharNgramLM | None = None,
                       beam: int = 16, alpha: float = 0.5, beta: float = 1.0,
                       prune: float = -12.0) -> list[tuple[str, float]]:
    """CTC prefix beam search dengan shallow fusion LM karakter.

    alpha: bobot LM, beta: bonus per karakter (mengimbangi LM yang suka kalimat pendek).
    Return: daftar (teks, skor) terurut menurun.
    """
    NEG = -math.inf
    lm_cache: dict[tuple, float] = {(): 0.0}

    def lm_score(prefix: tuple) -> float:
        if prefix not in lm_cache:
            prev = lm_score(prefix[:-1])
            add = beta
            if lm is not None:
                add += alpha * lm.logprob(tok.decode(prefix[:-1]), tok.itos[prefix[-1]])
            lm_cache[prefix] = prev + add
        return lm_cache[prefix]

    beams: dict[tuple, list[float]] = {(): [0.0, NEG]}  # prefix -> [log p_blank, log p_nonblank]
    for t in range(log_probs.shape[0]):
        lp = log_probs[t]
        cand = [int(c) for c in np.where(lp > prune)[0]]
        if tok.blank_id not in cand:
            cand.append(tok.blank_id)
        nxt: dict[tuple, list[float]] = defaultdict(lambda: [NEG, NEG])
        for prefix, (pb, pnb) in beams.items():
            last = prefix[-1] if prefix else None
            for c in cand:
                p = float(lp[c])
                if c == tok.blank_id:
                    e = nxt[prefix]
                    e[0] = _logsumexp(e[0], pb + p, pnb + p)
                elif c == last:
                    same = nxt[prefix]                       # "aa" tanpa blank -> tetap "a"
                    same[1] = _logsumexp(same[1], pnb + p)
                    e = nxt[prefix + (c,)]                   # "a_a" -> "aa"
                    e[1] = _logsumexp(e[1], pb + p)
                else:
                    e = nxt[prefix + (c,)]
                    e[1] = _logsumexp(e[1], pb + p, pnb + p)
        beams = dict(sorted(nxt.items(),
                            key=lambda kv: _logsumexp(*kv[1]) + lm_score(kv[0]),
                            reverse=True)[:beam])
    scored = []
    for prefix, (pb, pnb) in beams.items():
        s = _logsumexp(pb, pnb) + lm_score(prefix)
        if lm is not None:
            s += alpha * lm.logprob(tok.decode(prefix), "$")
        scored.append((tok.decode(prefix).strip(), s))
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored


class PhraseCorrector:
    """Koreksi hasil prediksi memakai leksikon.

    - snap_sentence: jika hasil cukup dekat dengan kalimat di daftar frasa (CER <= max_cer),
      kembalikan kalimat tersebut (mode komunikasi cepat).
    - correct_words: ganti tiap kata dengan kata terdekat di kosakata (jika jaraknya kecil).
    """

    def __init__(self, sentences, max_cer: float = 0.35, max_word_dist: float = 0.34):
        self.sentences = [normalize_text(s) for s in sentences if normalize_text(s)]
        self.words = sorted({w for s in self.sentences for w in s.split()})
        self.max_cer, self.max_word_dist = max_cer, max_word_dist

    def snap_sentence(self, hyp: str) -> tuple[str, float] | None:
        if not hyp or not self.sentences:
            return None
        best = min(self.sentences, key=lambda s: edit_distance(s, hyp))
        c = edit_distance(best, hyp) / max(1, len(best))
        return (best, c) if c <= self.max_cer else None

    def correct_words(self, hyp: str) -> str:
        out = []
        for w in hyp.split():
            if w in self.words or not self.words:
                out.append(w)
                continue
            best = min(self.words, key=lambda v: edit_distance(v, w))
            d = edit_distance(best, w) / max(len(best), len(w))
            out.append(best if d <= self.max_word_dist else w)
        return " ".join(out)

    def rerank(self, nbest: list[tuple[str, float]], weight: float = 2.0) -> str:
        """Pilih hipotesis n-best yang paling 'masuk akal' terhadap leksikon."""
        if not nbest:
            return ""
        def score(item):
            text, s = item
            oov = sum(w not in self.words for w in text.split()) if self.words else 0
            return s - weight * oov
        return max(nbest, key=score)[0]
