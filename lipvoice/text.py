"""Normalisasi teks Bahasa Indonesia & tokenizer karakter untuk CTC."""
from __future__ import annotations

import re
import unicodedata

# index 0 dicadangkan untuk CTC blank
BLANK = "<b>"
CHARS = list(" abcdefghijklmnopqrstuvwxyz'")

_NUM_WORDS = {
    "0": "nol", "1": "satu", "2": "dua", "3": "tiga", "4": "empat",
    "5": "lima", "6": "enam", "7": "tujuh", "8": "delapan", "9": "sembilan",
}


def normalize_text(text: str) -> str:
    """Huruf kecil, buang tanda baca, angka tunggal -> kata, spasi rapi."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = text.lower().replace("-", " ")
    text = re.sub(r"\d", lambda m: f" {_NUM_WORDS[m.group(0)]} ", text)
    text = re.sub(r"[^a-z' ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


class CharTokenizer:
    def __init__(self, chars: list[str] | None = None):
        self.chars = chars or CHARS
        self.itos = [BLANK] + self.chars
        self.stoi = {c: i for i, c in enumerate(self.itos)}

    @property
    def blank_id(self) -> int:
        return 0

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, text: str) -> list[int]:
        return [self.stoi[c] for c in normalize_text(text) if c in self.stoi]

    def decode(self, ids) -> str:
        return "".join(self.itos[i] for i in ids if i != 0)

    def ctc_collapse(self, ids) -> list[int]:
        out, prev = [], None
        for i in ids:
            i = int(i)
            if i != prev and i != 0:
                out.append(i)
            prev = i
        return out


def load_sentences(path: str) -> list[str]:
    """Baca korpus kalimat (abaikan baris kosong dan komentar '#')."""
    with open(path, encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip() and not ln.lstrip().startswith("#")]
