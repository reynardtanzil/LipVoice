import math

import numpy as np

from lipvoice.decoding import CharNgramLM, PhraseCorrector, greedy_decode, prefix_beam_search
from lipvoice.metrics import ErrorAccumulator, cer, wer
from lipvoice.text import CharTokenizer, normalize_text


def onehot_logprobs(tok, seq, T_per_char=3, peak=0.9):
    """Buat log-prob CTC sintetis untuk teks `seq` (dengan blank di antara karakter)."""
    ids = []
    for ch in seq:
        ids += [tok.stoi[ch]] * T_per_char + [0]
    V = len(tok)
    lp = np.full((len(ids), V), (1 - peak) / (V - 1))
    lp[np.arange(len(ids)), ids] = peak
    return np.log(lp)


def test_normalize():
    assert normalize_text("Saya  ingin MINUM-air, 2 gelas!") == "saya ingin minum air dua gelas"


def test_tokenizer_roundtrip():
    tok = CharTokenizer()
    s = "terima kasih banyak"
    assert tok.decode(tok.encode(s)) == s
    assert tok.ctc_collapse([0, 5, 5, 0, 5, 3, 3]) == [5, 5, 3]


def test_metrics():
    assert wer("saya ingin minum", "saya mau minum") == 1 / 3
    assert cer("abc", "abc") == 0
    acc = ErrorAccumulator()
    acc.add("halo", "halo")
    acc.add("terima kasih", "terima kasi")
    s = acc.summary()
    assert s["sent_acc"] == 0.5 and 0 < s["cer"] < 0.1


def test_greedy_and_beam():
    tok = CharTokenizer()
    lp = onehot_logprobs(tok, "saya haus")
    txt, conf = greedy_decode(lp, tok)
    assert txt == "saya haus" and conf > 0.8
    nbest = prefix_beam_search(lp, tok, None, beam=8, alpha=0, beta=0)
    assert nbest[0][0] == "saya haus"


def test_beam_repeated_chars():
    tok = CharTokenizer()
    lp = onehot_logprobs(tok, "maaf")  # 'aa' harus dipisah blank
    assert greedy_decode(lp, tok)[0] == "maaf"
    assert prefix_beam_search(lp, tok, None, beam=8, alpha=0, beta=0)[0][0] == "maaf"


def test_lm_prefers_corpus_text():
    lm = CharNgramLM(order=4).fit(["saya ingin minum air", "saya lapar"])
    assert lm.logprob("saya ingin minu", "m") > lm.logprob("saya ingin minu", "q")
    assert math.isfinite(lm.logprob("", "s"))


def test_lm_beam_fixes_ambiguity(tmp_path):
    """Viseme ambiguity: 'b' vs 'm' hampir sama secara visual -> LM memilih kata yang masuk akal."""
    tok = CharTokenizer()
    lp = np.exp(onehot_logprobs(tok, "minum"))
    # frame pertama 'm' dibuat ambigu dengan 'b'
    m, b = tok.stoi["m"], tok.stoi["b"]
    for t in range(3):
        lp[t, b], lp[t, m] = 0.48, 0.42
    lp = np.log(lp / lp.sum(-1, keepdims=True))
    assert greedy_decode(lp, tok)[0] == "binum"
    lm = CharNgramLM(order=5).fit(["saya ingin minum", "minum air", "minum obat"] * 5)
    path = tmp_path / "lm.json"
    lm.to_json(str(path))
    lm2 = CharNgramLM.from_json(str(path))
    assert prefix_beam_search(lp, tok, lm2, beam=8, alpha=1.0, beta=0.5)[0][0] == "minum"


def test_phrase_corrector():
    pc = PhraseCorrector(["saya ingin minum air", "tolong panggil dokter"])
    assert pc.snap_sentence("saya ingn minun air")[0] == "saya ingin minum air"
    assert pc.snap_sentence("qwerty zzz") is None
    assert pc.correct_words("tolonk panggil doktr") == "tolong panggil dokter"
