"""Smoke test end-to-end (data sintetis -> train -> evaluasi -> inferensi). Butuh PyTorch."""
import csv
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from lipvoice.config import load_config  # noqa: E402
from lipvoice.data import read_manifest, split_rows  # noqa: E402
from lipvoice.inference import LipReader  # noqa: E402
from lipvoice.model import build_model  # noqa: E402
from lipvoice.text import CharTokenizer  # noqa: E402
from lipvoice.trainer import fit  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def make_fake(root, n_spk=3, per=4):
    os.makedirs(root, exist_ok=True)
    rows, rng = [], np.random.default_rng(0)
    texts = ["halo", "saya haus", "terima kasih", "tolong"]
    for s in range(n_spk):
        os.makedirs(os.path.join(root, f"spk{s}"), exist_ok=True)
        for i in range(per):
            T = 30 + 5 * i
            rel = f"spk{s}/c{i}.npz"
            np.savez_compressed(os.path.join(root, rel),
                                roi=rng.integers(0, 255, (T, 96, 96), dtype=np.uint8),
                                lm=rng.normal(0, 0.3, (T, 80)).astype(np.float32),
                                text=texts[i], valid_ratio=1.0)
            rows.append([rel, f"spk{s}", texts[i], T, 1.0])
    with open(os.path.join(root, "manifest.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "speaker", "text", "n_frames", "valid_ratio"])
        w.writerows(rows)


@pytest.mark.parametrize("temporal", ["bigru", "transformer", "tcn"])
def test_end_to_end(tmp_path, temporal):
    proc = str(tmp_path / "proc")
    make_fake(proc)
    cfg = load_config(os.path.join(ROOT, "configs/default.yaml"), [
        f"paths.processed_dir={proc}", f"paths.output_dir={tmp_path / 'run'}",
        f"model.temporal={temporal}", "model.d_model=64", "model.num_layers=1",
        "model.frontend_width=16", "train.epochs=2", "train.batch_size=2",
        "train.num_workers=0", "train.warmup_epochs=1",
        "data.split.val_speakers=[spk2]"])
    rows = read_manifest(os.path.join(proc, "manifest.csv"))
    sp = split_rows(rows, cfg["data"]["split"])
    assert {r["speaker"] for r in sp["val"]} == {"spk2"}
    assert not ({r["speaker"] for r in sp["train"]} & {"spk2"})  # tidak ada leakage

    tok = CharTokenizer()
    model = build_model(cfg, len(tok))
    best = fit(model, cfg, tok, sp["train"], sp["val"], str(tmp_path / "run"), torch.device("cpu"))
    assert os.path.exists(best)

    reader = LipReader(best, device="cpu", phrases=["halo", "saya haus"], beam=4)
    d = np.load(os.path.join(proc, rows[0]["path"]))
    pred = reader.predict(d["roi"], d["lm"])
    assert isinstance(pred.text, str) and 0.0 <= pred.confidence <= 1.0
