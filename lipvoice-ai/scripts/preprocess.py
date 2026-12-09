"""Video -> Mouth ROI + landmark bibir (npz) + manifest.csv.

Struktur input:
    data/raw/<speaker>/<clip>.mp4   (atau .avi/.mov/.mpg)
    data/raw/<speaker>/<clip>.txt   (transkrip satu baris)

Contoh:
    python scripts/preprocess.py
    python scripts/preprocess.py preprocess.yolo_weights=models/yolov8n-face.pt   # hybrid
"""
import _bootstrap  # noqa: F401
import argparse
import csv
import os

import numpy as np
from tqdm import tqdm

from lipvoice.config import load_config
from lipvoice.roi import FaceMouthExtractor, fill_missing
from lipvoice.text import normalize_text
from lipvoice.video import read_video

VIDEO_EXT = (".mp4", ".avi", ".mov", ".mpg", ".mkv", ".webm")


def find_clips(raw_dir: str):
    for spk in sorted(os.listdir(raw_dir)):
        d = os.path.join(raw_dir, spk)
        if not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            if f.lower().endswith(VIDEO_EXT):
                txt = os.path.join(d, os.path.splitext(f)[0] + ".txt")
                if os.path.exists(txt):
                    yield spk, os.path.join(d, f), txt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    cfg = load_config(a.config, a.overrides)
    P, pp = cfg["paths"], cfg["preprocess"]
    os.makedirs(P["processed_dir"], exist_ok=True)

    clips = list(find_clips(P["raw_dir"]))
    if not clips:
        raise SystemExit(f"Tidak ada pasangan video+txt di {P['raw_dir']}")
    rows = []
    for spk, vpath, tpath in tqdm(clips, desc="preprocess"):
        with open(tpath, encoding="utf-8") as f:
            text = normalize_text(f.readline())
        rel = os.path.join(spk, os.path.splitext(os.path.basename(vpath))[0] + ".npz")
        out = os.path.join(P["processed_dir"], rel)
        if os.path.exists(out) and not a.overwrite:
            d = np.load(out)
            rows.append([rel, spk, text, len(d["roi"]), float(d["valid_ratio"])])
            continue
        os.makedirs(os.path.dirname(out), exist_ok=True)
        frames, ts = read_video(vpath, pp["fps"])
        if not frames:
            continue
        # extractor baru per video -> timestamp mode VIDEO mulai dari 0 lagi
        ext = FaceMouthExtractor(P["face_model"], pp["roi_size"], pp["mouth_scale"], pp["clahe"],
                                 mode="video", yolo_weights=pp.get("yolo_weights"))
        rois, lms = [], []
        for fr, t in zip(frames, ts):
            r = ext.process(fr, t)
            rois.append(r.roi)
            lms.append(r.lm)
        ext.close()
        roi, lm, valid = fill_missing(rois, lms, pp["roi_size"])
        np.savez_compressed(out, roi=roi, lm=lm, text=text, valid_ratio=valid)
        rows.append([rel, spk, text, len(roi), valid])

    man = os.path.join(P["processed_dir"], "manifest.csv")
    with open(man, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "speaker", "text", "n_frames", "valid_ratio"])
        w.writerows(rows)
    low = sum(r[4] < cfg["data"]["min_valid"] for r in rows)
    print(f"Selesai: {len(rows)} klip -> {man}. Klip dengan deteksi wajah rendah: {low}")


if __name__ == "__main__":
    main()
