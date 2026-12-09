"""Demo real-time: webcam -> MediaPipe -> Mouth ROI -> model VSR -> kalimat -> TTS (suara).

Mode pemicu:
  ptt  : tahan/ketuk SPASI untuk mulai, SPASI lagi untuk selesai (paling andal)
  auto : mulai otomatis saat bibir bergerak, selesai setelah bibir diam ~0.7 detik
Tombol lain: C = hapus riwayat, Q/ESC = keluar.

Contoh:
    python scripts/realtime_demo.py --checkpoint runs/baseline/best.pt
    python scripts/realtime_demo.py --checkpoint runs/baseline/best.pt --trigger auto --tts pyttsx3
"""
import _bootstrap  # noqa: F401
import argparse
import collections
import os
import time

import cv2
import numpy as np

from lipvoice.config import load_config
from lipvoice.inference import LipReader
from lipvoice.roi import FaceMouthExtractor
from lipvoice.text import load_sentences
from lipvoice.tts import AsyncSpeaker, build_tts


def draw_panel(img, lines, y0=30):
    h, w = img.shape[:2]
    cv2.rectangle(img, (0, 0), (w, y0 + 28 * len(lines)), (0, 0, 0), -1)
    for i, (txt, col) in enumerate(lines):
        cv2.putText(img, txt, (15, y0 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--trigger", choices=["ptt", "auto"], default=None)
    ap.add_argument("--tts", choices=["mms", "gtts", "pyttsx3", "none"], default=None)
    ap.add_argument("--camera", type=int, default=None)
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    cfg = load_config(a.config, a.overrides)
    R, P, pp, D = cfg["realtime"], cfg["paths"], cfg["preprocess"], cfg["decode"]
    trigger = a.trigger or R["trigger"]
    backend = a.tts or R["tts_backend"]

    phrases = load_sentences(P["phrases"]) if os.path.exists(P["phrases"]) else None
    lm_path = P["lm"] if os.path.exists(P["lm"]) else None
    reader = LipReader(a.checkpoint, lm_path=lm_path, phrases=phrases, beam=D["beam"],
                       alpha=D["alpha"], beta=D["beta"], snap=D["snap"])
    speaker = None
    if backend != "none":
        print(f"Memuat TTS ({backend})...")
        speaker = AsyncSpeaker(build_tts(backend))

    ext = FaceMouthExtractor(P["face_model"], pp["roi_size"], pp["mouth_scale"], pp["clahe"],
                             mode="video", yolo_weights=pp.get("yolo_weights"))
    cap = cv2.VideoCapture(a.camera if a.camera is not None else R["camera"])
    cap.set(cv2.CAP_PROP_FPS, pp["fps"])

    fps = pp["fps"]
    pre_roll = collections.deque(maxlen=int(0.3 * fps))   # simpan 0.3 dtk sebelum mulai bicara
    mar_hist = collections.deque(maxlen=5)
    rois, lms = [], []
    recording, still_frames = False, 0
    history = collections.deque(maxlen=4)
    t_start = time.time()
    last_frame_t, frame_interval = 0.0, 1.0 / fps
    status = "Siap"

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)  # konsisten dengan perekam dataset (tampilan cermin)
        now = time.time()
        sample = now - last_frame_t >= frame_interval * 0.9  # batasi ke ~25 fps
        res = None
        if sample:
            last_frame_t = now
            res = ext.process(frame, int((now - t_start) * 1000))

        if res is not None and res.roi is not None:
            mar_hist.append(res.mar)
            motion = float(np.std(mar_hist)) if len(mar_hist) > 2 else 0.0
            if recording:
                rois.append(res.roi)
                lms.append(res.lm)
                if trigger == "auto":
                    still_frames = still_frames + 1 if motion < R["auto_start_motion"] * 0.6 else 0
                    if still_frames >= int(R["auto_silence_sec"] * fps):
                        recording = False
            else:
                pre_roll.append((res.roi, res.lm))
                if trigger == "auto" and motion > R["auto_start_motion"]:
                    recording, still_frames = True, 0
                    rois = [r for r, _ in pre_roll]
                    lms = [l for _, l in pre_roll]

            x1, y1, x2, y2 = res.face_box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0) if not recording else (0, 0, 255), 2)
            small = cv2.resize(res.roi, (128, 128))
            frame[-138:-10, -138:-10] = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)
        elif sample:
            status = "Wajah tidak terdeteksi - hadapkan wajah ke kamera"

        # selesai satu ucapan -> prediksi
        if not recording and len(rois) >= R["min_frames"]:
            t0 = time.time()
            pred = reader.predict(np.stack(rois), np.stack(lms).astype(np.float32))
            dt = (time.time() - t0) * 1000
            rois, lms = [], []
            if pred.text and pred.confidence >= R["min_confidence"]:
                history.appendleft((pred.text, pred.confidence))
                status = f"'{pred.text}' (conf {pred.confidence:.2f}, {dt:.0f} ms)"
                if speaker:
                    speaker.say(pred.text)
            else:
                status = f"Kurang yakin (conf {pred.confidence:.2f}): '{pred.raw}'. Silakan ulangi."
        elif not recording and rois:
            rois, lms = [], []

        lines = [(f"Mode: {trigger.upper()}  |  {'MEREKAM...' if recording else 'SPASI = bicara'}",
                  (0, 0, 255) if recording else (255, 255, 255)),
                 (status, (0, 255, 255))]
        lines += [(f"> {t}  ({c:.2f})", (180, 255, 180)) for t, c in history]
        draw_panel(frame, lines)
        cv2.imshow("LIPVOICE AI", frame)
        k = cv2.waitKey(1) & 0xFF
        if k == ord(" "):
            if not recording:
                recording = True
                rois = [r for r, _ in pre_roll] if trigger == "auto" else []
                lms = [l for _, l in pre_roll] if trigger == "auto" else []
                status = "Merekam..."
            else:
                recording = False
        elif k in (ord("c"), ord("C")):
            history.clear()
        elif k in (ord("q"), ord("Q"), 27):
            break

    cap.release()
    ext.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
