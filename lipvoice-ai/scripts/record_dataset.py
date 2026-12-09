"""Perekam dataset lip reading via webcam.

Layar menampilkan kalimat dari korpus. Pengguna menggerakkan bibir (boleh tanpa suara).
Kontrol:
    SPASI : mulai / berhenti merekam
    R     : ulangi kalimat ini (hapus rekaman terakhir)
    N     : lewati kalimat
    Q/ESC : keluar
Output: data/raw/<speaker>/<speaker>_<nnnn>.mp4 + .txt (transkrip)

Contoh:
    python scripts/record_dataset.py --speaker spk01 --repeats 3
"""
import _bootstrap  # noqa: F401
import argparse
import os
import random
import time

import cv2

from lipvoice.text import load_sentences
from lipvoice.video import write_video


def next_index(folder: str, speaker: str) -> int:
    ids = [int(f.split("_")[-1].split(".")[0]) for f in os.listdir(folder)
           if f.startswith(speaker + "_") and f.endswith(".mp4")]
    return max(ids, default=-1) + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--speaker", required=True, help="ID pembicara, mis. spk01")
    ap.add_argument("--sentences", default="data/sentences_id.txt")
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--fps", type=float, default=25)
    ap.add_argument("--repeats", type=int, default=1, help="pengulangan tiap kalimat")
    ap.add_argument("--shuffle", action="store_true")
    a = ap.parse_args()

    sents = load_sentences(a.sentences) * a.repeats
    if a.shuffle:
        random.shuffle(sents)
    folder = os.path.join(a.out, a.speaker)
    os.makedirs(folder, exist_ok=True)

    cap = cv2.VideoCapture(a.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, a.fps)

    i, recording, frames, last_saved = 0, False, [], None
    t_start = 0.0
    print("Persetujuan: pastikan peserta sudah menyetujui perekaman wajahnya (informed consent).")
    while i < len(sents):
        ok, frame = cap.read()
        if not ok:
            print("Kamera tidak terbaca")
            break
        frame = cv2.flip(frame, 1)  # tampilan cermin agar nyaman
        view = frame.copy()
        h, w = view.shape[:2]
        cv2.rectangle(view, (0, 0), (w, 90), (0, 0, 0), -1)
        cv2.putText(view, f"[{i + 1}/{len(sents)}] {sents[i]}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        status = "REC  (SPASI=stop)" if recording else "SPASI=rekam  R=ulang  N=lewati  Q=keluar"
        cv2.putText(view, status, (20, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 0, 255) if recording else (200, 200, 200), 1)
        cv2.rectangle(view, (w // 2 - 160, h // 2 - 40), (w // 2 + 160, h // 2 + 220), (0, 255, 0), 1)
        if recording:
            frames.append(frame)
            cv2.circle(view, (w - 40, 45), 14, (0, 0, 255), -1)
        cv2.imshow("LIPVOICE - perekam dataset", view)
        k = cv2.waitKey(1) & 0xFF

        if k == ord(" "):
            if not recording:
                recording, frames, t_start = True, [], time.time()
            else:
                recording = False
                dur = time.time() - t_start
                if len(frames) < 8:
                    print("Terlalu pendek, ulangi.")
                    continue
                real_fps = len(frames) / max(dur, 1e-3)  # FPS webcam sesungguhnya
                idx = next_index(folder, a.speaker)
                base = os.path.join(folder, f"{a.speaker}_{idx:04d}")
                write_video(base + ".mp4", frames, fps=real_fps)
                with open(base + ".txt", "w", encoding="utf-8") as f:
                    f.write(sents[i] + "\n")
                last_saved = base
                print(f"Tersimpan {base}.mp4 ({len(frames)} frame, {real_fps:.1f} fps): {sents[i]}")
                i += 1
        elif k in (ord("r"), ord("R")) and not recording and last_saved:
            for ext in (".mp4", ".txt"):
                if os.path.exists(last_saved + ext):
                    os.remove(last_saved + ext)
            print(f"Dihapus {last_saved}, ulangi kalimat sebelumnya")
            last_saved, i = None, max(0, i - 1)
        elif k in (ord("n"), ord("N")) and not recording:
            i += 1
        elif k in (ord("q"), ord("Q"), 27):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
