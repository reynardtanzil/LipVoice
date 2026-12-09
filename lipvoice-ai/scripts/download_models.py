"""Unduh model MediaPipe Face Landmarker (.task) ke folder models/."""
import argparse
import os
import urllib.request

URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
       "face_landmarker/float16/1/face_landmarker.task")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="models/face_landmarker.task")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    if os.path.exists(a.out):
        print(f"Sudah ada: {a.out}")
    else:
        print(f"Mengunduh {URL}")
        urllib.request.urlretrieve(URL, a.out)
        print(f"Tersimpan: {a.out} ({os.path.getsize(a.out) / 1e6:.1f} MB)")
