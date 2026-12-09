"""Text-to-Speech Bahasa Indonesia dengan beberapa backend.

- "mms"     : facebook/mms-tts-ind (VITS, Hugging Face). Offline setelah diunduh, kualitas baik.
- "gtts"    : Google TTS (butuh internet).
- "pyttsx3" : suara sistem operasi (offline, kualitas tergantung OS; pasang voice Indonesia).
"""
from __future__ import annotations

import os
import queue
import tempfile
import threading

import numpy as np


class TTSBase:
    def synth(self, text: str) -> tuple[np.ndarray, int] | None:
        raise NotImplementedError

    def speak(self, text: str):
        out = self.synth(text)
        if out is not None:
            play_audio(*out)


def play_audio(wav: np.ndarray, sr: int):
    try:
        import sounddevice as sd
        sd.play(wav.astype(np.float32), sr)
        sd.wait()
    except Exception as e:  # tidak ada device audio -> simpan file
        import scipy.io.wavfile as wf
        path = os.path.join(tempfile.gettempdir(), "lipvoice_tts.wav")
        wf.write(path, sr, (np.clip(wav, -1, 1) * 32767).astype(np.int16))
        print(f"[TTS] audio disimpan ke {path} ({e})")


class MMSTTS(TTSBase):
    def __init__(self, model_id: str = "facebook/mms-tts-ind", device: str = "cpu"):
        import torch
        from transformers import AutoTokenizer, VitsModel
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = VitsModel.from_pretrained(model_id).to(device).eval()
        self.device = device
        self.sr = self.model.config.sampling_rate

    def synth(self, text):
        if not text.strip():
            return None
        inputs = self.tok(text, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            wav = self.model(**inputs).waveform[0].cpu().numpy()
        return wav, self.sr


class GTTS(TTSBase):
    def __init__(self, lang: str = "id"):
        self.lang = lang

    def synth(self, text):
        return None

    def speak(self, text):
        from gtts import gTTS
        path = os.path.join(tempfile.gettempdir(), "lipvoice_tts.mp3")
        gTTS(text, lang=self.lang).save(path)
        try:
            from playsound import playsound
            playsound(path)
        except Exception:
            print(f"[TTS] mp3 disimpan ke {path}")


class Pyttsx3TTS(TTSBase):
    def __init__(self, rate: int = 160, voice_hint: str = "indonesia"):
        import pyttsx3
        self.engine = pyttsx3.init()
        self.engine.setProperty("rate", rate)
        for v in self.engine.getProperty("voices"):
            name = f"{v.name} {v.id} {getattr(v, 'languages', '')}".lower()
            if voice_hint in name or "id_id" in name or "id-id" in name:
                self.engine.setProperty("voice", v.id)
                break

    def synth(self, text):
        return None

    def speak(self, text):
        self.engine.say(text)
        self.engine.runAndWait()


def build_tts(backend: str = "mms", **kw) -> TTSBase:
    if backend == "mms":
        return MMSTTS(**kw)
    if backend == "gtts":
        return GTTS(**kw)
    if backend == "pyttsx3":
        return Pyttsx3TTS(**kw)
    raise ValueError(f"backend TTS tidak dikenal: {backend}")


class AsyncSpeaker:
    """Memutar TTS di thread terpisah agar loop kamera tidak tersendat."""

    def __init__(self, tts: TTSBase):
        self.tts, self.q = tts, queue.Queue()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while True:
            text = self.q.get()
            try:
                self.tts.speak(text)
            except Exception as e:
                print(f"[TTS] gagal: {e}")

    def say(self, text: str):
        self.q.put(text)
