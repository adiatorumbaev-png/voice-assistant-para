"""Записывает 60 секунд твоего голоса в my_voice.wav — для загрузки в ElevenLabs (Instant Voice Clone)."""
import os
import wave

import numpy as np
import sounddevice as sd

SECONDS = 60
SR = 44100
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "my_voice.wav")

input(f"Нажми Enter и {SECONDS} секунд спокойно читай любой текст вслух...")
audio = sd.rec(SECONDS * SR, samplerate=SR, channels=1, dtype="int16")
sd.wait()
with wave.open(out, "wb") as w:
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(SR)
    w.writeframes(audio.tobytes())
print(f"Готово: {out} (громкость пика {np.abs(audio).max() / 32767:.0%})")
