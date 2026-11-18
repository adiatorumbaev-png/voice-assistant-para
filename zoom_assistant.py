"""Голосовой ассистент для онлайн-пары (Zoom / Discord).

Слушает звук пары, пишет конспект в para_ДАТА.txt, а когда звучит имя —
отвечает коротко через виртуальный микрофон (VB-Cable).
Напечатай текст в консоли и нажми Enter — скрипт скажет его в микрофон.

Ключи кладутся в keys.txt рядом со скриптом (см. keys.example.txt).
"""
import asyncio
import base64
import datetime
import io
import os
import queue
import re
import threading
import time
import wave

import numpy as np
import requests
import sounddevice as sd
import soundcard as sc

# ---------------- настройки ----------------
NAME_PATTERNS = [r"ади[яе]т", r"адиат", r"[ао]румба"]
VOICE_MODE = "edge"            # "edge" — голос Microsoft, "gemini" — голос Gemini (на бесплатном тарифе виснет), "eleven" — твой клон в ElevenLabs
GEMINI_TTS_MODEL = "gemini-3.8-flash-lite-tts"
GEMINI_VOICE = "Charon"
# Русский мужской голос Microsoft (Dmitry) сейчас почти всегда молчит, поэтому мужской — Daulet
# (казахстанский голос, по-русски читает чисто), запасной — Svetlana
EDGE_VOICE = "kk-KZ-DauletNeural"
EDGE_VOICE_BACKUP = "ru-RU-SvetlanaNeural"
VOLUME_THRESHOLD = 0.01        # уменьши до 0.005, если речь не ловится
SILENCE_SEC = 0.8              # сколько тишины считать концом фразы
SAMPLE_RATE = 16000
# Модели пробуются по очереди: если первая перегружена (503), берётся следующая
# (lite-модели отвечают за 1–3 секунды, обычные сейчас часто перегружены)
CHAT_MODELS = ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-flash-lite-latest"]  # отвечают на вопросы
STT_MODELS = ["gemini-3.1-flash-lite", "gemini-flash-lite-latest", "gemini-3.5-flash-lite"]   # распознают речь
GEMINI_TIMEOUT = 15            # секунд ждать модель, потом пробовать следующую
MIN_STT_GAP = 2.0             # секунд между запросами распознавания (бесплатный лимит Gemini)
# -------------------------------------------

HERE = os.path.dirname(os.path.abspath(__file__))
GEMINI = "https://generativelanguage.googleapis.com/v1beta/models"


def load_keys():
    keys = {}
    path = os.path.join(HERE, "keys.txt")
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                keys[k.strip()] = v.strip()
    for k in ("GEMINI_API_KEY", "ELEVEN_API_KEY", "ELEVEN_VOICE_ID"):
        keys.setdefault(k, os.environ.get(k, ""))
    return keys


KEYS = load_keys()
LOG_PATH = os.path.join(HERE, f"para_{datetime.date.today()}.txt")
transcript = []
speaking = threading.Event()

SYSTEM_PROMPT = (
    "Ты голосовой ассистент студента Адията Орумбаева на онлайн-паре. Преподаватель знает, "
    "что вместо Адията может отвечать ассистент. Отвечай по-русски, очень коротко (1–2 предложения), "
    "естественно, от первого лица. На перекличку отвечай «Да, здесь». Если вопрос по теме — "
    "отвечай по сути, опираясь на то, что говорили на паре. Если не знаешь ответа — честно скажи, "
    "что уточнишь позже. Если спрашивают, бот ли ты или где Адият, — честно скажи, что ты его "
    "голосовой ассистент."
)


def log(line):
    stamp = datetime.datetime.now().strftime("%H:%M:%S")
    transcript.append(line)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(f"[{stamp}] {line}\n")
    print(f"[{stamp}] {line}")


def to_wav_bytes(audio):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())
    return buf.getvalue()


class RateLimited(Exception):
    pass


def gemini(models, parts, system=None, max_tokens=400):
    body = {
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {"temperature": 0.3, "maxOutputTokens": max_tokens},
    }
    if system:
        body["systemInstruction"] = {"parts": [{"text": system}]}
    limited, error = False, None
    for model in models:
        try:
            r = requests.post(
                f"{GEMINI}/{model}:generateContent",
                headers={"x-goog-api-key": KEYS["GEMINI_API_KEY"]},
                json=body,
                timeout=GEMINI_TIMEOUT,
            )
        except requests.exceptions.RequestException as e:
            error = f"{model}: {type(e).__name__}"
            continue
        if r.ok:
            cand = r.json().get("candidates") or [{}]
            return "".join(p.get("text", "") for p in cand[0].get("content", {}).get("parts", [])).strip()
        if r.status_code == 429:
            limited = True
        elif r.status_code not in (404, 500, 503):
            raise RuntimeError(f"Gemini {r.status_code}: {r.text[:300]}")
        error = f"Gemini {r.status_code}: {r.text[:200]}"
    if limited:
        raise RateLimited()
    raise RuntimeError(error)


def speech_to_text(audio):
    wav = base64.b64encode(to_wav_bytes(audio)).decode()
    text = gemini(STT_MODELS, [
        {"inline_data": {"mime_type": "audio/wav", "data": wav}},
        {"text": "Дословно расшифруй русскую речь из записи. В ней может звучать имя студента "
                 "Адият Орумбаев. Выведи только текст. "
                 "Если речи нет — выведи пустую строку."},
    ])
    return "" if text.strip(" .\"'") == "" else text


def make_answer(models=None):
    context = "\n".join(transcript[-40:])
    text = gemini(
        models or CHAT_MODELS,
        [{"text": f"Что говорили на паре:\n{context}\n\nОтветь на последнее обращение к Адияту."}],
        system=SYSTEM_PROMPT,
        max_tokens=150,
    )
    return re.sub(r"[`*_#]", "", text)   # разметку голосом не читаем


def tts_edge(text):
    import edge_tts
    import miniaudio

    async def run(voice):
        data = b""
        async for chunk in edge_tts.Communicate(text, voice).stream():
            if chunk["type"] == "audio":
                data += chunk["data"]
        return data

    # Сервис Microsoft иногда не отдаёт звук — пробуем ещё раз, потом запасной голос
    mp3 = None
    for voice in (EDGE_VOICE, EDGE_VOICE_BACKUP, EDGE_VOICE):
        try:
            mp3 = asyncio.run(run(voice))
            break
        except edge_tts.exceptions.NoAudioReceived:
            continue
    if mp3 is None:
        raise RuntimeError("edge-tts не вернул звук")
    dec = miniaudio.decode(mp3, output_format=miniaudio.SampleFormat.FLOAT32, nchannels=1, sample_rate=24000)
    return np.frombuffer(dec.samples, dtype=np.float32), 24000


def tts_gemini(text):
    r = requests.post(
        f"{GEMINI}/{GEMINI_TTS_MODEL}:generateContent",
        headers={"x-goog-api-key": KEYS["GEMINI_API_KEY"]},
        json={
            "contents": [{"parts": [{"text": text}]}],
            "generationConfig": {
                "responseModalities": ["AUDIO"],
                "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": GEMINI_VOICE}}},
            },
        },
        timeout=GEMINI_TIMEOUT,
    )
    r.raise_for_status()
    part = r.json()["candidates"][0]["content"]["parts"][0]["inlineData"]
    raw = base64.b64decode(part["data"])
    if raw[:4] == b"RIFF":
        with wave.open(io.BytesIO(raw)) as w:
            sr, raw = w.getframerate(), w.readframes(w.getnframes())
    else:
        sr = int(re.search(r"rate=(\d+)", part["mimeType"]).group(1)) if "rate=" in part["mimeType"] else 24000
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768, sr


def synthesize(text):
    """Голос по VOICE_MODE; если Gemini не ответил — запасной голос Microsoft."""
    if VOICE_MODE == "eleven":
        return tts_eleven(text)
    if VOICE_MODE == "gemini":
        try:
            return tts_gemini(text)
        except Exception as e:
            print(f"!! Голос Gemini не ответил ({type(e).__name__}), беру запасной")
            return tts_edge(text)
    return tts_edge(text)


def tts_eleven(text):
    r = requests.post(
        f"https://api.elevenlabs.io/v1/text-to-speech/{KEYS['ELEVEN_VOICE_ID']}?output_format=pcm_24000",
        headers={"xi-api-key": KEYS["ELEVEN_API_KEY"]},
        json={"text": text, "model_id": "eleven_multilingual_v2"},
        timeout=60,
    )
    r.raise_for_status()
    return np.frombuffer(r.content, dtype=np.int16).astype(np.float32) / 32768, 24000


def find_cable():
    for i, d in enumerate(sd.query_devices()):
        if "CABLE Input" in d["name"] and d["max_output_channels"] > 0:
            return i
    return None


CABLE = find_cable()


tts_cache = {}   # заранее озвученные фразы — звучат мгновенно


def split_for_speech(text):
    """Режем ответ на куски по знакам препинания: первый озвучивается быстро,
    остальные — пока звучит предыдущий."""
    parts, cur = [], ""
    for piece in re.split(r"(?<=[.!?;,—:])\s+", text):
        cur = f"{cur} {piece}".strip()
        if len(cur) >= 25:
            parts.append(cur)
            cur = ""
    if cur:
        if parts and len(cur) < 15:
            parts[-1] += " " + cur
        else:
            parts.append(cur)
    return parts


def say(text):
    if text in tts_cache:
        chunks = [text]
    elif VOICE_MODE == "eleven":
        chunks = [text]
    else:
        chunks = split_for_speech(text)
    ready = queue.Queue()

    def synth():
        for c in chunks:
            try:
                if c in tts_cache:
                    ready.put(tts_cache[c])
                else:
                    ready.put(synthesize(c))
            except Exception as e:
                print(f"!! Ошибка синтеза речи: {e}")
                break
        ready.put(None)

    threading.Thread(target=synth, daemon=True).start()
    played, sr = [], 24000
    speaking.set()
    try:
        while (item := ready.get()) is not None:
            audio, sr = item
            if not played:
                say.first_sound = time.time()
                log(f"АССИСТЕНТ: {text}")
            sd.play(audio, sr, device=CABLE)
            sd.wait()
            played.append(audio)
    finally:
        speaking.clear()
    return (np.concatenate(played), sr) if played else None


# ---------------- доказательства для отчёта ----------------
# На каждое срабатывание: скрин в момент триггера, скрин после ответа,
# запись вопроса и ответа, строка в otchet.html с временем и задержкой.
EVIDENCE_DIR = os.path.join(HERE, f"otchet_{datetime.date.today()}")
evidence = []
evidence_lock = threading.Lock()


def save_wav(path, audio, sr):
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())


def screenshot(path):
    try:
        from PIL import ImageGrab
        ImageGrab.grab(all_screens=True).save(path)
        return True
    except Exception as e:
        print(f"!! Скриншот не сохранился: {e}")
        return False


def write_report():
    import html
    rows = []
    for e in evidence:
        img = lambda f, cap: (f'<figure><a href="{f}"><img src="{f}"></a><figcaption>{cap}</figcaption></figure>'
                              if f else "")
        aud = lambda f, cap: f'<p>{cap}: <audio controls src="{f}"></audio></p>' if f else ""
        rows.append(f"""
<section>
  <h2>Срабатывание №{e['n']} — {e['heard']}</h2>
  <table>
    <tr><th>Услышано (распознано)</th><td>{html.escape(e['question'])}</td></tr>
    <tr><th>Триггер (совпадение)</th><td>«{html.escape(e['match'])}»</td></tr>
    <tr><th>Ответ ассистента</th><td>{html.escape(e.get('answer') or '— (ошибка, см. консоль)')}</td></tr>
    <tr><th>Ответ прозвучал</th><td>{e.get('spoken', '—')}</td></tr>
    <tr><th>Задержка</th><td>{e.get('delay', '—')}</td></tr>
    <tr><th>Куда шёл звук</th><td>{html.escape(e['device'])}</td></tr>
  </table>
  {aud(e.get('q_wav'), 'Запись вопроса')}{aud(e.get('a_wav'), 'Запись ответа')}
  <div class="shots">{img(e.get('shot1'), 'Момент срабатывания')}{img(e.get('shot2'), 'После ответа')}</div>
</section>""")
    page = f"""<!doctype html><meta charset="utf-8"><title>Отчёт ассистента {datetime.date.today()}</title>
<style>body{{font-family:Segoe UI,sans-serif;max-width:1100px;margin:24px auto;padding:0 16px;color:#222}}
section{{border:1px solid #ddd;border-radius:8px;padding:12px 16px;margin:16px 0}}
th{{text-align:left;padding:4px 12px 4px 0;vertical-align:top;white-space:nowrap;color:#555}}
.shots{{display:flex;gap:12px;flex-wrap:wrap}} figure{{margin:0;flex:1 1 400px}}
img{{width:100%;border:1px solid #ccc}} figcaption{{font-size:13px;color:#666}}</style>
<h1>Отчёт голосового ассистента — {datetime.date.today()}</h1>
<p>Срабатываний: {len(evidence)}. Полный конспект пары: <a href="../{os.path.basename(LOG_PATH)}">{os.path.basename(LOG_PATH)}</a></p>
{''.join(rows)}"""
    with open(os.path.join(EVIDENCE_DIR, "otchet.html"), "w", encoding="utf-8") as f:
        f.write(page)


def evidence_start(question, q_audio):
    os.makedirs(EVIDENCE_DIR, exist_ok=True)
    with evidence_lock:
        n = len(evidence) + 1
        low = question.lower()
        match = next(m.group(0) for p in NAME_PATTERNS if (m := re.search(p, low)))
        e = {"n": n, "heard": datetime.datetime.now().strftime("%H:%M:%S"), "t0": time.time(),
             "question": question, "match": match,
             "device": sd.query_devices(CABLE)["name"] if CABLE is not None else "колонки (VB-Cable не найден)"}
        evidence.append(e)
    if q_audio is not None:
        e["q_wav"] = f"{n:02d}_vopros.wav"
        save_wav(os.path.join(EVIDENCE_DIR, e["q_wav"]), q_audio, SAMPLE_RATE)
    if screenshot(os.path.join(EVIDENCE_DIR, f"{n:02d}_trigger.png")):
        e["shot1"] = f"{n:02d}_trigger.png"
    write_report()
    return e


def evidence_finish(e, answer_text, spoken):
    e["answer"] = answer_text
    if spoken:
        e["spoken"] = datetime.datetime.now().strftime("%H:%M:%S")
        first = getattr(say, "first_sound", e["t0"]) - e["t0"]
        e["delay"] = (f"{first:.1f} с от распознавания вопроса до начала ответа "
                      f"(ответ закончился через {time.time() - e['t0']:.1f} с)")
        if "filler_at" in e:
            e["delay"] = (f"первая реакция «{FILLER}» через {e['filler_at'] - e['t0']:.1f} с; "
                          + e["delay"])
        e["a_wav"] = f"{e['n']:02d}_otvet.wav"
        save_wav(os.path.join(EVIDENCE_DIR, e["a_wav"]), *spoken)
    if screenshot(os.path.join(EVIDENCE_DIR, f"{e['n']:02d}_result.png")):
        e["shot2"] = f"{e['n']:02d}_result.png"
    with evidence_lock:
        write_report()
    print(f"   [отчёт] срабатывание №{e['n']} сохранено в {EVIDENCE_DIR}")


def mentioned(text):
    low = text.lower()
    return any(re.search(p, low) for p in NAME_PATTERNS)


phrases = queue.Queue()


def recognizer():
    """Склеивает накопившиеся фразы в один запрос, чтобы не упереться в бесплатный лимит."""
    pending, last = [], 0.0
    while True:
        if not pending:
            pending.append(phrases.get())
        wait = MIN_STT_GAP - (time.time() - last)
        if wait > 0:
            time.sleep(wait)
        while not phrases.empty():
            pending.append(phrases.get())
        last = time.time()
        audio = np.concatenate(pending)
        try:
            text = speech_to_text(audio)
        except RateLimited:
            print("!! Лимит Gemini, повторю через 10 с")
            last = time.time() + 5
            continue                      # аудио остаётся в pending
        except Exception as e:
            print(f"!! Ошибка распознавания: {e}")
            pending = []
            continue
        pending = []
        if len(text) < 2:
            continue
        log(f"ПАРА: {text}")
        if mentioned(text):
            print(">> ТРИГГЕР: прозвучало имя, готовлю ответ")
            threading.Thread(target=answer, args=(text, audio), daemon=True).start()


ROLL_CALL = "Да, здесь."
FILLER = "Так, сейчас скажу."   # звучит сразу, пока готовится ответ


def race_answer():
    """Спрашиваем две модели одновременно и берём того, кто ответит первым."""
    import concurrent.futures as cf
    pool = cf.ThreadPoolExecutor(max_workers=2)
    futures = [pool.submit(lambda m=m: make_answer([m])) for m in CHAT_MODELS[:2]]
    error = None
    for f in cf.as_completed(futures):
        try:
            text = f.result()
            if text:
                pool.shutdown(wait=False)
                return text
        except Exception as e:
            error = e
    pool.shutdown(wait=False)
    if len(CHAT_MODELS) > 2:
        return make_answer(CHAT_MODELS[2:])
    raise error


def is_roll_call(question):
    """Перекличка («Адият, вы здесь?») — отвечаем сразу, без запроса к Gemini."""
    low = question.lower()
    for p in NAME_PATTERNS:
        low = re.sub(p + r"\w*", "", low)
    rest = re.sub(r"[^\w\s]", "", low).split()
    return len(rest) <= 4 and any(w in low for w in ("здесь", "тут", "присутств", "на связи", "слышно"))


def answer(question, q_audio=None):
    ev = evidence_start(question, q_audio)
    for attempt in range(3):
        try:
            if is_roll_call(question):
                text = ROLL_CALL
            else:
                if attempt == 0 and FILLER in tts_cache:
                    ev["filler_at"] = time.time()
                    threading.Thread(target=say, args=(FILLER,), daemon=True).start()
                text = race_answer()
                while speaking.is_set():      # не перебиваем «Так, сейчас скажу»
                    time.sleep(0.05)
            evidence_finish(ev, text, say(text))
            return
        except RateLimited:
            time.sleep(3)
        except Exception as e:
            print(f"!! Ошибка ответа: {e}")
            break
    else:
        print("!! Лимит Gemini — ответь сам, напечатав текст в консоли.")
    evidence_finish(ev, None, None)


def listen():
    speaker = sc.default_speaker()
    if "CABLE" in speaker.name:
        # После установки VB-Cable Windows часто делает его устройством вывода по умолчанию —
        # тогда пара не слышна ни тебе, ни скрипту
        print("!! Звук по умолчанию идёт в VB-Cable. Переключи вывод на свои колонки/наушники "
              "(значок динамика в трее). Пока слушаю первые настоящие колонки.")
        speaker = next(s for s in sc.all_speakers() if "CABLE" not in s.name)
    mic =sc.get_microphone(id=str(speaker.name), include_loopback=True)
    print(f"Слушаю звук с: {speaker.name}")
    block = int(SAMPLE_RATE * 0.25)
    phrase, silent = [], 0.0
    with mic.recorder(samplerate=SAMPLE_RATE, channels=1, blocksize=block) as rec:
        while True:
            chunk = rec.record(numframes=block).reshape(-1)
            if speaking.is_set():
                continue
            loud = np.sqrt(np.mean(chunk ** 2)) > VOLUME_THRESHOLD
            if loud:
                phrase.append(chunk)
                silent = 0.0
            elif phrase:
                phrase.append(chunk)
                silent += 0.25
                too_long = len(phrase) * 0.25 > 25
                if silent >= SILENCE_SEC or too_long:
                    audio = np.concatenate(phrase)
                    phrase, silent = [], 0.0
                    if len(audio) > SAMPLE_RATE * 0.6:
                        phrases.put(audio)


def console():
    while True:
        try:
            text = input().strip()
        except EOFError:
            return
        if text:
            threading.Thread(target=say, args=(text,), daemon=True).start()


def main():
    if not KEYS["GEMINI_API_KEY"]:
        print("Нет GEMINI_API_KEY. Создай keys.txt по образцу keys.example.txt.")
        return
    if VOICE_MODE == "eleven" and not (KEYS["ELEVEN_API_KEY"] and KEYS["ELEVEN_VOICE_ID"]):
        print("Для VOICE_MODE='eleven' нужны ELEVEN_API_KEY и ELEVEN_VOICE_ID в keys.txt.")
        return
    if CABLE is None:
        print("!! VB-Cable не найден — ответы пойдут в обычные колонки (режим проверки).")
    else:
        print("Ответы идут в микрофон «CABLE Output». Выбери его в Zoom/Discord.")
    print(f"Конспект: {LOG_PATH}\nПечатай текст + Enter, чтобы сказать его в микрофон. Ctrl+C — выход.\n")
    threading.Thread(target=console, daemon=True).start()
    threading.Thread(target=recognizer, daemon=True).start()
    try:   # прогрев: озвучиваем ответ на перекличку заранее и открываем соединения
        tts_cache[ROLL_CALL] = synthesize(ROLL_CALL)
        tts_cache[FILLER] = synthesize(FILLER)
        gemini(CHAT_MODELS, [{"text": "ok"}], max_tokens=5)
        print("Готов к паре.\n")
    except Exception as e:
        print(f"!! Прогрев не удался ({e}), работаю дальше")
    try:
        listen()
    except KeyboardInterrupt:
        print("Пока!")


if __name__ == "__main__":
    main()
