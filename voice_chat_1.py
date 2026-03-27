"""
voice_chat.py — Improved version
Changes from original:
  - Smarter VAD: uses RMS energy + zero-crossing rate, pre-roll buffer to avoid clipping word starts
  - Configurable constants in one place at the top
  - Cleaner structure: each concern is its own function
  - Safer API key loading (env var with fallback)
  - Cross-platform audio playback (afplay / aplay / playsound)
  - Better logging instead of scattered print statements
"""

import os
import re
import sys
import time
import logging
import tempfile
import platform
import subprocess
from collections import deque

import numpy as np
import whisper
import sounddevice as sd
from scipy.io.wavfile import write
from TTS.api import TTS
import requests

# ─────────────────────────────────────────
# Logging
# ─────────────────────────────────────────
logging.getLogger("TTS").setLevel(logging.ERROR)
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

# ─────────────────────────────────────────
# Constants — edit here, not scattered in code
# ─────────────────────────────────────────
SAMPLE_RATE       = 16_000   # Hz
CHANNELS          = 1
FRAME_DURATION    = 0.03     # seconds per VAD frame (30 ms)
FRAME_SAMPLES     = int(SAMPLE_RATE * FRAME_DURATION)

# VAD thresholds
RMS_SPEECH        = 0.010    # minimum RMS to count as speech
RMS_SILENCE       = 0.006    # below this = silence
ZCR_MAX           = 0.40     # zero-crossing rate cap (filters hiss/fan noise)

# Timing
PRE_ROLL_FRAMES   = 8        # frames buffered before speech starts (~240 ms)
SPEECH_CONFIRM    = 3        # consecutive speech frames before recording starts
SILENCE_END_SEC   = 1.2      # seconds of silence before stopping
MAX_RECORD_SEC    = 12       # hard stop
IDLE_TIMEOUT_SEC  = 6        # give up if nothing detected

# Filtering — skip transcriptions that are probably hallucinations
MIN_VALID_CHARS   = 2
HALLUCINATION_WORDS = ["字幕", "索兰娅"]

# Paths
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
VOICE_DIR   = os.path.join(BASE_DIR, "voices")
OUTPUT_DIR  = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)
OUTPUT_WAV  = os.path.join(OUTPUT_DIR, "reply.wav")

# Voices
VOICES = {
    "1": "daughter.wav",
    "2": "son.wav",
    "3": "wife.wav",
    "4": "dave.wav",
    "5": "dad.wav",
    "6": "mom.wav",
    "7": "other.wav",
}
VOICE_KEYWORDS = {
    "女儿": "1",
    "儿子": "2",
    "老婆": "3",
    "爸爸": "5",
    "妈妈": "6",
}

# Moonshot / Kimi API
KIMI_API_KEY = os.getenv("MOONSHOT_API_KEY", "sk-LpAakRujJgFcDLN5TYA6xo6eTsqzjSH3KCmpTFQMZFvfg9AP")
KIMI_URL     = "https://api.moonshot.cn/v1/chat/completions"
KIMI_MODEL   = "moonshot-v1-8k"
KIMI_MAX_HISTORY = 10
KIMI_MAX_TOKENS  = 50

SYSTEM_PROMPT = "你是一个真人，只说一句话，不要解释，不要扩展，像聊天一样简短回答"

# ─────────────────────────────────────────
# Load models (once at startup)
# ─────────────────────────────────────────
log.info("Loading Whisper model…")
whisper_model = whisper.load_model("medium")

log.info("Loading TTS model…")
tts_model = TTS(model_name="tts_models/multilingual/multi-dataset/xtts_v2")

log.info("Models ready.")

# ─────────────────────────────────────────
# VAD helpers
# ─────────────────────────────────────────

def rms(frame: np.ndarray) -> float:
    """Root-mean-square energy of an audio frame."""
    return float(np.sqrt(np.mean(frame ** 2)))


def zero_crossing_rate(frame: np.ndarray) -> float:
    """Fraction of samples where the signal changes sign."""
    signs = np.sign(frame)
    crossings = np.sum(signs[:-1] != signs[1:])
    return crossings / max(len(frame) - 1, 1)


def is_speech_frame(frame: np.ndarray) -> bool:
    """
    A frame is speech if:
      - RMS is above the speech threshold, AND
      - Zero-crossing rate is below the noise ceiling
        (high ZCR with low RMS = hiss / fan noise)
    """
    r = rms(frame)
    if r < RMS_SPEECH:
        return False
    zcr = zero_crossing_rate(frame)
    return zcr < ZCR_MAX

# ─────────────────────────────────────────
# Recording
# ─────────────────────────────────────────

def record_utterance() -> str | None:
    """
    Listen for speech and record until silence.
    Returns path to a .wav file, or None if nothing was detected.

    Key improvements over the original:
      - Pre-roll buffer: keeps the last PRE_ROLL_FRAMES before speech onset,
        so the first syllable of a word is never clipped.
      - Speech confirmation: requires SPEECH_CONFIRM consecutive speech frames
        before committing to record, reducing false triggers.
      - Separate RMS_SPEECH / RMS_SILENCE thresholds (hysteresis) so the
        recorder doesn't flicker on and off at borderline volumes.
    """
    pre_roll   = deque(maxlen=PRE_ROLL_FRAMES)  # circular pre-speech buffer
    recording  = []
    speech_run = 0      # consecutive speech frames
    silence_s  = 0.0    # accumulated silence after speech started
    started    = False
    start_time = time.time()

    def callback(indata, frames, time_info, status):
        nonlocal speech_run, silence_s, started

        # Work with flat float32 array
        frame = indata[:, 0].astype(np.float32)
        speech = is_speech_frame(frame)

        if not started:
            pre_roll.append(frame.copy())
            if speech:
                speech_run += 1
                if speech_run >= SPEECH_CONFIRM:
                    started = True
                    recording.extend(pre_roll)  # prepend buffered frames
                    log.info("Speech detected — recording…")
            else:
                speech_run = 0
        else:
            recording.append(frame.copy())
            if rms(frame) < RMS_SILENCE:
                silence_s += FRAME_DURATION
            else:
                silence_s = 0.0

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        blocksize=FRAME_SAMPLES,
        dtype="float32",
        callback=callback,
    ):
        while True:
            time.sleep(0.05)

            if started and silence_s >= SILENCE_END_SEC:
                log.info("Silence detected — stopping.")
                break

            if not started and (time.time() - start_time) > IDLE_TIMEOUT_SEC:
                log.info("No speech in timeout window.")
                return None

            if (time.time() - start_time) > MAX_RECORD_SEC:
                log.info("Max record time reached — stopping.")
                break

    if not recording:
        return None

    audio = np.concatenate(recording)

    # Normalise to prevent clipping distortion in TTS
    peak = np.max(np.abs(audio))
    if peak > 0:
        audio = audio / peak

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    write(tmp.name, SAMPLE_RATE, audio)
    return tmp.name

# ─────────────────────────────────────────
# Transcription
# ─────────────────────────────────────────

def transcribe(wav_path: str) -> str:
    """Run Whisper on a wav file and return stripped text."""
    result = whisper_model.transcribe(
        wav_path,
        language="zh",
        initial_prompt="这是一个日常中文对话",
        fp16=False,
        temperature=0,
    )
    return result["text"].strip()


def is_valid_transcription(text: str) -> bool:
    """Return False if the transcription looks like a hallucination or is too short."""
    if len(text) < MIN_VALID_CHARS:
        return False
    valid_chars = sum(1 for c in text if "\u4e00" <= c <= "\u9fff" or c.isalpha())
    if valid_chars < MIN_VALID_CHARS:
        return False
    if any(word in text for word in HALLUCINATION_WORDS):
        return False
    return True

# ─────────────────────────────────────────
# AI response
# ─────────────────────────────────────────

def ask_kimi(text: str, history: list) -> str:
    """
    Send message to Kimi API with conversation history.
    Returns the assistant reply, or '没听清' on failure.
    """
    history.append({"role": "user", "content": text})

    payload = {
        "model": KIMI_MODEL,
        "messages": history[-KIMI_MAX_HISTORY:],
        "max_tokens": KIMI_MAX_TOKENS,
    }
    headers = {
        "Authorization": f"Bearer {KIMI_API_KEY}",
        "Content-Type": "application/json",
    }

    try:
        resp = requests.post(KIMI_URL, headers=headers, json=payload, timeout=15)
        resp.raise_for_status()
        reply = resp.json()["choices"][0]["message"]["content"]
        history.append({"role": "assistant", "content": reply})
        return reply
    except Exception as exc:
        log.warning("Kimi API error: %s", exc)
        return "没听清"

# ─────────────────────────────────────────
# Playback
# ─────────────────────────────────────────

def play_audio(path: str) -> None:
    """Play a wav file using the platform's native player."""
    system = platform.system()
    if system == "Darwin":
        subprocess.run(["afplay", path], check=False)
    elif system == "Linux":
        subprocess.run(["aplay", path], check=False)
    elif system == "Windows":
        import winsound
        winsound.PlaySound(path, winsound.SND_FILENAME)
    else:
        log.warning("Unknown platform '%s' — cannot play audio.", system)


def speak(text: str, voice_key: str) -> None:
    """Synthesise text with the selected voice and play it."""
    speaker_wav = os.path.join(VOICE_DIR, VOICES[voice_key])
    sentences = [s.strip() for s in re.split(r"[。！？!?]", text) if s.strip()]

    for sentence in sentences:
        tts_model.tts_to_file(
            text=sentence,
            file_path=OUTPUT_WAV,
            speaker_wav=speaker_wav,
            language="zh",
        )
        play_audio(OUTPUT_WAV)
        time.sleep(0.15)

# ─────────────────────────────────────────
# Main loop
# ─────────────────────────────────────────

def main() -> None:
    chat_history: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
    current_voice = "1"

    log.info("Ready — listening for speech.")

    while True:
        wav_path = record_utterance()
        if wav_path is None:
            continue

        time.sleep(0.3)  # let the mic buffer settle

        text = transcribe(wav_path)
        os.unlink(wav_path)  # clean up temp file

        if not is_valid_transcription(text):
            log.info("Skipped: %r", text)
            continue

        log.info("You said: %s", text)

        # Check for voice-switch commands first
        switched = False
        for keyword, key in VOICE_KEYWORDS.items():
            if keyword in text:
                current_voice = key
                log.info("Voice switched to: %s (%s)", keyword, VOICES[key])
                switched = True
                break
        if switched:
            continue

        # Get AI reply and speak it
        reply = ask_kimi(text, chat_history)
        reply = re.split(r"[。！？!?]", reply)[0]  # keep only the first sentence
        log.info("Reply: %s", reply)

        speak(reply, current_voice)


if __name__ == "__main__":
    main()
