import whisper
import sounddevice as sd
from scipy.io.wavfile import write
import tempfile
import os
from TTS.api import TTS
import requests
import time
import numpy as np
import re
import logging

logging.getLogger("TTS").setLevel(logging.ERROR)

print("🧠 加载模型...")

# ===== 路径 =====
BASE_DIR = os.path.dirname(__file__)
VOICE_DIR = os.path.join(BASE_DIR, "voices")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ===== 模型 =====
model = whisper.load_model("medium")
tts = TTS(model_name="tts_models/multilingual/multi-dataset/xtts_v2")

# ===== 声音 =====
voices = {
    "1": "daughter.wav",
    "2": "son.wav",
    "3": "wife.wav",
    "4": "dave.wav",
    "5": "dad.wav",
    "6": "mom.wav",
    "7": "other.wav"
}
current_voice = "1"

# ===== 状态 =====
is_speaking = False

# ===== AI上下文 =====
chat_history = [
    {"role": "system", "content": "你是一个真人，只说一句话，不要解释，不要扩展，像聊天一样简短回答"}
]
  
fs = 16000

# ===== 🛌 低频监听（不会一直占麦）=====


# ===== 🎤 真实录音（说话才录）=====
def record_audio():
    global is_speaking
    is_speaking = True

    threshold = 0.003
    silence_limit = 1.2
    fs = 16000

    recording = []
    silence_time = 0
    started = False
    speech_duration = 0

    def callback(indata, frames, time_info, status):
        nonlocal recording, silence_time, started, speech_duration

        volume = np.abs(indata).mean()

        if volume > threshold:
            speech_duration += frames / fs

            if not started and speech_duration > 0.05:
                started = True

            if started:
                recording.append(indata.copy())
                silence_time = 0

        else:
            speech_duration = 0

            if started:
                recording.append(indata.copy())
                silence_time += frames / fs

    # 🔥 正确位置（必须在函数内）
    start_time = time.time()
    with sd.InputStream(samplerate=fs, channels=1, callback=callback):
        while True:
            time.sleep(0.1)

            if started and silence_time > silence_limit:
                break
            # 🔥 防止一直卡住
            if not started and time.time() - start_time > 5:
                is_speaking = False
                return None
    if len(recording) == 0:
        is_speaking = False
        return None

    audio = np.concatenate(recording, axis=0)

    if np.max(np.abs(audio)) > 0:
        audio = audio / np.max(np.abs(audio))

    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    write(temp_file.name, fs, audio)

    is_speaking = False
    return temp_file.name

# ===== AI =====
def ask_kimi(text):
    global chat_history

    api_key = "sk-LpAakRujJgFcDLN5TYA6xo6eTsqzjSH3KCmpTFQMZFvfg9AP"

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    chat_history.append({"role": "user", "content": text})

    data = {
        "model": "moonshot-v1-8k",
        "messages": chat_history[-10:],
        "max_tokens": 50
    }

    try:
        res = requests.post(
            "https://api.moonshot.cn/v1/chat/completions",
            headers=headers,
            json=data,
            timeout=15
        )

        result = res.json()

        if "choices" in result:
            reply = result["choices"][0]["message"]["content"]
            chat_history.append({"role": "assistant", "content": reply})
            return reply

    except Exception as e:
        print("API错误:", e)

    return "没听清"

print("🎤 已启动（低频监听模式）")

# ===== 主循环 =====
while True:

    if is_speaking:
        time.sleep(0.2)
        continue

    audio_path = record_audio()
    time.sleep(0.5)   # 🔥 等你完全说完
    if audio_path is None:
        continue

    is_speaking = True   # 🔥 开始识别，锁住麦克风
    result = model.transcribe(
    
        audio_path,
        language="zh",
        initial_prompt="这是一个日常中文对话",
        fp16=False,
        temperature=0
    )

    user_text = result["text"].strip()
    is_speaking = False   # 🔓 识别完成，解锁

    valid_chars = sum(1 for c in user_text if '\u4e00' <= c <= '\u9fff' or c.isalpha())

    if (
        len(user_text) < 2
        or valid_chars < 2
        or "字幕" in user_text
        or "索兰娅" in user_text
    ):
        continue

    print(f"\n👤 你说: {user_text}")

    # ===== 声音切换 =====
    if "女儿" in user_text:
        current_voice = "1"; continue
    if "儿子" in user_text:
        current_voice = "2"; continue
    if "老婆" in user_text:
        current_voice = "3"; continue
    if "爸爸" in user_text:
        current_voice = "5"; continue
    if "妈妈" in user_text:
        current_voice = "6"; continue

    # AI返回
    reply = ask_kimi(user_text)

    # 只保留一句
    reply = re.split('[。！？!?]', reply)[0]

    print(reply)

    speaker_path = os.path.join(VOICE_DIR, voices[current_voice])
    output_path = os.path.join(OUTPUT_DIR, "reply.wav")

    sentences = re.split('[。！？!?]', reply)

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue

        is_speaking = True

        tts.tts_to_file(
            text=sentence,
            file_path=output_path,
            speaker_wav=speaker_path,
            language="zh"
        )

        os.system(f"afplay {output_path}")

        is_speaking = False
        time.sleep(0.2)