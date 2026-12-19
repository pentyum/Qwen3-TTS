"""CPU forced alignment worker, served on a private Unix socket on Linux (systemd) or on 127.0.0.1 TCP on Windows."""
import math
import os
import re
from threading import Lock

import soundfile as sf
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from qwen_asr import Qwen3ForcedAligner
from qwen_asr.inference.utils import MAX_FORCE_ALIGN_INPUT_SECONDS

app = FastAPI(docs_url=None, redoc_url=None)
lock = Lock()
model = None
LANGUAGES = {"Chinese", "English", "Cantonese", "French", "German", "Italian",
             "Japanese", "Korean", "Portuguese", "Russian", "Spanish"}
SENTENCE_END = re.compile(r"""(?:[。！？!?；;]+|\.(?=[\s"'”’)]|$)|\n+)[”’」』"'）)]*""")


def make_timeline(text, language, duration, items):
    # Trace model tokens back to the exact supplied text, including repeated words.
    positions = [i for i, c in enumerate(text) if c.isalnum() or c == "'"]
    letters = "".join(text[i] for i in positions)
    words, cursor, last = [], 0, 0.0
    for item in items:
        token = item.text
        if not token or not letters.startswith(token, cursor):
            raise ValueError("模型返回的词与输入原文不一致")
        stop = cursor + len(token)
        start, end = item.start_time, item.end_time
        if not (math.isfinite(start) and math.isfinite(end) and 0 <= start <= end
                and start >= last and end <= duration + .081):
            raise ValueError("时间戳超出音频范围")
        words.append(dict(word=token, startTime=min(start, duration), endTime=min(end, duration),
                          startOffset=positions[cursor], endOffset=positions[stop-1]+1))
        cursor, last = stop, start
    if not words or cursor != len(positions):
        raise ValueError("原文没有可对齐的词，或返回的时间轴不完整")

    sentences, begin, index = [], 0, 0
    for stop in [m.end() for m in SENTENCE_END.finditer(text)] + [len(text)]:
        first = index
        while index < len(words) and words[index]["startOffset"] < stop:
            index += 1
        if index > first and words[index-1]["endOffset"] > stop:
            # One indivisible model token crosses this punctuation, e.g. "Hello!World".
            # Keep both pieces in one subtitle instead of assigning another word's times.
            index = first
            continue
        if index > first:
            sentences.append(dict(text=text[begin:stop].strip(), startTime=words[first]["startTime"],
                                  endTime=words[index-1]["endTime"]))
        begin = stop
    return dict(model="Qwen3-ForcedAligner-0.6B", language=language, unit="seconds", duration=duration,
                text=text, words=words, sentences=sentences)


@app.post("/align")
def align(audio: UploadFile = File(...), text: str = Form(...), language: str = Form(...)):
    global model
    text = text.strip()
    if not any(c.isalnum() for c in text):
        raise HTTPException(422, "请输入录音对应的原文")
    if language not in LANGUAGES:
        raise HTTPException(422, "请选择对齐模型支持的语言")
    try:
        with sf.SoundFile(audio.file) as f:
            duration = len(f) / f.samplerate
            if not 0 < duration <= MAX_FORCE_ALIGN_INPUT_SECONDS:
                raise ValueError(f"每段音频需大于 0 秒且不超过 {MAX_FORCE_ALIGN_INPUT_SECONDS} 秒")
            # Downmix on read; do not keep a multi-channel array during inference.
            rate = f.samplerate
            samples = f.read(dtype="float32", always_2d=True).mean(axis=1)
        with lock, torch.inference_mode():
            if model is None:
                model = Qwen3ForcedAligner.from_pretrained(os.environ["QWEN_ALIGNER_MODEL"], device_map="cpu",
                    dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True)
            items = model.align(audio=(samples, rate), text=text, language=language)[0].items
        return make_timeline(text, language, duration, items)
    except (ValueError, sf.LibsndfileError) as exc:
        raise HTTPException(422, str(exc)) from exc
