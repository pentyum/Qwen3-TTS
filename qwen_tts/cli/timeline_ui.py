"""Optional Gradio export backed by a local Qwen3-ForcedAligner worker."""
import io
import json
import os
from pathlib import Path

import gradio as gr
import httpx
import soundfile as sf
from gradio.processing_utils import save_bytes_to_cache


def srt_stamp(seconds):
    ms = round(1000 * seconds)
    minutes, ms = divmod(ms, 60000)
    hours, minutes = divmod(minutes, 60)
    secs, ms = divmod(ms, 1000)
    return f"{hours:02}:{minutes:02}:{secs:02},{ms:03}"


def bind_export(audio, text, language, *, api_name=None):
    with gr.Accordion("时间轴 · Qwen3-ForcedAligner", open=bool(api_name)):
        button = gr.Button("对齐并导出时间轴")
        with gr.Row():
            json_out = gr.File(label="字词时间轴 JSON")
            srt_out = gr.File(label="分句字幕 SRT")
        preview = gr.JSON(label="时间轴（秒）", open=False)

    def export(recording, transcript, lang):
        if recording is None or not transcript or not transcript.strip():
            raise gr.Error("请选择音频并填写录音对应的原文")
        if lang == "Auto":
            # In the synthesis UI Auto is useful for Chinese/English; other languages can be selected explicitly.
            lang = "Chinese" if any("\u3400" <= c <= "\u9fff" for c in transcript) else "English"
        if isinstance(recording, (str, Path)):
            stream = open(recording, "rb")
        else:
            sr, samples = recording
            stream = io.BytesIO()
            sf.write(stream, samples, sr, format="WAV", subtype="PCM_16")
            stream.seek(0)
        # Linux/systemd 走 Unix socket（QWEN_ALIGNER_SOCKET）；Windows 等无 systemd 环境走本机 TCP（QWEN_ALIGNER_URL）
        url = os.environ.get("QWEN_ALIGNER_URL")
        if url:
            transport = httpx.HTTPTransport()
            endpoint = url.rstrip("/") + "/align"
        else:
            transport = httpx.HTTPTransport(uds=os.environ["QWEN_ALIGNER_SOCKET"])
            endpoint = "http://localhost/align"
        with stream, httpx.Client(transport=transport, timeout=300) as client:
            result = client.post(endpoint, files={"audio": ("speech.wav", stream, "audio/wav")},
                                 data={"text": transcript, "language": lang})
        if not result.is_success:
            raise gr.Error(result.json()["detail"] if result.status_code == 422 else "对齐服务出错，请查看服务日志")
        timeline = result.json()
        srt = "\n\n".join(f"{i}\n{srt_stamp(s['startTime'])} --> {srt_stamp(s['endTime'])}\n{s['text']}"
                           for i, s in enumerate(timeline["sentences"], 1)) + "\n"
        document = json.dumps(timeline, ensure_ascii=False, indent=2).encode()
        return (timeline, save_bytes_to_cache(document, "timeline.json", json_out.GRADIO_CACHE),
                save_bytes_to_cache(srt.encode(), "timeline.srt", srt_out.GRADIO_CACHE))

    button.click(export, [audio, text, language], [preview, json_out, srt_out], api_name=api_name, api_visibility="public" if api_name else "private",
                 concurrency_limit=1, concurrency_id="forced-alignment")


def standalone():
    with gr.Tab("音频时间轴"):
        audio = gr.Audio(label="待对齐的录音", type="filepath", format="wav", sources=["upload"])
        text = gr.Textbox(label="录音原文", lines=3)
        language = gr.Dropdown(label="原文语言", choices=["Chinese", "English", "Cantonese", "French", "German",
                               "Italian", "Japanese", "Korean", "Portuguese", "Russian", "Spanish"], value="Chinese")
        bind_export(audio, text, language, api_name="align_timeline")
