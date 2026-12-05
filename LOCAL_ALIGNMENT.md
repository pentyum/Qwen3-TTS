# 本地 Qwen3-TTS 时间轴

7860 的 Base WebUI 中，合成结果下方可展开「时间轴」并导出。要处理已保存的录音，可在「音频时间轴」上传音频、填写与之相符的原文并选择语言。每段最长 180 秒。中文按汉字、英文按词返回对齐结果。模型时间格为 80 毫秒。

Gradio 的命名接口为 `/align_timeline`，输入顺序为音频、原文、语言。第一个输出是 JSON 对象，后面两个输出分别是同一份 JSON 的下载文件和 UTF-8 SRT。JSON 的 `words` 保留原文字符偏移（Unicode 码点，起点含、终点不含），`startTime` 与 `endTime` 是从音频开始计算的秒数。`sentences` 保留分句原文与起止时间。

```python
from gradio_client import Client, handle_file

client = Client("http://127.0.0.1:7860")
timeline, json_file, srt_file = client.predict(
    handle_file("speech.wav"), "现在开始观测。请注意七号天体。", "Chinese",
    api_name="/align_timeline",
)
```

本机的 `qwen-tts.service` 用 GPU 合成，`qwen-tts-aligner.service` 用 CPU 对齐。后者通过权限为 0700 的运行目录中的 Unix socket 提供服务。Gradio 仅在设置 `QWEN_ALIGNER_SOCKET` 时加载对齐控件。两项服务通过 `/etc/systemd/system/qwen-tts.service.d/forced-alignment.conf` 关联。诊断时可运行 `journalctl -u qwen-tts -u qwen-tts-aligner`。

独立的 `~/.local/share/qwen3-forced-aligner/venv` 以本机 Qwen3-TTS 环境的 Python 创建并复用现有 PyTorch，在该 venv 中安装 `qwen-asr==0.0.6` 及其依赖。模型位置由 `QWEN_ALIGNER_MODEL` 指定，本机使用官方权重修订 `c7cbfc2048c462b0d63a45797104fc9db3ad62b7`，服务离线加载。[官方模型卡](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B)


## 复现服务部署

以下命令假设 Linux 上已有可用的 `qwen-tts.service`，当前目录为本仓库，当前用户与 TTS 服务用户相同。`tts_python` 指向该服务使用的 Python。官方权重按修订号下载一次，模型驻留在服务用户的数据目录。

```bash
tts_python=/path/to/qwen-tts-env/bin/python
tts_src=$(pwd -P)
aligner_home="$HOME/.local/share/qwen3-forced-aligner"
mkdir -p "$aligner_home"
"$tts_python" -m venv --system-site-packages "$aligner_home/venv"
"$aligner_home/venv/bin/python" -m pip install qwen-asr==0.0.6
"$aligner_home/venv/bin/python" -c 'from huggingface_hub import snapshot_download; import sys; snapshot_download("Qwen/Qwen3-ForcedAligner-0.6B",revision="c7cbfc2048c462b0d63a45797104fc9db3ad62b7",local_dir=sys.argv[1],allow_patterns=["*.json","*.txt","*.safetensors"])' "$aligner_home/model"

render_unit() {
    sed -e "s|@TTS_USER@|$(id -un)|g" -e "s|@QWEN_TTS_SRC@|$tts_src|g" \
        -e "s|@ALIGNER_HOME@|$aligner_home|g" "examples/forced_alignment/systemd/$1.in"
}
sudo install -d /etc/systemd/system/qwen-tts.service.d
render_unit qwen-tts-aligner.service | sudo tee /etc/systemd/system/qwen-tts-aligner.service >/dev/null
render_unit forced-alignment.conf | sudo tee /etc/systemd/system/qwen-tts.service.d/forced-alignment.conf >/dev/null
sudo systemctl daemon-reload
sudo systemctl restart qwen-tts.service
```
