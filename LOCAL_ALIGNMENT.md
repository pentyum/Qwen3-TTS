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

## Windows 本地运行（TCP 模式）

Windows 没有 systemd 与 Unix socket，对齐服务改为监听本机 TCP 端口，由 `QWEN_ALIGNER_URL` 告诉 Gradio 地址。
`qwen-asr==0.0.6` 可以直接装在 Qwen3-TTS 所在环境：其元数据要求 `transformers==4.57.6`，与 WebUI 锁定的 `4.57.3` 同环境时保留 `4.57.3` 实测也能正常对齐，不必单独建 venv。

```powershell
# 1. 安装对齐依赖与模型（模型只需 *.json / *.txt / *.safetensors，可用 Hugging Face 或镜像下载）
pip install qwen-asr==0.0.6
huggingface-cli download Qwen/Qwen3-ForcedAligner-0.6B --revision c7cbfc2048c462b0d63a45797104fc9db3ad62b7 `
  --local-dir D:\models\Qwen3-ForcedAligner-0.6B --include "*.json" "*.txt" "*.safetensors"

# 2. 终端 A：CPU 对齐服务（模型首次请求时加载）
$env:QWEN_ALIGNER_MODEL = "D:\models\Qwen3-ForcedAligner-0.6B"
$env:CUDA_VISIBLE_DEVICES = ""   # 只用 CPU，不占 WebUI 的显存
cd <仓库路径>\qwen_tts\cli
python -m uvicorn alignment_worker:app --host 127.0.0.1 --port 7861 --no-access-log

# 3. 终端 B：WebUI（设置 QWEN_ALIGNER_URL 后加载时间轴 / 分句字幕控件）
$env:QWEN_ALIGNER_URL = "http://127.0.0.1:7861"
qwen-tts-demo Qwen/Qwen3-TTS-12Hz-1.7B-Base --device cuda:0 --no-flash-attn   # Windows 没有 flash-attn
```

设置 `QWEN_ALIGNER_URL` 时，`timeline_ui.py` 直接向 `<QWEN_ALIGNER_URL>/align` 发请求，不使用 Unix socket；
未设置时仍按上文 `QWEN_ALIGNER_SOCKET` 的方式工作。对齐服务不做鉴权，`QWEN_ALIGNER_URL` 与 `--host` 都只应使用本机回环地址。
