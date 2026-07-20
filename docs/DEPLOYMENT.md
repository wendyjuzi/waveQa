# Qwen-VL 训练与服务器部署

## 稳定接口

WaveQA 只依赖一个稳定的模型接口：输入 `BenchmarkSample`，输出 `PredictionRecord`。
已经实现两种后端：

- `HFQwenVLBackend`：单机 Hugging Face 本地推理；
- `OpenAICompatibleBackend`：调用 GPU 服务器上的 vLLM/OpenAI-compatible endpoint。

因此以后替换 Qwen2.5-VL、Qwen3-VL 或微调权重时，benchmark schema 和评测代码不需要改。

原始 ECG/ABP/Pleth/EtCO2 统一通过 Qwen 识别。先生成 short/long 两张图：

```bash
PYTHONPATH=src python scripts/render_waveform.py \
  --input waveform.json \
  --output-prefix rendered/case_001 \
  --short-window-sec 10 \
  --long-window-sec 60 \
  --theme monitor
```

两张输出图作为同一个 `BenchmarkSample.media` 传给 Qwen-VL。

## vLLM 服务示例

在 CUDA 服务器上安装与显卡匹配的 PyTorch 和 vLLM，然后启动：

```bash
vllm serve Qwen/Qwen2.5-VL-7B-Instruct \
  --host 0.0.0.0 \
  --port 8000 \
  --served-model-name qwen-vl \
  --tensor-parallel-size 1 \
  --limit-mm-per-prompt image=4 \
  --max-model-len 16384
```

客户端：

```bash
export WAVEQA_API_KEY=EMPTY
waveqa infer \
  --manifest artifacts/vitaldb_manifest.jsonl \
  --output artifacts/predictions_qwen.jsonl \
  --backend openai \
  --base-url http://GPU_SERVER:8000/v1 \
  --model qwen-vl \
  --media-root . \
  --split test
```

端口不要直接暴露到公网；使用内网、TLS gateway、鉴权、请求大小限制和去标识化日志。

## LoRA 训练

先安装训练依赖：`python -m pip install -e '.[hf]'`。如果服务器已正确安装
FlashAttention，可在训练命令中增加 `--attn-implementation flash_attention_2`；默认使用
PyTorch SDPA，降低环境耦合。

先导出 train/validation，test 永远不参与训练：

```bash
waveqa export-sft --manifest artifacts/vitaldb_manifest.jsonl \
  --output artifacts/qwen_sft_train.jsonl --split train --media-root /data/waveqa
waveqa export-sft --manifest artifacts/vitaldb_manifest.jsonl \
  --output artifacts/qwen_sft_val.jsonl --split validation --media-root /data/waveqa

python scripts/train_qwen_vl_lora.py \
  --model Qwen/Qwen2.5-VL-7B-Instruct \
  --train-jsonl artifacts/qwen_sft_train.jsonl \
  --validation-jsonl artifacts/qwen_sft_val.jsonl \
  --output-dir checkpoints/waveqa-qwen-lora \
  --freeze-vision
```

训练脚本默认冻结 vision tower，仅对语言层 attention 做 LoRA。当前 1,667 条 silver 样本规模较小，
不建议全参数微调。先验证 LoRA 相对 zero-shot 的增益，再引入 gold 监护截图和原始波形通路。

若服务器使用 vLLM LoRA serving，可按所用 vLLM 版本启用 `--enable-lora` 和
`--lora-modules waveqa=/path/to/adapter`；命令参数以服务器实际安装版本为准。

## 资源建议

- 7B LoRA：优先 24 GB 以上显存，bf16、gradient checkpointing、batch size 1；
- 长图会显著增加视觉 token，应先统一最大像素并做分辨率消融；
- TEE 多视频与波形 short/long 多图输入需要更高显存，建议离线抽帧/clip sampling；
- 记录模型 revision、依赖 lock、GPU、随机种子、数据 manifest hash 和 prompt 版本。
