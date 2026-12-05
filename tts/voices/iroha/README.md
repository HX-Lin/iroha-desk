# 酒寄彩叶专属 ONNX 音色制作指南

`9091` 语音服务默认会先加载轻量中文二次元女声（`feibi`）保证开箱即用；当你准备好动漫里的彩叶语音片段后，按下面 3 步即可切换为**彩叶专属 ONNX 音色**：

## 第 1 步：截取 5–10 秒彩叶干声（支持按情绪分片）

```bash
# 平静（必选，作为兜底）
uv --directory tts run python scripts/prepare_iroha_refs.py \
  --input ~/Videos/kaguya.mp4 --start 00:05:12 --duration 7 \
  --emotion neutral --text "ここに正確な日本語のセリフ" --lang jp --separate-vocals

# 开心 / 警告 / 思考（可选，9090 管家会按情绪自动切换）
uv --directory tts run python scripts/prepare_iroha_refs.py \
  --input ~/Videos/kaguya.mp4 --start 00:12:40 --duration 6 \
  --emotion happy --text "やった！" --lang jp --separate-vocals
```

> 若使用 `--separate-vocals` 去伴奏，需先安装提取依赖：`uv --directory tts sync --python 3.12 --extra extract`（仅需一次）。

## 第 2 步：导出 ONNX 模型至 `tts/models/iroha_onnx/`

- **零样本克隆方案**（直接使用 GPT-SoVITS V2ProPlus 预训练底座导出 ONNX）：
  ```bash
  uv --directory tts sync --python 3.12 --extra convert
  uv --directory tts run python scripts/convert_to_onnx.py --mode zeroshot
  ```
- **微调专属模型方案**（如果你自己或社区微调了彩叶 `.pth` + `.ckpt`）：
  ```bash
  uv --directory tts run python scripts/convert_to_onnx.py \
    --mode custom --pth /path/to/iroha.pth --ckpt /path/to/iroha.ckpt
  ```

## 第 3 步：热重载 `9091` 语音服务

```bash
curl -X POST http://127.0.0.1:9091/reload
```
