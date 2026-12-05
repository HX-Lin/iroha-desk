# 方案 3：酒寄彩叶专属单说话人 Piper-Plus `.onnx` 微调与导出

`9090` 管家已内置 `piper-plus`（MB-iSTFT-VITS2 轻量 ONNX 引擎）：
- 当 `daemon/models/iroha_piper/iroha_ja.onnx` 存在时自动加载**彩叶专属模型**。
- 在你完成微调前，自动使用 37.8 MB 的日语二次元女声（`tsukuyomi-chan-6lang-fp16.onnx`）作为超轻兜底（0 显存、CPU 延迟极低）。

## 制作彩叶专属 `.onnx` 的两步命令

### 第 1 步：从动漫视频/音频切片生成数据集

```bash
chmod +x tts/piper_iroha/1_extract_dataset.py tts/piper_iroha/2_train_and_export.sh

# 如需自动去伴奏与自动日语识别，可加上 --separate-vocals --transcribe
uv --directory daemon run python ../tts/piper_iroha/1_extract_dataset.py \
  --input ~/Downloads/你的彩叶音频或视频.mp4
```

检查/校对生成的 `tts/piper_iroha/dataset/metadata.csv`（每行格式：`iroha_0001.wav|日文台词`）。

### 第 2 步：RTX 4080 SUPER 微调并导出 `.onnx` 自动热更新

```bash
./tts/piper_iroha/2_train_and_export.sh --epochs 1000 --batch-size 16
```

完成后会自动将 `iroha_ja.onnx` 与 `config.json` 部署到 `daemon/models/iroha_piper/` 并热重载 `http://127.0.0.1:9090/tts/reload`。
