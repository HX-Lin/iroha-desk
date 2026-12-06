#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"

PACK_ID="iroha"
LANGUAGE="ja"
DATASET_DIR="$SCRIPT_DIR/dataset"
WORK_DIR="$SCRIPT_DIR/work"
OUT_DIR="$SCRIPT_DIR/output"
OUT_NAME="iroha_ja.onnx"
PIPER_REPO="$ROOT_DIR/third_party/piper-plus"
DAEMON_MODEL_DIR="$ROOT_DIR/daemon/models/iroha_piper"
EPOCHS="${EPOCHS:-200}"
BATCH_SIZE="${BATCH_SIZE:-16}"
BASE_LR="${BASE_LR:-1e-4}"
USE_WAVLM="${USE_WAVLM:-1}"
DRY_RUN=false

while [[ $# -gt 0 ]]; do
  case "$1" in
    --pack-id) shift; PACK_ID="${1:-$PACK_ID}" ;;
    --language) shift; LANGUAGE="${1:-$LANGUAGE}" ;;
    --dataset-dir) shift; DATASET_DIR="${1:-$DATASET_DIR}" ;;
    --work-dir) shift; WORK_DIR="${1:-$WORK_DIR}" ;;
    --out-dir) shift; OUT_DIR="${1:-$OUT_DIR}" ;;
    --out-name) shift; OUT_NAME="${1:-$OUT_NAME}" ;;
    --install-dir) shift; DAEMON_MODEL_DIR="${1:-$DAEMON_MODEL_DIR}" ;;
    --epochs) shift; EPOCHS="${1:-200}" ;;
    --batch-size) shift; BATCH_SIZE="${1:-16}" ;;
    --base-lr) shift; BASE_LR="${1:-1e-4}" ;;
    --no-wavlm) USE_WAVLM="0" ;;
    --dry-run) DRY_RUN=true ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
  shift || true
done

if [[ ! -f "$DATASET_DIR/metadata.csv" ]]; then
  echo "ERROR: $DATASET_DIR/metadata.csv not found. Run convert_minibox_dataset.py or 1_extract_dataset.py first." >&2
  exit 1
fi

echo "=== piper-plus Fine-Tuning & ONNX Export ($PACK_ID) ==="
echo "  Pack ID:    $PACK_ID"
echo "  Language:   $LANGUAGE"
echo "  Dataset:    $DATASET_DIR"
echo "  Epochs:     $EPOCHS"
echo "  Batch size: $BATCH_SIZE"
echo "  Target:     $DAEMON_MODEL_DIR/$OUT_NAME"

if $DRY_RUN; then
  echo "[dry-run] Would preprocess, align, fine-tune, export ONNX, and reload 9090."
  exit 0
fi

mkdir -p "$WORK_DIR/base" "$WORK_DIR/prepared" "$OUT_DIR" "$DAEMON_MODEL_DIR"

if [[ ! -d "$PIPER_REPO/.git" ]]; then
  git clone --depth 1 https://github.com/ayutaz/piper-plus.git "$PIPER_REPO"
fi

uv --directory "$PIPER_REPO" sync --extra train

if [[ ! -f "$WORK_DIR/base/model.ckpt" ]]; then
  curl -fL "https://huggingface.co/ayousanz/piper-plus-base/resolve/main/model.ckpt" -o "$WORK_DIR/base/model.ckpt"
fi
if [[ ! -f "$WORK_DIR/base/config.json" ]]; then
  curl -fL "https://huggingface.co/ayousanz/piper-plus-base/resolve/main/config.json" -o "$WORK_DIR/base/config.json"
fi

rm -rf "$WORK_DIR/prepared" "$WORK_DIR/aligned" "$WORK_DIR/train_logs"
mkdir -p "$WORK_DIR/prepared"

uv --directory "$PIPER_REPO" run python -m piper_train.preprocess \
  --language "$LANGUAGE" \
  --input-dir "$DATASET_DIR" \
  --output-dir "$WORK_DIR/prepared" \
  --sample-rate 22050 \
  --dataset-format ljspeech \
  --single-speaker \
  --phoneme-type openjtalk

python3 - "$WORK_DIR/prepared" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
cfg = json.loads((p / "config.json").read_text(encoding="utf-8"))
if not cfg.get("language_id_map"):
    cfg["language_id_map"] = {"ja": 0}
    (p / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
lines = []
for line in (p / "dataset.jsonl").read_text(encoding="utf-8").splitlines():
    d = json.loads(line)
    if d.get("language_id") is None:
        d["language_id"] = 0
    lines.append(json.dumps(d, ensure_ascii=False))
(p / "dataset.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
PY

uv --directory "$PIPER_REPO" run python scripts/prepare_single_speaker_finetune.py \
  --input-dir "$WORK_DIR/prepared" \
  --base-config "$WORK_DIR/base/config.json" \
  --output-dir "$WORK_DIR/aligned"

WAVLM_ARGS=(--wavlm-every-n-steps 2)
if [[ "$USE_WAVLM" == "0" ]]; then
  WAVLM_ARGS=(--no-wavlm)
fi

uv --directory "$PIPER_REPO" run python -m piper_train \
  --dataset-dir "$WORK_DIR/aligned" \
  --accelerator gpu \
  --devices 1 \
  --precision bf16-mixed \
  --batch-size "$BATCH_SIZE" \
  --base_lr "$BASE_LR" \
  --lr-scheduler cosine \
  --lr-warmup-epochs 10 \
  --ema-decay 0.999 \
  --quality medium \
  --prosody-dim 16 \
  "${WAVLM_ARGS[@]}" \
  --checkpoint-epochs 50 \
  --val-every-n-epochs 25 \
  --max_epochs "$EPOCHS" \
  --resume-from-multispeaker-checkpoint "$WORK_DIR/base/model.ckpt" \
  --default_root_dir "$WORK_DIR/train_logs"

BEST_CKPT="$WORK_DIR/train_logs/checkpoints/last.ckpt"
if [[ ! -f "$BEST_CKPT" ]]; then
  BEST_CKPT="$(ls -t "$WORK_DIR/train_logs"/checkpoints/*.ckpt 2>/dev/null | head -n 1 || true)"
fi
if [[ -z "$BEST_CKPT" || ! -f "$BEST_CKPT" ]]; then
  echo "ERROR: No checkpoint produced in $WORK_DIR/train_logs" >&2
  exit 1
fi

CUDA_VISIBLE_DEVICES="" uv --directory "$PIPER_REPO" run python -m piper_train.export_onnx \
  --no-fp16 \
  "$BEST_CKPT" \
  "$OUT_DIR/$OUT_NAME"

cp "$OUT_DIR/$OUT_NAME" "$DAEMON_MODEL_DIR/$OUT_NAME"
cp "$WORK_DIR/aligned/config.json" "$DAEMON_MODEL_DIR/config.json"
cp "$WORK_DIR/aligned/config.json" "$DAEMON_MODEL_DIR/${OUT_NAME}.json"
rm -f "$DAEMON_MODEL_DIR"/*.opt.onnx*

echo "Installed ONNX model ($PACK_ID) -> $DAEMON_MODEL_DIR/$OUT_NAME"
curl -sf -X POST http://127.0.0.1:9090/tts/reload || true
echo ""
