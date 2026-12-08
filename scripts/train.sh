#!/usr/bin/env bash
set -euo pipefail
if (( $# < 2 )); then
    echo "Usage: $0 maskedit|mask2image cache-latents|cache-text|train [native arguments...]" >&2
    exit 2
fi
STAGE="$1"
ACTION="$2"
shift 2
case "$STAGE" in
    maskedit) DATASET="configs/datasets/maskedit_1024.toml" ;;
    mask2image) DATASET="configs/datasets/mask2image_512.toml" ;;
    *) echo "Unknown training stage: $STAGE" >&2; exit 2 ;;
esac
case "$ACTION" in
    cache-latents|cache-text|train) ;;
    *) echo "Unknown action: $ACTION" >&2; exit 2 ;;
esac
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."
PYTHON_BIN="${PYTHON_BIN:-python}"
MODEL_CONFIG="${MODEL_CONFIG:-configs/models.json}"
ARGS=("$ACTION" --config "$MODEL_CONFIG" --dataset_config "$DATASET")
if [[ "$ACTION" == train ]]; then
    ARGS+=(--output_dir "outputs/train/$STAGE" --output_name "$STAGE")
fi
exec "$PYTHON_BIN" cc.py "${ARGS[@]}" "$@"
