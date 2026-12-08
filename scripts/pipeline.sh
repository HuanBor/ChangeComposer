#!/usr/bin/env bash
set -euo pipefail
if (( $# < 3 )); then
    echo "Usage: $0 INPUT_MASK OUTPUT_DIR EDIT_PROMPT [native pipeline arguments...]" >&2
    exit 2
fi
INPUT_MASK="$1"
OUTPUT_DIR="$2"
EDIT_PROMPT="$3"
shift 3
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
MODEL_CONFIG="${MODEL_CONFIG:-$SCRIPT_DIR/../configs/models.json}"
exec "$PYTHON_BIN" "$SCRIPT_DIR/../cc.py" pipeline --config "$MODEL_CONFIG" \
    --input_mask "$INPUT_MASK" --save_path "$OUTPUT_DIR" --maskedit_prompt "$EDIT_PROMPT" "$@"
