# Scene-Aware Change Planner

SACP turns an RGB semantic mask into a natural-language change plan. It supports insertion, removal, local expansion, local shrinkage and attribute transfer, using the EarthVL class vocabulary.

## Generate plans

```bash
export DASHSCOPE_API_KEY="YOUR_API_KEY"
python cc.py planner \
  --input_dir data/planner_masks --output_jsonl outputs/plans.jsonl \
  --model qwen3.7-plus --temperature 0.8 --max_side 512 --max_tokens 400 --num_workers 4
```

`--base_url` and `--model` select an OpenAI-compatible vision endpoint. Images are converted to RGB and resized with nearest-neighbor interpolation before transmission. The API receives the semantic mask and the planning prompt. Configure access and quotas with the selected provider.

| Option | CLI default | Example above |
| --- | --- | --- |
| Base URL | `https://dashscope.aliyuncs.com/compatible-mode/v1` | same |
| Model | `qwen3.7-plus` | same |
| Temperature | 0.8 | 0.8 |
| Maximum output tokens | 180 | 400 |
| Maximum image side | 768 | 512 |
| Concurrent workers | 4 | 4 |

The prompt requests 2–4 atomic changes and preservation of unaffected regions. Text checks require an accepted instruction prefix and the preservation clause. `valid_format` describes this format check; review generated plans when semantic or geographic validity matters.

## Output format

Each JSONL line describes one source mask:

```json
{"id":"sample","image_path":"data/planner_masks/sample.png","instruction":"Add a small building region in the center background area. Keep all other regions unchanged.","combined_prompt":"Add a small building region in the center background area. Keep all other regions unchanged.","model":"qwen3.7-plus","valid_format":true}
```

Generated records also include `request_settings` with temperature, token limit, input-size limit and a SHA-256 of the planning prompt. API keys are read from the environment or CLI and are not written to the plan file.

## Run MaskEdit or the full pipeline

```bash
python cc.py maskedit-batch \
  --jsonl outputs/plans.jsonl --save_path outputs/edited_masks --devices cuda:0

python cc.py pipeline \
  --plan-jsonl outputs/plans.jsonl --plan-id sample --save_path outputs/sample
```

The pipeline selector accepts exactly one plan and rejects a record explicitly marked `valid_format=false`. When using batch execution, inspect or remove invalid records saved with `--save_invalid` first. Relative source-image paths are interpreted from the repository root.

## Resume and reproducibility

Existing source paths in the output JSONL are skipped on resume. `--overwrite` regenerates the plan file. API exceptions use bounded retries; invalid text is discarded unless `--save_invalid` is enabled. Concurrent requests are saved in completion order.

Keep the exact plan file and row order when repeating downstream generation. Online planning is stochastic and does not set a planner seed or fixed service revision. Batch MaskEdit derives sampling seeds from `(seed + jsonl_index) mod 2^32`, so changing row order changes those seeds. A saved plan can be replayed without an API request.
