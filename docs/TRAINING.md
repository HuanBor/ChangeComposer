# Training and dataset preparation

MaskEdit and Mask2Image train independent LoRA adapters on FLUX.2 Klein **Base 9B**. Run commands from the repository root after completing the environment and base-weight setup in [../README.md](../README.md).

## Training records

Each nonempty JSONL line contains a target image, condition image and text:

```json
{"image_path":"data/maskedit/after/sample.png","control_path":"data/maskedit/before/sample.png","caption":"Add a small building region in the center background area. Keep all other regions unchanged."}
```

| Task | `image_path` target | `control_path` condition | `caption` |
| --- | --- | --- | --- |
| MaskEdit | Post-change RGB semantic mask | Pre-change RGB semantic mask | Editing instruction |
| Mask2Image | RGB remote sensing image | Matching RGB semantic mask | Image-generation prompt |

Training JSONL differs from planner JSONL: planner records use `image_path` for the source mask and `combined_prompt` for the instruction. Convert generated triplets into training records before caching.

Relative image paths resolve from the repository root, not the JSONL file's directory. Absolute paths are also supported. Use unique target basenames within each dataset cache and separate caches for different resolutions or preprocessing settings.

```bash
python -m changecomposer.data.build_control_train_jsonl \
  --metadata_jsonl data/maskedit/metadata.jsonl \
  --output_jsonl data/maskedit/train.jsonl

python -m changecomposer.data.build_mask2image_baseline_jsonl \
  --image_dir data/mask2image/images --mask_dir data/mask2image/masks \
  --output_jsonl data/mask2image/train.jsonl
```

The triplet builder expects `after_path`, `before_path` and `combined_prompt` in the metadata. The Mask2Image builder matches exact filenames and extensions; inspect its unmatched-file counts.

## Semantic palette

Use lossless RGB masks with the following palette. Resize categorical masks with nearest-neighbor interpolation.

| ID | Class | RGB |
| ---: | --- | --- |
| 0 | no_data | `(0, 0, 0)` |
| 1 | background | `(255, 255, 255)` |
| 2 | building | `(255, 0, 0)` |
| 3 | road | `(255, 255, 0)` |
| 4 | water | `(0, 0, 255)` |
| 5 | barren | `(204, 179, 224)` |
| 6 | forest | `(0, 255, 0)` |
| 7 | agriculture | `(255, 192, 128)` |
| 8 | playground | `(153, 0, 153)` |

Convert single-channel EarthVL IDs (0–8) or LoveDA IDs (0–7, with 0 ignored):

```bash
python -m changecomposer.data.convert_ids_to_rgb \
  --source loveda --input_dir data/raw_loveda_ids --output_dir data/loveda_rgb
python -m changecomposer.data.convert_ids_to_rgb \
  --source earthvl --input_dir data/raw_earthvl_ids --output_dir data/earthvl_rgb
```

Map other encodings explicitly before training. SECOND uses a different palette: its red sports-field label must not be interpreted as EarthVL building.

## Build MaskEdit triplets

Prepare the source datasets, then build component/context banks and attribute-transition priors:

```bash
python -m changecomposer.data.build_earthvl_component_context_bank \
  --loveda_mask_dir data/loveda_rgb --earthvl_mask_dir data/earthvl_rgb \
  --second_mask_dir data/second/train/label1 \
  --output_dir data/component_bank

python -m changecomposer.data.build_second_to_earthvl_attribute_transition_prior \
  --t1_dir data/second/train/label1 --t2_dir data/second/train/label2 \
  --output_dir data/transition_prior \
  --min_component_area 9 --purity_threshold 0.5 --include_water

python -m changecomposer.data.synthesize_triplets_earthvl_multi_dataset_v2 \
  --loveda_mask_dir data/loveda_rgb --earthvl_mask_dir data/earthvl_rgb \
  --component_bank_jsonl data/component_bank/components.jsonl \
  --context_bank_json data/component_bank/context_bank.json \
  --transition_prior_json data/transition_prior/second_to_earthvl_attribute_transition_prior.json \
  --output_dir data/maskedit --variants_min 3 --variants_max 3 --seed 42
```

The optional SECOND input provides playground components. Candidate checks can reject a generated edit, so the final sample count depends on the input masks and generation settings. The MaskEdit training set contains 15,769 accepted triplets; matching a dataset requires matching its source data, splits and accepted metadata as well as the random seed.

Use `changecomposer.data.synthesize_triplets_earthvl_multi_dataset_v2_sharded --help` for sharded generation and merging. Keep shard settings and source order fixed when repeating an experiment.

For Mask2Image data, `changecomposer.data.patchily_512` crops aligned 1024×1024 image/mask inputs into four 512×512 pairs. See its `--help` for input and output directories.

## Dataset configuration

| Preset | Resolution | Per-device batch | Cache |
| --- | --- | ---: | --- |
| `configs/datasets/maskedit_1024.toml` | 1024² | 1 | `cache/maskedit_1024` |
| `configs/datasets/mask2image_512.toml` | 512² | 4 | `cache/mask2image_512` |
| `configs/datasets/mask2image_1024.toml` | 1024² | 1 | `cache/mask2image_1024` |

Edit `image_jsonl_file`, `cache_directory`, resolution and batch size before caching. The public Mask2Image adapter uses the 512² training preset.

## Cache and train

Both VAE latent caches and text-embedding caches are required.

```bash
export CUDA_VISIBLE_DEVICES=0

bash scripts/train.sh maskedit cache-latents
bash scripts/train.sh maskedit cache-text
bash scripts/train.sh maskedit train --save_state

bash scripts/train.sh mask2image cache-latents
bash scripts/train.sh mask2image cache-text
bash scripts/train.sh mask2image train --save_state
```

| Setting | Default |
| --- | --- |
| LoRA rank / alpha | 64 / 1 |
| Optimizer / learning rate | AdamW8bit / 1e-4 |
| Precision | BF16 |
| Gradient checkpointing | Enabled |
| Gradient accumulation | 8 |
| Timestep sampling / loss weighting | `flux2_shift` / `none` |
| Maximum epochs | 16 |
| Checkpoint frequency | Each epoch |
| Seed | 42 |

The launcher explicitly defaults to one training process. For two-GPU training, set `CUDA_VISIBLE_DEVICES=0,1` and add `--num-processes 2`. Effective batch size equals per-device batch × process count × gradient accumulation. Worker count defaults to zero; adjust `--max_data_loader_n_workers` for your host.

For memory-saving training, add `--fp8_base --fp8_scaled --blocks_to_swap 16` and lower the per-device batch in the dataset config as needed. Record precision and offloading settings with each experiment.

## Checkpoints and overrides

`scripts/train.sh` supports `PYTHON_BIN` and `MODEL_CONFIG`. Native CLI flags override defaults:

```bash
bash scripts/train.sh maskedit train \
  --fp8_base --fp8_scaled --blocks_to_swap 16 \
  --max_train_steps 1 --output_dir outputs/train_probe --output_name maskedit_probe
```

Supplying `--max_train_steps` prevents the launcher from adding an epoch limit. Use `--save_state` to save optimizer/trainer states and `--resume` to continue from a saved state directory. Use `WANDB_API_KEY` from the environment when explicitly enabling WandB logging.

A one-step run checks execution only. Train for the intended schedule and evaluate generated samples before using an adapter for experiments.
