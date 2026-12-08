<div align="center">

<h1>ChangeComposer</h1>
<h3>Composing Plausible Change Events for<br>Temporally Coherent Change Detection Data Generation</h3>

<p><strong>AAAI 2027</strong></p>

<p>
Bo Huang &nbsp;·&nbsp; Yunpeng Bai &nbsp;·&nbsp; Wenlun Xu &nbsp;·&nbsp; Keyun Zhao<br>
Qizhuo Han &nbsp;·&nbsp; Qingping Zheng &nbsp;·&nbsp; Ying Li
</p>

<p>
<a href="#citation"><img src="https://img.shields.io/badge/AAAI-2027-6D5AE6?style=flat-square" alt="AAAI 2027"></a>
<img src="https://img.shields.io/badge/Python-3.10-3776AB?style=flat-square" alt="Python 3.10">
<img src="https://img.shields.io/badge/PyTorch-2.10-EE4C2C?style=flat-square" alt="PyTorch 2.10">
<img src="https://img.shields.io/badge/Backbone-FLUX.2_Klein_9B-333333?style=flat-square" alt="FLUX.2 Klein 9B">
</p>

<p>
<a href="#citation">Publication</a> &nbsp;|&nbsp;
<a href="#quick-start">Quick Start</a> &nbsp;|&nbsp;
<a href="#inference">Inference</a> &nbsp;|&nbsp;
<a href="#training">Training</a> &nbsp;|&nbsp;
<a href="#citation">Citation</a> &nbsp;|&nbsp;
<a href="README.zh-CN.md">简体中文</a>
</p>

</div>

**ChangeComposer** is a two-stage framework for generating semantically plausible and temporally coherent remote sensing change detection data. Starting from a semantic mask, it plans and executes land-cover changes, then synthesizes bi-temporal images together with aligned semantic masks and change labels.

## Framework

<p align="center">
<a href="docs/ChangeComposer_Framework.pdf"><img src="docs/assets/framework.png" alt="ChangeComposer framework: scene-aware change planning and mask editing in Stage I; mask-conditioned image synthesis with CGTA and TCM in Stage II." width="100%"></a>
</p>
<p align="center"><em>Overview of ChangeComposer. Click the figure to view the full-resolution PDF.</em></p>

- **Scene-aware change planning.** SACP reasons about scene composition and spatial context to propose five types of change: insertion, removal, expansion, shrinkage, and attribute transfer.
- **Instruction-guided mask editing.** MaskEdit translates natural-language change instructions into post-change semantic layouts.
- **Temporally coherent image synthesis.** Mask2Image combines Change-Gated Cross-Temporal Token Attention (CGTA) and Temporal Consistency Modulation (TCM) to control cross-temporal conditioning.
- **Paired images and labels.** Generate before/after imagery, semantic masks, change maps, and sampling metadata in one pipeline.

## Installation

```bash
git clone https://github.com/HuanBor/ChangeComposer.git
cd ChangeComposer

conda create -n changecomposer python=3.10 -y
conda activate changecomposer

python -m pip install torch==2.10.0 torchvision==0.25.0 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

Run the following commands from the repository root. Both `python cc.py` and the installed `changecomposer` command are supported. Inference uses PyTorch attention; FlashAttention, SageAttention, and xFormers are optional.

## Model Weights

**ChangeComposer checkpoints on Hugging Face: coming soon.** Download the base model files below and place the MaskEdit and Mask2Image adapters in the indicated locations.

| Component | Model / file | Location |
| :--- | :--- | :--- |
| Diffusion backbone | [FLUX.2 Klein Base 9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B) | `weights/base/flux-2-klein-base-9b.safetensors` |
| Text encoder | All four text-encoder shards from the same model | `weights/base/text_encoder/` |
| Tokenizer | Tokenizer from the same model | `weights/base/tokenizer/` |
| VAE | `ae.safetensors` from [FLUX.2-dev](https://huggingface.co/black-forest-labs/FLUX.2-dev) | `weights/base/ae.safetensors` |
| MaskEdit LoRA | `maskedit_1024.safetensors` | `weights/changecomposer/` |
| Mask2Image LoRA | `mask2image_512.safetensors` | `weights/changecomposer/` |

Download the base files with:

```bash
hf auth login
python scripts/download_weights.py --base
```

Detailed file sizes, checksums, and configuration are listed in [the weight guide](docs/WEIGHTS.md).

The downloader uses fixed model revisions and includes all four text-encoder shards and the tokenizer. Keep the shard filenames unchanged. Model access is subject to the providers' terms.

Model paths and default settings are configured in [configs/models.json](configs/models.json). After preparing all weights, check the setup:

```bash
python cc.py doctor
```

<details>
<summary><strong>Using a custom weight location</strong></summary>

Copy `configs/models.json`, update its `paths` entries, and pass the configuration to any model command:

```bash
python cc.py pipeline --config configs/models.local.json \
  --plan-jsonl examples/plans.jsonl --save_path outputs/demo
```

Relative model paths in a configuration stored under `configs/` resolve from the repository root. The adapters require the **Base 9B** backbone.

</details>

## Quick Start

Generate a complete image pair using the included semantic mask and example change plan:

```bash
export CUDA_VISIBLE_DEVICES=0

python cc.py pipeline \
  --plan-jsonl examples/plans.jsonl \
  --plan-id mask_before \
  --save_path outputs/demo
```

This runs **MaskEdit → palette repair → Mask2Image before/after generation**, with CGTA/TCM enabled. The default settings are:

| Output size | Sampling steps | Seed | TCM strength | Precision |
| :---: | :---: | :---: | :---: | :---: |
| 1024 × 1024 | 50 per generation | 42 | 0.5 | Scaled FP8 DiT + FP8 text encoder |

To provide your own mask and instruction:

```bash
python cc.py pipeline \
  --input_mask examples/mask_before.png \
  --maskedit_prompt "Add a small building region in the center background area. Keep all other regions unchanged." \
  --save_path outputs/custom
```

<details>
<summary><strong>Output files</strong></summary>

```text
outputs/demo/
├── masks/
│   ├── before/            # Pre-change semantic masks
│   ├── after_raw/         # Raw MaskEdit outputs
│   ├── after/             # Palette-repaired semantic masks
│   ├── change/            # Colored semantic change maps
│   └── change_binary/     # Binary labels: unchanged=0, changed=255
├── images/
│   ├── before/            # Pre-change images
│   └── after/             # Post-change images
├── comparison_*.png
├── palette_report_*.json
└── pipeline_manifest_*.json
```

Manifests record the prompts, seeds, checkpoints, and generation settings. Use `--overwrite` to replace existing outputs.

</details>

## Inference

### 1. Scene Planner

Generate scene-aware change instructions from a directory of RGB semantic masks:

```bash
export DASHSCOPE_API_KEY="YOUR_API_KEY"

python cc.py planner \
  --input_dir data/planner_masks \
  --output_jsonl outputs/plans.jsonl \
  --model qwen3.7-plus \
  --temperature 0.8 --max_side 512 --max_tokens 400 --num_workers 4
```

Set `--base_url` and `--model` to use another OpenAI-compatible vision endpoint. Each JSONL record contains the source `image_path` and its `combined_prompt`. Save the plan file to reuse the same instructions in later runs. The quick-start example uses a saved plan and does not require an API key. See [the planner guide](docs/PLANNER.md) for output formats and replay.

### 2. MaskEdit

Edit a single semantic mask:

```bash
python cc.py maskedit \
  --control_image_path examples/mask_before.png \
  --prompt "Add a small building region in the center background area. Keep all other regions unchanged." \
  --save_path outputs/maskedit
```

Execute a batch of saved plans:

```bash
python cc.py maskedit-batch \
  --jsonl outputs/plans.jsonl \
  --save_path outputs/maskedit_batch \
  --devices cuda:0
```

Standalone MaskEdit produces raw RGB masks. Before using them as semantic labels, apply palette mapping with `python -m changecomposer.data.map_mask_to_earthvl_palette --help`. The complete pipeline performs source-aware palette repair automatically.

### 3. Mask2Image

Synthesize one remote sensing image from a semantic mask:

```bash
python cc.py mask2image \
  --control_image_path examples/mask_before.png \
  --save_path outputs/mask2image
```

### 4. Bi-temporal Image Generation

For an existing pair of semantic masks, place matching filenames under `before/` and `after/`:

```text
data/mask_pairs/
├── before/sample.png
└── after/sample.png
```

Generate temporally conditioned image pairs:

```bash
python cc.py mask2image-pairs \
  --masks_dir data/mask_pairs \
  --save_path outputs/image_pairs \
  --before_image_attention_weight 0.5
```

Use `--before_mask2image_prompt` and `--mask2image_prompt` in the complete pipeline to specify different environmental conditions for the two images.

<details>
<summary><strong>Input palette and generation controls</strong></summary>

Input masks must be lossless RGB images in the EarthVL label space. Resize categorical masks with nearest-neighbor interpolation.

| Class | RGB | Class | RGB |
| :--- | :--- | :--- | :--- |
| No data | `(0, 0, 0)` | Barren | `(204, 179, 224)` |
| Background | `(255, 255, 255)` | Forest | `(0, 255, 0)` |
| Building | `(255, 0, 0)` | Agriculture | `(255, 192, 128)` |
| Road | `(255, 255, 0)` | Playground | `(153, 0, 153)` |
| Water | `(0, 0, 255)` | | |

- `--seed` fixes sampling seeds; manifests preserve the values used.
- `--image_size HEIGHT WIDTH` changes the output resolution.
- `--before_image_attention_weight` controls TCM strength in the complete pipeline and paired generation.
- `--blocks_to_swap` enables CPU offloading. Disable `fp8_scaled` and `fp8_text_encoder` in a configuration copy to use BF16 weights.
- `--dry-run` prints a launch command without loading models; `COMMAND --help` lists the full options.

For a short execution check, append `--image_size 512 512 --maskedit_infer_steps 4 --mask2image_infer_steps 4` to a complete-pipeline command. Use the default 50-step setting for image generation.

</details>

## Training

Train separate LoRA adapters for MaskEdit and Mask2Image. Each JSONL record uses `image_path` for the target, `control_path` for the condition, and `caption` for the text:

| Task | Target | Condition | Text |
| :--- | :--- | :--- | :--- |
| MaskEdit | Post-change semantic mask | Pre-change semantic mask | Editing instruction |
| Mask2Image | Remote sensing image | Semantic mask | Image-generation prompt |

Prepare `data/maskedit/train.jsonl` and `data/mask2image/train.jsonl`, then cache the latents and text embeddings before training:

```bash
# MaskEdit
bash scripts/train.sh maskedit cache-latents
bash scripts/train.sh maskedit cache-text
bash scripts/train.sh maskedit train --save_state

# Mask2Image
bash scripts/train.sh mask2image cache-latents
bash scripts/train.sh mask2image cache-text
bash scripts/train.sh mask2image train --save_state
```

| Setting | MaskEdit | Mask2Image |
| :--- | :---: | :---: |
| Training resolution | 1024 × 1024 | 512 × 512 |
| Batch size per device | 1 | 4 |
| LoRA rank / alpha | 64 / 1 | 64 / 1 |
| Learning rate | 1e-4 | 1e-4 |
| Optimizer | AdamW8bit | AdamW8bit |
| Precision | BF16 | BF16 |
| Gradient accumulation | 8 | 8 |
| Maximum epochs | 16 | 16 |

Edit the dataset presets in [configs/datasets](configs/datasets) to match your data. For two-GPU training, select two visible devices and add `--num-processes 2`. Memory-saving training options include `--fp8_base --fp8_scaled --blocks_to_swap 16`; reduce the batch size in the dataset config as needed. Dataset construction and JSONL examples are described in [the training guide](docs/TRAINING.md).

## Acknowledgements

We thank the developers and contributors of [FLUX.2](https://github.com/black-forest-labs/flux2), [Musubi Tuner](https://github.com/kohya-ss/musubi-tuner), [Qwen](https://github.com/QwenLM), and the Hugging Face [Transformers](https://github.com/huggingface/transformers), [Diffusers](https://github.com/huggingface/diffusers), and [Accelerate](https://github.com/huggingface/accelerate) libraries for their open models and tools. We also thank the dataset creators whose work supports remote sensing research.

## License

ChangeComposer-specific code is licensed under [Apache-2.0](LICENSE). Bundled components and model weights retain their respective terms; see [NOTICE.md](NOTICE.md) and [LICENSES](LICENSES).

## Citation

If you find ChangeComposer useful in your research, please cite:

```bibtex
@inproceedings{huang2027changecomposer,
  title     = {ChangeComposer: Composing Plausible Change Events for Temporally Coherent Change Detection Data Generation},
  author    = {Huang, Bo and Bai, Yunpeng and Xu, Wenlun and Zhao, Keyun and Han, Qizhuo and Zheng, Qingping and Li, Ying},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
