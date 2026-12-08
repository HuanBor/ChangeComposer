---
language:
  - en
pipeline_tag: image-to-image
tags:
  - lora
  - remote-sensing
  - semantic-segmentation
  - change-detection
base_model: black-forest-labs/FLUX.2-klein-base-9B
base_model_relation: adapter
license: other
license_name: flux-non-commercial-license
license_link: LICENSE-FLUX-base-9B.md
---

# ChangeComposer

**ChangeComposer: Composing Plausible Change Events for Temporally Coherent Change Detection Data Generation** · AAAI 2027

Bo Huang, Yunpeng Bai, Wenlun Xu, Keyun Zhao, Qizhuo Han, Qingping Zheng, Ying Li

**Code and documentation:** [github.com/HuanBor/ChangeComposer](https://github.com/HuanBor/ChangeComposer)

ChangeComposer generates remote sensing change detection data through instruction-guided semantic mask editing and temporally conditioned image synthesis.

## Adapters

| File | Task | Training resolution | LoRA rank / alpha |
| --- | --- | --- | --- |
| `maskedit_1024.safetensors` | Instruction-guided semantic mask editing | 1024² | 64 / 1 |
| `mask2image_512.safetensors` | Semantic-mask-conditioned remote sensing synthesis | 512² | 64 / 1 |

Each file is approximately 316 MiB. `checksums.json` includes exact sizes, SHA-256 and selected training metadata. Verify downloaded files with `sha256sum -c SHA256SUMS`.

These are LoRA adapters for the **FLUX.2 Klein Base 9B** backbone. Prepare its DiT, all four Qwen3-8B text-encoder shards and tokenizer, together with the FLUX.2-dev VAE. Load the adapters through the ChangeComposer code to use palette repair, CGTA attention and TCM conditioning.

## Usage

Follow the repository's installation and weight instructions. Place the two adapter files in `weights/changecomposer/` and configure base-file paths in `configs/models.json`.

```bash
git clone https://github.com/HuanBor/ChangeComposer.git
cd ChangeComposer
# Complete the environment and base-weight setup described in README.md.
CUDA_VISIBLE_DEVICES=0 python cc.py pipeline \
  --plan-jsonl examples/plans.jsonl --save_path outputs/demo
```

`inference_config.json` provides the expected configuration layout. Defaults use 1024² output, 50 steps per generator, seed 42 and TCM strength 0.5, with scaled FP8 DiT weights and FP8 text encoding.

Input semantic masks use lossless EarthVL RGB colors: black=no_data, white=background, red=building, yellow=road, blue=water, light purple=barren, green=forest, peach=agriculture and purple=playground. MaskEdit raw outputs require palette repair before constructing semantic change labels; the full pipeline performs this step automatically.

## Model terms

These adapters derive from Black Forest Labs' FLUX.2 Klein Base 9B and are subject to its model terms. See `LICENSE-FLUX-base-9B.md` and `NOTICE-FLUX.txt`. The repository's code license does not replace model terms. Base components and source datasets retain their respective terms.

## Citation

```bibtex
@inproceedings{huang2027changecomposer,
  title     = {ChangeComposer: Composing Plausible Change Events for Temporally Coherent Change Detection Data Generation},
  author    = {Huang, Bo and Bai, Yunpeng and Xu, Wenlun and Zhao, Keyun and Han, Qizhuo and Zheng, Qingping and Li, Ying},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
