# Model weights

## ChangeComposer adapters

Hugging Face adapter download links are coming soon. The loaders, configuration and export scripts use these public filenames:

| File | Size (bytes) | SHA-256 |
| --- | ---: | --- |
| `maskedit_1024.safetensors` | 331,392,416 | `741fbd9cf18542415f49bbafa5aee6a499c531b8b4f2f2c195944a46919b8e6b` |
| `mask2image_512.safetensors` | 331,392,408 | `1b8b354041ad0b02ae6b11225dc948c50fee4f08ccd162bade65c229ade91679` |

Each file is approximately 316 MiB. Place both in `weights/changecomposer/`. These are rank-64, alpha-1 LoRA adapters for **FLUX.2 Klein Base 9B**. They require the compatible base model and are loaded through ChangeComposer's inference code. [weight_manifest.json](weight_manifest.json) records checksums and training metadata.

## Base components

| Role | Repository | Pinned revision | Files |
| --- | --- | --- | --- |
| DiT | `black-forest-labs/FLUX.2-klein-base-9B` | `32773329fbe7e81a90ef971740e8ba4b0364ecf3` | `flux-2-klein-base-9b.safetensors` |
| Qwen3-8B text encoder | same | same | All four `text_encoder/model-0000X-of-00004.safetensors` shards |
| Tokenizer | same | same | Complete `tokenizer/` directory |
| VAE | `black-forest-labs/FLUX.2-dev` | `26afe3a78bb242c0a8bb181dcc8937bb16e5c66c` | `ae.safetensors` |

```bash
hf auth login
python scripts/download_weights.py --base
```

The downloader places these files under `weights/base/`. Model access depends on the provider's access settings and terms. All text-encoder shards are required; preserve their filenames because the loader discovers subsequent shards from the first filename.

The distilled Klein model, Base 4B model and FLUX.2-dev DiT are not compatible replacements for the Base 9B backbone. The Scene Planner uses a hosted vision API and does not require a local planner checkpoint.

## Paths and offline inference

[../configs/models.json](../configs/models.json) defines all model paths. Paths in a configuration under `configs/` resolve relative to the repository root. Copy this configuration to use a different model location, then pass `--config` to the launcher.

```bash
python cc.py doctor
python cc.py pipeline --plan-jsonl examples/plans.jsonl --save_path outputs/demo
```

With all base files, tokenizer and adapters available locally, saved-plan inference can run offline. Online planner generation still requires its configured API.

## Hugging Face export

```bash
python scripts/export_weights.py
```

This creates `release/huggingface/` with the two adapters, model card, inference configuration, `SHA256SUMS`, selected training metadata and model-license notices. It excludes base weights and optimizer states. Verify the exported files with `sha256sum -c SHA256SUMS` inside that directory.

After the adapter repository is published, `scripts/download_weights.py --repo-id REPO_ID --revision COMMIT` can download the two public filenames. Use the actual Hugging Face repository ID; the GitHub repository is [HuanBor/ChangeComposer](https://github.com/HuanBor/ChangeComposer).

Code and model terms are separate. See [../NOTICE.md](../NOTICE.md) and [../LICENSES](../LICENSES) for attribution and model licenses.
