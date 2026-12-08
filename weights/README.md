# Model weights

Prepare the model files using [the weight guide](../docs/WEIGHTS.md). The default configuration expects:

```text
weights/
├── base/
│   ├── flux-2-klein-base-9b.safetensors
│   ├── ae.safetensors
│   ├── text_encoder/model-00001-of-00004.safetensors
│   ├── text_encoder/model-00002-of-00004.safetensors
│   ├── text_encoder/model-00003-of-00004.safetensors
│   ├── text_encoder/model-00004-of-00004.safetensors
│   └── tokenizer/
└── changecomposer/
    ├── maskedit_1024.safetensors
    └── mask2image_512.safetensors
```

Run `python scripts/download_weights.py --base` to download the pinned base components. ChangeComposer adapter download links will be added when the Hugging Face release is available. Update `configs/models.json` to use another weight location.

Weight binaries, model-cache links and training states are excluded from Git. Keep this directory for local downloads; publish adapter binaries through Hugging Face.
