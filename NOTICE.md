# Copyright and third-party notices

Copyright 2026 ChangeComposer authors.

The ChangeComposer authors' code is licensed under the Apache License, Version 2.0, included in [LICENSE](LICENSE). Third-party components retain their own copyright notices and licenses.

| Component | Location / use | License reference |
| --- | --- | --- |
| [Musubi Tuner](https://github.com/kohya-ss/musubi-tuner), kohya_ss and contributors | FLUX.2 training, inference and shared utilities under `src/musubi_tuner/` | [Apache-2.0](LICENSES/Apache-2.0.txt), except components identified below or in file headers |
| [HunyuanVideo](https://github.com/Tencent-Hunyuan/HunyuanVideo) | Shared model and trainer dependencies under `src/musubi_tuner/hunyuan_model/` | [Tencent Hunyuan community license](LICENSES/LICENSE-HunyuanVideo.txt); existing file-level notices also apply |
| [Hugging Face Diffusers](https://github.com/huggingface/diffusers) and other credited contributors | Components identified in source-file headers | Existing file-level notices and [Apache-2.0](LICENSES/Apache-2.0.txt) where indicated |

HunyuanVideo model weights are not required by the documented FLUX.2 workflows. The Apache-2.0 license for ChangeComposer does not replace the terms attached to these bundled components.

## Model weights

FLUX.2 Klein Base 9B and its derived adapters are subject to the applicable Black Forest Labs model terms. See [LICENSE-FLUX-base-9B.md](LICENSES/LICENSE-FLUX-base-9B.md) and [the attribution notice](LICENSES/NOTICE-FLUX.txt). The FLUX.2-dev VAE is a separate model component; a model-license reference is included in [LICENSE-FLUX2-VAE.md](LICENSES/LICENSE-FLUX2-VAE.md). Obtain base model files from their providers and consult their distribution notices.

The repository's code license does not grant additional rights to third-party model weights or datasets.
