<div align="center">

<h1>ChangeComposer</h1>
<h3>Composing Plausible Change Events for<br>Temporally Coherent Change Detection Data Generation</h3>

<p><strong>AAAI 2027</strong></p>

<p>
Bo Huang &nbsp;·&nbsp; Yunpeng Bai &nbsp;·&nbsp; Wenlun Xu &nbsp;·&nbsp; Keyun Zhao<br>
Qizhuo Han &nbsp;·&nbsp; Qingping Zheng &nbsp;·&nbsp; Ying Li
</p>

<p>
<a href="#引用"><img src="https://img.shields.io/badge/AAAI-2027-6D5AE6?style=flat-square" alt="AAAI 2027"></a>
<img src="https://img.shields.io/badge/Python-3.10-3776AB?style=flat-square" alt="Python 3.10">
<img src="https://img.shields.io/badge/PyTorch-2.10-EE4C2C?style=flat-square" alt="PyTorch 2.10">
<img src="https://img.shields.io/badge/Backbone-FLUX.2_Klein_9B-333333?style=flat-square" alt="FLUX.2 Klein 9B">
</p>

<p>
<a href="#引用">论文信息</a> &nbsp;|&nbsp;
<a href="#快速开始">快速开始</a> &nbsp;|&nbsp;
<a href="#推理">推理</a> &nbsp;|&nbsp;
<a href="#训练">训练</a> &nbsp;|&nbsp;
<a href="#引用">引用</a> &nbsp;|&nbsp;
<a href="README.md">English</a>
</p>

</div>

**ChangeComposer** 是面向遥感变化检测数据生成的两阶段框架。从一张语义分割掩码出发，先规划并执行符合场景语义的地表变化，再生成具有时间一致性的前后时相影像，以及配套的语义掩码和变化标签。

## 方法框架

<p align="center">
<a href="docs/ChangeComposer_Framework.pdf"><img src="docs/assets/framework.png" alt="ChangeComposer 框架：第一阶段进行场景感知的变化规划与掩码编辑，第二阶段通过 CGTA 和 TCM 生成前后时相影像。" width="100%"></a>
</p>
<p align="center"><em>ChangeComposer 整体框架。点击图片查看完整 PDF。</em></p>

- **场景感知的变化规划。** SACP 根据场景构成与空间关系，生成插入、移除、扩张、收缩和属性转换五类变化指令。
- **自然语言驱动的掩码编辑。** MaskEdit 执行变化指令，生成变化后的语义布局。
- **具有时间一致性的影像合成。** Mask2Image 结合变化门控跨时相 Token 注意力（CGTA）与时间一致性调制（TCM），控制前后影像之间的信息交互。
- **成对影像与配套标签。** 完整流水线输出双时相影像、语义掩码、变化图和采样参数记录。

## 环境安装

推荐使用 **Python 3.10** 和支持 CUDA 的 GPU。下列配置已在 CUDA 12.8、NVIDIA RTX 5090 上验证。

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

后续命令均在项目根目录执行。可以使用 `python cc.py`，或安装后的 `changecomposer` 命令。默认推理使用 PyTorch 注意力，无需额外安装 FlashAttention、SageAttention 或 xFormers。

## 模型权重

**ChangeComposer 的 Hugging Face 权重即将开放。** 请准备下列基座文件，并将 MaskEdit 与 Mask2Image 的 LoRA 放入对应目录。

| 组件 | 模型 / 文件 | 放置位置 |
| :--- | :--- | :--- |
| 扩散基座 | [FLUX.2 Klein Base 9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B) | `weights/base/flux-2-klein-base-9b.safetensors` |
| 文本编码器 | 同一模型的全部四个文本编码器分片 | `weights/base/text_encoder/` |
| 分词器 | 同一模型的 tokenizer | `weights/base/tokenizer/` |
| VAE | [FLUX.2-dev](https://huggingface.co/black-forest-labs/FLUX.2-dev) 的 `ae.safetensors` | `weights/base/ae.safetensors` |
| MaskEdit LoRA | `maskedit_1024.safetensors` | `weights/changecomposer/` |
| Mask2Image LoRA | `mask2image_512.safetensors` | `weights/changecomposer/` |

下载基座文件：

```bash
hf auth login
python scripts/download_weights.py --base
```

文件大小、校验和与配置说明见[权重指南](docs/WEIGHTS.md)。

下载脚本使用固定版本，并包含全部四个文本编码器分片和分词器。请保留分片文件名。模型访问与使用遵循提供方的条款。

模型路径及默认参数位于 [configs/models.json](configs/models.json)。准备完成后，检查环境与权重路径：

```bash
python cc.py doctor
```

<details>
<summary><strong>自定义权重位置</strong></summary>

复制 `configs/models.json`，修改其中的 `paths`，再通过 `--config` 指定：

```bash
python cc.py pipeline --config configs/models.local.json \
  --plan-jsonl examples/plans.jsonl --save_path outputs/demo
```

存放于 `configs/` 下的配置文件，其相对模型路径以项目根目录为基准。两份 LoRA 对应 **Base 9B** 基座。

</details>

## 快速开始

使用示例掩码和保存好的变化计划，生成一组完整的双时相影像：

```bash
export CUDA_VISIBLE_DEVICES=0

python cc.py pipeline \
  --plan-jsonl examples/plans.jsonl \
  --plan-id mask_before \
  --save_path outputs/demo
```

完整流程为 **MaskEdit → 调色板修复 → Mask2Image 前后时相生成**，默认启用 CGTA/TCM。

| 输出分辨率 | 采样步数 | 随机种子 | TCM 强度 | 精度 |
| :---: | :---: | :---: | :---: | :---: |
| 1024 × 1024 | 每次生成 50 步 | 42 | 0.5 | Scaled FP8 DiT + FP8 文本编码器 |

也可以直接输入自己的掩码和编辑指令：

```bash
python cc.py pipeline \
  --input_mask examples/mask_before.png \
  --maskedit_prompt "Add a small building region in the center background area. Keep all other regions unchanged." \
  --save_path outputs/custom
```

<details>
<summary><strong>输出文件</strong></summary>

```text
outputs/demo/
├── masks/
│   ├── before/            # 变化前语义掩码
│   ├── after_raw/         # MaskEdit 原始输出
│   ├── after/             # 调色板修复后的语义掩码
│   ├── change/            # 彩色语义变化图
│   └── change_binary/     # 二值变化标签：不变=0，变化=255
├── images/
│   ├── before/            # 变化前影像
│   └── after/             # 变化后影像
├── comparison_*.png
├── palette_report_*.json
└── pipeline_manifest_*.json
```

Manifest 保存提示词、随机种子、检查点与生成参数。覆盖已有结果时，请显式添加 `--overwrite`。

</details>

## 推理

### 1. Scene Planner：变化规划

为一个目录内的 RGB 语义掩码生成场景感知的变化指令：

```bash
export DASHSCOPE_API_KEY="YOUR_API_KEY"

python cc.py planner \
  --input_dir data/planner_masks \
  --output_jsonl outputs/plans.jsonl \
  --model qwen3.7-plus \
  --temperature 0.8 --max_side 512 --max_tokens 400 --num_workers 4
```

可以通过 `--base_url` 和 `--model` 指定其他兼容 OpenAI 格式的视觉模型服务。输出 JSONL 的每条记录包含输入 `image_path` 和对应的 `combined_prompt`。保存计划文件后，可以在后续运行中复用相同指令。快速开始中的示例使用已有计划，无需 API 密钥。输出格式与计划重放方式见[Planner 指南](docs/PLANNER.md)。

### 2. MaskEdit：掩码编辑

编辑单张语义掩码：

```bash
python cc.py maskedit \
  --control_image_path examples/mask_before.png \
  --prompt "Add a small building region in the center background area. Keep all other regions unchanged." \
  --save_path outputs/maskedit
```

批量执行保存好的变化计划：

```bash
python cc.py maskedit-batch \
  --jsonl outputs/plans.jsonl \
  --save_path outputs/maskedit_batch \
  --devices cuda:0
```

独立 MaskEdit 输出的是原始 RGB 掩码。作为语义标签使用前，需要进行调色板映射，可通过 `python -m changecomposer.data.map_mask_to_earthvl_palette --help` 查看参数。完整流水线会自动完成结合输入掩码的调色板修复。

### 3. Mask2Image：单时相影像生成

根据语义掩码生成遥感影像：

```bash
python cc.py mask2image \
  --control_image_path examples/mask_before.png \
  --save_path outputs/mask2image
```

### 4. 双时相影像生成

已有前后语义掩码时，在 `before/` 和 `after/` 下放置文件名相同的掩码：

```text
data/mask_pairs/
├── before/sample.png
└── after/sample.png
```

运行带跨时相约束的成对生成：

```bash
python cc.py mask2image-pairs \
  --masks_dir data/mask_pairs \
  --save_path outputs/image_pairs \
  --before_image_attention_weight 0.5
```

完整流水线支持通过 `--before_mask2image_prompt` 和 `--mask2image_prompt` 为前后影像分别设置环境描述。

<details>
<summary><strong>输入调色板与生成参数</strong></summary>

输入掩码必须是 EarthVL 标签空间下的无损 RGB 图像。语义掩码缩放时应使用最近邻插值。

| 类别 | RGB | 类别 | RGB |
| :--- | :--- | :--- | :--- |
| 无数据 | `(0, 0, 0)` | 裸地 | `(204, 179, 224)` |
| 背景 | `(255, 255, 255)` | 森林 | `(0, 255, 0)` |
| 建筑 | `(255, 0, 0)` | 农业用地 | `(255, 192, 128)` |
| 道路 | `(255, 255, 0)` | 运动场 | `(153, 0, 153)` |
| 水体 | `(0, 0, 255)` | | |

- `--seed`：固定采样种子，实际使用的值会写入 Manifest。
- `--image_size HEIGHT WIDTH`：设置输出分辨率。
- `--before_image_attention_weight`：调节完整流水线和成对生成中的 TCM 强度。
- `--blocks_to_swap`：启用 CPU 卸载。若要使用 BF16 权重，可在配置副本中关闭 `fp8_scaled` 和 `fp8_text_encoder`。
- `--dry-run`：仅显示启动命令；`COMMAND --help`：查看对应模块的完整选项。

快速检查执行流程时，可以为完整流水线追加 `--image_size 512 512 --maskedit_infer_steps 4 --mask2image_infer_steps 4`。正式生成使用默认的 50 步设置。

</details>

## 训练

MaskEdit 与 Mask2Image 分别训练独立 LoRA。训练 JSONL 使用 `image_path` 表示目标，`control_path` 表示条件图，`caption` 表示文本：

| 任务 | 训练目标 | 条件输入 | 文本 |
| :--- | :--- | :--- | :--- |
| MaskEdit | 变化后语义掩码 | 变化前语义掩码 | 编辑指令 |
| Mask2Image | 遥感影像 | 语义掩码 | 影像生成提示词 |

准备 `data/maskedit/train.jsonl` 和 `data/mask2image/train.jsonl`，先完成潜变量与文本特征缓存，再启动训练：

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

| 参数 | MaskEdit | Mask2Image |
| :--- | :---: | :---: |
| 训练分辨率 | 1024 × 1024 | 512 × 512 |
| 单卡 Batch Size | 1 | 4 |
| LoRA rank / alpha | 64 / 1 | 64 / 1 |
| 学习率 | 1e-4 | 1e-4 |
| 优化器 | AdamW8bit | AdamW8bit |
| 训练精度 | BF16 | BF16 |
| 梯度累积 | 8 | 8 |
| 最大 Epoch 数 | 16 | 16 |

在 [configs/datasets](configs/datasets) 中修改数据路径和批大小。双卡训练时，选择两张可见 GPU 并添加 `--num-processes 2`。可使用 `--fp8_base --fp8_scaled --blocks_to_swap 16` 减少训练显存，并按需降低数据配置中的批大小。数据构建和 JSONL 示例见[训练指南](docs/TRAINING.md)。

## 致谢

感谢 [FLUX.2](https://github.com/black-forest-labs/flux2)、[Musubi Tuner](https://github.com/kohya-ss/musubi-tuner)、[Qwen](https://github.com/QwenLM)，以及 Hugging Face 的 [Transformers](https://github.com/huggingface/transformers)、[Diffusers](https://github.com/huggingface/diffusers) 和 [Accelerate](https://github.com/huggingface/accelerate) 社区提供开放模型与工具。同时感谢为遥感研究提供数据支持的数据集作者。

## 许可证

ChangeComposer 作者代码采用 [Apache-2.0](LICENSE) 许可证。所包含的第三方组件和模型权重适用各自的条款，详见 [NOTICE.md](NOTICE.md) 和 [LICENSES](LICENSES)。

## 引用

如果 ChangeComposer 对你的研究有所帮助，欢迎引用我们的论文：

```bibtex
@inproceedings{huang2027changecomposer,
  title     = {ChangeComposer: Composing Plausible Change Events for Temporally Coherent Change Detection Data Generation},
  author    = {Huang, Bo and Bai, Yunpeng and Xu, Wenlun and Zhao, Keyun and Han, Qizhuo and Zheng, Qingping and Li, Ying},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
