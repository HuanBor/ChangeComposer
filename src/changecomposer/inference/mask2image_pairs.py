#!/usr/bin/env python3
"""Generate paired remote-sensing images from existing before/after masks.

Expected input layout::

    masks_dir/
      before/sample_1.png
      after/sample_1.png

The model, VAE, text encoder and Mask2Image LoRA are loaded once.  For every
matched filename, the script first generates the before image from the before
mask, then generates the after image from ``[after mask, generated before
image]``.  Before and after prompts are encoded independently.
"""

from __future__ import annotations

import argparse
import copy
import gc
import logging
import secrets
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont



from musubi_tuner.flux_2 import flux2_utils  # noqa: E402
from musubi_tuner.flux_2_generate_image import (  # noqa: E402
    get_generation_settings,
    load_dit_model,
    prepare_image_inputs,
    setup_parser_compile,
)
from musubi_tuner.utils.device_utils import clean_memory_on_device  # noqa: E402

from changecomposer.inference.mask2image_base import DEFAULT_PROMPT  # noqa: E402
from changecomposer.inference.consistency import (  # noqa: E402
    apply_nonchange_latent_blend,
    generate_batch_consistent,
    install_reference_attention_forward,
    read_change_nonchange_tokens,
)
from changecomposer.inference.maskedit_resident import (  # noqa: E402
    decode_latent_resident,
    encode_prompts_batch,
    log_gpu_memory,
    save_decoded_image,
    write_manifest_line,
)


logger = logging.getLogger("mask2image_from_mask_pairs")
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
EARTHVL_PALETTE = np.asarray(
    [
        (0, 0, 0),        # no_data
        (255, 255, 255),  # background
        (255, 0, 0),      # building
        (255, 255, 0),    # road
        (0, 0, 255),      # water
        (204, 179, 224),  # barren
        (0, 255, 0),      # forest
        (255, 192, 128),  # agriculture
        (153, 0, 153),    # playground
    ],
    dtype=np.uint8,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Resident single-GPU Mask2Image generation from matched before/after mask folders."
    )

    io_group = parser.add_argument_group("input and output")
    io_group.add_argument("--masks_dir", type=str, required=True, help="Root containing before/ and after/ masks.")
    io_group.add_argument("--before_dirname", type=str, default="before")
    io_group.add_argument("--after_dirname", type=str, default="after")
    io_group.add_argument("--save_path", type=str, required=True, help="Output root.")
    io_group.add_argument("--manifest_name", type=str, default="mask2image_manifest.jsonl")
    io_group.add_argument("--start_index", type=int, default=0)
    io_group.add_argument("--limit", type=int, default=None)
    io_group.add_argument("--overwrite", action="store_true")
    io_group.add_argument("--no_visualization", action="store_true")
    io_group.add_argument("--visualization_size", type=int, default=512)
    io_group.add_argument(
        "--strict_palette",
        action="store_true",
        help="Fail instead of warning when a mask contains colors outside the EarthVL palette.",
    )

    prompt_group = parser.add_argument_group("text conditions")
    prompt_group.add_argument(
        "--before_prompt",
        "--before_mask2image_prompt",
        dest="before_prompt",
        type=str,
        default=DEFAULT_PROMPT,
        help="Prompt used only for before images.",
    )
    prompt_group.add_argument(
        "--after_prompt",
        "--mask2image_prompt",
        dest="after_prompt",
        type=str,
        default=DEFAULT_PROMPT,
        help="Prompt used only for after images.",
    )
    prompt_group.add_argument("--negative_prompt", type=str, default=None)
    prompt_group.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Fixed seed for every pair. If omitted, each pair receives a random 32-bit seed.",
    )

    model_group = parser.add_argument_group("FLUX.2 and Mask2Image LoRA")
    model_group.add_argument("--dit", type=str, required=True)
    model_group.add_argument("--vae", type=str, required=True)
    model_group.add_argument("--text_encoder", type=str, required=True)
    model_group.add_argument("--lora_weight", type=str, nargs="+", required=True)
    model_group.add_argument("--lora_multiplier", type=float, nargs="+", default=[1.0])
    model_group.add_argument("--include_patterns", type=str, nargs="*", default=None)
    model_group.add_argument("--exclude_patterns", type=str, nargs="*", default=None)
    model_group.add_argument("--lycoris", action="store_true")
    model_group.add_argument("--disable_numpy_memmap", action="store_true")
    model_group.add_argument("--image_size", type=int, nargs=2, default=[1024, 1024], metavar=("HEIGHT", "WIDTH"))
    model_group.add_argument("--infer_steps", type=int, default=30)
    model_group.add_argument("--guidance_scale", type=float, default=4.0)
    model_group.add_argument("--embedded_cfg_scale", type=float, default=4.0)
    model_group.add_argument("--flow_shift", type=float, default=None)
    model_group.add_argument("--device", type=str, default=None)
    model_group.add_argument(
        "--attn_mode",
        type=str,
        default="torch",
        choices=["flash", "torch", "sageattn", "xformers", "sdpa"],
    )
    model_group.add_argument("--fp8", action="store_true")
    model_group.add_argument("--fp8_scaled", action="store_true")
    model_group.add_argument("--fp8_text_encoder", action="store_true")
    model_group.add_argument("--blocks_to_swap", type=int, default=0)
    model_group.add_argument("--use_pinned_memory_for_block_swap", action="store_true")
    model_group.add_argument(
        "--resize_large_controls",
        dest="no_resize_control",
        action="store_false",
        help="Allow the underlying preprocessor to resize oversized controls. Default keeps mask sizes unchanged.",
    )
    model_group.set_defaults(no_resize_control=True)

    consistency_group = parser.add_argument_group("before/after consistency")
    consistency_group.add_argument(
        "--consistency_mode",
        type=str,
        default="attention",
        choices=["attention", "latent_blend", "attention_latent_blend"],
    )
    consistency_group.add_argument("--change_dilate", type=int, default=3)
    consistency_group.add_argument("--before_image_attention_weight", type=float, default=1.0)
    consistency_group.add_argument("--latent_blend_strength", type=float, default=0.0)

    setup_parser_compile(parser)
    flux2_utils.add_model_version_args(parser)
    args = parser.parse_args()

    args.device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    args.output_type = "images"
    args.no_metadata = False
    args.save_merged_model = None
    args.lora_multiplier = normalize_multipliers(args.lora_weight, args.lora_multiplier)
    validate_args(args)
    return args


def normalize_multipliers(weights: Sequence[str], multipliers: Sequence[float]) -> List[float]:
    values = list(multipliers)
    if len(values) == 1 and len(weights) > 1:
        values *= len(weights)
    if len(values) != len(weights):
        raise ValueError(
            f"--lora_multiplier has {len(values)} values but --lora_weight has {len(weights)} paths."
        )
    return values


def validate_args(args: argparse.Namespace) -> None:
    for label, value in (
        ("masks directory", args.masks_dir),
        ("DiT", args.dit),
        ("VAE", args.vae),
        ("text encoder", args.text_encoder),
        *(("LoRA", path) for path in args.lora_weight),
    ):
        if not Path(value).exists():
            raise FileNotFoundError(f"{label} not found: {value}")

    height, width = args.image_size
    if height <= 0 or width <= 0 or height % 16 or width % 16:
        raise ValueError("--image_size values must be positive and divisible by 16.")
    if args.start_index < 0:
        raise ValueError("--start_index must be non-negative.")
    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be positive.")
    if args.infer_steps <= 0:
        raise ValueError("--infer_steps must be positive.")
    if args.seed is not None and not 0 <= args.seed <= 2**32 - 1:
        raise ValueError("--seed must be in [0, 2^32 - 1].")
    if args.fp8 and args.fp8_scaled:
        raise ValueError("Choose at most one of --fp8 and --fp8_scaled.")
    if args.change_dilate < 0:
        raise ValueError("--change_dilate must be non-negative.")
    if args.before_image_attention_weight < 0:
        raise ValueError("--before_image_attention_weight must be non-negative.")
    if not 0.0 <= args.latent_blend_strength <= 1.0:
        raise ValueError("--latent_blend_strength must be in [0, 1].")
    if "attention" in args.consistency_mode and args.attn_mode != "torch":
        raise ValueError("Attention consistency requires --attn_mode torch.")
    if args.visualization_size <= 0:
        raise ValueError("--visualization_size must be positive.")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA requested but unavailable: {args.device}")


def list_pairs(args: argparse.Namespace) -> List[Tuple[str, Path, Path]]:
    before_dir = Path(args.masks_dir) / args.before_dirname
    after_dir = Path(args.masks_dir) / args.after_dirname
    if not before_dir.is_dir():
        raise FileNotFoundError(f"Before-mask directory not found: {before_dir}")
    if not after_dir.is_dir():
        raise FileNotFoundError(f"After-mask directory not found: {after_dir}")

    before_files = {
        path.name: path
        for path in before_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    }
    after_files = {
        path.name: path
        for path in after_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    }
    missing_after = sorted(set(before_files) - set(after_files))
    missing_before = sorted(set(after_files) - set(before_files))
    if missing_after:
        logger.warning("%s before masks have no after match; first=%s", len(missing_after), missing_after[:5])
    if missing_before:
        logger.warning("%s after masks have no before match; first=%s", len(missing_before), missing_before[:5])

    names = sorted(set(before_files) & set(after_files))
    pairs = [(name, before_files[name], after_files[name]) for name in names]
    pairs = pairs[args.start_index :]
    if args.limit is not None:
        pairs = pairs[: args.limit]
    return pairs


def make_prompt_args(
    base_args: argparse.Namespace,
    prompt: str,
    control_paths: Sequence[Path],
    seed: int,
) -> argparse.Namespace:
    result = copy.deepcopy(base_args)
    result.prompt = prompt
    result.control_image_path = [str(path) for path in control_paths]
    result.seed = seed
    return result


def move_text_data_to_cpu(
    text_data: List[Tuple[Dict[str, Any], Optional[Dict[str, Any]]]],
) -> None:
    for cond, uncond in text_data:
        cond["ctx_vec"] = cond["ctx_vec"].detach().cpu()
        if uncond is not None:
            uncond["ctx_vec"] = uncond["ctx_vec"].detach().cpu()


def count_non_palette_pixels(path: Path) -> Tuple[int, int]:
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    valid = np.any(np.all(rgb[..., None, :] == EARTHVL_PALETTE[None, None, :, :], axis=-1), axis=-1)
    return int((~valid).sum()), int(valid.size)


def check_pair_palette(name: str, before_path: Path, after_path: Path, strict: bool) -> None:
    problems = []
    for phase, path in (("before", before_path), ("after", after_path)):
        invalid, total = count_non_palette_pixels(path)
        if invalid:
            problems.append(f"{phase}={invalid}/{total}")
    if not problems:
        return
    message = f"Pair {name} contains non-EarthVL colors: {', '.join(problems)}"
    if strict:
        raise ValueError(message)
    logger.warning("%s. RGB change-token comparison may be unreliable.", message)


def effective_latent_blend_strength(args: argparse.Namespace) -> float:
    strength = args.latent_blend_strength
    if args.consistency_mode in {"latent_blend", "attention_latent_blend"} and strength == 0:
        return 1.0
    return strength


def encode_saved_image_latent(
    args: argparse.Namespace,
    ae: Any,
    device: torch.device,
    image_path: Path,
) -> torch.Tensor:
    prompt_args = make_prompt_args(args, args.before_prompt, [image_path], seed=0)
    _height, _width, control_latents = prepare_image_inputs(prompt_args, device, ae)
    if not control_latents:
        raise ValueError(f"Could not encode saved before image: {image_path}")
    return control_latents[0].detach().cpu()


def process_pair(
    args: argparse.Namespace,
    pair: Tuple[str, Path, Path],
    pair_seed: int,
    gen_settings: Any,
    ae: Any,
    dit_model: Any,
    before_text_data: Tuple[Dict[str, Any], Optional[Dict[str, Any]]],
    after_text_data: Tuple[Dict[str, Any], Optional[Dict[str, Any]]],
    manifest_path: Path,
) -> int:
    name, before_mask_path, after_mask_path = pair
    device = gen_settings.device
    before_output = Path(args.save_path) / "before" / name
    after_output = Path(args.save_path) / "after" / name
    before_output.parent.mkdir(parents=True, exist_ok=True)
    after_output.parent.mkdir(parents=True, exist_ok=True)

    check_pair_palette(name, before_mask_path, after_mask_path, args.strict_palette)
    saved = 0
    before_latent_cpu: Optional[torch.Tensor] = None

    if args.overwrite or not before_output.exists():
        before_args = make_prompt_args(args, args.before_prompt, [before_mask_path], pair_seed)
        logger.info("[%s] Generating before image with seed=%s", name, pair_seed)
        before_image_data = prepare_image_inputs(before_args, device, ae)
        with torch.no_grad():
            before_latents = generate_batch_consistent(
                [before_args],
                [before_image_data],
                [before_text_data],
                gen_settings,
                dit_model,
            )
        before_decoded = decode_latent_resident(ae, before_latents[0], device)
        save_decoded_image(before_decoded, str(before_output))
        before_latent_cpu = before_latents[0].detach().cpu()
        saved += 1
        if not args.no_metadata:
            write_manifest_line(
                manifest_path,
                {
                    "pair_name": name,
                    "phase": "before",
                    "mask_path": str(before_mask_path),
                    "output_path": str(before_output),
                    "seed": pair_seed,
                    "seed_source": "--seed" if args.seed is not None else "random",
                    "prompt": args.before_prompt,
                },
            )
        del before_image_data, before_latents, before_decoded
        gc.collect()
        clean_memory_on_device(device)
    else:
        logger.info("[%s] Keeping existing before image: %s", name, before_output)

    if args.overwrite or not after_output.exists():
        if not before_output.exists():
            raise RuntimeError(f"Before image is unavailable for {name}: {before_output}")
        after_args = make_prompt_args(args, args.after_prompt, [after_mask_path, before_output], pair_seed)
        logger.info("[%s] Generating after image with seed=%s", name, pair_seed)
        after_image_data = prepare_image_inputs(after_args, device, ae)
        height, width, _control_latents = after_image_data
        nonchange_mask = read_change_nonchange_tokens(
            str(before_mask_path),
            str(after_mask_path),
            height,
            width,
            height // 16,
            width // 16,
            args.change_dilate,
        )
        nonchange_batch = nonchange_mask.unsqueeze(0)
        with torch.no_grad():
            after_latents = generate_batch_consistent(
                [after_args],
                [after_image_data],
                [after_text_data],
                gen_settings,
                dit_model,
                nonchange_masks=nonchange_batch,
                use_reference_attention="attention" in args.consistency_mode,
                before_image_attention_weight=args.before_image_attention_weight,
            )

        blend_strength = effective_latent_blend_strength(args)
        if blend_strength > 0:
            if before_latent_cpu is None:
                before_latent_cpu = encode_saved_image_latent(args, ae, device, before_output)
            after_latents = apply_nonchange_latent_blend(
                after_latents,
                before_latent_cpu.unsqueeze(0),
                nonchange_batch,
                blend_strength,
            )

        after_decoded = decode_latent_resident(ae, after_latents[0], device)
        save_decoded_image(after_decoded, str(after_output))
        saved += 1
        if not args.no_metadata:
            write_manifest_line(
                manifest_path,
                {
                    "pair_name": name,
                    "phase": "after",
                    "mask_path": str(after_mask_path),
                    "before_reference_path": str(before_output),
                    "output_path": str(after_output),
                    "seed": pair_seed,
                    "seed_source": "--seed" if args.seed is not None else "random",
                    "prompt": args.after_prompt,
                    "consistency_mode": args.consistency_mode,
                    "change_dilate": args.change_dilate,
                    "before_image_attention_weight": args.before_image_attention_weight,
                    "latent_blend_strength": args.latent_blend_strength,
                    "effective_latent_blend_strength": blend_strength,
                },
            )
        del after_image_data, after_latents, after_decoded, nonchange_batch
        gc.collect()
        clean_memory_on_device(device)
    else:
        logger.info("[%s] Keeping existing after image: %s", name, after_output)

    return saved


def load_resized(path: Path, size: Tuple[int, int], is_mask: bool) -> Image.Image:
    with Image.open(path) as image:
        resampling = Image.Resampling.NEAREST if is_mask else Image.Resampling.LANCZOS
        return image.convert("RGB").resize(size, resampling)


def create_comparison(
    name: str,
    before_mask: Path,
    after_mask: Path,
    before_image: Path,
    after_image: Path,
    output_path: Path,
    tile_size: int,
) -> None:
    tile = (tile_size, tile_size)
    title_height = 36
    gap = 8
    canvas = Image.new("RGB", (tile_size * 2 + gap, (tile_size + title_height) * 2 + gap), (28, 31, 36))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    entries = (
        ("Before mask", before_mask, True, 0, 0),
        ("After mask", after_mask, True, tile_size + gap, 0),
        ("Before image", before_image, False, 0, tile_size + title_height + gap),
        ("After image", after_image, False, tile_size + gap, tile_size + title_height + gap),
    )
    for title, path, is_mask, x, y in entries:
        draw.rectangle((x, y, x + tile_size - 1, y + title_height - 1), fill=(42, 46, 54))
        draw.text((x + 10, y + 11), f"{title} | {name}", font=font, fill=(245, 245, 245))
        canvas.paste(load_resized(path, tile, is_mask), (x, y + title_height))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)


def make_visualization_if_ready(args: argparse.Namespace, pair: Tuple[str, Path, Path]) -> None:
    if args.no_visualization:
        return
    name, before_mask, after_mask = pair
    before_image = Path(args.save_path) / "before" / name
    after_image = Path(args.save_path) / "after" / name
    if not before_image.exists() or not after_image.exists():
        return
    comparison_path = Path(args.save_path) / "visualizations" / f"{Path(name).stem}.png"
    if comparison_path.exists() and not args.overwrite:
        return
    create_comparison(
        name,
        before_mask,
        after_mask,
        before_image,
        after_image,
        comparison_path,
        args.visualization_size,
    )


def main() -> None:
    args = parse_args()
    pairs = list_pairs(args)
    if not pairs:
        raise RuntimeError("No matched before/after mask filenames were found.")

    save_path = Path(args.save_path)
    (save_path / "before").mkdir(parents=True, exist_ok=True)
    (save_path / "after").mkdir(parents=True, exist_ok=True)
    manifest_path = save_path / args.manifest_name

    pending_pairs = []
    for pair in pairs:
        name = pair[0]
        before_exists = (save_path / "before" / name).exists()
        after_exists = (save_path / "after" / name).exists()
        if args.overwrite or not (before_exists and after_exists):
            pending_pairs.append(pair)
        else:
            make_visualization_if_ready(args, pair)

    logger.info(
        "Matched pairs=%s, pending=%s, fixed_seed=%s",
        len(pairs),
        len(pending_pairs),
        args.seed,
    )
    if not pending_pairs:
        logger.info("All selected pairs already have before/after images.")
        return

    gen_settings = get_generation_settings(args)
    device = gen_settings.device
    text_embedder = None
    text_data = None
    ae = None
    dit_model = None
    total_saved = 0
    try:
        logger.info("Encoding independent before/after prompts once")
        model_info = flux2_utils.FLUX2_MODEL_INFO[args.model_version]
        text_dtype = torch.float8_e4m3fn if args.fp8_text_encoder else torch.bfloat16
        text_embedder = flux2_utils.load_text_embedder(
            model_info,
            args.text_encoder,
            dtype=text_dtype,
            device=device,
            disable_mmap=True,
        )
        text_embedder.to(device)
        before_template = make_prompt_args(args, args.before_prompt, [], seed=0)
        after_template = make_prompt_args(args, args.after_prompt, [], seed=0)
        text_data = encode_prompts_batch([before_template, after_template], text_embedder, device)
        move_text_data_to_cpu(text_data)
        text_embedder = None
        gc.collect()
        clean_memory_on_device(device)

        logger.info("Loading resident VAE on %s", device)
        ae = flux2_utils.load_ae(args.vae, dtype=torch.float32, device=device, disable_mmap=True)
        ae.to(device).eval().requires_grad_(False)
        log_gpu_memory(device, "After VAE load")

        logger.info("Loading resident Mask2Image DiT + LoRA")
        dit_model = load_dit_model(args, device, gen_settings.dit_weight_dtype)
        install_reference_attention_forward(dit_model)
        log_gpu_memory(device, "After DiT load")

        for index, pair in enumerate(pending_pairs, start=1):
            pair_seed = args.seed if args.seed is not None else secrets.randbits(32)
            logger.info("Processing pair %s/%s: %s", index, len(pending_pairs), pair[0])
            total_saved += process_pair(
                args,
                pair,
                pair_seed,
                gen_settings,
                ae,
                dit_model,
                text_data[0],
                text_data[1],
                manifest_path,
            )
            make_visualization_if_ready(args, pair)
            log_gpu_memory(device, f"After pair {index}")
    finally:
        dit_model = None
        ae = None
        text_data = None
        text_embedder = None
        gc.collect()
        clean_memory_on_device(device)

    logger.info("Done. pairs=%s newly_saved_images=%s output=%s", len(pending_pairs), total_saved, save_path)


if __name__ == "__main__":
    main()
