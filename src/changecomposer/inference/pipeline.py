#!/usr/bin/env python3
"""Instruction-guided mask editing, palette repair and paired image synthesis.

The two LoRA stages are loaded sequentially to reduce GPU memory use.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import logging
import re
import secrets
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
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
    generate_batch,
    log_gpu_memory,
    save_decoded_image,
)


logger = logging.getLogger("single_maskedit_mask2image_pipeline")
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")


# Official EarthVL RGB convention used by the dataset preparation code in this
# workspace.  The order is also the semantic class ID.
EARTHVL_CLASSES: Tuple[Tuple[str, Tuple[int, int, int]], ...] = (
    ("no_data", (0, 0, 0)),
    ("background", (255, 255, 255)),
    ("building", (255, 0, 0)),
    ("road", (255, 255, 0)),
    ("water", (0, 0, 255)),
    ("barren", (204, 179, 224)),
    ("forest", (0, 255, 0)),
    ("agriculture", (255, 192, 128)),
    ("playground", (153, 0, 153)),
)
EARTHVL_PALETTE = np.asarray([color for _name, color in EARTHVL_CLASSES], dtype=np.uint8)
EARTHVL_NAMES = tuple(name for name, _color in EARTHVL_CLASSES)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run one mask through mask editing, EarthVL palette repair, and consistent "
            "before/after mask2image generation."
        )
    )

    io_group = parser.add_argument_group("single-sample inputs and outputs")
    io_group.add_argument("--input_mask", type=str, required=True, help="Input semantic mask.")
    io_group.add_argument("--maskedit_prompt", type=str, required=True, help="Layout-edit instruction.")
    io_group.add_argument(
        "--before_mask2image_prompt",
        type=str,
        default=DEFAULT_PROMPT,
        help="Prompt used only for before-image generation.",
    )
    io_group.add_argument(
        "--mask2image_prompt",
        type=str,
        default=DEFAULT_PROMPT,
        help="Prompt used only for after-image generation.",
    )
    io_group.add_argument("--save_path", type=str, required=True, help="Result root directory.")
    io_group.add_argument("--overwrite", action="store_true", help="Overwrite this sample's existing outputs.")
    io_group.add_argument("--visualization_size", type=int, default=640, help="Width and height of each comparison tile.")
    io_group.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional fixed seed shared by MaskEdit and Mask2Image. If omitted, each stage gets a random seed.",
    )

    model_group = parser.add_argument_group("shared FLUX.2 model")
    model_group.add_argument("--dit", type=str, required=True, help="Base DiT checkpoint path or directory.")
    model_group.add_argument("--vae", type=str, required=True, help="VAE/AE checkpoint path or directory.")
    model_group.add_argument("--text_encoder", type=str, required=True, help="Text encoder checkpoint path.")
    model_group.add_argument("--disable_numpy_memmap", action="store_true")
    model_group.add_argument("--image_size", type=int, nargs=2, default=[1024, 1024], metavar=("HEIGHT", "WIDTH"))
    model_group.add_argument("--device", type=str, default=None, help="Default: cuda when available, otherwise cpu.")
    model_group.add_argument("--attn_mode", type=str, default="torch", choices=["flash", "torch", "sageattn", "xformers", "sdpa"])
    model_group.add_argument("--fp8_text_encoder", action="store_true")
    model_group.add_argument("--blocks_to_swap", type=int, default=0)
    model_group.add_argument("--use_pinned_memory_for_block_swap", action="store_true")
    model_group.add_argument("--include_patterns", type=str, nargs="*", default=None)
    model_group.add_argument("--exclude_patterns", type=str, nargs="*", default=None)
    model_group.add_argument("--lycoris", action="store_true")
    model_group.add_argument("--guidance_scale", type=float, default=4.0)
    model_group.add_argument("--embedded_cfg_scale", type=float, default=4.0)
    model_group.add_argument("--flow_shift", type=float, default=None)

    edit_group = parser.add_argument_group("mask-edit stage")
    edit_group.add_argument("--maskedit_lora_weight", type=str, nargs="+", required=True)
    edit_group.add_argument("--maskedit_lora_multiplier", type=float, nargs="+", default=[1.0])
    edit_group.add_argument("--maskedit_infer_steps", type=int, default=30)
    edit_group.add_argument(
        "--maskedit_seed",
        type=int,
        default=None,
        help="Optional MaskEdit-only seed. Overrides --seed; otherwise a random seed is used.",
    )
    edit_group.add_argument("--maskedit_negative_prompt", type=str, default=None)
    edit_group.add_argument("--maskedit_fp8", action="store_true", help="Use fp8 DiT only for mask editing.")
    edit_group.add_argument("--maskedit_fp8_scaled", action="store_true", help="Use scaled fp8 DiT only for mask editing.")

    image_group = parser.add_argument_group("mask2image stage")
    image_group.add_argument("--mask2image_lora_weight", type=str, nargs="+", required=True)
    image_group.add_argument("--mask2image_lora_multiplier", type=float, nargs="+", default=[1.0])
    image_group.add_argument("--mask2image_infer_steps", type=int, default=30)
    image_group.add_argument(
        "--mask2image_seed",
        type=int,
        default=None,
        help="Optional Mask2Image-only seed. Overrides --seed; otherwise a random seed is shared by before/after.",
    )
    image_group.add_argument("--mask2image_negative_prompt", type=str, default=None)
    image_group.add_argument("--mask2image_fp8", action="store_true", help="Use fp8 DiT only for mask2image.")
    image_group.add_argument("--mask2image_fp8_scaled", action="store_true", help="Use scaled fp8 DiT only for mask2image.")
    image_group.add_argument(
        "--consistency_mode",
        type=str,
        default="attention",
        choices=["attention", "latent_blend", "attention_latent_blend"],
    )
    image_group.add_argument("--change_dilate", type=int, default=3)
    image_group.add_argument("--before_image_attention_weight", type=float, default=1.5)
    image_group.add_argument("--latent_blend_strength", type=float, default=0.0)

    repair_group = parser.add_argument_group("EarthVL palette repair")
    repair_group.add_argument(
        "--repair_confidence_distance",
        type=float,
        default=24.0,
        help="Lab distance above which a generated pixel is treated as low confidence.",
    )
    repair_group.add_argument(
        "--repair_ambiguity_margin",
        type=float,
        default=5.0,
        help="Minimum Lab distance gap between the best and second-best palette colors.",
    )
    repair_group.add_argument(
        "--repair_change_min_advantage",
        type=float,
        default=4.0,
        help="A changed class must beat the before class by at least this Lab distance.",
    )
    repair_group.add_argument("--repair_spatial_radius", type=int, default=2)
    repair_group.add_argument("--repair_spatial_iterations", type=int, default=2)
    repair_group.add_argument("--repair_spatial_min_support", type=float, default=0.60)
    repair_group.add_argument(
        "--repair_spatial_color_tolerance",
        type=float,
        default=8.0,
        help="Maximum extra Lab cost allowed for a neighborhood-selected class.",
    )

    setup_parser_compile(parser)
    flux2_utils.add_model_version_args(parser)
    args = parser.parse_args()

    args.device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    resolve_seeds(args)
    validate_args(args)
    args.maskedit_lora_multiplier = normalize_multipliers(
        args.maskedit_lora_weight, args.maskedit_lora_multiplier, "maskedit"
    )
    args.mask2image_lora_multiplier = normalize_multipliers(
        args.mask2image_lora_weight, args.mask2image_lora_multiplier, "mask2image"
    )
    return args


def resolve_seeds(args: argparse.Namespace) -> None:
    """Resolve fixed or random stage seeds once at pipeline startup."""
    if args.maskedit_seed is not None:
        args.maskedit_seed_source = "--maskedit_seed"
    elif args.seed is not None:
        args.maskedit_seed = args.seed
        args.maskedit_seed_source = "--seed"
    else:
        args.maskedit_seed = secrets.randbits(32)
        args.maskedit_seed_source = "random"

    if args.mask2image_seed is not None:
        args.mask2image_seed_source = "--mask2image_seed"
    elif args.seed is not None:
        args.mask2image_seed = args.seed
        args.mask2image_seed_source = "--seed"
    else:
        args.mask2image_seed = secrets.randbits(32)
        args.mask2image_seed_source = "random"


def normalize_multipliers(weights: Sequence[str], multipliers: Sequence[float], stage: str) -> List[float]:
    values = list(multipliers)
    if len(values) == 1 and len(weights) > 1:
        values *= len(weights)
    if len(values) != len(weights):
        raise ValueError(
            f"--{stage}_lora_multiplier has {len(values)} values but "
            f"--{stage}_lora_weight has {len(weights)} paths."
        )
    return values


def validate_args(args: argparse.Namespace) -> None:
    required_paths: Iterable[Tuple[str, str]] = (
        ("input mask", args.input_mask),
        ("DiT", args.dit),
        ("VAE", args.vae),
        ("text encoder", args.text_encoder),
        *(("maskedit LoRA", path) for path in args.maskedit_lora_weight),
        *(("mask2image LoRA", path) for path in args.mask2image_lora_weight),
    )
    for label, value in required_paths:
        if not Path(value).exists():
            raise FileNotFoundError(f"{label} not found: {value}")

    height, width = args.image_size
    if height <= 0 or width <= 0 or height % 16 or width % 16:
        raise ValueError("--image_size values must be positive and divisible by 16.")
    if args.visualization_size <= 0:
        raise ValueError("--visualization_size must be positive.")
    if args.maskedit_infer_steps <= 0 or args.mask2image_infer_steps <= 0:
        raise ValueError("Inference steps must be positive.")
    for seed_name in ("seed", "maskedit_seed", "mask2image_seed"):
        seed_value = getattr(args, seed_name)
        if seed_value is not None and not 0 <= seed_value <= 2**32 - 1:
            raise ValueError(f"--{seed_name} must be in [0, 2^32 - 1], got {seed_value}.")
    if args.maskedit_fp8 and args.maskedit_fp8_scaled:
        raise ValueError("Choose at most one of --maskedit_fp8 and --maskedit_fp8_scaled.")
    if args.mask2image_fp8 and args.mask2image_fp8_scaled:
        raise ValueError("Choose at most one of --mask2image_fp8 and --mask2image_fp8_scaled.")
    if args.change_dilate < 0:
        raise ValueError("--change_dilate must be non-negative.")
    if args.before_image_attention_weight < 0:
        raise ValueError("--before_image_attention_weight must be non-negative.")
    if not 0.0 <= args.latent_blend_strength <= 1.0:
        raise ValueError("--latent_blend_strength must be in [0, 1].")
    if "attention" in args.consistency_mode and args.attn_mode != "torch":
        raise ValueError("Attention consistency requires --attn_mode torch.")
    if args.repair_confidence_distance < 0 or args.repair_ambiguity_margin < 0:
        raise ValueError("Palette-repair distance thresholds must be non-negative.")
    if args.repair_change_min_advantage < 0 or args.repair_spatial_color_tolerance < 0:
        raise ValueError("Palette-repair tolerances must be non-negative.")
    if args.repair_spatial_radius < 0 or args.repair_spatial_iterations < 0:
        raise ValueError("Spatial repair radius/iterations must be non-negative.")
    if not 0.0 <= args.repair_spatial_min_support <= 1.0:
        raise ValueError("--repair_spatial_min_support must be in [0, 1].")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device requested but torch.cuda.is_available() is false: {args.device}")


def sanitize_stem(path: Path) -> str:
    stem = re.sub(r"[^0-9A-Za-z._-]+", "_", path.stem).strip("._")
    return stem or "sample"


def srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert uint8 sRGB to CIE Lab (D65), vectorized with numpy."""
    srgb = rgb.astype(np.float32) / 255.0
    linear = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    matrix = np.asarray(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ],
        dtype=np.float32,
    )
    xyz = linear @ matrix.T
    xyz /= np.asarray([0.95047, 1.0, 1.08883], dtype=np.float32)
    delta = 6.0 / 29.0
    fxyz = np.where(xyz > delta**3, np.cbrt(xyz), xyz / (3.0 * delta**2) + 4.0 / 29.0)
    lab = np.empty_like(fxyz, dtype=np.float32)
    lab[..., 0] = 116.0 * fxyz[..., 1] - 16.0
    lab[..., 1] = 500.0 * (fxyz[..., 0] - fxyz[..., 1])
    lab[..., 2] = 200.0 * (fxyz[..., 1] - fxyz[..., 2])
    return lab


PALETTE_LAB = srgb_to_lab(EARTHVL_PALETTE.reshape(1, -1, 3))[0]


def palette_distances(rgb: np.ndarray) -> np.ndarray:
    lab = srgb_to_lab(rgb)
    diff = lab[..., None, :] - PALETTE_LAB[None, None, :, :]
    return np.sqrt(np.sum(diff * diff, axis=-1, dtype=np.float32)).astype(np.float32)


def exact_palette_mask(rgb: np.ndarray) -> np.ndarray:
    return np.any(np.all(rgb[..., None, :] == EARTHVL_PALETTE[None, None, :, :], axis=-1), axis=-1)


def class_counts(labels: np.ndarray) -> Dict[str, int]:
    counts = np.bincount(labels.reshape(-1), minlength=len(EARTHVL_CLASSES))
    return {name: int(counts[index]) for index, name in enumerate(EARTHVL_NAMES)}


def transition_counts(before_labels: np.ndarray, after_labels: np.ndarray) -> Dict[str, int]:
    num_classes = len(EARTHVL_CLASSES)
    pair_ids = before_labels.astype(np.int64) * num_classes + after_labels.astype(np.int64)
    counts = np.bincount(pair_ids.reshape(-1), minlength=num_classes * num_classes)
    result: Dict[str, int] = {}
    for before_id in range(num_classes):
        for after_id in range(num_classes):
            count = int(counts[before_id * num_classes + after_id])
            if count:
                result[f"{EARTHVL_NAMES[before_id]}->{EARTHVL_NAMES[after_id]}"] = count
    return result


def standardize_input_mask(input_path: Path, output_size: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    with Image.open(input_path) as image:
        source_rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)

    distances = palette_distances(source_rgb)
    source_labels = np.argmin(distances, axis=-1).astype(np.uint8)
    exact = exact_palette_mask(source_rgb)

    width, height = output_size
    label_image = Image.fromarray(source_labels, mode="L")
    if label_image.size != (width, height):
        label_image = label_image.resize((width, height), Image.Resampling.NEAREST)
    labels = np.asarray(label_image, dtype=np.uint8)
    rgb = EARTHVL_PALETTE[labels]

    nearest = np.min(distances, axis=-1)
    report = {
        "source_size": [int(source_rgb.shape[1]), int(source_rgb.shape[0])],
        "canonical_size": [width, height],
        "source_exact_palette_pixels": int(exact.sum()),
        "source_non_palette_pixels": int((~exact).sum()),
        "source_exact_palette_fraction": float(exact.mean()),
        "source_mean_nearest_lab_distance": float(nearest.mean()),
        "source_max_nearest_lab_distance": float(nearest.max()),
        "canonical_class_pixel_counts": class_counts(labels),
    }
    return rgb, labels, report


def local_majority(labels: np.ndarray, radius: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return local modal class and its support without smoothing every pixel."""
    if radius <= 0:
        return labels.copy(), np.ones(labels.shape, dtype=np.float32)

    kernel = 2 * radius + 1
    label_tensor = torch.from_numpy(labels.astype(np.int64, copy=False))
    best_support = torch.zeros(labels.shape, dtype=torch.float32)
    best_class = torch.zeros(labels.shape, dtype=torch.uint8)
    for class_id in range(len(EARTHVL_CLASSES)):
        membership = (label_tensor == class_id).to(torch.float32)[None, None]
        support = F.avg_pool2d(
            membership,
            kernel_size=kernel,
            stride=1,
            padding=radius,
            count_include_pad=False,
        )[0, 0]
        better = support > best_support
        best_support[better] = support[better]
        best_class[better] = class_id
    return best_class.numpy(), best_support.numpy()


def repair_edited_mask(
    raw_path: Path,
    before_labels: np.ndarray,
    args: argparse.Namespace,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    target_height, target_width = before_labels.shape
    with Image.open(raw_path) as image:
        raw_image = image.convert("RGB")
        original_raw_size = raw_image.size
        if raw_image.size != (target_width, target_height):
            raw_image = raw_image.resize((target_width, target_height), Image.Resampling.BILINEAR)
        raw_rgb = np.asarray(raw_image, dtype=np.uint8)

    distances = palette_distances(raw_rgb)
    nearest_labels = np.argmin(distances, axis=-1).astype(np.uint8)
    nearest_distance = np.take_along_axis(distances, nearest_labels[..., None], axis=-1)[..., 0]
    two_best = np.partition(distances, kth=1, axis=-1)[..., :2]
    two_best.sort(axis=-1)
    ambiguity_gap = two_best[..., 1] - two_best[..., 0]

    before_distance = np.take_along_axis(distances, before_labels[..., None], axis=-1)[..., 0]
    low_confidence = (nearest_distance > args.repair_confidence_distance) | (
        ambiguity_gap < args.repair_ambiguity_margin
    )
    labels = nearest_labels.copy()
    initial_change = labels != before_labels
    change_advantage = before_distance - nearest_distance
    weak_change = initial_change & (change_advantage < args.repair_change_min_advantage)

    # A low-confidence, isolated class flip is much more likely to be decoder
    # color noise than an intended edit.  Revert it when the local prediction
    # strongly agrees with the corresponding before class.  A coherent new
    # region is preserved because its neighborhood majority is the new class.
    initial_majority, initial_support = local_majority(nearest_labels, args.repair_spatial_radius)
    low_confidence_source_reversion = (
        initial_change
        & low_confidence
        & (initial_majority == before_labels)
        & (initial_support >= args.repair_spatial_min_support)
    )
    source_reversion = weak_change | low_confidence_source_reversion
    labels[source_reversion] = before_labels[source_reversion]

    spatial_candidate = low_confidence | source_reversion
    spatial_updates = 0

    for _iteration in range(args.repair_spatial_iterations):
        majority, support = local_majority(labels, args.repair_spatial_radius)
        majority_distance = np.take_along_axis(distances, majority[..., None], axis=-1)[..., 0]
        allowed = majority_distance <= nearest_distance + args.repair_spatial_color_tolerance
        update = spatial_candidate & (support >= args.repair_spatial_min_support) & allowed & (majority != labels)
        if not np.any(update):
            break
        spatial_updates += int(update.sum())
        labels[update] = majority[update]

    repaired_rgb = EARTHVL_PALETTE[labels]
    exact = exact_palette_mask(raw_rgb)
    final_change = labels != before_labels
    nearest_change = nearest_labels != before_labels

    report: Dict[str, Any] = {
        "raw_size": [int(original_raw_size[0]), int(original_raw_size[1])],
        "canonical_size": [target_width, target_height],
        "raw_exact_palette_pixels": int(exact.sum()),
        "raw_non_palette_pixels": int((~exact).sum()),
        "raw_exact_palette_fraction": float(exact.mean()),
        "mean_nearest_lab_distance": float(nearest_distance.mean()),
        "max_nearest_lab_distance": float(nearest_distance.max()),
        "low_confidence_pixels": int(low_confidence.sum()),
        "ambiguous_pixels": int((ambiguity_gap < args.repair_ambiguity_margin).sum()),
        "weak_change_pixels_reverted_to_before": int(weak_change.sum()),
        "low_confidence_changes_reverted_by_before_neighborhood": int(
            low_confidence_source_reversion.sum()
        ),
        "spatial_update_operations": spatial_updates,
        "pixels_changed_from_plain_nearest_mapping": int((labels != nearest_labels).sum()),
        "plain_nearest_change_pixels": int(nearest_change.sum()),
        "final_change_pixels": int(final_change.sum()),
        "final_change_fraction": float(final_change.mean()),
        "repaired_output_exact_palette_pixels": int(labels.size),
        "repaired_output_exact_palette_fraction": 1.0,
        "final_class_pixel_counts": class_counts(labels),
        "final_transition_pixel_counts": transition_counts(before_labels, labels),
        "thresholds": {
            "confidence_distance": args.repair_confidence_distance,
            "ambiguity_margin": args.repair_ambiguity_margin,
            "change_min_advantage": args.repair_change_min_advantage,
            "spatial_radius": args.repair_spatial_radius,
            "spatial_iterations": args.repair_spatial_iterations,
            "spatial_min_support": args.repair_spatial_min_support,
            "spatial_color_tolerance": args.repair_spatial_color_tolerance,
        },
    }
    if not np.all(exact_palette_mask(repaired_rgb)):
        raise AssertionError("Internal error: repaired mask contains non-EarthVL colors.")
    return repaired_rgb, labels, report


def stage_args(base_args: argparse.Namespace, stage: str) -> argparse.Namespace:
    result = copy.deepcopy(base_args)
    if stage == "maskedit":
        result.lora_weight = list(base_args.maskedit_lora_weight)
        result.lora_multiplier = list(base_args.maskedit_lora_multiplier)
        result.prompt = base_args.maskedit_prompt
        result.negative_prompt = base_args.maskedit_negative_prompt
        result.infer_steps = base_args.maskedit_infer_steps
        result.seed = base_args.maskedit_seed
        result.fp8 = base_args.maskedit_fp8
        result.fp8_scaled = base_args.maskedit_fp8_scaled
    elif stage == "mask2image":
        result.lora_weight = list(base_args.mask2image_lora_weight)
        result.lora_multiplier = list(base_args.mask2image_lora_multiplier)
        result.prompt = base_args.mask2image_prompt
        result.negative_prompt = base_args.mask2image_negative_prompt
        result.infer_steps = base_args.mask2image_infer_steps
        result.seed = base_args.mask2image_seed
        result.fp8 = base_args.mask2image_fp8
        result.fp8_scaled = base_args.mask2image_fp8_scaled
    else:
        raise ValueError(f"Unknown stage: {stage}")

    # Attributes expected by the existing generation helpers.
    result.no_resize_control = True
    result.output_type = "images"
    result.no_metadata = False
    result.save_merged_model = None
    result.devices = None
    result.pair_batch_size = 1
    return result


def run_maskedit_stage(args: argparse.Namespace, control_mask_path: Path, raw_output_path: Path) -> None:
    edit_args = stage_args(args, "maskedit")
    edit_args.control_image_path = [str(control_mask_path)]
    gen_settings = get_generation_settings(edit_args)
    device = gen_settings.device

    ae = None
    text_embedder = None
    dit_model = None
    image_data_list = None
    text_data_list = None
    latents = None
    try:
        logger.info("[1/3] Loading mask-edit VAE on %s", device)
        ae = flux2_utils.load_ae(edit_args.vae, dtype=torch.float32, device=device, disable_mmap=True)
        ae.to(device).eval().requires_grad_(False)
        log_gpu_memory(device, "Mask-edit: after VAE load")

        logger.info("[1/3] Loading mask-edit text encoder")
        model_info = flux2_utils.FLUX2_MODEL_INFO[edit_args.model_version]
        text_dtype = torch.float8_e4m3fn if edit_args.fp8_text_encoder else torch.bfloat16
        text_embedder = flux2_utils.load_text_embedder(
            model_info,
            edit_args.text_encoder,
            dtype=text_dtype,
            device=device,
            disable_mmap=True,
        )
        text_embedder.to(device)
        image_data_list = [prepare_image_inputs(edit_args, device, ae)]
        text_data_list = encode_prompts_batch([edit_args], text_embedder, device)

        # The text encoder is no longer needed; release it before loading the 9B DiT.
        text_embedder = None
        gc.collect()
        clean_memory_on_device(device)

        logger.info("[1/3] Loading mask-edit DiT + LoRA")
        dit_model = load_dit_model(edit_args, device, gen_settings.dit_weight_dtype)
        with torch.no_grad():
            latents = generate_batch([edit_args], image_data_list, text_data_list, gen_settings, dit_model)
        decoded = decode_latent_resident(ae, latents[0], device)
        save_decoded_image(decoded, str(raw_output_path))
        logger.info("[1/3] Raw edited mask saved: %s", raw_output_path)
    finally:
        # Drop every reference before the next stage loads a different LoRA.
        latents = None
        text_data_list = None
        image_data_list = None
        dit_model = None
        text_embedder = None
        ae = None
        gc.collect()
        clean_memory_on_device(device)


def run_mask2image_stage(
    args: argparse.Namespace,
    before_mask_path: Path,
    after_mask_path: Path,
    before_image_path: Path,
    after_image_path: Path,
    manifest_path: Path,
) -> None:
    """Generate one pair with independent before/after text conditions."""
    image_args = stage_args(args, "mask2image")
    gen_settings = get_generation_settings(image_args)
    device = gen_settings.device

    before_args = copy.deepcopy(image_args)
    before_args.prompt = args.before_mask2image_prompt
    before_args.control_image_path = [str(before_mask_path)]

    after_args = copy.deepcopy(image_args)
    after_args.prompt = args.mask2image_prompt
    after_args.control_image_path = [str(after_mask_path), str(before_image_path)]

    text_embedder = None
    text_data_list = None
    ae = None
    dit_model = None
    before_image_data = None
    after_image_data = None
    before_latents = None
    before_latent_cpu = None
    after_latents = None
    try:
        logger.info("[3/3] Encoding independent before/after mask2image prompts")
        model_info = flux2_utils.FLUX2_MODEL_INFO[image_args.model_version]
        text_dtype = torch.float8_e4m3fn if image_args.fp8_text_encoder else torch.bfloat16
        text_embedder = flux2_utils.load_text_embedder(
            model_info,
            image_args.text_encoder,
            dtype=text_dtype,
            device=device,
            disable_mmap=True,
        )
        text_embedder.to(device)
        text_data_list = encode_prompts_batch([before_args, after_args], text_embedder, device)
        for cond, uncond in text_data_list:
            cond["ctx_vec"] = cond["ctx_vec"].detach().cpu()
            if uncond is not None:
                uncond["ctx_vec"] = uncond["ctx_vec"].detach().cpu()

        text_embedder = None
        gc.collect()
        clean_memory_on_device(device)

        logger.info("[3/3] Loading mask2image VAE on %s", device)
        ae = flux2_utils.load_ae(image_args.vae, dtype=torch.float32, device=device, disable_mmap=True)
        ae.to(device).eval().requires_grad_(False)
        log_gpu_memory(device, "Mask2image: after VAE load")

        logger.info("[3/3] Loading mask2image DiT + LoRA")
        dit_model = load_dit_model(image_args, device, gen_settings.dit_weight_dtype)
        install_reference_attention_forward(dit_model)
        log_gpu_memory(device, "Mask2image: after DiT load")

        logger.info("[3/3] Generating before image with prompt: %s", before_args.prompt)
        before_image_data = prepare_image_inputs(before_args, device, ae)
        with torch.no_grad():
            before_latents = generate_batch_consistent(
                [before_args],
                [before_image_data],
                [text_data_list[0]],
                gen_settings,
                dit_model,
            )
        before_decoded = decode_latent_resident(ae, before_latents[0], device)
        save_decoded_image(before_decoded, str(before_image_path))
        before_latent_cpu = before_latents[0].detach().cpu()
        before_latents = None
        before_image_data = None
        before_decoded = None
        gc.collect()
        clean_memory_on_device(device)

        logger.info("[3/3] Generating after image with prompt: %s", after_args.prompt)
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
                [text_data_list[1]],
                gen_settings,
                dit_model,
                nonchange_masks=nonchange_batch,
                use_reference_attention="attention" in args.consistency_mode,
                before_image_attention_weight=args.before_image_attention_weight,
            )

        effective_blend_strength = args.latent_blend_strength
        if args.consistency_mode in {"latent_blend", "attention_latent_blend"} and effective_blend_strength == 0:
            effective_blend_strength = 1.0
        if effective_blend_strength > 0:
            after_latents = apply_nonchange_latent_blend(
                after_latents,
                before_latent_cpu.unsqueeze(0),
                nonchange_batch,
                effective_blend_strength,
            )

        after_decoded = decode_latent_resident(ae, after_latents[0], device)
        save_decoded_image(after_decoded, str(after_image_path))

        records = (
            {
                "phase": "before",
                "mask_path": str(before_mask_path),
                "output_path": str(before_image_path),
                "seed": args.mask2image_seed,
                "prompt": before_args.prompt,
                "consistency_mode": args.consistency_mode,
            },
            {
                "phase": "after",
                "mask_path": str(after_mask_path),
                "before_reference_path": str(before_image_path),
                "output_path": str(after_image_path),
                "seed": args.mask2image_seed,
                "prompt": after_args.prompt,
                "consistency_mode": args.consistency_mode,
                "change_dilate": args.change_dilate,
                "before_image_attention_weight": args.before_image_attention_weight,
                "latent_blend_strength": args.latent_blend_strength,
                "effective_latent_blend_strength": effective_blend_strength,
            },
        )
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        with manifest_path.open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        logger.info("[3/3] Saved before image: %s", before_image_path)
        logger.info("[3/3] Saved after image: %s", after_image_path)
    finally:
        after_latents = None
        before_latent_cpu = None
        before_latents = None
        after_image_data = None
        before_image_data = None
        dit_model = None
        ae = None
        text_data_list = None
        text_embedder = None
        gc.collect()
        clean_memory_on_device(device)


def save_rgb(path: Path, rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb.astype(np.uint8), mode="RGB").save(path)


def save_change_map(path: Path, before_labels: np.ndarray, after_labels: np.ndarray) -> None:
    # Match the dataset convention: unchanged is white; changed uses after class color.
    change_rgb = np.full((*after_labels.shape, 3), (255, 255, 255), dtype=np.uint8)
    changed = before_labels != after_labels
    change_rgb[changed] = EARTHVL_PALETTE[after_labels[changed]]
    save_rgb(path, change_rgb)


def save_binary_change_map(path: Path, before_labels: np.ndarray, after_labels: np.ndarray) -> None:
    """Save an unambiguous binary label, including changes into white background."""
    path.parent.mkdir(parents=True, exist_ok=True)
    changed = np.where(before_labels != after_labels, 255, 0).astype(np.uint8)
    Image.fromarray(changed).save(path)


def load_and_resize(path: Path, size: Tuple[int, int], is_mask: bool) -> Image.Image:
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        resampling = Image.Resampling.NEAREST if is_mask else Image.Resampling.LANCZOS
        return rgb.resize(size, resampling)


def create_comparison(
    before_mask_path: Path,
    after_mask_path: Path,
    before_image_path: Path,
    after_image_path: Path,
    output_path: Path,
    tile_size: int,
    change_fraction: float,
) -> None:
    tile = (tile_size, tile_size)
    title_height = 38
    gap = 8
    background = (28, 31, 36)
    canvas = Image.new("RGB", (tile_size * 2 + gap, (tile_size + title_height) * 2 + gap), background)
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    entries = (
        ("Before mask", before_mask_path, True, 0, 0),
        ("After mask (repaired)", after_mask_path, True, tile_size + gap, 0),
        ("Before image", before_image_path, False, 0, tile_size + title_height + gap),
        ("After image", after_image_path, False, tile_size + gap, tile_size + title_height + gap),
    )
    for title, path, is_mask, x, y in entries:
        draw.rectangle((x, y, x + tile_size - 1, y + title_height - 1), fill=(42, 46, 54))
        suffix = f" | changed {change_fraction:.2%}" if title.startswith("After mask") else ""
        draw.text((x + 10, y + 12), title + suffix, font=font, fill=(245, 245, 245))
        panel = load_and_resize(path, tile, is_mask=is_mask)
        canvas.paste(panel, (x, y + title_height))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def preflight_outputs(paths: Sequence[Path], overwrite: bool) -> None:
    existing = [path for path in paths if path.exists()]
    if existing and not overwrite:
        formatted = "\n".join(f"  - {path}" for path in existing)
        raise FileExistsError(f"Output files already exist; use --overwrite to replace this sample:\n{formatted}")
    if overwrite:
        for path in existing:
            if path.is_file():
                path.unlink()


def main() -> None:
    args = parse_args()
    logger.info(
        "Resolved seeds: maskedit=%s (%s), mask2image=%s (%s; shared by before/after)",
        args.maskedit_seed,
        args.maskedit_seed_source,
        args.mask2image_seed,
        args.mask2image_seed_source,
    )
    input_path = Path(args.input_mask).resolve()
    save_root = Path(args.save_path).resolve()
    sample_name = f"{sanitize_stem(input_path)}.png"

    before_mask_path = save_root / "masks" / "before" / sample_name
    after_mask_path = save_root / "masks" / "after" / sample_name
    raw_after_mask_path = save_root / "masks" / "after_raw" / sample_name
    change_mask_path = save_root / "masks" / "change" / sample_name
    binary_change_mask_path = save_root / "masks" / "change_binary" / sample_name
    before_image_path = save_root / "images" / "before" / sample_name
    after_image_path = save_root / "images" / "after" / sample_name
    comparison_path = save_root / f"comparison_{Path(sample_name).stem}.png"
    palette_report_path = save_root / f"palette_report_{Path(sample_name).stem}.json"
    pipeline_manifest_path = save_root / f"pipeline_manifest_{Path(sample_name).stem}.json"
    mask2image_manifest_path = save_root / "images" / f"mask2image_manifest_{Path(sample_name).stem}.jsonl"

    outputs = (
        before_mask_path,
        after_mask_path,
        raw_after_mask_path,
        change_mask_path,
        binary_change_mask_path,
        before_image_path,
        after_image_path,
        comparison_path,
        palette_report_path,
        pipeline_manifest_path,
        mask2image_manifest_path,
    )
    preflight_outputs(outputs, args.overwrite)
    for directory in (
        before_mask_path.parent,
        after_mask_path.parent,
        raw_after_mask_path.parent,
        change_mask_path.parent,
        before_image_path.parent,
        after_image_path.parent,
    ):
        directory.mkdir(parents=True, exist_ok=True)

    canonical_size = (args.image_size[1], args.image_size[0])
    before_rgb, before_labels, before_report = standardize_input_mask(input_path, canonical_size)
    save_rgb(before_mask_path, before_rgb)
    logger.info("Canonical before mask saved: %s", before_mask_path)

    run_maskedit_stage(args, before_mask_path, raw_after_mask_path)

    logger.info("[2/3] Repairing edited mask into the exact EarthVL palette")
    after_rgb, after_labels, after_report = repair_edited_mask(raw_after_mask_path, before_labels, args)
    save_rgb(after_mask_path, after_rgb)
    save_change_map(change_mask_path, before_labels, after_labels)
    save_binary_change_map(binary_change_mask_path, before_labels, after_labels)
    palette_report = {
        "palette": [
            {"class_id": index, "name": name, "rgb": list(color)}
            for index, (name, color) in enumerate(EARTHVL_CLASSES)
        ],
        "before_mask": before_report,
        "edited_mask_repair": after_report,
    }
    write_json(palette_report_path, palette_report)
    logger.info(
        "[2/3] Repaired mask saved: %s (change fraction %.2f%%)",
        after_mask_path,
        after_report["final_change_fraction"] * 100.0,
    )
    if after_report["final_change_pixels"] == 0:
        logger.warning("The repaired after mask has no semantic change relative to the before mask.")
    elif after_report["final_change_fraction"] > 0.90:
        logger.warning("More than 90%% of mask pixels changed; inspect the raw/repaired masks and palette report.")

    logger.info("[3/3] Generating before/after images with separate prompts")
    run_mask2image_stage(
        args,
        before_mask_path,
        after_mask_path,
        before_image_path,
        after_image_path,
        mask2image_manifest_path,
    )
    gc.collect()
    clean_memory_on_device(torch.device(args.device))

    if not before_image_path.exists() or not after_image_path.exists():
        raise RuntimeError(
            "mask2image stage returned without both expected images: "
            f"before={before_image_path.exists()} after={after_image_path.exists()}"
        )

    create_comparison(
        before_mask_path,
        after_mask_path,
        before_image_path,
        after_image_path,
        comparison_path,
        args.visualization_size,
        after_report["final_change_fraction"],
    )

    manifest: Dict[str, Any] = {
        "input_mask": str(input_path),
        "sample_name": sample_name,
        "model_version": args.model_version,
        "image_size": list(args.image_size),
        "maskedit": {
            "prompt": args.maskedit_prompt,
            "seed": args.maskedit_seed,
            "seed_source": args.maskedit_seed_source,
            "infer_steps": args.maskedit_infer_steps,
            "lora_weight": [str(Path(path).resolve()) for path in args.maskedit_lora_weight],
            "lora_multiplier": args.maskedit_lora_multiplier,
            "fp8": args.maskedit_fp8,
            "fp8_scaled": args.maskedit_fp8_scaled,
        },
        "mask2image": {
            "before_prompt": args.before_mask2image_prompt,
            "after_prompt": args.mask2image_prompt,
            "seed": args.mask2image_seed,
            "seed_source": args.mask2image_seed_source,
            "infer_steps": args.mask2image_infer_steps,
            "lora_weight": [str(Path(path).resolve()) for path in args.mask2image_lora_weight],
            "lora_multiplier": args.mask2image_lora_multiplier,
            "fp8": args.mask2image_fp8,
            "fp8_scaled": args.mask2image_fp8_scaled,
            "consistency_mode": args.consistency_mode,
            "change_dilate": args.change_dilate,
            "before_image_attention_weight": args.before_image_attention_weight,
            "latent_blend_strength": args.latent_blend_strength,
        },
        "outputs": {
            "before_mask": str(before_mask_path),
            "raw_edited_mask": str(raw_after_mask_path),
            "after_mask": str(after_mask_path),
            "change_mask": str(change_mask_path),
            "binary_change_mask": str(binary_change_mask_path),
            "before_image": str(before_image_path),
            "after_image": str(after_image_path),
            "comparison": str(comparison_path),
            "palette_report": str(palette_report_path),
            "mask2image_manifest": str(mask2image_manifest_path),
        },
        "final_change_pixels": after_report["final_change_pixels"],
        "final_change_fraction": after_report["final_change_fraction"],
    }
    write_json(pipeline_manifest_path, manifest)

    logger.info("Pipeline complete. Result root: %s", save_root)
    logger.info("Comparison: %s", comparison_path)


if __name__ == "__main__":
    main()
