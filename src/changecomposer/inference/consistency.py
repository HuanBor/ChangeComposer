import argparse
import copy
import gc
import json
import logging
import multiprocessing as mp
import queue
import random
import sys
from pathlib import Path
from types import MethodType
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image



from musubi_tuner.flux_2 import flux2_utils  # noqa: E402
from musubi_tuner.flux_2.flux2_models import timestep_embedding  # noqa: E402
from musubi_tuner.flux_2_generate_image import (  # noqa: E402
    GenerationSettings,
    get_generation_settings,
    load_dit_model,
    prepare_image_inputs,
    setup_parser_compile,
)
from musubi_tuner.modules.attention import AttentionParams  # noqa: E402
from musubi_tuner.utils.device_utils import clean_memory_on_device  # noqa: E402

from changecomposer.inference.mask2image_base import (  # noqa: E402
    DEFAULT_PROMPT,
    assign_pair_seeds,
    combine_worker_manifests,
    encode_prompt_once,
    list_pairs,
    normalize_devices,
    split_pairs_for_workers,
)
from changecomposer.inference.maskedit_resident import (  # noqa: E402
    decode_latent_resident,
    log_gpu_memory,
    save_decoded_image,
    write_manifest_line,
)


logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Resident-GPU before/after mask2image generation with scene consistency. "
            "The after image is conditioned on after_mask plus the generated before image, "
            "and the before-image reference tokens are attention-masked to non-change regions."
        )
    )

    parser.add_argument('--triplets_dir', type=str, required=True)
    parser.add_argument("--before_dirname", type=str, default="before", help="Name of before-mask subdirectory.")
    parser.add_argument("--after_dirname", type=str, default="after", help="Name of after-mask subdirectory.")
    parser.add_argument("--save_path", type=str, required=True, help="Directory to save generated image pairs.")
    parser.add_argument("--manifest_name", type=str, default="mask2image_pairs_consistent_manifest.jsonl")
    parser.add_argument("--prompt", type=str, default=DEFAULT_PROMPT, help="Mask2image prompt.")
    parser.add_argument("--negative_prompt", type=str, default=None, help="Negative prompt.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing generated images.")
    parser.add_argument("--start_index", type=int, default=0, help="Skip pairs before this sorted pair index.")
    parser.add_argument("--limit", type=int, default=None, help="Maximum number of before/after pairs to process.")
    parser.add_argument("--pair_batch_size", type=int, default=1, help="Pairs processed together per GPU worker.")
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional fixed seed. When set, every before/after pair uses this same seed.",
    )

    parser.add_argument("--dit", type=str, required=True, help="DiT safetensors path or directory.")
    parser.add_argument("--vae", type=str, required=True, help="VAE/AE safetensors path or directory.")
    parser.add_argument("--text_encoder", type=str, required=True, help="Text encoder path.")
    parser.add_argument("--disable_numpy_memmap", action="store_true", help="Disable numpy memmap when loading safetensors.")

    parser.add_argument("--lora_weight", type=str, nargs="*", default=None, help="LoRA weight path(s).")
    parser.add_argument("--lora_multiplier", type=float, nargs="*", default=1.0, help="LoRA multiplier(s).")
    parser.add_argument("--include_patterns", type=str, nargs="*", default=None, help="LoRA module include patterns.")
    parser.add_argument("--exclude_patterns", type=str, nargs="*", default=None, help="LoRA module exclude patterns.")
    parser.add_argument("--lycoris", action="store_true", help="Use lycoris for inference.")
    parser.add_argument("--save_merged_model", type=str, default=None, help="Save merged DiT model and skip inference.")

    parser.add_argument("--guidance_scale", type=float, default=4.0, help="CFG scale for non-distilled models.")
    parser.add_argument("--embedded_cfg_scale", type=float, default=4.0, help="Embedded CFG scale.")
    parser.add_argument("--image_size", type=int, nargs=2, default=[1024, 1024], help="Image size: height width.")
    parser.add_argument("--no_resize_control", action="store_true", help="Do not resize control masks.")
    parser.add_argument("--infer_steps", type=int, default=30, help="Inference steps.")
    parser.add_argument("--flow_shift", type=float, default=None, help="Flow matching shift.")
    parser.add_argument("--fp8", action="store_true", help="Use fp8 for DiT model.")
    parser.add_argument("--fp8_scaled", action="store_true", help="Use scaled fp8 for DiT.")
    parser.add_argument("--fp8_text_encoder", action="store_true", help="Use fp8 for text encoder.")
    parser.add_argument("--device", type=str, default=None, help="Device. Default: cuda if available else cpu.")
    parser.add_argument("--devices", type=str, nargs="*", default=None, help="Optional devices, e.g. cuda:0 cuda:1.")
    parser.add_argument(
        "--attn_mode",
        type=str,
        default="torch",
        choices=["flash", "torch", "sageattn", "xformers", "sdpa"],
        help="Attention mode. Consistency attention masks require torch.",
    )
    parser.add_argument("--blocks_to_swap", type=int, default=0, help="Number of DiT blocks to swap to CPU.")
    parser.add_argument("--use_pinned_memory_for_block_swap", action="store_true")
    parser.add_argument("--output_type", type=str, default="images", choices=["images"])
    parser.add_argument("--no_metadata", action="store_true", help="Do not write metadata to manifest.")

    parser.add_argument(
        "--consistency_mode",
        type=str,
        default="attention",
        choices=["attention", "latent_blend", "attention_latent_blend"],
        help=(
            "attention: mask before-image reference tokens to non-change regions; "
            "latent_blend: no attention mask, blend final non-change latents from before; "
            "attention_latent_blend: use both."
        ),
    )
    parser.add_argument(
        "--change_dilate",
        type=int,
        default=3,
        help="Dilate changed mask by this many pixels before downsampling to latent tokens.",
    )
    parser.add_argument(
        "--before_image_attention_weight",
        type=float,
        default=1.0,
        help=(
            "Attention strength for the generated-before-image control in non-change regions. "
            "1.0 keeps the default strength, values below 1 weaken it, 0 disables it, values above 1 strengthen it."
        ),
    )
    parser.add_argument(
        "--latent_blend_strength",
        type=float,
        default=0.0,
        help="Blend final after latents with before latents in non-change regions. 1.0 is hard copy.",
    )

    setup_parser_compile(parser)
    flux2_utils.add_model_version_args(parser)

    args = parser.parse_args()
    if args.pair_batch_size <= 0:
        raise ValueError("--pair_batch_size must be positive.")
    if args.change_dilate < 0:
        raise ValueError("--change_dilate must be non-negative.")
    if args.before_image_attention_weight < 0:
        raise ValueError("--before_image_attention_weight must be non-negative.")
    if args.latent_blend_strength < 0 or args.latent_blend_strength > 1:
        raise ValueError("--latent_blend_strength must be in [0, 1].")
    if "attention" in args.consistency_mode and args.attn_mode != "torch":
        raise ValueError("Reference attention masking currently requires --attn_mode torch.")
    return args


def make_prompt_args(base_args: argparse.Namespace, control_paths: List[Path], seed: int) -> argparse.Namespace:
    prompt_args = copy.deepcopy(base_args)
    prompt_args.prompt = base_args.prompt
    prompt_args.control_image_path = [str(path) for path in control_paths]
    prompt_args.seed = seed
    return prompt_args


def install_reference_attention_forward(model: Any) -> None:
    if getattr(model, "_reference_attention_forward_installed", False):
        return

    def forward_with_reference_attention(
        self,
        x: torch.Tensor,
        x_ids: torch.Tensor,
        timesteps: torch.Tensor,
        ctx: torch.Tensor,
        ctx_ids: torch.Tensor,
        guidance: Optional[torch.Tensor],
    ) -> torch.Tensor:
        num_txt_tokens = ctx.shape[1]

        timestep_emb = timestep_embedding(timesteps, 256)
        del timesteps
        vec = self.time_in(timestep_emb)
        del timestep_emb
        if self.use_guidance_embed:
            guidance_emb = timestep_embedding(guidance, 256)
            vec = vec + self.guidance_in(guidance_emb)
            del guidance_emb

        double_block_mod_img = self.double_stream_modulation_img(vec)
        double_block_mod_txt = self.double_stream_modulation_txt(vec)
        single_block_mod, _ = self.single_stream_modulation(vec)

        img = self.img_in(x)
        del x
        txt = self.txt_in(ctx)
        del ctx
        pe_x = self.pe_embedder(x_ids)
        del x_ids
        pe_ctx = self.pe_embedder(ctx_ids)
        del ctx_ids

        attn_params = AttentionParams.create_attention_params(self.attn_mode, self.split_attn)
        reference_attention_mask = getattr(self, "_reference_attention_mask", None)
        if reference_attention_mask is not None:
            attn_params.attention_mask = reference_attention_mask

        for block_idx, block in enumerate(self.double_blocks):
            if self.blocks_to_swap:
                self.offloader_double.wait_for_block(block_idx)

            img, txt = block(img, txt, pe_x, pe_ctx, double_block_mod_img, double_block_mod_txt, attn_params)

            if self.blocks_to_swap:
                self.offloader_double.submit_move_blocks_forward(self.double_blocks, block_idx)

        del double_block_mod_img, double_block_mod_txt

        img = torch.cat((txt, img), dim=1)
        del txt
        pe = torch.cat((pe_ctx, pe_x), dim=2)
        del pe_ctx, pe_x

        for block_idx, block in enumerate(self.single_blocks):
            if self.blocks_to_swap:
                self.offloader_single.wait_for_block(block_idx)

            img = block(img, pe, single_block_mod, attn_params)

            if self.blocks_to_swap:
                self.offloader_single.submit_move_blocks_forward(self.single_blocks, block_idx)

        del single_block_mod, pe

        img = img.to(vec.device)
        img = img[:, num_txt_tokens:, ...]
        img = self.final_layer(img, vec)
        return img

    model.forward = MethodType(forward_with_reference_attention, model)
    model._reference_attention_mask = None
    model._reference_attention_forward_installed = True


def read_change_nonchange_tokens(
    before_mask_path: str,
    after_mask_path: str,
    image_height: int,
    image_width: int,
    token_height: int,
    token_width: int,
    dilate_pixels: int,
) -> torch.Tensor:
    before = Image.open(before_mask_path).convert("RGB").resize((image_width, image_height), Image.Resampling.NEAREST)
    after = Image.open(after_mask_path).convert("RGB").resize((image_width, image_height), Image.Resampling.NEAREST)
    before_np = np.asarray(before)
    after_np = np.asarray(after)
    changed = np.any(before_np != after_np, axis=-1)

    changed_t = torch.from_numpy(changed).to(torch.float32)[None, None]
    if dilate_pixels > 0:
        kernel_size = 2 * dilate_pixels + 1
        changed_t = F.max_pool2d(changed_t, kernel_size=kernel_size, stride=1, padding=dilate_pixels)

    token_changed = F.interpolate(changed_t, size=(token_height, token_width), mode="area") > 0
    return ~token_changed[0, 0]


def resize_token_mask(mask: torch.Tensor, height: int, width: int) -> torch.Tensor:
    if mask.shape == (height, width):
        return mask
    resized = F.interpolate(mask[None, None].to(torch.float32), size=(height, width), mode="nearest")
    return resized[0, 0] > 0.5


def build_reference_attention_mask(
    nonchange_masks: torch.Tensor,
    txt_len: int,
    img_len: int,
    ref_lengths: List[int],
    ref_shapes: List[Tuple[int, int]],
    before_image_attention_weight: float,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    if len(ref_lengths) < 2:
        raise ValueError("After generation needs two controls: [after_mask, before_generated_image].")

    before_ref_offset = sum(ref_lengths[:1])
    before_ref_len = ref_lengths[1]
    before_ref_h, before_ref_w = ref_shapes[1]
    total_img_len = img_len + sum(ref_lengths)
    total_len = txt_len + total_img_len

    estimated_mb = nonchange_masks.shape[0] * total_len * total_len * 2 / 1024**2
    logger.info(
        "Building reference attention bias: B=%s L=%s before_weight=%.3f approx_bf16=%.1fMB",
        nonchange_masks.shape[0],
        total_len,
        before_image_attention_weight,
        estimated_mb,
    )

    weights = torch.ones((nonchange_masks.shape[0], 1, total_len, total_len), dtype=torch.float32, device=device)
    gen_start = txt_len
    gen_end = gen_start + img_len
    before_start = txt_len + img_len + before_ref_offset
    before_end = before_start + before_ref_len

    # Disable before-image reference tokens as keys globally. Re-enable them only for
    # generated-image queries whose spatial token belongs to the non-change area.
    weights[:, :, :, before_start:before_end] = 0.0

    for batch_idx in range(nonchange_masks.shape[0]):
        keep_gen = nonchange_masks[batch_idx].flatten().to(device=device, dtype=torch.bool)
        if keep_gen.numel() != img_len:
            raise ValueError(f"Generated mask/token mismatch: mask={keep_gen.numel()} tokens={img_len}")

        keep_before = resize_token_mask(nonchange_masks[batch_idx], before_ref_h, before_ref_w)
        keep_before = keep_before.flatten().to(device=device, dtype=torch.bool)
        if keep_before.numel() != before_ref_len:
            raise ValueError(f"Reference mask/token mismatch: mask={keep_before.numel()} tokens={before_ref_len}")

        gen_to_before = (keep_gen[:, None] & keep_before[None, :]).to(torch.float32) * before_image_attention_weight
        before_to_gen = gen_to_before.transpose(0, 1)
        before_self = (keep_before[:, None] & keep_before[None, :]).to(torch.float32)

        weights[batch_idx, 0, gen_start:gen_end, before_start:before_end] = gen_to_before
        weights[batch_idx, 0, before_start:before_end, gen_start:gen_end] = before_to_gen
        weights[batch_idx, 0, before_start:before_end, before_start:before_end] = before_self

    return torch.log(weights).to(dtype=dtype)


def denoise_with_optional_attention(
    model: Any,
    img: torch.Tensor,
    img_ids: torch.Tensor,
    txt: torch.Tensor,
    txt_ids: torch.Tensor,
    timesteps: List[float],
    guidance: float,
    model_version_guidance_distilled: bool,
    uncond_txt: Optional[torch.Tensor] = None,
    uncond_txt_ids: Optional[torch.Tensor] = None,
    img_cond_seq: Optional[torch.Tensor] = None,
    img_cond_seq_ids: Optional[torch.Tensor] = None,
    attention_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    model._reference_attention_mask = attention_mask
    try:
        if model_version_guidance_distilled:
            guidance_vec = torch.full((img.shape[0],), guidance, device=img.device, dtype=img.dtype)
            for t_curr, t_prev in zip(timesteps[:-1], timesteps[1:]):
                t_vec = torch.full((img.shape[0],), t_curr, dtype=img.dtype, device=img.device)
                img_input = img
                img_input_ids = img_ids
                if img_cond_seq is not None:
                    img_input = torch.cat((img_input, img_cond_seq), dim=1)
                    img_input_ids = torch.cat((img_input_ids, img_cond_seq_ids), dim=1)

                with torch.no_grad(), torch.autocast(device_type=img.device.type, dtype=img.dtype):
                    pred = model(x=img_input, x_ids=img_input_ids, timesteps=t_vec, ctx=txt, ctx_ids=txt_ids, guidance=guidance_vec)

                if img_cond_seq is not None:
                    pred = pred[:, : img.shape[1]]
                img = img + (t_prev - t_curr) * pred
        else:
            if uncond_txt is None or uncond_txt_ids is None:
                raise ValueError("CFG denoising requires uncond text embeddings.")
            for t_curr, t_prev in zip(timesteps[:-1], timesteps[1:]):
                t_vec = torch.full((img.shape[0],), t_curr, dtype=img.dtype, device=img.device)
                img_input = img
                img_input_ids = img_ids
                if img_cond_seq is not None:
                    img_input = torch.cat((img_input, img_cond_seq), dim=1)
                    img_input_ids = torch.cat((img_input_ids, img_cond_seq_ids), dim=1)

                with torch.no_grad(), torch.autocast(device_type=img.device.type, dtype=img.dtype):
                    pred_cond = model(x=img_input, x_ids=img_input_ids, timesteps=t_vec, ctx=txt, ctx_ids=txt_ids, guidance=None)
                    pred_uncond = model(
                        x=img_input,
                        x_ids=img_input_ids,
                        timesteps=t_vec,
                        ctx=uncond_txt,
                        ctx_ids=uncond_txt_ids,
                        guidance=None,
                    )

                if img_cond_seq is not None:
                    pred_cond = pred_cond[:, : img.shape[1]]
                    pred_uncond = pred_uncond[:, : img.shape[1]]
                pred = pred_uncond + guidance * (pred_cond - pred_uncond)
                img = img + (t_prev - t_curr) * pred
    finally:
        model._reference_attention_mask = None
    return img


def generate_batch_consistent(
    prompt_args_list: List[argparse.Namespace],
    image_data_list: List[Tuple[int, int, Optional[List[torch.Tensor]]]],
    text_data_list: List[Tuple[Dict[str, Any], Optional[Dict[str, Any]]]],
    gen_settings: GenerationSettings,
    model: Any,
    nonchange_masks: Optional[torch.Tensor] = None,
    use_reference_attention: bool = False,
    before_image_attention_weight: float = 1.0,
) -> torch.Tensor:
    if not prompt_args_list:
        raise ValueError("prompt_args_list is empty.")

    device = gen_settings.device
    model_version_info = flux2_utils.FLUX2_MODEL_INFO[prompt_args_list[0].model_version]

    heights = {item[0] for item in image_data_list}
    widths = {item[1] for item in image_data_list}
    if len(heights) != 1 or len(widths) != 1:
        raise ValueError(f"All items in one batch must have the same image size, got heights={heights}, widths={widths}")
    height = next(iter(heights))
    width = next(iter(widths))

    noise_list = []
    packed_latent_height, packed_latent_width = height // 16, width // 16
    for prompt_args in prompt_args_list:
        seed_g = torch.Generator(device="cpu")
        seed_g.manual_seed(prompt_args.seed)
        noise = torch.randn(128, packed_latent_height, packed_latent_width, dtype=torch.float32, generator=seed_g, device="cpu")
        noise_list.append(noise)

    ctx_vec = torch.cat([item[0]["ctx_vec"] for item in text_data_list], dim=0).to(device, dtype=torch.bfloat16)
    ctx, ctx_ids = flux2_utils.prc_txt(ctx_vec)

    if text_data_list[0][1] is None:
        ctx_null, ctx_null_ids = None, None
    else:
        negative_ctx_vec = torch.cat([item[1]["ctx_vec"] for item in text_data_list], dim=0).to(device, dtype=torch.bfloat16)
        ctx_null, ctx_null_ids = flux2_utils.prc_txt(negative_ctx_vec)

    noise_batch = torch.stack(noise_list, dim=0).to(device, dtype=torch.bfloat16)
    x, x_ids = flux2_utils.prc_img(noise_batch)

    first_control_latent = image_data_list[0][2]
    if first_control_latent is not None:
        num_refs = len(first_control_latent)
        batched_control_latent = []
        ref_lengths = []
        ref_shapes = []
        for ref_idx in range(num_refs):
            ref_latents = [image_data[2][ref_idx] for image_data in image_data_list]
            batched_ref = torch.stack(ref_latents, dim=0)
            batched_control_latent.append(batched_ref)
            ref_shapes.append((batched_ref.shape[-2], batched_ref.shape[-1]))
            ref_lengths.append(batched_ref.shape[-2] * batched_ref.shape[-1])
        ref_tokens, ref_ids = flux2_utils.pack_control_latent(batched_control_latent)
        ref_tokens = ref_tokens.to(device, dtype=torch.bfloat16)
        ref_ids = ref_ids.to(device)
    else:
        ref_tokens = None
        ref_ids = None
        ref_lengths = []
        ref_shapes = []

    attention_mask = None
    if use_reference_attention:
        if nonchange_masks is None:
            raise ValueError("nonchange_masks is required when use_reference_attention=True.")
        attention_mask = build_reference_attention_mask(
            nonchange_masks=nonchange_masks,
            txt_len=ctx.shape[1],
            img_len=x.shape[1],
            ref_lengths=ref_lengths,
            ref_shapes=ref_shapes,
            before_image_attention_weight=before_image_attention_weight,
            device=device,
            dtype=x.dtype,
        )

    timesteps = flux2_utils.get_schedule(prompt_args_list[0].infer_steps, x.shape[1], prompt_args_list[0].flow_shift)
    logger.info(
        "Sampling consistent batch_size=%s, image_size=%sx%s, infer_steps=%s, refs=%s, attention_mask=%s, before_weight=%.3f",
        len(prompt_args_list),
        height,
        width,
        prompt_args_list[0].infer_steps,
        len(ref_lengths),
        attention_mask is not None,
        before_image_attention_weight,
    )

    x = denoise_with_optional_attention(
        model=model,
        img=x,
        img_ids=x_ids,
        txt=ctx,
        txt_ids=ctx_ids,
        timesteps=timesteps,
        guidance=prompt_args_list[0].embedded_cfg_scale if model_version_info.guidance_distilled else prompt_args_list[0].guidance_scale,
        model_version_guidance_distilled=model_version_info.guidance_distilled,
        uncond_txt=ctx_null,
        uncond_txt_ids=ctx_null_ids,
        img_cond_seq=ref_tokens,
        img_cond_seq_ids=ref_ids,
        attention_mask=attention_mask,
    )

    return torch.cat(flux2_utils.scatter_ids(x, x_ids), dim=0).squeeze(2)


def encode_control_latent_from_path(args: argparse.Namespace, ae: Any, device: torch.device, image_path: str) -> torch.Tensor:
    prompt_args = make_prompt_args(args, [Path(image_path)], seed=0)
    _, _, control_latent = prepare_image_inputs(prompt_args, device, ae)
    if not control_latent:
        raise ValueError(f"Could not encode image as latent: {image_path}")
    return control_latent[0]


def apply_nonchange_latent_blend(
    after_latents: torch.Tensor,
    before_latents: torch.Tensor,
    nonchange_masks: torch.Tensor,
    strength: float,
) -> torch.Tensor:
    if strength <= 0:
        return after_latents
    mask = nonchange_masks.to(device=after_latents.device, dtype=after_latents.dtype).unsqueeze(1)
    if mask.shape[-2:] != after_latents.shape[-2:]:
        mask = F.interpolate(mask, size=after_latents.shape[-2:], mode="nearest")
    return after_latents * (1.0 - strength * mask) + before_latents.to(after_latents.device, after_latents.dtype) * (strength * mask)


def process_pair_batch(
    pair_batch: List[Tuple[str, str, str, int]],
    args: argparse.Namespace,
    gen_settings: GenerationSettings,
    ae: Any,
    dit_model: Any,
    text_data: Tuple[Dict[str, Any], Optional[Dict[str, Any]]],
    manifest_path: Path,
) -> int:
    device = gen_settings.device
    before_out_dir = Path(args.save_path) / "before"
    after_out_dir = Path(args.save_path) / "after"

    active_pairs = []
    for name, before_mask_str, after_mask_str, pair_seed in pair_batch:
        before_output = before_out_dir / name
        after_output = after_out_dir / name
        if not args.overwrite and before_output.exists() and after_output.exists():
            logger.info("Skip existing pair: %s", name)
            continue
        active_pairs.append((name, before_mask_str, after_mask_str, pair_seed, before_output, after_output))

    if not active_pairs:
        return 0

    saved = 0
    before_latents_by_name: Dict[str, torch.Tensor] = {}

    before_tasks = []
    for name, before_mask_str, _after_mask_str, pair_seed, before_output, _after_output in active_pairs:
        if args.overwrite or not before_output.exists():
            before_tasks.append(
                {
                    "pair_name": name,
                    "mask_path": before_mask_str,
                    "output_path": str(before_output),
                    "seed": pair_seed,
                    "prompt_args": make_prompt_args(args, [Path(before_mask_str)], pair_seed),
                }
            )

    if before_tasks:
        image_data_list = []
        for i, task in enumerate(before_tasks):
            logger.info("Preprocess before mask %s/%s: %s", i + 1, len(before_tasks), task["mask_path"])
            image_data_list.append(prepare_image_inputs(task["prompt_args"], device, ae))

        prompt_args_list = [task["prompt_args"] for task in before_tasks]
        text_data_list = [text_data for _ in before_tasks]
        with torch.no_grad():
            before_latents = generate_batch_consistent(prompt_args_list, image_data_list, text_data_list, gen_settings, dit_model)

        for task, latent in zip(before_tasks, before_latents):
            decoded = decode_latent_resident(ae, latent, device)
            save_decoded_image(decoded, task["output_path"])
            before_latents_by_name[task["pair_name"]] = latent.detach().cpu()
            saved += 1
            logger.info("Saved before: %s", task["output_path"])
            if not args.no_metadata:
                write_manifest_line(
                    manifest_path,
                    {
                        "pair_name": task["pair_name"],
                        "phase": "before",
                        "mask_path": task["mask_path"],
                        "output_path": task["output_path"],
                        "seed": task["seed"],
                        "prompt": task["prompt_args"].prompt,
                        "consistency_mode": args.consistency_mode,
                    },
                )
        del image_data_list, before_latents
        gc.collect()
        clean_memory_on_device(device)

    after_tasks = []
    for name, before_mask_str, after_mask_str, pair_seed, before_output, after_output in active_pairs:
        if not before_output.exists():
            logger.warning("Skip after because before image is missing: %s", name)
            continue
        if not args.overwrite and after_output.exists():
            continue
        after_tasks.append(
            {
                "pair_name": name,
                "before_mask_path": before_mask_str,
                "after_mask_path": after_mask_str,
                "before_output_path": str(before_output),
                "output_path": str(after_output),
                "seed": pair_seed,
                "prompt_args": make_prompt_args(args, [Path(after_mask_str), before_output], pair_seed),
            }
        )

    if not after_tasks:
        return saved

    image_data_list = []
    nonchange_masks = []
    for i, task in enumerate(after_tasks):
        logger.info(
            "Preprocess after controls %s/%s: after_mask=%s before_ref=%s",
            i + 1,
            len(after_tasks),
            task["after_mask_path"],
            task["before_output_path"],
        )
        image_data = prepare_image_inputs(task["prompt_args"], device, ae)
        image_data_list.append(image_data)
        height, width, _ = image_data
        nonchange_masks.append(
            read_change_nonchange_tokens(
                task["before_mask_path"],
                task["after_mask_path"],
                height,
                width,
                height // 16,
                width // 16,
                args.change_dilate,
            )
        )

    prompt_args_list = [task["prompt_args"] for task in after_tasks]
    text_data_list = [text_data for _ in after_tasks]
    nonchange_batch = torch.stack(nonchange_masks, dim=0)
    use_reference_attention = "attention" in args.consistency_mode

    with torch.no_grad():
        after_latents = generate_batch_consistent(
            prompt_args_list,
            image_data_list,
            text_data_list,
            gen_settings,
            dit_model,
            nonchange_masks=nonchange_batch,
            use_reference_attention=use_reference_attention,
            before_image_attention_weight=args.before_image_attention_weight,
        )

    if args.latent_blend_strength > 0 or args.consistency_mode in {"latent_blend", "attention_latent_blend"}:
        blend_strength = args.latent_blend_strength
        if args.consistency_mode in {"latent_blend", "attention_latent_blend"} and blend_strength == 0:
            blend_strength = 1.0
        before_blend_latents = []
        for task in after_tasks:
            before_latent = before_latents_by_name.get(task["pair_name"])
            if before_latent is None:
                before_latent = encode_control_latent_from_path(args, ae, device, task["before_output_path"])
            before_blend_latents.append(before_latent)
        before_blend_latents = torch.stack(before_blend_latents, dim=0).to(after_latents.device, dtype=after_latents.dtype)
        after_latents = apply_nonchange_latent_blend(after_latents, before_blend_latents, nonchange_batch, blend_strength)
        logger.info("Applied non-change latent blend with strength %.3f", blend_strength)

    for task, latent in zip(after_tasks, after_latents):
        decoded = decode_latent_resident(ae, latent, device)
        save_decoded_image(decoded, task["output_path"])
        saved += 1
        logger.info("Saved after: %s", task["output_path"])
        if not args.no_metadata:
            write_manifest_line(
                manifest_path,
                {
                    "pair_name": task["pair_name"],
                    "phase": "after",
                    "mask_path": task["after_mask_path"],
                    "before_reference_path": task["before_output_path"],
                    "output_path": task["output_path"],
                    "seed": task["seed"],
                    "prompt": task["prompt_args"].prompt,
                    "consistency_mode": args.consistency_mode,
                    "change_dilate": args.change_dilate,
                    "before_image_attention_weight": args.before_image_attention_weight,
                    "latent_blend_strength": args.latent_blend_strength,
                },
            )

    del image_data_list, after_latents
    gc.collect()
    clean_memory_on_device(device)
    return saved


def run_single_device(
    args: argparse.Namespace,
    seeded_pairs: List[Tuple[str, str, str, int]],
    manifest_path: Path,
) -> Dict[str, Any]:
    gen_settings = get_generation_settings(args)
    device = gen_settings.device

    logger.info("Using single worker on %s for %s pairs.", device, len(seeded_pairs))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    text_data = encode_prompt_once(args, device)
    log_gpu_memory(device, "After fixed prompt encode")

    logger.info("Loading resident VAE on %s...", device)
    ae = flux2_utils.load_ae(args.vae, dtype=torch.float32, device=device, disable_mmap=True)
    ae.to(device)
    ae.eval().requires_grad_(False)
    log_gpu_memory(device, "After VAE load")

    logger.info("Loading resident DiT on %s...", device)
    dit_model = load_dit_model(args, device, gen_settings.dit_weight_dtype)
    if args.save_merged_model:
        logger.info("Merged DiT model saved. Exiting.")
        return {"device": str(device), "queued_pairs": 0, "saved_images": 0, "manifest_path": str(manifest_path)}
    install_reference_attention_forward(dit_model)
    log_gpu_memory(device, "After DiT load")

    saved = 0
    queued_pairs = 0
    try:
        for start in range(0, len(seeded_pairs), args.pair_batch_size):
            pair_batch = seeded_pairs[start : start + args.pair_batch_size]
            queued_pairs += len(pair_batch)
            logger.info(
                "Processing consistent pair batch %s-%s/%s: %s pairs",
                start + 1,
                min(start + args.pair_batch_size, len(seeded_pairs)),
                len(seeded_pairs),
                len(pair_batch),
            )
            saved += process_pair_batch(pair_batch, args, gen_settings, ae, dit_model, text_data, manifest_path)
            log_gpu_memory(device, "After pair batch")
    finally:
        logger.info("Done. queued_pairs=%s saved_images=%s save_path=%s", queued_pairs, saved, args.save_path)
    return {"device": str(device), "queued_pairs": queued_pairs, "saved_images": saved, "manifest_path": str(manifest_path)}


def worker_entry(
    worker_id: int,
    device_name: str,
    worker_args: argparse.Namespace,
    worker_pairs: List[Tuple[str, str, str, int]],
    worker_manifest_path: str,
    result_queue: mp.Queue,
) -> None:
    try:
        worker_args.device = device_name
        worker_args.devices = None
        logger.info("Worker %s starting on %s with %s pairs.", worker_id, device_name, len(worker_pairs))
        result = run_single_device(worker_args, worker_pairs, Path(worker_manifest_path))
        result["worker_id"] = worker_id
        result_queue.put(result)
    except Exception as exc:
        result_queue.put({"worker_id": worker_id, "device": device_name, "error": f"{type(exc).__name__}: {exc}"})


def run_multi_device(
    args: argparse.Namespace,
    seeded_pairs: List[Tuple[str, str, str, int]],
    devices: List[str],
    manifest_path: Path,
) -> None:
    if args.save_merged_model:
        raise ValueError("--save_merged_model is only supported with a single worker/device.")

    worker_pair_chunks = split_pairs_for_workers(seeded_pairs, len(devices))
    worker_manifest_paths: List[Path] = []
    ctx = mp.get_context("spawn")
    result_queue: mp.Queue = ctx.Queue()
    processes: List[mp.Process] = []

    for worker_id, (device_name, worker_pairs) in enumerate(zip(devices, worker_pair_chunks)):
        if not worker_pairs:
            continue
        worker_manifest_path = manifest_path.with_name(f"{manifest_path.stem}.worker{worker_id}{manifest_path.suffix}")
        worker_manifest_paths.append(worker_manifest_path)
        if worker_manifest_path.exists():
            worker_manifest_path.unlink()
        worker_args = copy.deepcopy(args)
        process = ctx.Process(
            target=worker_entry,
            args=(worker_id, device_name, worker_args, worker_pairs, str(worker_manifest_path), result_queue),
        )
        process.start()
        processes.append(process)

    results: List[Dict[str, Any]] = []
    while len(results) < len(processes):
        try:
            results.append(result_queue.get(timeout=5))
        except queue.Empty:
            if any(process.is_alive() for process in processes):
                continue
            break

    failed = False
    for process in processes:
        process.join()
        if process.exitcode != 0:
            failed = True

    for result in sorted(results, key=lambda item: item.get("worker_id", -1)):
        if "error" in result:
            failed = True
            logger.error("Worker %s on %s failed: %s", result.get("worker_id"), result.get("device"), result["error"])
        else:
            logger.info(
                "Worker %s on %s finished: queued_pairs=%s saved_images=%s",
                result.get("worker_id"),
                result.get("device"),
                result.get("queued_pairs"),
                result.get("saved_images"),
            )

    if failed:
        raise RuntimeError("At least one multi-GPU worker failed. See logs above.")

    combine_worker_manifests(manifest_path, worker_manifest_paths)
    logger.info("Combined worker manifests into %s", manifest_path)



def filter_pending_pairs(
    pairs: List[Tuple[str, Path, Path]],
    args: argparse.Namespace,
) -> List[Tuple[str, Path, Path]]:
    """
    Filter completed pairs before assigning seeds and splitting work across GPUs.

    A pair is considered complete only when both output files exist:
        save_path/before/<name>
        save_path/after/<name>

    Partial pairs remain pending:
    - before missing, after missing: generate both
    - before exists, after missing: generate after only
    - before missing, after exists: generate before only; the existing after is kept

    When --overwrite is enabled, no filtering is performed.
    """
    if args.overwrite:
        logger.info(
            "Resume filtering is disabled because --overwrite is enabled. "
            "All %s pairs will be processed.",
            len(pairs),
        )
        return pairs

    before_out_dir = Path(args.save_path) / "before"
    after_out_dir = Path(args.save_path) / "after"

    pending_pairs: List[Tuple[str, Path, Path]] = []
    completed_count = 0
    missing_both_count = 0
    missing_before_count = 0
    missing_after_count = 0

    for name, before_mask, after_mask in pairs:
        before_output = before_out_dir / name
        after_output = after_out_dir / name

        before_exists = before_output.is_file()
        after_exists = after_output.is_file()

        if before_exists and after_exists:
            completed_count += 1
            continue

        pending_pairs.append((name, before_mask, after_mask))

        if not before_exists and not after_exists:
            missing_both_count += 1
        elif not before_exists:
            missing_before_count += 1
        else:
            missing_after_count += 1

    logger.info(
        "Resume filtering finished: total=%s, completed=%s, pending=%s "
        "(missing_both=%s, missing_before_only=%s, missing_after_only=%s).",
        len(pairs),
        completed_count,
        len(pending_pairs),
        missing_both_count,
        missing_before_count,
        missing_after_count,
    )

    if missing_before_count > 0:
        logger.warning(
            "Found %s pairs whose after image exists but before image is missing. "
            "The missing before image will be generated and the existing after image will be kept.",
            missing_before_count,
        )

    return pending_pairs

def main() -> None:
    args = parse_args()
    devices = normalize_devices(args)
    args.device = devices[0]
    save_path = Path(args.save_path)
    save_path.mkdir(parents=True, exist_ok=True)
    (save_path / "before").mkdir(parents=True, exist_ok=True)
    (save_path / "after").mkdir(parents=True, exist_ok=True)
    manifest_path = save_path / args.manifest_name

    # list_pairs() first applies the input-side sorting/start_index/limit rules.
    all_pairs = list_pairs(args)
    logger.info(
        "Found %s matched before/after mask pairs before resume filtering.",
        len(all_pairs),
    )

    # Important: remove completed pairs BEFORE assigning seeds and BEFORE
    # split_pairs_for_workers() divides the work among GPUs.
    pairs = filter_pending_pairs(all_pairs, args)

    if not pairs:
        logger.info(
            "All matched pairs already have both before and after outputs. "
            "Nothing remains to process."
        )
        return

    if args.seed is not None:
        seeded_pairs = [
            (name, str(before_mask), str(after_mask), args.seed)
            for name, before_mask, after_mask in pairs
        ]
        logger.info("Using fixed seed %s for all pending pairs.", args.seed)
    else:
        seeded_pairs = assign_pair_seeds(pairs, random.SystemRandom())

    logger.info(
        "Preparing to distribute %s pending pairs across %s device(s).",
        len(seeded_pairs),
        len(devices),
    )

    if len(devices) <= 1 or len(seeded_pairs) <= 1:
        run_single_device(args, seeded_pairs, manifest_path)
        return

    logger.info("Using %s worker devices: %s", len(devices), devices)
    run_multi_device(args, seeded_pairs, devices, manifest_path)


if __name__ == "__main__":
    main()
