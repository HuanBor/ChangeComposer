import argparse
import copy
import gc
import json
import logging
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
import torch.multiprocessing as mp
from PIL import Image



from musubi_tuner.flux_2 import flux2_utils  # noqa: E402
from musubi_tuner.flux_2_generate_image import (  # noqa: E402
    GenerationSettings,
    get_generation_settings,
    load_dit_model,
    prepare_image_inputs,
    setup_parser_compile,
)
from musubi_tuner.utils.device_utils import clean_memory_on_device  # noqa: E402


logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Multi-GPU resident FLUX.2 mask editing from jsonl. Each record uses "
            "image_path as its control image and combined_prompt as its edit instruction."
        )
    )

    # =========================================================
    # Data / IO
    # =========================================================
    parser.add_argument('--jsonl', type=str, required=True)
    parser.add_argument(
        "--save_path",
        type=str,
        required=True,
        help="Directory to save generated images.",
    )
    parser.add_argument(
        "--caption_field",
        type=str,
        default="combined_prompt",
        help="Field name for the edit instruction. Default: combined_prompt.",
    )
    parser.add_argument(
        "--control_field",
        type=str,
        default="image_path",
        help="Field name for control image path. Default: image_path.",
    )
    parser.add_argument(
        "--name_source_field",
        type=str,
        default="image_path",
        help="Field used for output basename. Default: image_path.",
    )
    parser.add_argument(
        "--output_template",
        type=str,
        default="{stem}.png",
        help=(
            "Output filename template. Available keys: stem, original_ext, index. "
            "Default: {stem}.png. If your stems may repeat, use {stem}_{index}.png."
        ),
    )
    parser.add_argument(
        "--manifest_name",
        type=str,
        default="mask_edit_manifest_multigpu.jsonl",
        help="Final merged manifest filename.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing generated images.",
    )
    parser.add_argument(
        "--start_index",
        type=int,
        default=0,
        help="Skip records before this zero-based jsonl index.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of jsonl records to process after start_index.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=4,
        help="Batch size per GPU process.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help=(
            "Base seed. Record at jsonl index N uses seed + N, so results do not "
            "change when the number of GPUs changes."
        ),
    )

    # =========================================================
    # Multi-GPU
    # =========================================================
    parser.add_argument(
        "--devices",
        type=str,
        nargs="*",
        default=None,
        help=(
            "GPU devices to use, e.g. --devices cuda:0 cuda:1 or --devices 0 1. "
            "If omitted, use cuda:0 and cuda:1 when available."
        ),
    )

    # =========================================================
    # Model paths
    # =========================================================
    parser.add_argument("--dit", type=str, required=True, help="DiT safetensors path or directory.")
    parser.add_argument("--vae", type=str, required=True, help="VAE/AE safetensors path or directory.")
    parser.add_argument("--text_encoder", type=str, required=True, help="Text encoder path.")
    parser.add_argument("--disable_numpy_memmap", action="store_true", help="Disable numpy memmap when loading safetensors.")

    # =========================================================
    # LoRA
    # =========================================================
    parser.add_argument("--lora_weight", type=str, nargs="*", default=None, help="LoRA weight path(s).")
    parser.add_argument("--lora_multiplier", type=float, nargs="*", default=1.0, help="LoRA multiplier(s).")
    parser.add_argument("--include_patterns", type=str, nargs="*", default=None, help="LoRA module include patterns.")
    parser.add_argument("--exclude_patterns", type=str, nargs="*", default=None, help="LoRA module exclude patterns.")
    parser.add_argument("--lycoris", action="store_true", help="Use lycoris for inference.")
    parser.add_argument("--save_merged_model", type=str, default=None, help="Save merged DiT model and skip inference.")

    # =========================================================
    # Generation
    # =========================================================
    parser.add_argument("--guidance_scale", type=float, default=4.0, help="CFG scale for non-distilled models.")
    parser.add_argument("--negative_prompt", type=str, default=None, help="Negative prompt.")
    parser.add_argument("--embedded_cfg_scale", type=float, default=4.0, help="Embedded CFG scale.")
    parser.add_argument("--image_size", type=int, nargs=2, default=[1024, 1024], help="Image size: height width.")
    parser.add_argument("--no_resize_control", action="store_true", help="Do not resize control images.")
    parser.add_argument("--infer_steps", type=int, default=30, help="Inference steps.")
    parser.add_argument("--flow_shift", type=float, default=None, help="Flow matching shift.")
    parser.add_argument("--fp8", action="store_true", help="Use fp8 for DiT model.")
    parser.add_argument("--fp8_scaled", action="store_true", help="Use scaled fp8 for DiT.")
    parser.add_argument("--fp8_text_encoder", action="store_true", help="Use fp8 for text encoder.")
    parser.add_argument("--device", type=str, default=None, help="Internal use. Each worker will set this.")
    parser.add_argument(
        "--attn_mode",
        type=str,
        default="torch",
        choices=["flash", "torch", "sageattn", "xformers", "sdpa"],
        help="Attention mode.",
    )
    parser.add_argument("--blocks_to_swap", type=int, default=0, help="Number of DiT blocks to swap to CPU.")
    parser.add_argument("--use_pinned_memory_for_block_swap", action="store_true", help="Use pinned memory for block swap.")
    parser.add_argument("--output_type", type=str, default="images", choices=["images"], help="Save decoded images.")
    parser.add_argument("--no_metadata", action="store_true", help="Do not write metadata to manifest.")

    setup_parser_compile(parser)
    flux2_utils.add_model_version_args(parser)

    args = parser.parse_args()

    if args.batch_size <= 0:
        raise ValueError("--batch_size must be positive.")

    return args


def setup_worker_logging(rank: int) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format=f"[rank {rank}] %(asctime)s - %(levelname)s - %(message)s",
        force=True,
    )


def normalize_devices(devices: Optional[List[str]]) -> List[str]:
    if devices is None or len(devices) == 0:
        if torch.cuda.is_available() and torch.cuda.device_count() >= 2:
            return ["cuda:0", "cuda:1"]
        elif torch.cuda.is_available() and torch.cuda.device_count() == 1:
            return ["cuda:0"]
        else:
            return ["cpu"]

    parsed: List[str] = []
    for item in devices:
        for part in str(item).split(","):
            part = part.strip()
            if not part:
                continue
            if part.isdigit():
                parsed.append(f"cuda:{part}")
            elif part.startswith("cuda:") or part == "cpu":
                parsed.append(part)
            else:
                raise ValueError(f"Invalid device: {part}")

    if not parsed:
        raise ValueError("No valid device is provided.")
    if len(set(parsed)) != len(parsed):
        raise ValueError(f"Duplicate devices are not allowed: {parsed}")
    if any(item.startswith("cuda:") for item in parsed) and not torch.cuda.is_available():
        raise RuntimeError("CUDA devices were requested, but torch.cuda.is_available() is false.")
    for item in parsed:
        if item.startswith("cuda:"):
            index = int(item.split(":")[-1])
            if index >= torch.cuda.device_count():
                raise ValueError(
                    f"Requested {item}, but only {torch.cuda.device_count()} visible CUDA device(s) exist."
                )

    return parsed


def sanitize_filename_part(value: Any) -> str:
    text = str(value)
    text = re.sub(r"[\\/:\*\?\"<>\|\s]+", "_", text).strip("._")
    return text or "none"


def pick_control_path(record: Dict[str, Any], control_field: str) -> str:
    if not record.get(control_field):
        raise KeyError(f"Cannot find control image path from field: {control_field}")
    return str(record[control_field])


def pick_name_source_path(record: Dict[str, Any], control_path: str, name_source_field: Optional[str]) -> str:
    if name_source_field:
        if not record.get(name_source_field):
            raise KeyError(f"Cannot find name source field: {name_source_field}")
        return str(record[name_source_field])
    return control_path


def make_output_path(args: argparse.Namespace, record: Dict[str, Any], index: int, control_path: str) -> str:
    source_path = pick_name_source_path(record, control_path, args.name_source_field)
    source = Path(source_path)

    filename = args.output_template.format(
        stem=sanitize_filename_part(source.stem),
        original_ext=source.suffix or ".png",
        index=index,
    )
    return str(Path(args.save_path) / filename)


def iter_records(args: argparse.Namespace) -> Iterable[Dict[str, Any]]:
    yielded = 0

    with open(args.jsonl, "r", encoding="utf-8") as f:
        for index, line in enumerate(f):
            if index < args.start_index:
                continue
            if args.limit is not None and yielded >= args.limit:
                break

            line = line.strip()
            if not line:
                continue

            record = json.loads(line)
            record["_jsonl_index"] = index
            record["_selected_pos"] = yielded

            yielded += 1
            yield record


def load_and_validate_records(args: argparse.Namespace) -> List[Dict[str, Any]]:
    jsonl_path = Path(args.jsonl)
    if not jsonl_path.is_file():
        raise FileNotFoundError(f"Jsonl file does not exist: {jsonl_path}")

    records = list(iter_records(args))
    output_owners: Dict[str, int] = {}

    for record in records:
        index = record["_jsonl_index"]
        control_path = pick_control_path(record, args.control_field)
        if not Path(control_path).is_file():
            raise FileNotFoundError(f"Control image does not exist at jsonl index {index}: {control_path}")
        if not str(record.get(args.caption_field, "")).strip():
            raise ValueError(f"Empty or missing '{args.caption_field}' at jsonl index {index}")

        output_path = make_output_path(args, record, index, control_path)
        if output_path in output_owners:
            raise ValueError(
                f"Output collision between jsonl indices {output_owners[output_path]} and {index}: "
                f"{output_path}. Use --output_template '{{stem}}_{{index}}.png'."
            )
        output_owners[output_path] = index

    if not records:
        raise ValueError("No records selected from the jsonl file.")

    return records


def seed_for_index(base_seed: int, jsonl_index: int) -> int:
    return (base_seed + jsonl_index) % (2**32)


def make_prompt_args(
    base_args: argparse.Namespace,
    record: Dict[str, Any],
    control_path: str,
    seed: int,
) -> argparse.Namespace:
    prompt_args = copy.deepcopy(base_args)

    if base_args.caption_field not in record:
        raise KeyError(
            f"Missing caption field '{base_args.caption_field}' "
            f"at jsonl index {record.get('_jsonl_index')}"
        )

    prompt_args.prompt = str(record[base_args.caption_field])
    prompt_args.control_image_path = [control_path]
    prompt_args.seed = seed

    return prompt_args


def save_decoded_image(sample: torch.Tensor, output_path: str) -> None:
    image = sample.to(torch.float32)
    image = (image + 1.0) / 2.0
    image = torch.clamp(image, 0, 1)
    image = image.permute(1, 2, 0).cpu().numpy()
    image = (image * 255).round().astype(np.uint8)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(output_path)


def decode_latent_resident(ae: Any, latent: torch.Tensor, device: torch.device) -> torch.Tensor:
    if latent.ndim == 3:
        latent = latent.unsqueeze(0)

    with torch.no_grad():
        pixels = ae.decode(latent.to(device, dtype=ae.dtype))

    return pixels[0].detach().cpu()


def write_manifest_line(manifest_path: Path, payload: Dict[str, Any]) -> None:
    with manifest_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def log_gpu_memory(device: torch.device, tag: str) -> None:
    if device.type != "cuda":
        return

    allocated = torch.cuda.memory_allocated(device) / 1024**3
    reserved = torch.cuda.memory_reserved(device) / 1024**3
    peak = torch.cuda.max_memory_allocated(device) / 1024**3

    logger.info(
        "%s GPU memory: allocated=%.2fGB reserved=%.2fGB peak=%.2fGB",
        tag,
        allocated,
        reserved,
        peak,
    )


def generate_batch(
    prompt_args_list: List[argparse.Namespace],
    image_data_list: List[Tuple[int, int, Optional[List[torch.Tensor]]]],
    text_data_list: List[Tuple[Dict[str, Any], Optional[Dict[str, Any]]]],
    gen_settings: GenerationSettings,
    model: Any,
) -> torch.Tensor:
    if not prompt_args_list:
        raise ValueError("prompt_args_list is empty.")

    device = gen_settings.device
    model_version_info = flux2_utils.FLUX2_MODEL_INFO[prompt_args_list[0].model_version]

    heights = {item[0] for item in image_data_list}
    widths = {item[1] for item in image_data_list}

    if len(heights) != 1 or len(widths) != 1:
        raise ValueError(
            f"All items in one batch must have the same image size, "
            f"got heights={heights}, widths={widths}"
        )

    height = next(iter(heights))
    width = next(iter(widths))

    noise_list = []
    packed_latent_height, packed_latent_width = height // 16, width // 16

    for prompt_args in prompt_args_list:
        seed_g = torch.Generator(device="cpu")
        seed_g.manual_seed(prompt_args.seed)

        noise = torch.randn(
            128,
            packed_latent_height,
            packed_latent_width,
            dtype=torch.float32,
            generator=seed_g,
            device="cpu",
        )
        noise_list.append(noise)

    ctx_vec = torch.cat([item[0]["ctx_vec"] for item in text_data_list], dim=0).to(
        device,
        dtype=torch.bfloat16,
    )
    ctx, ctx_ids = flux2_utils.prc_txt(ctx_vec)

    if text_data_list[0][1] is None:
        ctx_null, ctx_null_ids = None, None
    else:
        negative_ctx_vec = torch.cat([item[1]["ctx_vec"] for item in text_data_list], dim=0).to(
            device,
            dtype=torch.bfloat16,
        )
        ctx_null, ctx_null_ids = flux2_utils.prc_txt(negative_ctx_vec)

    noise_batch = torch.stack(noise_list, dim=0).to(device, dtype=torch.bfloat16)
    x, x_ids = flux2_utils.prc_img(noise_batch)

    first_control_latent = image_data_list[0][2]
    if first_control_latent is not None:
        num_refs = len(first_control_latent)
        batched_control_latent = []

        for ref_idx in range(num_refs):
            ref_latents = [image_data[2][ref_idx] for image_data in image_data_list]
            batched_control_latent.append(torch.stack(ref_latents, dim=0))

        ref_tokens, ref_ids = flux2_utils.pack_control_latent(batched_control_latent)
        ref_tokens = ref_tokens.to(device, dtype=torch.bfloat16)
        ref_ids = ref_ids.to(device)
    else:
        ref_tokens = None
        ref_ids = None

    timesteps = flux2_utils.get_schedule(
        prompt_args_list[0].infer_steps,
        x.shape[1],
        prompt_args_list[0].flow_shift,
    )

    logger.info(
        "Sampling batch_size=%s, image_size=%sx%s, infer_steps=%s",
        len(prompt_args_list),
        height,
        width,
        prompt_args_list[0].infer_steps,
    )

    if model_version_info.guidance_distilled:
        x = flux2_utils.denoise(
            model,
            x,
            x_ids,
            ctx,
            ctx_ids,
            timesteps=timesteps,
            guidance=prompt_args_list[0].embedded_cfg_scale,
            img_cond_seq=ref_tokens,
            img_cond_seq_ids=ref_ids,
        )
    else:
        x = flux2_utils.denoise_cfg(
            model,
            x,
            x_ids,
            ctx,
            ctx_ids,
            ctx_null,
            ctx_null_ids,
            timesteps=timesteps,
            guidance=prompt_args_list[0].guidance_scale,
            img_cond_seq=ref_tokens,
            img_cond_seq_ids=ref_ids,
        )

    return torch.cat(flux2_utils.scatter_ids(x, x_ids), dim=0).squeeze(2)


def encode_prompts_batch(
    prompt_args_list: List[argparse.Namespace],
    text_embedder: Any,
    device: torch.device,
) -> List[Tuple[Dict[str, Any], Optional[Dict[str, Any]]]]:
    model_version_info = flux2_utils.FLUX2_MODEL_INFO[prompt_args_list[0].model_version]
    prompts = [prompt_args.prompt for prompt_args in prompt_args_list]

    logger.info("Encoding %s prompts in one text-encoder batch", len(prompts))

    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16):
        ctx_vec = text_embedder(prompts)

    if model_version_info.guidance_distilled:
        negative_ctx_vec = None
    else:
        negative_prompts = [
            prompt_args.negative_prompt if prompt_args.negative_prompt is not None else " "
            for prompt_args in prompt_args_list
        ]

        with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            negative_ctx_vec = text_embedder(negative_prompts)

    text_data_list = []

    for i, prompt in enumerate(prompts):
        arg_c = {
            "ctx_vec": ctx_vec[i : i + 1].detach(),
            "prompt": prompt,
        }

        if negative_ctx_vec is None:
            arg_null = None
        else:
            negative_prompt = (
                prompt_args_list[i].negative_prompt
                if prompt_args_list[i].negative_prompt is not None
                else " "
            )
            arg_null = {
                "ctx_vec": negative_ctx_vec[i : i + 1].detach(),
                "prompt": negative_prompt,
            }

        text_data_list.append((arg_c, arg_null))

    return text_data_list


def prepare_records(
    records: Iterable[Dict[str, Any]],
    args: argparse.Namespace,
    rank: int,
    world_size: int,
) -> Iterable[Dict[str, Any]]:
    for source_record in records:
        record = copy.deepcopy(source_record)
        selected_pos = record["_selected_pos"]

        # 每张 GPU 处理一部分数据
        if selected_pos % world_size != rank:
            continue

        index = record["_jsonl_index"]
        control_path = pick_control_path(record, args.control_field)
        output_path = make_output_path(args, record, index, control_path)

        if os.path.exists(output_path) and not args.overwrite:
            logger.info("Skip existing output: %s", output_path)
            continue

        seed = seed_for_index(args.seed, index)

        record["_control_path"] = control_path
        record["_output_path"] = output_path
        record["_prompt_args"] = make_prompt_args(args, record, control_path, seed)

        yield record


def process_batch(
    batch: List[Dict[str, Any]],
    args: argparse.Namespace,
    gen_settings: GenerationSettings,
    ae: Any,
    text_embedder: Any,
    dit_model: Any,
    manifest_path: Path,
) -> int:
    device = gen_settings.device

    prompt_args_list = [item["_prompt_args"] for item in batch]
    image_data_list = []

    for i, prompt_args in enumerate(prompt_args_list):
        logger.info(
            "Preprocess image %s/%s: %s",
            i + 1,
            len(prompt_args_list),
            prompt_args.control_image_path[0],
        )
        image_data_list.append(prepare_image_inputs(prompt_args, device, ae))

    text_data_list = encode_prompts_batch(prompt_args_list, text_embedder, device)

    with torch.no_grad():
        batch_latents = generate_batch(
            prompt_args_list,
            image_data_list,
            text_data_list,
            gen_settings,
            dit_model,
        )

    saved = 0

    for item, prompt_args, latent in zip(batch, prompt_args_list, batch_latents):
        output_path = item["_output_path"]

        decoded = decode_latent_resident(ae, latent, device)
        save_decoded_image(decoded, output_path)

        logger.info("Saved: %s", output_path)
        saved += 1

        if not args.no_metadata:
            payload = {
                "jsonl_index": item["_jsonl_index"],
                "selected_pos": item["_selected_pos"],
                "control_field": args.control_field,
                "control_image_path": prompt_args.control_image_path[0],
                "caption_field": args.caption_field,
                "combined_prompt": prompt_args.prompt,
                "seed": prompt_args.seed,
                "output_path": output_path,
            }

            # 保留原始 jsonl 中常见字段，方便之后追踪
            for key in [
                "image_path",
                "mask_path",
                "instruction",
                "combined_prompt",
                "caption",
                "dataset",
                "id",
                "name",
            ]:
                if key in item:
                    payload[key] = item[key]

            write_manifest_line(manifest_path, payload)

    del image_data_list, text_data_list, batch_latents
    gc.collect()
    clean_memory_on_device(device)

    return saved


def worker_main(
    rank: int,
    args: argparse.Namespace,
    devices: List[str],
    records: List[Dict[str, Any]],
) -> None:
    setup_worker_logging(rank)

    world_size = len(devices)
    device_str = devices[rank]

    args = copy.deepcopy(args)
    args.device = device_str

    if device_str.startswith("cuda"):
        device_index = int(device_str.split(":")[-1])
        torch.cuda.set_device(device_index)

    Path(args.save_path).mkdir(parents=True, exist_ok=True)

    manifest_path = Path(args.save_path) / f"{Path(args.manifest_name).stem}.rank{rank}.jsonl"
    if manifest_path.exists():
        manifest_path.unlink()

    logger.info("Worker started on %s. world_size=%s rank=%s", device_str, world_size, rank)

    gen_settings = get_generation_settings(args)
    device = gen_settings.device

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    logger.info("Loading resident VAE on %s...", device)
    ae = flux2_utils.load_ae(
        args.vae,
        dtype=torch.float32,
        device=device,
        disable_mmap=True,
    )
    ae.to(device)
    ae.eval().requires_grad_(False)
    log_gpu_memory(device, "After VAE load")

    logger.info("Loading resident text encoder on %s...", device)
    model_version_info = flux2_utils.FLUX2_MODEL_INFO[args.model_version]
    text_dtype = torch.float8_e4m3fn if args.fp8_text_encoder else torch.bfloat16

    text_embedder = flux2_utils.load_text_embedder(
        model_version_info,
        args.text_encoder,
        dtype=text_dtype,
        device=device,
        disable_mmap=True,
    )
    text_embedder.to(device)
    log_gpu_memory(device, "After text encoder load")

    logger.info("Loading resident DiT on %s...", device)
    dit_model = load_dit_model(args, device, gen_settings.dit_weight_dtype)

    if args.save_merged_model:
        logger.info("Merged DiT model saved. Exiting rank=%s.", rank)
        return

    log_gpu_memory(device, "After DiT load")

    batch: List[Dict[str, Any]] = []
    queued = 0
    saved = 0

    try:
        for record in prepare_records(records, args, rank, world_size):
            batch.append(record)
            queued += 1

            if len(batch) >= args.batch_size:
                logger.info("Processing batch with %s records...", len(batch))
                saved += process_batch(
                    batch,
                    args,
                    gen_settings,
                    ae,
                    text_embedder,
                    dit_model,
                    manifest_path,
                )
                log_gpu_memory(device, "After batch")
                batch = []

        if batch:
            logger.info("Processing final batch with %s records...", len(batch))
            saved += process_batch(
                batch,
                args,
                gen_settings,
                ae,
                text_embedder,
                dit_model,
                manifest_path,
            )
            log_gpu_memory(device, "After final batch")

    finally:
        logger.info(
            "Worker done. rank=%s device=%s queued=%s saved=%s save_path=%s",
            rank,
            device_str,
            queued,
            saved,
            args.save_path,
        )


def merge_manifests(save_path: str, manifest_name: str, num_ranks: int) -> None:
    save_dir = Path(save_path)
    final_manifest = save_dir / manifest_name
    records: List[Dict[str, Any]] = []

    for rank in range(num_ranks):
        part_manifest = save_dir / f"{Path(manifest_name).stem}.rank{rank}.jsonl"
        if not part_manifest.exists():
            continue

        with part_manifest.open("r", encoding="utf-8") as src:
            for line in src:
                line = line.strip()
                if line:
                    records.append(json.loads(line))

    records.sort(key=lambda item: item["jsonl_index"])
    with final_manifest.open("w", encoding="utf-8") as dst:
        for record in records:
            dst.write(json.dumps(record, ensure_ascii=False) + "\n")

    logger.info("Merged %s manifest entries into: %s", len(records), final_manifest)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="[main] %(asctime)s - %(levelname)s - %(message)s",
        force=True,
    )

    args = parse_args()
    devices = normalize_devices(args.devices)

    Path(args.save_path).mkdir(parents=True, exist_ok=True)
    records = load_and_validate_records(args)

    logger.info("Loaded a snapshot of %s records. Using devices: %s", len(records), devices)

    if len(devices) == 1:
        worker_main(0, args, devices, records)
        if not args.no_metadata:
            merge_manifests(args.save_path, args.manifest_name, 1)
    else:
        mp.set_start_method("spawn", force=True)
        mp.spawn(
            worker_main,
            args=(args, devices, records),
            nprocs=len(devices),
            join=True,
        )
        if not args.no_metadata:
            merge_manifests(args.save_path, args.manifest_name, len(devices))


if __name__ == "__main__":
    main()
