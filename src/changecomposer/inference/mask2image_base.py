import argparse
import copy
import gc
import json
import logging
import multiprocessing as mp
import os
import queue
import random
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch



from musubi_tuner.flux_2 import flux2_utils  # noqa: E402
from musubi_tuner.flux_2_generate_image import (  # noqa: E402
    GenerationSettings,
    get_generation_settings,
    load_dit_model,
    prepare_image_inputs,
    setup_parser_compile,
)
from musubi_tuner.utils.device_utils import clean_memory_on_device  # noqa: E402

from changecomposer.inference.maskedit_resident import (  # noqa: E402
    decode_latent_resident,
    generate_batch,
    log_gpu_memory,
    save_decoded_image,
    write_manifest_line,
)


logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

DEFAULT_PROMPT = (
    "Generate a realistic overhead remote sensing image from the given semantic segmentation mask. "
    "Strictly preserve the spatial layout, object boundaries, and land-cover categories defined by the mask."
)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Resident-GPU batch mask2image generation for before/after paired semantic masks."
    )

    parser.add_argument('--triplets_dir', type=str, required=True)
    parser.add_argument("--before_dirname", type=str, default="before", help="Name of before-mask subdirectory.")
    parser.add_argument("--after_dirname", type=str, default="after", help="Name of after-mask subdirectory.")
    parser.add_argument("--save_path", type=str, required=True, help="Directory to save generated image pairs.")
    parser.add_argument("--manifest_name", type=str, default="mask2image_pairs_manifest.jsonl", help="Manifest filename.")
    parser.add_argument("--prompt", type=str, default=DEFAULT_PROMPT, help="Mask2image prompt.")
    parser.add_argument("--negative_prompt", type=str, default=None, help="Negative prompt.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing before/after generated images.")
    parser.add_argument("--start_index", type=int, default=0, help="Skip pairs before this sorted pair index.")
    parser.add_argument("--limit", type=int, default=None, help="Maximum number of before/after pairs to process.")
    parser.add_argument(
        "--pair_batch_size",
        type=int,
        default=2,
        help="Number of before/after pairs processed together. Actual DiT batch size is 2 * pair_batch_size.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional base seed for reproducible per-pair seeds. Default uses system randomness.",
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
    parser.add_argument(
        "--devices",
        type=str,
        nargs="*",
        default=None,
        help="Optional list of devices for parallel workers, e.g. --devices cuda:0 cuda:1.",
    )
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
    if args.pair_batch_size <= 0:
        raise ValueError("--pair_batch_size must be positive.")
    return args


def list_pairs(args: argparse.Namespace) -> List[Tuple[str, Path, Path]]:
    before_dir = Path(args.triplets_dir) / args.before_dirname
    after_dir = Path(args.triplets_dir) / args.after_dirname
    if not before_dir.is_dir():
        raise FileNotFoundError(f"before directory not found: {before_dir}")
    if not after_dir.is_dir():
        raise FileNotFoundError(f"after directory not found: {after_dir}")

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
        logger.warning("Found %s before masks without after match. First: %s", len(missing_after), missing_after[:5])
    if missing_before:
        logger.warning("Found %s after masks without before match. First: %s", len(missing_before), missing_before[:5])

    names = sorted(set(before_files) & set(after_files))
    pairs = [(name, before_files[name], after_files[name]) for name in names]
    if args.start_index:
        pairs = pairs[args.start_index :]
    if args.limit is not None:
        pairs = pairs[: args.limit]
    return pairs


def next_random_seed(rng: random.Random) -> int:
    return rng.randint(0, 2**32 - 1)


def assign_pair_seeds(
    pairs: List[Tuple[str, Path, Path]],
    rng: random.Random,
) -> List[Tuple[str, str, str, int]]:
    seeded_pairs: List[Tuple[str, str, str, int]] = []
    for name, before_mask, after_mask in pairs:
        seeded_pairs.append((name, str(before_mask), str(after_mask), next_random_seed(rng)))
    return seeded_pairs


def make_prompt_args(base_args: argparse.Namespace, control_path: Path, seed: int) -> argparse.Namespace:
    prompt_args = copy.deepcopy(base_args)
    prompt_args.prompt = base_args.prompt
    prompt_args.control_image_path = [str(control_path)]
    prompt_args.seed = seed
    return prompt_args


def encode_prompt_once(args: argparse.Namespace, device: torch.device) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    logger.info("Loading text encoder once to encode the fixed mask2image prompt...")
    model_version_info = flux2_utils.FLUX2_MODEL_INFO[args.model_version]
    text_dtype = torch.float8_e4m3fn if args.fp8_text_encoder else torch.bfloat16
    text_embedder = flux2_utils.load_text_embedder(
        model_version_info, args.text_encoder, dtype=text_dtype, device=device, disable_mmap=True
    )
    text_embedder.to(device)

    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16):
        ctx_vec = text_embedder([args.prompt]).detach().cpu()

    if model_version_info.guidance_distilled:
        arg_null = None
    else:
        negative_prompt = args.negative_prompt if args.negative_prompt is not None else " "
        with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            negative_ctx_vec = text_embedder([negative_prompt]).detach().cpu()
        arg_null = {"ctx_vec": negative_ctx_vec, "prompt": negative_prompt}

    text_embedder.to("cpu")
    del text_embedder
    gc.collect()
    clean_memory_on_device(device)

    return {"ctx_vec": ctx_vec, "prompt": args.prompt}, arg_null


def build_pair_tasks(
    pair_batch: List[Tuple[str, str, str, int]],
    args: argparse.Namespace,
) -> List[Dict[str, Any]]:
    tasks: List[Dict[str, Any]] = []
    before_out_dir = Path(args.save_path) / "before"
    after_out_dir = Path(args.save_path) / "after"

    for name, before_mask_str, after_mask_str, pair_seed in pair_batch:
        before_mask = Path(before_mask_str)
        after_mask = Path(after_mask_str)
        before_output = before_out_dir / name
        after_output = after_out_dir / name
        if not args.overwrite and before_output.exists() and after_output.exists():
            logger.info("Skip existing pair: %s", name)
            continue
        if not args.overwrite and (before_output.exists() or after_output.exists()):
            logger.warning("Skip partial existing pair without --overwrite: %s", name)
            continue

        tasks.append(
            {
                "pair_name": name,
                "phase": "before",
                "mask_path": str(before_mask),
                "output_path": str(before_output),
                "seed": pair_seed,
                "prompt_args": make_prompt_args(args, before_mask, pair_seed),
            }
        )
        tasks.append(
            {
                "pair_name": name,
                "phase": "after",
                "mask_path": str(after_mask),
                "output_path": str(after_output),
                "seed": pair_seed,
                "prompt_args": make_prompt_args(args, after_mask, pair_seed),
            }
        )

    return tasks


def process_tasks(
    tasks: List[Dict[str, Any]],
    args: argparse.Namespace,
    gen_settings: GenerationSettings,
    ae: Any,
    dit_model: Any,
    text_data: Tuple[Dict[str, Any], Optional[Dict[str, Any]]],
    manifest_path: Path,
) -> int:
    if not tasks:
        return 0

    device = gen_settings.device
    prompt_args_list = [task["prompt_args"] for task in tasks]
    text_data_list = [text_data for _ in tasks]

    image_data_list = []
    for i, task in enumerate(tasks):
        logger.info("Preprocess mask %s/%s [%s]: %s", i + 1, len(tasks), task["phase"], task["mask_path"])
        image_data_list.append(prepare_image_inputs(task["prompt_args"], device, ae))

    with torch.no_grad():
        latents = generate_batch(prompt_args_list, image_data_list, text_data_list, gen_settings, dit_model)

    saved = 0
    for task, prompt_args, latent in zip(tasks, prompt_args_list, latents):
        output_path = task["output_path"]
        decoded = decode_latent_resident(ae, latent, device)
        save_decoded_image(decoded, output_path)
        logger.info("Saved: %s", output_path)
        saved += 1

        if not args.no_metadata:
            write_manifest_line(
                manifest_path,
                {
                    "pair_name": task["pair_name"],
                    "phase": task["phase"],
                    "mask_path": task["mask_path"],
                    "output_path": output_path,
                    "seed": task["seed"],
                    "prompt": prompt_args.prompt,
                },
            )

    del image_data_list, latents
    gc.collect()
    clean_memory_on_device(device)
    return saved


def normalize_devices(args: argparse.Namespace) -> List[str]:
    if args.devices:
        return args.devices
    if args.device:
        return [args.device]
    if torch.cuda.is_available():
        return ["cuda"]
    return ["cpu"]


def split_pairs_for_workers(
    pairs: List[Tuple[str, str, str, int]],
    num_workers: int,
) -> List[List[Tuple[str, str, str, int]]]:
    chunks: List[List[Tuple[str, str, str, int]]] = [[] for _ in range(num_workers)]
    for index, pair in enumerate(pairs):
        chunks[index % num_workers].append(pair)
    return chunks


def combine_worker_manifests(final_manifest_path: Path, worker_manifest_paths: List[Path]) -> None:
    if final_manifest_path.exists():
        final_manifest_path.unlink()
    with final_manifest_path.open("w", encoding="utf-8") as dst:
        for worker_manifest_path in worker_manifest_paths:
            if not worker_manifest_path.exists():
                continue
            with worker_manifest_path.open("r", encoding="utf-8") as src:
                for line in src:
                    dst.write(line)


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
        return
    log_gpu_memory(device, "After DiT load")

    saved = 0
    queued_pairs = 0
    try:
        for start in range(0, len(seeded_pairs), args.pair_batch_size):
            pair_batch = seeded_pairs[start : start + args.pair_batch_size]
            tasks = build_pair_tasks(pair_batch, args)
            queued_pairs += len(tasks) // 2
            if not tasks:
                continue
            logger.info(
                "Processing pair batch %s-%s/%s: %s pairs, %s images, shared seed per pair",
                start + 1,
                min(start + args.pair_batch_size, len(seeded_pairs)),
                len(seeded_pairs),
                len(tasks) // 2,
                len(tasks),
            )
            saved += process_tasks(tasks, args, gen_settings, ae, dit_model, text_data, manifest_path)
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
        result_queue.put(
            {
                "worker_id": worker_id,
                "device": device_name,
                "error": f"{type(exc).__name__}: {exc}",
            }
        )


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


def main() -> None:
    args = parse_args()
    devices = normalize_devices(args)
    args.device = devices[0]
    Path(args.save_path).mkdir(parents=True, exist_ok=True)
    (Path(args.save_path) / "before").mkdir(parents=True, exist_ok=True)
    (Path(args.save_path) / "after").mkdir(parents=True, exist_ok=True)
    manifest_path = Path(args.save_path) / args.manifest_name

    rng = random.Random(args.seed) if args.seed is not None else random.SystemRandom()
    pairs = list_pairs(args)
    seeded_pairs = assign_pair_seeds(pairs, rng)
    logger.info("Found %s matched before/after mask pairs.", len(seeded_pairs))

    if len(devices) <= 1 or len(seeded_pairs) <= 1:
        run_single_device(args, seeded_pairs, manifest_path)
        return

    logger.info("Using %s worker devices: %s", len(devices), devices)
    run_multi_device(args, seeded_pairs, devices, manifest_path)


if __name__ == "__main__":
    main()
