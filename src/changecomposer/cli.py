"""Portable launch commands; native arguments are forwarded without translation."""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
COMMANDS = {
    "planner": "changecomposer.planner.scene_planner",
    "maskedit": "musubi_tuner.flux_2_generate_image",
    "maskedit-batch": "changecomposer.inference.maskedit_batch",
    "mask2image": "musubi_tuner.flux_2_generate_image",
    "mask2image-pairs": "changecomposer.inference.mask2image_pairs",
    "pipeline": "changecomposer.inference.pipeline",
    "cache-latents": "musubi_tuner.flux_2_cache_latents",
    "cache-text": "musubi_tuner.flux_2_cache_text_encoder_outputs",
    "train": "musubi_tuner.flux_2_train_network",
}
MODEL_COMMANDS = set(COMMANDS) - {"planner"}


def read_config(path):
    path = Path(path).resolve()
    config = json.loads(path.read_text())
    # Public paths are relative to the repository root, not the caller's cwd.
    root = path.parent.parent if path.parent.name == "configs" else path.parent
    for name, value in config.get("paths", {}).items():
        if value:
            # Preserve checkpoint symlink names: shard discovery uses their filenames.
            config["paths"][name] = os.path.abspath(root / os.path.expandvars(os.path.expanduser(value)))
    return config


def build_command(args, extra, config):
    cmd = [sys.executable, "-m", COMMANDS[args.command]]
    options = []

    def add(name, value):
        flag = "--" + name
        if flag in extra or any(x.startswith(flag + "=") for x in extra) or value is None or value is False:
            return
        options.append(flag)
        if value is not True:
            options.extend(str(x) for x in (value if isinstance(value, list) else [value]))

    paths = config.get("paths", {})
    infer = config.get("inference", {})
    if args.command in MODEL_COMMANDS:
        add("model_version", config.get("model_version", "klein-base-9b"))
        needed = {"cache-latents": ["vae"], "cache-text": ["text_encoder"]}.get(
            args.command, ["dit", "vae", "text_encoder"])
        for key in needed:
            add(key, paths.get(key))
    if args.command in {"pipeline", "maskedit", "maskedit-batch", "mask2image", "mask2image-pairs"}:
        add("image_size", infer.get("image_size", [1024, 1024]))
        add("attn_mode", "torch")
        add("seed", infer.get("seed", 42))
        add("fp8_text_encoder", infer.get("fp8_text_encoder", False))
        add("blocks_to_swap", infer.get("blocks_to_swap", 0))
        if args.command == "pipeline":
            for stage in ["maskedit", "mask2image"]:
                add(stage + "_lora_weight", paths.get(stage + "_lora"))
                add(stage + "_infer_steps", infer.get("infer_steps", 50))
                add(stage + "_fp8_scaled", infer.get("fp8_scaled", False))
        else:
            stage = "maskedit" if args.command.startswith("maskedit") else "mask2image"
            add("lora_weight", paths.get(stage + "_lora"))
            add("lora_multiplier", [1.0])
            add("infer_steps", infer.get("infer_steps", 50))
            add("fp8_scaled", infer.get("fp8_scaled", False))
            if args.command == "mask2image":
                add("prompt", config.get("mask2image_prompt"))
        if args.command in {"pipeline", "mask2image-pairs"}:
            add("consistency_mode", "attention")
            add("change_dilate", 3)
            add("before_image_attention_weight", infer.get("tcm_weight", 0.5))
    if args.command == "cache-latents":
        add("vae_dtype", "bfloat16")
    if args.command == "cache-text":
        add("batch_size", 1)
        add("fp8_text_encoder", infer.get("fp8_text_encoder", False))
    if args.command == "train":
        train = config.get("training", {})
        for key, value in {
            "sdpa": True, "mixed_precision": "bf16", "timestep_sampling": "flux2_shift",
            "weighting_scheme": "none", "optimizer_type": "adamw8bit", "learning_rate": 1e-4,
            "gradient_checkpointing": True, "network_module": "musubi_tuner.networks.lora_flux_2",
            "network_dim": 64, "network_alpha": 1, "gradient_accumulation_steps": 8,
            "max_data_loader_n_workers": 0, "save_every_n_epochs": 1,
            "seed": 42,
        }.items():
            add(key, train.get(key, value))
        if "--max_train_steps" not in extra and not any(s.startswith("--max_train_steps=") for s in extra):
            add("max_train_epochs", train.get("max_train_epochs", 16))
        cmd = [sys.executable, "-m", "accelerate.commands.launch", "--num_processes", str(args.num_processes),
               "--num_machines", "1", "--num_cpu_threads_per_process", "1", "--mixed_precision", "bf16",
               "--dynamo_backend", "no"] + (["--multi_gpu"] if args.num_processes > 1 else []) + [
                   "--module", COMMANDS[args.command]]
    return cmd + options + extra


def doctor(config):
    import importlib.metadata
    result = {"python": sys.version, "executable": sys.executable, "paths": {}, "packages": {}}
    for key, value in config.get("paths", {}).items():
        result["paths"][key] = {"path": value, "exists": Path(value).exists()}
    for package in ["torch", "torchvision", "transformers", "diffusers", "accelerate", "safetensors", "openai"]:
        try:
            result["packages"][package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            result["packages"][package] = None
    try:
        import torch
        result["cuda_available"] = torch.cuda.is_available()
        result["visible_devices"] = os.environ.get("CUDA_VISIBLE_DEVICES")
        result["gpu_names"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except Exception as exc:
        result["cuda_error"] = str(exc)
    print(json.dumps(result, indent=2))
    return 0 if all(v["exists"] for v in result["paths"].values()) else 1


def main():
    parser = argparse.ArgumentParser(description="ChangeComposer launch commands. Use COMMAND --help for native options.")
    parser.add_argument("command", choices=list(COMMANDS) + ["doctor"])
    parser.add_argument("--config", default=str(ROOT / "configs/models.json"))
    parser.add_argument("--dry-run", action="store_true", help="Print the exact command; do not load models.")
    parser.add_argument("--num-processes", type=int, default=1, help="Number of training processes.")
    parser.add_argument("--plan-jsonl", help="Replay a frozen plan in the pipeline without calling the planner API.")
    parser.add_argument("--plan-id", help="Plan id; required when a plan file has multiple records.")
    # Forward --help after a command to its actual parser.
    if len(sys.argv) > 1 and sys.argv[1] in COMMANDS and "--help" in sys.argv[2:]:
        command = [sys.executable, "-m", COMMANDS[sys.argv[1]], "--help"]
        env = os.environ.copy()
        env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
        raise SystemExit(subprocess.call(command, env=env))
    args, extra = parser.parse_known_args()
    if args.num_processes < 1:
        parser.error("--num-processes must be positive")
    config = read_config(args.config)
    if args.command == "doctor":
        raise SystemExit(doctor(config))
    if args.plan_jsonl:
        if args.command != "pipeline":
            parser.error("--plan-jsonl is supported only for pipeline")
        records = [json.loads(s) for s in Path(args.plan_jsonl).read_text().splitlines() if s.strip()]
        if args.plan_id:
            records = [r for r in records if str(r.get("id")) == args.plan_id]
        if len(records) != 1:
            parser.error("Select exactly one plan with --plan-id")
        record = records[0]
        if record.get("valid_format") is False or not record.get("combined_prompt", "").strip():
            parser.error("Frozen plan must contain a valid, nonempty combined_prompt")
        if "--input_mask" in extra or "--maskedit_prompt" in extra:
            parser.error("A frozen plan supplies input_mask and maskedit_prompt; omit the explicit arguments")
        extra += ["--input_mask", record["image_path"], "--maskedit_prompt", record["combined_prompt"]]
    command = build_command(args, extra, config)
    print(shlex.join(command), flush=True)
    if args.dry_run:
        return
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    if config.get("paths", {}).get("tokenizer"):
        env["CHANGECOMPOSER_TOKENIZER"] = config["paths"]["tokenizer"]
    # Keep native relative dataset paths anchored to the documented repository root.
    raise SystemExit(subprocess.call(command, cwd=ROOT, env=env))


if __name__ == "__main__":
    main()
