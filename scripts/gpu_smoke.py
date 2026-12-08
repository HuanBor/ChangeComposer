#!/usr/bin/env python3
"""Run real GPU inference and one-step training checks; never call the planner API."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/models.json")
    parser.add_argument("--modes", nargs="+", choices=["pipeline", "maskedit", "maskedit-batch", "mask2image", "mask2image-pairs", "train"],
                        default=["pipeline", "maskedit", "maskedit-batch", "mask2image", "mask2image-pairs", "train"])
    parser.add_argument("--maskedit-jsonl", type=Path, help="Optional local real training manifest; use its first item.")
    parser.add_argument("--mask2image-jsonl", type=Path, help="Optional local real training manifest; use its first item.")
    args = parser.parse_args()
    import torch
    if not torch.cuda.is_available():
        parser.error("CUDA is required. Set CUDA_VISIBLE_DEVICES to the physical GPU index before launching.")
    report_dir = ROOT / "reports/gpu_smoke"
    out = ROOT / "outputs/gpu_smoke"
    report_dir.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    results = {"gpu": torch.cuda.get_device_name(0), "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
               "torch": torch.__version__, "runs": []}
    previous = report_dir / "results.json"
    if previous.exists():
        results["runs"] = json.loads(previous.read_text()).get("runs", [])
    prompt = json.loads((ROOT / "examples/plans.jsonl").read_text())["combined_prompt"]

    def run(name, command, native=None):
        log = report_dir / (name + ".log")
        argv = [sys.executable, str(ROOT / "cc.py"), command, "--config", args.config] + (native or [])
        print(f"START {name}: {log}", flush=True)
        start = time.monotonic()
        with log.open("w") as stream:
            result = subprocess.run(argv, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
        record = {"name": name, "exit_code": result.returncode, "seconds": round(time.monotonic() - start, 2),
                  "log": str(log.relative_to(ROOT)), "argv": argv}
        results["runs"].append(record)
        (report_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n")
        print(f"END {name}: exit={result.returncode}, seconds={record['seconds']}", flush=True)
        if result.returncode:
            print("\n".join(log.read_text().replace("\r", "\n").splitlines()[-30:]), flush=True)
            raise SystemExit(result.returncode)

    common = ["--image_size", "512", "512", "--infer_steps", "4", "--seed", "42"]
    for mode in args.modes:
        if mode == "pipeline":
            run(mode, mode, ["--plan-jsonl", "examples/plans.jsonl", "--save_path", str(out / mode),
                            "--image_size", "512", "512", "--maskedit_infer_steps", "4", "--mask2image_infer_steps", "4"])
        elif mode in {"maskedit", "mask2image"}:
            native = common + ["--control_image_path", "examples/mask_before.png", "--save_path", str(out / mode)]
            if mode == "maskedit":
                native += ["--prompt", prompt]
            run(mode, mode, native)
        elif mode == "maskedit-batch":
            run(mode, mode, common + ["--jsonl", "examples/plans.jsonl", "--save_path", str(out / mode), "--devices", "cuda:0"])
        elif mode == "mask2image-pairs":
            import shutil
            pair = out / "pair_inputs"
            for phase, source in [("before", "mask_before.png"), ("after", "mask_after.png")]:
                (pair / phase).mkdir(parents=True, exist_ok=True)
                shutil.copy2(ROOT / "examples" / source, pair / phase / "sample.png")
            run(mode, mode, common + ["--masks_dir", str(pair), "--save_path", str(out / mode)])
        elif mode == "train":
            prepare_training(args, out)
            run("cache-latents", "cache-latents", ["--dataset_config", str(out / "train/all.toml")])
            run("cache-text", "cache-text", ["--dataset_config", str(out / "train/all.toml"), "--batch_size", "1"])
            for stage in ["maskedit", "mask2image"]:
                run("train-" + stage, "train", ["--dataset_config", str(out / f"train/{stage}.toml"),
                    "--output_dir", str(out / f"train/{stage}/checkpoint"), "--output_name", stage + "-smoke",
                    "--max_train_steps", "1", "--network_dim", "64", "--fp8_base", "--fp8_scaled",
                    "--blocks_to_swap", "16", "--max_data_loader_n_workers", "0"])
    print(f"Results: {report_dir / 'results.json'}", flush=True)


def prepare_training(args, out):
    from PIL import Image
    folder = out / "train"
    folder.mkdir(exist_ok=True)
    general = '[general]\nresolution = [256, 256]\nbatch_size = 1\nnum_repeats = 1\nenable_bucket = false\n\n'
    entries = []
    for stage, manifest in [("maskedit", args.maskedit_jsonl), ("mask2image", args.mask2image_jsonl)]:
        target_dir = folder / stage
        target_dir.mkdir(exist_ok=True)
        if manifest:
            with manifest.open() as stream:
                record = next(json.loads(s) for s in stream if s.strip())
        elif stage == "maskedit":
            record = {"image_path": str(ROOT / "examples/mask_after.png"), "control_path": str(ROOT / "examples/mask_before.png"),
                      "caption": "Add a small building region in the upper-left forest area. Keep all other regions unchanged."}
        else:
            generated = out / "pipeline/images/before/mask_before.png"
            if not generated.is_file():
                raise ValueError("For Mask2Image training, supply --mask2image-jsonl or run pipeline mode first.")
            from changecomposer.cli import read_config
            record = {"image_path": str(generated), "control_path": str(ROOT / "examples/mask_before.png"),
                      "caption": read_config(args.config)["mask2image_prompt"]}
        for key in ["image_path", "control_path"]:
            target = target_dir / (key + ".png")
            with Image.open(record[key]) as image:
                method = Image.Resampling.NEAREST if key == "control_path" or stage == "maskedit" else Image.Resampling.BILINEAR
                image.convert("RGB").resize((256, 256), method).save(target)
            record[key] = str(target)
        (target_dir / "train.jsonl").write_text(json.dumps(record) + "\n")
        entry = f'[[datasets]]\nimage_jsonl_file = "{target_dir}/train.jsonl"\ncache_directory = "{target_dir}/cache"\nno_resize_control = true\ncontrol_resolution = [256, 256]\n\n'
        (folder / (stage + ".toml")).write_text(general + entry)
        entries.append(entry)
    (folder / "all.toml").write_text(general + "".join(entries))


if __name__ == "__main__":
    main()
