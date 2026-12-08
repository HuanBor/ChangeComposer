#!/usr/bin/env python3
"""Build a local Hugging Face upload folder. No network requests or uploads."""
import argparse
import hashlib
import json
import shutil
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = ["maskedit_1024.safetensors", "mask2image_512.safetensors"]


def sha256(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def inspect(path):
    with path.open("rb") as stream:
        size = struct.unpack("<Q", stream.read(8))[0]
        header = json.loads(stream.read(size))
    keep = {"ss_network_dim", "ss_network_alpha", "ss_epoch", "ss_steps", "ss_learning_rate",
            "ss_base_model_version", "ss_network_module", "ss_num_train_items", "ss_output_name", "ss_optimizer",
            "ss_gradient_accumulation_steps", "ss_total_batch_size", "ss_batch_size_per_device", "ss_num_epochs"}
    return {"filename": path.name, "size_bytes": path.stat().st_size, "sha256": sha256(path),
            "training_metadata": {k: v for k, v in header.get("__metadata__", {}).items() if k in keep}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "release/huggingface")
    parser.add_argument("--weights-dir", type=Path, default=ROOT / "weights/changecomposer")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    # Validate everything before writing any destination.
    dest = args.output
    if args.weights_dir.resolve() == dest.resolve():
        parser.error("Export directory must differ from the weights directory")
    for name in FILES:
        if not (args.weights_dir / name).is_file():
            parser.error(f"Missing adapter: {args.weights_dir / name}")
        source = args.weights_dir / name
        target = dest / name
        if target.exists() and source.samefile(target):
            parser.error("Export directory must not contain the input adapter files")
    if dest.exists() and any(dest.iterdir()) and not args.overwrite:
        parser.error(f"Output is nonempty; pass --overwrite to replace named export files: {dest}")
    dest.mkdir(parents=True, exist_ok=True)
    records = []
    for name in FILES:
        source = args.weights_dir / name
        target = dest / name
        shutil.copy2(source, target)
        records.append(inspect(target))
    (dest / "checksums.json").write_text(json.dumps(records, indent=2) + "\n")
    (dest / "SHA256SUMS").write_text("".join(f"{r['sha256']}  {r['filename']}\n" for r in records))
    shutil.copy2(ROOT / "docs/MODEL_CARD.md", dest / "README.md")
    shutil.copy2(ROOT / "configs/models.json", dest / "inference_config.json")
    for name in ["LICENSE-FLUX-base-9B.md", "NOTICE-FLUX.txt"]:
        source = ROOT / "LICENSES" / name
        if source.exists():
            shutil.copy2(source, dest / name)
    print(f"Exported {len(records)} adapters to {dest}. No upload was performed.")


if __name__ == "__main__":
    main()
