#!/usr/bin/env python3
"""Download upstream base files and/or author adapters to the documented layout."""
import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE_REPO = "black-forest-labs/FLUX.2-klein-base-9B"
BASE_REV = "32773329fbe7e81a90ef971740e8ba4b0364ecf3"
VAE_REPO = "black-forest-labs/FLUX.2-dev"
VAE_REV = "26afe3a78bb242c0a8bb181dcc8937bb16e5c66c"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", action="store_true", help="Download the pinned DiT, all four text shards, tokenizer and VAE.")
    parser.add_argument("--repo-id", help="Hugging Face model repository containing the ChangeComposer adapters.")
    parser.add_argument("--revision", default="main", help="Author adapter repo revision; pin a commit when reproducing results.")
    parser.add_argument("--root", type=Path, default=ROOT / "weights")
    args = parser.parse_args()
    if not args.base and not args.repo_id:
        parser.error("Specify --base and/or --repo-id")
    from huggingface_hub import HfApi, hf_hub_download

    def fetch(repo, revision, filename, target):
        cached = hf_hub_download(repo_id=repo, revision=revision, filename=filename)
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copy2(cached, target)
        print(target)

    if args.base:
        api = HfApi()
        files = api.list_repo_files(BASE_REPO, revision=BASE_REV)
        wanted = [f for f in files if f == "flux-2-klein-base-9b.safetensors"
                  or f.startswith("tokenizer/") or f.startswith("text_encoder/")]
        if not any(f.startswith("text_encoder/model-00004") for f in wanted):
            raise RuntimeError("Pinned repo does not contain the expected four-shard text encoder")
        for name in wanted:
            fetch(BASE_REPO, BASE_REV, name, args.root / "base" / name)
        fetch(VAE_REPO, VAE_REV, "ae.safetensors", args.root / "base/ae.safetensors")
    if args.repo_id:
        for name in ["maskedit_1024.safetensors", "mask2image_512.safetensors"]:
            fetch(args.repo_id, args.revision, name, args.root / "changecomposer" / name)


if __name__ == "__main__":
    main()
