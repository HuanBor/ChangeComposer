#!/usr/bin/env python3
"""Build a GitHub source archive without weights, logs or local configuration."""
import argparse
import hashlib
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIRECTORIES = ("src", "scripts", "tests", "docs", "examples", "LICENSES", ".github")
ROOT_FILES = ("cc.py", "README.md", "README.zh-CN.md", "pyproject.toml", "requirements.txt",
              ".gitignore", "LICENSE", "NOTICE.md", "CITATION.cff", "weights/README.md")
EXCLUDED_PARTS = {"__pycache__", ".pytest_cache", ".ruff_cache", ".git", ".venv"}
EXCLUDED_NAMES = {"source_manifest.json", "CODE_MANIFEST.json", ".DS_Store"}
PUBLIC_SUFFIXES = {".py", ".sh", ".md", ".json", ".jsonl", ".toml", ".txt", ".cff", ".yml", ".yaml",
                   ".png", ".jpg", ".jpeg", ".svg", ".pdf"}
TEXT_SUFFIXES = {".py", ".sh", ".md", ".json", ".jsonl", ".toml", ".txt", ".cff", ".yml", ".yaml", ".svg"}
SENSITIVE = re.compile(r"(?:sk-[A-Za-z0-9_-]{16,}|wandb_v1_[A-Za-z0-9_-]{16,}|hf_[A-Za-z0-9]{24,}|AKIA[A-Z0-9]{16})")
PRIVATE_PATH = re.compile(r"/(?:mnt/sdd|home)/[A-Za-z0-9_.-]+/")


def release_files():
    files = {ROOT / name for name in ROOT_FILES}
    files.add(ROOT / "configs/models.json")
    files.update((ROOT / "configs/datasets").glob("*.toml"))
    for folder in DIRECTORIES:
        for path in (ROOT / folder).rglob("*"):
            if not path.is_file() or path.suffix.lower() not in PUBLIC_SUFFIXES:
                continue
            if any(part in EXCLUDED_PARTS or part.endswith(".egg-info") for part in path.relative_to(ROOT).parts):
                continue
            if path.name in EXCLUDED_NAMES or path.name.endswith(".local.json"):
                continue
            files.add(path)
    return sorted(files)


def validate_file(path):
    relative = str(path.relative_to(ROOT))
    if path.is_symlink():
        raise ValueError(f"Source files must not be symlinks: {relative}")
    data = path.read_bytes()
    if path.suffix.lower() in TEXT_SUFFIXES:
        text = data.decode("utf-8")
        if SENSITIVE.search(text):
            raise ValueError(f"Possible credential in {relative}; value omitted")
        if PRIVATE_PATH.search(text):
            raise ValueError(f"Private machine path in {relative}")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "release/ChangeComposer-code.zip")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".zip":
        parser.error("--output must be a .zip file")
    entries = []
    for path in release_files():
        try:
            data = validate_file(path)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        entries.append((path, hashlib.sha256(data).hexdigest()))
    # Validate the complete selection before creating or replacing the archive.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.output, "w", zipfile.ZIP_DEFLATED) as archive:
        for path, _ in entries:
            archive.write(path, arcname="ChangeComposer/" + path.relative_to(ROOT).as_posix())
        sums = "".join(f"{digest}  {path.relative_to(ROOT).as_posix()}\n" for path, digest in entries)
        archive.writestr("ChangeComposer/SHA256SUMS", sums)
    digest = hashlib.sha256(args.output.read_bytes()).hexdigest()
    args.output.with_suffix(args.output.suffix + ".sha256").write_text(f"{digest}  {args.output.name}\n")
    print(f"Prepared {len(entries)} files, {args.output.stat().st_size} bytes: {args.output}")


if __name__ == "__main__":
    main()
