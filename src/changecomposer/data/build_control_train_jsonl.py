import argparse
import json
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Build a training JSONL file for image editing/control training from "
            "triplet metadata. image_path uses the after image, control_path uses "
            "the before image, and caption uses the edit prompt."
        )
    )
    parser.add_argument(
        "--metadata_jsonl",
        type=Path,
        default=Path("Datasets/Layout_Edit/triplets4/metadata.jsonl"),
        help="Path to metadata.jsonl produced by synthesize_triplets_multi_variantv4.py.",
    )
    parser.add_argument(
        "--output_jsonl",
        type=Path,
        default=None,
        help="Output JSONL path. Defaults to <metadata_dir>/train.jsonl.",
    )
    parser.add_argument(
        "--image_field",
        type=str,
        default="after_path",
        help="Metadata field used as target image path.",
    )
    parser.add_argument(
        "--control_field",
        type=str,
        default="before_path",
        help="Metadata field used as control/source image path.",
    )
    parser.add_argument(
        "--caption_field",
        type=str,
        default="combined_prompt",
        help="Metadata field used as caption/prompt.",
    )
    parser.add_argument(
        "--relative_to",
        type=Path,
        default=None,
        help="If set, write image/control paths relative to this directory.",
    )
    parser.add_argument(
        "--skip_missing",
        action="store_true",
        help="Skip records whose image/control files are missing instead of failing.",
    )
    return parser.parse_args()


def maybe_relative(path, relative_to):
    if relative_to is None:
        return str(path)
    return str(path.resolve().relative_to(relative_to.resolve()))


def read_metadata(path):
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield line_no, json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc


def build_record(meta, args, line_no):
    missing_fields = [
        field
        for field in (args.image_field, args.control_field, args.caption_field)
        if field not in meta
    ]
    if missing_fields:
        raise KeyError(
            f"Missing field(s) {missing_fields} in metadata line {line_no}. "
            f"Available keys: {sorted(meta.keys())}"
        )

    image_path = Path(meta[args.image_field])
    control_path = Path(meta[args.control_field])
    caption = str(meta[args.caption_field]).strip()

    return {
        "image_path": maybe_relative(image_path, args.relative_to),
        "control_path": maybe_relative(control_path, args.relative_to),
        "caption": caption,
    }, image_path, control_path


def main():
    args = parse_args()
    metadata_path = args.metadata_jsonl
    output_path = args.output_jsonl or metadata_path.parent / "train.jsonl"

    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata file not found: {metadata_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    total = 0
    written = 0
    skipped = 0
    with output_path.open("w", encoding="utf-8") as out_f:
        for line_no, meta in read_metadata(metadata_path):
            total += 1
            record, image_path, control_path = build_record(meta, args, line_no)

            missing_paths = [
                str(path)
                for path in (image_path, control_path)
                if not path.exists()
            ]
            if missing_paths:
                message = f"Missing file(s) at metadata line {line_no}: {missing_paths}"
                if args.skip_missing:
                    skipped += 1
                    print(f"[Skip] {message}")
                    continue
                raise FileNotFoundError(message)

            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            written += 1

    print(f"[Done] Read {total} metadata records.")
    print(f"[Done] Wrote {written} training records to: {output_path}")
    if skipped:
        print(f"[Done] Skipped {skipped} records with missing files.")


if __name__ == "__main__":
    main()
