import os
import json
import argparse
from pathlib import Path
from tqdm import tqdm


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


DEFAULT_CAPTION = (
    "Generate a realistic overhead remote sensing image from the given semantic segmentation mask. "
    "Strictly preserve the spatial layout, object boundaries, and land-cover categories defined by the mask."
)


def collect_files(folder):
    """
    Collect image files from a folder.
    Return a dict: {filename: full_path}
    """
    folder = Path(folder)
    files = {}

    for p in folder.iterdir():
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            files[p.name] = p

    return files


def build_jsonl(image_dir, mask_dir, output_jsonl, caption=DEFAULT_CAPTION, use_abs_path=True):
    image_dir = Path(image_dir)
    mask_dir = Path(mask_dir)
    output_jsonl = Path(output_jsonl)

    assert image_dir.exists(), f"Image dir does not exist: {image_dir}"
    assert mask_dir.exists(), f"Mask dir does not exist: {mask_dir}"

    image_files = collect_files(image_dir)
    mask_files = collect_files(mask_dir)

    common_names = sorted(set(image_files.keys()) & set(mask_files.keys()))
    missing_masks = sorted(set(image_files.keys()) - set(mask_files.keys()))
    missing_images = sorted(set(mask_files.keys()) - set(image_files.keys()))

    print(f"Number of images: {len(image_files)}")
    print(f"Number of masks : {len(mask_files)}")
    print(f"Matched pairs   : {len(common_names)}")
    print(f"Images without masks: {len(missing_masks)}")
    print(f"Masks without images: {len(missing_images)}")

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)

    with open(output_jsonl, "w", encoding="utf-8") as f:
        for name in tqdm(common_names, desc="Writing jsonl"):
            image_path = image_files[name]
            control_path = mask_files[name]

            if use_abs_path:
                image_path = image_path.resolve()
                control_path = control_path.resolve()

            item = {
                "image_path": str(image_path),
                "control_path": str(control_path),
                "caption": caption
            }

            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"\nDone. JSONL saved to: {output_jsonl}")

    if len(missing_masks) > 0:
        print("\nExamples of images without masks:")
        for x in missing_masks[:10]:
            print("  ", x)

    if len(missing_images) > 0:
        print("\nExamples of masks without images:")
        for x in missing_images[:10]:
            print("  ", x)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build jsonl file for remote sensing mask-to-image baseline training."
    )

    parser.add_argument(
        "--image_dir",
        type=str,
        required=True,
        help="Folder containing target remote sensing images."
    )

    parser.add_argument(
        "--mask_dir",
        type=str,
        required=True,
        help="Folder containing corresponding semantic segmentation masks."
    )

    parser.add_argument(
        "--output_jsonl",
        type=str,
        required=True,
        help="Output jsonl file path."
    )

    parser.add_argument(
        "--caption",
        type=str,
        default=DEFAULT_CAPTION,
        help="Fixed caption used for all samples."
    )

    parser.add_argument(
        "--relative_path",
        action="store_true",
        help="Use relative paths instead of absolute paths."
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    build_jsonl(
        image_dir=args.image_dir,
        mask_dir=args.mask_dir,
        output_jsonl=args.output_jsonl,
        caption=args.caption,
        use_abs_path=not args.relative_path
    )
