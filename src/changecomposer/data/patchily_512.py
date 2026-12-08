import os
from pathlib import Path
from PIL import Image
from tqdm import tqdm


# 支持的后缀
IMG_EXTS = [".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"]


def build_file_index(folder: Path):
    files = {}
    for p in folder.iterdir():
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            files[p.stem] = p
    return files


def crop_and_save(img_path: Path, mask_path: Path, out_img_dir: Path, out_mask_dir: Path, patch_size=512):
    img = Image.open(img_path)
    mask = Image.open(mask_path)

    w, h = img.size
    mw, mh = mask.size

    if (w, h) != (mw, mh):
        print(f"Skip {img_path.name}: image size {img.size} != mask size {mask.size}")
        return 0

    if (w, h) != (1024, 1024):
        print(f"Skip {img_path.name}: expected 1024x1024, got {w}x{h}")
        return 0

    count = 0
    patch_id = 0

    for top in range(0, h, patch_size):
        for left in range(0, w, patch_size):
            right = left + patch_size
            bottom = top + patch_size

            img_patch = img.crop((left, top, right, bottom))
            mask_patch = mask.crop((left, top, right, bottom))

            img_out_name = f"{img_path.stem}_{patch_id}{img_path.suffix}"
            mask_out_name = f"{mask_path.stem}_{patch_id}{mask_path.suffix}"

            img_patch.save(out_img_dir / img_out_name)
            mask_patch.save(out_mask_dir / mask_out_name)

            patch_id += 1
            count += 1

    return count


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Crop paired imagery and masks into aligned patches.")
    parser.add_argument("--image_dir", type=Path, required=True)
    parser.add_argument("--mask_dir", type=Path, required=True)
    parser.add_argument("--output_image_dir", type=Path, required=True)
    parser.add_argument("--output_mask_dir", type=Path, required=True)
    parser.add_argument("--patch_size", type=int, default=512)
    args = parser.parse_args()
    if args.patch_size <= 0:
        parser.error("patch_size must be positive")
    IMAGE_DIR, MASK_DIR = args.image_dir, args.mask_dir
    OUT_IMAGE_DIR, OUT_MASK_DIR = args.output_image_dir, args.output_mask_dir
    PATCH_SIZE = args.patch_size
    OUT_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    OUT_MASK_DIR.mkdir(parents=True, exist_ok=True)

    image_index = build_file_index(IMAGE_DIR)
    mask_index = build_file_index(MASK_DIR)

    common_names = sorted(set(image_index.keys()) & set(mask_index.keys()))
    missing_masks = sorted(set(image_index.keys()) - set(mask_index.keys()))
    missing_images = sorted(set(mask_index.keys()) - set(image_index.keys()))

    print(f"Found images: {len(image_index)}")
    print(f"Found masks : {len(mask_index)}")
    print(f"Matched pairs: {len(common_names)}")

    if missing_masks:
        print(f"Images without masks: {len(missing_masks)}")
    if missing_images:
        print(f"Masks without images: {len(missing_images)}")

    total_patches = 0
    valid_pairs = 0

    for name in tqdm(common_names):
        img_path = image_index[name]
        mask_path = mask_index[name]

        num = crop_and_save(
            img_path=img_path,
            mask_path=mask_path,
            out_img_dir=OUT_IMAGE_DIR,
            out_mask_dir=OUT_MASK_DIR,
            patch_size=PATCH_SIZE
        )
        if num > 0:
            valid_pairs += 1
            total_patches += num

    print("\nDone.")
    print(f"Valid pairs processed: {valid_pairs}")
    print(f"Total image patches: {total_patches}")
    print(f"Total mask patches : {total_patches}")


if __name__ == "__main__":
    main()
