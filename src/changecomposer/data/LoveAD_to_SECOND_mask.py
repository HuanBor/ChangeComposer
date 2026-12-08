import os
from pathlib import Path
from PIL import Image
import numpy as np
from tqdm import tqdm

# =========================
# LoveDA labels (corrected)
# =========================
# no-data      -> 0
# background   -> 1
# building     -> 2
# road         -> 3
# water        -> 4
# barren       -> 5
# forest       -> 6
# agriculture  -> 7

# =========================
# SECOND labels
# =========================
# 0: unchanged
# 1: water
# 2: ground
# 3: low vegetation
# 4: tree
# 5: building
# 6: sports field

SECOND_COLOR_PALETTE = np.array([
    [255, 255, 255],  # unchanged
    [0, 0, 255],      # water
    [128, 128, 128],  # ground
    [0, 128, 0],      # low vegetation
    [0, 255, 0],      # tree
    [128, 0, 0],      # building
    [255, 0, 0],      # sports field
], dtype=np.uint8)

# Correct LoveDA -> SECOND remapping
# 0 (no-data) is set to 255 as ignore
LOVE_DA_TO_SECOND = {
    0: 255,  # no-data -> ignore
    1: 2,    # background   -> ground
    2: 5,    # building     -> building
    3: 2,    # road         -> ground
    4: 1,    # water        -> water
    5: 2,    # barren       -> ground
    6: 4,    # forest       -> tree
    7: 3,    # agriculture  -> low vegetation
}


def ensure_single_channel(mask: np.ndarray) -> np.ndarray:
    if mask.ndim == 2:
        return mask

    if mask.ndim == 3:
        # If all RGB channels are identical, treat as grayscale label mask
        if np.all(mask[..., 0] == mask[..., 1]) and np.all(mask[..., 1] == mask[..., 2]):
            return mask[..., 0]
        raise ValueError(f"Input mask seems to be RGB color image, shape={mask.shape}")

    raise ValueError(f"Unsupported mask shape: {mask.shape}")


def remap_loveda_to_second(mask: np.ndarray) -> np.ndarray:
    mask = ensure_single_channel(mask)

    remapped = np.full(mask.shape, 255, dtype=np.uint8)

    for src_id, dst_id in LOVE_DA_TO_SECOND.items():
        remapped[mask == src_id] = dst_id

    # check whether there are truly unknown ids
    known_ids = set(LOVE_DA_TO_SECOND.keys())
    unique_ids = set(np.unique(mask).tolist())
    unknown_ids = sorted(list(unique_ids - known_ids))
    if len(unknown_ids) > 0:
        print(f"Warning: found unknown label ids: {unknown_ids}")

    return remapped


def label_to_color(label_mask: np.ndarray, palette: np.ndarray) -> np.ndarray:
    color_mask = np.zeros((label_mask.shape[0], label_mask.shape[1], 3), dtype=np.uint8)

    valid = (label_mask >= 0) & (label_mask < len(palette))
    color_mask[valid] = palette[label_mask[valid]]

    # ignore regions (255) shown as black
    color_mask[~valid] = [0, 0, 0]
    return color_mask


def process_folder(input_dir, output_label_dir, output_color_dir=None, suffixes=(".png", ".tif", ".tiff")):
    input_dir = Path(input_dir)
    output_label_dir = Path(output_label_dir)
    output_label_dir.mkdir(parents=True, exist_ok=True)

    if output_color_dir is not None:
        output_color_dir = Path(output_color_dir)
        output_color_dir.mkdir(parents=True, exist_ok=True)

    files = []
    for suf in suffixes:
        files.extend(input_dir.rglob(f"*{suf}"))
    files = sorted(files)

    if len(files) == 0:
        print(f"No files found in {input_dir}")
        return

    print(f"Found {len(files)} mask files.")

    for file_path in tqdm(files):
        mask = np.array(Image.open(file_path))
        remapped = remap_loveda_to_second(mask)

        out_label_path = output_label_dir / file_path.name
        Image.fromarray(remapped).save(out_label_path)

        if output_color_dir is not None:
            color_mask = label_to_color(remapped, SECOND_COLOR_PALETTE)
            out_color_path = output_color_dir / file_path.name
            Image.fromarray(color_mask).save(out_color_path)

    print("Done.")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Convert source class IDs into SECOND labels/colors.")
    parser.add_argument("--input_dir", required=True)
    parser.add_argument("--output_label_dir", required=True)
    parser.add_argument("--output_color_dir", default=None)
    args = parser.parse_args()
    process_folder(args.input_dir, args.output_label_dir, args.output_color_dir)


if __name__ == "__main__":
    main()
