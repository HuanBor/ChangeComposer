"""Convert 0-based unified EarthVL IDs (or raw LoveDA IDs) into exact RGB masks."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

PALETTE = np.asarray([(0, 0, 0), (255, 255, 255), (255, 0, 0), (255, 255, 0),
    (0, 0, 255), (204, 179, 224), (0, 255, 0), (255, 192, 128), (153, 0, 153)], dtype=np.uint8)


def convert(input_path, output_path, source="earthvl"):
    with Image.open(input_path) as image:
        ids = np.asarray(image)
    if ids.ndim != 2:
        raise ValueError(f"Expected single-channel class IDs, got {ids.shape}: {input_path}")
    maximum = 7 if source == "loveda" else 8
    if np.any((ids < 0) | (ids > maximum)):
        raise ValueError(f"Expected IDs 0..{maximum}; unknown values in {input_path}: {np.unique(ids)}")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(PALETTE[ids]).save(output_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--source", choices=["earthvl", "loveda"], required=True)
    args = parser.parse_args()
    files = sorted(p for p in args.input_dir.rglob("*") if p.suffix.lower() in {".png", ".tif", ".tiff"})
    if not files:
        parser.error("No masks found")
    for path in files:
        convert(path, args.output_dir / path.relative_to(args.input_dir).with_suffix(".png"), args.source)
    print(f"Converted {len(files)} masks")


if __name__ == "__main__":
    main()
