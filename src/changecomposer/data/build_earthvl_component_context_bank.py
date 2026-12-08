import os
import json
import math
import argparse
from pathlib import Path
from collections import defaultdict, Counter

import numpy as np
from PIL import Image
from scipy import ndimage as ndi


# =========================================================
# EarthVL Palette and Class Definition
# =========================================================
# Component classes:
#   building, road, water, barren, forest, agriculture, playground
#
# Context-only / ignore-like classes:
#   no_data, background

# LoveDA and EarthVL inputs use the unified EarthVL palette. Optional SECOND
# sports-field components are converted to the playground class. No-data and
# background contribute context statistics but are not stored as components.
# =========================================================

CLASS_INFO = {
    0: {"name": "no_data", "color": (0, 0, 0), "extract_component": False},
    1: {"name": "background", "color": (255, 255, 255), "extract_component": False},

    2: {"name": "building", "color": (255, 0, 0), "extract_component": True},
    3: {"name": "road", "color": (255, 255, 0), "extract_component": True},
    4: {"name": "water", "color": (0, 0, 255), "extract_component": True},
    5: {"name": "barren", "color": (204, 179, 224), "extract_component": True},
    6: {"name": "forest", "color": (0, 255, 0), "extract_component": True},
    7: {"name": "agriculture", "color": (255, 192, 128), "extract_component": True},
    8: {"name": "playground", "color": (153, 0, 153), "extract_component": True},
}

CLASS_NAME_TO_ID = {v["name"]: k for k, v in CLASS_INFO.items()}
COMPONENT_CLASS_IDS = [
    k for k, v in CLASS_INFO.items()
    if v.get("extract_component", False)
]

NO_DATA_ID = CLASS_NAME_TO_ID["no_data"]
BACKGROUND_ID = CLASS_NAME_TO_ID["background"]
PLAYGROUND_ID = CLASS_NAME_TO_ID["playground"]

# SECOND sports field color.
# 注意：SECOND 里的 sports field 是红色 (255, 0, 0)，
# 但在 EarthVL 里红色表示 building。
# 因此 SECOND 必须单独解析，不能直接用 EarthVL 的 rgb_to_id。
SECOND_SPORTS_FIELD_COLOR = (255, 0, 0)


# =========================================================
# Basic Utilities
# =========================================================

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def list_image_files(folder):
    if folder is None:
        return []
    exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
    paths = []
    for p in Path(folder).rglob("*"):
        if p.suffix.lower() in exts:
            paths.append(str(p))
    return sorted(paths)


def load_rgb_mask(path):
    img = Image.open(path).convert("RGB")
    return np.array(img)


def save_binary_mask(mask_bool, path):
    arr = mask_bool.astype(np.uint8) * 255
    Image.fromarray(arr, mode="L").save(path)


def save_rgba_patch(mask_bool, class_color, path):
    h, w = mask_bool.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[..., 0] = class_color[0]
    rgba[..., 1] = class_color[1]
    rgba[..., 2] = class_color[2]
    rgba[..., 3] = mask_bool.astype(np.uint8) * 255
    Image.fromarray(rgba, mode="RGBA").save(path)


def rgb_to_int(rgb):
    return (int(rgb[0]) << 16) + (int(rgb[1]) << 8) + int(rgb[2])


COLOR_INT_TO_CLASS_ID = {
    rgb_to_int(info["color"]): class_id
    for class_id, info in CLASS_INFO.items()
}


def earthvl_rgb_to_id(mask_rgb, unknown_as=NO_DATA_ID):
    """
    Convert EarthVL-style RGB mask to id mask.

    LoveDA masks can also use this function,
    because the user has already remapped LoveDA colors to EarthVL palette.
    """
    color_int = (
        (mask_rgb[..., 0].astype(np.int32) << 16)
        + (mask_rgb[..., 1].astype(np.int32) << 8)
        + mask_rgb[..., 2].astype(np.int32)
    )

    id_mask = np.full(mask_rgb.shape[:2], unknown_as, dtype=np.uint8)

    for c_int, class_id in COLOR_INT_TO_CLASS_ID.items():
        id_mask[color_int == c_int] = class_id

    return id_mask


def second_sports_to_playground_id_mask(mask_rgb):
    """
    Parse SECOND mask only for sports field.

    SECOND sports field color is (255, 0, 0).
    We map it to EarthVL playground id.

    Other pixels are set as background so they can be used as weak context,
    but only playground components are extracted.
    """
    id_mask = np.full(mask_rgb.shape[:2], BACKGROUND_ID, dtype=np.uint8)

    sports_rgb = np.array(SECOND_SPORTS_FIELD_COLOR, dtype=np.uint8)
    sports_mask = np.all(mask_rgb == sports_rgb[None, None, :], axis=-1)

    id_mask[sports_mask] = PLAYGROUND_ID
    return id_mask


def binary_perimeter(mask_bool):
    eroded = ndi.binary_erosion(mask_bool)
    boundary = mask_bool ^ eroded
    return int(boundary.sum())


def compactness(area, perimeter):
    if perimeter <= 0:
        return 0.0
    return float(4.0 * math.pi * area / (perimeter * perimeter))


def bbox_from_mask(mask_bool):
    ys, xs = np.where(mask_bool)
    y1, y2 = ys.min(), ys.max()
    x1, x2 = xs.min(), xs.max()
    return int(x1), int(y1), int(x2), int(y2)


def crop_with_bbox(arr, bbox):
    x1, y1, x2, y2 = bbox
    return arr[y1:y2 + 1, x1:x2 + 1]


def dilated_ring(mask_bool, radius):
    if radius <= 0:
        return np.zeros_like(mask_bool, dtype=bool)

    structure = ndi.generate_binary_structure(2, 1)
    dilated = ndi.binary_dilation(
        mask_bool,
        structure=structure,
        iterations=radius
    )
    ring = np.logical_and(dilated, ~mask_bool)
    return ring


def position_bucket(cx_norm, cy_norm):
    bx = min(2, int(cx_norm * 3.0))
    by = min(2, int(cy_norm * 3.0))
    return f"{by}_{bx}"


# =========================================================
# Component Extraction
# =========================================================

def extract_components_for_class(binary_mask, min_area):
    labeled, num = ndi.label(binary_mask)
    components = []

    for comp_id in range(1, num + 1):
        comp_mask = labeled == comp_id
        area = int(comp_mask.sum())

        if area < min_area:
            continue

        components.append(comp_mask)

    return components


def compute_component_record(
    comp_mask,
    full_id_mask,
    class_id,
    image_path,
    source_dataset,
    ring_radius,
):
    h, w = full_id_mask.shape

    area = int(comp_mask.sum())
    perimeter = binary_perimeter(comp_mask)
    comp = compactness(area, perimeter)

    x1, y1, x2, y2 = bbox_from_mask(comp_mask)
    bw = x2 - x1 + 1
    bh = y2 - y1 + 1

    ys, xs = np.where(comp_mask)
    cy = float(ys.mean())
    cx = float(xs.mean())

    cx_norm = cx / max(1, w - 1)
    cy_norm = cy / max(1, h - 1)

    touch_border = bool(
        x1 == 0 or y1 == 0 or x2 == w - 1 or y2 == h - 1
    )

    ring = dilated_ring(comp_mask, radius=ring_radius)
    ring_ids = full_id_mask[ring]

    # no_data 不参与上下文统计；
    # background 可以作为上下文，因为它可能表示周围空白/未标注区域。
    valid_ring_ids = ring_ids[ring_ids != NO_DATA_ID]

    neighbor_counter = Counter(valid_ring_ids.tolist())
    neighbor_pixel_total = int(sum(neighbor_counter.values()))

    if neighbor_pixel_total > 0:
        neighbor_distribution = {
            CLASS_INFO[int(k)]["name"]: float(v / neighbor_pixel_total)
            for k, v in sorted(neighbor_counter.items())
            if int(k) in CLASS_INFO
        }

        dominant_host_id = max(neighbor_counter.items(), key=lambda x: x[1])[0]
        dominant_host = CLASS_INFO[int(dominant_host_id)]["name"]
        context_valid = True
    else:
        neighbor_distribution = {}
        dominant_host = None
        context_valid = False

    record = {
        "source_dataset": source_dataset,
        "image_path": image_path,

        "class_id": int(class_id),
        "class_name": CLASS_INFO[int(class_id)]["name"],

        "area": area,
        "image_area_ratio": float(area / float(h * w)),

        "perimeter": perimeter,
        "compactness": float(comp),

        "bbox_xyxy": [int(x1), int(y1), int(x2), int(y2)],
        "bbox_width": int(bw),
        "bbox_height": int(bh),
        "aspect_ratio": float(bw / max(1, bh)),

        "centroid_xy": [float(cx), float(cy)],
        "centroid_xy_norm": [float(cx_norm), float(cy_norm)],
        "position_bucket_3x3": position_bucket(cx_norm, cy_norm),

        "touch_border": touch_border,

        "ring_radius": int(ring_radius),
        "context_valid": context_valid,
        "neighbor_pixel_total": neighbor_pixel_total,
        "neighbor_distribution": neighbor_distribution,
        "dominant_host": dominant_host,
    }

    return record


# =========================================================
# Save One Component
# =========================================================

def save_component(
    comp_mask,
    record,
    component_root,
    component_index,
):
    class_id = int(record["class_id"])
    class_name = record["class_name"]
    class_color = CLASS_INFO[class_id]["color"]

    comp_name = f"{component_index:08d}"

    x1, y1, x2, y2 = record["bbox_xyxy"]
    crop_mask = crop_with_bbox(
        comp_mask.astype(np.uint8),
        (x1, y1, x2, y2)
    ).astype(bool)

    class_dir = component_root / class_name
    ensure_dir(class_dir)

    binary_path = class_dir / f"{comp_name}_mask.png"
    rgba_path = class_dir / f"{comp_name}_patch.png"

    save_binary_mask(crop_mask, binary_path)
    save_rgba_patch(crop_mask, class_color, rgba_path)

    record["component_id"] = comp_name
    record["binary_mask_path"] = str(binary_path)
    record["rgba_patch_path"] = str(rgba_path)

    return record


# =========================================================
# Dataset Processing
# =========================================================

def process_earthvl_style_dataset(
    mask_dir,
    source_dataset,
    component_root,
    start_component_index,
    min_area,
    ring_radius,
):
    """
    Used for:
    1. LoveDA masks that have been remapped to EarthVL palette.
    2. Native EarthVL color masks.
    """
    records = []
    component_index = start_component_index

    mask_paths = list_image_files(mask_dir)
    print(f"[Info] Found {len(mask_paths)} masks from {source_dataset}: {mask_dir}")

    for img_path in mask_paths:
        rgb_mask = load_rgb_mask(img_path)
        id_mask = earthvl_rgb_to_id(rgb_mask)

        for class_id in COMPONENT_CLASS_IDS:
            binary = id_mask == class_id
            comps = extract_components_for_class(binary, min_area=min_area)

            for comp_mask in comps:
                record = compute_component_record(
                    comp_mask=comp_mask,
                    full_id_mask=id_mask,
                    class_id=class_id,
                    image_path=img_path,
                    source_dataset=source_dataset,
                    ring_radius=ring_radius,
                )

                record = save_component(
                    comp_mask=comp_mask,
                    record=record,
                    component_root=component_root,
                    component_index=component_index,
                )

                records.append(record)
                component_index += 1

    return records, component_index


def process_second_sports_dataset(
    second_mask_dir,
    component_root,
    start_component_index,
    min_area,
    ring_radius,
):
    """
    Extract only SECOND sports field components and save them as EarthVL playground.
    """
    records = []
    component_index = start_component_index

    if second_mask_dir is None:
        print("[Info] SECOND mask dir is None. Skip SECOND sports field supplement.")
        return records, component_index

    if not os.path.isdir(second_mask_dir):
        print(f"[Warning] SECOND mask dir does not exist: {second_mask_dir}")
        return records, component_index

    mask_paths = list_image_files(second_mask_dir)
    print(f"[Info] Found {len(mask_paths)} SECOND masks: {second_mask_dir}")

    for img_path in mask_paths:
        rgb_mask = load_rgb_mask(img_path)
        id_mask = second_sports_to_playground_id_mask(rgb_mask)

        binary = id_mask == PLAYGROUND_ID
        comps = extract_components_for_class(binary, min_area=min_area)

        for comp_mask in comps:
            record = compute_component_record(
                comp_mask=comp_mask,
                full_id_mask=id_mask,
                class_id=PLAYGROUND_ID,
                image_path=img_path,
                source_dataset="SECOND_sports_field_as_playground",
                ring_radius=ring_radius,
            )

            record = save_component(
                comp_mask=comp_mask,
                record=record,
                component_root=component_root,
                component_index=component_index,
            )

            records.append(record)
            component_index += 1

    return records, component_index


# =========================================================
# Context Bank Aggregation
# =========================================================

def summarize_numeric(values):
    if len(values) == 0:
        return {
            "count": 0,
            "mean": None,
            "std": None,
            "min": None,
            "max": None,
            "median": None,
        }

    arr = np.array(values, dtype=np.float32)
    return {
        "count": int(arr.size),
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "median": float(np.median(arr)),
    }


def build_context_bank(all_records):
    global_stats = {
        "per_class": defaultdict(lambda: {
            "num_components": 0,
            "source_dataset_counter": Counter(),

            "area_list": [],
            "image_area_ratio_list": [],
            "aspect_ratio_list": [],
            "compactness_list": [],

            "touch_border_count": 0,
            "position_bucket_counter": Counter(),

            "neighbor_pixel_counter": Counter(),
            "dominant_host_counter": Counter(),
        })
    }

    for rec in all_records:
        class_name = rec["class_name"]
        stat = global_stats["per_class"][class_name]

        stat["num_components"] += 1
        stat["source_dataset_counter"][rec["source_dataset"]] += 1

        stat["area_list"].append(rec["area"])
        stat["image_area_ratio_list"].append(rec["image_area_ratio"])
        stat["aspect_ratio_list"].append(rec["aspect_ratio"])
        stat["compactness_list"].append(rec["compactness"])

        if rec["touch_border"]:
            stat["touch_border_count"] += 1

        stat["position_bucket_counter"][rec["position_bucket_3x3"]] += 1

        if rec["context_valid"]:
            if rec["dominant_host"] is not None:
                stat["dominant_host_counter"][rec["dominant_host"]] += 1

            for k, v in rec["neighbor_distribution"].items():
                stat["neighbor_pixel_counter"][k] += v

    context_bank = {"per_class": {}}

    for class_name, stat in global_stats["per_class"].items():
        num = max(1, stat["num_components"])

        neighbor_total = sum(stat["neighbor_pixel_counter"].values())
        if neighbor_total > 0:
            neighbor_distribution = {
                k: float(v / neighbor_total)
                for k, v in stat["neighbor_pixel_counter"].items()
            }
        else:
            neighbor_distribution = {}

        dominant_total = sum(stat["dominant_host_counter"].values())
        if dominant_total > 0:
            dominant_distribution = {
                k: float(v / dominant_total)
                for k, v in stat["dominant_host_counter"].items()
            }
        else:
            dominant_distribution = {}

        position_total = sum(stat["position_bucket_counter"].values())
        if position_total > 0:
            position_distribution = {
                k: float(v / position_total)
                for k, v in stat["position_bucket_counter"].items()
            }
        else:
            position_distribution = {}

        context_bank["per_class"][class_name] = {
            "num_components": int(stat["num_components"]),
            "source_dataset_distribution": dict(stat["source_dataset_counter"]),

            "area": summarize_numeric(stat["area_list"]),
            "image_area_ratio": summarize_numeric(stat["image_area_ratio_list"]),
            "aspect_ratio": summarize_numeric(stat["aspect_ratio_list"]),
            "compactness": summarize_numeric(stat["compactness_list"]),

            "touch_border_ratio": float(stat["touch_border_count"] / num),

            "position_bucket_distribution_3x3": position_distribution,
            "neighbor_distribution": neighbor_distribution,
            "dominant_host_distribution": dominant_distribution,
        }

    return context_bank


# =========================================================
# Main Builder
# =========================================================

def build_banks(
    loveda_mask_dir,
    earthvl_mask_dir,
    second_mask_dir,
    output_dir,
    min_area_loveda=64,
    min_area_earthvl=64,
    min_area_second_sports=64,
    ring_radius=12,
):
    output_dir = Path(output_dir)
    component_root = output_dir / "component_bank"
    ensure_dir(component_root)

    for class_id in COMPONENT_CLASS_IDS:
        class_name = CLASS_INFO[class_id]["name"]
        ensure_dir(component_root / class_name)

    all_records = []
    component_index = 0

    # 1. LoveDA remapped to EarthVL palette
    if loveda_mask_dir is not None and os.path.isdir(loveda_mask_dir):
        records, component_index = process_earthvl_style_dataset(
            mask_dir=loveda_mask_dir,
            source_dataset="LoveDA_remapped_to_EarthVL",
            component_root=component_root,
            start_component_index=component_index,
            min_area=min_area_loveda,
            ring_radius=ring_radius,
        )
        all_records.extend(records)
    else:
        print(f"[Info] Skip LoveDA. Invalid or empty dir: {loveda_mask_dir}")

    # 2. Native EarthVL masks
    if earthvl_mask_dir is not None and os.path.isdir(earthvl_mask_dir):
        records, component_index = process_earthvl_style_dataset(
            mask_dir=earthvl_mask_dir,
            source_dataset="EarthVL",
            component_root=component_root,
            start_component_index=component_index,
            min_area=min_area_earthvl,
            ring_radius=ring_radius,
        )
        all_records.extend(records)
    else:
        print(f"[Info] Skip EarthVL. Invalid or empty dir: {earthvl_mask_dir}")

    # 3. SECOND sports field supplement -> EarthVL playground
    records, component_index = process_second_sports_dataset(
        second_mask_dir=second_mask_dir,
        component_root=component_root,
        start_component_index=component_index,
        min_area=min_area_second_sports,
        ring_radius=ring_radius,
    )
    all_records.extend(records)

    # 4. Build context bank
    context_bank = build_context_bank(all_records)

    # 5. Save json outputs
    components_jsonl_path = output_dir / "components.jsonl"
    with open(components_jsonl_path, "w", encoding="utf-8") as f:
        for rec in all_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    with open(output_dir / "context_bank.json", "w", encoding="utf-8") as f:
        json.dump(context_bank, f, ensure_ascii=False, indent=2)

    index_by_class = defaultdict(list)
    for rec in all_records:
        index_by_class[rec["class_name"]].append(rec["component_id"])

    with open(output_dir / "component_index_by_class.json", "w", encoding="utf-8") as f:
        json.dump(index_by_class, f, ensure_ascii=False, indent=2)

    summary = {
        "total_components": len(all_records),
        "per_class_count": {
            k: len(v) for k, v in sorted(index_by_class.items())
        },
        "component_classes": [
            CLASS_INFO[class_id]["name"]
            for class_id in COMPONENT_CLASS_IDS
        ],
        "note": (
            "LoveDA masks are assumed to have been remapped to EarthVL palette. "
            "EarthVL masks use EarthVL palette directly. "
            "SECOND sports field color (255, 0, 0) is extracted only from SECOND "
            "and saved as EarthVL playground components."
        )
    }

    with open(output_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n[Done]")
    print(f"Total components: {len(all_records)}")
    print(f"Output dir      : {output_dir}")
    print(f"Components jsonl: {components_jsonl_path}")
    print("Per-class count:")
    for k, v in summary["per_class_count"].items():
        print(f"  {k}: {v}")


# =========================================================
# CLI
# =========================================================

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--loveda_mask_dir",
        type=str,
        default=None,
        help=(
            "Directory of LoveDA color masks that have already been "
            "remapped to EarthVL palette."
        )
    )

    parser.add_argument(
        "--earthvl_mask_dir",
        type=str,
        default=None,
        help="Directory of native EarthVL color masks."
    )

    parser.add_argument(
        "--second_mask_dir",
        type=str,
        default=None,
        help=(
            "Directory of SECOND color masks. "
            "Only sports field color (255, 0, 0) will be extracted "
            "and mapped to EarthVL playground."
        )
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Output directory for component bank and context bank."
    )

    parser.add_argument(
        "--min_area_loveda",
        type=int,
        default=128,
        help="Minimum connected component area for LoveDA-remapped masks."
    )

    parser.add_argument(
        "--min_area_earthvl",
        type=int,
        default=128,
        help="Minimum connected component area for EarthVL masks."
    )

    parser.add_argument(
        "--min_area_second_sports",
        type=int,
        default=128,
        help="Minimum connected component area for SECOND sports field supplement."
    )

    parser.add_argument(
        "--ring_radius",
        type=int,
        default=12,
        help="Radius of local context ring around each component."
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    build_banks(
        loveda_mask_dir=args.loveda_mask_dir,
        earthvl_mask_dir=args.earthvl_mask_dir,
        second_mask_dir=args.second_mask_dir,
        output_dir=args.output_dir,
        min_area_loveda=args.min_area_loveda,
        min_area_earthvl=args.min_area_earthvl,
        min_area_second_sports=args.min_area_second_sports,
        ring_radius=args.ring_radius,
    )
