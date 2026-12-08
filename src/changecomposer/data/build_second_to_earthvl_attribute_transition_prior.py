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
# SECOND palette definition
# =========================================================
SECOND_CLASS_INFO = {
    0: {"second_name": "water", "earthvl_name": "water", "color": (0, 0, 255)},
    1: {"second_name": "ground", "earthvl_name": "background", "color": (128, 128, 128)},
    2: {"second_name": "low_vegetation", "earthvl_name": "agriculture", "color": (0, 128, 0)},
    3: {"second_name": "tree", "earthvl_name": "forest", "color": (0, 255, 0)},
    4: {"second_name": "building", "earthvl_name": "building", "color": (128, 0, 0)},
    5: {"second_name": "sports_field", "earthvl_name": "playground", "color": (255, 0, 0)},
    255: {"second_name": "ignore", "earthvl_name": "ignore", "color": (255, 255, 255)},
}

# EarthVL 类空间中用于 mask edit 的主要类别
# 注意：这里的 background 来自 SECOND ground
EARTHVL_FOCUS_CLASS_NAMES = [
    "background",
    "agriculture",
    "forest",
    "building",
    "playground",
]

EARTHVL_FOCUS_WITH_WATER_CLASS_NAMES = [
    "water",
    "background",
    "agriculture",
    "forest",
    "building",
    "playground",
]

SECOND_VALID_CLASS_IDS = [0, 1, 2, 3, 4, 5]


def second_name(class_id):
    return SECOND_CLASS_INFO[int(class_id)]["second_name"]


def earthvl_name(class_id):
    return SECOND_CLASS_INFO[int(class_id)]["earthvl_name"]


def rgb_to_int(rgb):
    return (int(rgb[0]) << 16) + (int(rgb[1]) << 8) + int(rgb[2])


COLOR_INT_TO_SECOND_ID = {
    rgb_to_int(v["color"]): k for k, v in SECOND_CLASS_INFO.items()
}


# =========================================================
# IO utils
# =========================================================
def list_image_files(folder):
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    paths = []
    for p in Path(folder).rglob("*"):
        if p.suffix.lower() in exts:
            paths.append(str(p))
    return sorted(paths)


def build_name_to_path(folder):
    """
    默认按文件名配对。
    如果 label1/label2 中存在同名文件重复，建议改成相对路径配对。
    """
    mapping = {}
    for p in list_image_files(folder):
        mapping[os.path.basename(p)] = p
    return mapping


def load_rgb_mask(path):
    return np.array(Image.open(path).convert("RGB"))


def second_rgb_to_id(mask_rgb):
    h, w, _ = mask_rgb.shape
    color_int = (
        (mask_rgb[..., 0].astype(np.int32) << 16)
        + (mask_rgb[..., 1].astype(np.int32) << 8)
        + mask_rgb[..., 2].astype(np.int32)
    )

    id_mask = np.full((h, w), 255, dtype=np.uint8)

    for c_int, class_id in COLOR_INT_TO_SECOND_ID.items():
        id_mask[color_int == c_int] = class_id

    return id_mask


# =========================================================
# Geometry utils
# =========================================================
def bbox_from_mask(mask_bool):
    ys, xs = np.where(mask_bool)
    y1, y2 = ys.min(), ys.max()
    x1, x2 = xs.min(), xs.max()
    return x1, y1, x2, y2


def binary_perimeter(mask_bool):
    eroded = ndi.binary_erosion(mask_bool)
    boundary = mask_bool ^ eroded
    return int(boundary.sum())


def compactness(area, perimeter):
    if perimeter <= 0:
        return 0.0
    return float(4.0 * math.pi * area / (perimeter * perimeter))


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


# =========================================================
# Matrix convert utils
# =========================================================
def matrix_to_second_named_dict(matrix, class_ids):
    out = {}
    for src in class_ids:
        src_name = second_name(src)
        out[src_name] = {}

        row_sum = matrix[src, class_ids].sum()

        for dst in class_ids:
            dst_name = second_name(dst)
            out[src_name][dst_name] = int(matrix[src, dst])

        out[src_name]["row_sum"] = int(row_sum)

    return out


def matrix_to_earthvl_named_dict(matrix, class_ids):
    """
    把 SECOND 统计矩阵转换成 EarthVL 命名空间。
    例如：
        ground -> background
        low_vegetation -> agriculture
        tree -> forest
        sports_field -> playground
    """
    out = {}

    for src in class_ids:
        src_name = earthvl_name(src)
        out[src_name] = {}

        row_sum = matrix[src, class_ids].sum()

        for dst in class_ids:
            dst_name = earthvl_name(dst)
            out[src_name][dst_name] = int(matrix[src, dst])

        out[src_name]["row_sum"] = int(row_sum)

    return out


def matrix_to_earthvl_prob_dict(matrix, class_ids, eps=1e-12):
    out = {}

    for src in class_ids:
        src_name = earthvl_name(src)
        out[src_name] = {}

        row = matrix[src, class_ids].astype(np.float64)
        row_sum = row.sum()

        if row_sum < eps:
            probs = np.zeros_like(row)
        else:
            probs = row / row_sum

        for j, dst in enumerate(class_ids):
            dst_name = earthvl_name(dst)
            out[src_name][dst_name] = float(probs[j])

    return out


# =========================================================
# Main statistics
# =========================================================
def compute_transition_prior_for_earthvl(
    t1_dir,
    t2_dir,
    output_dir,
    min_component_area=9,
    include_water=False,
    purity_threshold=0.5,
):
    os.makedirs(output_dir, exist_ok=True)

    t1_map = build_name_to_path(t1_dir)
    t2_map = build_name_to_path(t2_dir)

    common_names = sorted(set(t1_map.keys()) & set(t2_map.keys()))

    if len(common_names) == 0:
        raise RuntimeError("No matched filenames found between the two folders.")

    print(f"[Info] matched pairs: {len(common_names)}")

    num_classes = 6
    pixel_transition_matrix = np.zeros((num_classes, num_classes), dtype=np.int64)

    component_records = []

    transition_area_stats = defaultdict(list)
    transition_area_ratio_stats = defaultdict(list)
    transition_aspect_ratio_stats = defaultdict(list)
    transition_compactness_stats = defaultdict(list)

    per_pair_summary = []

    for name in common_names:
        t1_path = t1_map[name]
        t2_path = t2_map[name]

        mask1_rgb = load_rgb_mask(t1_path)
        mask2_rgb = load_rgb_mask(t2_path)

        if mask1_rgb.shape != mask2_rgb.shape:
            print(f"[Warn] skip shape mismatch: {name}")
            continue

        id1 = second_rgb_to_id(mask1_rgb)
        id2 = second_rgb_to_id(mask2_rgb)

        # 只统计双方都有 SECOND 有效标签的区域
        valid = (id1 != 255) & (id2 != 255)

        # 属性迁移：类别发生变化
        attr_change = valid & (id1 != id2)

        # -------------------------------------------------
        # pixel-level transition
        # -------------------------------------------------
        src_vals = id1[attr_change]
        dst_vals = id2[attr_change]

        for s, d in zip(src_vals.tolist(), dst_vals.tolist()):
            if s < num_classes and d < num_classes:
                pixel_transition_matrix[s, d] += 1

        # -------------------------------------------------
        # component-level transition
        # -------------------------------------------------
        labeled, num = ndi.label(attr_change)
        pair_component_count = 0

        for comp_id in range(1, num + 1):
            comp_mask = labeled == comp_id
            area = int(comp_mask.sum())

            if area < min_component_area:
                continue

            src_comp = id1[comp_mask]
            dst_comp = id2[comp_mask]

            src_counter = Counter(src_comp.tolist())
            dst_counter = Counter(dst_comp.tolist())

            src_major, src_major_count = src_counter.most_common(1)[0]
            dst_major, dst_major_count = dst_counter.most_common(1)[0]

            src_purity = src_major_count / max(1, len(src_comp))
            dst_purity = dst_major_count / max(1, len(dst_comp))

            if src_purity < purity_threshold or dst_purity < purity_threshold:
                continue

            if src_major == dst_major:
                continue

            x1, y1, x2, y2 = bbox_from_mask(comp_mask)
            bw = x2 - x1 + 1
            bh = y2 - y1 + 1

            perimeter = binary_perimeter(comp_mask)
            comp = compactness(area, perimeter)

            src_second = second_name(src_major)
            dst_second = second_name(dst_major)

            src_earthvl = earthvl_name(src_major)
            dst_earthvl = earthvl_name(dst_major)

            record = {
                "file_name": name,
                "t1_path": t1_path,
                "t2_path": t2_path,

                "area": area,
                "image_area_ratio": float(area / float(comp_mask.shape[0] * comp_mask.shape[1])),

                "bbox_xyxy": [int(x1), int(y1), int(x2), int(y2)],
                "bbox_width": int(bw),
                "bbox_height": int(bh),
                "aspect_ratio": float(bw / max(1, bh)),

                "perimeter": perimeter,
                "compactness": float(comp),

                "src_major_second_id": int(src_major),
                "src_major_second_name": src_second,
                "dst_major_second_id": int(dst_major),
                "dst_major_second_name": dst_second,

                "src_major_earthvl_name": src_earthvl,
                "dst_major_earthvl_name": dst_earthvl,

                "transition_second": f"{src_second}->{dst_second}",
                "transition_earthvl": f"{src_earthvl}->{dst_earthvl}",

                "src_purity": float(src_purity),
                "dst_purity": float(dst_purity),

                "src_hist_second": {
                    second_name(int(k)): int(v)
                    for k, v in src_counter.items()
                    if int(k) in SECOND_CLASS_INFO
                },
                "dst_hist_second": {
                    second_name(int(k)): int(v)
                    for k, v in dst_counter.items()
                    if int(k) in SECOND_CLASS_INFO
                },

                "src_hist_earthvl": {
                    earthvl_name(int(k)): int(v)
                    for k, v in src_counter.items()
                    if int(k) in SECOND_CLASS_INFO
                },
                "dst_hist_earthvl": {
                    earthvl_name(int(k)): int(v)
                    for k, v in dst_counter.items()
                    if int(k) in SECOND_CLASS_INFO
                },
            }

            component_records.append(record)
            pair_component_count += 1

            key = record["transition_earthvl"]
            transition_area_stats[key].append(area)
            transition_area_ratio_stats[key].append(record["image_area_ratio"])
            transition_aspect_ratio_stats[key].append(record["aspect_ratio"])
            transition_compactness_stats[key].append(record["compactness"])

        per_pair_summary.append({
            "file_name": name,
            "valid_overlap_pixels": int(valid.sum()),
            "attribute_change_pixels": int(attr_change.sum()),
            "num_attr_change_components": int(pair_component_count),
        })

    # =====================================================
    # Build outputs
    # =====================================================
    focus_ids = [0, 1, 2, 3, 4, 5] if include_water else [1, 2, 3, 4, 5]

    pixel_count_second = matrix_to_second_named_dict(pixel_transition_matrix, focus_ids)
    pixel_count_earthvl = matrix_to_earthvl_named_dict(pixel_transition_matrix, focus_ids)
    pixel_prob_earthvl = matrix_to_earthvl_prob_dict(pixel_transition_matrix, focus_ids)

    component_transition_counter = Counter()

    for rec in component_records:
        src_name = rec["src_major_earthvl_name"]
        dst_name = rec["dst_major_earthvl_name"]

        if not include_water:
            if src_name == "water" or dst_name == "water":
                continue

        if src_name != dst_name:
            key = f"{src_name}->{dst_name}"
            component_transition_counter[key] += 1

    total_component_transitions = sum(component_transition_counter.values())

    if total_component_transitions > 0:
        component_transition_prob = {
            k: float(v / total_component_transitions)
            for k, v in component_transition_counter.items()
        }
    else:
        component_transition_prob = {}

    class_space = (
        EARTHVL_FOCUS_WITH_WATER_CLASS_NAMES
        if include_water
        else EARTHVL_FOCUS_CLASS_NAMES
    )

    transition_prior = {
        "meta": {
            "source_dataset": "SECOND",
            "target_dataset": "EarthVL",
            "num_pairs": len(common_names),
            "min_component_area": int(min_component_area),
            "purity_threshold": float(purity_threshold),
            "include_water": bool(include_water),
            "target_class_space": class_space,
            "second_to_earthvl_mapping": {
                SECOND_CLASS_INFO[i]["second_name"]: SECOND_CLASS_INFO[i]["earthvl_name"]
                for i in SECOND_VALID_CLASS_IDS
            },
            "note": (
                "This prior is computed from SECOND paired masks but converted to EarthVL class names. "
                "SECOND ground is treated as EarthVL background. "
                "SECOND low_vegetation is treated as EarthVL agriculture. "
                "SECOND tree is treated as EarthVL forest. "
                "SECOND sports_field is treated as EarthVL playground. "
                "Ignore pixels are excluded."
            ),
        },

        # 保留 SECOND 原始命名，方便你检查
        "pixel_level_transition_count_second_names": pixel_count_second,

        # 后续用于 EarthVL mask edit 的主要先验
        "pixel_level_transition_count_earthvl_names": pixel_count_earthvl,
        "pixel_level_transition_prob_row_normalized_earthvl_names": pixel_prob_earthvl,

        "component_level_transition_count_earthvl_names": dict(component_transition_counter),
        "component_level_transition_prob_global_earthvl_names": component_transition_prob,

        "component_level_transition_stats_earthvl_names": {},
    }

    for key in sorted(set(
        list(transition_area_stats.keys())
        + list(transition_area_ratio_stats.keys())
        + list(transition_aspect_ratio_stats.keys())
        + list(transition_compactness_stats.keys())
    )):
        if not include_water:
            src_name, dst_name = key.split("->")
            if src_name == "water" or dst_name == "water":
                continue

        transition_prior["component_level_transition_stats_earthvl_names"][key] = {
            "area": summarize_numeric(transition_area_stats[key]),
            "image_area_ratio": summarize_numeric(transition_area_ratio_stats[key]),
            "aspect_ratio": summarize_numeric(transition_aspect_ratio_stats[key]),
            "compactness": summarize_numeric(transition_compactness_stats[key]),
        }

    # =====================================================
    # Save outputs
    # =====================================================
    prior_path = os.path.join(output_dir, "second_to_earthvl_attribute_transition_prior.json")
    comp_path = os.path.join(output_dir, "second_to_earthvl_attribute_transition_components.jsonl")
    pair_path = os.path.join(output_dir, "pair_summary.jsonl")

    with open(prior_path, "w", encoding="utf-8") as f:
        json.dump(transition_prior, f, ensure_ascii=False, indent=2)

    with open(comp_path, "w", encoding="utf-8") as f:
        for rec in component_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    with open(pair_path, "w", encoding="utf-8") as f:
        for rec in per_pair_summary:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"[Done] Saved EarthVL-style prior to: {prior_path}")
    print(f"[Done] Saved component records to: {comp_path}")
    print(f"[Done] Saved pair summary to: {pair_path}")

    print("\n[Summary] Component-level transition count:")
    for k, v in sorted(component_transition_counter.items(), key=lambda x: x[1], reverse=True):
        print(f"  {k}: {v}")


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--t1_dir",
        type=str,
        required=True,
        help="Folder of T1 SECOND masks."
    )

    parser.add_argument(
        "--t2_dir",
        type=str,
        required=True,
        help="Folder of T2 SECOND masks."
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Output directory."
    )

    parser.add_argument(
        "--min_component_area",
        type=int,
        default=9,
        help="Minimum connected change area."
    )

    parser.add_argument(
        "--purity_threshold",
        type=float,
        default=0.5,
        help="Minimum source/destination purity for one transition component."
    )

    parser.add_argument(
        "--include_water",
        action="store_true",
        help="If set, include water in the final EarthVL-style prior."
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    compute_transition_prior_for_earthvl(
        t1_dir=args.t1_dir,
        t2_dir=args.t2_dir,
        output_dir=args.output_dir,
        min_component_area=args.min_component_area,
        include_water=args.include_water,
        purity_threshold=args.purity_threshold,
    )
