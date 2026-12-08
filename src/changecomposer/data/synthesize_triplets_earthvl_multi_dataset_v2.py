import os
import json
import math
import random
import argparse
from pathlib import Path
from collections import defaultdict, Counter

import numpy as np
from PIL import Image
from scipy import ndimage as ndi


# =========================================================
# EarthVL palette and class info
# =========================================================
CLASS_INFO = {
    0: {"name": "no_data", "color": (0, 0, 0)},
    1: {"name": "background", "color": (255, 255, 255)},
    2: {"name": "building", "color": (255, 0, 0)},
    3: {"name": "road", "color": (255, 255, 0)},
    4: {"name": "water", "color": (0, 0, 255)},
    5: {"name": "barren", "color": (204, 179, 224)},
    6: {"name": "forest", "color": (0, 255, 0)},
    7: {"name": "agriculture", "color": (255, 192, 128)},
    8: {"name": "playground", "color": (153, 0, 153)},
}

CLASS_NAME_TO_ID = {v["name"]: k for k, v in CLASS_INFO.items()}

NO_DATA_ID = CLASS_NAME_TO_ID["no_data"]
BACKGROUND_ID = CLASS_NAME_TO_ID["background"]

VALID_CLASS_IDS = [1, 2, 3, 4, 5, 6, 7, 8]
EDITABLE_CLASS_IDS = [2, 3, 4, 5, 6, 7, 8]
NON_OBJECT_CLASS_NAMES = {"no_data", "background"}

CHANGE_TYPES = [
    "attribute_change",
    "add",
    "delete",
    "expand",
    "reduce",
]

DEFAULT_OP_WEIGHTS = {
    "attribute_change": 0.40,
    "add": 0.20,
    "delete": 0.20,
    "expand": 0.10,
    "reduce": 0.10,
}

# EarthVL attribute-change semantic whitelist
ATTRIBUTE_ALLOWED_DST = {
    "background": {"building", "road", "water", "barren", "forest", "agriculture", "playground"},
    "building": {"background", "barren", "agriculture", "forest"},
    "road": {"background", "water", "barren"},
    "water": {"background", "barren", "agriculture","forest"},
    "barren": {"background", "building", "road", "water", "agriculture", "forest", "playground"},
    "forest": {"background", "agriculture", "barren", "building","water"},
    "agriculture": {"background", "forest", "barren", "building", "playground","water"},
    "playground": {"background", "barren", "building", "agriculture","forest"},
}

MAX_CHANGED_AREA_RATIO = 0.8

MAX_ATTRIBUTE_COMPONENT_AREA_RATIO = 0.45
MAX_ATTRIBUTE_TOUCH_BORDER_RATIO = 0.85

MIN_EDIT_COMPONENT_AREA = 350
MIN_ATTRIBUTE_COMPONENT_AREA = 350
MIN_ADD_DONOR_AREA = 350
MIN_EDIT_IMAGE_AREA_RATIO = 0.001
MIN_EDIT_MIN_DIM = 5
MIN_ROAD_EDIT_MIN_DIM = 4
MIN_EDIT_FILL_RATIO = 0.10
MAX_NON_ROAD_EDIT_ELONGATION = 5.0
MAX_NON_ROAD_ATTRIBUTE_ELONGATION = 4.5
NO_EXPAND_REDUCE_CLASS_NAMES = {"no_data", "background", "road"}
NO_ADD_OR_GEOMETRY_HOST_CLASS_NAMES = {"no_data", "road"}

ATTRIBUTE_AREA_SAMPLE_POWER = 1.35
ADD_SCALE_RANGE = (0.95, 1.85)
SMALL_ADD_DONOR_AREA = 320
SMALL_ADD_SCALE_RANGE = (1.25, 2.60)
BUILDING_CLUSTER_PROB = 0.35
BUILDING_CLUSTER_COUNT_RANGE = (2, 4)
BUILDING_CLUSTER_DILATION_RANGE = (18, 54)


# =========================================================
# Basic IO
# =========================================================
def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def configure_generation_policy(
    max_attribute_component_area_ratio=None,
    min_attribute_component_area=None,
    attribute_area_sample_power=None,
    add_scale_min=None,
    add_scale_max=None,
    small_add_scale_min=None,
    small_add_scale_max=None,
    building_cluster_prob=None,
    building_cluster_min_count=None,
    building_cluster_max_count=None,
):
    global MAX_ATTRIBUTE_COMPONENT_AREA_RATIO
    global MIN_ATTRIBUTE_COMPONENT_AREA
    global ATTRIBUTE_AREA_SAMPLE_POWER
    global ADD_SCALE_RANGE
    global SMALL_ADD_SCALE_RANGE
    global BUILDING_CLUSTER_PROB
    global BUILDING_CLUSTER_COUNT_RANGE

    if max_attribute_component_area_ratio is not None:
        MAX_ATTRIBUTE_COMPONENT_AREA_RATIO = float(max_attribute_component_area_ratio)
    if min_attribute_component_area is not None:
        MIN_ATTRIBUTE_COMPONENT_AREA = int(min_attribute_component_area)
    if attribute_area_sample_power is not None:
        ATTRIBUTE_AREA_SAMPLE_POWER = float(attribute_area_sample_power)

    if add_scale_min is not None or add_scale_max is not None:
        lo, hi = ADD_SCALE_RANGE
        lo = float(add_scale_min) if add_scale_min is not None else lo
        hi = float(add_scale_max) if add_scale_max is not None else hi
        if hi < lo:
            raise ValueError("add scale max must be >= min")
        ADD_SCALE_RANGE = (lo, hi)

    if small_add_scale_min is not None or small_add_scale_max is not None:
        lo, hi = SMALL_ADD_SCALE_RANGE
        lo = float(small_add_scale_min) if small_add_scale_min is not None else lo
        hi = float(small_add_scale_max) if small_add_scale_max is not None else hi
        if hi < lo:
            raise ValueError("small add scale max must be >= min")
        SMALL_ADD_SCALE_RANGE = (lo, hi)

    if building_cluster_prob is not None:
        BUILDING_CLUSTER_PROB = float(building_cluster_prob)
    if building_cluster_min_count is not None or building_cluster_max_count is not None:
        lo, hi = BUILDING_CLUSTER_COUNT_RANGE
        lo = int(building_cluster_min_count) if building_cluster_min_count is not None else lo
        hi = int(building_cluster_max_count) if building_cluster_max_count is not None else hi
        if lo < 1 or hi < lo:
            raise ValueError("building cluster count range is invalid")
        BUILDING_CLUSTER_COUNT_RANGE = (lo, hi)


def list_image_files(folder):
    if folder is None:
        return []
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    paths = []
    for p in Path(folder).rglob("*"):
        if p.suffix.lower() in exts:
            paths.append(str(p))
    return sorted(paths)


def collect_input_masks(loveda_mask_dir=None, earthvl_mask_dir=None):
    items = []

    for p in list_image_files(loveda_mask_dir):
        items.append({
            "path": p,
            "source_dataset": "LoveDA_remapped_to_EarthVL",
        })

    for p in list_image_files(earthvl_mask_dir):
        items.append({
            "path": p,
            "source_dataset": "EarthVL",
        })

    return items


def make_unique_sample_id(base_name, variant_idx, used_ids):
    """
    Build output sample id without dataset-source prefix.

    Default format:
        {base_name}_v00.png

    If LoveDA and EarthVL contain files with the same base name, append a small
    duplicate suffix to avoid overwriting while still not adding dataset source.
    """
    raw_id = f"{base_name}_v{variant_idx:02d}"
    if raw_id not in used_ids:
        used_ids.add(raw_id)
        return raw_id

    dup_idx = 1
    while True:
        new_id = f"{base_name}_v{variant_idx:02d}_dup{dup_idx:02d}"
        if new_id not in used_ids:
            used_ids.add(new_id)
            return new_id
        dup_idx += 1


def load_rgb(path):
    return np.array(Image.open(path).convert("RGB"))


def save_rgb(arr, path):
    Image.fromarray(arr.astype(np.uint8), mode="RGB").save(path)


def rgb_to_int(rgb):
    return (int(rgb[0]) << 16) + (int(rgb[1]) << 8) + int(rgb[2])


COLOR_INT_TO_CLASS_ID = {
    rgb_to_int(v["color"]): k for k, v in CLASS_INFO.items()
}


def mask_rgb_to_id(mask_rgb):
    color_int = (
        (mask_rgb[..., 0].astype(np.int32) << 16)
        + (mask_rgb[..., 1].astype(np.int32) << 8)
        + mask_rgb[..., 2].astype(np.int32)
    )

    id_mask = np.full(mask_rgb.shape[:2], NO_DATA_ID, dtype=np.uint8)

    for c_int, class_id in COLOR_INT_TO_CLASS_ID.items():
        id_mask[color_int == c_int] = class_id

    return id_mask


def mask_id_to_rgb(id_mask):
    h, w = id_mask.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)

    for class_id, info in CLASS_INFO.items():
        out[id_mask == class_id] = np.array(info["color"], dtype=np.uint8)

    return out


def build_change_rgb(before_id, after_id, outline_background_change=True):
    """
    Build RGB change map without changing the original EarthVL palette.

    Rules:
        unchanged pixels -> background color, i.e., white (255, 255, 255)
        changed pixels   -> after-class color from CLASS_INFO

    Problem:
        EarthVL background itself is white. Therefore, if a region changes into
        background, its fill color is also white and becomes visually invisible
        against unchanged pixels.

    Solution used here:
        Keep the changed background fill color as the original EarthVL background
        color, but draw a thin black outline around changed-to-background regions.
        This does NOT modify the background class color definition. It only adds
        a visualization contour in the change map.
    """
    change = np.full_like(after_id, BACKGROUND_ID)
    diff = before_id != after_id
    change[diff] = after_id[diff]
    change_rgb = mask_id_to_rgb(change)

    if outline_background_change:
        bg_changed = diff & (after_id == BACKGROUND_ID)
        if bg_changed.any():
            structure = ndi.generate_binary_structure(2, 1)
            eroded = ndi.binary_erosion(bg_changed, structure=structure, iterations=1)
            boundary = bg_changed & (~eroded)
            # black outline only for visualization; background fill remains white
            change_rgb[boundary] = np.array((0, 0, 0), dtype=np.uint8)

    return change_rgb


# =========================================================
# Geometry helpers
# =========================================================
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
    return x1, y1, x2, y2


def dilated_ring(mask_bool, radius):
    if radius <= 0:
        return np.zeros_like(mask_bool, dtype=bool)

    structure = ndi.generate_binary_structure(2, 1)
    dilated = ndi.binary_dilation(mask_bool, structure=structure, iterations=radius)
    ring = np.logical_and(dilated, ~mask_bool)
    return ring


def dilate_mask(mask_bool, iterations=1):
    structure = ndi.generate_binary_structure(2, 1)
    return ndi.binary_dilation(mask_bool, structure=structure, iterations=iterations)


def centroid_to_location(cx, cy, w, h):
    x_tag = "left" if cx < w / 3 else ("center" if cx < 2 * w / 3 else "right")
    y_tag = "upper" if cy < h / 3 else ("central" if cy < 2 * h / 3 else "lower")

    if x_tag == "center" and y_tag == "central":
        return "center"
    if x_tag == "center":
        return y_tag
    if y_tag == "central":
        return x_tag
    return f"{y_tag}-{x_tag}"


def area_to_size_word(area_ratio):
    if area_ratio < 0.01:
        return "small"
    elif area_ratio < 0.05:
        return "medium"
    return "large"


def pretty_class_name(name):
    return name.replace("_", " ")


def get_changed_mask(before_id, after_id):
    return before_id != after_id


def get_area(id_mask, class_id):
    return int((id_mask == class_id).sum())


def get_changed_centroid_and_location(changed_mask):
    ys, xs = np.where(changed_mask)

    if len(ys) == 0:
        return None, None, "unknown"

    cy = float(ys.mean())
    cx = float(xs.mean())
    h, w = changed_mask.shape
    location = centroid_to_location(cx, cy, w, h)
    return cx, cy, location


def component_shape_features(comp):
    bbox_w = max(1, int(comp["bbox_width"]))
    bbox_h = max(1, int(comp["bbox_height"]))
    area = max(1, int(comp["area"]))

    bbox_area = bbox_w * bbox_h
    aspect = float(bbox_w / max(1, bbox_h))
    elongation = float(max(aspect, 1.0 / max(aspect, 1e-6)))
    fill_ratio = float(area / max(1, bbox_area))

    return {
        "bbox_width": bbox_w,
        "bbox_height": bbox_h,
        "min_dim": min(bbox_w, bbox_h),
        "max_dim": max(bbox_w, bbox_h),
        "elongation": elongation,
        "fill_ratio": fill_ratio,
    }


def binary_mask_shape_features(mask_bool):
    area = int(mask_bool.sum())
    if area <= 0:
        return {
            "area": 0,
            "bbox_width": 0,
            "bbox_height": 0,
            "min_dim": 0,
            "max_dim": 0,
            "elongation": float("inf"),
            "fill_ratio": 0.0,
        }

    x1, y1, x2, y2 = bbox_from_mask(mask_bool)
    bbox_w = int(x2 - x1 + 1)
    bbox_h = int(y2 - y1 + 1)
    bbox_area = max(1, bbox_w * bbox_h)
    aspect = float(bbox_w / max(1, bbox_h))
    elongation = float(max(aspect, 1.0 / max(aspect, 1e-6)))

    return {
        "area": area,
        "bbox_width": bbox_w,
        "bbox_height": bbox_h,
        "min_dim": min(bbox_w, bbox_h),
        "max_dim": max(bbox_w, bbox_h),
        "elongation": elongation,
        "fill_ratio": float(area / bbox_area),
    }


def is_good_component_for_region_edit(
    comp,
    min_area=MIN_EDIT_COMPONENT_AREA,
    max_elongation=MAX_NON_ROAD_EDIT_ELONGATION,
    allow_road=False,
):
    class_name = comp["class_name"]
    feat = component_shape_features(comp)

    if comp["area"] < min_area:
        return False
    if comp["image_area_ratio"] < MIN_EDIT_IMAGE_AREA_RATIO:
        return False
    if feat["fill_ratio"] < MIN_EDIT_FILL_RATIO:
        return False

    if class_name == "road":
        if not allow_road:
            return False
        return feat["min_dim"] >= MIN_ROAD_EDIT_MIN_DIM

    if feat["min_dim"] < MIN_EDIT_MIN_DIM:
        return False
    if feat["elongation"] > max_elongation:
        return False

    return True


def is_good_add_donor_mask(mask_bool, class_name):
    feat = binary_mask_shape_features(mask_bool)

    if feat["area"] < MIN_ADD_DONOR_AREA:
        return False
    if feat["fill_ratio"] < MIN_EDIT_FILL_RATIO:
        return False

    class_name = normalize_class_name(class_name)
    if class_name == "road":
        return feat["min_dim"] >= MIN_ROAD_EDIT_MIN_DIM and feat["elongation"] >= 1.5

    if feat["min_dim"] < MIN_EDIT_MIN_DIM:
        return False
    if feat["elongation"] > MAX_NON_ROAD_EDIT_ELONGATION:
        return False

    return True


# =========================================================
# Local mask editing helpers for expand / reduce
# =========================================================
def keep_largest_component(mask_bool):
    labeled, num = ndi.label(mask_bool)
    if num <= 1:
        return mask_bool

    areas = ndi.sum(mask_bool, labeled, index=np.arange(1, num + 1))
    largest = int(np.argmax(areas)) + 1
    return labeled == largest


def mask_touches(mask_bool, touch_mask):
    if mask_bool.sum() == 0:
        return False

    structure = ndi.generate_binary_structure(2, 1)
    return bool((ndi.binary_dilation(mask_bool, structure=structure) & touch_mask).any())


def keep_components_touching(mask_bool, touch_mask):
    labeled, num = ndi.label(mask_bool)
    if num == 0:
        return mask_bool

    out = np.zeros_like(mask_bool, dtype=bool)
    structure = ndi.generate_binary_structure(2, 1)

    for i in range(1, num + 1):
        comp = labeled == i
        if (ndi.binary_dilation(comp, structure=structure) & touch_mask).any():
            out |= comp

    return out


def component_orientation_angle(mask_bool):
    ys, xs = np.where(mask_bool)
    if len(ys) < 2:
        return 0.0

    coords = np.stack([xs.astype(np.float64), ys.astype(np.float64)], axis=1)
    coords -= coords.mean(axis=0, keepdims=True)
    cov = np.cov(coords, rowvar=False)
    vals, vecs = np.linalg.eigh(cov)
    main_vec = vecs[:, int(np.argmax(vals))]
    return math.atan2(float(main_vec[1]), float(main_vec[0]))


def boundary_side_from_point(comp, y, x):
    x1, y1, x2, y2 = comp["bbox_xyxy"]

    if y < y1:
        return "top"
    if y > y2:
        return "bottom"
    if x < x1:
        return "left"
    if x > x2:
        return "right"

    distances = {
        "top": abs(y - y1),
        "bottom": abs(y - y2),
        "left": abs(x - x1),
        "right": abs(x - x2),
    }
    return min(distances.items(), key=lambda kv: kv[1])[0]


def clip_box(y1, x1, y2, x2, h, w):
    return (
        max(0, int(round(y1))),
        max(0, int(round(x1))),
        min(h, int(round(y2))),
        min(w, int(round(x2))),
    )


def rectangle_mask(shape, y1, x1, y2, x2):
    h, w = shape
    y1, x1, y2, x2 = clip_box(y1, x1, y2, x2, h, w)
    mask = np.zeros(shape, dtype=bool)

    if y2 <= y1 or x2 <= x1:
        return mask

    mask[y1:y2, x1:x2] = True
    return mask


def oriented_rectangle_mask(shape, cy, cx, height, width, angle_rad):
    h, w = shape
    yy, xx = np.ogrid[:h, :w]
    dy = yy - cy
    dx = xx - cx
    cos_a = math.cos(angle_rad)
    sin_a = math.sin(angle_rad)
    xr = dx * cos_a + dy * sin_a
    yr = -dx * sin_a + dy * cos_a
    return (np.abs(xr) <= width / 2.0) & (np.abs(yr) <= height / 2.0)


def ellipse_mask(shape, cy, cx, ry, rx, angle_rad=0.0):
    h, w = shape
    yy, xx = np.ogrid[:h, :w]
    dy = yy - cy
    dx = xx - cx
    cos_a = math.cos(angle_rad)
    sin_a = math.sin(angle_rad)
    xr = dx * cos_a + dy * sin_a
    yr = -dx * sin_a + dy * cos_a
    return ((xr / max(1.0, rx)) ** 2 + (yr / max(1.0, ry)) ** 2) <= 1.0


def smooth_blob_mask(shape, cy, cx, target_area, direction_y=0.0, direction_x=0.0):
    """
    Make one cohesive rounded patch instead of many random frontier pixels.
    Natural classes get one main ellipse plus optional overlapping lobes.
    """
    base_r = max(4.0, math.sqrt(max(1, target_area) / math.pi))
    ry = base_r * random.uniform(0.75, 1.35)
    rx = base_r * random.uniform(0.75, 1.35)
    angle = random.uniform(0.0, math.pi)

    mask = ellipse_mask(shape, cy, cx, ry, rx, angle)

    for _ in range(random.randint(0, 2)):
        offset = base_r * random.uniform(0.25, 0.75)
        jitter = random.uniform(-math.pi / 3.0, math.pi / 3.0)
        base_angle = math.atan2(direction_y, direction_x) if (direction_y or direction_x) else angle
        lobe_angle = base_angle + jitter
        ly = cy + math.sin(lobe_angle) * offset
        lx = cx + math.cos(lobe_angle) * offset
        mask |= ellipse_mask(
            shape,
            ly,
            lx,
            ry * random.uniform(0.45, 0.75),
            rx * random.uniform(0.45, 0.75),
            angle + random.uniform(-0.6, 0.6),
        )

    structure = ndi.generate_binary_structure(2, 1)
    mask = ndi.binary_closing(mask, structure=structure, iterations=1)
    mask = ndi.binary_fill_holes(mask)
    return keep_largest_component(mask)


def regular_patch_for_expand(shape, comp, anchor_y, anchor_x, target_gain):
    """
    Structured local expansion for man-made classes.
    Buildings prefer blocky protrusions; roads prefer elongated strip additions.
    """
    class_name = comp["class_name"]
    side = boundary_side_from_point(comp, anchor_y, anchor_x)
    x1, y1, x2, y2 = comp["bbox_xyxy"]
    bbox_w = max(1, comp["bbox_width"])
    bbox_h = max(1, comp["bbox_height"])

    if class_name == "building":
        if side in {"top", "bottom"}:
            width = int(np.clip(random.uniform(0.35, 0.85) * bbox_w, 5, max(6, bbox_w + 8)))
            depth = int(np.clip(target_gain / max(1, width), 4, max(6, bbox_h * 0.75)))
            cx = int(np.clip(anchor_x + random.randint(-max(1, width // 5), max(1, width // 5)), x1, x2))
            if side == "top":
                mask = rectangle_mask(shape, y1 - depth, cx - width // 2, y1 + 2, cx + width // 2)
            else:
                mask = rectangle_mask(shape, y2 - 1, cx - width // 2, y2 + depth + 1, cx + width // 2)
        else:
            height = int(np.clip(random.uniform(0.35, 0.85) * bbox_h, 5, max(6, bbox_h + 8)))
            depth = int(np.clip(target_gain / max(1, height), 4, max(6, bbox_w * 0.75)))
            cy = int(np.clip(anchor_y + random.randint(-max(1, height // 5), max(1, height // 5)), y1, y2))
            if side == "left":
                mask = rectangle_mask(shape, cy - height // 2, x1 - depth, cy + height // 2, x1 + 2)
            else:
                mask = rectangle_mask(shape, cy - height // 2, x2 - 1, cy + height // 2, x2 + depth + 1)

        if random.random() < 0.25 and mask.sum() > 0:
            ys, xs = np.where(mask)
            cy = int(ys.mean())
            cx = int(xs.mean())
            side_len = max(4, int(math.sqrt(max(1, target_gain)) * random.uniform(0.35, 0.65)))
            mask |= rectangle_mask(shape, cy - side_len, cx - side_len, cy + side_len, cx + side_len)
        return mask

    if class_name == "road":
        angle = component_orientation_angle(comp["mask"])
        long_dim = max(bbox_w, bbox_h)
        short_dim = min(bbox_w, bbox_h)
        length = int(np.clip(random.uniform(0.20, 0.55) * long_dim, 8, max(10, long_dim)))
        depth = int(np.clip(target_gain / max(1, length), 3, max(5, short_dim * 1.5)))
        tangent_x = math.cos(angle)
        tangent_y = math.sin(angle)
        normal_x = -tangent_y
        normal_y = tangent_x
        out_y = anchor_y - float(comp["centroid_xy"][1])
        out_x = anchor_x - float(comp["centroid_xy"][0])

        if out_x * normal_x + out_y * normal_y < 0:
            normal_x *= -1
            normal_y *= -1

        cy = anchor_y + normal_y * depth * 0.55
        cx = anchor_x + normal_x * depth * 0.55
        return oriented_rectangle_mask(shape, cy, cx, depth + 3, length, angle)

    return None


def regular_patch_for_reduce(shape, comp, anchor_y, anchor_x, target_remove):
    """
    Structured local shrink for man-made classes.
    The patch cuts one coherent bite from the boundary instead of eroding all edges.
    """
    class_name = comp["class_name"]
    side = boundary_side_from_point(comp, anchor_y, anchor_x)
    x1, y1, x2, y2 = comp["bbox_xyxy"]
    bbox_w = max(1, comp["bbox_width"])
    bbox_h = max(1, comp["bbox_height"])

    if class_name == "building":
        if side in {"top", "bottom"}:
            width = int(np.clip(random.uniform(0.30, 0.75) * bbox_w, 5, max(6, bbox_w)))
            depth = int(np.clip(target_remove / max(1, width), 3, max(5, bbox_h * 0.55)))
            cx = int(np.clip(anchor_x, x1, x2))
            if side == "top":
                return rectangle_mask(shape, y1, cx - width // 2, y1 + depth, cx + width // 2)
            return rectangle_mask(shape, y2 - depth + 1, cx - width // 2, y2 + 1, cx + width // 2)

        height = int(np.clip(random.uniform(0.30, 0.75) * bbox_h, 5, max(6, bbox_h)))
        depth = int(np.clip(target_remove / max(1, height), 3, max(5, bbox_w * 0.55)))
        cy = int(np.clip(anchor_y, y1, y2))
        if side == "left":
            return rectangle_mask(shape, cy - height // 2, x1, cy + height // 2, x1 + depth)
        return rectangle_mask(shape, cy - height // 2, x2 - depth + 1, cy + height // 2, x2 + 1)

    if class_name == "road":
        angle = component_orientation_angle(comp["mask"])
        long_dim = max(bbox_w, bbox_h)
        short_dim = min(bbox_w, bbox_h)
        length = int(np.clip(random.uniform(0.15, 0.45) * long_dim, 8, max(10, long_dim)))
        depth = int(np.clip(target_remove / max(1, length), 2, max(4, short_dim * 0.85)))
        tangent_x = math.cos(angle)
        tangent_y = math.sin(angle)
        normal_x = -tangent_y
        normal_y = tangent_x
        in_y = float(comp["centroid_xy"][1]) - anchor_y
        in_x = float(comp["centroid_xy"][0]) - anchor_x

        if in_x * normal_x + in_y * normal_y < 0:
            normal_x *= -1
            normal_y *= -1

        cy = anchor_y + normal_y * depth * 0.45
        cx = anchor_x + normal_x * depth * 0.45
        return oriented_rectangle_mask(shape, cy, cx, depth + 2, length, angle)

    return None


def irregular_expand_region(
    comp_mask,
    host_mask,
    forbid_mask,
    target_gain,
    comp=None,
    max_trials=80,
):
    """
    Local non-uniform expansion.
    Instead of growing noisy pixels around the whole component, sample one
    coherent patch attached to a local boundary segment.
    """
    h, w = comp_mask.shape
    structure = ndi.generate_binary_structure(2, 1)

    boundary = ndi.binary_dilation(comp_mask, structure=structure) & (~comp_mask) & host_mask & (~forbid_mask)
    ys, xs = np.where(boundary)

    if len(ys) == 0:
        return None

    allowed = host_mask & (~forbid_mask)
    touch_mask = ndi.binary_dilation(comp_mask, structure=structure, iterations=1)
    comp_ys, comp_xs = np.where(comp_mask)
    comp_cy = float(comp_ys.mean())
    comp_cx = float(comp_xs.mean())

    best = None
    best_score = -1.0

    for _ in range(max_trials):
        idx = random.randint(0, len(ys) - 1)
        anchor_y, anchor_x = int(ys[idx]), int(xs[idx])

        patch = None
        if comp is not None and comp["class_name"] in {"building", "road"}:
            patch = regular_patch_for_expand((h, w), comp, anchor_y, anchor_x, target_gain)

        if patch is None:
            dy = float(anchor_y - comp_cy)
            dx = float(anchor_x - comp_cx)
            norm = math.sqrt(dx * dx + dy * dy)
            if norm <= 1e-6:
                dy, dx, norm = 1.0, 0.0, 1.0

            dy /= norm
            dx /= norm
            offset = math.sqrt(max(1, target_gain)) * random.uniform(0.35, 0.85)
            cy = anchor_y + dy * offset
            cx = anchor_x + dx * offset
            patch = smooth_blob_mask((h, w), cy, cx, target_gain, dy, dx)

        added = patch & allowed & (~comp_mask)
        added = keep_components_touching(added, touch_mask)
        added = ndi.binary_closing(added, structure=structure, iterations=1) & allowed & (~comp_mask)
        added = keep_components_touching(added, touch_mask)

        area = int(added.sum())
        if area < 32:
            continue
        if area > max(target_gain * 2.2, target_gain + 64):
            continue
        if not mask_touches(added, comp_mask):
            continue

        score = 1.0 - abs(area - target_gain) / max(1.0, float(target_gain))
        if score > best_score:
            best = added
            best_score = score
            if area >= target_gain * 0.65:
                break

    return best


def irregular_reduce_region(
    comp_mask,
    host_side_mask,
    forbid_mask,
    target_remove,
    comp=None,
    max_trials=80,
):
    """
    Local non-uniform shrink.
    Remove one coherent boundary patch while keeping the remaining component
    mostly intact.
    """
    h, w = comp_mask.shape
    structure = ndi.generate_binary_structure(2, 1)

    inner_boundary = comp_mask & ndi.binary_dilation(host_side_mask, structure=structure, iterations=2)
    if inner_boundary.sum() == 0:
        eroded = ndi.binary_erosion(comp_mask, structure=structure, iterations=1)
        inner_boundary = comp_mask & (~eroded)

    inner_boundary = inner_boundary & (~forbid_mask)

    ys, xs = np.where(inner_boundary)
    if len(ys) == 0:
        return None

    comp_ys, comp_xs = np.where(comp_mask)
    comp_cy = float(comp_ys.mean())
    comp_cx = float(comp_xs.mean())
    host_touch = ndi.binary_dilation(host_side_mask, structure=structure, iterations=1)

    best = None
    best_score = -1.0

    for _ in range(max_trials):
        idx = random.randint(0, len(ys) - 1)
        anchor_y, anchor_x = int(ys[idx]), int(xs[idx])

        patch = None
        if comp is not None and comp["class_name"] in {"building", "road"}:
            patch = regular_patch_for_reduce((h, w), comp, anchor_y, anchor_x, target_remove)

        if patch is None:
            dy = float(comp_cy - anchor_y)
            dx = float(comp_cx - anchor_x)
            norm = math.sqrt(dx * dx + dy * dy)
            if norm <= 1e-6:
                dy, dx, norm = 1.0, 0.0, 1.0

            dy /= norm
            dx /= norm
            offset = math.sqrt(max(1, target_remove)) * random.uniform(0.25, 0.70)
            cy = anchor_y + dy * offset
            cx = anchor_x + dx * offset
            patch = smooth_blob_mask((h, w), cy, cx, target_remove, dy, dx)

        removed = patch & comp_mask & (~forbid_mask)
        removed = keep_components_touching(removed, host_touch | (~comp_mask))
        removed = ndi.binary_closing(removed, structure=structure, iterations=1) & comp_mask & (~forbid_mask)
        removed = keep_components_touching(removed, host_touch | (~comp_mask))

        area = int(removed.sum())
        if area < 32:
            continue
        if area > max(target_remove * 2.2, target_remove + 64):
            continue
        if not mask_touches(removed, host_side_mask | (~comp_mask)):
            continue

        remaining = comp_mask & (~removed)
        if remaining.sum() < max(16, comp_mask.sum() * 0.45):
            continue

        largest_remaining = keep_largest_component(remaining)
        if largest_remaining.sum() / max(1, remaining.sum()) < 0.92:
            continue

        score = 1.0 - abs(area - target_remove) / max(1.0, float(target_remove))
        if score > best_score:
            best = removed
            best_score = score
            if area >= target_remove * 0.65:
                break

    return best


# =========================================================
# Config parsing
# =========================================================
def parse_atomic_count_probs(prob_str):
    probs = {}

    for item in prob_str.split(","):
        k, v = item.split(":")
        probs[int(k.strip())] = float(v.strip())

    if not set(probs.keys()).issubset({1, 2, 3, 4}) or len(probs) == 0:
        raise ValueError("atomic_count_probs keys must be chosen from {1,2,3,4}")

    s = sum(probs.values())
    if s <= 0:
        raise ValueError("Sum of atomic_count_probs must be > 0")

    return {k: v / s for k, v in probs.items()}


def sample_atomic_change_count(prob_dict):
    ks = sorted(prob_dict.keys())
    ps = np.array([prob_dict[k] for k in ks], dtype=np.float64)
    ps = ps / ps.sum()
    idx = np.random.choice(len(ks), p=ps)
    return int(ks[idx])


def parse_op_weights(weight_str):
    out = {}

    for item in weight_str.split(","):
        k, v = item.split(":")
        k = k.strip()
        v = float(v.strip())

        if k not in CHANGE_TYPES:
            raise ValueError(f"Unknown op type: {k}")

        out[k] = v

    for t in CHANGE_TYPES:
        if t not in out:
            raise ValueError(f"Missing op weight for {t}")

    s = sum(out.values())
    if s <= 0:
        raise ValueError("Sum of op_weights must be > 0")

    return {k: v / s for k, v in out.items()}


# =========================================================
# Load banks
# =========================================================
def load_component_bank(components_jsonl_path):
    by_class = defaultdict(list)

    with open(components_jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            cname = rec["class_name"]

            # 兼容旧命名
            cname = normalize_class_name(cname)
            rec["class_name"] = cname

            if cname in CLASS_NAME_TO_ID:
                by_class[cname].append(rec)

    return by_class


def load_context_bank(path):
    with open(path, "r", encoding="utf-8") as f:
        bank = json.load(f)

    # 兼容旧字段或旧类名
    if "per_class" in bank:
        new_per_class = {}
        for k, v in bank["per_class"].items():
            nk = normalize_class_name(k)
            new_per_class[nk] = v
        bank["per_class"] = new_per_class

    return bank


def load_transition_prior(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def normalize_class_name(name):
    """
    兼容之前 SECOND 标签空间里的类名。
    """
    mapping = {
        "ground": "background",
        "low_vegetation": "agriculture",
        "tree": "forest",
        "sports_field": "playground",
        "ignore": "background",
    }
    return mapping.get(name, name)


# =========================================================
# Current-mask component extraction
# =========================================================
def extract_components(
    id_mask,
    min_area=48,
    min_visible_area_ratio=0.002,
    max_touch_border_ratio=0.35,
    ring_radius=8,
):
    h, w = id_mask.shape
    image_area = h * w
    comps = []

    for class_id in VALID_CLASS_IDS:
        if class_id == NO_DATA_ID:
            continue

        binary = id_mask == class_id
        labeled, num = ndi.label(binary)

        for comp_id in range(1, num + 1):
            comp_mask = labeled == comp_id
            area = int(comp_mask.sum())

            if area < min_area:
                continue
            if area / image_area < min_visible_area_ratio:
                continue

            x1, y1, x2, y2 = bbox_from_mask(comp_mask)
            ys, xs = np.where(comp_mask)
            cy = float(ys.mean())
            cx = float(xs.mean())

            perimeter = binary_perimeter(comp_mask)
            comp_compactness = compactness(area, perimeter)

            border_pixels = (
                int(comp_mask[0, :].sum()) +
                int(comp_mask[-1, :].sum()) +
                int(comp_mask[:, 0].sum()) +
                int(comp_mask[:, -1].sum())
            )
            touch_border_ratio = border_pixels / max(1, perimeter)

            ring = dilated_ring(comp_mask, radius=ring_radius)
            ring_ids = id_mask[ring]
            ring_ids = ring_ids[
                (ring_ids != NO_DATA_ID)
                & (ring_ids != class_id)
            ]

            host_counter = Counter(ring_ids.tolist())

            dominant_host_id = None
            dominant_host_name = None

            if len(host_counter) > 0:
                dominant_host_id = int(host_counter.most_common(1)[0][0])
                dominant_host_name = CLASS_INFO[dominant_host_id]["name"]

            if touch_border_ratio > max_touch_border_ratio and area < 128:
                continue

            rec = {
                "class_id": int(class_id),
                "class_name": CLASS_INFO[class_id]["name"],
                "mask": comp_mask,
                "area": area,
                "bbox_xyxy": [int(x1), int(y1), int(x2), int(y2)],
                "bbox_width": int(x2 - x1 + 1),
                "bbox_height": int(y2 - y1 + 1),
                "aspect_ratio": float((x2 - x1 + 1) / max(1, y2 - y1 + 1)),
                "centroid_xy": [float(cx), float(cy)],
                "location": centroid_to_location(cx, cy, w, h),
                "image_area_ratio": float(area / float(image_area)),
                "perimeter": perimeter,
                "compactness": float(comp_compactness),
                "dominant_host_id": dominant_host_id,
                "dominant_host_name": dominant_host_name,
                "touch_border": bool(x1 == 0 or y1 == 0 or x2 == w - 1 or y2 == h - 1),
                "touch_border_ratio": float(touch_border_ratio),
            }
            comps.append(rec)

    return comps


# =========================================================
# Priors
# =========================================================
def get_attr_dst_probs(src_class_name, transition_prior, comp=None):
    src_class_name = normalize_class_name(src_class_name)

    out = {}

    # 1. 优先读取你前面生成的 EarthVL 命名 component prior
    possible_component_keys = [
        "component_level_transition_count_earthvl_names",
        "component_level_transition_count",
    ]

    for key_name in possible_component_keys:
        component_counts = transition_prior.get(key_name, {})
        for pair_name, count in component_counts.items():
            if "->" not in pair_name:
                continue

            pair_src, dst_name = pair_name.split("->", 1)
            pair_src = normalize_class_name(pair_src)
            dst_name = normalize_class_name(dst_name)

            if pair_src != src_class_name:
                continue
            if dst_name == src_class_name:
                continue
            if dst_name not in CLASS_NAME_TO_ID:
                continue
            if not is_plausible_attribute_transition(comp, dst_name):
                continue
            if count > 0:
                out[dst_name] = out.get(dst_name, 0.0) + float(count)

        if len(out) > 0:
            return out

    # 2. 回退到 EarthVL 命名 pixel prior
    possible_pixel_keys = [
        "pixel_level_transition_prob_row_normalized_earthvl_names",
        "pixel_level_transition_prob_row_normalized",
    ]

    for key_name in possible_pixel_keys:
        rows = transition_prior.get(key_name, {})
        row = rows.get(src_class_name, {})

        if len(row) == 0:
            continue

        for dst_name, p in row.items():
            dst_name = normalize_class_name(dst_name)

            if dst_name == src_class_name:
                continue
            if dst_name == "row_sum":
                continue
            if dst_name not in CLASS_NAME_TO_ID:
                continue
            if not is_plausible_attribute_transition(comp, dst_name):
                continue
            if p > 0:
                out[dst_name] = float(p)

        if len(out) > 0:
            return out

    # 3. 最后 fallback 到语义白名单
    allowed = ATTRIBUTE_ALLOWED_DST.get(src_class_name, set())
    for dst_name in allowed:
        if dst_name in CLASS_NAME_TO_ID:
            if is_plausible_attribute_transition(comp, dst_name):
                out[dst_name] = 1.0

    return out


def sample_from_prob_dict(prob_dict):
    keys = list(prob_dict.keys())
    vals = np.array([prob_dict[k] for k in keys], dtype=np.float64)

    s = vals.sum()
    if s <= 0:
        return None

    vals = vals / s
    idx = np.random.choice(len(keys), p=vals)
    return keys[idx]


def weighted_random_choice(items, weights):
    if len(items) == 0:
        return None

    vals = np.array(weights, dtype=np.float64)
    vals = np.maximum(vals, 0.0)
    s = vals.sum()

    if s <= 0:
        return random.choice(items)

    vals = vals / s
    idx = np.random.choice(len(items), p=vals)
    return items[int(idx)]


def top_hosts_for_class(class_name, context_bank, k=3):
    class_name = normalize_class_name(class_name)
    info = context_bank.get("per_class", {}).get(class_name, {})
    dist = info.get("dominant_host_distribution", {})

    normalized_dist = {}
    for h, v in dist.items():
        nh = normalize_class_name(h)
        if nh in CLASS_NAME_TO_ID and nh != class_name and nh != "no_data":
            normalized_dist[nh] = normalized_dist.get(nh, 0.0) + float(v)

    items = sorted(normalized_dist.items(), key=lambda x: x[1], reverse=True)
    return [x[0] for x in items[:k]]


def weighted_balanced_order(candidate_types, global_type_counts, op_weights):
    scores = []

    for t in candidate_types:
        score = op_weights[t] / (1.0 + global_type_counts[t])
        scores.append((t, score))

    random.shuffle(scores)
    scores.sort(key=lambda x: x[1], reverse=True)
    return [x[0] for x in scores]


# =========================================================
# Plausibility filters
# =========================================================
def is_plausible_attribute_target_shape(comp, dst_class_name):
    if comp is None:
        return True

    feat = component_shape_features(comp)
    area_ratio = comp["image_area_ratio"]
    compact = comp["compactness"]
    touch = comp["touch_border_ratio"]

    if dst_class_name == "building":
        if comp["class_name"] == "road":
            return False
        return (
            area_ratio <= 0.10
            and touch <= 0.30
            and feat["min_dim"] >= 4
            and feat["elongation"] <= 4.5
            and feat["fill_ratio"] >= 0.12
            and compact >= 0.05
        )

    if dst_class_name == "playground":
        return (
            0.001 <= area_ratio <= 0.15
            and touch <= 0.25
            and feat["min_dim"] >= 8
            and feat["elongation"] <= 5.5
            and feat["fill_ratio"] >= 0.18
        )

    if dst_class_name == "road":
        return (
            area_ratio <= 0.18
            and feat["min_dim"] >= MIN_ROAD_EDIT_MIN_DIM
            and feat["elongation"] >= 1.5
        )

    if dst_class_name == "water":
        return (
            area_ratio <= 0.20
            and feat["min_dim"] >= 4
            and feat["fill_ratio"] >= 0.10
        )

    if dst_class_name in {"forest", "agriculture", "barren"}:
        return area_ratio <= 0.25

    return True


def is_plausible_attribute_transition(comp, dst_class_name):
    if comp is None:
        return True

    src_class_name = comp["class_name"]
    allowed = ATTRIBUTE_ALLOWED_DST.get(src_class_name, set())

    if dst_class_name not in allowed:
        return False

    if not is_good_component_for_region_edit(
        comp,
        min_area=MIN_ATTRIBUTE_COMPONENT_AREA,
        max_elongation=MAX_NON_ROAD_ATTRIBUTE_ELONGATION,
        allow_road=True,
    ):
        return False

    if not is_plausible_attribute_target_shape(comp, dst_class_name):
        return False

    return True


# =========================================================
# Global quality control
# =========================================================
def class_ratios(id_mask):
    total = id_mask.size
    ratios = {}

    for cid in VALID_CLASS_IDS:
        ratios[cid] = float((id_mask == cid).sum() / total)

    return ratios


def accept_global_edit(
    before_id,
    after_id,
    changed_mask,
    min_changed_area_ratio=0.002,
    max_changed_area_ratio=MAX_CHANGED_AREA_RATIO,
    max_single_class_ratio=0.95,
    max_single_class_growth=0.30,
):
    total = before_id.size
    changed_ratio = float(changed_mask.sum() / total)

    if changed_ratio < min_changed_area_ratio:
        return False
    if changed_ratio > max_changed_area_ratio:
        return False

    before_rat = class_ratios(before_id)
    after_rat = class_ratios(after_id)

    for cid in VALID_CLASS_IDS:
        if after_rat[cid] > max_single_class_ratio:
            return False
        if after_rat[cid] - before_rat[cid] > max_single_class_growth:
            return False

    return True


# =========================================================
# Validators
# =========================================================
def validate_attribute_change(
    before_id,
    after_id,
    src_id,
    dst_id,
    min_pixels=24,
    source_component_mask=None,
):
    changed = get_changed_mask(before_id, after_id)
    n = int(changed.sum())

    if n < min_pixels:
        return False, None

    if not np.all(before_id[changed] == src_id):
        return False, None
    if not np.all(after_id[changed] == dst_id):
        return False, None

    if source_component_mask is not None:
        if source_component_mask.shape != changed.shape:
            return False, None
        if not np.array_equal(changed, source_component_mask):
            return False, None

    if get_area(after_id, src_id) >= get_area(before_id, src_id):
        return False, None
    if get_area(after_id, dst_id) <= get_area(before_id, dst_id):
        return False, None

    _, _, location = get_changed_centroid_and_location(changed)

    meta = {
        "type": "attribute_change",
        "src_class": CLASS_INFO[src_id]["name"],
        "dst_class": CLASS_INFO[dst_id]["name"],
        "location": location,
        "changed_pixels": n,
        "area_ratio": float(n / before_id.size),
        "whole_component": bool(source_component_mask is not None),
    }

    return True, (changed, meta)


def validate_add(before_id, after_id, dst_id, host_id, min_pixels=32):
    changed = get_changed_mask(before_id, after_id)
    n = int(changed.sum())

    if n < min_pixels:
        return False, None
    if not np.all(before_id[changed] == host_id):
        return False, None
    if not np.all(after_id[changed] == dst_id):
        return False, None
    if get_area(after_id, dst_id) <= get_area(before_id, dst_id):
        return False, None

    _, _, location = get_changed_centroid_and_location(changed)

    meta = {
        "type": "add",
        "src_class": CLASS_INFO[host_id]["name"],
        "dst_class": CLASS_INFO[dst_id]["name"],
        "location": location,
        "changed_pixels": n,
        "area_ratio": float(n / before_id.size),
    }

    return True, (changed, meta)


def validate_delete(before_id, after_id, src_id, host_id, min_pixels=32):
    changed = get_changed_mask(before_id, after_id)
    n = int(changed.sum())

    if n < min_pixels:
        return False, None
    if not np.all(before_id[changed] == src_id):
        return False, None
    if not np.all(after_id[changed] == host_id):
        return False, None
    if get_area(after_id, src_id) >= get_area(before_id, src_id):
        return False, None

    _, _, location = get_changed_centroid_and_location(changed)

    meta = {
        "type": "delete",
        "src_class": CLASS_INFO[src_id]["name"],
        "dst_class": CLASS_INFO[host_id]["name"],
        "location": location,
        "changed_pixels": n,
        "area_ratio": float(n / before_id.size),
    }

    return True, (changed, meta)


def validate_expand(before_id, after_id, target_id, host_id, min_pixels=32):
    changed = get_changed_mask(before_id, after_id)
    n = int(changed.sum())

    if n < min_pixels:
        return False, None
    if not np.all(before_id[changed] == host_id):
        return False, None
    if not np.all(after_id[changed] == target_id):
        return False, None
    if get_area(after_id, target_id) <= get_area(before_id, target_id):
        return False, None

    if np.any((before_id == target_id) & (after_id != target_id)):
        return False, None

    _, _, location = get_changed_centroid_and_location(changed)

    meta = {
        "type": "expand",
        "src_class": CLASS_INFO[target_id]["name"],
        "dst_class": CLASS_INFO[target_id]["name"],
        "host_class": CLASS_INFO[host_id]["name"],
        "location": location,
        "changed_pixels": n,
        "area_ratio": float(n / before_id.size),
        "irregular": True,
    }

    return True, (changed, meta)


def validate_reduce(before_id, after_id, target_id, host_id, min_pixels=32):
    changed = get_changed_mask(before_id, after_id)
    n = int(changed.sum())

    if n < min_pixels:
        return False, None
    if not np.all(before_id[changed] == target_id):
        return False, None
    if not np.all(after_id[changed] == host_id):
        return False, None
    if get_area(after_id, target_id) >= get_area(before_id, target_id):
        return False, None

    _, _, location = get_changed_centroid_and_location(changed)

    meta = {
        "type": "reduce",
        "src_class": CLASS_INFO[target_id]["name"],
        "dst_class": CLASS_INFO[host_id]["name"],
        "location": location,
        "changed_pixels": n,
        "area_ratio": float(n / before_id.size),
        "irregular": True,
    }

    return True, (changed, meta)


# =========================================================
# Prompt
# =========================================================
def build_prompt_from_meta(meta):
    t = meta["type"]

    if t == "attribute_change":
        return (
            f"Change the {pretty_class_name(meta['src_class'])} region in the {meta['location']} area "
            f"into {pretty_class_name(meta['dst_class'])}."
        )

    if t == "add":
        num_instances = int(meta.get("num_instances", 1))
        if num_instances > 1:
            return (
                f"Add a cluster of {num_instances} {pretty_class_name(meta['dst_class'])} regions in the "
                f"{meta['location']} {pretty_class_name(meta['src_class'])} area."
            )

        size_word = area_to_size_word(meta["area_ratio"])
        return (
            f"Add a {size_word} {pretty_class_name(meta['dst_class'])} region in the "
            f"{meta['location']} {pretty_class_name(meta['src_class'])} area."
        )

    if t == "delete":
        return (
            f"Remove the {pretty_class_name(meta['src_class'])} region in the {meta['location']} area "
            f"and fill it with {pretty_class_name(meta['dst_class'])}."
        )

    if t == "expand":
        return (
            f"Locally expand part of the {pretty_class_name(meta['src_class'])} region in the "
            f"{meta['location']} area into the neighboring {pretty_class_name(meta['host_class'])} area."
        )

    if t == "reduce":
        return (
            f"Locally shrink part of the {pretty_class_name(meta['src_class'])} region in the "
            f"{meta['location']} area and convert the removed part into "
            f"{pretty_class_name(meta['dst_class'])}."
        )

    raise ValueError(f"Unknown meta type: {t}")


def compose_combined_prompt(atomic_prompts):
    if len(atomic_prompts) == 1:
        return atomic_prompts[0] + " Keep all other regions unchanged."

    text = "Edit the layout as follows: "
    for i, p in enumerate(atomic_prompts, start=1):
        text += f"({i}) {p} "
    text += "Keep all other regions unchanged."
    return text.strip()


# =========================================================
# Candidate selection
# =========================================================
def has_component_for_attribute(comps, transition_prior, forbid_mask):
    for comp in comps:
        if comp["class_name"] in {"no_data"}:
            continue
        if not is_good_component_for_region_edit(
            comp,
            min_area=MIN_ATTRIBUTE_COMPONENT_AREA,
            max_elongation=MAX_NON_ROAD_ATTRIBUTE_ELONGATION,
            allow_road=True,
        ):
            continue
        if np.any(comp["mask"] & forbid_mask):
            continue
        if comp["image_area_ratio"] > MAX_ATTRIBUTE_COMPONENT_AREA_RATIO:
            continue
        if comp["touch_border_ratio"] > MAX_ATTRIBUTE_TOUCH_BORDER_RATIO:
            continue

        probs = get_attr_dst_probs(comp["class_name"], transition_prior, comp=comp)
        if len(probs) > 0:
            return True

    return False


def choose_component_for_attribute(comps, transition_prior, forbid_mask):
    cands = []

    for comp in comps:
        if comp["class_name"] in {"no_data"}:
            continue
        if not is_good_component_for_region_edit(
            comp,
            min_area=MIN_ATTRIBUTE_COMPONENT_AREA,
            max_elongation=MAX_NON_ROAD_ATTRIBUTE_ELONGATION,
            allow_road=True,
        ):
            continue
        if np.any(comp["mask"] & forbid_mask):
            continue
        if comp["image_area_ratio"] > MAX_ATTRIBUTE_COMPONENT_AREA_RATIO:
            continue
        if comp["touch_border_ratio"] > MAX_ATTRIBUTE_TOUCH_BORDER_RATIO:
            continue

        probs = get_attr_dst_probs(comp["class_name"], transition_prior, comp=comp)

        if len(probs) == 0:
            continue

        cands.append((comp, probs))

    if not cands:
        return None

    image_area = max(1, cands[0][0]["mask"].size)
    weights = [
        max(1e-6, comp["area"] / image_area) ** ATTRIBUTE_AREA_SAMPLE_POWER
        for comp, _probs in cands
    ]
    return weighted_random_choice(cands, weights)


def choose_component_for_delete(comps, forbid_mask):
    cands = []

    for comp in comps:
        if comp["class_name"] in NON_OBJECT_CLASS_NAMES:
            continue
        if not is_good_component_for_region_edit(comp, allow_road=True):
            continue
        if comp["dominant_host_id"] is None:
            continue
        if comp["dominant_host_name"] in NO_ADD_OR_GEOMETRY_HOST_CLASS_NAMES:
            continue
        if np.any(comp["mask"] & forbid_mask):
            continue
        if comp["area"] < 64:
            continue
        if comp["touch_border_ratio"] > 0.35:
            continue

        cands.append(comp)

    if not cands:
        return None

    return random.choice(cands)


def choose_component_for_reduce(comps, context_bank, forbid_mask):
    cands = []

    for comp in comps:
        if comp["class_name"] in NO_EXPAND_REDUCE_CLASS_NAMES:
            continue
        if not is_good_component_for_region_edit(comp, allow_road=False):
            continue
        if comp["area"] < 96:
            continue
        if np.any(comp["mask"] & forbid_mask):
            continue
        if comp["touch_border_ratio"] > 0.35:
            continue
        if comp["dominant_host_name"] is None:
            continue
        if comp["dominant_host_name"] in NO_ADD_OR_GEOMETRY_HOST_CLASS_NAMES:
            continue

        hosts = set(top_hosts_for_class(comp["class_name"], context_bank, k=4))

        if len(hosts) > 0 and comp["dominant_host_name"] not in hosts:
            continue

        cands.append(comp)

    if not cands:
        return None

    return random.choice(cands)


def choose_component_for_expand(comps, context_bank, forbid_mask):
    cands = []

    for comp in comps:
        if comp["class_name"] in NO_EXPAND_REDUCE_CLASS_NAMES:
            continue
        if not is_good_component_for_region_edit(comp, allow_road=False):
            continue
        if comp["area"] < 96:
            continue
        if np.any(comp["mask"] & forbid_mask):
            continue
        if comp["touch_border_ratio"] > 0.35:
            continue
        if comp["dominant_host_name"] is None:
            continue
        if comp["dominant_host_name"] in NO_ADD_OR_GEOMETRY_HOST_CLASS_NAMES:
            continue

        hosts = set(top_hosts_for_class(comp["class_name"], context_bank, k=4))

        if len(hosts) > 0 and comp["dominant_host_name"] not in hosts:
            continue

        cands.append(comp)

    if not cands:
        return None

    return random.choice(cands)


def choose_target_class_for_add(component_bank):
    possible = [
        c for c in component_bank.keys()
        if c not in NON_OBJECT_CLASS_NAMES and len(component_bank[c]) > 0
    ]

    if len(possible) == 0:
        return None

    return random.choice(possible)


# =========================================================
# Add placement
# =========================================================
def resize_binary_mask(mask_bool, scale):
    pil = Image.fromarray(mask_bool.astype(np.uint8) * 255, mode="L")
    h, w = mask_bool.shape
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    pil = pil.resize((new_w, new_h), resample=Image.NEAREST)
    arr = np.array(pil) > 127
    return arr


def sample_add_scale(raw_area, class_name):
    class_name = normalize_class_name(class_name)

    if raw_area < SMALL_ADD_DONOR_AREA:
        lo, hi = SMALL_ADD_SCALE_RANGE
    else:
        lo, hi = ADD_SCALE_RANGE

    if class_name == "building":
        hi = max(hi, 2.10)
    elif class_name == "road":
        hi = min(hi, 1.45)

    return random.uniform(lo, hi)


def load_augmented_donor_mask(donor_rec, class_name):
    donor_mask = np.array(Image.open(donor_rec["binary_mask_path"]).convert("L")) > 127
    raw_area = int(donor_mask.sum())
    donor_mask = flip_binary_mask(donor_mask)
    donor_mask = resize_binary_mask(donor_mask, scale=sample_add_scale(raw_area, class_name))
    return donor_mask


def flip_binary_mask(mask_bool):
    arr = mask_bool.copy()

    if random.random() < 0.5:
        arr = arr[:, ::-1]
    if random.random() < 0.5:
        arr = arr[::-1, :]

    return arr


def find_host_region_for_add(id_mask, host_id, donor_area, forbid_mask, min_host_area_factor=4.0):
    binary = (id_mask == host_id) & (~forbid_mask)
    labeled, num = ndi.label(binary)
    regions = []

    for i in range(1, num + 1):
        reg = labeled == i
        area = int(reg.sum())

        if area >= donor_area * min_host_area_factor:
            regions.append(reg)

    if not regions:
        return None

    return random.choice(regions)


def place_donor_on_host(host_region, donor_mask, forbid_mask):
    h, w = host_region.shape
    dh, dw = donor_mask.shape

    ys, xs = np.where(host_region)
    if len(ys) == 0:
        return None

    donor_ys, donor_xs = np.where(donor_mask)
    if len(donor_ys) == 0:
        return None

    donor_cy = donor_ys.mean()
    donor_cx = donor_xs.mean()

    for _ in range(160):
        idx = random.randint(0, len(ys) - 1)
        cy = ys[idx]
        cx = xs[idx]

        y0 = int(round(cy - donor_cy))
        x0 = int(round(cx - donor_cx))
        y1 = y0 + dh
        x1 = x0 + dw

        if y0 < 0 or x0 < 0 or y1 > h or x1 > w:
            continue

        canvas = np.zeros((h, w), dtype=bool)
        canvas[y0:y1, x0:x1] = donor_mask

        if np.any(canvas & forbid_mask):
            continue

        placed_area = int(canvas.sum())

        if placed_area == 0:
            continue

        coverage = float((canvas & host_region).sum() / placed_area)

        if coverage < 0.98:
            continue

        return canvas

    return None


def place_donor_near_mask(host_region, donor_mask, forbid_mask, anchor_mask, radius):
    local_host = host_region & dilate_mask(anchor_mask, iterations=radius) & (~anchor_mask)
    placed = place_donor_on_host(local_host, donor_mask, forbid_mask | anchor_mask)

    if placed is not None:
        return placed

    return place_donor_on_host(host_region, donor_mask, forbid_mask | anchor_mask)


# =========================================================
# Operations
# =========================================================
def op_attribute_change(id_mask, comps, _component_bank, transition_prior, forbid_mask):
    pick = choose_component_for_attribute(comps, transition_prior, forbid_mask)

    if pick is None:
        return None

    comp, dst_probs = pick
    dst_name = sample_from_prob_dict(dst_probs)

    if dst_name is None:
        return None

    dst_id = CLASS_NAME_TO_ID[dst_name]

    after = id_mask.copy()
    after[comp["mask"]] = dst_id

    ok, payload = validate_attribute_change(
        before_id=id_mask,
        after_id=after,
        src_id=comp["class_id"],
        dst_id=dst_id,
        min_pixels=24,
        source_component_mask=comp["mask"],
    )

    if not ok:
        return None

    changed, meta = payload

    if not accept_global_edit(id_mask, after, changed):
        return None

    prompt = build_prompt_from_meta(meta)
    return after, changed, prompt, meta


def op_add(id_mask, component_bank, context_bank, forbid_mask):
    for _ in range(12):
        target_class = choose_target_class_for_add(component_bank)

        if target_class is None:
            return None

        donor_rec = random.choice(component_bank[target_class])
        donor_mask = load_augmented_donor_mask(donor_rec, target_class)
        donor_area = int(donor_mask.sum())

        if not is_good_add_donor_mask(donor_mask, target_class):
            continue

        donor_host = donor_rec.get("dominant_host", None)
        donor_host = normalize_class_name(donor_host) if donor_host is not None else None

        possible_hosts = []

        if donor_host is not None and donor_host in CLASS_NAME_TO_ID:
            possible_hosts.append(donor_host)

        possible_hosts.extend(top_hosts_for_class(target_class, context_bank, k=4))

        possible_hosts = [
            x for x in dict.fromkeys(possible_hosts)
            if (
                x in CLASS_NAME_TO_ID
                and x != target_class
                and x not in NO_ADD_OR_GEOMETRY_HOST_CLASS_NAMES
            )
        ]

        if len(possible_hosts) == 0:
            possible_hosts = ["background", "barren", "agriculture"]

        random.shuffle(possible_hosts)

        placed = None
        host_id = None

        for hname in possible_hosts:
            if hname not in CLASS_NAME_TO_ID:
                continue

            hid = CLASS_NAME_TO_ID[hname]

            host_region = find_host_region_for_add(
                id_mask=id_mask,
                host_id=hid,
                donor_area=donor_area,
                forbid_mask=forbid_mask,
                min_host_area_factor=4.0,
            )

            if host_region is None:
                continue

            placed_mask = place_donor_on_host(host_region, donor_mask, forbid_mask)

            if placed_mask is None:
                continue

            placed = placed_mask
            host_id = hid
            break

        if placed is None or host_id is None:
            continue

        num_instances = 1

        if target_class == "building" and random.random() < BUILDING_CLUSTER_PROB:
            cluster_target = random.randint(*BUILDING_CLUSTER_COUNT_RANGE)
            cluster_union = placed.copy()

            for _ in range(cluster_target - 1):
                extra_rec = random.choice(component_bank[target_class])
                extra_mask = load_augmented_donor_mask(extra_rec, target_class)

                if not is_good_add_donor_mask(extra_mask, target_class):
                    continue

                radius = random.randint(*BUILDING_CLUSTER_DILATION_RANGE)
                extra_placed = place_donor_near_mask(
                    host_region=host_region,
                    donor_mask=extra_mask,
                    forbid_mask=forbid_mask,
                    anchor_mask=cluster_union,
                    radius=radius,
                )

                if extra_placed is None:
                    continue

                cluster_union |= extra_placed
                num_instances += 1

            placed = cluster_union

        after = id_mask.copy()
        after[placed] = CLASS_NAME_TO_ID[target_class]

        ok, payload = validate_add(
            before_id=id_mask,
            after_id=after,
            dst_id=CLASS_NAME_TO_ID[target_class],
            host_id=host_id,
            min_pixels=MIN_ADD_DONOR_AREA,
        )

        if not ok:
            continue

        changed, meta = payload
        meta["num_instances"] = int(num_instances)
        meta["cluster"] = bool(num_instances > 1)

        if not accept_global_edit(id_mask, after, changed):
            continue

        prompt = build_prompt_from_meta(meta)
        return after, changed, prompt, meta

    return None


def op_delete(id_mask, comps, forbid_mask):
    comp = choose_component_for_delete(comps, forbid_mask)

    if comp is None:
        return None

    host_id = comp["dominant_host_id"]

    if host_id is None:
        return None

    after = id_mask.copy()
    after[comp["mask"]] = host_id

    ok, payload = validate_delete(
        before_id=id_mask,
        after_id=after,
        src_id=comp["class_id"],
        host_id=host_id,
        min_pixels=32,
    )

    if not ok:
        return None

    changed, meta = payload

    if not accept_global_edit(id_mask, after, changed):
        return None

    prompt = build_prompt_from_meta(meta)
    return after, changed, prompt, meta


def op_expand(id_mask, comps, context_bank, forbid_mask):
    """
    Coherent local expansion.
    Buildings use block-like protrusions, roads use strip-like protrusions,
    and natural classes use smooth blob patches.
    """
    comp = choose_component_for_expand(comps, context_bank, forbid_mask)

    if comp is None:
        return None

    host_id = comp["dominant_host_id"]

    if host_id is None:
        return None

    comp_mask = comp["mask"]
    host_mask = id_mask == host_id

    if comp["class_name"] in {"building", "road"}:
        target_gain_frac = random.uniform(0.10, 0.26)
    else:
        target_gain_frac = random.uniform(0.14, 0.36)
    target_gain = int(comp["area"] * target_gain_frac)
    target_gain = max(32, target_gain)

    added = irregular_expand_region(
        comp_mask=comp_mask,
        host_mask=host_mask,
        forbid_mask=forbid_mask,
        target_gain=target_gain,
        comp=comp,
        max_trials=90,
    )

    if added is None:
        return None

    if added.sum() < 32:
        return None

    after = id_mask.copy()
    after[added] = comp["class_id"]

    ok, payload = validate_expand(
        before_id=id_mask,
        after_id=after,
        target_id=comp["class_id"],
        host_id=host_id,
        min_pixels=32,
    )

    if not ok:
        return None

    changed, meta = payload

    if not accept_global_edit(id_mask, after, changed):
        return None

    prompt = build_prompt_from_meta(meta)
    return after, changed, prompt, meta


def op_reduce(id_mask, comps, context_bank, forbid_mask):
    """
    Coherent local shrink.
    Remove one boundary patch instead of eroding or speckling the whole edge.
    """
    comp = choose_component_for_reduce(comps, context_bank, forbid_mask)

    if comp is None:
        return None

    host_id = comp["dominant_host_id"]

    if host_id is None:
        return None

    comp_mask = comp["mask"]
    host_side_mask = id_mask == host_id

    if comp["class_name"] in {"building", "road"}:
        target_remove_frac = random.uniform(0.10, 0.28)
    else:
        target_remove_frac = random.uniform(0.14, 0.38)
    target_remove = int(comp["area"] * target_remove_frac)
    target_remove = max(32, target_remove)

    removed = irregular_reduce_region(
        comp_mask=comp_mask,
        host_side_mask=host_side_mask,
        forbid_mask=forbid_mask,
        target_remove=target_remove,
        comp=comp,
        max_trials=90,
    )

    if removed is None:
        return None

    if removed.sum() < 32:
        return None

    after = id_mask.copy()
    after[removed] = host_id

    ok, payload = validate_reduce(
        before_id=id_mask,
        after_id=after,
        target_id=comp["class_id"],
        host_id=host_id,
        min_pixels=32,
    )

    if not ok:
        return None

    changed, meta = payload

    if not accept_global_edit(id_mask, after, changed):
        return None

    prompt = build_prompt_from_meta(meta)
    return after, changed, prompt, meta


def try_operation(op_type, id_mask, comps, component_bank, context_bank, transition_prior, forbid_mask):
    if op_type == "attribute_change":
        return op_attribute_change(id_mask, comps, component_bank, transition_prior, forbid_mask)
    elif op_type == "add":
        return op_add(id_mask, component_bank, context_bank, forbid_mask)
    elif op_type == "delete":
        return op_delete(id_mask, comps, forbid_mask)
    elif op_type == "expand":
        return op_expand(id_mask, comps, context_bank, forbid_mask)
    elif op_type == "reduce":
        return op_reduce(id_mask, comps, context_bank, forbid_mask)
    return None


# =========================================================
# Variant synthesis
# =========================================================
def synthesize_exact_k_changes(
    before_id,
    component_bank,
    context_bank,
    transition_prior,
    global_type_counts,
    op_weights,
    target_atomic_changes,
    min_component_area=48,
    overlap_buffer=4,
    max_op_trials_per_step=6,
):
    working_id = before_id.copy()
    forbid_mask = np.zeros_like(before_id, dtype=bool)

    atomic_changes = []
    atomic_prompts = []
    local_counter = Counter()

    for _ in range(target_atomic_changes):
        comps = extract_components(
            working_id,
            min_area=min_component_area,
            min_visible_area_ratio=0.002,
            max_touch_border_ratio=0.40,
            ring_radius=8,
        )

        if len(comps) == 0:
            return False, None, None, None, None

        candidate_types = CHANGE_TYPES[:]
        ordered_types = weighted_balanced_order(candidate_types, global_type_counts, op_weights)

        if not has_component_for_attribute(comps, transition_prior, forbid_mask):
            non_attribute_types = [t for t in ordered_types if t != "attribute_change"]
            ordered_types = ["add"] + [t for t in non_attribute_types if t != "add"]

        step_success = False

        for op_type in ordered_types:
            for _trial in range(max_op_trials_per_step):
                result = try_operation(
                    op_type=op_type,
                    id_mask=working_id,
                    comps=comps,
                    component_bank=component_bank,
                    context_bank=context_bank,
                    transition_prior=transition_prior,
                    forbid_mask=forbid_mask,
                )

                if result is None:
                    continue

                after_id, changed_pixels, prompt, meta = result

                if changed_pixels.sum() == 0:
                    continue

                working_id = after_id
                atomic_changes.append(meta)
                atomic_prompts.append(prompt)
                local_counter[op_type] += 1

                forbid_mask = forbid_mask | dilate_mask(changed_pixels, iterations=overlap_buffer)

                step_success = True
                break

            if step_success:
                break

        if not step_success:
            return False, None, None, None, None

    return True, working_id, atomic_changes, atomic_prompts, local_counter


def synthesize_with_fallback(
    before_id,
    component_bank,
    context_bank,
    transition_prior,
    global_type_counts,
    op_weights,
    requested_atomic_changes,
    min_component_area=48,
    overlap_buffer=4,
):
    for k in range(requested_atomic_changes, 0, -1):
        ok, after_id, atomic_changes, atomic_prompts, local_counter = synthesize_exact_k_changes(
            before_id=before_id,
            component_bank=component_bank,
            context_bank=context_bank,
            transition_prior=transition_prior,
            global_type_counts=global_type_counts,
            op_weights=op_weights,
            target_atomic_changes=k,
            min_component_area=min_component_area,
            overlap_buffer=overlap_buffer,
            max_op_trials_per_step=6,
        )

        if ok:
            return True, k, after_id, atomic_changes, atomic_prompts, local_counter

    return False, None, None, None, None, None


# =========================================================
# Main dataset synthesis
# =========================================================
def synthesize_dataset_multi_variant(
    loveda_mask_dir,
    earthvl_mask_dir,
    component_bank_jsonl,
    context_bank_json,
    transition_prior_json,
    output_dir,
    variants_min=2,
    variants_max=3,
    atomic_count_probs=None,
    op_weights=None,
    min_component_area=48,
    overlap_buffer=4,
    seed=42,
):
    random.seed(seed)
    np.random.seed(seed)

    ensure_dir(output_dir)

    before_dir = os.path.join(output_dir, "before")
    after_dir = os.path.join(output_dir, "after")
    change_dir = os.path.join(output_dir, "change")

    ensure_dir(before_dir)
    ensure_dir(after_dir)
    ensure_dir(change_dir)

    component_bank = load_component_bank(component_bank_jsonl)
    context_bank = load_context_bank(context_bank_json)
    transition_prior = load_transition_prior(transition_prior_json)

    input_items = collect_input_masks(
        loveda_mask_dir=loveda_mask_dir,
        earthvl_mask_dir=earthvl_mask_dir,
    )

    print(f"[Info] found {len(input_items)} input masks.")
    print(f"[Info] component bank classes: { {k: len(v) for k, v in component_bank.items()} }")

    global_type_counts = {t: 0 for t in CHANGE_TYPES}
    requested_atomic_hist = Counter()
    actual_atomic_hist = Counter()
    total_saved_variants = 0
    total_failed_variants = 0
    fallback_counter = Counter()
    used_sample_ids = set()

    metadata_path = os.path.join(output_dir, "metadata.jsonl")
    summary_path = os.path.join(output_dir, "summary.json")

    with open(metadata_path, "w", encoding="utf-8") as fw:
        for img_idx, item in enumerate(input_items):
            img_path = item["path"]
            source_dataset = item["source_dataset"]

            base_name = os.path.splitext(os.path.basename(img_path))[0]

            before_rgb = load_rgb(img_path)
            before_id = mask_rgb_to_id(before_rgb)

            # 跳过几乎全 no_data 的图
            valid_ratio = float(np.isin(before_id, VALID_CLASS_IDS).sum() / before_id.size)
            if valid_ratio < 0.10:
                total_failed_variants += 1
                continue

            n_variants = random.randint(variants_min, variants_max)

            generated_for_this_image = 0
            attempts = 0
            max_attempts = max(12, n_variants * 12)

            while generated_for_this_image < n_variants and attempts < max_attempts:
                attempts += 1

                requested_atomic_changes = sample_atomic_change_count(atomic_count_probs)
                requested_atomic_hist[requested_atomic_changes] += 1

                ok, actual_k, after_id, atomic_changes, atomic_prompts, local_counter = synthesize_with_fallback(
                    before_id=before_id,
                    component_bank=component_bank,
                    context_bank=context_bank,
                    transition_prior=transition_prior,
                    global_type_counts=global_type_counts,
                    op_weights=op_weights,
                    requested_atomic_changes=requested_atomic_changes,
                    min_component_area=min_component_area,
                    overlap_buffer=overlap_buffer,
                )

                if not ok:
                    total_failed_variants += 1
                    continue

                actual_atomic_hist[actual_k] += 1

                if actual_k < requested_atomic_changes:
                    fallback_counter[f"{requested_atomic_changes}->{actual_k}"] += 1

                variant_idx = generated_for_this_image
                sample_id = make_unique_sample_id(base_name, variant_idx, used_sample_ids)

                after_rgb = mask_id_to_rgb(after_id)
                change_rgb = build_change_rgb(before_id, after_id)
                combined_prompt = compose_combined_prompt(atomic_prompts)

                before_path = os.path.join(before_dir, sample_id + ".png")
                after_path = os.path.join(after_dir, sample_id + ".png")
                change_path = os.path.join(change_dir, sample_id + ".png")

                save_rgb(before_rgb, before_path)
                save_rgb(after_rgb, after_path)
                save_rgb(change_rgb, change_path)

                record = {
                    "id": sample_id,
                    "source_dataset": source_dataset,
                    "source_mask_path": img_path,
                    "source_image_id": base_name,
                    "variant_index": variant_idx,
                    "before_path": before_path,
                    "after_path": after_path,
                    "change_path": change_path,
                    "requested_num_atomic_changes": int(requested_atomic_changes),
                    "actual_num_atomic_changes": int(actual_k),
                    "atomic_changes": atomic_changes,
                    "atomic_prompts": atomic_prompts,
                    "combined_prompt": combined_prompt,
                }

                fw.write(json.dumps(record, ensure_ascii=False) + "\n")

                for k, v in local_counter.items():
                    global_type_counts[k] += v

                total_saved_variants += 1
                generated_for_this_image += 1

            if (img_idx + 1) % 50 == 0:
                print(
                    f"[Info] processed_images={img_idx + 1}, "
                    f"saved_variants={total_saved_variants}, "
                    f"failed_variants={total_failed_variants}, "
                    f"type_counts={global_type_counts}, "
                    f"requested_hist={dict(requested_atomic_hist)}, "
                    f"actual_hist={dict(actual_atomic_hist)}, "
                    f"fallbacks={dict(fallback_counter)}"
                )

    summary = {
        "saved_variants": total_saved_variants,
        "failed_variants": total_failed_variants,
        "global_type_counts": global_type_counts,
        "requested_atomic_change_count_histogram": dict(requested_atomic_hist),
        "actual_atomic_change_count_histogram": dict(actual_atomic_hist),
        "fallback_counter": dict(fallback_counter),
        "variants_per_image_range": [variants_min, variants_max],
        "atomic_count_probs": atomic_count_probs,
        "op_weights": op_weights,
        "seed": seed,
        "generation_policy": {
            "max_attribute_component_area_ratio": MAX_ATTRIBUTE_COMPONENT_AREA_RATIO,
            "min_attribute_component_area": MIN_ATTRIBUTE_COMPONENT_AREA,
            "attribute_area_sample_power": ATTRIBUTE_AREA_SAMPLE_POWER,
            "add_scale_range": list(ADD_SCALE_RANGE),
            "small_add_scale_range": list(SMALL_ADD_SCALE_RANGE),
            "building_cluster_prob": BUILDING_CLUSTER_PROB,
            "building_cluster_count_range": list(BUILDING_CLUSTER_COUNT_RANGE),
        },
        "class_space": {
            int(k): {
            "name": v["name"],
                "color": v["color"],
            }
            for k, v in CLASS_INFO.items()
        },
        "note": (
            "LoveDA masks and EarthVL masks are both assumed to use EarthVL color palette. "
            "Expand and reduce operations are generated by coherent local patch sampling: "
            "buildings favor block-like rectangles and natural classes favor smooth blob patches. "
            "Small fragments and overly slender non-road components are filtered before editing; "
            "road regions are not used for expand/reduce and road attribute changes are restricted "
            "to background, water, or barren. "
            "Attribute-change candidates are area-weighted to favor more visible regions. "
            "Add operations can scale small donor components upward, and building add operations "
            "may create a small cluster instead of a single isolated building. "
            "Change maps keep the original EarthVL background color unchanged; "
            "changed-to-background areas are visualized by a black contour."
        ),
    }

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"[Done] saved_variants={total_saved_variants}")
    print(f"[Done] failed_variants={total_failed_variants}")
    print(f"[Done] global_type_counts={global_type_counts}")
    print(f"[Done] requested_hist={dict(requested_atomic_hist)}")
    print(f"[Done] actual_hist={dict(actual_atomic_hist)}")
    print(f"[Done] fallbacks={dict(fallback_counter)}")
    print(f"[Done] metadata={metadata_path}")
    print(f"[Done] summary={summary_path}")


# =========================================================
# CLI
# =========================================================
def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--loveda_mask_dir",
        type=str,
        default=None,
        help="Directory of LoveDA masks already remapped to EarthVL color palette."
    )

    parser.add_argument(
        "--earthvl_mask_dir",
        type=str,
        default=None,
        help="Directory of native EarthVL color masks."
    )

    parser.add_argument("--component_bank_jsonl", type=str, required=True)
    parser.add_argument("--context_bank_json", type=str, required=True)
    parser.add_argument("--transition_prior_json", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)

    parser.add_argument("--variants_min", type=int, default=2)
    parser.add_argument("--variants_max", type=int, default=3)
    parser.add_argument("--min_component_area", type=int, default=48)
    parser.add_argument("--overlap_buffer", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--max_attribute_component_area_ratio", type=float, default=None)
    parser.add_argument("--min_attribute_component_area", type=int, default=None)
    parser.add_argument("--attribute_area_sample_power", type=float, default=None)
    parser.add_argument("--add_scale_min", type=float, default=None)
    parser.add_argument("--add_scale_max", type=float, default=None)
    parser.add_argument("--small_add_scale_min", type=float, default=None)
    parser.add_argument("--small_add_scale_max", type=float, default=None)
    parser.add_argument("--building_cluster_prob", type=float, default=None)
    parser.add_argument("--building_cluster_min_count", type=int, default=None)
    parser.add_argument("--building_cluster_max_count", type=int, default=None)

    parser.add_argument(
        "--atomic_count_probs",
        type=str,
        default="1:0.25,2:0.30,3:0.30,4:0.15",
        help="Format: '1:0.25,2:0.30,3:0.30,4:0.15'"
    )

    parser.add_argument(
        "--op_weights",
        type=str,
        default="attribute_change:0.4,add:0.2,delete:0.2,expand:0.1,reduce:0.1",
        help="Format: 'attribute_change:0.4,add:0.2,delete:0.2,expand:0.1,reduce:0.1'"
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    configure_generation_policy(
        max_attribute_component_area_ratio=args.max_attribute_component_area_ratio,
        min_attribute_component_area=args.min_attribute_component_area,
        attribute_area_sample_power=args.attribute_area_sample_power,
        add_scale_min=args.add_scale_min,
        add_scale_max=args.add_scale_max,
        small_add_scale_min=args.small_add_scale_min,
        small_add_scale_max=args.small_add_scale_max,
        building_cluster_prob=args.building_cluster_prob,
        building_cluster_min_count=args.building_cluster_min_count,
        building_cluster_max_count=args.building_cluster_max_count,
    )

    atomic_count_probs = parse_atomic_count_probs(args.atomic_count_probs)
    op_weights = parse_op_weights(args.op_weights)

    synthesize_dataset_multi_variant(
        loveda_mask_dir=args.loveda_mask_dir,
        earthvl_mask_dir=args.earthvl_mask_dir,
        component_bank_jsonl=args.component_bank_jsonl,
        context_bank_json=args.context_bank_json,
        transition_prior_json=args.transition_prior_json,
        output_dir=args.output_dir,
        variants_min=args.variants_min,
        variants_max=args.variants_max,
        atomic_count_probs=atomic_count_probs,
        op_weights=op_weights,
        min_component_area=args.min_component_area,
        overlap_buffer=args.overlap_buffer,
        seed=args.seed,
    )
