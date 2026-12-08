import os
import argparse
from pathlib import Path
from collections import Counter

import numpy as np
from PIL import Image
from tqdm import tqdm
from scipy import ndimage as ndi


# ============================================================
# 1. EarthVL 标准颜色模板
# ============================================================

BACKGROUND = "background"
BUILDING = "building"
ROAD = "road"
WATER = "water"
BARREN = "barren"
FOREST = "forest"
AGRICULTURE = "agriculture"
PLAYGROUND = "playground"


EARTHVL_PALETTE = {
    BACKGROUND: (255, 255, 255),     # background: white
    BUILDING: (255, 0, 0),           # building: red
    ROAD: (255, 255, 0),             # road: yellow
    WATER: (0, 0, 255),              # water: blue
    BARREN: (204, 179, 224),         # barren: light purple
    FOREST: (0, 255, 0),             # forest: green
    AGRICULTURE: (255, 192, 128),    # agriculture: peach / orange
    PLAYGROUND: (153, 0, 153),       # sports field / playground: purple
}

CLASS_NAMES = list(EARTHVL_PALETTE.keys())
CLASS_NAME_TO_ID = {name: idx for idx, name in enumerate(CLASS_NAMES)}
ID_TO_CLASS_NAME = {idx: name for name, idx in CLASS_NAME_TO_ID.items()}

PALETTE_COLORS = np.array(
    [EARTHVL_PALETTE[name] for name in CLASS_NAMES],
    dtype=np.uint8
)

NUM_CLASSES = len(CLASS_NAMES)

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


# ============================================================
# 2. 小区域清理阈值
# ============================================================

DEFAULT_MIN_AREA_BY_CLASS = {
    BACKGROUND: 0,
    BUILDING: 24,
    ROAD: 24,
    WATER: 24,
    BARREN: 24,
    FOREST: 24,
    AGRICULTURE: 24,
    PLAYGROUND: 24,
}


# ============================================================
# 3. 基础工具函数
# ============================================================

def collect_images(input_dir: Path):
    paths = []
    for p in input_dir.rglob("*"):
        if p.suffix.lower() in IMG_EXTS:
            paths.append(p)
    return sorted(paths)


def id_to_rgb(id_map: np.ndarray):
    rgb = PALETTE_COLORS[id_map]
    return rgb.astype(np.uint8)


def parse_min_area_by_class(text: str):
    """
    例如:
    --min_area_by_class "road:16,building:32,water:32"
    """
    min_area = DEFAULT_MIN_AREA_BY_CLASS.copy()

    if text is None or text.strip() == "":
        return min_area

    items = text.split(",")
    for item in items:
        if ":" not in item:
            continue

        name, value = item.split(":", 1)
        name = name.strip()
        value = int(value.strip())

        if name not in min_area:
            raise ValueError(f"Unknown class name in min_area_by_class: {name}")

        min_area[name] = value

    return min_area


def is_valid_image(path: Path):
    """
    判断输出图像是否已经完整存在。
    可以避免上次中断时留下的损坏文件被误跳过。
    """
    if path is None:
        return False

    if not path.exists():
        return False

    if path.stat().st_size <= 0:
        return False

    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except Exception:
        return False


def atomic_save_image(array: np.ndarray, save_path: Path, mode: str):
    """
    原子保存，避免程序中断时留下半张图。
    先保存到临时文件，再 replace 到目标路径。
    """
    save_path.parent.mkdir(parents=True, exist_ok=True)

    tmp_path = save_path.with_name(
        f".{save_path.stem}.tmp.{os.getpid()}{save_path.suffix}"
    )

    Image.fromarray(array, mode=mode).save(tmp_path)
    os.replace(tmp_path, save_path)


# ============================================================
# 4. 鲁棒颜色映射
# ============================================================

def nearest_palette_mapping(mask_rgb: np.ndarray):
    """
    第一步：每个像素映射到最近的标准颜色。

    返回:
        nearest_id: 最近类别 ID
        nearest_dist: 到最近标准色的欧氏距离
        margin: 第二近距离 - 最近距离
    """
    h, w, _ = mask_rgb.shape

    pixels = mask_rgb.reshape(-1, 3).astype(np.float32)
    palette = PALETTE_COLORS.astype(np.float32)

    dists = np.sqrt(
        np.sum((pixels[:, None, :] - palette[None, :, :]) ** 2, axis=2)
    )

    order = np.argsort(dists, axis=1)

    nearest_id = order[:, 0].astype(np.uint8)
    nearest_dist = dists[np.arange(dists.shape[0]), order[:, 0]]
    second_dist = dists[np.arange(dists.shape[0]), order[:, 1]]

    margin = second_dist - nearest_dist

    nearest_id = nearest_id.reshape(h, w)
    nearest_dist = nearest_dist.reshape(h, w)
    margin = margin.reshape(h, w)

    return nearest_id, nearest_dist, margin


def local_majority_map(id_map: np.ndarray, window_size: int = 5):
    """
    计算每个像素邻域内出现次数最多的类别。
    """
    if window_size < 3:
        window_size = 3
    if window_size % 2 == 0:
        window_size += 1

    kernel = np.ones((window_size, window_size), dtype=np.uint8)

    counts = []
    for cid in range(NUM_CLASSES):
        cls_mask = (id_map == cid).astype(np.uint8)
        count = ndi.convolve(cls_mask, kernel, mode="nearest")
        counts.append(count)

    counts = np.stack(counts, axis=0)
    majority_id = np.argmax(counts, axis=0).astype(np.uint8)
    majority_count = np.max(counts, axis=0)

    return majority_id, majority_count


def refine_uncertain_pixels(
    id_map: np.ndarray,
    nearest_dist: np.ndarray,
    margin: np.ndarray,
    uncertain_dist: float = 45.0,
    uncertain_margin: float = 15.0,
    window_size: int = 5,
):
    """
    第二步：修正不确定像素。
    """
    refined = id_map.copy()

    uncertain = (nearest_dist > uncertain_dist) | (margin < uncertain_margin)

    majority_id, _ = local_majority_map(refined, window_size=window_size)

    refined[uncertain] = majority_id[uncertain]

    return refined, uncertain


def remove_isolated_pixels(
    id_map: np.ndarray,
    window_size: int = 3,
    majority_ratio: float = 0.75,
    iterations: int = 2,
):
    """
    第三步：去除孤立像素和毛刺。
    """
    refined = id_map.copy()

    if window_size < 3:
        window_size = 3
    if window_size % 2 == 0:
        window_size += 1

    total = window_size * window_size
    min_count = int(np.ceil(total * majority_ratio))

    for _ in range(iterations):
        majority_id, majority_count = local_majority_map(
            refined,
            window_size=window_size
        )

        replace_mask = (majority_id != refined) & (majority_count >= min_count)
        refined[replace_mask] = majority_id[replace_mask]

    return refined


def get_ring_majority_class(
    id_map: np.ndarray,
    comp_mask: np.ndarray,
    dilation_iter: int = 2,
):
    """
    对小连通域，找它周围一圈像素中最多的类别，用于替换。
    """
    structure = ndi.generate_binary_structure(2, 1)
    dilated = ndi.binary_dilation(
        comp_mask,
        structure=structure,
        iterations=dilation_iter
    )
    ring = dilated & (~comp_mask)

    values = id_map[ring]

    if values.size == 0:
        return None

    counter = Counter(values.tolist())

    current_values = id_map[comp_mask]
    if current_values.size > 0:
        current_cls = Counter(current_values.tolist()).most_common(1)[0][0]
        if current_cls in counter and len(counter) > 1:
            del counter[current_cls]

    if len(counter) == 0:
        return None

    return counter.most_common(1)[0][0]


def remove_small_components(
    id_map: np.ndarray,
    min_area_by_class: dict,
    ring_dilation_iter: int = 2,
):
    """
    第四步：清理小连通域。
    """
    refined = id_map.copy()
    structure = ndi.generate_binary_structure(2, 1)

    for class_name, min_area in min_area_by_class.items():
        if min_area <= 0:
            continue

        cid = CLASS_NAME_TO_ID[class_name]
        binary = refined == cid

        labeled, num = ndi.label(binary, structure=structure)

        if num == 0:
            continue

        slices = ndi.find_objects(labeled)

        for comp_idx, slc in enumerate(slices, start=1):
            if slc is None:
                continue

            local_label = labeled[slc]
            comp_local = local_label == comp_idx
            area = int(comp_local.sum())

            if area >= min_area:
                continue

            comp_mask = np.zeros_like(refined, dtype=bool)
            comp_mask[slc] = comp_local

            replace_cls = get_ring_majority_class(
                refined,
                comp_mask,
                dilation_iter=ring_dilation_iter,
            )

            if replace_cls is None:
                continue

            refined[comp_mask] = replace_cls

    return refined


def robust_map_to_earthvl_palette(
    mask_rgb: np.ndarray,
    uncertain_dist: float = 45.0,
    uncertain_margin: float = 15.0,
    uncertain_window: int = 5,
    isolated_window: int = 3,
    isolated_ratio: float = 0.75,
    isolated_iters: int = 2,
    min_area_by_class: dict = None,
    small_component_iters: int = 2,
):
    """
    完整鲁棒映射流程：
    1. 最近颜色映射
    2. 不确定边界像素局部修正
    3. 孤立像素去除
    4. 小连通域清理
    """
    if min_area_by_class is None:
        min_area_by_class = DEFAULT_MIN_AREA_BY_CLASS.copy()

    nearest_id, nearest_dist, margin = nearest_palette_mapping(mask_rgb)

    refined_id, uncertain_mask = refine_uncertain_pixels(
        id_map=nearest_id,
        nearest_dist=nearest_dist,
        margin=margin,
        uncertain_dist=uncertain_dist,
        uncertain_margin=uncertain_margin,
        window_size=uncertain_window,
    )

    refined_id = remove_isolated_pixels(
        id_map=refined_id,
        window_size=isolated_window,
        majority_ratio=isolated_ratio,
        iterations=isolated_iters,
    )

    for _ in range(small_component_iters):
        refined_id = remove_small_components(
            id_map=refined_id,
            min_area_by_class=min_area_by_class,
            ring_dilation_iter=2,
        )

    mapped_rgb = id_to_rgb(refined_id)

    info = {
        "uncertain_pixels": int(uncertain_mask.sum()),
        "uncertain_ratio": float(uncertain_mask.sum() / uncertain_mask.size),
        "unique_colors_before": int(len(np.unique(mask_rgb.reshape(-1, 3), axis=0))),
        "unique_classes_after": int(len(np.unique(refined_id))),
    }

    return mapped_rgb, refined_id, info


def print_mapped_stats(id_map: np.ndarray, info: dict, image_name: str):
    print(f"\n[Stats] {image_name}")
    print(f"  unique_colors_before : {info['unique_colors_before']}")
    print(f"  unique_classes_after : {info['unique_classes_after']}")
    print(f"  uncertain_pixels     : {info['uncertain_pixels']}")
    print(f"  uncertain_ratio      : {info['uncertain_ratio'] * 100:.4f}%")

    ids, counts = np.unique(id_map, return_counts=True)
    order = np.argsort(counts)[::-1]

    print("  class distribution:")
    for idx in order:
        cid = int(ids[idx])
        count = int(counts[idx])
        name = ID_TO_CLASS_NAME[cid]
        color = EARTHVL_PALETTE[name]
        print(f"    {name:12s} color={color}, pixels={count}")


# ============================================================
# 5. 单张图处理，支持断点跳过
# ============================================================

def get_output_paths(
    img_path: Path,
    input_dir: Path,
    output_dir: Path,
    id_output_dir: Path = None,
):
    rel_path = img_path.relative_to(input_dir)
    rgb_save_path = output_dir / rel_path.with_suffix(".png")

    if id_output_dir is not None:
        id_save_path = id_output_dir / rel_path.with_suffix(".png")
    else:
        id_save_path = None

    return rgb_save_path, id_save_path


def process_one_image(
    img_path: Path,
    input_dir: Path,
    output_dir: Path,
    id_output_dir: Path = None,
    save_id: bool = False,
    print_stats: bool = False,
    uncertain_dist: float = 45.0,
    uncertain_margin: float = 15.0,
    uncertain_window: int = 5,
    isolated_window: int = 3,
    isolated_ratio: float = 0.75,
    isolated_iters: int = 2,
    min_area_by_class: dict = None,
    small_component_iters: int = 2,
    overwrite: bool = False,
):
    rgb_save_path, id_save_path = get_output_paths(
        img_path=img_path,
        input_dir=input_dir,
        output_dir=output_dir,
        id_output_dir=id_output_dir if save_id else None,
    )

    rgb_done = is_valid_image(rgb_save_path)
    id_done = True if not save_id else is_valid_image(id_save_path)

    # 断点续跑：输出已经完整存在，则直接跳过
    if (not overwrite) and rgb_done and id_done:
        return {
            "status": "skipped",
            "rgb_path": str(rgb_save_path),
            "id_path": None if id_save_path is None else str(id_save_path),
        }

    img = Image.open(img_path).convert("RGB")
    mask_rgb = np.array(img)

    mapped_rgb, id_map, info = robust_map_to_earthvl_palette(
        mask_rgb=mask_rgb,
        uncertain_dist=uncertain_dist,
        uncertain_margin=uncertain_margin,
        uncertain_window=uncertain_window,
        isolated_window=isolated_window,
        isolated_ratio=isolated_ratio,
        isolated_iters=isolated_iters,
        min_area_by_class=min_area_by_class,
        small_component_iters=small_component_iters,
    )

    atomic_save_image(mapped_rgb.astype(np.uint8), rgb_save_path, mode="RGB")

    if save_id:
        if id_save_path is None:
            raise ValueError("id_save_path is required when save_id=True")
        atomic_save_image(id_map.astype(np.uint8), id_save_path, mode="L")

    if print_stats:
        print_mapped_stats(id_map, info, img_path.name)

    return {
        "status": "processed",
        "rgb_path": str(rgb_save_path),
        "id_path": None if id_save_path is None else str(id_save_path),
    }


# ============================================================
# 6. 主函数
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--input_dir", type=str, required=True, help="输入 mask 文件夹")
    parser.add_argument("--output_dir", type=str, required=True, help="输出标准颜色 mask 文件夹")

    parser.add_argument("--save_id", action="store_true", help="是否额外保存类别 ID mask")
    parser.add_argument("--id_output_dir", type=str, default=None, help="类别 ID mask 输出目录")

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="强制重新处理所有图像；不加该参数时会自动跳过已处理完成的图像"
    )

    parser.add_argument(
        "--uncertain_dist",
        type=float,
        default=45.0,
        help="像素到最近标准色的距离大于该值时，认为是不确定像素"
    )

    parser.add_argument(
        "--uncertain_margin",
        type=float,
        default=15.0,
        help="最近类别和第二近类别距离差小于该值时，认为是不确定像素"
    )

    parser.add_argument(
        "--uncertain_window",
        type=int,
        default=5,
        help="不确定像素使用多大邻域做局部主类别修正"
    )

    parser.add_argument(
        "--isolated_window",
        type=int,
        default=3,
        help="孤立像素清理窗口大小"
    )

    parser.add_argument(
        "--isolated_ratio",
        type=float,
        default=0.75,
        help="邻域主类别比例超过该值时，替换当前孤立像素"
    )

    parser.add_argument(
        "--isolated_iters",
        type=int,
        default=2,
        help="孤立像素清理迭代次数"
    )

    parser.add_argument(
        "--small_component_iters",
        type=int,
        default=2,
        help="小连通域清理迭代次数"
    )

    parser.add_argument(
        "--min_area_by_class",
        type=str,
        default="building:24,road:24,water:24,barren:24,forest:24,agriculture:24,playground:24",
        help=(
            "各类别小连通域过滤阈值，例如："
            "'road:16,building:32,water:32,forest:32'"
        )
    )

    parser.add_argument(
        "--print_stats",
        action="store_true",
        help="是否打印每张图的映射统计"
    )

    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    input_dir = input_dir.resolve()
    output_dir = output_dir.resolve()

    if input_dir == output_dir:
        raise ValueError(
            "input_dir 和 output_dir 不能相同。"
            "请输出到新目录，避免覆盖原始 mask。"
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    if args.save_id:
        if args.id_output_dir is None:
            id_output_dir = output_dir.parent / f"{output_dir.name}_id"
        else:
            id_output_dir = Path(args.id_output_dir).resolve()

        if id_output_dir == input_dir:
            raise ValueError("id_output_dir 不能和 input_dir 相同。")

        id_output_dir.mkdir(parents=True, exist_ok=True)
    else:
        id_output_dir = None

    min_area_by_class = parse_min_area_by_class(args.min_area_by_class)

    image_paths = collect_images(input_dir)

    print(f"[Info] Input dir : {input_dir}")
    print(f"[Info] Output dir: {output_dir}")
    print(f"[Info] Found {len(image_paths)} images.")
    print(f"[Info] overwrite: {args.overwrite}")
    print(f"[Info] min_area_by_class: {min_area_by_class}")

    if args.save_id:
        print(f"[Info] ID output dir: {id_output_dir}")

    if len(image_paths) == 0:
        print("[Warning] No mask images found.")
        return

    processed_count = 0
    skipped_count = 0
    failed_count = 0

    for img_path in tqdm(image_paths, desc="Robust mapping masks"):
        try:
            result = process_one_image(
                img_path=img_path,
                input_dir=input_dir,
                output_dir=output_dir,
                id_output_dir=id_output_dir,
                save_id=args.save_id,
                print_stats=args.print_stats,
                uncertain_dist=args.uncertain_dist,
                uncertain_margin=args.uncertain_margin,
                uncertain_window=args.uncertain_window,
                isolated_window=args.isolated_window,
                isolated_ratio=args.isolated_ratio,
                isolated_iters=args.isolated_iters,
                min_area_by_class=min_area_by_class,
                small_component_iters=args.small_component_iters,
                overwrite=args.overwrite,
            )

            if result["status"] == "skipped":
                skipped_count += 1
            else:
                processed_count += 1

        except Exception as e:
            failed_count += 1
            print(f"[Error] {img_path}: {e}")

    print("=" * 80)
    print("[Done]")
    print(f"Processed : {processed_count}")
    print(f"Skipped   : {skipped_count}")
    print(f"Failed    : {failed_count}")
    print(f"RGB masks : {output_dir}")

    if args.save_id:
        print(f"ID masks  : {id_output_dir}")


if __name__ == "__main__":
    main()
