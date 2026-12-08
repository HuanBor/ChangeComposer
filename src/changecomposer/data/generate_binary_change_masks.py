from pathlib import Path
import numpy as np
from PIL import Image
from tqdm import tqdm


# ============================================================
# 2. 参数配置
# ============================================================

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

# 当两张 mask 尺寸不一致时，是否将 after mask 缩放到 before mask 尺寸
RESIZE_AFTER_IF_MISMATCH = False

# RGB mask 的颜色差异容差。
# 语义 mask 为纯色图时建议设为 0。
RGB_TOLERANCE = 0

# 输出像素值：
# 0   = 黑色，不变区域
# 255 = 白色，变化区域
UNCHANGED_VALUE = 0
CHANGED_VALUE = 255

# 是否覆盖已经存在的输出文件
OVERWRITE = True


# ============================================================
# 3. 工具函数
# ============================================================

def collect_images(folder: Path) -> dict[str, Path]:
    """
    收集目录中的图像，并以不带扩展名的文件名作为 key。

    例如：
        sample_001.png -> sample_001
    """
    if not folder.exists():
        raise FileNotFoundError(f"目录不存在: {folder}")

    image_dict = {}

    for path in folder.iterdir():
        if path.is_file() and path.suffix.lower() in IMG_EXTS:
            if path.stem in image_dict:
                raise RuntimeError(
                    f"目录中存在相同 stem 的多个文件: "
                    f"{image_dict[path.stem].name} 和 {path.name}"
                )
            image_dict[path.stem] = path

    return image_dict


def load_mask(path: Path) -> np.ndarray:
    """
    读取语义 mask。

    支持：
    1. 单通道类别 ID mask
    2. RGB / RGBA 彩色语义 mask

    RGBA mask 会忽略 alpha 通道，只比较 RGB。
    """
    with Image.open(path) as image:
        array = np.array(image)

    if array.ndim == 2:
        # 单通道类别 ID mask
        return array

    if array.ndim == 3:
        if array.shape[2] >= 3:
            # RGB 或 RGBA，仅保留 RGB
            return array[:, :, :3]

        if array.shape[2] == 1:
            return array[:, :, 0]

    raise ValueError(
        f"不支持的 mask 维度: {path}, shape={array.shape}"
    )


def resize_mask_to(
    mask_path: Path,
    target_size: tuple[int, int]
) -> np.ndarray:
    """
    使用最近邻插值调整语义 mask 尺寸。

    target_size 使用 PIL 格式：(width, height)。
    """
    with Image.open(mask_path) as image:
        image = image.resize(target_size, Image.Resampling.NEAREST)
        array = np.array(image)

    if array.ndim == 2:
        return array

    if array.ndim == 3 and array.shape[2] >= 3:
        return array[:, :, :3]

    if array.ndim == 3 and array.shape[2] == 1:
        return array[:, :, 0]

    raise ValueError(
        f"不支持的 mask 维度: {mask_path}, shape={array.shape}"
    )


def generate_binary_change(
    before_path: Path,
    after_path: Path,
    save_path: Path
) -> float:
    """
    比较变化前后的语义 mask，生成二值变化图。

    规则：
    - 对应像素语义相同：0，黑色，不变
    - 对应像素语义不同：255，白色，变化

    返回变化像素比例。
    """
    before = load_mask(before_path)
    after = load_mask(after_path)

    if before.shape[:2] != after.shape[:2]:
        if not RESIZE_AFTER_IF_MISMATCH:
            raise ValueError(
                f"尺寸不一致: before={before.shape[:2]}, "
                f"after={after.shape[:2]}"
            )

        height, width = before.shape[:2]
        after = resize_mask_to(
            after_path,
            target_size=(width, height)
        )

    # 两张 mask 必须采用相同的表示形式，例如都为 RGB 或都为单通道
    if before.ndim != after.ndim:
        raise ValueError(
            f"通道格式不一致: before shape={before.shape}, "
            f"after shape={after.shape}"
        )

    if before.ndim == 2:
        # 单通道类别 ID mask
        changed = before != after

    else:
        # RGB 彩色语义 mask
        before_int = before.astype(np.int16)
        after_int = after.astype(np.int16)

        color_diff = np.abs(before_int - after_int)
        changed = np.any(color_diff > RGB_TOLERANCE, axis=2)

    binary = np.where(
        changed,
        CHANGED_VALUE,
        UNCHANGED_VALUE
    ).astype(np.uint8)

    Image.fromarray(binary, mode="L").save(save_path)

    return float(changed.mean())


# ============================================================
# 4. 主流程
# ============================================================

def main():
    import argparse
    global RESIZE_AFTER_IF_MISMATCH, RGB_TOLERANCE, OVERWRITE
    parser = argparse.ArgumentParser(description="Derive binary change masks from matching semantic masks.")
    parser.add_argument("--before_dir", type=Path, required=True)
    parser.add_argument("--after_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--resize_after_if_mismatch", action="store_true")
    parser.add_argument("--rgb_tolerance", type=int, default=0)
    args = parser.parse_args()
    BEFORE_MASK_DIR, AFTER_MASK_DIR, OUTPUT_DIR = args.before_dir, args.after_dir, args.output_dir
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    RESIZE_AFTER_IF_MISMATCH, RGB_TOLERANCE, OVERWRITE = args.resize_after_if_mismatch, args.rgb_tolerance, args.overwrite
    before_dict = collect_images(BEFORE_MASK_DIR)
    after_dict = collect_images(AFTER_MASK_DIR)

    before_keys = set(before_dict)
    after_keys = set(after_dict)
    common_keys = sorted(before_keys & after_keys)

    only_before = sorted(before_keys - after_keys)
    only_after = sorted(after_keys - before_keys)

    print(f"Before mask num : {len(before_dict)}")
    print(f"After mask num  : {len(after_dict)}")
    print(f"Matched num     : {len(common_keys)}")
    print(f"Only before num : {len(only_before)}")
    print(f"Only after num  : {len(only_after)}")

    if only_before:
        print("\n以下样本缺少 after mask：")
        for key in only_before[:20]:
            print(f"  {key}")
        if len(only_before) > 20:
            print(f"  ... 其余 {len(only_before) - 20} 个")

    if only_after:
        print("\n以下样本缺少 before mask：")
        for key in only_after[:20]:
            print(f"  {key}")
        if len(only_after) > 20:
            print(f"  ... 其余 {len(only_after) - 20} 个")

    if not common_keys:
        print("没有找到文件名匹配的 before/after mask。")
        return

    success_num = 0
    skipped_num = 0
    error_num = 0

    for key in tqdm(common_keys, desc="Generating binary change masks"):
        # 统一保存为 PNG，避免 JPEG 压缩破坏 0/255 标签值
        save_path = OUTPUT_DIR / f"{key}.png"

        if save_path.exists() and not OVERWRITE:
            skipped_num += 1
            continue

        try:
            change_ratio = generate_binary_change(
                before_path=before_dict[key],
                after_path=after_dict[key],
                save_path=save_path
            )

            success_num += 1

            # 如需逐张显示变化比例，可以取消下一行注释
            # print(f"{key}: change ratio = {change_ratio * 100:.2f}%")

        except Exception as error:
            error_num += 1
            print(f"\n[ERROR] {key}: {error}")

    print("\n处理完成")
    print(f"成功生成: {success_num}")
    print(f"跳过文件: {skipped_num}")
    print(f"处理失败: {error_num}")
    print(f"输出目录: {OUTPUT_DIR}")
    if error_num:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
