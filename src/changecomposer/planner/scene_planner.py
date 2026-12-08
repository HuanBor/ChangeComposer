import os
import re
import json
import time
import base64
import hashlib
import argparse
import threading
from pathlib import Path
from typing import List, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed

from PIL import Image
from tqdm import tqdm
from openai import OpenAI


# =========================================================
# Qwen / DashScope OpenAI-compatible config
# =========================================================
DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_MODEL = "qwen3.7-plus"

WRITE_LOCK = threading.Lock()


# =========================================================
# Prompt
# =========================================================
SYSTEM_PROMPT = """You are a remote sensing semantic mask editing instruction generator.

You will be given one semantic segmentation mask image. The mask uses the EarthVL color palette. You must understand the spatial layout and the land-cover categories represented by different colors, then generate one reasonable and diverse layout editing instruction for this mask.

Color palette:
- black (0, 0, 0): no_data
- white (255, 255, 255): background
- red (255, 0, 0): building
- yellow (255, 255, 0): road
- blue (0, 0, 255): water
- light purple (204, 179, 224): barren
- green (0, 255, 0): forest
- peach/orange (255, 192, 128): agriculture
- purple (153, 0, 153): playground

Your task:
Generate a reasonable mask editing instruction that describes 2 to 4 atomic layout changes. The instruction should be suitable for training a mask editing model. Each atomic change should clearly mention:
1. the operation type,
2. the land-cover category being changed,
3. the target land-cover category or neighboring host category when needed,
4. the approximate location,
5. the approximate size when adding a new region.

Use only the following location words:
upper-left, upper, upper-right, left, center, right, lower-left, lower, lower-right.

Use only the following land-cover category words:
background, building, road, water, barren, forest, agriculture, playground.

Use only the following instruction styles:

For attribute change:
Change the [source class] region in the [location] area into [target class].

For adding a new region:
Add a small [target class] region in the [location] [host class] area.
Add a medium [target class] region in the [location] [host class] area.
Add a large [target class] region in the [location] [host class] area.
Add a cluster of [number] [target class] regions in the [location] [host class] area.

For deleting a region:
Remove the [source class] region in the [location] area and fill it with [target class].

For local expansion:
Locally expand part of the [source class] region in the [location] area into the neighboring [host class] area.

For local shrinkage:
Locally shrink part of the [source class] region in the [location] area and convert the removed part into [target class].

Important plausibility rules:
- Do not edit no_data regions.
- Do not create changes in extremely tiny, scattered, or noisy regions.
- Do not change thin roads into buildings, playgrounds, forests, or agriculture.
- Do not add buildings directly on water.
- Do not add roads directly inside water unless the existing context clearly suggests a bridge-like road connection.
- Do not add playgrounds on water.
- Do not add buildings in the middle of large water regions.
- Buildings are usually added on background, barren, or agriculture areas.
- Roads are usually expanded into neighboring background or barren areas, and should remain strip-like.
- Forest and agriculture can reasonably convert into each other, or be partially converted into barren/background/building when the region is large enough.
- Water can reasonably expand into neighboring barren/background/agriculture/forest areas, or shrink into barren/background/agriculture/forest.
- Playground is usually added on background, barren, or agriculture areas.
- Deletion should fill the removed object with its surrounding dominant land-cover type.
- Expansion and shrinkage should only affect a local part of an existing region, not the whole image.
- Keep the changed area moderate. Avoid editing most of the mask.
- The changes should be spatially coherent and visually plausible.
- Different atomic changes may use the same operation type if this is reasonable.
- Try to make the instruction diverse and rich, but do not force unreasonable changes.

Output format:
Return only one English editing instruction. Do not include explanations, analysis, JSON, bullet points, markdown, or extra text.

If there is only one atomic change, use:
[Atomic instruction] Keep all other regions unchanged.

If there are multiple atomic changes, use exactly this format:
Edit the layout as follows: (1) [Atomic instruction] (2) [Atomic instruction] Keep all other regions unchanged.

For three or four atomic changes, continue the numbering:
Edit the layout as follows: (1) [Atomic instruction] (2) [Atomic instruction] (3) [Atomic instruction] Keep all other regions unchanged.
Edit the layout as follows: (1) [Atomic instruction] (2) [Atomic instruction] (3) [Atomic instruction] (4) [Atomic instruction] Keep all other regions unchanged.

The final instruction must be concise, grammatically correct, and consistent with the examples above.
"""


USER_PROMPT = """Please generate one reasonable and diverse mask editing instruction for this EarthVL semantic mask image. Return only the final instruction."""


# =========================================================
# File helpers
# =========================================================
def list_image_files(input_dir: str) -> List[Path]:
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    input_dir = Path(input_dir)
    return sorted([p for p in input_dir.rglob("*") if p.suffix.lower() in exts])


def make_safe_temp_name(image_path: Path) -> str:
    """
    避免递归目录中同名图片在临时目录里互相覆盖。
    """
    h = hashlib.md5(str(image_path).encode("utf-8")).hexdigest()[:10]
    return f"{image_path.stem}_{h}.png"


def ensure_rgb_and_maybe_resize(
    image_path: Path,
    temp_dir: Path,
    max_side: int = 768,
    max_bytes: int = 5 * 1024 * 1024,
) -> Path:
    """
    将 mask 转成 RGB PNG，并按最长边缩放。
    语义 mask 必须使用 NEAREST 缩放，避免颜色插值产生新颜色。
    """
    temp_dir.mkdir(parents=True, exist_ok=True)

    img = Image.open(image_path).convert("RGB")
    w, h = img.size

    scale = min(1.0, float(max_side) / float(max(w, h)))
    if scale < 1.0:
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        img = img.resize((new_w, new_h), Image.Resampling.NEAREST)

    out_path = temp_dir / make_safe_temp_name(image_path)
    img.save(out_path, format="PNG", optimize=True)

    while out_path.stat().st_size > max_bytes:
        img = Image.open(out_path).convert("RGB")
        w, h = img.size

        new_w = max(1, int(w * 0.85))
        new_h = max(1, int(h * 0.85))
        img = img.resize((new_w, new_h), Image.Resampling.NEAREST)
        img.save(out_path, format="PNG", optimize=True)

        if max(new_w, new_h) <= 512:
            break

    return out_path


def image_to_data_url(image_path: Path) -> str:
    suffix = image_path.suffix.lower()
    mime = "image/jpeg" if suffix in [".jpg", ".jpeg"] else "image/png"

    with open(image_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")

    return f"data:{mime};base64,{b64}"


def load_done_paths(output_jsonl: Path) -> set:
    """
    支持断点续跑：如果 jsonl 里已有某张图，则跳过。
    """
    done = set()

    if not output_jsonl.exists():
        return done

    with open(output_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            try:
                rec = json.loads(line)
                if "image_path" in rec:
                    done.add(rec["image_path"])
            except Exception:
                continue

    return done


# =========================================================
# Output cleaning / validation
# =========================================================
def clean_instruction(text: str) -> str:
    if text is None:
        return ""

    text = text.strip()

    text = text.replace("```text", "").replace("```", "").strip()

    lines = [x.strip() for x in text.splitlines() if x.strip()]
    text = " ".join(lines)

    text = text.strip("\"'“”‘’")
    text = re.sub(r"\s+", " ", text).strip()

    return text


def is_instruction_format_reasonable(text: str) -> bool:
    """
    轻量检查，避免保存解释性输出。
    不做过严检查，避免误删可用指令。
    """
    if not text:
        return False

    lower = text.lower()

    if "keep all other regions unchanged" not in lower:
        return False

    bad_markers = [
        "json",
        "analysis",
        "explanation",
        "the image shows",
        "i can see",
        "based on",
        "here is",
        "bullet",
        "```",
    ]

    if any(x in lower for x in bad_markers):
        return False

    valid_starts = (
        "edit the layout as follows:",
        "change the ",
        "add a ",
        "add a cluster",
        "remove the ",
        "locally expand",
        "locally shrink",
    )

    if not lower.startswith(valid_starts):
        return False

    return True


# =========================================================
# API call
# =========================================================
def call_qwen_vl(
    client: OpenAI,
    model: str,
    image_path: Path,
    temperature: float = 0.8,
    max_tokens: int = 180,
    max_retries: int = 5,
    retry_sleep: float = 2.0,
) -> str:
    data_url = image_to_data_url(image_path)
    full_prompt = SYSTEM_PROMPT + "\n\n" + USER_PROMPT

    last_err = None

    for attempt in range(max_retries):
        try:
            completion = client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": data_url
                                },
                            },
                            {
                                "type": "text",
                                "text": full_prompt,
                            },
                        ],
                    },
                ],
                temperature=temperature,
                max_tokens=max_tokens,
            )

            text = completion.choices[0].message.content
            return clean_instruction(text)

        except Exception as e:
            last_err = e
            wait = retry_sleep * (attempt + 1)
            print(
                f"[Warn] API call failed, "
                f"attempt={attempt + 1}/{max_retries}, "
                f"sleep={wait:.1f}s, error={e}"
            )
            time.sleep(wait)

    raise RuntimeError(
        f"API call failed after {max_retries} retries. Last error: {last_err}"
    )


def process_one_image(
    img_path: Path,
    temp_dir: Path,
    client: OpenAI,
    model: str,
    temperature: float,
    max_tokens: int,
    max_side: int,
    save_invalid: bool,
):
    prepared_img_path = ensure_rgb_and_maybe_resize(
        image_path=img_path,
        temp_dir=temp_dir,
        max_side=max_side,
    )

    instruction = call_qwen_vl(
        client=client,
        model=model,
        image_path=prepared_img_path,
        temperature=temperature,
        max_tokens=max_tokens,
    )

    is_valid = is_instruction_format_reasonable(instruction)

    if not is_valid and not save_invalid:
        return None

    record = {
        "id": img_path.stem,
        "image_path": str(img_path),
        "instruction": instruction,
        "combined_prompt": instruction,
        "model": model,
        "valid_format": bool(is_valid),
        "request_settings": {
            "temperature": temperature,
            "max_tokens": max_tokens,
            "max_side": max_side,
            "prompt_sha256": hashlib.sha256((SYSTEM_PROMPT + "\n\n" + USER_PROMPT).encode()).hexdigest(),
        },
    }

    return record


# =========================================================
# Main
# =========================================================
def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input_dir",
        type=str,
        required=True,
        help="Directory containing EarthVL-style mask images."
    )
    parser.add_argument(
        "--output_jsonl",
        type=str,
        required=True,
        help="Output jsonl path."
    )
    parser.add_argument(
        "--api_key",
        type=str,
        default=None,
        help="API key. If None, use DASHSCOPE_API_KEY environment variable."
    )
    parser.add_argument(
        "--base_url",
        type=str,
        default=DEFAULT_BASE_URL,
        help="OpenAI-compatible base url."
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help="Qwen vision model name."
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help="Number of concurrent API calls. Start from 4. Use 8 only if rate limit allows."
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.8,
        help="Higher temperature gives more diverse instructions."
    )
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=180,
        help="Max output tokens. 128-180 is usually enough for one instruction."
    )
    parser.add_argument(
        "--max_side",
        type=int,
        default=768,
        help="Resize image so that the longest side is no larger than this value."
    )
    parser.add_argument(
        "--max_images",
        type=int,
        default=-1,
        help="For debugging. -1 means process all images."
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="If set, overwrite output jsonl and regenerate all."
    )
    parser.add_argument(
        "--save_invalid",
        action="store_true",
        help="If set, also save responses that fail simple format validation."
    )

    return parser.parse_args()


def main():
    args = parse_args()

    api_key = args.api_key or os.environ.get("DASHSCOPE_API_KEY", None)
    if not api_key:
        raise ValueError(
            "API key is missing. Please set DASHSCOPE_API_KEY or pass --api_key."
        )

    input_dir = Path(args.input_dir)
    output_jsonl = Path(args.output_jsonl)
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)

    temp_dir = output_jsonl.parent / "_tmp_qwen_mask_images"
    temp_dir.mkdir(parents=True, exist_ok=True)

    image_paths = list_image_files(str(input_dir))

    if args.max_images > 0:
        image_paths = image_paths[:args.max_images]

    if args.overwrite and output_jsonl.exists():
        output_jsonl.unlink()

    done_paths = load_done_paths(output_jsonl)
    image_paths = [p for p in image_paths if str(p) not in done_paths]

    print(f"[Info] Remaining images: {len(image_paths)}")
    print(f"[Info] Output jsonl: {output_jsonl}")
    print(f"[Info] Model: {args.model}")
    print(f"[Info] Workers: {args.num_workers}")
    print(f"[Info] max_side: {args.max_side}")
    print(f"[Info] max_tokens: {args.max_tokens}")
    print(f"[Info] temperature: {args.temperature}")

    client = OpenAI(
        api_key=api_key,
        base_url=args.base_url,
    )

    num_success = 0
    num_failed = 0
    num_invalid = 0

    with ThreadPoolExecutor(max_workers=args.num_workers) as executor:
        future_to_path = {}

        for img_path in image_paths:
            future = executor.submit(
                process_one_image,
                img_path,
                temp_dir,
                client,
                args.model,
                args.temperature,
                args.max_tokens,
                args.max_side,
                args.save_invalid,
            )
            future_to_path[future] = img_path

        with open(output_jsonl, "a", encoding="utf-8") as fw:
            for future in tqdm(as_completed(future_to_path), total=len(future_to_path), desc="Generating instructions"):
                img_path = future_to_path[future]

                try:
                    record = future.result()

                    if record is None:
                        num_failed += 1
                        continue

                    if not record["valid_format"]:
                        num_invalid += 1
                        print(f"\n[Warn] Invalid format but saved: {img_path}")
                        print(f"[Warn] Response: {record['instruction']}")

                    with WRITE_LOCK:
                        fw.write(json.dumps(record, ensure_ascii=False) + "\n")
                        fw.flush()

                    num_success += 1

                except Exception as e:
                    num_failed += 1
                    print(f"\n[Error] Failed image: {img_path}")
                    print(f"[Error] {e}")

    print("\n[Done]")
    print(f"success: {num_success}")
    print(f"failed : {num_failed}")
    print(f"invalid: {num_invalid}")
    print(f"output : {output_jsonl}")


if __name__ == "__main__":
    main()
