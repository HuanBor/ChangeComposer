import os
import json
import random
import argparse
from collections import Counter

import numpy as np

from changecomposer.data import synthesize_triplets_earthvl_multi_dataset_v2 as base


try:
    from tqdm import tqdm
except ImportError:
    tqdm = None


def iter_with_progress(items, desc, disable=False, interval=25):
    if tqdm is not None and not disable:
        return tqdm(items, desc=desc, unit="img", dynamic_ncols=True)

    total = len(items)

    def _iter():
        for idx, item in enumerate(items, start=1):
            if not disable and (idx == 1 or idx % interval == 0 or idx == total):
                print(f"[Progress] {desc}: {idx}/{total}")
            yield item

    return _iter()


def select_shard_items(input_items, num_shards, shard_index, strategy="round_robin"):
    indexed_items = list(enumerate(input_items))

    if num_shards <= 1:
        return indexed_items

    if strategy == "round_robin":
        return [
            (global_idx, item)
            for global_idx, item in indexed_items
            if global_idx % num_shards == shard_index
        ]

    if strategy == "contiguous":
        n = len(indexed_items)
        start = n * shard_index // num_shards
        end = n * (shard_index + 1) // num_shards
        return indexed_items[start:end]

    raise ValueError(f"Unknown shard strategy: {strategy}")


def make_parallel_sample_id(base_name, global_img_idx, variant_idx, shard_index, mode, used_ids):
    if mode == "global_index":
        return f"{base_name}_g{global_img_idx:07d}_v{variant_idx:02d}"

    if mode == "shard_prefix":
        raw_id = f"s{shard_index:03d}_{base_name}_v{variant_idx:02d}"
        if raw_id not in used_ids:
            used_ids.add(raw_id)
            return raw_id

        dup_idx = 1
        while True:
            new_id = f"s{shard_index:03d}_{base_name}_v{variant_idx:02d}_dup{dup_idx:02d}"
            if new_id not in used_ids:
                used_ids.add(new_id)
                return new_id
            dup_idx += 1

    if mode == "original_unsafe":
        return base.make_unique_sample_id(base_name, variant_idx, used_ids)

    raise ValueError(f"Unknown sample id mode: {mode}")


def shard_file_stem(shard_index, num_shards):
    return f"shard{shard_index:03d}of{num_shards:03d}"


def metadata_record_outputs_exist(record):
    paths = [
        record.get("before_path"),
        record.get("after_path"),
        record.get("change_path"),
    ]
    return all(path and os.path.exists(path) for path in paths)


def source_key_from_record(record):
    return record.get("source_mask_path") or str(record.get("global_image_index"))


def source_key_from_item(item):
    return item["path"]


def next_missing_variant_index(existing_variant_indexes):
    variant_idx = 0
    while variant_idx in existing_variant_indexes:
        variant_idx += 1
    return variant_idx


def load_existing_metadata_records(metadata_path):
    valid_records = []
    invalid_records = 0

    if not os.path.exists(metadata_path):
        return valid_records, invalid_records

    with open(metadata_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                invalid_records += 1
                continue

            if not metadata_record_outputs_exist(record):
                invalid_records += 1
                continue

            valid_records.append(record)

    return valid_records, invalid_records


def rewrite_metadata_records(metadata_path, records):
    with open(metadata_path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def add_existing_record_to_counters(
    record,
    global_type_counts,
    requested_atomic_hist,
    actual_atomic_hist,
    fallback_counter,
):
    requested = record.get("requested_num_atomic_changes")
    actual = record.get("actual_num_atomic_changes")

    if requested is not None:
        requested_atomic_hist[int(requested)] += 1
    if actual is not None:
        actual_atomic_hist[int(actual)] += 1
    if requested is not None and actual is not None and int(actual) < int(requested):
        fallback_counter[f"{int(requested)}->{int(actual)}"] += 1

    for change in record.get("atomic_changes", []):
        change_type = change.get("type")
        if change_type in global_type_counts:
            global_type_counts[change_type] += 1


def synthesize_dataset_shard(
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
    seed_stride=1000003,
    num_shards=1,
    shard_index=0,
    shard_strategy="round_robin",
    sample_id_mode="global_index",
    progress_interval=25,
    no_progress=False,
    flush_every=20,
    resume=False,
    resume_required_variants=None,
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
    base.configure_generation_policy(
        max_attribute_component_area_ratio=max_attribute_component_area_ratio,
        min_attribute_component_area=min_attribute_component_area,
        attribute_area_sample_power=attribute_area_sample_power,
        add_scale_min=add_scale_min,
        add_scale_max=add_scale_max,
        small_add_scale_min=small_add_scale_min,
        small_add_scale_max=small_add_scale_max,
        building_cluster_prob=building_cluster_prob,
        building_cluster_min_count=building_cluster_min_count,
        building_cluster_max_count=building_cluster_max_count,
    )

    shard_seed = int(seed + shard_index * seed_stride)
    random.seed(shard_seed)
    np.random.seed(shard_seed % (2 ** 32))

    base.ensure_dir(output_dir)

    before_dir = os.path.join(output_dir, "before")
    after_dir = os.path.join(output_dir, "after")
    change_dir = os.path.join(output_dir, "change")

    base.ensure_dir(before_dir)
    base.ensure_dir(after_dir)
    base.ensure_dir(change_dir)

    component_bank = base.load_component_bank(component_bank_jsonl)
    context_bank = base.load_context_bank(context_bank_json)
    transition_prior = base.load_transition_prior(transition_prior_json)

    input_items = base.collect_input_masks(
        loveda_mask_dir=loveda_mask_dir,
        earthvl_mask_dir=earthvl_mask_dir,
    )
    shard_items = select_shard_items(
        input_items=input_items,
        num_shards=num_shards,
        shard_index=shard_index,
        strategy=shard_strategy,
    )

    stem = shard_file_stem(shard_index, num_shards)
    metadata_path = os.path.join(output_dir, f"metadata_{stem}.jsonl")
    summary_path = os.path.join(output_dir, f"summary_{stem}.json")

    print(f"[Info] found_total_input_masks={len(input_items)}")
    print(f"[Info] shard={shard_index}/{num_shards}, shard_input_masks={len(shard_items)}")
    print(f"[Info] shard_strategy={shard_strategy}, sample_id_mode={sample_id_mode}")
    print(f"[Info] shard_seed={shard_seed}")
    print(f"[Info] component bank classes: { {k: len(v) for k, v in component_bank.items()} }")
    print(f"[Info] metadata={metadata_path}")
    if resume:
        print(f"[Info] resume enabled for shard metadata: {metadata_path}")

    global_type_counts = {t: 0 for t in base.CHANGE_TYPES}
    requested_atomic_hist = Counter()
    actual_atomic_hist = Counter()
    fallback_counter = Counter()
    source_dataset_counts = Counter()
    used_sample_ids = set()
    existing_records_by_source = {}
    counted_source_keys = set()

    total_saved_variants = 0
    total_failed_variants = 0
    skipped_invalid_images = 0
    skipped_existing_images = 0
    processed_images = 0
    resume_valid_records = 0
    resume_invalid_records = 0
    required_resume_variants = int(resume_required_variants or variants_min)

    if resume:
        existing_records, resume_invalid_records = load_existing_metadata_records(metadata_path)
        if existing_records or resume_invalid_records:
            rewrite_metadata_records(metadata_path, existing_records)

        for record in existing_records:
            source_key = source_key_from_record(record)
            existing_records_by_source.setdefault(source_key, []).append(record)
            if record.get("id") is not None:
                used_sample_ids.add(record["id"])
            add_existing_record_to_counters(
                record=record,
                global_type_counts=global_type_counts,
                requested_atomic_hist=requested_atomic_hist,
                actual_atomic_hist=actual_atomic_hist,
                fallback_counter=fallback_counter,
            )

            if source_key not in counted_source_keys:
                source_dataset_counts[record.get("source_dataset", "unknown")] += 1
                counted_source_keys.add(source_key)

        resume_valid_records = len(existing_records)
        total_saved_variants = resume_valid_records
        processed_images = len(counted_source_keys)
        print(
            f"[Info] resume loaded valid_records={resume_valid_records}, "
            f"ignored_invalid_or_missing_records={resume_invalid_records}, "
            f"known_processed_images={processed_images}, "
            f"required_variants_per_image={required_resume_variants}"
        )

    progress = iter_with_progress(
        shard_items,
        desc=f"{stem}",
        disable=no_progress,
        interval=progress_interval,
    )

    metadata_mode = "a" if resume else "w"
    with open(metadata_path, metadata_mode, encoding="utf-8") as fw:
        for local_img_idx, (global_img_idx, item) in enumerate(progress):
            img_path = item["path"]
            source_dataset = item["source_dataset"]
            source_key = source_key_from_item(item)
            existing_records = existing_records_by_source.get(source_key, [])
            existing_variant_indexes = {
                int(record["variant_index"])
                for record in existing_records
                if record.get("variant_index") is not None
            }

            if resume and len(existing_variant_indexes) >= required_resume_variants:
                skipped_existing_images += 1
                if tqdm is not None and hasattr(progress, "set_postfix"):
                    progress.set_postfix(
                        saved=total_saved_variants,
                        skipped=skipped_existing_images,
                        failed=total_failed_variants,
                        refresh=False,
                    )
                continue

            if source_key not in counted_source_keys:
                source_dataset_counts[source_dataset] += 1
                counted_source_keys.add(source_key)
                processed_images += 1

            base_name = os.path.splitext(os.path.basename(img_path))[0]

            before_rgb = base.load_rgb(img_path)
            before_id = base.mask_rgb_to_id(before_rgb)

            valid_ratio = float(np.isin(before_id, base.VALID_CLASS_IDS).sum() / before_id.size)
            if valid_ratio < 0.10:
                skipped_invalid_images += 1
                total_failed_variants += 1
                continue

            n_variants = random.randint(variants_min, variants_max)
            if resume and existing_variant_indexes:
                n_variants = max(n_variants, required_resume_variants, len(existing_variant_indexes))
                n_variants = min(n_variants, variants_max)

            generated_for_this_image = len(existing_variant_indexes)
            attempts = 0
            max_attempts = max(12, n_variants * 12)

            while generated_for_this_image < n_variants and attempts < max_attempts:
                attempts += 1

                requested_atomic_changes = base.sample_atomic_change_count(atomic_count_probs)
                requested_atomic_hist[requested_atomic_changes] += 1

                ok, actual_k, after_id, atomic_changes, atomic_prompts, local_counter = base.synthesize_with_fallback(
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

                variant_idx = next_missing_variant_index(existing_variant_indexes)
                sample_id = make_parallel_sample_id(
                    base_name=base_name,
                    global_img_idx=global_img_idx,
                    variant_idx=variant_idx,
                    shard_index=shard_index,
                    mode=sample_id_mode,
                    used_ids=used_sample_ids,
                )

                after_rgb = base.mask_id_to_rgb(after_id)
                change_rgb = base.build_change_rgb(before_id, after_id)
                combined_prompt = base.compose_combined_prompt(atomic_prompts)

                before_path = os.path.join(before_dir, sample_id + ".png")
                after_path = os.path.join(after_dir, sample_id + ".png")
                change_path = os.path.join(change_dir, sample_id + ".png")

                base.save_rgb(before_rgb, before_path)
                base.save_rgb(after_rgb, after_path)
                base.save_rgb(change_rgb, change_path)

                record = {
                    "id": sample_id,
                    "source_dataset": source_dataset,
                    "source_mask_path": img_path,
                    "source_image_id": base_name,
                    "global_image_index": int(global_img_idx),
                    "local_shard_image_index": int(local_img_idx),
                    "shard_index": int(shard_index),
                    "num_shards": int(num_shards),
                    "variant_index": int(variant_idx),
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
                existing_variant_indexes.add(variant_idx)

                if flush_every > 0 and total_saved_variants % flush_every == 0:
                    fw.flush()

            if tqdm is not None and hasattr(progress, "set_postfix"):
                progress.set_postfix(
                    saved=total_saved_variants,
                    failed=total_failed_variants,
                    refresh=False,
                )

    summary = {
        "saved_variants": total_saved_variants,
        "failed_variants": total_failed_variants,
        "processed_images": processed_images,
        "skipped_invalid_images": skipped_invalid_images,
        "skipped_existing_images": skipped_existing_images,
        "source_dataset_counts": dict(source_dataset_counts),
        "global_type_counts": global_type_counts,
        "requested_atomic_change_count_histogram": dict(requested_atomic_hist),
        "actual_atomic_change_count_histogram": dict(actual_atomic_hist),
        "fallback_counter": dict(fallback_counter),
        "variants_per_image_range": [variants_min, variants_max],
        "atomic_count_probs": atomic_count_probs,
        "op_weights": op_weights,
        "seed": seed,
        "shard_seed": shard_seed,
        "seed_stride": seed_stride,
        "num_shards": num_shards,
        "shard_index": shard_index,
        "shard_strategy": shard_strategy,
        "sample_id_mode": sample_id_mode,
        "resume": bool(resume),
        "resume_required_variants": required_resume_variants,
        "resume_valid_records": resume_valid_records,
        "resume_ignored_invalid_or_missing_records": resume_invalid_records,
        "generation_policy": {
            "max_attribute_component_area_ratio": base.MAX_ATTRIBUTE_COMPONENT_AREA_RATIO,
            "min_attribute_component_area": base.MIN_ATTRIBUTE_COMPONENT_AREA,
            "attribute_area_sample_power": base.ATTRIBUTE_AREA_SAMPLE_POWER,
            "add_scale_range": list(base.ADD_SCALE_RANGE),
            "small_add_scale_range": list(base.SMALL_ADD_SCALE_RANGE),
            "building_cluster_prob": base.BUILDING_CLUSTER_PROB,
            "building_cluster_count_range": list(base.BUILDING_CLUSTER_COUNT_RANGE),
        },
        "total_input_masks": len(input_items),
        "shard_input_masks": len(shard_items),
        "metadata_path": metadata_path,
        "summary_path": summary_path,
        "class_space": {
            int(k): {
                "name": v["name"],
                "color": v["color"],
            }
            for k, v in base.CLASS_INFO.items()
        },
        "note": (
            "This is a sharded runner. Each shard writes its own metadata and summary file. "
            "Image files are written into shared before/after/change folders with parallel-safe IDs."
        ),
    }

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"[Done] shard={shard_index}/{num_shards}")
    print(f"[Done] saved_variants={total_saved_variants}")
    print(f"[Done] failed_variants={total_failed_variants}")
    print(f"[Done] skipped_existing_images={skipped_existing_images}")
    print(f"[Done] metadata={metadata_path}")
    print(f"[Done] summary={summary_path}")


def add_counter_dict(dst, src):
    for k, v in src.items():
        dst[k] += v


def merge_shard_outputs(output_dir, num_shards):
    metadata_out = os.path.join(output_dir, "metadata.jsonl")
    summary_out = os.path.join(output_dir, "summary.json")

    saved_variants = 0
    failed_variants = 0
    processed_images = 0
    skipped_invalid_images = 0
    skipped_existing_images = 0
    total_input_masks = None
    shard_input_masks = 0
    missing_shards = []
    merged_metadata_files = []

    global_type_counts = Counter()
    requested_atomic_hist = Counter()
    actual_atomic_hist = Counter()
    fallback_counter = Counter()
    source_dataset_counts = Counter()
    shard_summaries = []

    with open(metadata_out, "w", encoding="utf-8") as fw:
        for shard_index in range(num_shards):
            stem = shard_file_stem(shard_index, num_shards)
            metadata_path = os.path.join(output_dir, f"metadata_{stem}.jsonl")
            summary_path = os.path.join(output_dir, f"summary_{stem}.json")

            if not os.path.exists(metadata_path) or not os.path.exists(summary_path):
                missing_shards.append(shard_index)
                continue

            merged_metadata_files.append(metadata_path)
            with open(metadata_path, "r", encoding="utf-8") as fr:
                for line in fr:
                    fw.write(line)

            with open(summary_path, "r", encoding="utf-8") as f:
                summary = json.load(f)

            shard_summaries.append(summary_path)
            saved_variants += int(summary.get("saved_variants", 0))
            failed_variants += int(summary.get("failed_variants", 0))
            processed_images += int(summary.get("processed_images", 0))
            skipped_invalid_images += int(summary.get("skipped_invalid_images", 0))
            skipped_existing_images += int(summary.get("skipped_existing_images", 0))
            shard_input_masks += int(summary.get("shard_input_masks", 0))

            if total_input_masks is None:
                total_input_masks = summary.get("total_input_masks", None)

            add_counter_dict(global_type_counts, summary.get("global_type_counts", {}))
            add_counter_dict(requested_atomic_hist, summary.get("requested_atomic_change_count_histogram", {}))
            add_counter_dict(actual_atomic_hist, summary.get("actual_atomic_change_count_histogram", {}))
            add_counter_dict(fallback_counter, summary.get("fallback_counter", {}))
            add_counter_dict(source_dataset_counts, summary.get("source_dataset_counts", {}))

    merged_summary = {
        "saved_variants": saved_variants,
        "failed_variants": failed_variants,
        "processed_images": processed_images,
        "skipped_invalid_images": skipped_invalid_images,
        "skipped_existing_images": skipped_existing_images,
        "source_dataset_counts": dict(source_dataset_counts),
        "global_type_counts": dict(global_type_counts),
        "requested_atomic_change_count_histogram": dict(requested_atomic_hist),
        "actual_atomic_change_count_histogram": dict(actual_atomic_hist),
        "fallback_counter": dict(fallback_counter),
        "num_shards": num_shards,
        "total_input_masks": total_input_masks,
        "merged_shard_input_masks": shard_input_masks,
        "missing_shards": missing_shards,
        "metadata_path": metadata_out,
        "summary_path": summary_out,
        "merged_metadata_files": merged_metadata_files,
        "shard_summaries": shard_summaries,
        "class_space": {
            int(k): {
                "name": v["name"],
                "color": v["color"],
            }
            for k, v in base.CLASS_INFO.items()
        },
    }

    with open(summary_out, "w", encoding="utf-8") as f:
        json.dump(merged_summary, f, ensure_ascii=False, indent=2)

    print(f"[Done] merged_metadata={metadata_out}")
    print(f"[Done] merged_summary={summary_out}")
    if missing_shards:
        print(f"[Warning] missing_shards={missing_shards}")


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--loveda_mask_dir", type=str, default=None)
    parser.add_argument("--earthvl_mask_dir", type=str, default=None)
    parser.add_argument("--component_bank_jsonl", type=str, default=None)
    parser.add_argument("--context_bank_json", type=str, default=None)
    parser.add_argument("--transition_prior_json", type=str, default=None)
    parser.add_argument("--output_dir", type=str, required=True)

    parser.add_argument("--variants_min", type=int, default=2)
    parser.add_argument("--variants_max", type=int, default=3)
    parser.add_argument("--min_component_area", type=int, default=48)
    parser.add_argument("--overlap_buffer", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seed_stride", type=int, default=1000003)

    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--shard_index", type=int, default=0)
    parser.add_argument("--shard_strategy", type=str, default="round_robin", choices=["round_robin", "contiguous"])
    parser.add_argument(
        "--sample_id_mode",
        type=str,
        default="global_index",
        choices=["global_index", "shard_prefix", "original_unsafe"],
        help="Use global_index for safe shared output dirs. original_unsafe preserves old names but can collide across shards.",
    )

    parser.add_argument("--progress_interval", type=int, default=25)
    parser.add_argument("--no_progress", action="store_true")
    parser.add_argument("--flush_every", type=int, default=20)
    parser.add_argument("--merge_shards_only", action="store_true")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Append to existing shard metadata and skip source images that already have enough valid variants.",
    )
    parser.add_argument(
        "--resume_required_variants",
        type=int,
        default=None,
        help="Variants required before an image is skipped in --resume mode. Default: variants_min.",
    )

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
        help="Format: '1:0.25,2:0.30,3:0.30,4:0.15'",
    )
    parser.add_argument(
        "--op_weights",
        type=str,
        default="attribute_change:0.4,add:0.2,delete:0.2,expand:0.1,reduce:0.1",
        help="Format: 'attribute_change:0.4,add:0.2,delete:0.2,expand:0.1,reduce:0.1'",
    )

    return parser.parse_args()


def validate_args(args):
    if args.num_shards <= 0:
        raise ValueError("--num_shards must be > 0")
    if args.shard_index < 0 or args.shard_index >= args.num_shards:
        raise ValueError("--shard_index must satisfy 0 <= shard_index < num_shards")
    if args.variants_min <= 0 or args.variants_max < args.variants_min:
        raise ValueError("--variants_min/--variants_max are invalid")
    if args.resume_required_variants is not None:
        if args.resume_required_variants <= 0:
            raise ValueError("--resume_required_variants must be positive")
        if args.resume_required_variants > args.variants_max:
            raise ValueError("--resume_required_variants must be <= --variants_max")
    if args.merge_shards_only:
        return

    required = [
        "component_bank_jsonl",
        "context_bank_json",
        "transition_prior_json",
    ]
    missing = [name for name in required if getattr(args, name) is None]
    if missing:
        raise ValueError(f"Missing required args: {missing}")

    if args.loveda_mask_dir is None and args.earthvl_mask_dir is None:
        raise ValueError("At least one of --loveda_mask_dir or --earthvl_mask_dir must be provided")


if __name__ == "__main__":
    args = parse_args()
    validate_args(args)

    if args.merge_shards_only:
        merge_shard_outputs(
            output_dir=args.output_dir,
            num_shards=args.num_shards,
        )
    else:
        atomic_count_probs = base.parse_atomic_count_probs(args.atomic_count_probs)
        op_weights = base.parse_op_weights(args.op_weights)

        synthesize_dataset_shard(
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
            seed_stride=args.seed_stride,
            num_shards=args.num_shards,
            shard_index=args.shard_index,
            shard_strategy=args.shard_strategy,
            sample_id_mode=args.sample_id_mode,
            progress_interval=args.progress_interval,
            no_progress=args.no_progress,
            flush_every=args.flush_every,
            resume=args.resume,
            resume_required_variants=args.resume_required_variants,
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
