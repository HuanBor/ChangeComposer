"""Offline checks of geometry, attention isolation, replay and portable model paths."""
import argparse
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

from changecomposer.cli import build_command, read_config
from changecomposer.inference.consistency import build_reference_attention_mask, read_change_nonchange_tokens
from changecomposer.inference.pipeline import EARTHVL_PALETTE, repair_edited_mask, standardize_input_mask, save_change_map, save_binary_change_map
from changecomposer.planner.scene_planner import call_qwen_vl, is_instruction_format_reasonable
from changecomposer.data.convert_ids_to_rgb import convert, PALETTE


class CoreTests(unittest.TestCase):
    def test_binary_labels_preserve_change_into_white_background(self):
        before = np.array([[2, 1], [1, 2]], dtype=np.uint8)
        after = np.array([[1, 1], [2, 2]], dtype=np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            save_change_map(root / "color.png", before, after)
            save_binary_change_map(root / "binary.png", before, after)
            color = np.asarray(Image.open(root / "color.png"))
            binary = np.asarray(Image.open(root / "binary.png"))
            np.testing.assert_array_equal(color[0, 0], [255, 255, 255])
            np.testing.assert_array_equal(binary, [[255, 0], [255, 0]])

    def test_id_conversion_and_unknown_class_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ids = np.arange(9, dtype=np.uint8).reshape(3, 3)
            Image.fromarray(ids).save(root / "ids.png")
            convert(root / "ids.png", root / "rgb.png", "earthvl")
            np.testing.assert_array_equal(np.asarray(Image.open(root / "rgb.png")), PALETTE[ids])
            with self.assertRaises(ValueError):
                convert(root / "ids.png", root / "invalid.png", "loveda")
            self.assertFalse((root / "invalid.png").exists())

    def test_sharded_checkpoint_symlink_keeps_filename(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "blob").write_bytes(b"x")
            shard = root / "model-00001-of-00004.safetensors"
            shard.symlink_to(root / "blob")
            config = root / "models.json"
            config.write_text(json.dumps({"paths": {"text_encoder": shard.name}}))
            self.assertEqual(read_config(config)["paths"]["text_encoder"], str(shard))

    def test_generation_overrides_and_stage_adapters(self):
        config = {"paths": {"maskedit_lora": "edit", "mask2image_lora": "image"},
                  "inference": {"infer_steps": 50}}
        args = SimpleNamespace(command="maskedit", num_processes=1)
        cmd = build_command(args, ["--infer_steps", "3"], config)
        self.assertEqual(cmd.count("--infer_steps"), 1)
        self.assertEqual(cmd[cmd.index("--lora_weight") + 1], "edit")
        args.command = "train"
        cmd = build_command(args, ["--max_train_steps", "1"], config)
        self.assertNotIn("--max_train_epochs", cmd)
        self.assertIn("musubi_tuner.networks.lora_flux_2", cmd)

    def test_palette_repair_preserves_coherent_edit(self):
        before = np.ones((32, 32), np.uint8)
        after = before.copy()
        after[8:24, 8:24] = 2
        # Small decoder color errors should become exact palette values.
        rgb = EARTHVL_PALETTE[after].astype(np.int16)
        rgb[8:24, 8:24] += np.array([-3, 2, 2])
        args = argparse.Namespace(repair_confidence_distance=24., repair_ambiguity_margin=5.,
            repair_change_min_advantage=4., repair_spatial_radius=2, repair_spatial_iterations=2,
            repair_spatial_min_support=.60, repair_spatial_color_tolerance=8.)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "raw.png"
            Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).save(path)
            out, labels, report = repair_edited_mask(path, before, args)
        np.testing.assert_array_equal(labels, after)
        np.testing.assert_array_equal(out, EARTHVL_PALETTE[after])
        self.assertEqual(report["final_change_pixels"], 256)

    def test_change_gating_blocks_reference_leakage(self):
        keep = torch.tensor([[[True, False], [True, True]]])
        bias = build_reference_attention_mask(keep, 2, 4, [4, 4], [(2, 2), (2, 2)], .5,
                                              torch.device("cpu"), torch.float32)[0, 0]
        # [text:0..1, generated:2..5, mask:6..9, reference:10..13]
        self.assertTrue(torch.isneginf(bias[3, 10:14]).all())  # changed target reads no reference
        self.assertTrue(torch.isneginf(bias[2:6, 11]).all())  # changed reference contributes nowhere
        self.assertAlmostEqual(bias[2, 10].item(), math.log(.5), places=6)
        self.assertTrue(torch.isneginf(bias[:2, 10:14]).all())
        zero = build_reference_attention_mask(keep, 2, 4, [4, 4], [(2, 2), (2, 2)], 0.,
                                              torch.device("cpu"), torch.float32)
        self.assertTrue(torch.isneginf(zero[0, 0, 2:6, 10:14]).all())
        self.assertFalse(torch.isnan(zero).any())

    def test_any_changed_pixel_marks_token_changed(self):
        before = np.full((32, 32, 3), 255, np.uint8)
        after = before.copy()
        after[0, 0] = [255, 0, 0]
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a.png", Path(tmp) / "b.png"
            Image.fromarray(before).save(a)
            Image.fromarray(after).save(b)
            keep = read_change_nonchange_tokens(str(a), str(b), 32, 32, 2, 2, 0)
            self.assertEqual(keep.tolist(), [[False, True], [True, True]])

    def test_planner_request_and_freeze_contract(self):
        seen = {}
        text = 'Edit the layout as follows: (1) Add a small building region in the center background area. (2) Change the forest region in the upper area into agriculture. Keep all other regions unchanged.'
        def create(**kwargs):
            seen.update(kwargs)
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "mask.png"
            Image.fromarray(np.full((8, 8, 3), 255, np.uint8)).save(p)
            result = call_qwen_vl(client, "test", p, temperature=.8, max_tokens=400)
        self.assertEqual(result, text)
        self.assertTrue(is_instruction_format_reasonable(result))
        self.assertEqual(seen["max_tokens"], 400)
        self.assertEqual(seen["messages"][0]["content"][0]["type"], "image_url")
        self.assertNotIn("seed", seen)


if __name__ == "__main__":
    unittest.main()
