"""Verify public artifact contents, model names and export failure behavior."""
import contextlib
import hashlib
import importlib.util
import io
import json
import struct
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PACKAGER = load_script("prepare_release")
EXPORTER = load_script("export_weights")


class ReleaseTests(unittest.TestCase):
    def test_public_weight_names_match_configuration_and_manifest(self):
        config = json.loads((ROOT / "configs/models.json").read_text())
        manifest = json.loads((ROOT / "docs/weight_manifest.json").read_text())
        self.assertEqual(Path(config["paths"]["maskedit_lora"]).name, "maskedit_1024.safetensors")
        self.assertEqual({item["filename"] for item in manifest}, set(EXPORTER.FILES))
        for name in ["README.md", "README.zh-CN.md", "docs/MODEL_CARD.md", "docs/WEIGHTS.md"]:
            self.assertIn("maskedit_1024.safetensors", (ROOT / name).read_text())

    def test_archive_selection_keeps_source_and_excludes_private_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = ["src/changecomposer/data/tool.py", "docs/guide.md", "docs/source_manifest.json",
                     "docs/debug.log", "src/__pycache__/cache.py", "src/package.egg-info/metadata.txt",
                     "outputs/sample.png", "reports/result.json", "weights/changecomposer/model.safetensors",
                     "configs/models.local.json"]
            for name in PACKAGER.ROOT_FILES + ("configs/models.json",) + tuple(files):
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("example\n")
            with patch.object(PACKAGER, "ROOT", root):
                selected = {str(p.relative_to(root)) for p in PACKAGER.release_files()}
            self.assertIn("src/changecomposer/data/tool.py", selected)
            self.assertIn("LICENSE", selected)
            self.assertIn("CITATION.cff", selected)
            self.assertIn("weights/README.md", selected)
            self.assertTrue(set(files[2:]).isdisjoint(selected))

    def test_credential_scan_aborts_before_creating_an_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "guide.md"
            secret = "hf_" + "a" * 32
            source.write_text(secret)
            output = root / "release/source.zip"
            error = io.StringIO()
            with patch.object(PACKAGER, "ROOT", root), patch.object(PACKAGER, "release_files", return_value=[source]), \
                 patch.object(sys, "argv", ["prepare_release.py", "--output", str(output)]), \
                 contextlib.redirect_stderr(error), self.assertRaises(SystemExit):
                PACKAGER.main()
            self.assertFalse(output.exists())
            self.assertNotIn(secret, error.getvalue())
            self.assertIn("Possible credential", error.getvalue())

    def test_private_machine_path_and_source_symlink_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "guide.md"
            source.write_text("/mnt/" + "sdd/test-user/checkpoint")
            with patch.object(PACKAGER, "ROOT", root):
                with self.assertRaisesRegex(ValueError, "Private machine path"):
                    PACKAGER.validate_file(source)
                alias = root / "alias.md"
                alias.symlink_to(source)
                with self.assertRaisesRegex(ValueError, "must not be symlinks"):
                    PACKAGER.validate_file(alias)

    def test_export_writes_public_names_and_matching_checksums(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            weights = root / "weights"
            weights.mkdir()
            header = json.dumps({"__metadata__": {"ss_network_dim": "64"},
                "value": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
            header += b" " * (-len(header) % 8)
            payload = struct.pack("<Q", len(header)) + header + struct.pack("<f", 1.0)
            for name in EXPORTER.FILES:
                (weights / name).write_bytes(payload)
            output = root / "export"
            result = subprocess.run([sys.executable, str(ROOT / "scripts/export_weights.py"),
                "--weights-dir", str(weights), "--output", str(output)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            checksums = json.loads((output / "checksums.json").read_text())
            self.assertEqual({x["filename"] for x in checksums}, set(EXPORTER.FILES))
            for item in checksums:
                self.assertEqual(item["sha256"], hashlib.sha256(payload).hexdigest())
                self.assertEqual((output / item["filename"]).read_bytes(), payload)
            self.assertTrue((output / "LICENSE-FLUX-base-9B.md").is_file())
            self.assertTrue((output / "README.md").is_file())

    def test_export_refuses_the_input_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = subprocess.run([sys.executable, str(ROOT / "scripts/export_weights.py"),
                "--weights-dir", tmp, "--output", tmp, "--overwrite"], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("must differ", result.stderr)

    def test_source_archive_contains_valid_hashes_and_entrypoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "source.zip"
            result = subprocess.run([sys.executable, str(ROOT / "scripts/prepare_release.py"),
                "--output", str(output)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            with zipfile.ZipFile(output) as archive:
                names = archive.namelist()
                for name in ["cc.py", "LICENSE", "NOTICE.md", "CITATION.cff", "docs/assets/framework.png", "examples/plans.jsonl"]:
                    self.assertIn("ChangeComposer/" + name, names)
                self.assertFalse(any(name.endswith((".safetensors", ".log")) for name in names))
                self.assertFalse(any("/reports/" in name or "/outputs/" in name for name in names))
                for line in archive.read("ChangeComposer/SHA256SUMS").decode().splitlines():
                    digest, name = line.split("  ", 1)
                    self.assertEqual(hashlib.sha256(archive.read("ChangeComposer/" + name)).hexdigest(), digest)
                archive.extractall(Path(tmp) / "checkout")
            checkout = Path(tmp) / "checkout/ChangeComposer"
            probe = subprocess.run([sys.executable, "cc.py", "pipeline", "--plan-jsonl", "examples/plans.jsonl",
                "--save_path", "outputs/probe", "--dry-run"], cwd=checkout, capture_output=True, text=True)
            self.assertEqual(probe.returncode, 0, probe.stderr)
            self.assertIn("maskedit_1024.safetensors", probe.stdout)
            self.assertFalse((checkout / "outputs/probe").exists())


if __name__ == "__main__":
    unittest.main()
