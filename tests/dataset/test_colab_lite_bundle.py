"""Unit tests for VietNote-Lite Colab notebook generation and bundle packer."""

import ast
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from gipbench.core.paths import REPO


class TestColabLiteBundle(unittest.TestCase):
    def test_notebook_valid_json_and_python_syntax(self):
        nb_path = REPO / "scripts/colab/vietnote_lite_colab.ipynb"
        self.assertTrue(nb_path.is_file(), f"Missing {nb_path}")
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb.get("nbformat"), 4)
        self.assertEqual((nb.get("metadata") or {}).get("accelerator"), "GPU")
        code_cells = [c for c in nb.get("cells") or [] if c.get("cell_type") == "code"]
        self.assertGreaterEqual(len(code_cells), 6)
        for idx, cell in enumerate(code_cells):
            src = "".join(cell.get("source") or [])
            ast.parse(src, filename=f"colab_cell_{idx}")

    def test_pack_dry_run_includes_model_and_excludes_bench_audio(self):
        with tempfile.TemporaryDirectory() as td:
            r = subprocess.run(
                [
                    sys.executable,
                    str(REPO / "scripts/colab/pack_vietnote_lite_colab.py"),
                    "--out",
                    td,
                    "--dry-run",
                ],
                cwd=str(REPO),
                capture_output=True,
                text=True,
            )
            self.assertEqual(r.returncode, 0, msg=r.stdout + r.stderr)
            summary = json.loads(r.stdout)
            self.assertFalse(summary["contains_bench_audio"])
            files = set(summary["files"])
            self.assertIn("models/vietnote78/offline/fp32/encoder.onnx", files)
            self.assertIn("src/gipbench/infer/zipformer_lite/engine.py", files)
            self.assertIn("src/gipbench/dataset/synth/vieneu_lite.py", files)
            self.assertIn("scripts/experiments/decode_vietnote_lite.py", files)
            self.assertIn("scripts/dataset/vietnote_tts_lexicon_ab.py", files)
            self.assertFalse(any(f.startswith(("data/dl/", "data/releases/bench/", "data/releases/dev/")) for f in files))


if __name__ == "__main__":
    unittest.main()
