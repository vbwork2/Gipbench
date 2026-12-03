"""Unit tests for gipbench.model.select.interpolate_ckpt (WiSE, --alpha-map, --task-vector)."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

from gipbench.core.paths import REPO
from gipbench.model.select.interpolate_ckpt import (
    apply_task_vectors,
    blend_wise,
    parse_alpha_map,
    resolve_alpha,
)


class TestInterpolateCkpt(unittest.TestCase):
    def test_parse_and_resolve_alpha_map_longest_prefix(self):
        amap = parse_alpha_map("encoder.=0.65,encoder.encoders.3.=0.2,decoder.=0.4,joiner.=0.3")
        self.assertAlmostEqual(resolve_alpha("encoder.encoders.0.weight", amap, 0.5), 0.65)
        self.assertAlmostEqual(resolve_alpha("encoder.encoders.3.bias", amap, 0.5), 0.2)
        self.assertAlmostEqual(resolve_alpha("decoder.conv.weight", amap, 0.5), 0.4)
        self.assertAlmostEqual(resolve_alpha("joiner.out.weight", amap, 0.5), 0.3)
        self.assertAlmostEqual(resolve_alpha("other.param", amap, 0.5), 0.5)

    def test_blend_wise_and_task_vectors(self):
        base = {
            "encoder.w": torch.tensor([0.0, 0.0]),
            "decoder.w": torch.tensor([1.0, 1.0]),
            "joiner.w": torch.tensor([2.0, 2.0]),
            "step": torch.tensor(10, dtype=torch.int64),
        }
        ft_cs = {
            "encoder.w": torch.tensor([1.0, 1.0]),
            "decoder.w": torch.tensor([3.0, 3.0]),
            "joiner.w": torch.tensor([6.0, 6.0]),
            "step": torch.tensor(20, dtype=torch.int64),
        }
        ft_reg = {
            "encoder.w": torch.tensor([2.0, 2.0]),
            "decoder.w": torch.tensor([1.0, 1.0]),
            "joiner.w": torch.tensor([0.0, 0.0]),
            "step": torch.tensor(30, dtype=torch.int64),
        }
        amap = parse_alpha_map("encoder.=0.5,decoder.=0.25,joiner.=0.25")
        blended = blend_wise(base, ft_cs, alpha=0.5, alpha_map=amap)
        self.assertTrue(torch.allclose(blended["encoder.w"], torch.tensor([0.5, 0.5])))
        self.assertTrue(torch.allclose(blended["decoder.w"], torch.tensor([1.5, 1.5])))
        self.assertTrue(torch.allclose(blended["joiner.w"], torch.tensor([3.0, 3.0])))
        self.assertEqual(int(blended["step"]), 20)

        # Task arithmetic: theta_0 + 0.5 * (ft_cs - base) + 0.25 * (ft_reg - base)
        arith = apply_task_vectors(base, [("cs", ft_cs, 0.5), ("reg", ft_reg, 0.25)])
        self.assertTrue(torch.allclose(arith["encoder.w"], torch.tensor([1.0, 1.0])))
        self.assertTrue(torch.allclose(arith["decoder.w"], torch.tensor([2.0, 2.0])))
        self.assertTrue(torch.allclose(arith["joiner.w"], torch.tensor([3.5, 3.5])))
        self.assertEqual(int(arith["step"]), 10)

        with self.assertRaises(ValueError):
            blend_wise(base, {"encoder.w": torch.zeros(3)})

    def test_cli_alpha_map_and_task_vector(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            base_p, ft1_p, ft2_p = d / "base.pt", d / "ft1.pt", d / "ft2.pt"
            torch.save({"model": {"encoder.w": torch.zeros(2), "decoder.w": torch.ones(2)}}, base_p)
            torch.save({"model_avg": {"encoder.w": torch.ones(2) * 2, "decoder.w": torch.ones(2) * 5}}, ft1_p)
            torch.save({"model": {"encoder.w": torch.ones(2) * 4, "decoder.w": torch.ones(2)}}, ft2_p)

            out_amap = d / "out_amap"
            r1 = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "gipbench.model.select.interpolate_ckpt",
                    "--base",
                    str(base_p),
                    "--ft",
                    str(ft1_p),
                    "--alphas",
                    "0.5",
                    "--alpha-map",
                    "encoder.=0.5,decoder.=0.25",
                    "--out-dir",
                    str(out_amap),
                ],
                cwd=str(REPO),
                capture_output=True,
                text=True,
            )
            self.assertEqual(r1.returncode, 0, msg=r1.stdout + r1.stderr)
            ck1 = torch.load(out_amap / "alpha_map/epoch-1.pt", map_location="cpu", weights_only=False)["model"]
            self.assertTrue(torch.allclose(ck1["encoder.w"], torch.tensor([1.0, 1.0])))
            self.assertTrue(torch.allclose(ck1["decoder.w"], torch.tensor([2.0, 2.0])))

            out_tv = d / "out_tv"
            r2 = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "gipbench.model.select.interpolate_ckpt",
                    "--base",
                    str(base_p),
                    "--task-vector",
                    f"cs:{ft1_p}:0.5",
                    "--task-vector",
                    f"reg:{ft2_p}:0.25",
                    "--out-dir",
                    str(out_tv),
                ],
                cwd=str(REPO),
                capture_output=True,
                text=True,
            )
            self.assertEqual(r2.returncode, 0, msg=r2.stdout + r2.stderr)
            ck2 = torch.load(out_tv / "task_arith/epoch-1.pt", map_location="cpu", weights_only=False)["model"]
            self.assertTrue(torch.allclose(ck2["encoder.w"], torch.tensor([2.0, 2.0])))
            self.assertTrue(torch.allclose(ck2["decoder.w"], torch.tensor([3.0, 3.0])))
            recipe = json.loads((out_tv / "task_arith/recipe.json").read_text(encoding="utf-8"))
            self.assertEqual([v["name"] for v in recipe["vectors"]], ["cs", "reg"])


if __name__ == "__main__":
    unittest.main()
