"""Test script sinh báo cáo chấm cuối (scripts/experiments/render_pro_final_report.py) trên slices.json tổng hợp:
bảng có đủ hệ, Δ kèm CI, cổng Phụ lục A chấm đúng chiều, bộ chưa chấm ghi "Chưa chấm". Dữ liệu giả."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "experiments"))
import render_pro_final_report as R  # noqa: E402


def overall(wer, latin=None, sd=None, unseen=None, utt=100, hours=1.0):
    return {"utt": utt, "hours": hours, "wer": wer, "cs_wer_sd": sd, "term_recall_unseen": unseen,
            "en_hallucination_per100": latin}


def delta(d, lo, hi):
    return {"delta": d, "ci95": [lo, hi]}


def write_slices(root: Path, s: str, base: str, systems: dict, deltas: dict, slices=None):
    p = root / "scores" / s / f"vs_{base.replace('+', '_')}" / "slices.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"manifest_sha256": "ab" * 32, "unit_key": "speaker", "iters": 1000, "seed": 0,
                             "baseline": base, "systems": {n: {"overall": o} for n, o in systems.items()},
                             "deltas": deltas, "slices": slices or {}}), encoding="utf-8")


class TestFinalReport(unittest.TestCase):
    def test_render_tables_and_gates(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            write_slices(root, "e0_fresh", "base",
                         {"base": overall(10.0, latin=1.0), "ve03a": overall(9.3, latin=1.2),
                          "ve03a+hyb": overall(9.3, latin=1.6)},
                         {"ve03a": {"wer": delta(-0.7, -0.9, -0.4), "en_hallucination_per100": delta(0.2, -0.1, 0.5)},
                          "ve03a+hyb": {"wer": delta(-0.7, -0.9, -0.4), "en_hallucination_per100": delta(0.6, 0.1, 1.0)}},
                         {"region": {"Central": {"base": {"utt": 40, "wer": 12.0},
                                                 "ve03a": {"utt": 40, "wer": 11.5,
                                                           "delta_vs_base": {"wer": delta(-0.5, -1.0, 0.1)}},
                                                 "ve03a+hyb": {"utt": 40, "wer": 11.5,
                                                               "delta_vs_base": {"wer": delta(-0.5, -1.0, 0.1)}}}}})
            write_slices(root, "c1", "base",
                         {"base": overall(7.0, sd=20.0, unseen=70.0), "ve03a": overall(6.0, sd=15.0, unseen=77.0)},
                         {"ve03a": {"wer": delta(-1.0, -1.3, -0.7), "cs_wer_sd": delta(-5.0, -7.0, -3.2),
                                    "term_recall_unseen": delta(7.0, 2.0, 11.0)}})
            out = root / "report.md"
            sys.argv = ["x", "--final", str(root), "--out", str(out), "--seed-screen", str(root / "no_seeds")]
            R.main()
            md = out.read_text(encoding="utf-8")
            summ = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
        self.assertIn("-0.70 [-0.90; -0.40]", md)
        self.assertIn("_Chưa chấm._", md)  # g0 / c0 / hf chưa có điểm
        res = {g["gate"]: g["result"] for g in summ["gates"]}
        self.assertEqual(res["Phổ thông, một model: E0 sạch ΔWER ≤ −0,5 và CI < 0"], "đạt")
        self.assertEqual(res["Giọng vùng, một model: giọng Trung (ViMD test) ΔWER ≤ −1,0 và CI < 0"], "không đạt")
        latin = {k: v for k, v in res.items() if k.startswith("Token Latin")}
        self.assertEqual(sorted(latin.values()), ["không đạt", "đạt"])  # A0 1,2 <= 1,5; hybrid 1,6 > 1,5
        cs = {k: v for k, v in res.items() if k.startswith("CS (C1")}
        self.assertTrue(cs and all(v == "đạt" for v in cs.values()))
        self.assertEqual(set(summ["sets"]), {"e0_fresh", "c1"})
        self.assertNotIn("Độ ổn định theo seed", md)  # không có kết quả seed thì không in mục

    def test_seed_section_mean_sd(self):
        with tempfile.TemporaryDirectory() as td:
            screen = Path(td)
            p = screen / "dev_interim_cs" / "slices.json"
            p.parent.mkdir(parents=True)
            sysd = {"base": {"overall": {"cs_wer_sd": 19.0}}, "ve03a": {"overall": {"cs_wer_sd": 13.0}},
                    "ve03a_s1c_w065": {"overall": {"cs_wer_sd": 15.0}}, "ve03a_s2c_w065": {"overall": {"cs_wer_sd": 14.0}}}
            p.write_text(json.dumps({"systems": sysd}), encoding="utf-8")
            summary = {}
            lines = R.seed_section(screen, summary)
        self.assertIn("| dev_interim_cs | CS-WER S+D | 19.00 | 13.00 | 15.00 | 14.00 | 14.00 ± 1.00 |", lines)
        self.assertEqual(list(summary["seeds"]), ["dev_interim_cs:cs_wer_sd"])


if __name__ == "__main__":
    unittest.main()
