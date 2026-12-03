"""Test lát đánh giá mở rộng (gipbench.bench.slices): term recall tách đã gặp / chưa gặp phải cộng lại đúng
term_recall của scorer, và Δ ghép cặp có dấu đúng. Dữ liệu giả, không cần audio."""

import json
import tempfile
import unittest
from pathlib import Path

from gipbench.bench import slices as S
from gipbench.core.manifest import duration_band, rebase_row
from gipbench.core.normprofiles import get_profile
from gipbench.core.textnorm import Catalog

ROWS = [
    {"id": "u1", "text_tagged": "mở <en>laptop</en> rồi chạy <en>code</en>", "speaker": "a", "speaker_cluster": "a",
     "duration": 3.0, "domain": "tech"},
    {"id": "u2", "text_tagged": "họp <en>team</en> sáng nay", "speaker": "b", "speaker_cluster": "b",
     "duration": 12.0, "domain": "biz"},
    {"id": "u3", "text_tagged": "hôm nay trời đẹp", "speaker": "c", "speaker_cluster": "c",
     "duration": 25.0, "domain": "daily"},
]
FT = [{"id": "t1", "text_tagged": "viết <en>code</en> cả ngày"}, {"id": "t2", "text_tagged": "không có tiếng anh"}]
HYP_A = {"u1": "mở láp tóp rồi chạy code", "u2": "họp tim sáng nay", "u3": "hôm nay trời đẹp"}
HYP_B = {"u1": "mở laptop rồi chạy code", "u2": "họp team sáng nay", "u3": "hôm nay trời đẹp ok"}


def write_jsonl(p: Path, rows):
    p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")


class TestSlices(unittest.TestCase):
    def test_lexicon_and_term_hits(self):
        prof = get_profile("gipbench_strict_v1")
        cat = Catalog.load(None)
        with tempfile.TemporaryDirectory() as d:
            ft = Path(d) / "ft.jsonl"
            write_jsonl(ft, FT)
            lex = S.build_lexicon([str(ft)], cat, prof)
        self.assertEqual(lex, {"code"})
        th = S.term_hits(ROWS[0]["text_tagged"], HYP_A["u1"], cat, prof, lex)
        self.assertEqual(th, {"ref_seen": 1, "hit_seen": 1, "ref_unseen": 1, "hit_unseen": 0})

    def test_cli_seen_unseen_and_delta(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            write_jsonl(d / "m.jsonl", ROWS)
            write_jsonl(d / "ft.jsonl", FT)
            write_jsonl(d / "a.jsonl", [{"id": k, "hyp": v} for k, v in HYP_A.items()])
            write_jsonl(d / "b.jsonl", [{"id": k, "hyp": v} for k, v in HYP_B.items()])
            out = S.main(["--manifest", str(d / "m.jsonl"), "--catalog", "none",
                          "--system", f"a={d / 'a.jsonl'}", "--system", f"b={d / 'b.jsonl'}",
                          "--ft-manifest", str(d / "ft.jsonl"), "--by", "domain,band", "--iters", "50",
                          "--out", str(d / "out")])
            self.assertTrue((d / "out" / "slices.md").exists())
        oa, ob = out["systems"]["a"]["overall"], out["systems"]["b"]["overall"]
        self.assertEqual((oa["ref_seen"], oa["hit_seen"], oa["ref_unseen"], oa["hit_unseen"]), (1, 1, 2, 0))
        self.assertEqual((ob["ref_seen"], ob["hit_seen"], ob["ref_unseen"], ob["hit_unseen"]), (1, 1, 2, 2))
        self.assertEqual(oa["ref_seen"] + oa["ref_unseen"], oa["ref_terms"])
        self.assertAlmostEqual(out["deltas"]["b"]["term_recall_unseen"]["delta"], 100.0)
        self.assertLess(out["deltas"]["b"]["cs_wer"]["delta"], 0)
        self.assertEqual(set(out["slices"]["band"]), {"<10s", "10-20s", ">20s"})

    def test_duration_band_and_rebase_row(self):
        self.assertEqual(duration_band(0), "<10s")
        self.assertEqual(duration_band(10), "10-20s")
        self.assertEqual(duration_band(20), ">20s")
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            audio = d / "audio" / "a.wav"
            audio.parent.mkdir()
            audio.write_bytes(b"")
            out_dir = d / "sub"
            out_dir.mkdir()
            row = {"id": "1", "text": "x", "_line": 1, "_audio_path": str(audio)}
            rebased = rebase_row(row, out_dir, drop_prefixes=("_", "text"))
            self.assertEqual(rebased, {"id": "1", "audio": "../audio/a.wav"})


if __name__ == "__main__":
    unittest.main()
