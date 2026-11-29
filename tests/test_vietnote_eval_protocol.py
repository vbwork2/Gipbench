"""Unit tests for VietNote en_only vs intra_sentence_cs evaluation protocol fix."""

import sys
import unittest
from pathlib import Path

from gipbench.bench.evaluate import scorer_code_sha256
from gipbench.core import release as R
from gipbench.core.normprofiles import get_profile
from gipbench.core.textnorm import Catalog

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/diagnostics"))
from vietnote_diag_ft_eval import classify_utterance, score_records  # noqa: E402
from vietnote_logged_cli import LoggedBatches, _install_warm_step_override  # noqa: E402


class _FakeAttrDict(dict):
    def __getattr__(self, k):
        return self[k]


class TestVietNoteEvalProtocol(unittest.TestCase):
    def test_logged_cli_warm_step_and_max_steps(self):
        import types
        fake_ft = types.SimpleNamespace(get_params=lambda: {"warm_step": 2000})
        _install_warm_step_override(fake_ft, 0)
        self.assertEqual(fake_ft.get_params()["warm_step"], 0)

        class _Cut:
            def __init__(self, cid):
                self.id = cid
                self.recording_id = cid
                self.duration = 2.0

        batches = [{"supervisions": {"cut": [_Cut(f"c{i}")]}} for i in range(5)]
        class _FakeLoader:
            sampler = None
            def __iter__(self):
                return iter(batches)

        loader = _FakeLoader()
        import io
        log = io.StringIO()
        params = _FakeAttrDict(cur_epoch=1, batch_idx_train=1)
        seen = list(LoggedBatches(loader, log, params, max_steps=2))
        self.assertEqual(len(seen), 2)
        self.assertEqual(len(log.getvalue().strip().splitlines()), 2)

    def test_en_only_not_scored_as_cs_spans(self):
        cat = Catalog.load(str(R.resolve("catalog/train-v1").catalog))
        prof = get_profile("gipbench_strict_v1")

        rows = [
            {
                "id": "libri_1",
                "duration": 10.0,
                "speaker": "spk_en",
                "language_category": "native_en",
                "text_tagged": "<en>IN ALL MY VAST JOURNEY AMONG THE WORLDS</en>",
            },
            {
                "id": "vi_1",
                "duration": 5.0,
                "speaker": "spk_vi",
                "language_category": "vi",
                "text_tagged": "hôm nay trời rất đẹp",
            },
        ]
        records = [
            {"id": "libri_1", "hyp": "in all my vast journey among the worlds", "duration": 10.0},
            {"id": "vi_1", "hyp": "hôm nay trời rất đẹp", "duration": 5.0},
        ]
        self.assertEqual(classify_utterance(rows[0]), "en_only")
        self.assertEqual(classify_utterance(rows[1]), "vi_only")
        res = score_records(rows, records, cat, prof)
        self.assertEqual(res["n_span"], 0)
        self.assertIsNone(res["cs_wer"])
        self.assertIsNone(res["term_recall"])
        self.assertIn("en_only", res["by_utterance_type"])
        self.assertIn("vi_only", res["by_utterance_type"])
        self.assertEqual(res["by_utterance_type"]["en_only"]["wer"], 0.0)
        self.assertEqual(res["by_utterance_type"]["en_only"]["n_span"], 0)

    def test_intra_sentence_cs_scored_separately_from_en_only(self):
        cat = Catalog.load(str(R.resolve("catalog/train-v1").catalog))
        prof = get_profile("gipbench_strict_v1")
        rows = [
            {
                "id": "libri_1",
                "duration": 10.0,
                "speaker": "spk_en",
                "language_category": "native_en",
                "text_tagged": "<en>hello world test sentence</en>",
            },
            {
                "id": "cs_1",
                "duration": 6.0,
                "speaker": "spk_cs",
                "language_category": "mixed",
                "text_tagged": "mình đang dùng <en>microsoft</en> mỗi ngày",
            },
        ]
        records = [
            {"id": "libri_1", "hyp": "hello wrong test sentence", "duration": 10.0},
            {"id": "cs_1", "hyp": "mình đang dùng microsoft mỗi ngày", "duration": 6.0},
        ]
        res = score_records(rows, records, cat, prof)
        self.assertEqual(res["n_span"], 1)
        self.assertEqual(res["term_recall"], 100.0)
        self.assertEqual(res["cs_wer"], 0.0)
        self.assertEqual(res["by_utterance_type"]["en_only"]["wer"], 25.0)
        self.assertEqual(res["by_utterance_type"]["intra_sentence_cs"]["term_recall"], 100.0)

    def test_locked_scorer_hash_unchanged(self):
        # Scorer code sha256 from V01 parity_softmax and VE01 evaluation.json
        expected = "03b49673d90b976a3d81cd6ee37528f157e07957d7e1a533ab566fb714d7b870"
        self.assertEqual(scorer_code_sha256(), expected)


if __name__ == "__main__":
    unittest.main()
