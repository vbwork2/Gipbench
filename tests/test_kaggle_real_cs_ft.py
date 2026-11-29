"""Unit tests for Kaggle real-cs-ft cloud-rights gate, L2-ARCTIC NC flag, and bundle verification."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from gipbench.bench.evaluate import scorer_code_sha256
from gipbench.core.fileio import sha256_file
from gipbench.core.manifest import write_jsonl
from gipbench.model.execution.kaggle.bundle import (
    AUTHORIZED_LICENSE,
    NC_AUTHORIZED_LICENSE,
    real_cs_ft_inputs,
)


def _write_wav(path: Path, sr: int = 16000, freq: float = 220.0) -> str:
    t = np.arange(sr, dtype=np.float32) / sr
    sf.write(path, 0.1 * np.sin(2 * np.pi * freq * t), sr)
    return sha256_file(path)


class TestKaggleRealCsFt(unittest.TestCase):
    def test_rejects_unapproved_youtube_rows_without_approval(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a_tr = root / "tr.wav"
            a_va = root / "va.wav"
            sha_tr = _write_wav(a_tr)
            sha_va = _write_wav(a_va)
            mix_dir = root / "mix"
            mix_dir.mkdir()
            write_jsonl(mix_dir / "train.jsonl", [{
                "id": "vss_1", "split": "train", "audio": "../tr.wav", "audio_sha256": sha_tr,
                "duration": 1.0, "text_tagged": "xin chào <en>model</en>", "speaker": "spk1", "source": "src1",
                "dataset": "vss_cs", "license": "MIT card (pending YouTube recording/cloud transfer rights)",
                "local_train_ok": True, "kaggle_cloud_ok": False,
            }])
            valid_p = root / "valid.jsonl"
            write_jsonl(valid_p, [{
                "id": "dh_1", "split": "dev", "audio": "va.wav", "audio_sha256": sha_va,
                "duration": 1.0, "text_tagged": "xin chào bạn", "speaker": "spk2", "source": "src2",
                "dataset": "datahive_vi:dev", "license": "CC-BY-4.0", "kaggle_cloud_ok": True,
            }])
            with self.assertRaises(ValueError):
                real_cs_ft_inputs("HEAD", mix_dir, valid_p, allow_nc_research=True, approval=None)

    def test_allows_cc_by_and_l2arctic_only_with_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a_dh = root / "dh.wav"
            a_l2 = root / "l2.wav"
            a_va = root / "va.wav"
            sha_dh = _write_wav(a_dh, 16000, 220.0)
            sha_l2 = _write_wav(a_l2, 44100, 330.0)  # Verify automatic resampling to 16kHz FLAC
            sha_va = _write_wav(a_va, 16000, 440.0)
            mix_dir = root / "mix"
            mix_dir.mkdir()
            write_jsonl(mix_dir / "train.jsonl", [
                {
                    "id": "dh_tr_1", "split": "train", "audio": "../dh.wav", "audio_sha256": sha_dh,
                    "duration": 1.0, "text_tagged": "chào <en>team</en>", "speaker": "s1", "source": "c1",
                    "dataset": "datahive_vi:train", "license": "CC-BY-4.0", "local_train_ok": True, "kaggle_cloud_ok": True,
                },
                {
                    "id": "l2_tr_1", "split": "train", "audio": "../l2.wav", "audio_sha256": sha_l2,
                    "duration": 1.0, "text_tagged": "hello world", "speaker": "l2:HQTV", "source": "l2:HQTV",
                    "dataset": "l2_arctic:vietnamese_l1", "license": "CC-BY-NC-4.0",
                    "local_train_ok": True, "kaggle_cloud_ok": False,
                },
            ])
            valid_p = root / "valid.jsonl"
            write_jsonl(valid_p, [{
                "id": "fl_va_1", "split": "dev", "audio": "va.wav", "audio_sha256": sha_va,
                "duration": 1.0, "text_tagged": "cảm ơn bạn", "speaker": "s3", "source": "f3",
                "dataset": "fleurs_vi:train", "license": "CC-BY-4.0",
            }])

            with self.assertRaises(ValueError):
                real_cs_ft_inputs("HEAD", mix_dir, valid_p, allow_nc_research=False)

            files, ev = real_cs_ft_inputs("HEAD", mix_dir, valid_p, allow_nc_research=True)
            self.assertEqual(ev["license"], NC_AUTHORIZED_LICENSE)
            self.assertTrue(ev["all_rows_cloud_cleared"])
            self.assertTrue(ev["uses_nc_research"])
            self.assertIn("scripts/diagnostics/vietnote_diag_ft_eval.py", files)
            self.assertIn("scripts/diagnostics/vietnote_logged_cli.py", files)

            # Check pure CC-BY-4.0 path returns AUTHORIZED_LICENSE
            write_jsonl(mix_dir / "train.jsonl", [{
                "id": "dh_tr_1", "split": "train", "audio": "../dh.wav", "audio_sha256": sha_dh,
                "duration": 1.0, "text_tagged": "chào <en>team</en>", "speaker": "s1", "source": "c1",
                "dataset": "datahive_vi:train", "license": "CC-BY-4.0", "local_train_ok": True, "kaggle_cloud_ok": True,
            }])
            _, ev2 = real_cs_ft_inputs("HEAD", mix_dir, valid_p, allow_nc_research=False)
            self.assertEqual(ev2["license"], AUTHORIZED_LICENSE)

    def test_locked_scorer_hash_preserved(self):
        self.assertEqual(
            scorer_code_sha256(),
            "03b49673d90b976a3d81cd6ee37528f157e07957d7e1a533ab566fb714d7b870",
        )


if __name__ == "__main__":
    unittest.main()
