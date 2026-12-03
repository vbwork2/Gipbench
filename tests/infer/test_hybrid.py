"""Test hybrid v2 (gipbench.infer.hybrid.fuse_conf_splice): ghép đúng chỗ khi đủ tin cậy, chặn khi Whisper không
chắc, khi VietNote đã ra từ Anh chắc chắn, khi lệch thời gian và khi audio băng hẹp. Dữ liệu giả."""

import unittest

from gipbench.infer.hybrid import (
    fuse_align_splice,
    fuse_conf_splice,
    is_valid_vi_syllable,
    load_hybrid_cfg,
    vn_words,
    whisper_trigger,
    whisper_trigger_v21,
)


def vn(words, lps=None, t0=0.0, dt=0.3):
    """VietNote giả: mỗi từ một token có khoảng trắng đầu; thời gian tăng đều."""
    lps = lps or [-0.05] * len(words)
    return {"hyp": " ".join(words), "tokens": [" " + w for w in words],
            "timestamps": [round(t0 + k * dt, 3) for k in range(len(words))], "ys_log_probs": lps}


def wh(words, ps=None, t0=0.0, dt=0.3):
    ps = ps or [0.9] * len(words)
    return {"hyp": " ".join(words), "segments": [{"start": t0, "end": t0 + dt * len(words), "avg_logprob": -0.2,
                                                   "no_speech_prob": 0.01, "compression_ratio": 1.2}],
            "words": [{"w": w, "start": round(t0 + k * dt, 3), "end": round(t0 + (k + 1) * dt, 3), "p": p}
                      for k, (w, p) in enumerate(zip(words, ps))]}


V = ["cài", "đặt", "bin", "với", "xờ", "cờ", "ríp"]
W = ["cài", "đặt", "build", "với", "script"]


class TestHybrid(unittest.TestCase):
    def test_vn_words_multi_token(self):
        v = {"hyp": "mở laptop", "tokens": [" mở", " lap", "top"], "timestamps": [0.1, 0.5, 0.7],
             "ys_log_probs": [-0.1, -0.2, -0.9]}
        ws = vn_words(v)
        self.assertEqual([x["w"] for x in ws], ["mở", "laptop"])
        self.assertAlmostEqual(ws[1]["lp_min"], -0.9)
        self.assertEqual((ws[1]["start"], ws[1]["end"]), (0.5, 0.7))

    def test_confident_splice_matches_text_method(self):
        text, log = fuse_conf_splice(vn(V), wh(W))
        self.assertEqual(text, "cài đặt build với script")
        self.assertEqual(log["splices"], 2)
        self.assertEqual(fuse_align_splice(" ".join(V), " ".join(W))[0], text)

    def test_low_whisper_prob_blocks(self):
        text, log = fuse_conf_splice(vn(V), wh(W, ps=[0.9, 0.9, 0.1, 0.9, 0.9]))
        self.assertEqual(text, "cài đặt bin với script")
        self.assertEqual(log["vetoes"].get("low_wh_conf"), 1)

    def test_confident_vietnote_english_kept(self):
        v = vn(["dùng", "instance", "này"], lps=[-0.05, -0.02, -0.05])
        text, log = fuse_conf_splice(v, wh(["dùng", "instant", "này"]))
        self.assertEqual(text, "dùng instance này")
        self.assertEqual(log["vetoes"].get("vn_en_confident"), 1)

    def test_en_en_needs_high_whisper_prob(self):
        v = vn(["ở", "campus", "này"], lps=[-0.05, -0.8, -0.05])
        w = wh(["ở", "cambridge", "này"], ps=[0.9, 0.75, 0.9])
        self.assertEqual(fuse_conf_splice(v, w)[0], "ở cambridge này")  # mặc định tắt: hành vi cũ
        text, log = fuse_conf_splice(v, w, {"tau_w_en": 0.9})
        self.assertEqual(text, "ở campus này")
        self.assertEqual(log["vetoes"].get("en_en_low_conf"), 1)
        # đoạn VietNote là âm tiết Việt (Việt hoá từ Anh): cổng không áp
        text, log = fuse_conf_splice(vn(V), wh(W, ps=[0.9, 0.9, 0.75, 0.9, 0.75]), {"tau_w_en": 0.9})
        self.assertEqual(text, "cài đặt build với script")
        # Whisper rất chắc thì vẫn thay
        self.assertEqual(fuse_conf_splice(v, wh(["ở", "cambridge", "này"], ps=[0.9, 0.95, 0.9]), {"tau_w_en": 0.9})[0],
                         "ở cambridge này")

    def test_time_mismatch_blocks(self):
        text, log = fuse_conf_splice(vn(V), wh(W, t0=5.0), {"time_tol": 0.75})
        self.assertEqual(text, " ".join(V))
        self.assertGreaterEqual(log["vetoes"].get("time_mismatch", 0), 1)

    def test_narrowband_needs_higher_prob(self):
        w = wh(W, ps=[0.9, 0.9, 0.6, 0.9, 0.95])
        text, log = fuse_conf_splice(vn(V), w, bandwidth_khz=3.8)
        self.assertEqual(text, "cài đặt bin với script")
        self.assertEqual(log["vetoes"].get("narrowband"), 1)
        self.assertEqual(fuse_conf_splice(vn(V), w, bandwidth_khz=7.9)[0], "cài đặt build với script")

    def test_written_form_guard(self):
        v = vn(["ủy", "ban", "nhân", "dân", "thành", "phố"], lps=[-0.5] * 6)
        w = wh(["ubnd", "tp"], dt=0.9)
        self.assertNotEqual(fuse_conf_splice(v, w)[0], " ".join(v["hyp"].split()))
        text, log = fuse_conf_splice(v, w, {"written_form_guard": True})
        self.assertEqual(text, v["hyp"])
        self.assertEqual(log["vetoes"].get("written_form"), 1)

    def test_vi_dict_guard_multi_syllable_only(self):
        import tempfile
        from pathlib import Path

        from gipbench.infer import hybrid as H
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "dict.txt"
            p.write_text("vắc-xin\ntim\n", encoding="utf-8")
            H._VI_DICT = None
            cfg = {"vi_dict_guard": "multi", "vi_dict_path": str(p)}
            v = vn(["tiêm", "vắc", "xin", "đi"], lps=[-0.5] * 4)
            text, log = fuse_conf_splice(v, wh(["tiêm", "vaccine", "đi"]), cfg)
            self.assertEqual(text, v["hyp"])
            self.assertEqual(log["vetoes"].get("vi_dict"), 1)
            v2 = vn(["họp", "tim", "đi"], lps=[-0.5] * 3)  # một âm tiết: không áp cổng từ điển
            self.assertEqual(fuse_conf_splice(v2, wh(["họp", "team", "đi"]), cfg)[0], "họp team đi")
            H._VI_DICT = None

    def test_boilerplate_segment_dropped(self):
        w = wh(["hãy", "subscribe", "cho", "kênh"], ps=[0.9] * 4)
        text, log = fuse_conf_splice(vn(["xin", "chào", "các", "bạn"]), w)
        self.assertEqual(text, "xin chào các bạn")

    def test_whisper_trigger_only_on_en_like(self):
        self.assertTrue(whisper_trigger("cài đặt bin với script"))
        # câu Việt hoá hoàn toàn ("cờ líp") không kích hoạt: đây là phần recall mà luật chỉ-en_like bỏ lại
        self.assertFalse(whisper_trigger("xem cái cờ líp này"))
        self.assertFalse(whisper_trigger("can ban"))  # âm tiết Việt viết không dấu không tính là en_like
        self.assertFalse(whisper_trigger(""))
        self.assertFalse(whisper_trigger(None))

    def test_load_hybrid_cfg_preset_and_overrides(self):
        cfg = load_hybrid_cfg(preset="deliverable_2026_12_01", overrides={"sim_min": 0.42})
        self.assertEqual(cfg["sim_min"], 0.42)
        self.assertIn("tau_w", cfg)

    def test_is_valid_vi_syllable_and_trigger_v21(self):
        import tempfile
        from pathlib import Path
        from gipbench.infer import hybrid as H

        self.assertTrue(is_valid_vi_syllable("việt"))
        self.assertTrue(is_valid_vi_syllable("xờ"))
        self.assertFalse(is_valid_vi_syllable("fast"))
        self.assertFalse(is_valid_vi_syllable("zalo"))
        self.assertFalse(is_valid_vi_syllable("gpt"))

        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "mini_dict.txt"
            p.write_text("xem\ncái\nnày\nhôm\nnay\ntrời\nđẹp\n", encoding="utf-8")
            H._VI_DICT = None
            H._VI_DICT_PATH = None
            self.assertFalse(whisper_trigger_v21("hôm nay trời đẹp", vi_dict_path=str(p)))
            self.assertTrue(whisper_trigger_v21("xem cái cờ líp này", vi_dict_path=str(p)))
            self.assertTrue(whisper_trigger_v21("cài đặt xờ cờ ríp", vi_dict_path=str(p)))
            self.assertTrue(whisper_trigger_v21("cài đặt bin với script", vi_dict_path=str(p)))
            H._VI_DICT = None
            H._VI_DICT_PATH = None


if __name__ == "__main__":
    unittest.main()
