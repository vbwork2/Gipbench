"""Test phân tích âm tiết tiếng Việt dùng cho phân loại lỗi (gipbench.core.viet_syllable)."""

import unittest

from gipbench.core.viet_syllable import (classify_sub, is_ascii_alpha, parse_syllable, split_tone,
                                         strip_all_marks, tone_pair)


class TestVietSyllable(unittest.TestCase):
    def test_split_tone_keeps_vowel_quality(self):
        self.assertEqual(split_tone("trăm"), ("trăm", "ngang"))
        self.assertEqual(split_tone("thật"), ("thât", "nang"))
        self.assertEqual(split_tone("hỏi"), ("hoi", "hoi"))
        self.assertEqual(split_tone("ngã"), ("nga", "nga"))
        self.assertEqual(split_tone("được"), ("đươc", "nang"))

    def test_strip_all_marks(self):
        self.assertEqual(strip_all_marks("không"), "khong")
        self.assertEqual(strip_all_marks("đường"), "duong")
        self.assertTrue(is_ascii_alpha("khong"))
        self.assertFalse(is_ascii_alpha("không"))

    def test_parse_syllable(self):
        self.assertEqual(parse_syllable("nghiêng"), ("ngh", "iê", "ng"))
        self.assertEqual(parse_syllable("anh"), ("", "a", "nh"))
        self.assertEqual(parse_syllable("thuyên"), ("th", "uyê", "n"))
        self.assertIsNone(parse_syllable("covid19"))

    def test_classify_sub(self):
        self.assertEqual(classify_sub("bán", "ban"), "tone_only")
        self.assertEqual(classify_sub("tram", "trăm"), "label_no_diacritic")
        self.assertEqual(classify_sub("tui", "tôi"), "lexical_variant")
        self.assertEqual(classify_sub("ngàn", "nghìn"), "lexical_variant")
        self.assertEqual(classify_sub("bắc", "bắt"), "final_merge")
        self.assertEqual(classify_sub("dân", "tân"), "onset_only")
        self.assertEqual(classify_sub("hàng", "hằng"), "nucleus_or_nucleus_tone")
        self.assertEqual(classify_sub("team", "tim"), "non_vi")
        self.assertEqual(classify_sub("người", "cái"), "other")

    def test_tone_pair(self):
        self.assertEqual(tone_pair("hồ", "hộ"), ("huyen", "nang"))
        self.assertIsNone(tone_pair("hồ", "hồ"))
        self.assertIsNone(tone_pair("hồ", "hô hấp"))


if __name__ == "__main__":
    unittest.main()
