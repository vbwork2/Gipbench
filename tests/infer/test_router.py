"""Test router R2 (gipbench.infer.router): câu có token en_like ở VietNote hoặc Gipformer đi nhánh hybrid, còn lại đi
Gipformer; Gipformer ra chữ in hoa nên phải kiểm sau basic_tokens. Dữ liệu giả."""

import unittest

from gipbench.infer.router import has_en_like, r2_use_gipformer


class TestRouterR2(unittest.TestCase):
    def test_pure_vietnamese_goes_to_gipformer(self):
        self.assertTrue(r2_use_gipformer("hôm nay trời đẹp", "HÔM NAY TRỜI ĐẸP"))

    def test_vietnote_english_goes_to_hybrid(self):
        self.assertFalse(r2_use_gipformer("mở laptop lên", "MỞ LÁP TỐP LÊN"))

    def test_gipformer_uppercase_english_is_detected(self):
        # bản R2 đầu tiên kiểm trên chữ in hoa nên bỏ sót "LAPTOP"; phải hạ chữ trước khi kiểm
        self.assertTrue(has_en_like("MỞ LAPTOP LÊN"))
        self.assertFalse(r2_use_gipformer("mở láp tốp lên", "MỞ LAPTOP LÊN"))

    def test_toneless_vietnamese_syllable_is_not_english(self):
        # âm tiết tiếng Việt viết không dấu hợp lệ (vd "can", "ban") không tính là en_like
        self.assertFalse(has_en_like("can ban"))

    def test_empty_hyps(self):
        self.assertFalse(has_en_like(""))
        self.assertTrue(r2_use_gipformer("", None))


if __name__ == "__main__":
    unittest.main()
