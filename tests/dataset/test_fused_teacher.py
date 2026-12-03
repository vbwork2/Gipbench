"""Test lọc span Anh của nhãn giả hợp nhất (gipbench.dataset.pseudolabel.fused_teacher): tìm span lấy từ Whisper,
căn đoạn VietNote vào span, và phiếu đồng ý theo trùng chữ hoặc khung ký tự. Dữ liệu giả."""

import unittest

from gipbench.dataset.pseudolabel.fused_teacher import en_runs, span_votes, spliced_spans, tag_en, vn_segment


class TestFusedTeacher(unittest.TestCase):
    def test_spliced_spans_only_new_en(self):
        gip = "xem cờ líp này trên in tơ nét".split()
        lab = "xem clip này trên internet".split()
        self.assertEqual(spliced_spans(gip, lab), [(1, 2), (4, 5)])
        # token Anh Gipformer đã viết thì không tính là span ghép
        self.assertEqual(spliced_spans("mở laptop ra".split(), "mở laptop ra".split()), [])

    def test_multi_token_span_contiguous(self):
        gip = "học mát sin lơ ninh nhé".split()
        lab = "học machine learning nhé".split()
        self.assertEqual(spliced_spans(gip, lab), [(1, 3)])

    def test_vn_segment_includes_inserted_syllables(self):
        lab = "xem clip này".split()
        vn = "xem cờ líp này".split()
        self.assertEqual(vn_segment(lab, vn, (1, 2)), ["cờ", "líp"])

    def test_votes_phonetic_agree_and_disagree(self):
        lab = "ở clip này".split()
        votes = span_votes(lab, "ở cờ líp này".split(), [(1, 2)], 0.5)
        self.assertTrue(votes[0][2])
        lab2 = "ở cambridge này".split()
        votes2 = span_votes(lab2, "ở campus này".split(), [(1, 2)], 0.5)
        self.assertFalse(votes2[0][2])
        votes3 = span_votes(lab2, "ở cambridge này".split(), [(1, 2)], 0.5)
        self.assertTrue(votes3[0][2])

    def test_en_runs_cover_native_gipformer_english(self):
        lab = "xem clip trên blog của tôi".split()
        self.assertEqual(en_runs(lab), [(1, 2), (3, 4)])
        votes = span_votes(lab, "xem cờ líp trên blog của tôi".split(), en_runs(lab), 0.5)
        self.assertEqual([v[2] for v in votes], [True, True])
        votes = span_votes(lab, "xem trên blog của tôi".split(), en_runs(lab), 0.5)  # VietNote không có gì ở đó
        self.assertEqual([v[2] for v in votes], [False, True])
        # token rác Gipformer tự viết ("brounate") không được VietNote đỡ ("bờ rao nết", khung 0,375) thì bị loại
        lab2 = "đi brounate trên blog".split()
        self.assertFalse(span_votes(lab2, "đi bờ rao nết trên blog".split(), en_runs(lab2), 0.5)[0][2])

    def test_tag_en(self):
        self.assertEqual(tag_en("xem clip này".split(), []), "xem <en>clip</en> này")


if __name__ == "__main__":
    unittest.main()
