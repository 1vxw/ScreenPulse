import unittest

from overlays.ocr.ocr_engine import OcrEngine

class TestPercentParser(unittest.TestCase):
    def test_keeps_standard_percent(self):
        out = OcrEngine.extract_percent_numeric_tokens("39.4%")
        self.assertEqual(out, "39.4%")

    def test_recovers_split_decimal(self):
        out = OcrEngine.extract_percent_numeric_tokens("39 .4%")
        self.assertEqual(out, "39.4%")

    def test_recovers_split_digit_percent(self):
        out = OcrEngine.extract_percent_numeric_tokens("39 4%")
        self.assertEqual(out, "39.4%")

    def test_prefers_fuller_percent_over_short_tail(self):
        out = OcrEngine.extract_percent_numeric_tokens("39.4% 4%")
        self.assertEqual(out, "39.4% 4%")

    def test_recovers_from_decimal_without_percent_when_hint_exists(self):
        
        out = OcrEngine.extract_numeric_tokens("39.4")
        self.assertEqual(out, "39.4")

    def test_strip_percent_to_numeric(self):
        out = OcrEngine.extract_numeric_tokens("39.4%")
        self.assertEqual(out, "39.4")

    def test_rebuild_split_numeric_decimal(self):
        out = OcrEngine.extract_numeric_tokens("39 4")
        self.assertEqual(out, "39.4")

    def test_rebuild_split_numeric_decimal_with_percent_text(self):
        out = OcrEngine.extract_numeric_tokens("39 4%")
        self.assertEqual(out, "39.4")

    def test_recovers_common_ocr_suffixes(self):
        out = OcrEngine.extract_percent_numeric_tokens("39.4o/o")
        self.assertEqual(out, "39.4%")

    def test_multiple_values(self):
        out = OcrEngine.extract_percent_numeric_tokens("A 12.5% B 39 4% C")
        self.assertEqual(out, "12.5% 39.4%")

    def test_empty_when_no_percent(self):
        out = OcrEngine.extract_percent_numeric_tokens("39.4")
        self.assertEqual(out, "")

    def test_numeric_meaningful(self):
        self.assertTrue(OcrEngine.is_meaningful_text("39.4%", prefer_numeric=True))
        self.assertFalse(OcrEngine.is_meaningful_text("abc", prefer_numeric=True))

    def test_percent_choice_prefers_non_zero_decimal(self):
        out = OcrEngine._choose_best_percent_numeric(["39.0", "39.4"])
        self.assertEqual(out, "39.4")

    def test_percent_choice_prefers_repeated_candidate(self):
        out = OcrEngine._choose_best_percent_numeric(["39.0", "39.4", "39.4"])
        self.assertEqual(out, "39.4")

    def test_fraction_helpers(self):
        self.assertTrue(OcrEngine._has_non_zero_fraction("39.4"))
        self.assertFalse(OcrEngine._has_non_zero_fraction("39.0"))
        self.assertTrue(OcrEngine._has_zero_or_no_fraction("39.0"))
        self.assertTrue(OcrEngine._has_zero_or_no_fraction("39"))

    def test_numeric_plausibility_rejects_single_digit(self):
        self.assertFalse(OcrEngine.is_plausible_numeric_text("4"))

    def test_numeric_plausibility_accepts_decimal_percent(self):
        self.assertTrue(OcrEngine.is_plausible_numeric_text("39.4%"))

    def test_numeric_plausibility_accepts_multi_digit_integer(self):
        self.assertTrue(OcrEngine.is_plausible_numeric_text("12"))

    def test_numeric_plausibility_with_min_value_rejects_small_plain_decimal(self):
        self.assertFalse(
            OcrEngine.is_plausible_numeric_text(
                "3.2",
                min_digits=2,
                min_abs_value=10.0,
                allow_percent_below_min=True,
            )
        )

    def test_numeric_plausibility_with_min_value_keeps_percent(self):
        self.assertTrue(
            OcrEngine.is_plausible_numeric_text(
                "12%",
                min_digits=2,
                min_abs_value=10.0,
                allow_percent_below_min=True,
            )
        )


if __name__ == "__main__":
    unittest.main()
