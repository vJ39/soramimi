"""soramimi の純粋な部分のテスト(認識器は偽物を渡す。音声・モデルは使わない)。"""
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import soramimi as s  # noqa: E402


class PureFunctions(unittest.TestCase):
    def test_to_katakana_converts_hiragana(self):
        self.assertEqual(s.to_katakana("かたかな"), "カタカナ")

    def test_clean_text_drops_symbols_and_spaces(self):
        self.assertEqual(s.clean_text(" 空耳、って！ (笑) "), "空耳って笑")

    def test_normalize_reading_keeps_long_mark_and_joins_with_space(self):
        self.assertEqual(s.normalize_reading(["ソラ", "ミミー", "、"]), "ソラ ミミー")

    def test_collapse_repeats(self):
        self.assertEqual(s.collapse_repeats("アイ" * 40), "アイアイ")
        self.assertEqual(s.collapse_repeats("ソラミミ"), "ソラミミ")

    def test_format_time(self):
        self.assertEqual(s.format_time(12.34), "00:12.3")
        self.assertEqual(s.format_time(75.0), "01:15.0")
        self.assertEqual(s.format_time(3725.5), "62:05.5")

    def test_clip_range(self):
        self.assertEqual(s.clip_range(None, None, 30.0), (0.0, 30.0))
        self.assertEqual(s.clip_range(5, 12, 30.0), (5.0, 12.0))
        self.assertEqual(s.clip_range(5, 99, 30.0), (5.0, 30.0))

    def test_clip_range_rejects_bad_values(self):
        with self.assertRaises(ValueError):
            s.clip_range(10, 5, 30.0)
        with self.assertRaises(ValueError):
            s.clip_range(-1, None, 30.0)
        with self.assertRaises(ValueError):
            s.clip_range(40, None, 30.0)

    def test_validate_input_rejects_url(self):
        for bad in ["http://example.com/a.mp3", "https://x/y.wav", "ftp://x/a.mp3", "www.youtube.com/watch?v=1"]:
            with self.assertRaises(ValueError):
                s.validate_input_path(bad)

    def test_validate_input_rejects_missing_and_wrong_ext(self):
        with self.assertRaises(ValueError):
            s.validate_input_path("/no/such/file.mp3")
        with self.assertRaises(ValueError):
            s.validate_input_path(os.path.abspath(__file__))

    def test_validate_input_accepts_audio(self):
        with tempfile.NamedTemporaryFile(suffix=".wav") as f:
            self.assertEqual(s.validate_input_path(f.name), f.name)


class Pipeline(unittest.TestCase):
    def fake(self, path, start, end, language, temperature):
        self.assertEqual(language, "ja")  # 日本語に固定
        return [(start + 1.0, start + 3.5, "そらみみ" if temperature == 0 else "そらみみそ")]

    def run_fake(self, **kw):
        return s.run("x.wav", transcribe=self.fake, reader=lambda t: [t], duration=60.0, **kw)

    def test_run_builds_candidates(self):
        res = self.run_fake(start=2, end=10, candidates=2)
        self.assertEqual(len(res), 1)
        seg = res[0]
        self.assertEqual((seg["start"], seg["end"]), (3.0, 5.5))
        self.assertEqual([c["text"] for c in seg["candidates"]], ["ソラミミ", "ソラミミソ"])
        self.assertEqual(seg["candidates"][0]["chars"], 4)

    def test_candidates_deduplicated(self):
        same = lambda p, a, b, l, t: [(0, 1, "あ")]
        res = s.run("x.wav", candidates=3, transcribe=same, reader=lambda t: [t], duration=10.0)
        self.assertEqual(len(res[0]["candidates"]), 1)

    def test_format_text_and_json(self):
        res = self.run_fake()
        self.assertIn("00:01.0-00:03.5  ソラミミ", s.format_text(res))
        self.assertIn("(4字)", s.format_text(res))
        self.assertEqual(json.loads(s.format_json(res))[0]["candidates"][0]["text"], "ソラミミ")

    def test_cli_rejects_url(self):
        self.assertNotEqual(s.main(["https://example.com/a.mp3"]), 0)


class ParseTimeTest(unittest.TestCase):
    def test_accepts_clock_forms(self):
        self.assertEqual(s.parse_time("22:00"), 1320)
        self.assertEqual(s.parse_time("1:02:03"), 3723)
        self.assertEqual(s.parse_time("22:01.5"), 1321.5)
        self.assertEqual(s.parse_time("1320"), 1320)

    def test_rejects_bad_forms(self):
        import argparse
        for v in ["", "22:", ":30", "22:60", "1:2:3:4", "a:00", "-1", "1.5:00"]:
            with self.assertRaises(argparse.ArgumentTypeError, msg=v):
                s.parse_time(v)


if __name__ == "__main__":
    unittest.main()
