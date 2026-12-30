"""Chinese / Cantonese support: languages, encodings, CJK line layout, prompts."""
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from srt_translator import __version__, srtfile
from srt_translator.engine import Options, Translator, has_junk
from srt_translator.outpath import default_whisper_output, language_from_filename, source_lang_filename
from srt_translator.prompts import LANG_NAMES, TRANSLATE_LANGS, language_clause
from srt_translator.providers import MockProvider
from srt_translator.whisper import WHISPER_LANGS, normalize_lang_tag, polish_cues

ZH = (
    "1\r\n00:00:01,000 --> 00:00:03,000\r\n你到底想干什么？\r\n\r\n"
    "2\r\n00:00:03,500 --> 00:00:06,000\r\n我只是想帮你，\r\n别生气。\r\n\r\n"
    "3\r\n00:00:06,500 --> 00:00:09,000\r\n画蛇添足，你懂吗？\r\n\r\n"
    "4\r\n00:00:09,500 --> 00:00:12,000\r\n三个人都走了。\r\n\r\n"
)
ZH_T = ZH.replace("吗", "嗎").replace("干什么", "幹什麼").replace("帮", "幫").replace("别生气", "別生氣").replace("画蛇添足", "畫蛇添足").replace("个", "個")


class CaptureMock(MockProvider):
    def __init__(self):
        super().__init__()
        self.systems = []
        self.users = []

    def chat(self, system, user, *a, **k):
        self.systems.append(system)
        self.users.append(user)
        return super().chat(system, user)


class TestLanguages(unittest.TestCase):
    def test_version(self):
        self.assertEqual(__version__, "1.2.22")

    def test_translate_languages(self):
        self.assertIn("zh", TRANSLATE_LANGS)
        self.assertIn("yue", TRANSLATE_LANGS)
        self.assertEqual(LANG_NAMES["zh"], "Chinese")
        self.assertEqual(LANG_NAMES["yue"], "Cantonese")
        for code in ("fr", "it", "de"):
            self.assertIn(code, TRANSLATE_LANGS)

    def test_whisper_languages(self):
        langs = dict(WHISPER_LANGS)
        self.assertEqual(langs["zh"], "Chinese")
        self.assertEqual(langs["yue"], "Cantonese")
        self.assertEqual(normalize_lang_tag("chi"), "zh")
        self.assertEqual(normalize_lang_tag("yue"), "yue")

    def test_filenames(self):
        self.assertEqual(source_lang_filename("zh"), "CHINESE")
        self.assertEqual(source_lang_filename("yue"), "CANTONESE")
        self.assertTrue(default_whisper_output("/films/Movie (1981).mkv", "zh").endswith("CHINESE.srt"))
        self.assertEqual(language_from_filename("CHINESE.srt"), "Chinese")
        self.assertEqual(language_from_filename("/x/Movie.zh.srt"), "Chinese")
        self.assertEqual(language_from_filename("CANTONESE.srt"), "Cantonese")
        self.assertIsNone(language_from_filename("Movie (1981).srt"))

    def test_prompt_guidance(self):
        g = language_clause("zh")
        for word in ("articles", "Measure words", "Chengyu", "Simplified", "Traditional", "dropped"):
            self.assertIn(word, g)
        self.assertEqual(language_clause("yue"), g)
        self.assertEqual(language_clause("fr"), "")
        self.assertEqual(language_clause("de"), "")


class TestEncodings(unittest.TestCase):
    def _roundtrip(self, text, data, expected_enc):
        decoded, enc, _ = srtfile.decode_bytes(data)
        self.assertEqual(enc, expected_enc)
        self.assertEqual(decoded, text)

    def test_utf8_and_bom(self):
        self._roundtrip(ZH, ZH.encode("utf-8"), "utf-8")
        self._roundtrip(ZH, b"\xef\xbb\xbf" + ZH.encode("utf-8"), "utf-8 (BOM)")
        self._roundtrip(ZH_T, ZH_T.encode("utf-8"), "utf-8")

    def test_legacy_chinese(self):
        self._roundtrip(ZH, ZH.encode("gb18030"), "GB18030")
        self._roundtrip(ZH, ZH.encode("gbk"), "GB18030")
        self._roundtrip(ZH_T, ZH_T.encode("big5"), "Big5")

    def test_european_cp1252_unchanged(self):
        body = "1\n00:00:01,000 --> 00:00:02,000\nÇa va très bien, ça. Größe, Straße.\n"
        _, enc, _ = srtfile.decode_bytes(body.encode("cp1252"))
        self.assertEqual(enc, "cp1252")

    def test_file_roundtrip_preserves_cues(self):
        for enc_name, data in (
            ("utf-8", ZH.encode("utf-8")),
            ("bom", b"\xef\xbb\xbf" + ZH.encode("utf-8")),
            ("gb", ZH.encode("gb18030")),
            ("big5", ZH_T.encode("big5")),
        ):
            d = tempfile.mkdtemp()
            p = os.path.join(d, "CHINESE.srt")
            with open(p, "wb") as f:
                f.write(data)
            cues, _, enc, newline = srtfile.read_srt_file(p)
            self.assertEqual(len(cues), 4, enc_name)
            self.assertEqual([c.number for c in cues], ["1", "2", "3", "4"])
            self.assertEqual(cues[0].timing, "00:00:01,000 --> 00:00:03,000")
            self.assertEqual(cues[1].text, "我只是想帮你，\n别生气。" if enc_name != "big5" else "我只是想幫你，\n別生氣。")
            self.assertEqual(newline, "\r\n")
            written = srtfile.write_srt(cues, newline)
            self.assertEqual(written, ZH if enc_name != "big5" else ZH_T)


class TestCjkLayout(unittest.TestCase):
    def test_existing_lines_kept_without_spaces(self):
        self.assertEqual(srtfile.reflow("我只是想帮你，\n别生气。"), "我只是想帮你，\n别生气。")

    def test_long_line_wraps_without_spaces(self):
        long = "你到底想干什么？我只是想帮你，别生气。你为什么要这样对我，我真的不明白你的意思。"
        out = srtfile.reflow(long)
        lines = out.split("\n")
        self.assertEqual(len(lines), 2)
        self.assertNotIn(" ", out)
        self.assertEqual("".join(lines), long)
        self.assertTrue(all(srtfile.display_width(l) <= 42 for l in lines))

    def test_many_lines_join_without_spaces(self):
        out = srtfile.reflow("你到底想干什么？\n我只是想帮你，\n别生气。\n你为什么要这样对我。")
        self.assertNotIn(" ", out)
        self.assertLessEqual(len(out.split("\n")), 2)

    def test_dialogue_dashes_kept(self):
        self.assertEqual(srtfile.reflow("- 你到底想干什么？\n- 我只是想帮你。"), "- 你到底想干什么？\n- 我只是想帮你。")

    def test_english_unchanged(self):
        long = "I never thought you would come back to me after everything that happened between us"
        out = srtfile.reflow(long).split("\n")
        self.assertEqual(" ".join(out), long)

    def test_whisper_polish_chinese(self):
        cues = [srtfile.Cue("1", "00:00:01,000 --> 00:00:03,000", "我只是想帮你，\n别生气。", 1000, 3000)]
        out = polish_cues(cues)
        self.assertEqual(out[0].text, "我只是想帮你，\n别生气。")


class TestTranslateChinese(unittest.TestCase):
    def test_mock_translation_keeps_structure_and_uses_guidance(self):
        d = tempfile.mkdtemp()
        src = os.path.join(d, "CHINESE.srt")
        with open(src, "wb") as f:
            f.write(ZH.encode("gb18030"))
        cues, _, _, nl = srtfile.read_srt_file(src)
        mock = CaptureMock()
        tr = Translator(mock, Options(refine=False), log=lambda m: None, sleep=lambda s: None)
        tr.run(cues, "zh")
        out = tr.build_cues()
        self.assertEqual([c.number for c in out], [c.number for c in cues])
        self.assertEqual([c.timing for c in out], [c.timing for c in cues])
        self.assertTrue(mock.systems)
        self.assertIn("CHINESE SOURCE", mock.systems[0])
        payload = json.loads(mock.users[0])
        self.assertEqual(payload["source_language"], "Chinese")
        self.assertIn("你到底想干什么？", mock.users[0])

    def test_french_prompt_unchanged(self):
        cues, _ = srtfile.parse_srt("1\n00:00:01,000 --> 00:00:02,000\nBonjour.\n")
        mock = CaptureMock()
        tr = Translator(mock, Options(refine=False), log=lambda m: None, sleep=lambda s: None)
        tr.run(cues, "fr")
        self.assertNotIn("CHINESE SOURCE", mock.systems[0])

    def test_english_output_still_flags_leftover_chinese(self):
        self.assertTrue(has_junk("Hello 你好"))
        self.assertFalse(has_junk("Hello there."))


if __name__ == "__main__":
    unittest.main()
