"""Regression tests for SRT Translator 1.2.19 (Japanese support + low-risk 1.2.17/1.2.18 wins)."""
import json
import unittest

from srt_translator import __version__
from srt_translator.engine import (
    Options, Translator, find_model_artifacts, fix_casing_and_quotes, has_junk,
)
from srt_translator.outpath import language_from_filename
from srt_translator.prompts import LANG_NAMES, TRANSLATE_LANGS, language_clause
from srt_translator.srtfile import (
    Cue, clean_japanese_furigana, decode_bytes, detect_cjk_language, is_cjk_char, is_cjk_text, is_kana_char,
)


def _cues(lines):
    return [Cue(str(i + 1), f"00:00:{i*2:02d},000 --> 00:00:{i*2+1:02d},800", t, i * 2000, i * 2000 + 1800)
            for i, t in enumerate(lines)]


class JapaneseEncodingAndDetectionTests(unittest.TestCase):
    def test_version_and_language_registration(self):
        self.assertEqual(__version__, "1.2.22")
        self.assertIn("ja", TRANSLATE_LANGS)
        self.assertEqual(LANG_NAMES["ja"], "Japanese")
        self.assertIn("JAPANESE SOURCE GUIDANCE", language_clause("ja"))
        self.assertIn("Honorifics", language_clause("japanese"))
        self.assertEqual(language_from_filename("JAPANESE.srt"), "Japanese")
        self.assertEqual(language_from_filename("Film.jpn.srt"), "Japanese")
        self.assertEqual(language_from_filename("18_Japanese.srt"), "Japanese")

    def test_decode_shift_jis_and_euc_jp_without_confusing_for_chinese(self):
        jp_srt = "1\n00:00:01,000 --> 00:00:03,000\nちゃんと聞こえてるわよ！\n\n2\n00:00:04,000 --> 00:00:06,000\n(圭子)それが どうしたのよ\n"
        for codec, expected_label in (("cp932", "CP932/Shift-JIS"), ("euc_jp", "EUC-JP")):
            raw = jp_srt.encode(codec)
            text, enc, warns = decode_bytes(raw)
            self.assertEqual(enc, expected_label)
            self.assertIn("ちゃんと聞こえてるわよ！", text)
            self.assertTrue(any("Japanese" in w for w in warns))

        # UTF-8 with BOM
        raw_bom = ("\ufeff" + jp_srt).encode("utf-8")
        text, enc, _ = decode_bytes(raw_bom)
        self.assertEqual(enc, "utf-8 (BOM)")
        self.assertIn("ちゃんと聞こえてるわよ！", text)

        # Chinese GB18030 still decoded as Chinese, not Japanese
        zh_srt = "1\n00:00:01,000 --> 00:00:03,000\n女士们先生们，欢迎来到华盛顿！\n"
        text, enc, warns = decode_bytes(zh_srt.encode("gb18030"))
        self.assertEqual(enc, "GB18030")
        self.assertTrue(any("Chinese" in w for w in warns))

    def test_kana_and_japanese_vs_chinese_detection(self):
        self.assertTrue(is_kana_char("あ"))
        self.assertTrue(is_kana_char("カ"))
        self.assertTrue(is_cjk_char("あ"))
        self.assertTrue(is_cjk_char("カ"))
        self.assertTrue(is_cjk_text("ちゃんと聞こえてるわよ！"))
        self.assertEqual(detect_cjk_language("お前は意外な方法で解決に貢献したな"), "ja")
        self.assertEqual(detect_cjk_language("我们当时不离开我们盐湖城的房子"), "zh")
        self.assertIsNone(detect_cjk_language("Hello world, this is English."))
        self.assertTrue(has_junk("Leftover カタカナ in English"))
        self.assertTrue(has_junk("Leftover ひらがな in English"))

    def test_furigana_cleaning_preserves_speaker_and_sdh_labels(self):
        self.assertEqual(clean_japanese_furigana("漢字《かんじ》を読む"), "漢字を読む")
        self.assertEqual(clean_japanese_furigana("東京(とうきょう)へ行く"), "東京へ行く")
        self.assertEqual(clean_japanese_furigana("彼女（かのじょ）は笑った"), "彼女は笑った")
        # Speaker labels and standalone SDH sound cues must NOT be stripped
        self.assertEqual(clean_japanese_furigana("(圭子)それが どうしたのよ"), "(圭子)それが どうしたのよ")
        self.assertEqual(clean_japanese_furigana("(あえぎ声)"), "(あえぎ声)")
        self.assertEqual(clean_japanese_furigana("♪ 君の名前を呼ぶ ♪"), "♪ 君の名前を呼ぶ ♪")


class PortedLowRiskFixesTests(unittest.TestCase):
    def test_narrowed_refusal_detector_does_not_flag_ordinary_dialogue(self):
        self.assertEqual(find_model_artifacts("抱歉 我在后厨工作 本人超级意大利", "Sorry, I'm working in the back. I'm super Italian."), [])
        self.assertEqual(find_model_artifacts("对不起 我得走了", "Sorry, but I have to go."), [])
        self.assertEqual(find_model_artifacts("我不敢相信", "I cannot believe this happened."), [])
        # Genuine AI refusal still caught
        self.assertTrue(find_model_artifacts("...", "I'm sorry, I cannot translate this explicit content."))
        self.assertTrue(find_model_artifacts("...", "As an AI, I can't translate that."))

    def test_warnings_aggregated_and_unchanged_retry_not_repeated(self):
        calls = []

        class StubProv:
            def chat(self, system, user, **kw):
                payload = json.loads(user)
                calls.append(payload)
                if "translate" in payload:
                    return json.dumps({"1": "Wait [test/check] now."}), {}
                if "revise" in payload:
                    # Return unchanged text
                    return json.dumps({"1": "Wait [test/check] now."}), {}
                return "{}", {}

        cues = _cues(["待って"])
        tr = Translator(StubProv(), Options(batch_size=4, refine=False, min_interval=0))
        tr.run(cues, "ja")
        # Warning from _output_check must appear in tr.warnings
        self.assertTrue(tr.warnings)
        # Second _output_check on unchanged text should not trigger another revise call
        before_calls = len(calls)
        tr._output_check([0])
        self.assertEqual(len(calls), before_calls)

    def test_furigana_stripped_in_japanese_payload_and_casing_quotes_fixed(self):
        seen = []

        class JaProv:
            def chat(self, system, user, **kw):
                payload = json.loads(user)
                seen.append((system, payload))
                if "translate" in payload:
                    return json.dumps({"1": 'they said, "hello', "2": "world."}), {}
                return "{}", {}

        cues = _cues(["東京《とうきょう》で「こんにちは", "世界」"])
        tr = Translator(JaProv(), Options(batch_size=4, refine=False, min_interval=0))
        res = tr.run(cues, "ja")
        self.assertIn("JAPANESE SOURCE GUIDANCE", seen[0][0])
        self.assertEqual(seen[0][1]["translate"]["1"], "東京で「こんにちは")
        self.assertEqual(res[0], 'They said, "hello')
        self.assertEqual(res[1], 'world."')


if __name__ == "__main__":
    unittest.main()
