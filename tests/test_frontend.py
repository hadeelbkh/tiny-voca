"""MSA and Saudi front ends. The diacritics are given by hand, so the CATT models are not needed."""

import unittest

from tiny_voca import arabic_frontend as af
from tiny_voca import saudi_frontend as sf
from tiny_voca import text
from tiny_voca.config import Config

LEXICON = {"الوقت": ("l", "w", "a", "ɡ", "t"), "سيارة": ("s", "a", "j", "j", "aː", "r", "a")}


def phones(result):
    return " ".join(p.p for p in result.phones)


class InventoryTests(unittest.TestCase):
    def test_the_saudi_symbols_come_after_the_msa_ones(self):
        # v2.1 was trained on the first 49 symbols; their ids must not move.
        self.assertEqual(len(text.SYMBOLS), 52)
        self.assertEqual(text.SYMBOLS[-3:], ("ɡ", "eː", "oː"))
        self.assertEqual(Config().vocab_size, len(text.SYMBOLS))
        for symbol in ("ɡ", "eː", "oː"):
            self.assertIn(symbol, text.PHONE_SET)
        self.assertIn("eː", text.VOWEL_SET)

    def test_each_voice_speaks_its_dialect(self):
        self.assertEqual(text.dialect_for("sara"), "saudi")
        self.assertEqual(text.dialect_for("salman"), "saudi")
        self.assertEqual(text.dialect_for("a000"), "arabic")
        with self.assertRaisesRegex(ValueError, "dialect must be one of"):
            text.phonemize("مرحبا", "egyptian")

    def test_the_lexicon_is_part_of_the_front_end_identity(self):
        self.assertGreater(len(sf.lexicon()), 1000)
        self.assertEqual(text.frontend_identity()["saudi_lexicon"], sf.lexicon_hash())
        for entry in sf.lexicon().values():
            self.assertTrue(set(entry) <= sf.PHONES, entry)


class SaudiRuleTests(unittest.TestCase):
    def test_qaf_is_g_in_saudi_and_q_in_msa(self):
        self.assertEqual(phones(sf.phonemize("قال", ["قَالَ"], entries={})), "^ ɡ aː l $")
        self.assertEqual(phones(af.phonemize("قال", ["قَالَ"])), "^ q ɑː l $")

    def test_diphthongs_become_long_vowels_only_before_a_consonant(self):
        self.assertEqual(sf.monophthongs(["b", "a", "j", "t"]), ["b", "eː", "t"])
        self.assertEqual(sf.monophthongs(["j", "a", "w", "m"]), ["j", "oː", "m"])
        self.assertEqual(sf.monophthongs(["l", "a", "w"]), ["l", "a", "w"])                  # word end: law
        self.assertEqual(sf.monophthongs(["h", "a", "j", "a"]), ["h", "a", "j", "a"])        # before a vowel
        self.assertEqual(sf.monophthongs(["s", "a", "j", "j", "aː"]), ["s", "a", "j", "j", "aː"])  # doubled j
        self.assertEqual(phones(sf.phonemize("بيت", ["بَيْت"], entries={})), "^ b eː t $")

    def test_long_monophthongs_make_a_heavy_syllable(self):
        self.assertEqual(sf.syllable_stress(["m", "a", "k", "eː", "n", "a"]), 3)            # heavy penult: stressed
        self.assertEqual(sf.syllable_stress(["m", "a", "k", "a", "n", "a"]), 1)             # light penult: antepenult


class LexiconTests(unittest.TestCase):
    def test_the_lexicon_wins_over_the_rules(self):
        self.assertEqual(phones(sf.phonemize("الوقت", ["اَلْوَقْتُ"], entries=LEXICON)), "^ ʔ a l w a ɡ t $")

    def test_an_article_after_a_consonant_gets_a_helping_vowel(self):
        self.assertEqual(phones(sf.phonemize("كم الوقت", ["كَمْ اَلْوَقْتُ"], entries=LEXICON)), "^ k a m i   l w a ɡ t $")

    def test_ala_joins_a_following_article(self):
        entries = {**LEXICON, "على": ("ʕ", "a", "l", "a")}
        self.assertEqual(phones(sf.phonemize("على الوقت", ["عَلَى اَلْوَقْتِ"], entries=entries)), "^ ʕ a   l w a ɡ t $")
        self.assertEqual(phones(sf.phonemize("على سيارة", ["عَلَى سَيَّارَة"], entries=entries)), "^ ʕ a l a   s a j j aː r ɑ $")

    def test_a_proclitic_in_front_of_a_lexicon_word(self):
        self.assertEqual(phones(sf.phonemize("وسيارة", ["وَسَيَّارَة"], entries=LEXICON)), "^ w a s a j j aː r ɑ $")

    def test_wa_is_wi_before_two_consonants(self):
        entries = {**LEXICON, "شوية": ("ʃ", "w", "a", "j", "j", "a")}
        self.assertEqual(phones(sf.phonemize("وشوية", ["وَشَوِيَّة"], entries=entries)), "^ w i ʃ w a j j a $")

    def test_entries_are_stored_without_context_vowels(self):
        # The article's ʔa is added at the start of a phrase; a final short vowel after a consonant
        # letter is a helping vowel from the sentence. A vowel the spelling ends in is kept.
        self.assertEqual(sf.canonical_entry(["ʔ", "a", "l", "w", "a", "ɡ", "t", "u"], "الوقت"), ("l", "w", "a", "ɡ", "t"))
        self.assertEqual(sf.canonical_entry(["s", "a", "j", "j", "aː", "r", "a"], "سيارة"), ("s", "a", "j", "j", "aː", "r", "a"))


if __name__ == "__main__":
    unittest.main()
