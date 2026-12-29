"""General Saudi front end: undiacritized Saudi text -> phonemes + stress.

Built on the MSA front end (``arabic_frontend``), which supplies the letter rules, the CATT diacritizer
and the definite-article and hamzat al-wasl handling. Saudi differences:

* **Lexicon first.** ``lexicon/saudi.tsv`` gives the pronunciation of frequent words, chosen by scoring
  candidates against Saudi recordings with the forced aligner. Words with a proclitic
  (و ف ب ل ك، لل) are looked up without it.
* **Other words:** CATT diacritization (the encoder-only model: about 100 times faster than the
  encoder-decoder one the MSA voices use, and on Saudi text the two agree on 89% of words once case
  endings are dropped), then:
  - no case endings or tanween anywhere (every word is read in its pausal form), except a written
    fathatan, which stays as -an (مؤقتاً muʔaqqatan, شخصياً ʃaxsˤijjan);
  - ق is ɡ;
  - a final -ijj (nisba, final shadda on ي) is -i (صحي sˤiħħi, بسوي bsawwi);
  - the diphthongs aj / aw before a consonant are eː / oː (زين zeːn, يوم joːm); at the end of a word
    they stay (لو law, أي ʔaj): scoring against the recordings showed it.
* Stress by syllable weight, as in MSA, with eː and oː counted as long vowels.

New symbols (appended to the inventory, so existing token ids do not change): ɡ, eː, oː.

Lexicon entries are the word as said on its own. For a word with the definite article the entry
leaves out the article's vowel and glottal stop (الطلب -> "tˤ tˤ a l a b"); they are added at the
start of a phrase, as in the MSA front end.
"""

from functools import lru_cache
import hashlib
import os
from pathlib import Path
import re

from . import arabic_frontend as af

NEW_CONSONANTS = ["ɡ"]
NEW_VOWELS = ["eː", "oː"]
VOWELS = af.VOWELS + NEW_VOWELS
LONG = af.LONG | set(NEW_VOWELS)
CONSONANTS = sorted(set(af.CONSONANTS) | set(NEW_CONSONANTS))
PHONES = set(CONSONANTS) | set(VOWELS)
LEXICON_PATH = Path(os.environ.get("TINY_VOCA_SAUDI_LEXICON", Path(__file__).with_name("lexicon") / "saudi.tsv"))
PROCLITICS = (("و", ["w", "a"]), ("ف", ["f", "a"]), ("ب", ["b", "i"]), ("ل", ["l", "i"]), ("ك", ["k", "a"]))
# Words that shrink and join a following article in connected speech: "على الإزعاج" is said ʕa-lʔizʕaːdʒ.
CONTRACTED_BEFORE_ARTICLE = {"على": ("ʕ", "a")}
_HARAKAT = re.compile(r"[ً-ْٰ]")


_diacritizer = None


def diacritize(phrases, batch_size=32):
    """Fully vowelled phrases from CATT's encoder-only model."""
    global _diacritizer
    if _diacritizer is None:
        from catt_tashkeel import CATTEncoderOnly
        _diacritizer = CATTEncoderOnly()
    todo = [p for p in phrases if p.strip()]
    out = iter(_diacritizer.do_tashkeel_batch(todo, batch_size=batch_size, verbose=False)) if todo else iter([])
    return [next(out).strip() if p.strip() else "" for p in phrases]


def bare(word):
    """The lexicon key of a word: no diacritics or tatweel."""
    return _HARAKAT.sub("", word).replace("ـ", "")


@lru_cache(maxsize=None)
def _load(path):
    entries = {}
    if not Path(path).exists():
        return entries
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        word, phones = line.split("\t")[:2]
        symbols = phones.split()
        unknown = [p for p in symbols if p not in PHONES]
        if unknown:
            raise ValueError(f"{path}:{number}: unknown phonemes {unknown} for {word!r}")
        entries[bare(word)] = tuple(symbols)
    return entries


def lexicon():
    return _load(str(LEXICON_PATH))


def lexicon_hash():
    return hashlib.sha256(LEXICON_PATH.read_bytes()).hexdigest() if LEXICON_PATH.exists() else None


def has_article(word):
    return word.startswith("ال") and len(word) > 3


VOWEL_FINAL_LETTERS = set("ةاىيو")


def canonical_entry(phones, word):
    """A pronunciation as a lexicon entry: without the article's phrase-initial ʔa (added at the
    start of a phrase) and, for a word written with a final consonant letter, without a final short
    vowel (a helper vowel the sentence context adds)."""
    phones = list(phones)
    if has_article(word) and phones[:2] == ["ʔ", "a"]:
        phones = phones[2:]
    if word[-1:] not in VOWEL_FINAL_LETTERS and len(phones) > 2 and phones[-1] in ("a", "i", "u", "ɑ"):
        phones = phones[:-1]
    return tuple(phones)


def from_lexicon(word, entries):
    """``(phones, article)`` for a lexicon word, also with a proclitic in front; None if unknown."""
    if word in entries:
        return list(entries[word]), has_article(word)
    if word.startswith("لل") and "ا" + word[1:] in entries:        # li + (a)l + noun
        return ["l", "i"] + list(entries["ا" + word[1:]]), False
    for letter, phones in PROCLITICS:
        rest = word[len(letter):]
        if word.startswith(letter) and rest in entries:
            entry = list(entries[rest])
            if letter == "و" and len(entry) > 1 and entry[0] not in VOWELS and entry[1] not in VOWELS:
                phones = ["w", "i"]                    # wi- before two consonants: وشوية wiʃwajja
            return phones + entry, False
    return None


def saudi_rules(phones, written):
    """CATT word phones (pausal) -> Saudi phones. ``written`` is the word as given, before CATT."""
    out = ["ɡ" if p == "q" else p for p in phones]
    if written.endswith(("ً", "اً", "ًا")) and out and out[-1] in ("aː", "ɑː"):
        out[-1:] = ["a", "n"]
    if len(out) > 3 and out[-3:] == ["i", "j", "j"]:
        out[-3:] = ["i"]
    return out


def monophthongs(phones):
    """aj / aw before a consonant -> eː / oː. Not at the word end, before a vowel or in a doubled j / w."""
    out, k = [], 0
    while k < len(phones):
        p = phones[k]
        nxt = phones[k + 1] if k + 1 < len(phones) else None
        after = phones[k + 2] if k + 2 < len(phones) else None
        if p in ("a", "ɑ") and nxt in ("j", "w") and after is not None and after not in VOWELS and after != nxt:
            out.append("eː" if nxt == "j" else "oː")
            k += 2
            continue
        out.append(p)
        k += 1
    return out


def syllable_stress(phones):
    """``af.syllable_stress`` with eː and oː counted as long vowels."""
    vowels = [k for k, p in enumerate(phones) if p in VOWELS]
    if not vowels:
        return None
    weights = []
    for j, k in enumerate(vowels):
        coda = (vowels[j + 1] - k - 2) if j + 1 < len(vowels) else (len(phones) - k - 1)
        coda = max(coda, 0)
        weights.append((k, 1 if (phones[k] not in LONG and coda == 0) else (2 if (phones[k] in LONG) + coda == 1 else 3)))
    if len(weights) == 1:
        return weights[0][0]
    if weights[-1][1] == 3:
        return weights[-1][0]
    if weights[-2][1] >= 2 or len(weights) == 2:
        return weights[-2][0]
    return weights[-3][0]


def word_phones(written, diacritized, first_in_phrase, entries):
    """Phones of one word and whether it starts with an elidable article/wasl."""
    key = bare(written)
    found = from_lexicon(key, entries)
    if found is not None:
        phones, article = found
        if article and first_in_phrase:
            phones = ["ʔ", "a"] + phones
        return phones, article, "lexicon"
    seq, wasl = af.word_phones(diacritized, first_in_phrase, True)
    return saudi_rules([p for p, _ in seq], written), wasl, "rules"


def phonemize(text, diacritized=None, entries=None):
    """text -> ``af.Result`` with Saudi phones. ``Phone.optional`` is never set."""
    entries = lexicon() if entries is None else entries
    parts = af.split_phrases(text)
    dia = diacritized if diacritized is not None else diacritize([p for p, _ in parts])
    res = af.Result(phrases=dia)
    res.phones.append(af.Phone("^", -1))
    res.sources = []
    index = 0
    for (phrase, punct), dphrase in zip(parts, dia):
        written, vowelled = phrase.split(), dphrase.split()
        if len(written) != len(vowelled):              # CATT merged or split a word: use its words
            written = [bare(w) for w in vowelled]
        words = []
        for j, (w, d) in enumerate(zip(written, vowelled)):
            phones, wasl, source = word_phones(w, d, j == 0, entries)
            words.append([phones, wasl])
            res.sources.append(source)
        for j in range(len(words) - 1):                # على before the article: ʕa + l- ("عالإزعاج")
            if bare(written[j]) in CONTRACTED_BEFORE_ARTICLE and words[j + 1][1]:
                words[j][0] = list(CONTRACTED_BEFORE_ARTICLE[bare(written[j])])
        for j in range(1, len(words)):                 # helping vowel before an elided article
            previous = words[j - 1][0]
            if words[j][1] and previous and previous[-1] not in VOWELS:
                previous.append("i")
            elif words[j][1] and previous and previous[-1] in LONG and previous[-1] in ("aː", "iː", "uː", "ɑː"):
                previous[-1] = {"aː": "a", "iː": "i", "uː": "u", "ɑː": "ɑ"}[previous[-1]]
        for j, (phones, _) in enumerate(words):
            if not phones:
                continue
            phones = monophthongs(af.emphasis(phones))
            stressed = syllable_stress(phones)
            if j:
                res.phones.append(af.Phone(" ", -1))
            for k, p in enumerate(phones):
                res.phones.append(af.Phone(p, index, 1 if k == stressed else 0))
            index += 1
        res.phones.append(af.Phone(punct, -1) if punct else af.Phone(" ", -1))
    if res.phones[-1].p == " ":
        res.phones.pop()
    res.phones.append(af.Phone("$", -1))
    return res


if __name__ == "__main__":
    import sys
    for line in sys.argv[1:] or ["يا هلا فيك، تقدر تشوف التفاصيل من التطبيق هالحين.", "خلال دقيقة بنرسل لك رابط مؤقتاً على جوالك."]:
        r = phonemize(line)
        print(line)
        print("   ", af.show(r))
