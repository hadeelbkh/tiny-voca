"""Modern Standard Arabic front end: text -> phoneme tokens with a stress feature.

Same interface as the English front end it replaces (text_english.py), so the model, annotation
and training code are unchanged. The pipeline is in ``arabic_frontend``:

  undiacritized text -> phrases (split at punctuation) -> CATT diacritizer -> MSA rules -> phonemes

* A token is one phoneme; geminates are two identical consonant tokens.
* Stress (0/1) is a parallel feature from MSA syllable weight, not a token.
* Punctuation, word boundaries and the utterance edges are tokens that may last zero frames.
* ``Phonemized.optional`` marks case endings inside a phrase. The aligner keeps one only when
  the recording has it; inference always says them (formal MSA).

Two dialects share one symbol inventory: ``arabic`` (MSA, the default) and ``saudi`` (``saudi_frontend``:
Saudi lexicon, no case endings, ق as ɡ, eː / oː). The Saudi symbols ɡ eː oː are appended, so MSA token ids are
unchanged. Each voice speaks one dialect by default (``VOICE_DIALECTS``); ``phonemize(text, dialect)``
can override it.

Diacritizations can be served from a cache (``TINY_VOCA_DIACRITIZED`` = jsonl of {"p", "d"}) so
annotation and training use exactly the vowels that were aligned.
"""

from dataclasses import dataclass, field
import hashlib
import json
import os

from . import arabic_frontend as af
from . import saudi_frontend as sf

FRONTEND_VERSION = "ar-1+sa-1"
FRONTENDS = ("arabic", "saudi")
FRONTEND_VARIABLE = "TINY_VOCA_FRONTEND"
_frontend = os.environ.get(FRONTEND_VARIABLE, "arabic")
if _frontend not in FRONTENDS:
    raise ValueError(f"{FRONTEND_VARIABLE} must be one of {FRONTENDS}, not {_frontend!r}")
# The dialect each voice was trained on; voices not listed speak MSA.
VOICE_DIALECTS = {"sara": "saudi", "salman": "saudi"}

PAD, BOS, EOS, SP, UNK = "<pad>", "<bos>", "<eos>", "<sp>", "<unk>"
SPECIALS = (PAD, BOS, EOS, SP, UNK)
PUNCTUATION = (",", ".", "?", "!", ";", ":", "…")
_PUNCT_MAP = {"،": ",", ",": ",", ".": ".", "؟": "?", "?": "?", "!": "!", "؛": ";", ";": ";", ":": ":", "…": "…"}
SAUDI_PHONES = tuple(sf.NEW_CONSONANTS + sf.NEW_VOWELS)
CONSONANTS = tuple(af.CONSONANTS) + tuple(sf.NEW_CONSONANTS)
VOWELS = tuple(af.VOWELS) + tuple(sf.NEW_VOWELS)
PHONES = tuple(af.CONSONANTS) + tuple(af.VOWELS) + SAUDI_PHONES
# Append-only: changing the order or removing a symbol invalidates checkpoints.
SYMBOLS = SPECIALS + PUNCTUATION + PHONES
SYMBOL_TO_ID = {symbol: index for index, symbol in enumerate(SYMBOLS)}
PHONE_SET = frozenset(PHONES)
PHONE_IDS = frozenset(SYMBOL_TO_ID[p] for p in PHONES) | {SYMBOL_TO_ID[UNK]}
VOICELESS = frozenset(af.VOICELESS)
VOWEL_SET = frozenset(VOWELS)


class NothingToPronounce(ValueError):
    """The text has no Arabic word to say."""


@dataclass(frozen=True)
class Phonemized:
    symbols: tuple
    ids: tuple
    stress: tuple
    unknown: tuple
    optional: tuple = field(default=())
    diacritized: tuple = field(default=())

    def __len__(self):
        return len(self.ids)


def frontend():
    return _frontend


def set_frontend(name):
    """The default dialect of ``phonemize`` in this process."""
    global _frontend
    if name not in FRONTENDS:
        raise ValueError(f"front end must be one of {FRONTENDS}, not {name!r}")
    _frontend = name


def dialect_for(voice):
    return VOICE_DIALECTS.get(voice, "arabic")


def frontend_identity():
    return {"frontend_version": FRONTEND_VERSION, "phonemizer": "tiny_voca.arabic_frontend+saudi_frontend",
            "diacritizer": "catt-tashkeel v2: ed_model (MSA), eo_model (Saudi)", "symbols": list(SYMBOLS), "saudi_lexicon": sf.lexicon_hash(),
            "voice_dialects": VOICE_DIALECTS}


def frontend_runtime():
    return {"phonemizer": hashlib.sha256(open(af.__file__, "rb").read()).hexdigest(),
            "saudi_phonemizer": hashlib.sha256(open(sf.__file__, "rb").read()).hexdigest()}


def frontend_fingerprint():
    return hashlib.sha256(json.dumps(frontend_identity(), sort_keys=True, ensure_ascii=False).encode()).hexdigest()


_cache = None


def _diacritized(phrases, dialect="arabic"):
    """CATT output per phrase. MSA uses the encoder-decoder model, Saudi the encoder-only one."""
    global _cache
    if _cache is None:
        _cache = {"arabic": {}, "saudi": {}}
        for name, variable in (("arabic", "TINY_VOCA_DIACRITIZED"), ("saudi", "TINY_VOCA_DIACRITIZED_SAUDI")):
            path = os.environ.get(variable)
            if path and os.path.exists(path):
                with open(path, encoding="utf-8") as f:
                    for line in f:
                        r = json.loads(line); _cache[name][r["p"]] = r["d"]
    cache = _cache[dialect]
    missing = [p for p in phrases if p not in cache]
    if missing:
        for p, d in zip(missing, (sf if dialect == "saudi" else af).diacritize(missing)):
            cache[p] = d
    return [cache[p] for p in phrases]


def diacritize_texts(texts, dialect, save=None):
    """Diacritize every phrase of ``texts`` in one batched CATT call (later ``phonemize`` calls hit the cache).
    With ``save``: write the diacritizations of these phrases there ({"p", "d"} jsonl, the ``TINY_VOCA_DIACRITIZED``
    format), so training and evaluation can read exactly the vowels that were aligned."""
    phrases = list(dict.fromkeys(p for t in texts for p, _ in af.split_phrases(t)))
    done = _diacritized(phrases, dialect)
    if save:
        temporary = str(save) + ".tmp"
        with open(temporary, "w", encoding="utf-8") as f:
            for p, d in zip(phrases, done):
                f.write(json.dumps({"p": p, "d": d}, ensure_ascii=False) + "\n")
        os.replace(temporary, save)
    return len(phrases)


def phonemize(text, dialect=None):
    """text -> Phonemized. ``dialect``: "arabic" (MSA) or "saudi"; default: the process front end."""
    dialect = dialect or _frontend
    if dialect not in FRONTENDS:
        raise ValueError(f"dialect must be one of {FRONTENDS}, not {dialect!r}")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must not be empty")
    parts = af.split_phrases(text)
    if not parts:
        raise NothingToPronounce("the text has nothing to pronounce")
    module = sf if dialect == "saudi" else af
    res = module.phonemize(text, _diacritized([p for p, _ in parts], dialect))
    symbols, stress, optional = [], [], []
    for x in res.phones:
        if x.p == "^": s = BOS
        elif x.p == "$": s = EOS
        elif x.p == " ": s = SP
        elif x.word < 0: s = _PUNCT_MAP.get(x.p, ",")
        else: s = x.p
        if s in PUNCTUATION and symbols and symbols[-1] in PUNCTUATION:
            continue
        if s in PUNCTUATION and symbols and symbols[-1] == SP:
            symbols.pop(); stress.pop(); optional.pop()
        symbols.append(s); stress.append(x.stress); optional.append(int(x.optional))
    if not any(s in PHONE_SET for s in symbols):
        raise NothingToPronounce("the text has nothing to pronounce")
    return Phonemized(tuple(symbols), tuple(SYMBOL_TO_ID[s] for s in symbols), tuple(stress), (),
                      tuple(optional), tuple(res.phrases))


def drop(ph, remove):
    """Copy of ``ph`` without the token positions in ``remove`` (dropped optional case endings)."""
    remove = set(remove)
    keep = [i for i in range(len(ph.symbols)) if i not in remove]
    pick = lambda seq: tuple(seq[i] for i in keep) if seq else seq
    return Phonemized(pick(ph.symbols), pick(ph.ids), pick(ph.stress), ph.unknown, pick(ph.optional), ph.diacritized)


def is_phone(token_ids):
    return [int(i) in PHONE_IDS for i in token_ids]
