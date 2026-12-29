"""Build the Saudi lexicon the front end reads from the scoring results (and a human review).

Each scored word gets the pronunciation that won against the recordings; words without audio keep
their automatic reading only with ``--with-unscored``. The review file (``scripts/saudi/review.tsv``:
word, A, B, choice, ...) overrides the scores: choice A or B picks that option, phonemes replace
both, ``-`` leaves the word to the rules, and an empty choice keeps the scored winner. Entries are written in the lexicon
convention (``saudi_frontend.canonical_entry``) and checked against the phoneme inventory.

Columns of the output: word, phonemes, source (audio = clear winner, audio-uncertain = flagged
winner, minor = winner differs from the runner-up in one short vowel only, rules = automatic
reading without audio, reviewed = from the review file). Fixes in ``scripts/saudi/lexicon_fixes.tsv`` (word, phonemes, source),
made after listening to the trained model, are applied last: they replace or add entries.

    python scripts/saudi/build_lexicon.py --scores data/saudi/lexicon/scores.tsv \
        --output src/tiny_voca/lexicon/saudi.tsv [--review scripts/saudi/review.tsv]
"""

import argparse
from pathlib import Path

import pandas as pd

from tiny_voca import saudi_frontend as saudi

SOURCES = {"": "audio", "check": "audio-uncertain", "minor": "minor", "no audio": "rules"}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--review", type=Path)
    parser.add_argument("--fixes", type=Path, default=Path(__file__).with_name("lexicon_fixes.tsv"))
    parser.add_argument("--with-unscored", action="store_true", help="Also list words without audio (their rule reading)")
    parser.add_argument("--without-uncertain", action="store_true", help="Leave flagged (check) words to the rules")
    args = parser.parse_args()
    scores = pd.read_csv(args.scores, sep="\t", keep_default_na=False)
    review = {}
    if args.review and args.review.exists():
        table = pd.read_csv(args.review, sep="\t", comment="#", keep_default_na=False, dtype=str)
        for r in table.itertuples():
            choice = r.choice.strip()
            if choice:
                review[r.word] = {"A": r.A, "B": r.B}.get(choice.upper(), choice)
    rows = []
    for r in scores.itertuples():
        source = SOURCES[r.flag]
        phones = r.best
        if r.word in review:
            if review[r.word] == "-":
                continue
            phones, source = review[r.word], "reviewed"
        elif source == "rules" and not args.with_unscored or source == "audio-uncertain" and args.without_uncertain:
            continue
        if not phones:
            continue
        entry = saudi.canonical_entry(phones.split(), r.word) if source != "reviewed" else tuple(phones.split())
        unknown = [p for p in entry if p not in saudi.PHONES]
        if unknown:
            raise ValueError(f"{r.word}: unknown phonemes {unknown}")
        rows.append((r.word, " ".join(entry), source))
    if args.fixes and args.fixes.exists():
        fixes = pd.read_csv(args.fixes, sep="\t", comment="#", header=None, names=["word", "phones", "source"],
                            keep_default_na=False, dtype=str)
        for f in fixes.itertuples():
            unknown = [p for p in f.phones.split() if p not in saudi.PHONES]
            if unknown:
                raise ValueError(f"{f.word}: unknown phonemes {unknown}")
            rows = [row for row in rows if row[0] != f.word] + [(f.word, f.phones, f.source)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    header = "# Saudi pronunciation lexicon. word<TAB>phonemes<TAB>source. Built by scripts/saudi/build_lexicon.py\n"
    args.output.write_text(header + "".join(f"{w}\t{p}\t{s}\n" for w, p, s in rows), encoding="utf-8")
    print(pd.Series([s for _, _, s in rows]).value_counts().to_string())
    print(f"{len(rows)} entries -> {args.output}")


if __name__ == "__main__":
    main()
