"""Write the human review file for the Saudi lexicon: the most frequent words the scoring left unclear.

Each row gives the two best readings from the scores (A = best, B = runner-up), what the phoneme recogniser
heard, and one training clip that contains the word. Choices already written in an earlier review file are kept.

    python scripts/saudi/make_review.py --scores data/saudi/lexicon_r3/scores.tsv \
        --clips data/saudi/clips/train.parquet --output scripts/saudi/review.tsv [--words 150]
"""

import argparse
import difflib
import re
from pathlib import Path

import pandas as pd

from tiny_voca import saudi_frontend as sf

WORD = re.compile(r"[ء-يً-ْٰ]+")
HEADER = """# Saudi lexicon review: the {n} most frequent words the recordings could not decide.
# For each word, write in the "choice" column:
#   A      the first option is right
#   B      the second option is right
#   phonemes separated by spaces, if neither is right (same symbols as the options)
#   -      leave the word to the automatic rules
# Leave "choice" empty to skip a word (option A is used).
# "A → B" = the only part where the two options differ ("(none)" = that sound is missing in that option).
# heard = what the phoneme recogniser heard (noisy: it often misses ʕ ʔ h). example = a training clip with the word.
"""


def difference(a, b):
    """What changes from option A to option B, e.g. "oː → uː" or "a → (none)"."""
    a, b, parts = a.split(), b.split(), []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b).get_opcodes():
        if op != "equal":
            parts.append(f"{' '.join(a[i1:i2]) or '(none)'} → {' '.join(b[j1:j2]) or '(none)'}")
    return " ; ".join(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--clips", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--words", type=int, default=150)
    args = parser.parse_args()

    scores = pd.read_csv(args.scores, sep="\t", keep_default_na=False)
    unclear = scores[scores.flag == "check"].sort_values("count", ascending=False).head(args.words)

    earlier = {}
    if args.output.exists():
        old = pd.read_csv(args.output, sep="\t", comment="#", keep_default_na=False, dtype=str)
        earlier = {r.word: r.choice for r in old.itertuples() if r.choice.strip()}

    wanted = set(unclear.word)
    examples = {}
    clips = pd.read_parquet(args.clips, columns=["id", "text"])
    for clip_id, text in zip(clips.id, clips.text):
        for word in {sf.bare(w) for w in WORD.findall(text)} & wanted:
            if word not in examples or len(text) < len(examples[word][1]):
                examples[word] = (clip_id, text)

    rows = []
    for r in unclear.itertuples():
        clip_id, text = examples.get(r.word, ("", ""))
        rows.append({
            "word": r.word, "A": r.best, "B": r.runner_up, "choice": earlier.get(r.word, ""),
            "A → B": difference(r.best, r.runner_up),
            "count": r.count, "heard": r.heard.split(" | ")[0], "clip": clip_id, "example": text[:110],
        })
    with args.output.open("w", encoding="utf-8") as stream:
        stream.write(HEADER.format(n=len(rows)))
        pd.DataFrame(rows).to_csv(stream, sep="\t", index=False)
    kept = sum(1 for row in rows if row["choice"])
    print(f"wrote {len(rows)} words to {args.output} ({kept} earlier choices kept)")


if __name__ == "__main__":
    main()
