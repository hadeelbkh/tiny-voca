"""Frequent Saudi words with their automatic reading: the starting point of the Saudi lexicon.

1. Counts words (diacritics removed) in the clean ``spoken_text`` of the chosen voices.
2. Diacritizes the training sentences with CATT's encoder-only model, as the Saudi front end does (cached in ``<output-dir>/catt.jsonl``) and reads each
   word with the Saudi rules and NO lexicon, in context. A word's automatic reading is its most
   frequent reading.
3. Writes ``<output-dir>/candidates.tsv``: word, count (all sentences), audio_clips (training clips
   containing it), auto, candidates. ``candidates`` holds extra pronunciations, ``|``-separated;
   rule variants are filled in automatically (ɡ->q, eː/oː->aj/aw) and more can be added by hand.

    python scripts/saudi/lexicon_candidates.py --metadata data/saudi/metadata.parquet \
        --clips data/saudi/clips/train.parquet --output-dir data/saudi/lexicon --top 2000 \
        --folders SARA_FOLDER SALMAN_FOLDER
"""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

import pandas as pd
import pyarrow.parquet as pq

from tiny_voca import arabic_frontend as af
from tiny_voca import saudi_frontend as sf

WORD = re.compile(r"[ء-يً-ْٰ]+")


def diacritize_cached(phrases, cache):
    known = {}
    if cache.exists():
        for line in cache.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            known[record["p"]] = record["d"]
    todo = sorted({p for p in phrases if p not in known})
    if todo:
        print(f"diacritizing {len(todo)} phrases with CATT", flush=True)
        with cache.open("a", encoding="utf-8") as stream:
            for start in range(0, len(todo), 512):
                chunk = todo[start:start + 512]
                for p, d in zip(chunk, sf.diacritize(chunk)):
                    known[p] = d
                    stream.write(json.dumps({"p": p, "d": d}, ensure_ascii=False) + "\n")
                print(f"  {min(start + 512, len(todo))}/{len(todo)}", flush=True)
    return known


def readings(text, known):
    """[(bare word, phones)] of one sentence with the Saudi rules and no lexicon."""
    parts = af.split_phrases(text)
    result = sf.phonemize(text, [known[p] for p, _ in parts], entries={})
    words = defaultdict(list)
    for phone in result.phones:
        if phone.word >= 0:
            words[phone.word].append(phone.p)
    written = [sf.bare(w) for p, _ in parts for w in p.split()]
    if len(written) != len(words):
        return []
    return [(w, " ".join(words[i])) for i, w in enumerate(written)]


def variants(auto):
    phones = auto.split()
    out = []
    if "ɡ" in phones:
        out.append(" ".join("q" if p == "ɡ" else p for p in phones))
    if "eː" in phones or "oː" in phones:
        back = []
        for p in phones:
            back += ["a", "j"] if p == "eː" else ["a", "w"] if p == "oː" else [p]
        out.append(" ".join(back))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--clips", type=Path, required=True, help="Training clips (prepare.py input parquet)")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--folders", nargs="+", required=True, help="Dataset folders of the voices to count words in")
    parser.add_argument("--top", type=int, default=2000)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    meta = pd.read_parquet(args.metadata, columns=["spoken_text", "parquet_file"])
    meta = meta[meta.parquet_file.str.split("/").str[-2].isin(args.folders)]
    count = Counter(sf.bare(w) for t in meta.spoken_text.dropna() for w in WORD.findall(t))
    top = [w for w, _ in count.most_common(args.top)]
    texts = pq.read_table(args.clips, columns=["text"]).column("text").to_pylist()
    phrases = [p for t in texts for p, _ in af.split_phrases(t)]
    known = diacritize_cached(phrases, args.output_dir / "catt.jsonl")
    seen, clips = defaultdict(Counter), Counter()
    for text in texts:
        pairs = readings(text, known)
        for word in {w for w, _ in pairs}:
            clips[word] += 1
        for word, phones in pairs:
            seen[word][phones] += 1
    rows = []
    for word in top:
        auto = seen[word].most_common(1)[0][0] if seen[word] else ""
        rows.append({"word": word, "count": count[word], "audio_clips": clips[word], "auto": auto,
                     "candidates": "|".join(variants(auto)) if auto else ""})
    frame = pd.DataFrame(rows)
    frame.to_csv(args.output_dir / "candidates.tsv", sep="\t", index=False)
    covered = sum(count[w] for w in top) / sum(count.values())
    print(f"{len(top)} words cover {covered:.1%} of all words; {int((frame.audio_clips >= 3).sum())} have 3+ training clips to score")


if __name__ == "__main__":
    main()
