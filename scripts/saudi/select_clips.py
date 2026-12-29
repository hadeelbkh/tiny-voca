"""Choose the Saudi training clips from the collected metadata (no audio is downloaded).

Rules, per voice:
* transcript = ``spoken_text`` (what the TTS was given: numbers already written out the Saudi way);
* only Arabic letters, spaces and punctuation: no Latin letters, digits or other symbols;
* duration within [--min-seconds, --max-seconds];
* clips whose text reads a long digit string ("ثلاثة ثلاثة واحد ثمانية ...") are capped at
  --max-digit-share of the voice's training hours, so the voices learn ordinary speech;
* clips come from as few parquet files as possible, to keep the later audio download small;
* validation and test sentences are chosen by a hash of the text, so the choice is stable,
  and no text appears in two splits.

    python scripts/saudi/select_clips.py --metadata data/saudi/metadata.parquet --output data/saudi/selection.parquet \
        --voice sara=SARA_FOLDER --voice salman=SALMAN_FOLDER
"""

import argparse
import hashlib
from pathlib import Path
import re

import pandas as pd

NOT_ALLOWED = re.compile(r"[^ء-غف-ْٰٱ\s.,!?؟،؛:…\-]")
DIGIT_WORDS = {"صفر", "واحد", "اثنين", "اثنان", "ثلاثة", "ثلاث", "أربعة", "أربع", "خمسة", "خمس", "ستة", "ست", "سبعة",
               "سبع", "ثمانية", "ثماني", "ثمان", "تسعة", "تسع"}


def clean(text):
    return isinstance(text, str) and text.strip() != "" and not NOT_ALLOWED.search(text)


def digit_run(text, length=4):
    """True when ``length`` or more digit names follow each other (a code read digit by digit)."""
    run = 0
    for word in re.findall(r"[ء-ي]+", re.sub(r"[ً-ْ]", "", text)):
        run = run + 1 if word in DIGIT_WORDS else 0
        if run >= length:
            return True
    return False


def text_hash(text):
    return hashlib.sha256(text.strip().encode()).hexdigest()


def choose(frame, hours, held_out, max_digit_share):
    """Train/validation/test rows of one voice, filling from the richest parquet files first."""
    frame = frame.assign(hash=frame.spoken_text.map(text_hash)).drop_duplicates("hash")
    frame = frame.sort_values("hash")                     # stable, content-based order
    order = frame.groupby("parquet_file").duration.sum().sort_values(ascending=False).index
    need = hours * 3600 + frame.duration.mean() * 2 * held_out * 1.5
    files, total = [], 0.0
    for name in order:
        files.append(name)
        total += frame.loc[frame.parquet_file == name, "duration"].sum()
        if total >= need:
            break
    pool = frame[frame.parquet_file.isin(files)]
    plain, digits = pool[~pool.digits], pool[pool.digits]
    test = plain.iloc[:held_out]
    validation = plain.iloc[held_out:2 * held_out]
    rest_plain, budget = plain.iloc[2 * held_out:], hours * 3600
    digits = digits[digits.duration.cumsum() <= budget * max_digit_share]
    train = pd.concat([rest_plain[rest_plain.duration.cumsum() <= budget - digits.duration.sum()], digits])
    return pd.concat([train.assign(split="train"), validation.assign(split="validation"), test.assign(split="test")]), files


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--voice", action="append", required=True, metavar="NAME=FOLDER",
                        help="A voice and its dataset folder, e.g. --voice sara=FOLDER (repeat per voice)")
    parser.add_argument("--hours", type=float, default=10.0, help="Training hours per voice")
    parser.add_argument("--held-out", type=int, default=100, help="Validation clips per voice (and as many test clips)")
    parser.add_argument("--min-seconds", type=float, default=1.5)
    parser.add_argument("--max-seconds", type=float, default=20.0)
    parser.add_argument("--max-digit-share", type=float, default=0.05)
    args = parser.parse_args()
    meta = pd.read_parquet(args.metadata)
    meta["voice_folder"] = meta.parquet_file.str.split("/").str[-2]
    chosen, report = [], []
    voices = dict(v.split("=", 1) for v in args.voice)
    for voice, folder in voices.items():
        rows = meta[meta.voice_folder == folder]
        ok = rows.spoken_text.map(clean) & rows.duration.between(args.min_seconds, args.max_seconds)
        rows = rows[ok].assign(digits=lambda f: f.spoken_text.map(digit_run))
        picked, files = choose(rows, args.hours, args.held_out, args.max_digit_share)
        picked = picked.assign(voice=voice, id=lambda f: voice + "-" + f.audio_file.str.rsplit("/", n=1).str[-1].str.removesuffix(".wav"))
        chosen.append(picked)
        for split, part in picked.groupby("split"):
            report.append({"voice": voice, "split": split, "clips": len(part), "hours": round(part.duration.sum() / 3600, 2),
                           "median_s": round(part.duration.median(), 1), "digit_strings": int(part.digits.sum())})
        report.append({"voice": voice, "split": f"(eligible {ok.mean():.0%} of {len(ok)}; {len(files)} parquet files)"})
    result = pd.concat(chosen)
    for split in ("validation", "test"):
        other = set(result.loc[result.split != split, "hash"])
        assert not other & set(result.loc[result.split == split, "hash"]), f"text shared between {split} and another split"
    assert result.id.is_unique
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.drop(columns=["voice_folder"]).to_parquet(args.output, index=False)
    print(pd.DataFrame(report).to_string(index=False))
    print("\nparquet files to download:")
    for name in sorted(result.parquet_file.unique()):
        print("  " + name)


if __name__ == "__main__":
    main()
