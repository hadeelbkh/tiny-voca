"""Score candidate pronunciations of frequent words against the Saudi training recordings.

For every training clip the phoneme recogniser (the forced aligner's wav2vec 2.0 model) runs once.
For each listed word in the clip, every candidate pronunciation is scored by the CTC log-likelihood
of the whole sentence with only that word changed; the other words keep their context reading (the
automatic Saudi reading, or ``--context`` lexicon entries). Only the word changes, so scores compare.

Candidates per word: the automatic reading, the hand-written ``candidates`` column, and automatic
variants of each (``--variants``): one or two of these changes:
  short vowel a/i/u swapped; iː<->eː; uː<->oː; eː<->aj; oː<->aw; ɡ<->q;
  a final short vowel dropped; the first short vowel dropped (Saudi bsawwi for bisawwi).
Never a deleted consonant (the recogniser under-hears ʕ ʔ h, and CTC would prefer deleting them) and
no change of gemination (CTC needs a blank between two equal labels, so a single consonant always
looks cheaper). A deleted vowel costs ``--deletion-penalty`` nats per occurrence: a short vowel is
cheap for CTC to skip whether or not it was said, and for the TTS a missing vowel is the worse error.

Back vowels (ɑ ɑː) are scored as a / aː: the front end adds backing near emphatics itself.

Seeds are cleaned first: a word with the article loses the phrase-initial ʔa (the front end adds it),
and a word written with a final consonant letter loses a final short vowel (a helper vowel the
sentence context added). A final vowel is never dropped from a word ending in ة ا ى ي و.

Hand-written candidates (``--manual``, word<TAB>a|b|c) are seeds without a deletion penalty; their
variants are charged relative to them. ``--rescore PATH`` scores only the words flagged in an earlier
scores.tsv and the hand-written ones, and keeps the earlier result for every other word.

Flags: ``check`` when the winner is not clear; ``minor`` when it is not clear but the winner and the
runner-up differ only in the quality of one short vowel, which the recogniser hears least reliably
and which matters least for the TTS.

Writes ``<output-dir>/scores.tsv``: per word the winner, the runner-up, the winner's mean margin over
the runner-up (nats per occurrence), how often it won, what the recogniser heard over the word (a
noisy hint for review) and a flag when the winner is not clear.

    python scripts/saudi/score_lexicon.py --candidates data/saudi/lexicon/candidates.tsv \
        --clips data/saudi/clips/train.parquet --output-dir data/saudi/lexicon
"""

import argparse
from collections import Counter, defaultdict
from itertools import combinations
import io
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf
import torch
from torch.nn import functional as F

from tiny_voca import arabic_frontend as af
from tiny_voca import saudi_frontend as saudi
from tiny_voca.align import ALIGNER_LABEL_FALLBACK, PhoneRecognizer, token_spans

SHORT_SWAP = {"a": ("i", "u"), "i": ("a", "u"), "u": ("a", "i")}
LONG_SWAP = {"iː": ("eː",), "eː": ("iː",), "uː": ("oː",), "oː": ("uː",)}
CONSONANT_SWAP = {"ɡ": ("q",), "q": ("ɡ",)}
SHORT = set(SHORT_SWAP)


def plain_vowels(phones):
    return tuple({"ɑ": "a", "ɑː": "aː"}.get(p, p) for p in phones)


VOWEL_FINAL_LETTERS = saudi.VOWEL_FINAL_LETTERS
clean_seed = saudi.canonical_entry


def edits(phones, word):
    """Single changes of a pronunciation: (position, replacement); None deletes, a tuple expands."""
    out = []
    for k, p in enumerate(phones):
        for r in SHORT_SWAP.get(p, ()) + LONG_SWAP.get(p, ()) + CONSONANT_SWAP.get(p, ()):
            out.append((k, r))
        if p == "eː" or p == "oː":
            out.append((k, ("a", "j" if p == "eː" else "w")))  # monophthong -> diphthong
        if p == "a" and k + 2 < len(phones) and phones[k + 1] in ("j", "w") and phones[k + 2] not in saudi.VOWELS \
                and phones[k + 2] != phones[k + 1]:                  # as the front end: not word-final, not before jj / ww
            out.append((k, "eː" if phones[k + 1] == "j" else "oː"))      # diphthong -> monophthong (k+1 removed below)
    if len(phones) > 2 and phones[-1] in SHORT and word[-1:] not in VOWEL_FINAL_LETTERS:
        out.append((len(phones) - 1, None))                     # drop a final short vowel
    if len(phones) > 3 and phones[1] in SHORT and phones[0] not in saudi.VOWELS and phones[2] not in saudi.VOWELS:
        out.append((1, None))                                   # drop the first short vowel
    return out


def variants(phones, word, depth=2, cap=80):
    phones = plain_vowels(phones)
    found = [phones]
    options = edits(phones, word)
    for count in range(1, depth + 1):
        for chosen in combinations(options, count):
            if len({k for k, _ in chosen}) < count:
                continue
            new = list(phones)
            for k, r in sorted(chosen, reverse=True):
                if r is None:
                    del new[k]
                elif isinstance(r, tuple):
                    new[k:k + 1] = list(r)
                elif r in ("eː", "oː") and phones[k] == "a":
                    new[k:k + 2] = [r]
                else:
                    new[k] = r
            new = tuple(new)
            if new not in found:
                found.append(new)
            if len(found) >= cap:
                return found
    return found


def vowel_count(phones):
    return sum(p in saudi.VOWELS for p in phones)


def sentence_words(text, known, context):
    """[(bare word, [phones])] with the context reading of every word."""
    parts = af.split_phrases(text)
    result = saudi.phonemize(text, [known[p] for p, _ in parts], entries=context)
    words = defaultdict(list)
    for phone in result.phones:
        if phone.word >= 0:
            words[phone.word].append(phone.p)
    written = [saudi.bare(w) for p, _ in parts for w in p.split()]
    return list(zip(written, (plain_vowels(words[i]) for i in range(len(words))))) if len(written) == len(words) else []


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--clips", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--context", type=Path, help="Lexicon TSV for the other words of each sentence")
    parser.add_argument("--manual", type=Path, help="Hand-written candidates: word<TAB>a|b|c")
    parser.add_argument("--rescore", type=Path, help="Earlier scores.tsv: score only its flagged words and the manual ones")
    parser.add_argument("--only", help="With --rescore: score only these words (comma-separated)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-per-word", type=int, default=30, help="Occurrences scored per word")
    parser.add_argument("--variants", type=int, default=2, help="Changes combined per automatic variant (0 = none)")
    parser.add_argument("--deletion-penalty", type=float, default=1.5, help="Nats per deleted vowel per occurrence")
    parser.add_argument("--min-margin", type=float, default=1.0, help="Flag a winner ahead of the runner-up by less (nats/occurrence)")
    parser.add_argument("--min-wins", type=float, default=0.6, help="Flag a winner that wins fewer occurrences than this")
    parser.add_argument("--limit", type=int, help="Only the first N clips (a quick test)")
    args = parser.parse_args()
    table = pd.read_csv(args.candidates, sep="\t", keep_default_na=False)
    manual = {}
    if args.manual:
        for line in args.manual.read_text(encoding="utf-8").splitlines():
            if line.strip() and not line.startswith("#"):
                word, candidates = line.split("\t")
                manual[word] = [tuple(c.split()) for c in candidates.split("|") if c.strip()]
    wanted = None
    if args.rescore:
        earlier = pd.read_csv(args.rescore, sep="\t", keep_default_na=False)
        wanted = set(earlier.loc[earlier.flag.isin(["check", "minor"]), "word"]) | set(manual)
        if args.only:
            wanted = set(args.only.split(","))
    options, penalty = {}, {}
    for r in table.itertuples():
        if not r.auto or (wanted is not None and r.word not in wanted):
            continue
        found, cost = [], []
        seeds = [clean_seed(r.auto.split(), r.word)] + [clean_seed(c.split(), r.word) for c in r.candidates.split("|") if c.strip()]
        for seed in seeds + manual.get(r.word, []):
            base = plain_vowels(seed)
            for v in (variants(seed, r.word, args.variants) if args.variants else [base]):
                if v not in found:
                    found.append(v)
                    cost.append(args.deletion_penalty * max(0, vowel_count(base) - vowel_count(v)))
        options[r.word] = found
        penalty[r.word] = np.array(cost)
    context = saudi._load(str(args.context)) if args.context else {}
    known = {}
    for line in (args.output_dir / "catt.jsonl").read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        known[record["p"]] = record["d"]
    recognizer = PhoneRecognizer(args.device, local_files_only=False)
    device = recognizer.device
    inverse = {index: label for label, index in recognizer.vocabulary.items()}
    ids = lambda phones: [recognizer.label(p) for p in phones]
    usable = lambda phones: all(p in recognizer.vocabulary or p in ALIGNER_LABEL_FALLBACK for p in phones)
    totals = defaultdict(lambda: defaultdict(float))
    wins, heard, done = defaultdict(Counter), defaultdict(Counter), Counter()
    parquet = pq.ParquetFile(args.clips)
    start, clips, scored_clips = time.time(), 0, 0
    for batch in parquet.iter_batches(batch_size=64, columns=["text", "audio"]):
        for row in batch.to_pylist():
            if args.limit and clips >= args.limit:
                break
            clips += 1
            words = sentence_words(row["text"], known, context)
            targets = {}
            for i, (w, _) in enumerate(words):
                if w in options and done[w] < args.max_per_word and w not in targets:
                    targets[w] = i
            if not targets or not all(usable(ph) for _, ph in words):
                continue
            wave, rate = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
            log_probs = recognizer.log_probs(wave, rate)
            base = [ids(ph) for _, ph in words]
            try:
                spans = token_spans(log_probs, [x for ph in base for x in ph], recognizer.blank)
            except ValueError:
                continue
            emissions = torch.from_numpy(log_probs).to(device)[:, None, :]
            offsets = np.cumsum([0] + [len(ph) for ph in base])
            for word, i in targets.items():
                sequences = [[x for ph in base[:i] + [ids(c)] + base[i + 1:] for x in ph] for c in options[word]]
                lengths = torch.tensor([len(s) for s in sequences], device=device)
                padded = torch.zeros(len(sequences), int(lengths.max()), dtype=torch.long, device=device)
                for k, s in enumerate(sequences):
                    padded[k, :len(s)] = torch.tensor(s, device=device)
                loss = F.ctc_loss(emissions.expand(-1, len(sequences), -1), padded,
                                  torch.full((len(sequences),), len(log_probs), device=device), lengths,
                                  blank=recognizer.blank, reduction="none", zero_infinity=True)
                scores = (-loss).cpu().numpy()
                scores[~np.isfinite(scores) | (loss.cpu().numpy() == 0)] = -1e9
                scores = scores - penalty[word]
                for candidate, score in zip(options[word], scores):
                    totals[word][candidate] += float(score - scores[0])
                wins[word][options[word][int(np.argmax(scores))]] += 1
                first, last = spans[offsets[i]][0], spans[offsets[i + 1] - 1][1]
                path = log_probs[first:last + 1].argmax(-1)
                string = [inverse[int(x)] for k, x in enumerate(path) if x != recognizer.blank and (k == 0 or x != path[k - 1])]
                heard[word][" ".join(string)] += 1
                done[word] += 1
            scored_clips += 1
        print(f"{clips} clips read, {scored_clips} scored, {len(done)} words, {time.time() - start:.0f}s", flush=True)
        if args.limit and clips >= args.limit:
            break
        if all(done[w] >= args.max_per_word for w in options):
            break
    rows = []
    earlier = pd.read_csv(args.rescore, sep="\t", keep_default_na=False).set_index("word") if args.rescore else None
    for r in table.itertuples():
        word = r.word
        if earlier is not None and word not in options and word in earlier.index:
            rows.append({"word": word, **earlier.loc[word].to_dict()})
            continue
        if not done[word]:
            seed = " ".join(plain_vowels(clean_seed(r.auto.split(), word))) if r.auto else ""
            rows.append({"word": word, "count": r.count, "scored": 0, "auto": seed, "best": seed,
                         "runner_up": "", "margin": None, "wins": None, "heard": "", "flag": "no audio"})
            continue
        ranked = sorted(options[word], key=lambda c: totals[word][c], reverse=True)
        best, second = ranked[0], ranked[1] if len(ranked) > 1 else None
        margin = (totals[word][best] - totals[word][second]) / done[word] if second else None
        share = wins[word][best] / done[word]
        flag = "check" if (margin is not None and margin < args.min_margin) or share < args.min_wins else ""
        if flag and second is not None and len(best) == len(second) and \
                sum(a != b for a, b in zip(best, second)) == 1 and \
                all(a in SHORT and b in SHORT for a, b in zip(best, second) if a != b):
            flag = "minor"
        rows.append({"word": word, "count": r.count, "scored": done[word], "auto": " ".join(options[word][0]),
                     "best": " ".join(best), "runner_up": " ".join(second) if second else "",
                     "margin": round(margin, 2) if margin is not None else None, "wins": round(share, 2),
                     "heard": " | ".join(f"{h} ({n})" for h, n in heard[word].most_common(3)), "flag": flag})
    out = pd.DataFrame(rows)
    out.to_csv(args.output_dir / "scores.tsv", sep="\t", index=False)
    scored = out[out.scored > 0]
    print(f"scored {len(scored)} words; winner differs from the automatic reading for {int((scored.best != scored.auto).sum())}")
    print(out.flag.replace("", "clear").value_counts().to_string())
    print(f"scoring took {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
