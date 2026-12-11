"""Score candidate pronunciations of frequent words against the Saudi training recordings.

For every training clip the phoneme recogniser (the forced aligner's wav2vec 2.0 model) runs once.
For each candidate word in the clip:

* **score:** the CTC log-likelihood of the whole sentence with this word read as each candidate and
  every other word as its automatic reading. Only the word changes, so the scores compare fairly;
* **heard:** the recogniser's own phoneme string over the frames the word occupies in the forced
  alignment of the automatic reading. It is noisy, but it shows what was said when no candidate fits.

Writes ``<output-dir>/scores.tsv``: per word the winning candidate, how often it won, its mean gain
over the automatic reading (nats per occurrence), the most frequent heard strings, how close the
heard strings are to the winner, and a ``flag`` for words that need a person (or a better candidate).

    python scripts/saudi/score_lexicon.py --candidates data/saudi/lexicon/candidates.tsv \
        --clips data/saudi/clips/train.parquet --output-dir data/saudi/lexicon
"""

import argparse
from collections import Counter, defaultdict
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


def edit_distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        previous, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (x != y))
    return row[-1]


def sentence_words(text, known):
    """[(bare word, [phones])] with the automatic Saudi reading (no lexicon)."""
    parts = af.split_phrases(text)
    result = saudi.phonemize(text, [known[p] for p, _ in parts], entries={})
    words = defaultdict(list)
    for phone in result.phones:
        if phone.word >= 0:
            words[phone.word].append(phone.p)
    written = [saudi.bare(w) for p, _ in parts for w in p.split()]
    return list(zip(written, (words[i] for i in range(len(words))))) if len(written) == len(words) else []


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--clips", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-per-word", type=int, default=40, help="Occurrences scored per word")
    parser.add_argument("--limit", type=int, help="Only the first N clips (a quick test)")
    args = parser.parse_args()
    table = pd.read_csv(args.candidates, sep="\t", keep_default_na=False)
    options = {r.word: [r.auto] + [c.strip() for c in r.candidates.split("|") if c.strip() and c.strip() != r.auto]
               for r in table.itertuples() if r.auto}
    known = {}
    for line in (args.output_dir / "catt.jsonl").read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        known[record["p"]] = record["d"]
    recognizer = PhoneRecognizer(args.device, local_files_only=False)
    inverse = {index: label for label, index in recognizer.vocabulary.items()}
    label = lambda p: recognizer.label(p) if p in recognizer.vocabulary or p in ALIGNER_LABEL_FALLBACK else None
    plain = lambda phones: [recognizer.vocabulary.get(p) or recognizer.vocabulary[ALIGNER_LABEL_FALLBACK[p]] for p in phones]
    totals = defaultdict(lambda: defaultdict(float))
    wins = defaultdict(Counter)
    heard = defaultdict(Counter)
    distance = defaultdict(list)
    done = Counter()
    parquet = pq.ParquetFile(args.clips)
    start, clips = time.time(), 0
    for batch in parquet.iter_batches(batch_size=64, columns=["text", "audio"]):
        for row in batch.to_pylist():
            if args.limit and clips >= args.limit:
                break
            words = sentence_words(row["text"], known)
            targets = [(i, w) for i, (w, _) in enumerate(words) if w in options and done[w] < args.max_per_word]
            targets = list({w: (i, w) for i, w in reversed(targets)}.values())        # first occurrence of each word
            if not targets or any(label(p) is None for _, ph in words for p in ph):
                continue
            wave, rate = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
            log_probs = recognizer.log_probs(wave, rate)
            base = [plain(ph) for _, ph in words]
            flat = [x for ph in base for x in ph]
            try:
                spans = token_spans(log_probs, flat, recognizer.blank)
            except ValueError:
                continue
            emissions = torch.from_numpy(log_probs)[:, None, :]
            offsets = np.cumsum([0] + [len(ph) for ph in base])
            for i, word in targets:
                sequences = []
                for candidate in options[word]:
                    sequence = base[:i] + [plain(candidate.split())] + base[i + 1:]
                    sequences.append([x for ph in sequence for x in ph])
                lengths = torch.tensor([len(s) for s in sequences])
                padded = torch.zeros(len(sequences), int(lengths.max()), dtype=torch.long)
                for k, s in enumerate(sequences):
                    padded[k, :len(s)] = torch.tensor(s)
                loss = F.ctc_loss(emissions.expand(-1, len(sequences), -1), padded,
                                  torch.full((len(sequences),), len(log_probs)), lengths, blank=recognizer.blank,
                                  reduction="none", zero_infinity=False)
                scores = (-loss).tolist()
                for candidate, score in zip(options[word], scores):
                    totals[word][candidate] += score - scores[0]
                best = options[word][int(np.argmax(scores))]
                wins[word][best] += 1
                first, last = spans[offsets[i]][0], spans[offsets[i + 1] - 1][1]
                path = log_probs[first:last + 1].argmax(-1)
                string = [inverse[int(x)] for k, x in enumerate(path) if x != recognizer.blank and (k == 0 or x != path[k - 1])]
                heard[word][" ".join(string)] += 1
                distance[word].append(string)
                done[word] += 1
            clips += 1
        if args.limit and clips >= args.limit:
            break
        print(f"{clips} clips, {len(done)} words scored, {time.time() - start:.0f}s", flush=True)
    rows = []
    for r in table.itertuples():
        word = r.word
        if not done[word]:
            rows.append({"word": word, "count": r.count, "scored": 0, "auto": r.auto, "best": r.auto, "best_wins": 0,
                         "gain": 0.0, "heard_match": None, "heard": "", "flag": "no audio"})
            continue
        best = max(options[word], key=lambda c: totals[word][c])
        target = plain(best.split())
        target = [inverse[x] for x in target]
        closeness = [1 - edit_distance(h, target) / max(len(target), 1) for h in distance[word]]
        match = float(np.median(closeness))
        rows.append({"word": word, "count": r.count, "scored": done[word], "auto": r.auto, "best": best,
                     "best_wins": round(wins[word][best] / done[word], 2), "gain": round(totals[word][best] / done[word], 2),
                     "heard_match": round(match, 2), "heard": " | ".join(f"{h} ({n})" for h, n in heard[word].most_common(3)),
                     "flag": "check" if match < 0.75 or wins[word][best] / done[word] < 0.6 else ""})
    out = pd.DataFrame(rows)
    out.to_csv(args.output_dir / "scores.tsv", sep="\t", index=False)
    print(out.flag.value_counts(dropna=False).to_string())


if __name__ == "__main__":
    main()
