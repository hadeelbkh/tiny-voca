"""Generate the MSA replay set: v2.1 reading MSA sentences in its own eight voices.

Training on these clips next to the Saudi ones keeps the eight MSA voices (and the MSA front end) from drifting
while the model learns the two Saudi voices. Text: oddadmix/msa-duplex-assistant-tts (Apache-2.0), only whole,
untruncated, single-sentence turns written in Arabic letters. Every voice reads different sentences.

The MSA diacritizer output of every phrase is saved to ``<output>/catt_ed.jsonl``: annotation must read the
same diacritics (``TINY_VOCA_DIACRITIZED``) so that its phonemes are the ones the audio was made from.

Output: ``<output>/audio/<id>.wav`` (24 kHz, 16-bit) and ``<output>/{train,validation}.jsonl`` in the form
``tiny_voca.prepare`` reads (``--speaker-column speaker``). Resumable: rerun the same command.

    python scripts/saudi/make_replay.py --metadata data/msa/duplex_metadata.parquet \
        --checkpoint weights/v2.1/tiny-voca-arabic-v2.1.pt --output data/msa/replay
"""

import argparse
import json
import os
import random
import re
import time
from pathlib import Path

ARABIC_ONLY = re.compile(r"^[ء-غف-يً-ْ\s.,!?،؛؟:\-]+$")
SOURCE = "oddadmix/msa-duplex-assistant-tts"
TEACHER = "oddadmix/tiny-voca-arabic-v2.1"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--metadata", type=Path, required=True, help="Text columns of the duplex dataset")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--minutes", type=float, default=30, help="Training audio per voice")
    parser.add_argument("--validation", type=int, default=20, help="Validation clips per voice")
    parser.add_argument("--min-seconds", type=float, default=3)
    parser.add_argument("--max-seconds", type=float, default=12)
    parser.add_argument("--seed", type=int, default=20261213)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "audio").mkdir(exist_ok=True)
    cache_path = args.output / "catt_ed.jsonl"
    os.environ["TINY_VOCA_DIACRITIZED"] = str(cache_path)

    import numpy as np
    import pandas as pd
    import soundfile as sf
    from tiny_voca import text as frontend
    from tiny_voca import arabic_frontend as af
    from tiny_voca.infer import finished, load_model, sentences, speak_text

    frontend.set_frontend("arabic")
    model = load_model(args.checkpoint, args.device, check_frontend=False)
    voices = list(model.config.speakers)
    rate = model.config.sample_rate

    table = pd.read_parquet(args.metadata, columns=["id", "text", "truncated", "duration_s"])
    table = table[~table.truncated & table.duration_s.between(args.min_seconds, args.max_seconds)]
    table = table[table.text.str.match(ARABIC_ONLY)].drop_duplicates("text")
    rows = [(i, finished(t.strip())) for i, t in zip(table.id, table.text)]
    rows = [(i, t) for i, t in rows if len(sentences(t)) == 1]
    random.Random(args.seed).shuffle(rows)
    pools = {voice: rows[k::len(voices)] for k, voice in enumerate(voices)}
    print(f"{len(rows)} usable sentences, {len(rows) // len(voices)} per voice", flush=True)

    written = set()
    if cache_path.exists():
        written = {json.loads(line)["p"] for line in cache_path.read_text(encoding="utf-8").splitlines() if line.strip()}

    def diacritize(texts):
        phrases = [p for t in texts for p, _ in af.split_phrases(t)]
        frontend._diacritized(phrases, "arabic")
        new = [p for p in dict.fromkeys(phrases) if p not in written]
        with cache_path.open("a", encoding="utf-8") as stream:
            for p in new:
                stream.write(json.dumps({"p": p, "d": frontend._cache["arabic"][p]}, ensure_ascii=False) + "\n")
        written.update(new)

    manifests = {split: args.output / f"{split}.jsonl" for split in ("train", "validation")}
    done = {split: [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
            if path.exists() else [] for split, path in manifests.items()}
    started = time.time()
    for k, voice in enumerate(voices):
        mine = {split: [r for r in done[split] if r["speaker"] == voice] for split in done}
        seconds = sum(r["seconds"] for r in mine["train"])
        used = {r["source_id"] for split in mine for r in mine[split]}
        pool = [(i, t) for i, t in pools[voice] if i not in used]
        position = 0
        while len(mine["validation"]) < args.validation or seconds < args.minutes * 60:
            if position >= len(pool):
                raise SystemExit(f"{voice}: ran out of sentences")
            chunk = pool[position:position + 32]
            position += len(chunk)
            diacritize([t for _, t in chunk])
            for source_id, sentence in chunk:
                split = "validation" if len(mine["validation"]) < args.validation else "train"
                if split == "train" and seconds >= args.minutes * 60:
                    break
                try:
                    wave, spoken = speak_text(model, sentence, voice, seed=args.seed + len(done["train"]) + len(done["validation"]))
                except Exception as error:
                    print(f"  skipped {source_id}: {type(error).__name__}: {error}", flush=True)
                    continue
                if len(spoken) != 1:
                    continue
                wave = wave.numpy()
                clip_id = f"msa-{voice}-{source_id}"
                sf.write(args.output / "audio" / f"{clip_id}.wav", np.clip(wave, -1, 1), rate, subtype="PCM_16")
                record = {"id": clip_id, "text": sentence, "speaker": voice, "split": split,
                          "audio": f"audio/{clip_id}.wav", "seconds": round(len(wave) / rate, 3),
                          "source_id": source_id, "origin": "replay", "teacher_model": TEACHER,
                          "source_url": f"https://huggingface.co/datasets/{SOURCE}", "source_license": "apache-2.0"}
                with manifests[split].open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                done[split].append(record)
                mine[split].append(record)
                if split == "train":
                    seconds += record["seconds"]
        print(f"[{k + 1}/{len(voices)}] {voice}: {len(mine['train'])} train clips, {seconds / 60:.1f} min,"
              f" {len(mine['validation'])} validation; {(time.time() - started) / 60:.1f} min so far", flush=True)
    total = sum(r["seconds"] for r in done["train"]) / 3600
    print(f"done: {len(done['train'])} train ({total:.2f} h), {len(done['validation'])} validation clips")


if __name__ == "__main__":
    main()
