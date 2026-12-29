"""Intelligibility check with an external ASR model (Whisper): character error rate (CER) of synthesized speech.

* MSA voices: held-out MSA sentences, the fine-tuned model against v2.1 (did MSA get worse?).
* Saudi voices: test sentences, the fine-tuned model against the real recordings of the same sentences
  (Whisper is weaker on dialect, so the recordings' CER is the reference point, not zero).

Whisper is an evaluation tool only; it is not part of the TTS model. CER is computed on normalized text
(digits read out as words, since Whisper writes some numbers as digits; no diacritics or punctuation;
أ إ آ -> ا, ى -> ي, ة -> ه), over letters only: word spacing (و مئة / ومئة) is not counted.

    python scripts/saudi/eval_asr.py --checkpoint weights/release/tiny-voca-saudi.pt \
        --baseline weights/v2.1/tiny-voca-arabic-v2.1.pt --output weights/release/eval
"""

import argparse
import json
from pathlib import Path
import re

import numpy as np
import torch

from tiny_voca.infer import load_model, speak
from tiny_voca.numbers import expand_numbers
from tiny_voca.text import dialect_for

DIACRITICS = re.compile(r"[ً-ْٰـ]")
NOT_LETTER = re.compile(r"[^ء-ي\s]")


def normalize(text):
    text = DIACRITICS.sub("", expand_numbers(text)).replace("مائة", "مئة").replace("مائت", "مئت")
    text = text.translate(str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه"}))
    return " ".join(NOT_LETTER.sub(" ", text).split())


def edit_distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        previous, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (x != y))
    return row[-1]


def cer(reference, hypothesis):
    reference, hypothesis = normalize(reference).replace(" ", ""), normalize(hypothesis).replace(" ", "")   # letters only
    return edit_distance(reference, hypothesis) / max(len(reference), 1)


def scored(row, hypothesis):
    return {**row, "hypothesis": hypothesis, "cer": cer(row["text"], hypothesis)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True, help="v2.1, for the MSA voices")
    parser.add_argument("--msa", type=Path, default=Path("data/msa/replay/validation.jsonl"))
    parser.add_argument("--saudi", type=Path, default=Path("data/annotations/r2/test.jsonl"))
    parser.add_argument("--features", type=Path, default=Path("data/features"))
    parser.add_argument("--per-voice", type=int, default=20)
    parser.add_argument("--asr", default="openai/whisper-large-v3-turbo")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from transformers import pipeline
    device = "cuda" if torch.cuda.is_available() else "cpu"
    asr = pipeline("automatic-speech-recognition", model=args.asr, device=device,
                   torch_dtype=torch.float16 if device == "cuda" else torch.float32)

    def transcribe(audio):
        from scipy.signal import resample_poly
        audio = resample_poly(np.asarray(audio, dtype=np.float32).reshape(-1), 2, 3).astype(np.float32)   # 24 -> 16 kHz
        return asr({"raw": audio, "sampling_rate": 16000},
                   generate_kwargs={"language": "arabic", "task": "transcribe"})["text"]

    models = {"new": load_model(args.checkpoint, "cpu", check_frontend=False),
              "v2.1": load_model(args.baseline, "cpu", check_frontend=False)}
    rows = []
    msa = [json.loads(line) for line in args.msa.open(encoding="utf-8")]
    for voice in models["new"].config.speakers:
        if dialect_for(voice) != "arabic":
            continue
        for r in [r for r in msa if r["speaker"] == voice][:args.per_voice]:
            for name, model in models.items():
                audio = speak(model, r["text"], voice, dialect="arabic")[0]
                rows.append(scored({"voice": voice, "system": name, "text": r["text"]}, transcribe(audio)))
    saudi = [json.loads(line) for line in args.saudi.open(encoding="utf-8")]
    for voice in ("sara", "salman"):
        for r in [r for r in saudi if r["speaker"] == voice][:args.per_voice]:
            audio = speak(models["new"], r["text"], voice)[0]
            rows.append(scored({"voice": voice, "system": "new", "text": r["text"]}, transcribe(audio)))
            wave = torch.load(args.features / r["path"], map_location="cpu", weights_only=True)["wave"].numpy()
            rows.append(scored({"voice": voice, "system": "recording", "text": r["text"]}, transcribe(wave)))
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "asr_rows.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    summary = {}
    for r in rows:
        summary.setdefault(r["voice"], {}).setdefault(r["system"], []).append(r["cer"])
    summary = {v: {s: round(100 * float(np.mean(c)), 2) for s, c in systems.items()} for v, systems in summary.items()}
    (args.output / "asr_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    for voice, systems in summary.items():
        print(voice, "  ".join(f"{s}: {c:.1f}% CER" for s, c in systems.items()))


if __name__ == "__main__":
    main()
