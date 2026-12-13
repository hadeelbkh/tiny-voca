"""Turn the public tiny-voca-arabic v2.1 export into a starting point for the 10-voice Saudi fine-tune.

The export holds the inference model only (no auxiliary mel head, critics or optimizer). This writes a
checkpoint that ``train.py --init-from <file> --new-data`` accepts:

* every v2.1 weight is copied;
* the three Saudi phonemes start from the closest MSA ones (ɡ from k, eː from iː, oː from uː) instead of noise;
* each new voice starts from an MSA voice (``--voice sara=a000``); ``--suggest`` picks, per new voice, the
  MSA voice whose recordings are closest in pitch and spectral envelope (from the prepared features);
* step 0, so warm-up, teacher forcing and the GAN start (critics are trained from scratch) run as in a new
  run; the mel head is left out, so it is initialised fresh and no optimizer state is expected.

    python scripts/saudi/adapt_checkpoint.py --checkpoint weights/v2.1/tiny-voca-arabic-v2.1.pt \
        --config configs/saudi.json --output weights/saudi-init.pt --suggest data/features
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from tiny_voca.config import CHECKPOINT_FORMAT, Config
from tiny_voca.train import atomic_save
from tiny_voca.model import TinyVoca
from tiny_voca.text import SYMBOL_TO_ID, frontend_fingerprint, frontend_identity

PHONE_INIT = {"ɡ": "k", "eː": "iː", "oː": "uː"}
VOICE_TABLES = ("voices.weight", "frame_voices.weight")


def voice_profiles(root, split, per_voice=40):
    """Per voice: median log pitch of voiced frames and the mean log-mel spectrum (from prepared features)."""
    rows = defaultdict(list)
    merged = root / f"{split}.jsonl"
    for manifest in [merged] if merged.exists() else sorted(root.glob(f"*/{split}.jsonl")):
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                rows[row["speaker"]].append(manifest.parent / row["path"])
    profiles = {}
    for voice, paths in rows.items():
        pitch, mel = [], []
        for path in paths[:per_voice]:
            item = torch.load(path, map_location="cpu", weights_only=True)
            voiced = item["prosody"][:, 1] > 0.5
            pitch.append(item["prosody"][voiced, 0])
            mel.append(item["mel"][voiced].mean(0))
        envelope = torch.stack(mel).mean(0)
        profiles[voice] = (float(torch.cat(pitch).median()), envelope - envelope.mean())   # shape, not loudness
    return profiles


def suggest(profiles, new_voices, old_voices):
    """Closest MSA voice: pitch difference (log scale) plus the distance of the level-free spectral envelopes."""
    choice = {}
    for voice in new_voices:
        pitch, mel = profiles[voice]
        scores = {old: abs(pitch - profiles[old][0]) * 4 + float((mel - profiles[old][1]).pow(2).mean().sqrt())
                  for old in old_voices if old in profiles}
        choice[voice] = min(scores, key=scores.get)
        print(f"{voice}: " + ", ".join(f"{k} {v:.2f}" for k, v in sorted(scores.items(), key=lambda kv: kv[1])))
    return choice


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True, help="The new configuration (voices, vocabulary)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--voice", action="append", default=[], help="new=old, e.g. sara=a000")
    parser.add_argument("--suggest", type=Path, help="Feature root: pick the starting voice of each new voice from the audio")
    args = parser.parse_args()
    old = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if old.get("format_version") != CHECKPOINT_FORMAT:
        raise SystemExit("unsupported checkpoint format")
    old_config, config = Config.from_dict(old["config"]), Config.from_dict(json.loads(args.config.read_text()))
    if tuple(config.speakers[:len(old_config.speakers)]) != tuple(old_config.speakers):
        raise SystemExit("the new voices must come after the old ones, in the same order")
    if config.vocab_size < old_config.vocab_size:
        raise SystemExit("the vocabulary can only grow")
    new_voices = config.speakers[len(old_config.speakers):]

    sources = dict(item.split("=", 1) for item in args.voice)
    if args.suggest:
        suggested = suggest(voice_profiles(args.suggest, "validation"), new_voices, old_config.speakers)
        sources = {**suggested, **sources}
    missing = [v for v in new_voices if v not in sources]
    if missing or any(s not in old_config.speakers for s in sources.values()):
        raise SystemExit(f"give a starting MSA voice for {missing or sources} (--voice new=old or --suggest)")

    model = TinyVoca(config)
    state = model.state_dict()
    for name, tensor in old["model"].items():
        if state[name].shape == tensor.shape:
            state[name] = tensor.clone()
        elif state[name].ndim == tensor.ndim and all(a <= b for a, b in zip(tensor.shape, state[name].shape)):
            state[name][tuple(slice(0, n) for n in tensor.shape)] = tensor
        else:
            raise SystemExit(f"{name} changed shape from {tuple(tensor.shape)} to {tuple(state[name].shape)}")
    for new, base in PHONE_INIT.items():
        if SYMBOL_TO_ID[new] >= old_config.vocab_size:
            state["tokens.weight"][SYMBOL_TO_ID[new]] = state["tokens.weight"][SYMBOL_TO_ID[base]]
    for table in VOICE_TABLES:
        for voice in new_voices:
            state[table][config.speakers.index(voice)] = state[table][config.speakers.index(sources[voice])]
    model.load_state_dict(state)

    system = {f"model.{k}": v for k, v in model.state_dict().items()}
    record = {"source": str(args.checkpoint), "source_step": old["step"], "source_frontend": old["frontend"],
              "voices": {v: sources[v] for v in new_voices}, "phonemes": PHONE_INIT}
    atomic_save({"format_version": CHECKPOINT_FORMAT, "config": config.to_dict(), "step": 0,
                 "frontend": frontend_fingerprint(), "frontend_identity": frontend_identity(), "annotation": old["annotation"],
                 "system": system, "recipe": {"gan_start": 0, "adapted_from": record}, "datasets": ["tiny-voca-arabic-v2.1"]},
                args.output)
    print(json.dumps({"output": str(args.output), **record, "source_frontend": None}, ensure_ascii=False))


if __name__ == "__main__":
    main()
