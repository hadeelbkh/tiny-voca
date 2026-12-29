"""Release checkpoint: a trained inference export restamped with the current front end.

Lexicon fixes made after training (``scripts/saudi/lexicon_fixes.tsv``) change the front-end fingerprint, so the
trained checkpoint would refuse the current front end. This copies the weights unchanged and records the current
front end, after checking that the lexicon is the only difference.

    python scripts/saudi/make_release.py --checkpoint weights/run-final/inference-15000.pt \
        --source "hadeelbkh/tiny-voca-saudi-run step-00015000.pt" --output weights/release/tiny-voca-saudi.pt
"""

import argparse
from pathlib import Path

import torch

from tiny_voca.text import frontend_fingerprint, frontend_identity


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--source", required=True, help="Where the checkpoint came from (recorded in the file)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    old, new = state["frontend"], {**frontend_identity(), "fingerprint": frontend_fingerprint()}
    changed = {key for key in set(old) | set(new) if old.get(key) != new.get(key)}
    if not changed <= {"saudi_lexicon", "fingerprint"}:
        raise SystemExit(f"the front end changed beyond the lexicon: {sorted(changed)}")
    state["frontend"] = new
    state["release"] = {"source": args.source, "trained_saudi_lexicon": old["saudi_lexicon"],
                        "note": "restamped with the post-training lexicon fixes (scripts/saudi/lexicon_fixes.tsv)"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, args.output)
    print(f"{args.output}: step {state['step']}, lexicon {new['saudi_lexicon'][:12]} (trained with {old['saudi_lexicon'][:12]})")


if __name__ == "__main__":
    main()
