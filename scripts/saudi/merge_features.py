"""Join prepared feature directories that live under one root into a single set of split manifests.

Annotation and training read one acoustic root. The Saudi clips and the MSA replay clips are prepared
separately (``<root>/saudi``, ``<root>/msa``); this writes ``<root>/<split>.jsonl`` with every row's
path made relative to the root, plus the ``<split>.preparation.json`` and ``features.json`` that
annotation checks. Every part must be complete and share the acoustic fingerprint. Rerun after a part changes.

    python scripts/saudi/merge_features.py --root data/features --parts saudi msa
"""

import argparse
import json
from pathlib import Path

from tiny_voca.journal import atomic_json, file_hash

SPLITS = ("train", "validation", "test")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--parts", nargs="+", required=True, help="Subdirectories of the root, each a prepare.py output")
    args = parser.parse_args()
    schemas = {json.loads((args.root / part / "features.json").read_text())["fingerprint"] for part in args.parts}
    if len(schemas) != 1:
        raise SystemExit(f"the parts were prepared with different audio/DSP settings: {schemas}")
    atomic_json(args.root / "features.json", json.loads((args.root / args.parts[0] / "features.json").read_text()))
    for split in SPLITS:
        present = [part for part in args.parts if (args.root / part / f"{split}.jsonl").exists()]
        if not present:
            continue
        rows, sources, seen = [], {}, set()
        for part in present:
            metadata = json.loads((args.root / part / f"{split}.preparation.json").read_text())
            if not metadata.get("complete"):
                raise SystemExit(f"{part}/{split} is not complete")
            manifest = args.root / part / f"{split}.jsonl"
            sources[part] = {"manifest_sha256": file_hash(manifest), "identity": metadata["identity"]}
            for line in manifest.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                if row["id"] in seen:
                    raise SystemExit(f"duplicate id across parts: {row['id']}")
                seen.add(row["id"])
                row["path"] = f"{part}/{row['path']}"
                rows.append(row)
        temporary = args.root / f"{split}.jsonl.tmp"
        temporary.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        temporary.replace(args.root / f"{split}.jsonl")
        atomic_json(args.root / f"{split}.preparation.json",
                    {"identity": {"merged": sources}, "complete": True, "accepted": len(rows)})
        counts = {}
        for r in rows:
            counts[r["speaker"]] = counts.get(r["speaker"], 0) + 1
        print(f"{split}: {len(rows)} rows {counts}")


if __name__ == "__main__":
    main()
