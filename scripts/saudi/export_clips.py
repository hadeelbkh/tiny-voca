"""Download the parquet files holding the selected clips and write them in tiny-voca's input format.

Output: one parquet file per split, ``<output>/<split>.parquet``, with the columns ``prepare.py`` reads:
``id``, ``text`` (the spoken_text), ``speaker`` (sara/salman), ``split``, ``audio`` ({"bytes": FLAC}),
plus provenance (``source_id``, ``origin``, ``teacher_model``). The audio bytes are copied unchanged.

    python scripts/saudi/export_clips.py --dataset USER/DATASET --selection data/saudi/selection.parquet --output data/saudi/clips
"""

import argparse
import io
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import hf_hub_download

SAMPLE_RATE = 24000


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, help="Hugging Face dataset repo the selection was made from")
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path("data/saudi/source"), help="Where the source parquet files are kept")
    args = parser.parse_args()
    selection = pd.read_parquet(args.selection)
    rows = {split: [] for split in selection.split.unique()}
    for name, wanted in selection.groupby("parquet_file"):
        path = hf_hub_download(args.dataset, name, repo_type="dataset", local_dir=args.cache)
        by_row = wanted.set_index("row")
        table = pq.read_table(path, columns=["audio", "spoken_text", "sampling_rate", "audio_file"])
        picked = table.take(pa.array(sorted(by_row.index)))
        for index, record in zip(sorted(by_row.index), picked.to_pylist()):
            meta = by_row.loc[index]
            if record["audio_file"] != meta.audio_file or record["spoken_text"] != meta.spoken_text:
                raise ValueError(f"row {index} of {name} does not match the selection")
            audio = record["audio"]["bytes"]
            if sf.info(io.BytesIO(audio)).samplerate != SAMPLE_RATE:
                raise ValueError(f"{meta.id}: expected {SAMPLE_RATE} Hz audio")
            rows[meta.split].append({"id": meta.id, "text": meta.spoken_text, "speaker": meta.voice, "split": meta.split,
                                     "audio": {"bytes": audio, "path": None}, "source_id": meta.audio_file,
                                     "origin": args.dataset})
        print(f"{name}: {len(by_row)} clips", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    for split, records in rows.items():
        frame = pd.DataFrame(records).sort_values("id")
        frame.to_parquet(args.output / f"{split}.parquet", index=False, row_group_size=256)
        print(f"{split}: {len(frame)} clips -> {args.output / (split + '.parquet')}")


if __name__ == "__main__":
    main()
