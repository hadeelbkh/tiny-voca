"""Collect per-clip metadata (everything except the audio) for chosen voices of the Saudi dataset.

Reads only the non-audio columns of each parquet file over HTTP range requests, so a 1 GB file costs a
few MB of transfer. Writes one parquet table with a ``parquet_file`` and ``row`` column per clip, so the
audio of selected clips can later be fetched from exactly those files.

    python scripts/saudi/collect_metadata.py --dataset USER/DATASET --root PATH/TO/WAVS \
        --voices Sara Salman --output data/saudi/metadata.parquet
"""

import argparse
from pathlib import Path
import sys
import time

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

COLUMNS = ["audio_file", "text", "speaker_id", "spoken_text", "styles", "folder", "duration", "sampling_rate"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, help="Hugging Face dataset repo (user/name)")
    parser.add_argument("--root", required=True, help="Folder in the dataset with one sub-folder of parquet files per voice")
    parser.add_argument("--voices", nargs="+", required=True, help="Folder name must end with _<voice>")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    fs = HfFileSystem()
    repo = f"datasets/{args.dataset}"
    folders = [d for d in fs.ls(f"{repo}/{args.root}", detail=False) if any(d.endswith("_" + v) for v in args.voices)]
    files = sorted(f for d in folders for f in fs.ls(d, detail=False) if f.endswith(".parquet"))
    print(f"{len(folders)} folders, {len(files)} parquet files", flush=True)
    tables = []
    for i, path in enumerate(files, 1):
        start = time.time()
        with fs.open(path, block_size=1 << 16) as handle:
            parquet = pq.ParquetFile(handle)
            names = [c for c in COLUMNS if c in parquet.schema_arrow.names]
            table = parquet.read(columns=names)
        for c in COLUMNS:
            if c not in table.column_names:
                table = table.append_column(c, pa.nulls(len(table), pa.string()))
        table = table.select(COLUMNS)
        table = table.append_column("parquet_file", pa.array([path.removeprefix(repo + "/")] * len(table)))
        table = table.append_column("row", pa.array(range(len(table)), pa.int32()))
        tables.append(table)
        hours = sum(table.column("duration").to_pylist()) / 3600
        print(f"[{i}/{len(files)}] {path.split('/', 4)[-1]}: {len(table)} clips, {hours:.2f} h, {time.time() - start:.0f}s", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.concat_tables(tables, promote_options="default"), args.output)
    print(f"wrote {args.output}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
