#!/usr/bin/env python3
"""
Remap tracker result IDs per-sequence to contiguous 0..N-1 indices.

Usage examples:
  # remap a single file
  python remap_tracker_ids.py --input /path/to/004.txt --output /out/folder/004.txt

  # remap all .txt files in a tracker data folder and preserve structure
  python remap_tracker_ids.py --input /path/to/tracker/data --output /out/tracker_remapped

This script writes remapped files and a .idmap.csv beside each remapped file describing original->new id mapping.
Mapping strategy: unique original ids are taken, sorted ascending, and assigned new ids 0..(K-1).
This matches TrackEval's relabel logic which uses np.unique (sorted) when relabeling ids.
"""
import argparse
import os
from pathlib import Path


def remap_file(in_path: Path, out_path: Path):
    # Read lines and collect original ids
    ids = []
    lines = []
    with in_path.open('r') as f:
        for line in f:
            s = line.rstrip('\n')
            if not s:
                continue
            parts = s.split(',')
            if len(parts) < 2:
                lines.append((s, None))
                continue
            try:
                orig_id = int(float(parts[1]))
            except Exception:
                orig_id = parts[1]
            ids.append(orig_id)
            lines.append((s, orig_id))

    unique_sorted = sorted(set(ids))
    id_map = {orig: i for i, orig in enumerate(unique_sorted)}

    # Ensure output folder exists
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Write remapped file
    with out_path.open('w') as fo:
        for s, orig_id in lines:
            if orig_id is None:
                fo.write(s + '\n')
            else:
                parts = s.split(',')
                new_id = id_map.get(orig_id, orig_id)
                parts[1] = str(int(new_id))
                fo.write(','.join(parts) + '\n')

    # Write mapping CSV
    map_path = out_path.with_suffix(out_path.suffix + '.idmap.csv')
    with map_path.open('w') as fm:
        fm.write('orig_id,new_id\n')
        for orig in unique_sorted:
            fm.write(f"{orig},{id_map[orig]}\n")

    return id_map


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input', '-i', required=True, help='Input file or folder containing tracker .txt files')
    p.add_argument('--output', '-o', required=True, help='Output file or folder for remapped results')
    p.add_argument('--ext', default='.txt', help='Tracker file extension to process (default .txt)')
    args = p.parse_args()

    in_path = Path(args.input)
    out_path = Path(args.output)

    if in_path.is_file():
        # Single file mapping
        if out_path.is_dir():
            out_file = out_path / in_path.name
        else:
            out_file = out_path
        id_map = remap_file(in_path, out_file)
        print(f"Remapped file written to: {out_file}")
        print(f"Mapping entries: {len(id_map)}. Example (first 20): {list(id_map.items())[:20]}")
    elif in_path.is_dir():
        # Process all files with given extension in folder (non-recursive)
        # If input is nested like .../tracker/data/<seq>.txt and output is intended to be .../tracker_remapped/data/<seq>.txt,
        # user should pass the parent folder containing sequence files and a parallel output folder path.
        files = sorted([p for p in in_path.iterdir() if p.is_file() and p.suffix == args.ext])
        if not files:
            # try recursive search
            files = sorted([p for p in in_path.rglob(f'*{args.ext}') if p.is_file()])
        if not files:
            print('No files found to process.')
            return
        for f in files:
            # compute relative path from input root
            try:
                rel = f.relative_to(in_path)
            except Exception:
                rel = f.name
            out_file = out_path / rel
            id_map = remap_file(f, out_file)
            print(f"Processed {f} -> {out_file}, mapped ids: {len(id_map)}")
    else:
        print('Input path does not exist')


if __name__ == '__main__':
    main()
