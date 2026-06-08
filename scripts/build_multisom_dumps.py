#!/usr/bin/env python3
"""Build LAMMPS-style dumps with Steinhardt + coord columns for MultiSOM.

Takes the per-atom CSVs produced by `run_trajectory_steinhardt.py` (which live
in `output/<run>/steinhardt/atoms_<dump>.csv`) and emits new dump files with
header `ITEM: ATOMS id type x y z coord q3_avg q4_avg q6_avg` (in that order)
so they can be ingested directly by MultiSOM.

The simulation box header (TIMESTEP / NUMBER OF ATOMS / BOX BOUNDS) is copied
verbatim from the original LAMMPS dump.

Usage
-----
    python scripts/build_multisom_dumps.py \\
        --csv-dir output/20kev_sp3_20/steinhardt \\
        --dump-dir muestras/20kev_sp3_20 \\
        --out-dir  MultiSOM/data_sp3_20
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("build_multisom_dumps")


DEFAULT_FEATURES = ["coord", "q3_avg", "q4_avg", "q6_avg"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv-dir",  type=Path, required=True,
                   help="Directory with atoms_<dump>.csv files")
    p.add_argument("--dump-dir", type=Path, required=True,
                   help="Directory with the original LAMMPS dumps (for headers)")
    p.add_argument("--out-dir",  type=Path, required=True,
                   help="Output directory for the *_distool dumps")
    p.add_argument("--suffix",   type=str, default="_distool",
                   help="Suffix inserted before the step number "
                        "(default: _distool)")
    p.add_argument("--features", nargs="+", default=DEFAULT_FEATURES,
                   help=f"Feature columns to append after x,y,z "
                        f"(default: {DEFAULT_FEATURES})")
    p.add_argument("--int-cols", nargs="+", default=["coord"],
                   help="Subset of --features to be written as integers")
    p.add_argument("--float-fmt", default="%.6f",
                   help="printf-style format for float columns (default %.6f)")
    return p.parse_args()


def parse_csv_name(name: str) -> tuple[str, int] | None:
    """`atoms_dump.<prefix>.<step>.csv` → (prefix, step). None on no match."""
    if not name.startswith("atoms_dump."):
        return None
    if not name.endswith(".csv"):
        return None
    stem = name[len("atoms_"): -len(".csv")]   # e.g. dump.ballistic_ac.sp3_20.5000
    try:
        prefix, step_str = stem.rsplit(".", 1)
        return prefix, int(step_str)
    except (ValueError, IndexError):
        return None


def read_dump_header(path: Path) -> list[str]:
    """Return the first 8 header lines (everything before the per-atom block)."""
    with path.open() as fh:
        head = [next(fh) for _ in range(8)]
    return head


def build_dump(csv_path: Path, src_dump: Path, out_path: Path,
               features: list[str], int_cols: set[str],
               float_fmt: str) -> dict:
    df = pd.read_csv(csv_path)

    required = {"atom_id", "type", "x", "y", "z", *features}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{csv_path.name}: missing columns {sorted(missing)}")

    # Ensure ascending atom_id (MultiSOM doesn't require it, but keep tidy)
    df = df.sort_values("atom_id", kind="stable").reset_index(drop=True)

    header = read_dump_header(src_dump)
    n_atoms_dump  = int(header[3])
    if len(df) != n_atoms_dump:
        raise ValueError(
            f"Atom count mismatch: {csv_path.name} has {len(df)} rows but "
            f"{src_dump.name} declares {n_atoms_dump}"
        )

    out_cols = ["atom_id", "type", "x", "y", "z", *features]
    # New ITEM: ATOMS header line. MultiSOM splits on whitespace.
    items_header = "ITEM: ATOMS id type x y z " + " ".join(features) + "\n"

    # Build the data block as a list of strings for fast write.
    int_set = {"atom_id", "type"} | set(int_cols)
    fmt = []
    for c in out_cols:
        fmt.append("%d" if c in int_set else float_fmt)
    arr_parts = []
    for c, f in zip(out_cols, fmt):
        col = df[c].to_numpy()
        if f == "%d":
            col = col.astype(np.int64)
        arr_parts.append(np.char.mod(f, col))

    # Stack columns horizontally → space-separated rows
    matrix = np.column_stack(arr_parts)
    body_lines = (" ".join(row) for row in matrix)

    t0 = time.perf_counter()
    with out_path.open("w") as fh:
        fh.writelines(header)
        fh.write(items_header)
        fh.write("\n".join(body_lines))
        fh.write("\n")
    elapsed = time.perf_counter() - t0
    return {"out": out_path, "n_atoms": len(df), "wrote_s": elapsed}


def main():
    args = parse_args()

    if not args.csv_dir.is_dir():
        log.error("CSV dir not found: %s", args.csv_dir); sys.exit(1)
    if not args.dump_dir.is_dir():
        log.error("Dump dir not found: %s", args.dump_dir); sys.exit(1)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    int_cols = set(args.int_cols)

    csvs = sorted(args.csv_dir.glob("atoms_dump.*.csv"))
    if not csvs:
        log.error("No CSVs matched 'atoms_dump.*.csv' in %s", args.csv_dir)
        sys.exit(1)

    log.info("Will process %d CSVs → features=%s, int=%s",
             len(csvs), args.features, sorted(int_cols))

    rows = []
    for csv in csvs:
        parsed = parse_csv_name(csv.name)
        if parsed is None:
            log.warning("skipping unrecognized name: %s", csv.name); continue
        prefix, step = parsed

        src = args.dump_dir / f"{prefix}.{step}"
        if not src.exists():
            log.error("missing source dump: %s — skipping", src); continue

        # Insert the suffix before the step:   ...sp3_20 → ...sp3_20_distool
        new_prefix = prefix + args.suffix
        out_path = args.out_dir / f"{new_prefix}.{step}"

        log.info("%s  →  %s", csv.name, out_path.name)
        info = build_dump(csv, src, out_path,
                          features=args.features, int_cols=int_cols,
                          float_fmt=args.float_fmt)
        log.info("   %d atoms written in %.1f s", info["n_atoms"],
                 info["wrote_s"])
        rows.append({"csv": csv.name, "out": out_path.name,
                     "n_atoms": info["n_atoms"]})

    summary = pd.DataFrame(rows)
    print()
    print(summary.to_string(index=False))
    log.info("Done. %d files written to %s", len(rows), args.out_dir)


if __name__ == "__main__":
    main()
