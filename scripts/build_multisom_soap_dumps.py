#!/usr/bin/env python3
"""Merge DistributionTool SOAP dumps with `coord` from Steinhardt CSVs.

Each SOAP-processed dump (`analyzed_<original>`) carries:
    id type x y z dist_to_ref defect_prob defect_label

The MultiSOM features we want are `dist_to_ref`, `defect_prob`, and `coord`.
`coord` lives in the Steinhardt per-atom CSVs (or in the previous
`dump.<prefix>_distool.<step>` files). This script joins them on `id` and
emits new dumps with header:

    ITEM: ATOMS id type x y z dist_to_ref defect_prob coord

Usage
-----
    python scripts/build_multisom_soap_dumps.py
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
log = logging.getLogger("build_soap_dumps")


# (analyzed_path,  csv_with_coord_path,  out_step_label)
DEFAULT_PAIRS = [
    ("analyzed_dump.ballistic_ac.sp3_20.0",
     "atoms_dump.ballistic_ac.sp3_20.0.csv",       "ballistic_ac.sp3_20", 0),
    ("analyzed_dump.ballistic_ac.sp3_20.5000",
     "atoms_dump.ballistic_ac.sp3_20.5000.csv",    "ballistic_ac.sp3_20", 5000),
    ("analyzed_dump.ballistic_ac.sp3_20.10000",
     "atoms_dump.ballistic_ac.sp3_20.10000.csv",   "ballistic_ac.sp3_20", 10000),
    ("analyzed_dump.ballistic_ac.sp3_20.15000",
     "atoms_dump.ballistic_ac.sp3_20.15000.csv",   "ballistic_ac.sp3_20", 15000),
    ("analyzed_dump.ballistic_ac.sp3_20.20000",
     "atoms_dump.ballistic_ac.sp3_20.20000.csv",   "ballistic_ac.sp3_20", 20000),
    ("analyzed_dump.relax_ac.sp3_20.20000",
     "atoms_dump.relax_ac.sp3_20.20000.csv",       "relax_ac.sp3_20",     20000),
]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--soap-dir", type=Path,
                   default=Path("muestras/20kev_sp3_20_distool"))
    p.add_argument("--coord-dir", type=Path,
                   default=Path("output/20kev_sp3_20/steinhardt"))
    p.add_argument("--out-dir", type=Path,
                   default=Path("MultiSOM/data_sp3_20_soap"))
    p.add_argument("--out-prefix-suffix", type=str, default="_soapdistool",
                   help="Suffix inserted before .<step> in the output name")
    p.add_argument("--float-fmt", default="%.6f")
    return p.parse_args()


def read_analyzed_dump(path: Path) -> tuple[list[str], pd.DataFrame]:
    """Return (full header lines, atom DataFrame)."""
    with path.open() as fh:
        header = [next(fh) for _ in range(9)]
    cols = header[8].split()[2:]   # drop 'ITEM:' and 'ATOMS'
    df = pd.read_csv(path, sep=r"\s+", skiprows=9, names=cols, engine="c")
    return header, df


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    summary = []
    for analyzed_name, csv_name, prefix, step in DEFAULT_PAIRS:
        soap_path  = args.soap_dir / analyzed_name
        coord_path = args.coord_dir / csv_name
        if not soap_path.exists():
            log.error("missing SOAP dump: %s", soap_path); continue
        if not coord_path.exists():
            log.error("missing coord CSV: %s", coord_path); continue

        t0 = time.perf_counter()
        header, df_soap = read_analyzed_dump(soap_path)
        df_coord = pd.read_csv(coord_path, usecols=["atom_id", "coord"])
        log.info("loaded %s  + %s  in %.1f s",
                 soap_path.name, coord_path.name, time.perf_counter() - t0)

        for col in ("id", "type", "x", "y", "z",
                    "dist_to_ref", "defect_prob"):
            if col not in df_soap.columns:
                log.error("%s missing column %s — skipping", soap_path, col)
                break
        else:
            merged = df_soap.merge(
                df_coord.rename(columns={"atom_id": "id"}),
                on="id", how="left", validate="one_to_one",
            )
            if merged["coord"].isna().any():
                log.error("%s: %d atoms without coord — skipping",
                          soap_path, int(merged["coord"].isna().sum()))
                continue

            merged = merged.sort_values("id", kind="stable").reset_index(drop=True)
            merged["coord"] = merged["coord"].astype(np.int64)

            out_prefix = "dump." + prefix + args.out_prefix_suffix
            out_path = args.out_dir / f"{out_prefix}.{step}"

            # Build text rows (space-separated)
            float_fmt = args.float_fmt
            parts = [
                np.char.mod("%d", merged["id"].to_numpy(np.int64)),
                np.char.mod("%d", merged["type"].to_numpy(np.int64)),
                np.char.mod(float_fmt, merged["x"].to_numpy()),
                np.char.mod(float_fmt, merged["y"].to_numpy()),
                np.char.mod(float_fmt, merged["z"].to_numpy()),
                np.char.mod(float_fmt, merged["dist_to_ref"].to_numpy()),
                np.char.mod(float_fmt, merged["defect_prob"].to_numpy()),
                np.char.mod("%d", merged["coord"].to_numpy(np.int64)),
            ]
            matrix = np.column_stack(parts)
            body = "\n".join(" ".join(row) for row in matrix)

            new_header = list(header)
            new_header[8] = ("ITEM: ATOMS id type x y z "
                             "dist_to_ref defect_prob coord\n")
            with out_path.open("w") as fh:
                fh.writelines(new_header)
                fh.write(body)
                fh.write("\n")
            log.info("  → %s (%d atoms)", out_path.name, len(merged))
            summary.append({"in": analyzed_name, "out": out_path.name,
                            "n_atoms": len(merged)})

    print()
    print(pd.DataFrame(summary).to_string(index=False))
    log.info("Done. %d files in %s/", len(summary), args.out_dir)


if __name__ == "__main__":
    main()
