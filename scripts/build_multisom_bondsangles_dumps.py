#!/usr/bin/env python3
"""Build MultiSOM dumps with SOAP + bond/angle features.

For each frame in the sp3_20 cascade trajectory, this script:

1. Reads the original LAMMPS dump (canonical positions + simulation box).
2. Computes per-atom bond/angle stats (`theta_mean`, `theta_std`, `r_mean`)
   with `ac_analyzer.analysis.bonds_angles.per_atom_bond_stats`.
3. Pulls `dist_to_ref` and `defect_prob` from the matching SOAP-merged dump
   (already in `MultiSOM/data_sp3_20_soap/`).
4. Emits a new LAMMPS-style dump with the 5-feature header:

       ITEM: ATOMS id type x y z dist_to_ref defect_prob theta_mean theta_std r_mean

Output goes to `MultiSOM/data_sp3_20_bonds/`. Missing values (atoms with
fewer than 2 bonds) are filled with the column median of the well-defined
atoms so MultiSOM's robust scaler doesn't choke.

Usage
-----
    python scripts/build_multisom_bondsangles_dumps.py
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ac_analyzer.core.reader import parse_lammps_dump
from ac_analyzer.analysis.bonds_angles import per_atom_bond_stats


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("build_bondsangles_dumps")


# (canonical_dump_path,  soap_merged_path,  out_step,  phase)
DEFAULT_FRAMES = [
    ("dump.ballistic_ac.sp3_20.0",
     "dump.ballistic_ac.sp3_20_soapdistool.0",       "ballistic_ac.sp3_20", 0),
    ("dump.ballistic_ac.sp3_20.5000",
     "dump.ballistic_ac.sp3_20_soapdistool.5000",    "ballistic_ac.sp3_20", 5000),
    ("dump.ballistic_ac.sp3_20.10000",
     "dump.ballistic_ac.sp3_20_soapdistool.10000",   "ballistic_ac.sp3_20", 10000),
    ("dump.ballistic_ac.sp3_20.15000",
     "dump.ballistic_ac.sp3_20_soapdistool.15000",   "ballistic_ac.sp3_20", 15000),
    ("dump.ballistic_ac.sp3_20.20000",
     "dump.ballistic_ac.sp3_20_soapdistool.20000",   "ballistic_ac.sp3_20", 20000),
    ("dump.relax_ac.sp3_20.20000",
     "dump.relax_ac.sp3_20_soapdistool.20000",       "relax_ac.sp3_20",     20000),
]

OUT_FEATURES = ["dist_to_ref", "defect_prob",
                "theta_mean", "theta_std", "r_mean"]
OUT_SUFFIX = "_bondsdistool"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--orig-dir", type=Path,
                   default=Path("muestras/20kev_sp3_20"))
    p.add_argument("--soap-dir", type=Path,
                   default=Path("MultiSOM/data_sp3_20_soap"))
    p.add_argument("--out-dir", type=Path,
                   default=Path("MultiSOM/data_sp3_20_bonds"))
    p.add_argument("--cutoff", type=float, default=2.064)
    p.add_argument("--float-fmt", default="%.6f")
    return p.parse_args()


def read_soap_dump(path: Path) -> pd.DataFrame:
    """Pull just (id, dist_to_ref, defect_prob) from the SOAP-merged dump."""
    with path.open() as fh:
        header = [next(fh) for _ in range(9)]
    cols = header[8].split()[2:]
    df = pd.read_csv(path, sep=r"\s+", skiprows=9, names=cols, engine="c",
                     usecols=lambda c: c in {"id", "dist_to_ref",
                                             "defect_prob"})
    return df


def write_dump(out_path: Path, header: list[str], merged: pd.DataFrame,
               float_fmt: str) -> None:
    new_header = list(header)
    new_header[-1] = ("ITEM: ATOMS id type x y z "
                      + " ".join(OUT_FEATURES) + "\n")

    parts = [
        np.char.mod("%d",     merged["id"].to_numpy(np.int64)),
        np.char.mod("%d",     merged["type"].to_numpy(np.int64)),
        np.char.mod(float_fmt, merged["x"].to_numpy()),
        np.char.mod(float_fmt, merged["y"].to_numpy()),
        np.char.mod(float_fmt, merged["z"].to_numpy()),
    ]
    for feat in OUT_FEATURES:
        parts.append(np.char.mod(float_fmt, merged[feat].to_numpy()))

    matrix = np.column_stack(parts)
    body = "\n".join(" ".join(row) for row in matrix)
    with out_path.open("w") as fh:
        fh.writelines(new_header)
        fh.write(body)
        fh.write("\n")


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    summary = []
    for orig_name, soap_name, prefix, step in DEFAULT_FRAMES:
        orig_path = args.orig_dir / orig_name
        soap_path = args.soap_dir / soap_name
        if not orig_path.exists():
            log.error("missing original dump: %s — skipping", orig_path); continue
        if not soap_path.exists():
            log.error("missing soap dump: %s — skipping", soap_path); continue

        log.info("─── %s  (step %d) ─────────────────────", prefix, step)

        # 1) Load canonical dump (positions + box)
        t0 = time.perf_counter()
        frame = parse_lammps_dump(orig_path)
        log.info("  loaded %d atoms in %.1f s",
                 frame.n_atoms, time.perf_counter() - t0)

        # 2) Per-atom bond/angle stats
        t0 = time.perf_counter()
        per_atom = per_atom_bond_stats(frame, cutoff=args.cutoff)
        log.info("  bonds/angles in %.1f s   "
                 "(NaN theta_mean: %d, NaN r_mean: %d)",
                 time.perf_counter() - t0,
                 int(per_atom["theta_mean"].isna().sum()),
                 int(per_atom["r_mean"].isna().sum()))

        # 3) Fill NaN with column median (atoms with <2 bonds)
        for col in ("theta_mean", "theta_std", "r_mean"):
            med = per_atom[col].median()
            per_atom[col] = per_atom[col].fillna(med)

        # 4) Pull SOAP features
        t0 = time.perf_counter()
        soap_df = read_soap_dump(soap_path)
        log.info("  loaded SOAP cols in %.1f s",
                 time.perf_counter() - t0)

        # 5) Read header from canonical dump (to keep correct box)
        with orig_path.open() as fh:
            header = [next(fh) for _ in range(9)]

        # 6) Merge by atom_id
        positions_df = pd.DataFrame({
            "id": frame.atom_id.astype(np.int64),
            "type": frame.atom_type.astype(np.int64),
            "x": frame.positions[:, 0],
            "y": frame.positions[:, 1],
            "z": frame.positions[:, 2],
        })

        merged = (positions_df
                  .merge(soap_df, on="id", how="left", validate="one_to_one")
                  .merge(per_atom.rename(columns={"atom_id": "id"}),
                         on="id", how="left",
                         suffixes=("", "_bondsangles"),
                         validate="one_to_one"))
        # If `type` ended up duplicated, keep the original.
        if "type_bondsangles" in merged.columns:
            merged = merged.drop(columns=["type_bondsangles"])

        missing_soap = merged[["dist_to_ref", "defect_prob"]].isna().any(axis=1).sum()
        if missing_soap:
            log.warning("  %d atoms missing SOAP features — falling back to NaN→0",
                        int(missing_soap))
            merged[["dist_to_ref", "defect_prob"]] = (
                merged[["dist_to_ref", "defect_prob"]].fillna(0.0))

        # 7) Write
        out_prefix = "dump." + prefix + OUT_SUFFIX
        out_path = args.out_dir / f"{out_prefix}.{step}"
        write_dump(out_path, header, merged, args.float_fmt)
        log.info("  → %s", out_path.name)
        summary.append({"out": out_path.name, "n_atoms": len(merged)})

    print()
    print(pd.DataFrame(summary).to_string(index=False))
    log.info("Done. %d files in %s/", len(summary), args.out_dir)


if __name__ == "__main__":
    main()
