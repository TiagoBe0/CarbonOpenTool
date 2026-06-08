#!/usr/bin/env python3
"""CLI: compute g(r) from a LAMMPS dump and produce publication figures.

Usage
-----
    python scripts/run_rdf.py dump.bench_ball.0
    python scripts/run_rdf.py dump.bench_ball.0 --r-max 8.0 --n-bins 200 --output output/
    python scripts/run_rdf.py dump.bench_ball.0 --dt-fs 0.5 --cutoff 1.9
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# Ensure the package is importable when running from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ac_analyzer.core.reader import parse_lammps_dump
from ac_analyzer.analysis.rdf import rdf_from_frame
from ac_analyzer.visualization.plots import plot_rdf, save_figure

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("run_rdf")


def parse_args():
    p = argparse.ArgumentParser(
        description="Compute g(r) from a LAMMPS custom dump file."
    )
    p.add_argument("dump", type=Path, help="Path to LAMMPS dump file")
    p.add_argument("--r-max",  type=float, default=6.0,  help="Max distance in Å (default 6.0)")
    p.add_argument("--n-bins", type=int,   default=150,  help="Number of histogram bins (default 150)")
    p.add_argument("--cutoff", type=float, default=2.064, help="C-C bond cutoff in Å — first g(r) minimum (default 2.064)")
    p.add_argument("--dt-fs",  type=float, default=1.0,  help="Timestep size in fs (default 1.0)")
    p.add_argument("--output", type=Path,  default=Path("output"), help="Output directory (default: output/)")
    p.add_argument("--formats", nargs="+", default=["pdf", "png"], help="Export formats (default: pdf png)")
    return p.parse_args()


def main():
    args = parse_args()

    if not args.dump.exists():
        log.error("Dump file not found: %s", args.dump)
        sys.exit(1)

    args.output.mkdir(parents=True, exist_ok=True)

    # ── 1. Read dump ────────────────────────────────────────────────────────
    log.info("Reading %s ...", args.dump)
    t0 = time.perf_counter()
    frame = parse_lammps_dump(args.dump, dt_fs=args.dt_fs)
    log.info("  %d atoms loaded in %.1f s", frame.n_atoms, time.perf_counter() - t0)

    # ── 2. Coordination stats ────────────────────────────────────────────────
    if frame.coordination.any():
        stats = frame.get_coordination_stats()
        print("\n── Coordination Statistics ──────────────────")
        print(f"  sp³ (coord=4) : {stats['sp3_percent']:6.2f}%  ({stats['sp3_count']:,} atoms)")
        print(f"  sp² (coord=3) : {stats['sp2_percent']:6.2f}%  ({stats['sp2_count']:,} atoms)")
        print(f"  defects       : {stats['defect_percent']:6.2f}%  ({stats['defect_count']:,} atoms)")
        print(f"  Total atoms   : {frame.n_atoms:,}")
        if frame.pe_atom.any():
            print(f"  Mean PE/atom  : {frame.pe_atom.mean():.4f} eV")
            print(f"  Total PE      : {frame.total_pe:.2f} eV")
    print()

    # ── 3. Compute g(r) ─────────────────────────────────────────────────────
    log.info("Computing g(r) — r_max=%.2f Å, %d bins ...", args.r_max, args.n_bins)
    t1 = time.perf_counter()
    r, g_r, g_r_err = rdf_from_frame(frame, r_max=args.r_max, n_bins=args.n_bins)
    log.info("  g(r) done in %.1f s", time.perf_counter() - t1)

    # ── 4. Print peak info ───────────────────────────────────────────────────
    i_peak1 = np.argmax(g_r[:len(g_r)//2])
    i_peak2 = np.argmax(g_r[len(g_r)//4:]) + len(g_r)//4
    print("── g(r) Peak Summary ────────────────────────")
    print(f"  1st peak : r = {r[i_peak1]:.3f} Å  →  g(r) = {g_r[i_peak1]:.3f}")
    print(f"  2nd peak : r = {r[i_peak2]:.3f} Å  →  g(r) = {g_r[i_peak2]:.3f}")
    print(f"  g(r→∞)   ≈ {g_r[-20:].mean():.4f}  (last 20 bins, should → 1)")
    print()

    # ── 5. Save CSV ──────────────────────────────────────────────────────────
    csv_path = args.output / "rdf_data.csv"
    df = pd.DataFrame({"r_angstrom": r, "g_r": g_r, "g_r_error": g_r_err})
    df.to_csv(csv_path, index=False, float_format="%.6f")
    log.info("Data saved → %s", csv_path)

    # ── 6. Figure ────────────────────────────────────────────────────────────
    stem = args.dump.stem
    fig_path = args.output / f"rdf_{stem}"
    log.info("Generating figure ...")
    fig = plot_rdf(
        r, g_r, g_r_err,
        cutoff=args.cutoff,
        label=f"g(r) — {stem}",
        title=f"Radial Distribution Function — {stem}",
    )
    save_figure(fig, fig_path, formats=args.formats)
    import matplotlib.pyplot as plt
    plt.close(fig)

    log.info("Done. Outputs in %s/", args.output)


if __name__ == "__main__":
    main()
