#!/usr/bin/env python3
"""Compare g(r) and structural statistics for multiple PKA energies.

Usage
-----
    python scripts/compare_energies.py
    python scripts/compare_energies.py --data-dir muestras/ --output output/

Expects files named:  data_carbon_sp3_{E}.data   (E = 20, 40, 60)
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ac_analyzer.core.reader import parse_lammps_data
from ac_analyzer.analysis.coordination import add_coordination, hybridization_stats
from ac_analyzer.analysis.rdf import rdf_from_frame
from ac_analyzer.visualization.plots import PublicationStyle, save_figure

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("compare_energies")


SP3_CONCENTRATIONS = [20, 40, 60]
COLORS = ["#000000", "#3498DB", "#E74C3C"]
LABELS = ["20% sp³", "40% sp³", "60% sp³"]


def parse_args():
    p = argparse.ArgumentParser(description="Multi-energy g(r) comparison")
    p.add_argument("--data-dir", type=Path, default=Path("muestras"))
    p.add_argument("--output",   type=Path, default=Path("output"))
    p.add_argument("--r-max",    type=float, default=6.0)
    p.add_argument("--n-bins",   type=int,   default=200)
    p.add_argument("--r-min",    type=float, default=0.5)
    p.add_argument("--cutoff",   type=float, default=2.064,
                   help="C-C bond cutoff — first g(r) minimum (default 2.064 Å)")
    p.add_argument("--formats",  nargs="+", default=["pdf", "png"])
    return p.parse_args()


def load_energy(data_dir: Path, energy: int, cutoff: float):
    path = data_dir / f"data_carbon_sp3_{energy}.data"
    if not path.exists():
        log.warning("File not found, skipping: %s", path)
        return None

    log.info("Loading %s ...", path.name)
    frame = parse_lammps_data(path, timestep=energy * 100)
    frame = add_coordination(frame, cutoff=cutoff)
    return frame


def main():
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    PublicationStyle.setup()

    datasets = {}
    stats_rows = []

    for sp3 in SP3_CONCENTRATIONS:
        frame = load_energy(args.data_dir, sp3, args.cutoff)
        if frame is None:
            continue

        t = time.perf_counter()
        r, g_r, g_r_err = rdf_from_frame(
            frame, r_max=args.r_max, n_bins=args.n_bins, r_min=args.r_min
        )
        log.info("  g(r) %d%% sp3: %.2f s", sp3, time.perf_counter() - t)

        hs = hybridization_stats(frame.coordination)
        datasets[sp3] = (r, g_r, g_r_err)

        stats_rows.append({
            "sp3_target_%":   sp3,
            "sp_computed_%":  hs["sp_percent"],
            "sp2_computed_%": hs["sp2_percent"],
            "sp3_computed_%": hs["sp3_percent"],
            "mean_coord":     hs["mean_coord"],
            "E_rel":          hs["elastic_modulus_rel"],
            "n_atoms":        frame.n_atoms,
            "1st_peak_r_A":   float(r[g_r.argmax()]),
            "1st_peak_g":     float(g_r.max()),
        })

    if not datasets:
        log.error("No data files found in %s", args.data_dir)
        sys.exit(1)

    # ── Print summary table ─────────────────────────────────────────────────
    df = pd.DataFrame(stats_rows).set_index("sp3_target_%")
    print("\n── Structural Statistics vs sp³ Concentration ─────────")
    print(df[["sp_computed_%", "sp2_computed_%", "sp3_computed_%",
              "mean_coord", "E_rel", "1st_peak_r_A", "1st_peak_g"]
             ].to_string(float_format="{:.2f}".format))
    print()

    csv_path = args.output / "sp3_comparison_stats.csv"
    df.to_csv(csv_path)
    log.info("Stats saved → %s", csv_path)

    # ── Figure 1: g(r) overlay ──────────────────────────────────────────────
    fig1, ax1 = plt.subplots(figsize=(5.0, 3.5), constrained_layout=True)

    for (energy, (r, g_r, g_r_err)), color, label in zip(
        datasets.items(), COLORS, LABELS
    ):
        ax1.fill_between(r, g_r - g_r_err, g_r + g_r_err,
                         alpha=0.12, color=color, lw=0)
        ax1.plot(r, g_r, color=color, lw=1.6, label=label)

    ax1.axhline(1.0, color="#AAAAAA", lw=0.8, ls="--", alpha=0.7)
    ax1.axvline(args.cutoff, color="#888888", lw=0.9, ls=":",
                alpha=0.7, label=f"cutoff {args.cutoff} Å")
    ax1.set_xlabel(r"Distance $r$ (Å)")
    ax1.set_ylabel(r"$g(r)$")
    ax1.set_xlim(args.r_min, args.r_max)
    ax1.set_ylim(0)
    ax1.legend(loc="upper right", fontsize=9)
    ax1.set_title(r"$g(r)$ — Amorphous Carbon by sp³ Content")

    save_figure(fig1, args.output / "rdf_comparison", formats=args.formats)
    plt.close(fig1)

    # ── Figure 2: 3-panel individual ────────────────────────────────────────
    n = len(datasets)
    fig2, axes = plt.subplots(1, n, figsize=(3.5 * n, 3.2),
                              constrained_layout=True, sharey=True)
    if n == 1:
        axes = [axes]

    for ax, (energy, (r, g_r, g_r_err)), color, label in zip(
        axes, datasets.items(), COLORS, LABELS
    ):
        ax.fill_between(r, g_r - g_r_err, g_r + g_r_err,
                        alpha=0.2, color=color, lw=0)
        ax.plot(r, g_r, color=color, lw=1.5)
        ax.axhline(1.0, color="#AAAAAA", lw=0.8, ls="--", alpha=0.6)
        ax.axvline(args.cutoff, color="#888888", lw=0.8, ls=":", alpha=0.7)
        ax.set_xlabel(r"$r$ (Å)")
        ax.set_title(label)
        ax.set_xlim(args.r_min, args.r_max)
        ax.set_ylim(0)

    axes[0].set_ylabel(r"$g(r)$")

    save_figure(fig2, args.output / "rdf_panels", formats=args.formats)
    plt.close(fig2)

    # ── Figure 3: coordination bar chart ────────────────────────────────────
    sp3_found = list(datasets.keys())
    sp_vals  = [r["sp_computed_%"]  for r in stats_rows if r["sp3_target_%"] in sp3_found]
    sp2_vals = [r["sp2_computed_%"] for r in stats_rows if r["sp3_target_%"] in sp3_found]
    sp3_vals = [r["sp3_computed_%"] for r in stats_rows if r["sp3_target_%"] in sp3_found]

    x = np.arange(len(sp3_found))
    w = 0.22

    fig3, ax3 = plt.subplots(figsize=(4.5, 3.0), constrained_layout=True)
    ax3.bar(x - w, sp_vals,  w, label="sp",  color="#9B59B6", alpha=0.85)
    ax3.bar(x,     sp2_vals, w, label="sp²", color="#3498DB", alpha=0.85)
    ax3.bar(x + w, sp3_vals, w, label="sp³", color="#000000", alpha=0.85)

    ax3.set_xticks(x)
    ax3.set_xticklabels([f"{s}% sp³" for s in sp3_found])
    ax3.set_ylabel("Atoms (%)")
    ax3.set_ylim(0, 80)
    ax3.legend(loc="upper right")
    ax3.set_title("Hybridization vs Target sp³ Content")

    save_figure(fig3, args.output / "coordination_comparison", formats=args.formats)
    plt.close(fig3)

    log.info("All done. Outputs in %s/", args.output)


if __name__ == "__main__":
    main()
