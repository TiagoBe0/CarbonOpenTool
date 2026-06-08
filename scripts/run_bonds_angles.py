#!/usr/bin/env python3
"""Enumerate bonds and bond-angles in a LAMMPS dump (amorphous carbon).

Writes three CSVs:
    bonds.csv     — one row per bond (i, j, dx, dy, dz, r)
    angles.csv    — one row per angle (apex, j, k, theta_deg)
    per_atom.csv  — atom_id, type, n_bonds, r_mean/std/min/max,
                    theta_mean/std/min/max

…and three figures:
    bond_length_histogram   (with grafite/diamond reference lines)
    bond_angle_histogram    (with sp/sp²/sp³ reference lines)
    theta_mean_vs_coord     (per-atom scatter, colour = theta_std)

Usage
-----
    python scripts/run_bonds_angles.py muestras/20kev_sp3_20/dump.ballistic_ac.sp3_20.0
    python scripts/run_bonds_angles.py <dump> --cutoff 1.95 --output output/bonds_sp3_20
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ac_analyzer.core.reader import parse_lammps_data, parse_lammps_dump
from ac_analyzer.analysis.bonds_angles import (
    compute_bonds, compute_angles, per_atom_bond_stats,
)
from ac_analyzer.visualization.plots import PublicationStyle, save_figure


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("run_bonds_angles")


# Reference values (Å and degrees) for amorphous carbon
REF_BOND_LENGTHS = [(1.42, "graphite (sp²)"),  (1.54, "diamond (sp³ ideal)")]
REF_BOND_ANGLES  = [(109.47, "sp³"), (120.0, "sp²"), (180.0, "sp")]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path,
                   help="LAMMPS dump or .data file")
    p.add_argument("--cutoff", type=float, default=2.064,
                   help="C-C neighbour cutoff in Å (default 2.064, first g(r) min)")
    p.add_argument("--output", type=Path, default=Path("output/bonds_angles"))
    p.add_argument("--formats", nargs="+", default=["pdf", "png"])
    p.add_argument("--no-save-bonds",  action="store_true",
                   help="Skip writing bonds.csv (can be very large)")
    p.add_argument("--no-save-angles", action="store_true",
                   help="Skip writing angles.csv (typically 2-3× larger than bonds)")
    return p.parse_args()


def load_frame(path: Path):
    if path.suffix == ".data" or "data" in path.name:
        return parse_lammps_data(path)
    return parse_lammps_dump(path)


def _new_fig(w: float = 5.5, h: float = 3.6):
    return plt.subplots(figsize=(w, h), constrained_layout=True)


def plot_bond_length_histogram(r: np.ndarray, cutoff: float, out: Path,
                               formats, tag: str):
    fig, ax = _new_fig(6.0, 3.6)
    bins = np.linspace(0.8 * r.min(), cutoff * 1.02, 80)
    ax.hist(r, bins=bins, density=True, color="#34495E",
            edgecolor="white", lw=0.4, alpha=0.85)
    for ref_r, lbl in REF_BOND_LENGTHS:
        ax.axvline(ref_r, color=PublicationStyle.COLORS["highlight"],
                   lw=1.1, ls="--")
        ax.text(ref_r, ax.get_ylim()[1] * 0.92, f" {lbl}\n {ref_r:.2f} Å",
                fontsize=8, color=PublicationStyle.COLORS["highlight"],
                rotation=90, va="top")
    ax.axvline(cutoff, color="gray", lw=0.8, ls=":")
    ax.set_xlabel(r"$r$ (Å)")
    ax.set_ylabel("Probability density")
    ax.set_title(f"Bond-length distribution — {tag} (cutoff = {cutoff:.3f} Å)")
    save_figure(fig, out / "bond_length_histogram", formats=formats)
    plt.close(fig)


def plot_bond_angle_histogram(theta: np.ndarray, out: Path, formats, tag: str):
    fig, ax = _new_fig(6.0, 3.6)
    bins = np.linspace(40.0, 180.0, 141)
    ax.hist(theta, bins=bins, density=True, color="#34495E",
            edgecolor="white", lw=0.4, alpha=0.85)
    ymax = ax.get_ylim()[1]
    for ref_a, lbl in REF_BOND_ANGLES:
        ax.axvline(ref_a, color=PublicationStyle.COLORS["highlight"],
                   lw=1.1, ls="--")
        ax.text(ref_a, ymax * 0.95, f" {lbl}\n {ref_a:.1f}°",
                fontsize=8, color=PublicationStyle.COLORS["highlight"],
                rotation=90, va="top")
    ax.set_xlabel(r"$\theta$ (°)")
    ax.set_ylabel("Probability density")
    ax.set_xlim(40, 180)
    ax.set_title(f"Bond-angle distribution — {tag}")
    save_figure(fig, out / "bond_angle_histogram", formats=formats)
    plt.close(fig)


def plot_theta_vs_coord(per_atom: pd.DataFrame, out: Path, formats,
                        tag: str, max_points: int = 30000):
    df = per_atom.dropna(subset=["theta_mean", "theta_std"])
    df = df[df["n_bonds"] >= 2]
    if df.empty:
        log.warning("No atoms with ≥2 bonds — skipping theta-vs-coord plot")
        return
    if len(df) > max_points:
        df = df.sample(max_points, random_state=7)

    fig, ax = _new_fig(6.0, 4.2)
    sc = ax.scatter(df["n_bonds"], df["theta_mean"], c=df["theta_std"],
                    s=2.5, alpha=0.45, cmap="viridis",
                    vmin=0, vmax=np.percentile(per_atom["theta_std"].dropna(),
                                               99),
                    rasterized=True)
    for ref_a, lbl in REF_BOND_ANGLES:
        ax.axhline(ref_a, color="#E74C3C", lw=0.8, ls="--", alpha=0.5)
        ax.text(ax.get_xlim()[1], ref_a, f" {lbl}", fontsize=8, color="#E74C3C",
                va="center")
    cbar = fig.colorbar(sc, ax=ax, pad=0.015)
    cbar.set_label(r"$\sigma(\theta)$ per atom (°)")
    ax.set_xlabel("Coordination (n_bonds)")
    ax.set_ylabel(r"$\langle\theta\rangle$ per atom (°)")
    ax.set_title(f"Per-atom angular fingerprint — {tag}")
    save_figure(fig, out / "theta_mean_vs_coord", formats=formats)
    plt.close(fig)


def main():
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    PublicationStyle.setup()

    if not args.input.exists():
        log.error("Input not found: %s", args.input); sys.exit(1)

    log.info("Reading %s ...", args.input.name)
    t0 = time.perf_counter()
    frame = load_frame(args.input)
    log.info("  %d atoms in %.1f s (box %s Å)",
             frame.n_atoms, time.perf_counter() - t0,
             np.round(frame.box_lengths, 2).tolist())

    # ── Bonds ──────────────────────────────────────────────────────────────
    t0 = time.perf_counter()
    bonds = compute_bonds(frame, cutoff=args.cutoff)
    log.info("compute_bonds  → %d bonds in %.1f s",
             bonds.n_bonds, time.perf_counter() - t0)

    # ── Angles ─────────────────────────────────────────────────────────────
    t0 = time.perf_counter()
    angles = compute_angles(frame, cutoff=args.cutoff)
    log.info("compute_angles → %d angles in %.1f s",
             angles.n_angles, time.perf_counter() - t0)

    # ── Per-atom stats ─────────────────────────────────────────────────────
    t0 = time.perf_counter()
    per_atom = per_atom_bond_stats(frame, cutoff=args.cutoff)
    log.info("per_atom_stats → %d atoms in %.1f s",
             len(per_atom), time.perf_counter() - t0)

    # ── Summary printed to stdout ──────────────────────────────────────────
    print()
    print(f"── Bond-length distribution (N = {bonds.n_bonds:,}) ─────────")
    print(f"  mean ± std : {bonds.r.mean():.3f} ± {bonds.r.std():.3f} Å")
    print(f"  median     : {np.median(bonds.r):.3f} Å")
    print(f"  range      : [{bonds.r.min():.3f}, {bonds.r.max():.3f}] Å")
    print()
    print(f"── Bond-angle distribution (K = {angles.n_angles:,}) ─────────")
    print(f"  mean ± std : {angles.theta.mean():.2f} ± {angles.theta.std():.2f} °")
    print(f"  median     : {np.median(angles.theta):.2f} °")
    print()
    print("── Per-atom coordination summary ────────────────────")
    coord_counts = per_atom["n_bonds"].value_counts().sort_index()
    for k, n in coord_counts.items():
        print(f"  coord={k:>2d}: {n:>7,} atoms  ({100*n/len(per_atom):5.2f}%)")
    print()

    # ── Save CSVs ──────────────────────────────────────────────────────────
    tag = args.input.stem
    if not args.no_save_bonds:
        t0 = time.perf_counter()
        pd.DataFrame({
            "i": bonds.i, "j": bonds.j,
            "dx": bonds.vec[:, 0], "dy": bonds.vec[:, 1], "dz": bonds.vec[:, 2],
            "r":  bonds.r,
        }).to_csv(args.output / "bonds.csv", index=False, float_format="%.6f")
        log.info("bonds.csv  written in %.1f s", time.perf_counter() - t0)

    if not args.no_save_angles:
        t0 = time.perf_counter()
        pd.DataFrame({
            "apex": angles.apex, "j": angles.j, "k": angles.k,
            "theta_deg": angles.theta,
        }).to_csv(args.output / "angles.csv", index=False, float_format="%.4f")
        log.info("angles.csv written in %.1f s", time.perf_counter() - t0)

    per_atom.to_csv(args.output / "per_atom.csv", index=False,
                    float_format="%.4f")
    log.info("per_atom.csv written")

    # ── Figures ───────────────────────────────────────────────────────────
    plot_bond_length_histogram(bonds.r, args.cutoff, args.output, args.formats,
                               tag)
    plot_bond_angle_histogram(angles.theta, args.output, args.formats, tag)
    plot_theta_vs_coord(per_atom, args.output, args.formats, tag)

    log.info("Done. Outputs in %s/", args.output)


if __name__ == "__main__":
    main()
