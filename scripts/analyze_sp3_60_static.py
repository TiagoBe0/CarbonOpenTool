#!/usr/bin/env python3
"""Static structural analysis of sp3_60 dumps (reference + two cascades).

For each dump (t=0 reference, 5 keV PKA snapshot, 20 keV PKA snapshot) computes
RDF g(r), running coordination n(r), static structure factor S(k), angular
distribution function (ADF), per-atom coordination/hybridization counts, and
Steinhardt-based hybridization classification. Produces per-dump CSVs and
overlay comparison figures.

Usage
-----
    python scripts/analyze_sp3_60_static.py
    python scripts/analyze_sp3_60_static.py --skip-steinhardt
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

from ac_analyzer.core.reader import parse_lammps_dump
from ac_analyzer.analysis.rdf import rdf_from_frame, running_coordination
from ac_analyzer.analysis.adf import adf_from_frame
from ac_analyzer.analysis.coordination import (
    compute_coordination, hybridization_stats,
)
from ac_analyzer.analysis.structure_factor import calculate_structure_factor
from ac_analyzer.visualization.plots import PublicationStyle, save_figure

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("analyze_sp3_60")


DUMPS = [
    # (label,                file_name,                                      color,     ls)
    ("Reference (t=0)",      "dump.ballistic_ac.sp3_60.0",                   "#000000", "-"),
    ("PKA 5 keV (t=5 ps)",   "dump.ballistic_ac.sp3_60_5kev.5000",           "#3498DB", "--"),
    ("PKA 20 keV (t=2 ps)",  "dump.ballistic_ac.sp3_60_20kev.2000",          "#E74C3C", "-."),
]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dump-dir", type=Path,
                   default=Path("muestras/20kev_sp3_60"))
    p.add_argument("--output",   type=Path,
                   default=Path("output/20kev_sp3_60/static"))
    p.add_argument("--cutoff", type=float, default=2.064,
                   help="C-C bond cutoff (Å), first g(r) minimum (default 2.064)")
    p.add_argument("--r-max",  type=float, default=6.0)
    p.add_argument("--n-bins", type=int,   default=300)
    p.add_argument("--r-min",  type=float, default=0.5)
    p.add_argument("--adf-bins", type=int, default=180)
    p.add_argument("--k-max",  type=float, default=20.0)
    p.add_argument("--n-k",    type=int,   default=600)
    p.add_argument("--skip-steinhardt", action="store_true")
    p.add_argument("--formats", nargs="+", default=["pdf", "png"])
    return p.parse_args()


def _new_fig(w: float = 5.5, h: float = 3.6):
    return plt.subplots(figsize=(w, h), constrained_layout=True)


def analyze_dump(path: Path, args) -> dict:
    log.info("Reading %s ...", path.name)
    t0 = time.perf_counter()
    frame = parse_lammps_dump(path)
    log.info("  %d atoms loaded in %.1f s", frame.n_atoms, time.perf_counter() - t0)

    box_vol = float(np.prod(frame.box_lengths))
    density = frame.n_atoms / box_vol

    # --- g(r), n(r) ---------------------------------------------------------
    t1 = time.perf_counter()
    r, g_r, g_err = rdf_from_frame(
        frame, r_max=args.r_max, n_bins=args.n_bins, r_min=args.r_min,
    )
    n_r = running_coordination(r, g_r, density)
    log.info("  g(r), n(r) in %.1f s", time.perf_counter() - t1)

    # --- S(k) from g(r) -----------------------------------------------------
    t1 = time.perf_counter()
    k, S_k = calculate_structure_factor(r, g_r, density,
                                        k_max=args.k_max, n_k=args.n_k)
    log.info("  S(k) in %.1f s", time.perf_counter() - t1)

    # --- ADF ----------------------------------------------------------------
    t1 = time.perf_counter()
    theta, adf = adf_from_frame(frame, cutoff=args.cutoff, n_bins=args.adf_bins)
    log.info("  ADF in %.1f s", time.perf_counter() - t1)

    # --- Coordination / hybridization --------------------------------------
    t1 = time.perf_counter()
    coord = compute_coordination(frame.positions, frame.box_lengths,
                                 cutoff=args.cutoff)
    hyb = hybridization_stats(coord)
    log.info("  coord in %.1f s  ⟨n⟩=%.3f  sp²=%.2f%%  sp³=%.2f%%  def=%.2f%%",
             time.perf_counter() - t1, hyb["mean_coord"],
             hyb["sp2_percent"], hyb["sp3_percent"], hyb["defect_percent"])

    # --- Steinhardt (optional, slower) -------------------------------------
    stein = None
    if not args.skip_steinhardt:
        try:
            from ac_analyzer.analysis.steinhardt import (
                compute_steinhardt, classify_hybridization, steinhardt_stats,
            )
            t1 = time.perf_counter()
            q = compute_steinhardt(frame, q_values=(3, 4, 6),
                                   cutoff=args.cutoff, averaged=True)
            labels = classify_hybridization(q)
            stats = steinhardt_stats(q)
            log.info("  Steinhardt in %.1f s", time.perf_counter() - t1)

            n = len(labels)
            stein = {
                "stats": stats,
                "frac_sp3":       float((labels == "sp3").sum()) / n,
                "frac_sp2":       float((labels == "sp2").sum()) / n,
                "frac_amorphous": float((labels == "amorphous").sum()) / n,
                "labels": labels, "q": q,
            }
        except Exception as e:
            log.warning("Steinhardt failed: %s — skipping", e)

    return dict(
        path=path, n_atoms=frame.n_atoms, density=density,
        box_lengths=frame.box_lengths,
        r=r, g_r=g_r, g_err=g_err, n_r=n_r,
        k=k, S_k=S_k,
        theta=theta, adf=adf,
        coord=coord, hyb=hyb,
        stein=stein,
    )


# --------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------

def plot_rdf_overlay(results, dump_meta, args):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.8),
                                   constrained_layout=True)
    for res, (label, _, color, ls) in zip(results, dump_meta):
        ax1.plot(res["r"], res["g_r"], lw=1.6, color=color, ls=ls, label=label)
        ax2.plot(res["r"], res["n_r"], lw=1.6, color=color, ls=ls, label=label)
    ax1.axvline(args.cutoff, color="gray", lw=0.8, ls=":")
    ax1.set_xlabel(r"$r$ (Å)")
    ax1.set_ylabel(r"$g(r)$")
    ax1.set_xlim(args.r_min, args.r_max)
    ax1.set_title("Radial distribution function")
    ax1.legend(fontsize=8)

    ax2.axvline(args.cutoff, color="gray", lw=0.8, ls=":")
    ax2.set_xlabel(r"$r$ (Å)")
    ax2.set_ylabel(r"$n(r)$  (running coord.)")
    ax2.set_xlim(args.r_min, args.r_max)
    ax2.set_title("Running coordination number")
    ax2.legend(fontsize=8)

    fig.suptitle("60% sp³ — reference vs PKA cascades", fontsize=12)
    save_figure(fig, args.output / "rdf_nr_comparison", formats=args.formats)
    plt.close(fig)


def plot_structure_factor(results, dump_meta, args):
    fig, ax = _new_fig(6.0, 3.8)
    for res, (label, _, color, ls) in zip(results, dump_meta):
        ax.plot(res["k"], res["S_k"], lw=1.5, color=color, ls=ls, label=label)
    ax.axhline(1.0, color="gray", lw=0.6, ls=":")
    ax.set_xlabel(r"$k$ (Å$^{-1}$)")
    ax.set_ylabel(r"$S(k)$")
    ax.set_xlim(0, args.k_max)
    ax.set_title("Static structure factor — 60% sp³")
    ax.legend(fontsize=9)
    save_figure(fig, args.output / "structure_factor_comparison",
                formats=args.formats)
    plt.close(fig)


def plot_adf_overlay(results, dump_meta, args):
    fig, ax = _new_fig(6.0, 3.8)
    for res, (label, _, color, ls) in zip(results, dump_meta):
        ax.plot(res["theta"], res["adf"], lw=1.5, color=color, ls=ls,
                label=label)
    for ref_angle, txt in [(109.47, "sp³"), (120.0, "sp²"), (180.0, "sp")]:
        ax.axvline(ref_angle, color="gray", lw=0.7, ls=":")
        ax.text(ref_angle, ax.get_ylim()[1] * 0.95 if False else 0,
                f" {txt} ({ref_angle:.1f}°)", fontsize=7,
                color="gray", rotation=90, va="bottom")
    ax.set_xlabel(r"$\theta$ (°)")
    ax.set_ylabel(r"$P(\theta)$  (deg$^{-1}$)")
    ax.set_xlim(40, 180)
    ax.set_title("Angular distribution — 60% sp³")
    ax.legend(fontsize=9)
    save_figure(fig, args.output / "adf_comparison", formats=args.formats)
    plt.close(fig)


def plot_coordination_bars(results, dump_meta, args):
    cats = ["sp (k=2)", "sp² (k=3)", "sp³ (k=4)", "under (k<2)", "over (k>4)"]
    keys = ["sp_percent", "sp2_percent", "sp3_percent",
            "under_percent", "over_percent"]

    fig, ax = _new_fig(6.5, 3.8)
    x = np.arange(len(cats))
    w = 0.26
    for i, (res, (label, _, color, _)) in enumerate(zip(results, dump_meta)):
        vals = [res["hyb"][k] for k in keys]
        offset = (i - 1) * w
        bars = ax.bar(x + offset, vals, w, color=color, alpha=0.85,
                      edgecolor="black", lw=0.4, label=label)
        for xi, v in zip(x + offset, vals):
            if v >= 0.05:
                ax.text(xi, v, f"{v:.1f}", ha="center", va="bottom",
                        fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylabel("Fraction of atoms (%)")
    ax.set_title("Coordination breakdown (cutoff = %.3f Å)" % args.cutoff)
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", ls=":", lw=0.4, alpha=0.4)
    save_figure(fig, args.output / "coordination_comparison",
                formats=args.formats)
    plt.close(fig)


def plot_steinhardt_bars(results, dump_meta, args):
    if any(r["stein"] is None for r in results):
        log.info("Skipping Steinhardt plot — missing data")
        return
    cats = ["sp³", "sp²", "amorphous"]
    keys = ["frac_sp3", "frac_sp2", "frac_amorphous"]

    fig, ax = _new_fig(5.5, 3.6)
    x = np.arange(len(cats))
    w = 0.26
    for i, (res, (label, _, color, _)) in enumerate(zip(results, dump_meta)):
        vals = [res["stein"][k] * 100.0 for k in keys]
        offset = (i - 1) * w
        ax.bar(x + offset, vals, w, color=color, alpha=0.85,
               edgecolor="black", lw=0.4, label=label)
        for xi, v in zip(x + offset, vals):
            ax.text(xi, v, f"{v:.1f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylabel("Fraction of atoms (%)")
    ax.set_title("Hybridization classification — Steinhardt q4/q6")
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", ls=":", lw=0.4, alpha=0.4)
    save_figure(fig, args.output / "steinhardt_comparison",
                formats=args.formats)
    plt.close(fig)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    PublicationStyle.setup()

    dump_meta = []
    results   = []
    for label, fname, color, ls in DUMPS:
        path = args.dump_dir / fname
        if not path.exists():
            log.error("Missing dump: %s", path); sys.exit(1)
        dump_meta.append((label, fname, color, ls))
        results.append(analyze_dump(path, args))

    # Per-dump CSVs
    for (label, fname, _, _), res in zip(dump_meta, results):
        slug = Path(fname).stem.replace("dump.ballistic_ac.", "")

        pd.DataFrame({
            "r_A": res["r"], "g_r": res["g_r"], "g_r_err": res["g_err"],
            "n_r": res["n_r"],
        }).to_csv(args.output / f"rdf_{slug}.csv", index=False,
                  float_format="%.6f")

        pd.DataFrame({"k_invA": res["k"], "S_k": res["S_k"]}).to_csv(
            args.output / f"sk_{slug}.csv", index=False, float_format="%.6f")

        pd.DataFrame({"theta_deg": res["theta"], "adf": res["adf"]}).to_csv(
            args.output / f"adf_{slug}.csv", index=False, float_format="%.6f")

    # Hybridization summary across dumps
    rows = []
    for (label, fname, _, _), res in zip(dump_meta, results):
        row = {"label": label, "file": fname,
               "n_atoms": res["n_atoms"],
               "density_at_per_A3": res["density"]}
        row.update({k: res["hyb"][k] for k in (
            "mean_coord", "sp_percent", "sp2_percent", "sp3_percent",
            "under_percent", "over_percent", "defect_percent",
            "elastic_modulus_rel",
        )})
        if res["stein"] is not None:
            row.update({
                "stein_sp3_pct":       100.0 * res["stein"]["frac_sp3"],
                "stein_sp2_pct":       100.0 * res["stein"]["frac_sp2"],
                "stein_amorphous_pct": 100.0 * res["stein"]["frac_amorphous"],
                "q3_avg_mean": res["stein"]["stats"].get("q3_avg_mean"),
                "q4_avg_mean": res["stein"]["stats"].get("q4_avg_mean"),
                "q6_avg_mean": res["stein"]["stats"].get("q6_avg_mean"),
            })
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(args.output / "summary.csv", index=False,
                   float_format="%.4f")
    print("\n── Summary (60% sp³) ─────────────────────────────────────────")
    print(summary.to_string(index=False, float_format="{:.3f}".format))
    print()

    # Figures
    plot_rdf_overlay(results, dump_meta, args)
    plot_structure_factor(results, dump_meta, args)
    plot_adf_overlay(results, dump_meta, args)
    plot_coordination_bars(results, dump_meta, args)
    plot_steinhardt_bars(results, dump_meta, args)

    log.info("Done. Outputs in %s/", args.output)


if __name__ == "__main__":
    main()
