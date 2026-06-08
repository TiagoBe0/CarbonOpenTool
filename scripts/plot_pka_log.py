#!/usr/bin/env python3
"""Publication figures for a LAMMPS PKA cascade log.

Reads the slurm/LAMMPS log file produced by a ballistic-cascade simulation
and emits one publication-quality figure per relevant thermo column,
to demonstrate physical correctness of the run.

Usage
-----
    python scripts/plot_pka_log.py muestras/20kev_sp3_20/slurm-pka_sp3_20-1095944.out
    python scripts/plot_pka_log.py <log> --output output/20kev_sp3_20 --tag 20keV_sp3_20
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ac_analyzer.visualization.plots import PublicationStyle, save_figure

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("plot_pka_log")


# ---------------------------------------------------------------------------
# Log parsing
# ---------------------------------------------------------------------------

HEADER_RE = re.compile(r"^\s*Step\s+Temp\b")
LOOP_RE   = re.compile(r"^\s*Loop time")
ROW_RE    = re.compile(r"^\s*[+-]?\d")


def parse_lammps_log(path: Path) -> pd.DataFrame:
    """Concatenate every thermo block in a LAMMPS log into one DataFrame.

    Skips repeated step rows where a `run` continues from the previous one.
    """
    blocks: list[pd.DataFrame] = []
    with path.open() as f:
        lines = f.readlines()

    i = 0
    while i < len(lines):
        if HEADER_RE.match(lines[i]):
            cols = lines[i].split()
            i += 1
            rows: list[list[float]] = []
            while i < len(lines) and not LOOP_RE.match(lines[i]):
                if ROW_RE.match(lines[i]):
                    parts = lines[i].split()
                    if len(parts) == len(cols):
                        try:
                            rows.append([float(x) for x in parts])
                        except ValueError:
                            pass
                i += 1
            if rows:
                blocks.append(pd.DataFrame(rows, columns=cols))
        else:
            i += 1

    if not blocks:
        raise RuntimeError(f"No thermo block found in {path}")

    df = pd.concat(blocks, ignore_index=True)
    df = df.drop_duplicates(subset="Step", keep="last").reset_index(drop=True)

    # Drop rows where the cascade hasn't started yet (no Time column or only step 0)
    if "Time" not in df.columns:
        raise RuntimeError(f"Log has no `Time` column — got {list(df.columns)}")

    # Keep only the cascade run (PKA already injected ⇒ has c_ke_pka)
    if "c_ke_pka" in df.columns:
        df = df[df["c_ke_pka"].notna()].reset_index(drop=True)

    return df


# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------

def _new_fig():
    fig, ax = plt.subplots(figsize=(5.0, 3.4), constrained_layout=True)
    return fig, ax


def _annotate_ballistic(ax, t_max: float = 0.3) -> None:
    """Shade the early ballistic phase (≲ 0.3 ps) for visual context."""
    ax.axvspan(0, t_max, color="#F39C12", alpha=0.10, lw=0,
               label=f"ballistic phase (t < {t_max} ps)")


def plot_total_temperature(df, out, tag, formats):
    fig, ax = _new_fig()
    ax.plot(df["Time"], df["Temp"], color=PublicationStyle.COLORS["data"], lw=1.4)
    _annotate_ballistic(ax)
    ax.set_xlabel(r"Time (ps)")
    ax.set_ylabel(r"Temperature $T$ (K)")
    ax.set_title(rf"Global temperature — {tag}")
    ax.set_xlim(0, df["Time"].max())
    ax.legend(loc="upper right", fontsize=9)
    save_figure(fig, out / "temperature_total", formats=formats)
    plt.close(fig)


def plot_active_temperature(df, out, tag, formats):
    fig, ax = _new_fig()
    ax.plot(df["Time"], df["c_Tactive"],
            color=PublicationStyle.COLORS["secondary"], lw=1.4,
            label="active region")
    ax.plot(df["Time"], df["Temp"],
            color=PublicationStyle.COLORS["data"], lw=1.0, ls="--",
            alpha=0.7, label="full system")
    _annotate_ballistic(ax)
    ax.set_xlabel(r"Time (ps)")
    ax.set_ylabel(r"Temperature $T$ (K)")
    ax.set_title(rf"Active-region temperature — {tag}")
    ax.set_xlim(0, df["Time"].max())
    ax.legend(loc="upper right", fontsize=9)
    save_figure(fig, out / "temperature_active", formats=formats)
    plt.close(fig)


def plot_pka_kinetic_energy(df, out, tag, formats):
    fig, ax = _new_fig()
    # Mask non-positive values for log scale
    ke = df["c_ke_pka"].copy()
    mask = ke > 0
    ax.semilogy(df.loc[mask, "Time"], ke[mask],
                color=PublicationStyle.COLORS["highlight"], lw=1.4)
    ax.set_xlabel(r"Time (ps)")
    ax.set_ylabel(r"PKA kinetic energy $E_{k,\,\mathrm{PKA}}$ (eV)")
    ax.set_title(rf"PKA kinetic-energy decay — {tag}")
    ax.set_xlim(0, df["Time"].max())
    ax.grid(True, which="both", axis="y", ls=":", lw=0.4, alpha=0.4)
    save_figure(fig, out / "pka_kinetic_energy", formats=formats)
    plt.close(fig)


def plot_potential_energy(df, out, tag, formats):
    fig, ax = _new_fig()
    ax.plot(df["Time"], df["PotEng"],
            color=PublicationStyle.COLORS["data"], lw=1.4)
    _annotate_ballistic(ax)
    ax.set_xlabel(r"Time (ps)")
    ax.set_ylabel(r"Potential energy per atom (eV)")
    ax.set_title(rf"Potential energy — {tag}")
    ax.set_xlim(0, df["Time"].max())
    ax.legend(loc="lower left", fontsize=9)
    save_figure(fig, out / "potential_energy", formats=formats)
    plt.close(fig)


def plot_kinetic_energy(df, out, tag, formats):
    fig, ax = _new_fig()
    ax.plot(df["Time"], df["KinEng"],
            color=PublicationStyle.COLORS["tertiary"], lw=1.4)
    _annotate_ballistic(ax)
    ax.set_xlabel(r"Time (ps)")
    ax.set_ylabel(r"Kinetic energy per atom (eV)")
    ax.set_title(rf"Kinetic energy — {tag}")
    ax.set_xlim(0, df["Time"].max())
    ax.legend(loc="upper right", fontsize=9)
    save_figure(fig, out / "kinetic_energy", formats=formats)
    plt.close(fig)


def plot_total_energy(df, out, tag, formats):
    fig, ax = _new_fig()
    e0 = df["TotEng"].iloc[0]
    delta = (df["TotEng"] - e0) * 1e3   # meV/atom
    ax.plot(df["Time"], delta,
            color=PublicationStyle.COLORS["data"], lw=1.4)
    _annotate_ballistic(ax)
    ax.axhline(0.0, color="#888888", lw=0.8, ls="--", alpha=0.7)
    ax.set_xlabel(r"Time (ps)")
    ax.set_ylabel(r"$\Delta E_\mathrm{tot}$ per atom (meV)")
    ax.set_title(rf"Total-energy drift — {tag}")
    ax.set_xlim(0, df["Time"].max())
    ax.legend(loc="upper right", fontsize=9)
    # Annotate cumulative dissipation (ΔE × N):
    # We don't know N from the log alone, but the per-atom drift is the headline.
    save_figure(fig, out / "total_energy", formats=formats)
    plt.close(fig)


def plot_adaptive_timestep(df, out, tag, formats):
    fig, ax = _new_fig()
    ax.semilogy(df["Step"], df["Dt"] * 1e3,   # ps → fs
                color=PublicationStyle.COLORS["secondary"], lw=1.4)
    ax.axhline(1.0, color="#888888", lw=0.8, ls="--", alpha=0.7,
               label=r"max $\Delta t = 1$ fs")
    ax.set_xlabel(r"MD step")
    ax.set_ylabel(r"Adaptive timestep $\Delta t$ (fs)")
    ax.set_title(rf"Adaptive timestep — {tag}")
    ax.grid(True, which="both", axis="y", ls=":", lw=0.4, alpha=0.4)
    ax.legend(loc="lower right", fontsize=9)
    save_figure(fig, out / "adaptive_timestep", formats=formats)
    plt.close(fig)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="Publication-quality plots from a LAMMPS PKA log."
    )
    p.add_argument("log", type=Path, help="Path to LAMMPS slurm/log file")
    p.add_argument("--output", type=Path,
                   default=Path("output/20kev_sp3_20"),
                   help="Output directory (default: output/20kev_sp3_20)")
    p.add_argument("--tag", type=str, default="20 keV PKA, 20% sp³",
                   help="Label used in figure titles")
    p.add_argument("--formats", nargs="+", default=["pdf", "png"],
                   help="Export formats (default: pdf png)")
    return p.parse_args()


def main():
    args = parse_args()

    if not args.log.exists():
        log.error("Log file not found: %s", args.log)
        sys.exit(1)

    PublicationStyle.setup()
    args.output.mkdir(parents=True, exist_ok=True)

    log.info("Parsing %s ...", args.log)
    df = parse_lammps_log(args.log)
    log.info("  %d thermo rows, columns: %s", len(df), list(df.columns))
    log.info("  time range: %.3f → %.3f ps  (%d steps)",
             df["Time"].min(), df["Time"].max(), int(df["Step"].max()))

    csv_path = args.output / "thermo.csv"
    df.to_csv(csv_path, index=False)
    log.info("Thermo data saved → %s", csv_path)

    # Quick physics summary
    print("\n── Physical-correctness summary ─────────────────────────────")
    print(f"  Initial T (full)     : {df['Temp'].iloc[0]:8.2f} K")
    print(f"  Final   T (full)     : {df['Temp'].iloc[-1]:8.2f} K")
    if "c_Tactive" in df.columns:
        print(f"  Initial T (active)   : {df['c_Tactive'].iloc[0]:8.2f} K")
        print(f"  Final   T (active)   : {df['c_Tactive'].iloc[-1]:8.2f} K")
    if "c_ke_pka" in df.columns:
        print(f"  Initial PKA KE       : {df['c_ke_pka'].iloc[0]:.4e} eV")
        print(f"  Final   PKA KE       : {df['c_ke_pka'].iloc[-1]:.4e} eV")
    de = (df["TotEng"].iloc[-1] - df["TotEng"].iloc[0]) * 1e3
    print(f"  Δ TotEng/atom        : {de:+8.3f} meV")
    print(f"  Min Δt               : {df['Dt'].min()*1e3:.4f} fs")
    print(f"  Max Δt               : {df['Dt'].max()*1e3:.4f} fs")
    print()

    log.info("Rendering figures → %s/", args.output)
    plot_total_temperature(df, args.output, args.tag, args.formats)
    plot_active_temperature(df, args.output, args.tag, args.formats)
    plot_pka_kinetic_energy(df, args.output, args.tag, args.formats)
    plot_potential_energy(df, args.output, args.tag, args.formats)
    plot_kinetic_energy(df, args.output, args.tag, args.formats)
    plot_total_energy(df, args.output, args.tag, args.formats)
    plot_adaptive_timestep(df, args.output, args.tag, args.formats)

    log.info("Done.")


if __name__ == "__main__":
    main()
