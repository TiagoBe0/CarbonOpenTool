#!/usr/bin/env python3
"""Figure like delta_sp3_and_range.png for the recent 22_05 runs.

Uses the nine corrected ballistic runs:
  E = 5, 10, 15 keV and sp3 = 20, 40, 60

Panel (a): Delta sp3 percentage points from frame 0 to the last available
ballistic dump.
Panel (b): PKA range from frame 0 to the last available ballistic dump,
using minimum-image PBC.
"""

from __future__ import annotations

import math
import re
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ac_analyzer.analysis.displacement import (  # noqa: E402
    displacements_pbc,
    read_positions,
)

ENERGIES = (5, 10, 15)
SP3_LEVELS = (20, 40, 60)
DUMP_RE = re.compile(r"^dump\.ballistic\.sp3_(\d+)_(\d+)kev\.(\d+)$")


plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "axes.labelsize": 12,
        "axes.titlesize": 12,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.fontsize": 10,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.major.size": 4,
        "ytick.major.size": 4,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "lines.linewidth": 1.3,
        "lines.markersize": 6,
        "axes.spines.top": True,
        "axes.spines.right": True,
    }
)

SAMPLE_COLORS = {
    20: "#1f77b4",
    40: "#d62728",
    60: "#2ca02c",
}
SAMPLE_MARKERS = {
    20: "o",
    40: "s",
    60: "^",
}
SAMPLE_LABELS = {
    20: r"a-C, $f_{sp^3}^0 \approx 0.20$",
    40: r"a-C, $f_{sp^3}^0 \approx 0.40$",
    60: r"a-C, $f_{sp^3}^0 \approx 0.60$",
}


def step_of(path: Path) -> int:
    match = DUMP_RE.match(path.name)
    return int(match.group(3)) if match else -1


def run_dumps(run_dir: Path, energy: int, sp3: int) -> list[Path]:
    pattern = re.compile(rf"^dump\.ballistic\.sp3_{sp3}_{energy}kev\.(\d+)$")
    dumps = [p for p in run_dir.iterdir() if p.is_file() and pattern.match(p.name)]
    return sorted(dumps, key=step_of)


def dump_columns(path: Path) -> tuple[int, list[str]]:
    with path.open() as fh:
        head = [next(fh) for _ in range(9)]
    return int(head[3]), head[8].strip().split()[2:]


def coord_fraction_sp3(path: Path) -> tuple[float, int]:
    n_atoms, cols = dump_columns(path)
    if "c_coord" not in cols:
        raise ValueError(f"{path} no tiene columna c_coord")
    coord_idx = cols.index("c_coord")
    hist: Counter[int] = Counter()
    with path.open() as fh:
        for _ in range(9):
            next(fh)
        for _, line in zip(range(n_atoms), fh):
            parts = line.split()
            hist[int(round(float(parts[coord_idx])))] += 1
    total = sum(hist.values())
    return hist.get(4, 0) / total, total


def read_pka_from_initial(path: Path) -> tuple[int, float, tuple[float, float, float]]:
    n_atoms, cols = dump_columns(path)
    required = {"id", "x", "y", "z", "vx", "vy", "vz"}
    if not required <= set(cols):
        missing = ", ".join(sorted(required - set(cols)))
        raise ValueError(f"{path} no tiene columnas: {missing}")
    usecols = [cols.index(c) for c in ("id", "x", "y", "z", "vx", "vy", "vz")]
    df = pd.read_csv(
        path,
        sep=r"\s+",
        skiprows=9,
        nrows=n_atoms,
        header=None,
        usecols=usecols,
        names=["id", "x", "y", "z", "vx", "vy", "vz"],
        engine="c",
    )
    v2 = df["vx"] ** 2 + df["vy"] ** 2 + df["vz"] ** 2
    row = df.iloc[int(v2.to_numpy().argmax())]
    return (
        int(row["id"]),
        float(math.sqrt(float(v2.max()))),
        (float(row["x"]), float(row["y"]), float(row["z"])),
    )


def analyze_run(base: Path, energy: int, sp3: int) -> dict:
    run = f"{energy}kev_sp3_{sp3}_22_05"
    run_dir = base / run
    dumps = run_dumps(run_dir, energy, sp3)
    if len(dumps) < 2:
        raise FileNotFoundError(f"{run}: se encontraron {len(dumps)} dumps")
    first, last = dumps[0], dumps[-1]

    sp3_pre, n_pre = coord_fraction_sp3(first)
    sp3_post, n_post = coord_fraction_sp3(last)

    pka_id, pka_v_pre, pka_pos_pre = read_pka_from_initial(first)
    ref = read_positions(first)
    post = read_positions(last)
    dr = displacements_pbc(ref, post)
    pka_index = np.where(ref.atom_id == pka_id)[0]
    if pka_index.size != 1:
        raise ValueError(f"{run}: PKA id {pka_id} no encontrado de forma única")
    pka_dr = dr[int(pka_index[0])]
    range_minimg = float(np.linalg.norm(pka_dr))
    range_naive = float(
        np.linalg.norm(post.pos[int(pka_index[0])] - np.asarray(pka_pos_pre))
    )
    l_min = float(np.min(ref.box_lengths))

    return {
        "run": run,
        "E_keV": energy,
        "sample_sp3": sp3,
        "step_pre": step_of(first),
        "step_post": step_of(last),
        "n_dumps": len(dumps),
        "n_atoms_pre": n_pre,
        "n_atoms_post": n_post,
        "sp3_pre_percent": 100.0 * sp3_pre,
        "sp3_post_percent": 100.0 * sp3_post,
        "delta_sp3_pp": 100.0 * (sp3_post - sp3_pre),
        "pka_id": pka_id,
        "pka_v_pre": pka_v_pre,
        "range_minimg_A": range_minimg,
        "range_naive_A": range_naive,
        "L_min_A": l_min,
        "cascada_borde": range_minimg >= 0.45 * l_min,
    }


def plot_panel(ax, df: pd.DataFrame, y_col: str, ylabel: str, hline_y: float | None = None) -> None:
    for sp3 in SP3_LEVELS:
        sub = df[df["sample_sp3"] == sp3].sort_values("E_keV")
        if sub.empty:
            continue
        ax.plot(
            sub["E_keV"],
            sub[y_col],
            color=SAMPLE_COLORS[sp3],
            marker=SAMPLE_MARKERS[sp3],
            label=SAMPLE_LABELS[sp3],
            markerfacecolor="white",
            markeredgewidth=1.2,
        )
    ax.set_xlabel(r"$E_{\mathrm{PKA}}$ (keV)")
    ax.set_ylabel(ylabel)
    if hline_y is not None:
        ax.axhline(hline_y, color="gray", linestyle=":", linewidth=0.6, zorder=0)
    ax.set_xticks(list(ENERGIES))
    ax.grid(True, axis="y", alpha=0.3, linestyle=":", linewidth=0.5)


def plot(df: pd.DataFrame, out_stem: Path) -> None:
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.2, 3.4), constrained_layout=False)
    fig.subplots_adjust(top=0.82, bottom=0.16, left=0.09, right=0.98, wspace=0.30)

    plot_panel(
        ax_a,
        df,
        "delta_sp3_pp",
        r"$\Delta f_{sp^3}$ (post $-$ pre, p.p.)",
        hline_y=0.0,
    )
    plot_panel(
        ax_b,
        df,
        "range_minimg_A",
        r"Rango del PKA, $|\Delta r_{\mathrm{PKA}}|$ (Å)",
    )

    ax_a.text(-0.18, 1.04, "a", transform=ax_a.transAxes, fontsize=13, fontweight="bold")
    ax_b.text(-0.18, 1.04, "b", transform=ax_b.transAxes, fontsize=13, fontweight="bold")

    handles, labels = ax_a.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=3,
        frameon=False,
        handletextpad=0.5,
        columnspacing=1.5,
    )

    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_stem.with_suffix(".pdf"), dpi=300, bbox_inches="tight")
    fig.savefig(out_stem.with_suffix(".png"), dpi=250, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    base = ROOT / "muestras_ca"
    out_dir = ROOT / "output" / "lote_22_05"
    rows = []
    for energy in ENERGIES:
        for sp3 in SP3_LEVELS:
            row = analyze_run(base, energy, sp3)
            rows.append(row)
            edge = "BORDE" if row["cascada_borde"] else "OK"
            print(
                f"{row['run']}: step {row['step_post']}, "
                f"Delta sp3={row['delta_sp3_pp']:+.3f} p.p., "
                f"range={row['range_minimg_A']:.2f} A [{edge}]"
            )

    df = pd.DataFrame(rows).sort_values(["sample_sp3", "E_keV"])
    csv_path = out_dir / "delta_sp3_and_range_5_10_15kev_sp3_20_40_60.csv"
    df.to_csv(csv_path, index=False, float_format="%.6f")
    print(f"Saved: {csv_path}")

    stem = out_dir / "delta_sp3_and_range_5_10_15kev_sp3_20_40_60"
    plot(df, stem)
    print(f"Saved: {stem.with_suffix('.pdf')}")
    print(f"Saved: {stem.with_suffix('.png')}")


if __name__ == "__main__":
    main()
