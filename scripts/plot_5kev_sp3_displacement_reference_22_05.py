#!/usr/bin/env python3
"""Compare 5 keV cumulative displacements against the reference frame.

Reads the corrected 22_05 runs:
  muestras_ca/5kev_sp3_{20,40,60}_22_05

For each run, frame 0 is used as the reference. The plotted quantity is the
number of atoms whose cumulative displacement is above the automatic
thermal-noise threshold used elsewhere in the project.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ac_analyzer.analysis.displacement import (  # noqa: E402
    auto_threshold,
    displacements_pbc,
    read_positions,
)

ENERGY_KEV = 5
SP3_LEVELS = (20, 40, 60)
DUMP_RE = re.compile(r"^dump\.ballistic\.sp3_(\d+)_(\d+)kev\.(\d+)$")
COLORS = {
    20: "#111111",
    40: "#1f77b4",
    60: "#d62728",
}


def step_of(path: Path) -> int:
    match = DUMP_RE.match(path.name)
    if match is None:
        return -1
    return int(match.group(3))


def run_dumps(run_dir: Path, sp3: int) -> list[Path]:
    pattern = re.compile(rf"^dump\.ballistic\.sp3_{sp3}_{ENERGY_KEV}kev\.(\d+)$")
    dumps = [p for p in run_dir.iterdir() if p.is_file() and pattern.match(p.name)]
    return sorted(dumps, key=step_of)


def analyze_run(base: Path, sp3: int) -> pd.DataFrame:
    run_name = f"{ENERGY_KEV}kev_sp3_{sp3}_22_05"
    run_dir = base / run_name
    dumps = run_dumps(run_dir, sp3)
    if len(dumps) < 2:
        raise FileNotFoundError(f"{run_name}: se encontraron {len(dumps)} dumps")

    ref = read_positions(dumps[0])
    rows = []
    for dump in dumps[1:]:
        frame = read_positions(dump)
        try:
            dr = displacements_pbc(ref, frame)
        except ValueError as exc:
            print(f"WARN: se omite {dump} ({exc})")
            continue
        mag = np.linalg.norm(dr, axis=1)
        threshold = auto_threshold(mag).threshold
        displaced = mag > threshold
        rows.append(
            {
                "run": run_name,
                "E_keV": ENERGY_KEV,
                "sp3_sample": sp3,
                "step": frame.timestep,
                "time_ps": frame.timestep * 1e-3,
                "threshold_cumulative_A": threshold,
                "n_displaced_cumulative": int(displaced.sum()),
                "max_dr_cumulative_A": float(mag.max()),
                "mean_dr_cumulative_A": float(mag[displaced].mean())
                if displaced.any()
                else 0.0,
            }
        )
    return pd.DataFrame(rows)


def plot(df: pd.DataFrame, out_stem: Path, formats: list[str]) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 3.9), constrained_layout=True)
    for sp3, sub in df.groupby("sp3_sample", sort=True):
        sub = sub.sort_values("step")
        ax.plot(
            sub["step"],
            sub["n_displaced_cumulative"],
            marker="o",
            ms=3.2,
            lw=1.4,
            color=COLORS.get(int(sp3), "#555555"),
            label=f"{int(sp3)}% sp3",
        )

    ax.set_xlabel("frame / step de referencia")
    ax.set_ylabel("átomos desplazados vs frame 0")
    ax.set_title("Desplazamiento acumulado - 5 keV")
    ax.grid(alpha=0.25)
    ax.legend(title="muestra", fontsize=8)

    out_stem.parent.mkdir(parents=True, exist_ok=True)
    for fmt in formats:
        path = out_stem.with_suffix(f".{fmt}")
        fig.savefig(path, dpi=300)
        print(f"Saved: {path}")
    plt.close(fig)


def main() -> None:
    base = ROOT / "muestras_ca"
    out_dir = ROOT / "output" / "lote_22_05"
    rows = []
    for sp3 in SP3_LEVELS:
        df = analyze_run(base, sp3)
        rows.append(df)
        print(
            f"sp3 {sp3}: {len(df) + 1} dumps, "
            f"último step {int(df['step'].max())}"
        )

    combined = pd.concat(rows, ignore_index=True)
    csv_path = out_dir / "5kev_sp3_20_40_60_displacement_vs_reference.csv"
    combined.to_csv(csv_path, index=False, float_format="%.6f")
    print(f"Saved: {csv_path}")

    plot(
        combined,
        out_dir / "5kev_sp3_20_40_60_displacement_vs_reference",
        ["png", "pdf"],
    )


if __name__ == "__main__":
    main()
