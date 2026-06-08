#!/usr/bin/env python3
"""
Figura publicable con dos paneles:
  (a) Δsp³ pre→post vs E_PKA, una curva por sp³ inicial
  (b) Rango del PKA vs E_PKA, una curva por sp³ inicial

Usa solo corridas canónicas con cascada contenida (cascada_borde=False)
para que el rango no esté sesgado por PBC.

Salida: output/figures/delta_sp3_and_range.pdf (vectorial)
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


# estilo Nature
plt.rcParams.update({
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
})

SAMPLE_COLORS = {
    "20": "#1f77b4",   # azul
    "40": "#d62728",   # rojo
    "60": "#2ca02c",   # verde
}
SAMPLE_MARKERS = {
    "20": "o",
    "40": "s",
    "60": "^",
}
SAMPLE_LABELS = {
    "20": r"a-C, $f_{sp^3}^0 = 0.18$",
    "40": r"a-C, $f_{sp^3}^0 = 0.39$",
    "60": r"a-C, $f_{sp^3}^0 = 0.56$",
}


def aggregate(rows: list[dict], key: str) -> dict[str, dict[float, tuple[float, float, int]]]:
    """Agrupa por sp3 y E; devuelve {sp3: {E: (mean, sd, n)}}."""
    bag = defaultdict(lambda: defaultdict(list))
    for r in rows:
        try:
            E = float(r["E_keV"])
            v = float(r[key])
        except (ValueError, KeyError):
            continue
        bag[r["sample_sp3"]][E].append(v)
    out: dict[str, dict[float, tuple[float, float, int]]] = {}
    for sp3, by_E in bag.items():
        out[sp3] = {}
        for E, vals in by_E.items():
            a = np.asarray(vals)
            out[sp3][E] = (float(a.mean()), float(a.std(ddof=0)), len(vals))
    return out


def plot_panel(ax, agg, ylabel, ylim=None, hline_y=None):
    for sp3 in sorted(agg.keys(), key=lambda x: int(x)):
        Es = sorted(agg[sp3].keys())
        means = [agg[sp3][E][0] for E in Es]
        sds = [agg[sp3][E][1] for E in Es]
        ns = [agg[sp3][E][2] for E in Es]
        # barras de error solo donde hay >1 réplica
        yerr = [sd if n > 1 else 0 for sd, n in zip(sds, ns)]
        ax.errorbar(
            Es, means, yerr=yerr,
            color=SAMPLE_COLORS[sp3], marker=SAMPLE_MARKERS[sp3],
            label=SAMPLE_LABELS[sp3],
            markerfacecolor="white", markeredgewidth=1.2,
            capsize=2.5, elinewidth=0.8,
        )
    ax.set_xlabel(r"$E_{\mathrm{PKA}}$ (keV)")
    ax.set_ylabel(ylabel)
    if ylim:
        ax.set_ylim(*ylim)
    if hline_y is not None:
        ax.axhline(hline_y, color="gray", linestyle=":", linewidth=0.6, zorder=0)
    ax.grid(True, axis="y", alpha=0.3, linestyle=":", linewidth=0.5)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--delta", default="delta_sp3.csv")
    ap.add_argument("--range", dest="range_csv", default="pka_range.csv")
    ap.add_argument("--out", default="output/figures/delta_sp3_and_range.pdf")
    ap.add_argument("--include-edge", action="store_true",
                    help="Incluir corridas con cascada que toca el borde")
    ap.add_argument("--include-script-nuevo", action="store_true",
                    help="Incluir corridas _21_05 (script LAMMPS distinto, E_kin del "
                         "PKA real ≈ 0.5×E_nominal en vez de ≈0.19×E_nominal). "
                         "Por defecto se excluyen para mantener convención uniforme.")
    args = ap.parse_args()

    delta_rows = list(csv.DictReader(open(args.delta)))
    range_rows = list(csv.DictReader(open(args.range_csv)))

    # excluir las corridas del 21_05 (script LAMMPS nuevo, calibración distinta)
    if not args.include_script_nuevo:
        delta_rows = [r for r in delta_rows if not r["dir_name"].endswith("_21_05")]
        range_rows = [r for r in range_rows if not r["dir_name"].endswith("_21_05")]

    # filtrar a corridas limpias usando pka_range.csv
    clean_dirs = {r["dir_name"] for r in range_rows
                  if r["cascada_borde"] == "False"} if not args.include_edge else None
    if clean_dirs is not None:
        delta_rows = [r for r in delta_rows if r["dir_name"] in clean_dirs]
        range_rows = [r for r in range_rows if r["dir_name"] in clean_dirs]

    print(f"Filas Δsp³: {len(delta_rows)}, rangos: {len(range_rows)}")
    if not delta_rows or not range_rows:
        raise SystemExit("Sin datos para graficar")

    agg_delta = aggregate(delta_rows, "delta_sp3")
    agg_range = aggregate(range_rows, "range_minimg")

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(7.2, 3.4),
                                    constrained_layout=False)
    fig.subplots_adjust(top=0.82, bottom=0.16, left=0.09, right=0.98, wspace=0.30)

    plot_panel(axA, agg_delta,
               r"$\Delta f_{sp^3}$ (post $-$ pre)",
               hline_y=0.0)
    plot_panel(axB, agg_range,
               r"Rango del PKA, $|\Delta r_{\mathrm{PKA}}|$ (Å)")

    axA.text(-0.18, 1.04, "a", transform=axA.transAxes,
             fontsize=13, fontweight="bold")
    axB.text(-0.18, 1.04, "b", transform=axB.transAxes,
             fontsize=13, fontweight="bold")

    # legend fuera, arriba de los paneles, una sola fila
    handles, labels = axA.get_legend_handles_labels()
    fig.legend(handles, labels,
               loc="upper center", bbox_to_anchor=(0.5, 0.99),
               ncol=3, frameon=False, handletextpad=0.5,
               columnspacing=1.5)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, format="pdf", dpi=300, bbox_inches="tight")
    # también PNG para preview rápido
    fig.savefig(out.with_suffix(".png"), format="png", dpi=200, bbox_inches="tight")
    print(f"Escritos {out} y {out.with_suffix('.png')}")


if __name__ == "__main__":
    main()
