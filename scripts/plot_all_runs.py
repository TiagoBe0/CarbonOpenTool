#!/usr/bin/env python3
"""
Figura exploratoria: todos los runs canónicos con delta_sp3 disponible.

Panel (a): Δsp³ vs E_PKA real
Panel (b): N_displaced vs E_PKA real  (umbral fijo 1 Å, ver n_displaced_thr1A.csv)

Eje X: E_kin real del PKA [keV], calculada de pka_v_pre (independiente del
        bug de calibración — es la velocidad observada en el dump).

Uso:
    python scripts/plot_all_runs.py
    python scripts/plot_all_runs.py --out output/figures/all_runs.pdf
    python scripts/plot_all_runs.py --show
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# m_C = 12.011 u; 1 u*(Å/ps)² = 1.0364e-4 eV  →  E [keV] = 0.5*12.011*1.0364e-4*v² / 1000
_M_C_COEFF = 0.5 * 12.011 * 1.0364e-4 / 1000   # keV / (Å/ps)²

SAMPLE_COLORS  = {"20": "#1f77b4", "40": "#d62728", "60": "#2ca02c"}
SAMPLE_MARKERS = {"20": "o",       "40": "s",        "60": "^"}
SAMPLE_LABELS  = {
    "20": r"a-C  $f_{sp^3}^0 \approx 0.18$",
    "40": r"a-C  $f_{sp^3}^0 \approx 0.39$",
    "60": r"a-C  $f_{sp^3}^0 \approx 0.56$",
}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.labelsize": 12,
    "axes.titlesize": 11,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 9.5,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.major.size": 4,
    "ytick.major.size": 4,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "lines.linewidth": 1.2,
    "lines.markersize": 7,
})


def ekin_real(v_angps: float) -> float:
    return _M_C_COEFF * v_angps ** 2


def load_data(delta_csv: str, range_csv: str, ndisp_csv: str, pe_csv: str) -> list[dict]:
    delta = {r["dir_name"]: r for r in csv.DictReader(open(delta_csv))}
    ndisp = {r["dir_name"]: r for r in csv.DictReader(open(ndisp_csv))}
    pe    = {r["dir_name"]: r for r in csv.DictReader(open(pe_csv))}
    rows = []
    for r in csv.DictReader(open(range_csv)):
        d = r["dir_name"]
        if d not in delta:
            continue
        try:
            v      = float(r["pka_v_pre"])
            dsp3   = float(delta[d]["delta_sp3"])
            dsp2   = float(delta[d]["delta_sp2"])
            dsp1   = float(delta[d]["delta_sp1"])
            sp3post = float(delta[d]["sp3_post"])
            sp3    = delta[d]["sample_sp3"]
            nd     = int(ndisp[d]["n_displaced"]) if d in ndisp else None
            rng    = float(r["range_minimg"])
            dpe    = float(pe[d]["dpe_total_eV"])        if d in pe else None
            dpe_nd = float(pe[d]["dpe_per_disp_eV"])     if (d in pe and pe[d]["dpe_per_disp_eV"]) else None
        except (ValueError, KeyError):
            continue
        rows.append({
            "dir_name":   d,
            "sp3":        sp3,
            "E_real":     ekin_real(v),
            "delta_sp3":  dsp3,
            "delta_sp2":  dsp2,
            "delta_sp1":  dsp1,
            "sp3_post":   sp3post,
            "n_disp":     nd,
            "pka_range":  rng,
            "dpe_total":  dpe,
            "dpe_per_nd": dpe_nd,
        })
    return rows


def aggregate(rows, y_key):
    """Agrupa por (sp3, E_real) y devuelve media ± SE por grupo."""
    from collections import defaultdict
    bucket = defaultdict(list)
    for r in rows:
        if r[y_key] is None:
            continue
        bucket[(r["sp3"], round(r["E_real"], 2))].append(r[y_key])
    out = []
    for (sp3, E), vals in bucket.items():
        a = np.array(vals, dtype=float)
        out.append({
            "sp3": sp3,
            "E":   E,
            "mean": float(a.mean()),
            "se":   float(a.std(ddof=0) / np.sqrt(len(a))),
            "n":    len(a),
        })
    return out


def scatter_panel(ax, rows, y_key, ylabel, hline=None):
    for sp3 in ["20", "40", "60"]:
        agg = [g for g in aggregate(rows, y_key) if g["sp3"] == sp3]
        if not agg:
            continue
        xs    = [g["E"]    for g in agg]
        means = [g["mean"] for g in agg]
        # SE solo donde n > 1, cero donde n == 1
        errs  = [g["se"] if g["n"] > 1 else 0.0 for g in agg]
        ax.errorbar(
            xs, means, yerr=errs,
            color=SAMPLE_COLORS[sp3], marker=SAMPLE_MARKERS[sp3],
            linestyle="none", markersize=6,
            capsize=3, elinewidth=0.9, capthick=0.9,
            markerfacecolor="white", markeredgewidth=1.3,
            zorder=3, label=SAMPLE_LABELS[sp3],
        )
    if hline is not None:
        ax.axhline(hline, color="gray", linestyle=":", linewidth=0.7, zorder=0)
    ax.set_xlabel(r"$E_{\mathrm{PKA}}^{\mathrm{real}}$ (keV)", labelpad=4)
    ax.set_ylabel(ylabel, labelpad=4)
    ax.grid(True, axis="y", alpha=0.25, linestyle=":", linewidth=0.5)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--delta",  default="delta_sp3.csv")
    ap.add_argument("--range",  dest="range_csv", default="pka_range.csv")
    ap.add_argument("--ndisp",  default="n_displaced_thr1A.csv")
    ap.add_argument("--pe",     default="delta_pe.csv")
    ap.add_argument("--out",    default="output/figures/all_runs.pdf")
    ap.add_argument("--show",   action="store_true")
    args = ap.parse_args()

    rows = load_data(args.delta, args.range_csv, args.ndisp, args.pe)
    print(f"Runs cargados: {len(rows)}")

    PANELS = [
        ("delta_sp3",  r"$\Delta f_{sp^3}$ (post $-$ pre)",                        {"hline": 0}),
        ("n_disp",     r"$N_{\mathrm{displaced}}$  ($|\Delta r| > 1\,\mathrm{\AA}$)", {}),
        ("pka_range",  r"Rango del PKA  $|\Delta r_{\mathrm{PKA}}|$  (Å)",          {}),
        ("delta_sp2",  r"$\Delta f_{sp^2}$ (post $-$ pre)",                        {"hline": 0}),
        ("delta_sp1",  r"$\Delta f_{sp^1}$ (post $-$ pre)",                        {"hline": 0}),
        ("dpe_total",  r"$\Delta E_{\mathrm{pot}}$ total  (eV)",                        {"hline": 0}),
        ("dpe_per_nd", r"$\Delta E_{\mathrm{pot}}$ / $N_{\mathrm{disp}}$  (eV/átomo)", {"hline": 0}),
        ("sp3_post",   r"$f_{sp^3}$ post-cascada",                                     {}),
    ]

    out_dir = Path(args.out).parent
    out_dir.mkdir(parents=True, exist_ok=True)

    for key, ylabel, kwargs in PANELS:
        fig, ax = plt.subplots(figsize=(5.5, 4.0))
        fig.subplots_adjust(right=0.70)

        scatter_panel(ax, rows, key, ylabel, **kwargs)

        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles, labels, fontsize=9, frameon=False,
                  loc="upper left", bbox_to_anchor=(1.02, 1),
                  borderaxespad=0, handletextpad=0.4)

        stem = f"all_runs_{key}"
        for ext, dpi in [("pdf", 300), ("png", 200)]:
            fig.savefig(out_dir / f"{stem}.{ext}", format=ext,
                        dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        print(f"  {stem}.pdf/.png")

    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
