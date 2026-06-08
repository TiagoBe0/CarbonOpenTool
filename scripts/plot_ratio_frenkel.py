#!/usr/bin/env python3
"""
Ratio de supervivencia de pares de Frenkel vs energía del PKA.

    Ratio = N_FP_final / N_FP_max

Cada punto es un run. Cuando hay ≥ 2 runs en el mismo grupo (E_real, sp3)
se muestra media ± SE; si n=1 se muestra sin barra de error.

Entrada : frenkel_pairs.csv  (generado por compute_frenkel_pairs.py)
Salida  : output/figures/ratio_frenkel.pdf  (y .png)

Uso:
    python scripts/plot_ratio_frenkel.py
    python scripts/plot_ratio_frenkel.py --input frenkel_pairs.csv --show
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

SAMPLE_COLORS  = {"20": "#1f77b4", "40": "#d62728", "60": "#2ca02c"}
SAMPLE_MARKERS = {"20": "o",       "40": "s",        "60": "^"}
SAMPLE_LABELS  = {
    "20": r"a-C  $f_{sp^3}^0 \approx 0.18$",
    "40": r"a-C  $f_{sp^3}^0 \approx 0.39$",
    "60": r"a-C  $f_{sp^3}^0 \approx 0.56$",
}

plt.rcParams.update({
    "font.family":        "serif",
    "font.serif":         ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset":   "stix",
    "axes.labelsize":     12,
    "axes.titlesize":     11,
    "xtick.labelsize":    11,
    "ytick.labelsize":    11,
    "legend.fontsize":    9.5,
    "axes.linewidth":     0.8,
    "xtick.major.width":  0.8,
    "ytick.major.width":  0.8,
    "xtick.major.size":   4,
    "ytick.major.size":   4,
    "xtick.direction":    "in",
    "ytick.direction":    "in",
    "xtick.top":          True,
    "ytick.right":        True,
    "lines.linewidth":    1.2,
    "lines.markersize":   7,
})


def load_rows(csv_path: str) -> list[dict]:
    rows = []
    with open(csv_path) as f:
        for r in csv.DictReader(f):
            if r.get("error"):
                continue
            try:
                nfp_max = int(r["n_frenkel_max"])
                if nfp_max == 0:
                    continue
                rows.append({
                    "dir_name":    r["dir_name"],
                    "sp3":         r["sample_sp3"],
                    "E_real":      float(r["E_real_keV"]),
                    "E_keV":       float(r["E_keV"]),
                    "nfp_max":     nfp_max,
                    "nfp_final":   int(r["n_frenkel_final"]),
                    "ratio":       int(r["n_frenkel_final"]) / nfp_max,
                    "final_state": r.get("final_state", ""),
                })
            except (ValueError, KeyError):
                continue
    return rows


def aggregate(rows: list[dict], y_key: str) -> list[dict]:
    """Agrupa por (sp3, E_real redondeado a 2 dp), devuelve media ± SE."""
    bucket: dict[tuple, list] = defaultdict(list)
    for r in rows:
        bucket[(r["sp3"], round(r["E_real"], 2))].append(r[y_key])
    out = []
    for (sp3, E), vals in bucket.items():
        a = np.array(vals, dtype=float)
        out.append({
            "sp3":  sp3,
            "E":    E,
            "mean": float(a.mean()),
            "se":   float(a.std(ddof=0) / np.sqrt(len(a))),
            "n":    len(a),
        })
    return sorted(out, key=lambda x: (x["sp3"], x["E"]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="frenkel_pairs.csv")
    ap.add_argument("--out",   default="output/figures/ratio_frenkel.pdf")
    ap.add_argument("--show",  action="store_true")
    args = ap.parse_args()

    rows = load_rows(args.input)
    print(f"Runs cargados: {len(rows)}")
    if not rows:
        print("Sin datos — ¿ya corriste compute_frenkel_pairs.py?")
        return

    for r in rows:
        print(f"  {r['dir_name']:40s}  sp3={r['sp3']:2s}  "
              f"E_real={r['E_real']:.3f} keV  "
              f"ratio={r['ratio']:.4f}  "
              f"({r['nfp_final']}/{r['nfp_max']})")

    fig, ax = plt.subplots(figsize=(6.0, 4.5))
    fig.subplots_adjust(right=0.70)

    for sp3 in ["20", "40", "60"]:
        agg = [g for g in aggregate(rows, "ratio") if g["sp3"] == sp3]
        if not agg:
            continue
        xs    = [g["E"]    for g in agg]
        means = [g["mean"] for g in agg]
        errs  = [g["se"] if g["n"] > 1 else 0.0 for g in agg]
        ax.errorbar(
            xs, means, yerr=errs,
            color=SAMPLE_COLORS[sp3],
            marker=SAMPLE_MARKERS[sp3],
            linestyle="none",
            markersize=6,
            capsize=3, elinewidth=0.9, capthick=0.9,
            markerfacecolor="white", markeredgewidth=1.3,
            zorder=3,
            label=SAMPLE_LABELS[sp3],
        )

    ax.set_xlabel(r"$E_{\mathrm{PKA}}^{\mathrm{real}}$ (keV)", labelpad=4)
    ax.set_ylabel(
        r"$\mathrm{Ratio} = N_{\mathrm{FP}}^{\mathrm{final}} / N_{\mathrm{FP}}^{\mathrm{max}}$",
        labelpad=4,
    )
    ax.set_title("Fracción de pares de Frenkel que sobreviven", fontsize=10)
    ax.grid(True, axis="y", alpha=0.25, linestyle=":", linewidth=0.5)
    ax.set_xlim(left=0)
    ax.set_ylim(0, 1.05)

    handles, labels = ax.get_legend_handles_labels()
    ax.legend(
        handles, labels,
        fontsize=9, frameon=False,
        loc="upper left", bbox_to_anchor=(1.02, 1),
        borderaxespad=0, handletextpad=0.4,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    for ext, dpi in [("pdf", 300), ("png", 200)]:
        fig.savefig(out_path.with_suffix(f".{ext}"), format=ext,
                    dpi=dpi, bbox_inches="tight")
    print(f"\nGuardado: {out_path.with_suffix('.pdf')} y .png")

    if args.show:
        plt.show()

    plt.close(fig)


if __name__ == "__main__":
    main()
