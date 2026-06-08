#!/usr/bin/env python3
"""Build report-ready plots from output/NuevasCorridas CSV files."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ac_analyzer.visualization.plots import PublicationStyle, save_figure


SAMPLES = ("sp3_20", "sp3_40", "sp3_60")
COLORS = {"sp3_20": "#222222", "sp3_40": "#2878B5", "sp3_60": "#C84C4C"}
LABELS = {"sp3_20": "20% sp3", "sp3_40": "40% sp3", "sp3_60": "60% sp3"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=ROOT / "output" / "NuevasCorridas",
        help="Directory with the CSV results from analyze_nuevas_corridas.py.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "output" / "NuevasCorridas" / "graficas",
        help="Directory for the generated plots.",
    )
    parser.add_argument("--formats", nargs="+", default=["png", "pdf"])
    return parser.parse_args()


def step_from_static_csv(path: Path) -> int:
    match = re.search(r"step(\d+)_", path.name)
    return int(match.group(1)) if match else -1


def last_static_file(base: Path, sample: str, suffix: str) -> Path:
    files = sorted(
        (base / sample / "static").glob(f"*_{suffix}.csv"),
        key=step_from_static_csv,
    )
    if not files:
        raise FileNotFoundError(f"No {suffix} CSV files for {sample}")
    return files[-1]


def fig_ax(width: float = 5.6, height: float = 3.6):
    return plt.subplots(figsize=(width, height), constrained_layout=True)


def save(fig, path: Path, formats: list[str]) -> None:
    save_figure(fig, path, formats=formats)
    plt.close(fig)


def plot_final_rdf(base: Path, out: Path, formats: list[str]) -> None:
    fig, ax = fig_ax()
    for sample in SAMPLES:
        df = pd.read_csv(last_static_file(base, sample, "rdf"))
        ax.plot(df["r_A"], df["g_r"], color=COLORS[sample], lw=1.6, label=LABELS[sample])
    ax.axhline(1.0, color="#9A9A9A", lw=0.8, ls="--")
    ax.axvline(2.064, color="#777777", lw=0.9, ls=":", label="cutoff 2.064 A")
    ax.set_xlabel("r (A)")
    ax.set_ylabel("g(r)")
    ax.set_xlim(0.5, 6.0)
    ax.set_ylim(bottom=0)
    ax.set_title("Final-frame RDF comparison")
    ax.legend(fontsize=8)
    save(fig, out / "comparacion_rdf_final", formats)


def plot_final_adf(base: Path, out: Path, formats: list[str]) -> None:
    fig, ax = fig_ax()
    for sample in SAMPLES:
        df = pd.read_csv(last_static_file(base, sample, "adf"))
        ax.plot(df["theta_deg"], df["adf"], color=COLORS[sample], lw=1.6, label=LABELS[sample])
    for angle, label in ((109.47, "sp3"), (120.0, "sp2"), (180.0, "sp")):
        ax.axvline(angle, color="#777777", lw=0.8, ls=":")
        ax.text(angle, ax.get_ylim()[1] * 0.90, label, rotation=90, va="top", fontsize=8)
    ax.set_xlabel("theta (deg)")
    ax.set_ylabel("probability density")
    ax.set_xlim(40, 180)
    ax.set_title("Final-frame ADF comparison")
    ax.legend(fontsize=8)
    save(fig, out / "comparacion_adf_final", formats)


def plot_final_sk(base: Path, out: Path, formats: list[str]) -> None:
    fig, ax = fig_ax()
    for sample in SAMPLES:
        df = pd.read_csv(last_static_file(base, sample, "sk"))
        ax.plot(df["k_invA"], df["S_k"], color=COLORS[sample], lw=1.5, label=LABELS[sample])
    ax.set_xlabel("k (1/A)")
    ax.set_ylabel("S(k)")
    ax.set_xlim(0.2, 20.0)
    ax.set_title("Final-frame static structure factor")
    ax.legend(fontsize=8)
    save(fig, out / "comparacion_sk_final", formats)


def plot_sp3_evolution(summary: pd.DataFrame, out: Path, formats: list[str]) -> None:
    fig, ax = fig_ax()
    for sample in SAMPLES:
        sub = summary[summary["sample"] == sample].sort_values("time_ps")
        ax.plot(
            sub["time_ps"],
            sub["sp3_percent"],
            marker="o",
            lw=1.4,
            color=COLORS[sample],
            label=LABELS[sample],
        )
    ax.set_xlabel("time (ps)")
    ax.set_ylabel("sp3 atoms (%)")
    ax.set_title("sp3 fraction evolution")
    ax.legend(fontsize=8)
    save(fig, out / "evolucion_sp3", formats)


def plot_hybridization_lines(summary: pd.DataFrame, out: Path, formats: list[str]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.2), constrained_layout=True, sharey=True)
    columns = [("sp_percent", "sp"), ("sp2_percent", "sp2"), ("sp3_percent", "sp3")]
    for ax, (col, title) in zip(axes, columns):
        for sample in SAMPLES:
            sub = summary[summary["sample"] == sample].sort_values("time_ps")
            ax.plot(sub["time_ps"], sub[col], marker="o", lw=1.2, color=COLORS[sample], label=LABELS[sample])
        ax.set_xlabel("time (ps)")
        ax.set_title(title)
    axes[0].set_ylabel("atoms (%)")
    axes[-1].legend(fontsize=8)
    save(fig, out / "evolucion_hibridizacion_paneles", formats)


def plot_energy_evolution(summary: pd.DataFrame, out: Path, formats: list[str]) -> None:
    fig, ax = fig_ax()
    for sample in SAMPLES:
        sub = summary[summary["sample"] == sample].sort_values("time_ps")
        ax.plot(sub["time_ps"], sub["mean_pe_eV"], marker="o", lw=1.4, color=COLORS[sample], label=LABELS[sample])
    ax.set_xlabel("time (ps)")
    ax.set_ylabel("mean PE/atom (eV)")
    ax.set_title("Potential energy evolution")
    ax.legend(fontsize=8)
    save(fig, out / "evolucion_energia_potencial", formats)

    fig, ax = fig_ax()
    for sample in SAMPLES:
        sub = summary[summary["sample"] == sample].sort_values("time_ps")
        ax.plot(sub["time_ps"], sub["max_ke_atom_eV"], marker="o", lw=1.4, color=COLORS[sample], label=LABELS[sample])
    ax.set_xlabel("time (ps)")
    ax.set_ylabel("max atom KE (eV)")
    ax.set_title("Maximum per-atom kinetic energy")
    ax.legend(fontsize=8)
    save(fig, out / "evolucion_ke_maxima", formats)


def plot_displacement_comparison(disp: pd.DataFrame, out: Path, formats: list[str]) -> None:
    fig, ax = fig_ax()
    for sample in SAMPLES:
        sub = disp[disp["sample"] == sample].sort_values("time_ps")
        ax.plot(
            sub["time_ps"],
            sub["n_displaced_cumulative"],
            marker="o",
            lw=1.4,
            color=COLORS[sample],
            label=LABELS[sample],
        )
    ax.set_xlabel("time (ps)")
    ax.set_ylabel("displaced atoms vs t0")
    ax.set_title("Cumulative displaced atoms")
    ax.legend(fontsize=8)
    save(fig, out / "comparacion_desplazados_acumulados", formats)

    fig, ax = fig_ax()
    for sample in SAMPLES:
        sub = disp[disp["sample"] == sample].sort_values("time_ps")
        ax.plot(
            sub["time_ps"],
            sub["n_displaced_incremental"],
            marker="s",
            lw=1.4,
            color=COLORS[sample],
            label=LABELS[sample],
        )
    ax.set_xlabel("time (ps)")
    ax.set_ylabel("displaced atoms vs previous")
    ax.set_title("Incremental displaced atoms")
    ax.legend(fontsize=8)
    save(fig, out / "comparacion_desplazados_incrementales", formats)


def plot_final_dashboard(final_df: pd.DataFrame, disp: pd.DataFrame, out: Path, formats: list[str]) -> None:
    final_df = final_df.set_index("sample").loc[list(SAMPLES)].reset_index()
    last_disp = disp.sort_values(["sample", "step"]).groupby("sample", sort=False).tail(1)
    last_disp = last_disp.set_index("sample").loc[list(SAMPLES)].reset_index()

    fig, axes = plt.subplots(2, 2, figsize=(8.8, 6.4), constrained_layout=True)
    x = np.arange(len(SAMPLES))
    labels = [LABELS[s] for s in SAMPLES]

    axes[0, 0].bar(x, final_df["sp3_percent"], color=[COLORS[s] for s in SAMPLES])
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels(labels)
    axes[0, 0].set_ylabel("sp3 atoms (%)")
    axes[0, 0].set_title("Final sp3 fraction")

    axes[0, 1].bar(x, final_df["mean_coord"], color=[COLORS[s] for s in SAMPLES])
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels(labels)
    axes[0, 1].set_ylabel("mean coordination")
    axes[0, 1].set_title("Final mean coordination")

    axes[1, 0].bar(x, last_disp["n_displaced_cumulative"], color=[COLORS[s] for s in SAMPLES])
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels(labels)
    axes[1, 0].set_ylabel("atoms")
    axes[1, 0].set_title("Final cumulative displacement count")

    axes[1, 1].bar(x, final_df["mean_pe_eV"], color=[COLORS[s] for s in SAMPLES])
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels(labels)
    axes[1, 1].set_ylabel("eV/atom")
    axes[1, 1].set_title("Final mean potential energy")

    save(fig, out / "resumen_final_dashboard", formats)


def write_gallery(out: Path) -> None:
    pngs = sorted(out.glob("*.png"))
    cards = []
    for png in pngs:
        title = png.stem.replace("_", " ")
        cards.append(
            f'<figure><a href="{png.name}"><img src="{png.name}" alt="{title}"></a>'
            f"<figcaption>{title}</figcaption></figure>"
        )
    html = """<!doctype html>
<html lang="es">
<head>
  <meta charset="utf-8">
  <title>Graficas NuevasCorridas</title>
  <style>
    body { font-family: system-ui, sans-serif; margin: 24px; color: #202124; }
    h1 { font-size: 24px; margin-bottom: 6px; }
    p { color: #5f6368; margin-top: 0; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 18px; }
    figure { margin: 0; border: 1px solid #ddd; border-radius: 8px; padding: 10px; background: #fff; }
    img { width: 100%; height: auto; display: block; }
    figcaption { margin-top: 8px; font-size: 14px; color: #3c4043; }
  </style>
</head>
<body>
  <h1>Graficas NuevasCorridas</h1>
  <p>Comparativas generadas desde los CSV del analisis estructural.</p>
  <div class="grid">
    """ + "\n    ".join(cards) + """
  </div>
</body>
</html>
"""
    (out / "index.html").write_text(html, encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    PublicationStyle.setup()

    summary = pd.read_csv(args.input / "global_frame_summary.csv")
    disp = pd.read_csv(args.input / "global_displacement_summary.csv")
    final_df = pd.read_csv(args.input / "final_frame_comparison.csv")

    plot_final_rdf(args.input, args.output, args.formats)
    plot_final_adf(args.input, args.output, args.formats)
    plot_final_sk(args.input, args.output, args.formats)
    plot_sp3_evolution(summary, args.output, args.formats)
    plot_hybridization_lines(summary, args.output, args.formats)
    plot_energy_evolution(summary, args.output, args.formats)
    plot_displacement_comparison(disp, args.output, args.formats)
    plot_final_dashboard(final_df, disp, args.output, args.formats)
    write_gallery(args.output)
    print(f"Graficas guardadas en: {args.output}")


if __name__ == "__main__":
    main()
