#!/usr/bin/env python3
"""Aggregate detailed displacement outputs for NuevasCorridas."""

from __future__ import annotations

import argparse
import ast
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
        default=ROOT / "output" / "NuevasCorridas" / "desplazamientos_detallados",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "output" / "NuevasCorridas" / "desplazamientos_detallados" / "graficas_globales",
    )
    parser.add_argument("--formats", nargs="+", default=["png", "pdf"])
    return parser.parse_args()


def _new_fig(width: float = 5.8, height: float = 3.7):
    return plt.subplots(figsize=(width, height), constrained_layout=True)


def save(fig, out: Path, formats: list[str]) -> None:
    save_figure(fig, out, formats=formats)
    plt.close(fig)


def step_from_name(path: Path) -> int:
    match = re.search(r"step(\d+)", path.name)
    return int(match.group(1)) if match else -1


def parse_pka_info(path: Path) -> dict:
    text = path.read_text()
    atom_match = re.search(r"PKA atom_id\s*:\s*(\d+)", text)
    pos_match = re.search(r"PKA initial pos\s*:\s*(\[[^\n]+\])", text)
    box_match = re.search(r"Box lengths.*:\s*(\[[^\n]+\])", text)
    return {
        "pka_atom_id": int(atom_match.group(1)) if atom_match else -1,
        "pka_origin": np.array(ast.literal_eval(pos_match.group(1)), dtype=float) if pos_match else np.zeros(3),
        "box_lengths": np.array(ast.literal_eval(box_match.group(1)), dtype=float) if box_match else np.ones(3),
    }


def load_global_tables(base: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    summaries = []
    consecutive = []
    for sample in SAMPLES:
        sample_dir = base / sample
        summary = pd.read_csv(sample_dir / "summary.csv")
        summary.insert(0, "sample", sample)
        summaries.append(summary)

        con = pd.read_csv(sample_dir / "summary_consecutive.csv")
        con.insert(0, "sample", sample)
        consecutive.append(con)
    return pd.concat(summaries, ignore_index=True), pd.concat(consecutive, ignore_index=True)


def build_spatial_metrics(base: Path) -> pd.DataFrame:
    rows = []
    for sample in SAMPLES:
        sample_dir = base / sample
        pka = parse_pka_info(sample_dir / "pka_info.txt")
        for csv in sorted(sample_dir.glob("displaced_atoms_step*.csv"), key=step_from_name):
            step = step_from_name(csv)
            df = pd.read_csv(csv)
            if df.empty:
                rows.append(
                    {
                        "sample": sample,
                        "step": step,
                        "time_ps": step * 1e-3,
                        "n_displaced": 0,
                        "pka_atom_id": pka["pka_atom_id"],
                    }
                )
                continue

            origin = pka["pka_origin"]
            box = pka["box_lengths"]
            ref_pos = df[["x0", "y0", "z0"]].to_numpy(float)
            delta = ref_pos - origin
            delta -= box * np.round(delta / box)
            radial = np.linalg.norm(delta, axis=1)
            dr = df["dr_mag"].to_numpy(float)
            pka_rows = df[df["atom_id"] == pka["pka_atom_id"]]
            pka_dr = float(pka_rows["dr_mag"].iloc[0]) if not pka_rows.empty else np.nan

            rows.append(
                {
                    "sample": sample,
                    "step": step,
                    "time_ps": step * 1e-3,
                    "n_displaced": int(len(df)),
                    "pka_atom_id": pka["pka_atom_id"],
                    "pka_displacement_A": pka_dr,
                    "dr_mean_A": float(np.mean(dr)),
                    "dr_median_A": float(np.median(dr)),
                    "dr_p90_A": float(np.percentile(dr, 90)),
                    "dr_p95_A": float(np.percentile(dr, 95)),
                    "dr_max_A": float(np.max(dr)),
                    "radial_mean_A": float(np.mean(radial)),
                    "radial_median_A": float(np.median(radial)),
                    "radial_p90_A": float(np.percentile(radial, 90)),
                    "radial_p95_A": float(np.percentile(radial, 95)),
                    "radial_max_A": float(np.max(radial)),
                }
            )
    return pd.DataFrame(rows)


def plot_counts(summary: pd.DataFrame, consecutive: pd.DataFrame, out: Path, formats: list[str]) -> None:
    fig, ax = _new_fig()
    for sample in SAMPLES:
        sub = summary[summary["sample"] == sample].sort_values("time_ps")
        ax.plot(sub["time_ps"], sub["n_displaced"], marker="o", lw=1.5, color=COLORS[sample], label=LABELS[sample])
    ax.set_xlabel("time (ps)")
    ax.set_ylabel("displaced atoms vs t0")
    ax.set_title("Cumulative cascade size")
    ax.legend(fontsize=8)
    save(fig, out / "conteo_desplazados_acumulado", formats)

    fig, ax = _new_fig()
    for sample in SAMPLES:
        sub = consecutive[consecutive["sample"] == sample].sort_values("time_to_ps")
        ax.plot(sub["time_to_ps"], sub["n_displaced_inc"], marker="s", lw=1.5, color=COLORS[sample], label=LABELS[sample])
    ax.set_xlabel("time (ps)")
    ax.set_ylabel("displaced atoms vs previous frame")
    ax.set_title("Incremental cascade activity")
    ax.legend(fontsize=8)
    save(fig, out / "conteo_desplazados_incremental", formats)


def plot_thresholds(summary: pd.DataFrame, consecutive: pd.DataFrame, out: Path, formats: list[str]) -> None:
    fig, ax = _new_fig()
    for sample in SAMPLES:
        sub = summary[summary["sample"] == sample].sort_values("time_ps")
        ax.plot(sub["time_ps"], sub["threshold_A"], marker="o", lw=1.4, color=COLORS[sample], label=LABELS[sample])
    ax.set_xlabel("time (ps)")
    ax.set_ylabel("threshold (A)")
    ax.set_title("Automatic cumulative displacement threshold")
    ax.legend(fontsize=8)
    save(fig, out / "umbral_acumulado", formats)

    fig, ax = _new_fig()
    for sample in SAMPLES:
        sub = consecutive[consecutive["sample"] == sample].sort_values("time_to_ps")
        ax.plot(sub["time_to_ps"], sub["threshold_A"], marker="s", lw=1.4, color=COLORS[sample], label=LABELS[sample])
    ax.set_xlabel("time (ps)")
    ax.set_ylabel("threshold (A)")
    ax.set_title("Automatic frame-to-frame threshold")
    ax.legend(fontsize=8)
    save(fig, out / "umbral_incremental", formats)


def plot_magnitudes(summary: pd.DataFrame, spatial: pd.DataFrame, out: Path, formats: list[str]) -> None:
    fig, ax = _new_fig()
    for sample in SAMPLES:
        sub = summary[summary["sample"] == sample].sort_values("time_ps")
        ax.plot(sub["time_ps"], sub["max_dr_A"], marker="o", lw=1.4, color=COLORS[sample], label=LABELS[sample])
    ax.set_xlabel("time (ps)")
    ax.set_ylabel("max |dr| (A)")
    ax.set_title("Maximum cumulative displacement")
    ax.legend(fontsize=8)
    save(fig, out / "desplazamiento_maximo", formats)

    fig, ax = _new_fig()
    for sample in SAMPLES:
        sub = spatial[spatial["sample"] == sample].sort_values("time_ps")
        ax.plot(sub["time_ps"], sub["dr_mean_A"], marker="o", lw=1.4, color=COLORS[sample], label=f"{LABELS[sample]} mean")
        ax.plot(sub["time_ps"], sub["dr_p95_A"], marker="^", lw=1.0, ls="--", color=COLORS[sample], alpha=0.8)
    ax.set_xlabel("time (ps)")
    ax.set_ylabel("|dr| among displaced atoms (A)")
    ax.set_title("Mean and p95 displacement among displaced atoms")
    ax.legend(fontsize=7)
    save(fig, out / "desplazamiento_media_p95", formats)


def plot_radial_extent(spatial: pd.DataFrame, out: Path, formats: list[str]) -> None:
    fig, ax = _new_fig()
    for sample in SAMPLES:
        sub = spatial[spatial["sample"] == sample].sort_values("time_ps")
        ax.plot(sub["time_ps"], sub["radial_p95_A"], marker="o", lw=1.4, color=COLORS[sample], label=f"{LABELS[sample]} p95")
        ax.plot(sub["time_ps"], sub["radial_max_A"], marker="^", lw=1.0, ls="--", color=COLORS[sample], alpha=0.8)
    ax.set_xlabel("time (ps)")
    ax.set_ylabel("distance from PKA origin (A)")
    ax.set_title("Cascade radial extent")
    ax.legend(fontsize=7)
    save(fig, out / "radio_cascada_p95_max", formats)


def plot_final_bars(summary: pd.DataFrame, spatial: pd.DataFrame, out: Path, formats: list[str]) -> None:
    final = summary.sort_values(["sample", "step"]).groupby("sample", sort=False).tail(1).set_index("sample").loc[list(SAMPLES)]
    final_spatial = spatial.sort_values(["sample", "step"]).groupby("sample", sort=False).tail(1).set_index("sample").loc[list(SAMPLES)]
    x = np.arange(len(SAMPLES))
    labels = [LABELS[s] for s in SAMPLES]

    fig, axes = plt.subplots(2, 2, figsize=(8.9, 6.3), constrained_layout=True)
    axes[0, 0].bar(x, final["n_displaced"], color=[COLORS[s] for s in SAMPLES])
    axes[0, 0].set_xticks(x, labels)
    axes[0, 0].set_ylabel("atoms")
    axes[0, 0].set_title("Final displaced atoms")

    axes[0, 1].bar(x, final["max_dr_A"], color=[COLORS[s] for s in SAMPLES])
    axes[0, 1].set_xticks(x, labels)
    axes[0, 1].set_ylabel("A")
    axes[0, 1].set_title("Final max |dr|")

    axes[1, 0].bar(x, final_spatial["radial_p95_A"], color=[COLORS[s] for s in SAMPLES])
    axes[1, 0].set_xticks(x, labels)
    axes[1, 0].set_ylabel("A")
    axes[1, 0].set_title("Final radial p95")

    axes[1, 1].bar(x, final["mean_dr_displaced_A"], color=[COLORS[s] for s in SAMPLES])
    axes[1, 1].set_xticks(x, labels)
    axes[1, 1].set_ylabel("A")
    axes[1, 1].set_title("Final mean |dr|")

    save(fig, out / "dashboard_desplazamientos_final", formats)


def plot_final_distributions(base: Path, out: Path, formats: list[str]) -> None:
    fig, ax = _new_fig()
    for sample in SAMPLES:
        files = sorted((base / sample).glob("displaced_atoms_step*.csv"), key=step_from_name)
        df = pd.read_csv(files[-1])
        bins = np.linspace(0, max(1.0, df["dr_mag"].quantile(0.98)), 45)
        ax.hist(df["dr_mag"], bins=bins, histtype="step", lw=1.6, color=COLORS[sample], label=LABELS[sample])
    ax.set_xlabel("|dr| (A)")
    ax.set_ylabel("displaced atoms")
    ax.set_title("Final displaced-atom |dr| distribution")
    ax.legend(fontsize=8)
    save(fig, out / "histograma_dr_final", formats)


def write_report(summary: pd.DataFrame, consecutive: pd.DataFrame, spatial: pd.DataFrame, out: Path) -> None:
    final = summary.sort_values(["sample", "step"]).groupby("sample", sort=False).tail(1)
    final_spatial = spatial.sort_values(["sample", "step"]).groupby("sample", sort=False).tail(1)
    final_table = final.merge(
        final_spatial[["sample", "step", "radial_p95_A", "radial_max_A", "pka_displacement_A"]],
        on=["sample", "step"],
        how="left",
    )
    final_table = final_table[
        [
            "sample",
            "step",
            "time_ps",
            "n_displaced",
            "threshold_A",
            "max_dr_A",
            "mean_dr_displaced_A",
            "radial_p95_A",
            "radial_max_A",
            "pka_displacement_A",
        ]
    ]

    inc_peak = consecutive.loc[consecutive.groupby("sample")["n_displaced_inc"].idxmax()]
    inc_peak = inc_peak[["sample", "slug_from", "slug_to", "time_from_ps", "time_to_ps", "n_displaced_inc", "max_dr_inc_A"]]

    def table(df: pd.DataFrame) -> str:
        lines = ["| " + " | ".join(df.columns) + " |", "| " + " | ".join(["---"] * len(df.columns)) + " |"]
        for _, row in df.iterrows():
            vals = []
            for val in row:
                vals.append(f"{val:.4f}" if isinstance(val, float) else str(val))
            lines.append("| " + " | ".join(vals) + " |")
        return "\n".join(lines)

    text = [
        "# Analisis detallado de desplazamientos",
        "",
        "## Salida",
        "",
        "- Graficas globales: `graficas_globales/`",
        "- Graficas por muestra: `sp3_20/`, `sp3_40/`, `sp3_60/`",
        "- CSV agregado: `all_displacement_summary.csv`, `all_consecutive_summary.csv`, `spatial_metrics.csv`",
        "",
        "## Ultimo frame disponible por muestra",
        "",
        table(final_table),
        "",
        "## Mayor actividad incremental por muestra",
        "",
        table(inc_peak),
        "",
        "## Lectura rapida",
        "",
        "- `n_displaced` usa el umbral automatico tipo knee sobre log10(|dr|).",
        "- `radial_p95_A` mide el radio que contiene el 95% de los atomos desplazados respecto al origen del PKA.",
        "- La actividad incremental cercana a cero indica estabilizacion entre snapshots.",
        "",
    ]
    (out.parent / "displacement_report.md").write_text("\n".join(text), encoding="utf-8")


def write_gallery(base: Path, out: Path) -> None:
    pngs = list(sorted(out.glob("*.png")))
    for sample in SAMPLES:
        pngs.extend(sorted((base / sample).glob("*.png")))
    cards = []
    for png in pngs:
        rel = png.relative_to(out.parent)
        title = png.stem.replace("_", " ")
        cards.append(
            f'<figure><a href="{rel.as_posix()}"><img src="{rel.as_posix()}" alt="{title}"></a>'
            f"<figcaption>{title}</figcaption></figure>"
        )
    html = """<!doctype html>
<html lang="es">
<head>
  <meta charset="utf-8">
  <title>Desplazamientos NuevasCorridas</title>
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
  <h1>Desplazamientos NuevasCorridas</h1>
  <p>Galeria global y por muestra del analisis de desplazamientos.</p>
  <div class="grid">
    """ + "\n    ".join(cards) + """
  </div>
</body>
</html>
"""
    (out.parent / "index.html").write_text(html, encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    PublicationStyle.setup()

    summary, consecutive = load_global_tables(args.input)
    spatial = build_spatial_metrics(args.input)

    summary.to_csv(args.output.parent / "all_displacement_summary.csv", index=False, float_format="%.6f")
    consecutive.to_csv(args.output.parent / "all_consecutive_summary.csv", index=False, float_format="%.6f")
    spatial.to_csv(args.output.parent / "spatial_metrics.csv", index=False, float_format="%.6f")

    plot_counts(summary, consecutive, args.output, args.formats)
    plot_thresholds(summary, consecutive, args.output, args.formats)
    plot_magnitudes(summary, spatial, args.output, args.formats)
    plot_radial_extent(spatial, args.output, args.formats)
    plot_final_bars(summary, spatial, args.output, args.formats)
    plot_final_distributions(args.input, args.output, args.formats)
    write_report(summary, consecutive, spatial, args.output)
    write_gallery(args.input, args.output)
    print(f"Reporte de desplazamientos guardado en: {args.output.parent}")


if __name__ == "__main__":
    main()
