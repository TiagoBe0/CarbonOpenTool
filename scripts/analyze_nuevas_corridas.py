#!/usr/bin/env python3
"""Complete structural/cascade analysis for muestras/NuevasCorridas.

Outputs, per sample:
  - per-frame RDF, ADF and S(k) CSVs
  - frame summary CSV with coordination, energies and peak descriptors
  - cumulative and frame-to-frame displacement summaries
  - publication-style evolution/overlay figures

It also writes cross-sample comparison CSVs and figures.
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ac_analyzer.analysis.adf import adf_from_frame
from ac_analyzer.analysis.coordination import compute_coordination, hybridization_stats
from ac_analyzer.analysis.displacement import auto_threshold, displacements_pbc, read_positions
from ac_analyzer.analysis.rdf import rdf_from_frame, running_coordination
from ac_analyzer.analysis.structure_factor import calculate_structure_factor
from ac_analyzer.core.reader import parse_lammps_dump
from ac_analyzer.visualization.plots import PublicationStyle, save_figure


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("analyze_nuevas_corridas")

SAMPLES = ("sp3_20", "sp3_40", "sp3_60")
COLORS = {"sp3_20": "#000000", "sp3_40": "#3498DB", "sp3_60": "#E74C3C"}
LABELS = {"sp3_20": "20% sp3", "sp3_40": "40% sp3", "sp3_60": "60% sp3"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=ROOT / "muestras" / "NuevasCorridas",
        help="Directory containing sp3_20, sp3_40 and sp3_60 folders.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "output" / "NuevasCorridas",
        help="Output directory.",
    )
    parser.add_argument("--samples", nargs="+", default=list(SAMPLES))
    parser.add_argument("--r-max", type=float, default=6.0)
    parser.add_argument("--rdf-bins", type=int, default=200)
    parser.add_argument("--adf-bins", type=int, default=180)
    parser.add_argument("--cutoff", type=float, default=2.064)
    parser.add_argument("--dt-fs", type=float, default=1.0)
    parser.add_argument("--formats", nargs="+", default=["pdf", "png"])
    return parser.parse_args()


def step_from_name(path: Path) -> int:
    match = re.search(r"\.(\d+)$", path.name)
    return int(match.group(1)) if match else 0


def dump_prefix(sample: str) -> str:
    return f"dump.ballistic_ac.{sample}"


def sample_dumps(sample_dir: Path, sample: str) -> list[Path]:
    prefix = dump_prefix(sample)
    dumps = [p for p in sample_dir.glob(f"{prefix}.*") if p.is_file()]
    return sorted(dumps, key=step_from_name)


def frame_slug(path: Path) -> str:
    return f"step{step_from_name(path):05d}"


def peak_summary(x: np.ndarray, y: np.ndarray, x_min: float | None = None) -> tuple[float, float]:
    mask = np.ones_like(x, dtype=bool)
    if x_min is not None:
        mask &= x >= x_min
    idxs = np.where(mask)[0]
    if idxs.size == 0:
        idx = int(np.argmax(y))
    else:
        idx = int(idxs[np.argmax(y[idxs])])
    return float(x[idx]), float(y[idx])


def _new_fig(width: float = 5.6, height: float = 3.6):
    return plt.subplots(figsize=(width, height), constrained_layout=True)


def plot_sample_overlays(sample: str, frame_rows: pd.DataFrame, out: Path, formats: list[str]) -> None:
    static_dir = out / "static"
    rdf_files = sorted(static_dir.glob("*_rdf.csv"), key=lambda p: int(re.search(r"step(\d+)", p.name).group(1)))
    adf_files = sorted(static_dir.glob("*_adf.csv"), key=lambda p: int(re.search(r"step(\d+)", p.name).group(1)))
    sk_files = sorted(static_dir.glob("*_sk.csv"), key=lambda p: int(re.search(r"step(\d+)", p.name).group(1)))

    cmap = plt.get_cmap("viridis")

    fig, ax = _new_fig()
    for i, csv in enumerate(rdf_files):
        df = pd.read_csv(csv)
        color = cmap(0.12 + 0.76 * i / max(len(rdf_files) - 1, 1))
        step = int(re.search(r"step(\d+)", csv.name).group(1))
        ax.plot(df["r_A"], df["g_r"], lw=1.1, color=color, label=f"{step} fs")
    ax.axhline(1.0, color="#AAAAAA", lw=0.8, ls="--")
    ax.axvline(2.064, color="#777777", lw=0.8, ls=":")
    ax.set_xlabel("r (A)")
    ax.set_ylabel("g(r)")
    ax.set_title(f"RDF evolution - {LABELS.get(sample, sample)}")
    ax.legend(fontsize=7, ncol=2)
    save_figure(fig, out / "rdf_evolution", formats=formats)
    plt.close(fig)

    fig, ax = _new_fig()
    for i, csv in enumerate(adf_files):
        df = pd.read_csv(csv)
        color = cmap(0.12 + 0.76 * i / max(len(adf_files) - 1, 1))
        step = int(re.search(r"step(\d+)", csv.name).group(1))
        ax.plot(df["theta_deg"], df["adf"], lw=1.1, color=color, label=f"{step} fs")
    for angle, label in ((109.47, "sp3"), (120.0, "sp2"), (180.0, "sp")):
        ax.axvline(angle, color="#777777", lw=0.75, ls=":")
        ax.text(angle, ax.get_ylim()[1] * 0.92, label, rotation=90, va="top", fontsize=7)
    ax.set_xlabel("theta (deg)")
    ax.set_ylabel("probability density")
    ax.set_title(f"ADF evolution - {LABELS.get(sample, sample)}")
    ax.legend(fontsize=7, ncol=2)
    save_figure(fig, out / "adf_evolution", formats=formats)
    plt.close(fig)

    fig, ax = _new_fig()
    for i, csv in enumerate(sk_files):
        df = pd.read_csv(csv)
        color = cmap(0.12 + 0.76 * i / max(len(sk_files) - 1, 1))
        step = int(re.search(r"step(\d+)", csv.name).group(1))
        ax.plot(df["k_invA"], df["S_k"], lw=1.1, color=color, label=f"{step} fs")
    ax.set_xlabel("k (1/A)")
    ax.set_ylabel("S(k)")
    ax.set_title(f"Static structure factor - {LABELS.get(sample, sample)}")
    ax.legend(fontsize=7, ncol=2)
    save_figure(fig, out / "sk_evolution", formats=formats)
    plt.close(fig)

    fig, ax = _new_fig()
    ax.plot(frame_rows["time_ps"], frame_rows["sp_percent"], marker="o", lw=1.2, label="sp")
    ax.plot(frame_rows["time_ps"], frame_rows["sp2_percent"], marker="o", lw=1.2, label="sp2")
    ax.plot(frame_rows["time_ps"], frame_rows["sp3_percent"], marker="o", lw=1.2, label="sp3")
    ax.plot(frame_rows["time_ps"], frame_rows["defect_percent"], marker="o", lw=1.2, label="defect")
    ax.set_xlabel("time (ps)")
    ax.set_ylabel("atoms (%)")
    ax.set_title(f"Coordination evolution - {LABELS.get(sample, sample)}")
    ax.legend()
    save_figure(fig, out / "coordination_evolution", formats=formats)
    plt.close(fig)

    fig, ax = _new_fig()
    ax.plot(frame_rows["time_ps"], frame_rows["total_ke_eV"], marker="o", lw=1.2, label="total KE")
    ax.set_xlabel("time (ps)")
    ax.set_ylabel("energy (eV)")
    ax.set_title(f"Kinetic energy evolution - {LABELS.get(sample, sample)}")
    ax.legend()
    save_figure(fig, out / "kinetic_energy_evolution", formats=formats)
    plt.close(fig)


def plot_displacements(sample: str, disp: pd.DataFrame, out: Path, formats: list[str]) -> None:
    fig, ax = _new_fig()
    ax.plot(disp["time_ps"], disp["n_displaced_cumulative"], marker="o", lw=1.3, label="vs t0")
    ax.plot(disp["time_ps"], disp["n_displaced_incremental"], marker="s", lw=1.3, label="vs previous")
    ax.set_xlabel("time (ps)")
    ax.set_ylabel("displaced atoms")
    ax.set_title(f"Displacement evolution - {LABELS.get(sample, sample)}")
    ax.legend()
    save_figure(fig, out / "displacement_evolution", formats=formats)
    plt.close(fig)

    fig, ax = _new_fig()
    ax.plot(disp["time_ps"], disp["max_dr_cumulative_A"], marker="o", lw=1.3, label="vs t0")
    ax.plot(disp["time_ps"], disp["max_dr_incremental_A"], marker="s", lw=1.3, label="vs previous")
    ax.set_xlabel("time (ps)")
    ax.set_ylabel("max |dr| (A)")
    ax.set_title(f"Maximum displacement - {LABELS.get(sample, sample)}")
    ax.legend()
    save_figure(fig, out / "max_displacement_evolution", formats=formats)
    plt.close(fig)


def analyze_displacements(dumps: list[Path], out: Path, dt_fs: float) -> pd.DataFrame:
    ref = read_positions(dumps[0])
    prev = ref
    rows = []

    for dump in dumps[1:]:
        step = step_from_name(dump)
        frame = read_positions(dump)

        dr_cum = displacements_pbc(ref, frame)
        mag_cum = np.linalg.norm(dr_cum, axis=1)
        thr_cum = auto_threshold(mag_cum)
        mask_cum = mag_cum > thr_cum.threshold

        dr_inc = displacements_pbc(prev, frame)
        mag_inc = np.linalg.norm(dr_inc, axis=1)
        thr_inc = auto_threshold(mag_inc)
        mask_inc = mag_inc > thr_inc.threshold

        rows.append(
            {
                "step": step,
                "time_ps": step * dt_fs * 1e-3,
                "threshold_cumulative_A": thr_cum.threshold,
                "threshold_incremental_A": thr_inc.threshold,
                "n_displaced_cumulative": int(mask_cum.sum()),
                "n_displaced_incremental": int(mask_inc.sum()),
                "max_dr_cumulative_A": float(mag_cum.max()),
                "max_dr_incremental_A": float(mag_inc.max()),
                "mean_dr_cumulative_A": float(mag_cum[mask_cum].mean()) if mask_cum.any() else 0.0,
                "mean_dr_incremental_A": float(mag_inc[mask_inc].mean()) if mask_inc.any() else 0.0,
                "thermal_peak_cumulative_A": thr_cum.thermal_peak_loc,
                "thermal_peak_incremental_A": thr_inc.thermal_peak_loc,
            }
        )
        prev = frame

    df = pd.DataFrame(rows)
    df.to_csv(out / "displacement_summary.csv", index=False, float_format="%.6f")
    return df


def analyze_sample(args: argparse.Namespace, sample: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    sample_dir = args.input / sample
    out = args.output / sample
    static_out = out / "static"
    static_out.mkdir(parents=True, exist_ok=True)

    dumps = sample_dumps(sample_dir, sample)
    if not dumps:
        raise FileNotFoundError(f"No dumps found for {sample} in {sample_dir}")

    log.info("%s: %d dumps", sample, len(dumps))
    rows = []
    for dump in dumps:
        t0 = time.perf_counter()
        step = step_from_name(dump)
        slug = frame_slug(dump)
        log.info("%s: reading %s", sample, dump.name)
        frame = parse_lammps_dump(dump, dt_fs=args.dt_fs)

        coord = frame.coordination
        if not coord.any():
            coord = compute_coordination(frame.positions, frame.box_lengths, cutoff=args.cutoff)
        hs = hybridization_stats(coord)

        r, g_r, g_err = rdf_from_frame(
            frame, r_max=args.r_max, n_bins=args.rdf_bins, r_min=0.5
        )
        n_r = running_coordination(r, g_r, frame.density)
        theta, adf = adf_from_frame(frame, cutoff=args.cutoff, n_bins=args.adf_bins)
        k, s_k = calculate_structure_factor(r, g_r, frame.density, k_max=20.0, n_k=500)

        pd.DataFrame({"r_A": r, "g_r": g_r, "g_r_error": g_err, "n_r": n_r}).to_csv(
            static_out / f"{slug}_rdf.csv", index=False, float_format="%.8f"
        )
        pd.DataFrame({"theta_deg": theta, "adf": adf}).to_csv(
            static_out / f"{slug}_adf.csv", index=False, float_format="%.8f"
        )
        pd.DataFrame({"k_invA": k, "S_k": s_k}).to_csv(
            static_out / f"{slug}_sk.csv", index=False, float_format="%.8f"
        )

        rdf_peak_r, rdf_peak_g = peak_summary(r, g_r)
        adf_peak_theta, adf_peak = peak_summary(theta, adf)
        sk_peak_k, sk_peak = peak_summary(k, s_k, x_min=1.0)
        cutoff_idx = int(np.argmin(np.abs(r - args.cutoff)))
        pka_like_idx = int(np.argmax(frame.ke_atom))

        rows.append(
            {
                "sample": sample,
                "dump": dump.name,
                "step": step,
                "time_ps": frame.time_ps,
                "n_atoms": frame.n_atoms,
                "density_atoms_A3": frame.density,
                "sp_percent": hs["sp_percent"],
                "sp2_percent": hs["sp2_percent"],
                "sp3_percent": hs["sp3_percent"],
                "defect_percent": hs["defect_percent"],
                "mean_coord": hs["mean_coord"],
                "elastic_modulus_rel": hs["elastic_modulus_rel"],
                "mean_pe_eV": float(frame.pe_atom.mean()),
                "total_pe_eV": frame.total_pe,
                "mean_ke_eV": float(frame.ke_atom.mean()),
                "total_ke_eV": frame.total_ke,
                "max_ke_atom_id": int(frame.atom_id[pka_like_idx]),
                "max_ke_atom_eV": float(frame.ke_atom[pka_like_idx]),
                "rdf_peak1_r_A": rdf_peak_r,
                "rdf_peak1_g": rdf_peak_g,
                "coordination_at_cutoff": float(n_r[cutoff_idx]),
                "adf_peak_theta_deg": adf_peak_theta,
                "adf_peak_density": adf_peak,
                "sk_peak_k_invA": sk_peak_k,
                "sk_peak": sk_peak,
                "runtime_s": time.perf_counter() - t0,
            }
        )
        log.info("%s %s done in %.1fs", sample, slug, rows[-1]["runtime_s"])

    frame_df = pd.DataFrame(rows)
    frame_df.to_csv(out / "frame_summary.csv", index=False, float_format="%.6f")

    disp_df = analyze_displacements(dumps, out, args.dt_fs)
    plot_sample_overlays(sample, frame_df, out, args.formats)
    plot_displacements(sample, disp_df, out, args.formats)
    return frame_df, disp_df.assign(sample=sample)


def plot_cross_sample(final_df: pd.DataFrame, disp_df: pd.DataFrame, out: Path, formats: list[str]) -> None:
    fig, ax = _new_fig()
    x = np.arange(len(final_df))
    width = 0.22
    ax.bar(x - width, final_df["sp_percent"], width, label="sp", color="#9B59B6")
    ax.bar(x, final_df["sp2_percent"], width, label="sp2", color="#3498DB")
    ax.bar(x + width, final_df["sp3_percent"], width, label="sp3", color="#000000")
    ax.set_xticks(x)
    ax.set_xticklabels([LABELS.get(s, s) for s in final_df["sample"]])
    ax.set_ylabel("atoms (%)")
    ax.set_title("Final-frame hybridization comparison")
    ax.legend()
    save_figure(fig, out / "final_hybridization_comparison", formats=formats)
    plt.close(fig)

    fig, ax = _new_fig()
    for sample, sub in disp_df.groupby("sample", sort=False):
        ax.plot(
            sub["time_ps"],
            sub["n_displaced_cumulative"],
            marker="o",
            lw=1.3,
            color=COLORS.get(sample),
            label=LABELS.get(sample, sample),
        )
    ax.set_xlabel("time (ps)")
    ax.set_ylabel("displaced atoms vs t0")
    ax.set_title("Cumulative cascade size comparison")
    ax.legend()
    save_figure(fig, out / "cumulative_displacement_comparison", formats=formats)
    plt.close(fig)


def write_report(frame_df: pd.DataFrame, disp_df: pd.DataFrame, out: Path) -> None:
    final_df = frame_df.sort_values(["sample", "step"]).groupby("sample", sort=False).tail(1)
    disp_last = disp_df.sort_values(["sample", "step"]).groupby("sample", sort=False).tail(1)

    def markdown_table(df: pd.DataFrame) -> str:
        headers = list(df.columns)
        rows = []
        for _, row in df.iterrows():
            values = []
            for value in row:
                if isinstance(value, float):
                    values.append(f"{value:.4f}")
                else:
                    values.append(str(value))
            rows.append(values)
        lines = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
        ]
        lines.extend("| " + " | ".join(row) + " |" for row in rows)
        return "\n".join(lines)

    lines = [
        "# Analisis NuevasCorridas",
        "",
        "## Cobertura",
        "",
        f"- Frames analizados: {len(frame_df)}",
        f"- Muestras: {', '.join(frame_df['sample'].drop_duplicates())}",
        "- Analisis: RDF, ADF, S(k), coordinacion/hibridizacion, energia por atomo, desplazamientos acumulados e incrementales.",
        "- Nota: Steinhardt/Voronoi no se ejecuta aqui porque requiere pyscal3/voro++ opcionales.",
        "",
        "## Comparacion del ultimo frame disponible",
        "",
        markdown_table(
            final_df[
                [
                    "sample",
                    "step",
                    "time_ps",
                    "sp_percent",
                    "sp2_percent",
                    "sp3_percent",
                    "defect_percent",
                    "mean_coord",
                    "mean_pe_eV",
                    "mean_ke_eV",
                    "rdf_peak1_r_A",
                    "rdf_peak1_g",
                    "adf_peak_theta_deg",
                ]
            ]
        ),
        "",
        "## Desplazamiento acumulado final",
        "",
        markdown_table(
            disp_last[
                [
                    "sample",
                    "step",
                    "time_ps",
                    "n_displaced_cumulative",
                    "threshold_cumulative_A",
                    "max_dr_cumulative_A",
                    "mean_dr_cumulative_A",
                ]
            ]
        ),
        "",
        "## Archivos principales",
        "",
        "- `global_frame_summary.csv`",
        "- `global_displacement_summary.csv`",
        "- `final_frame_comparison.csv`",
        "- Figuras comparativas en este directorio y figuras por muestra en `sp3_20/`, `sp3_40/`, `sp3_60/`.",
        "",
    ]
    (out / "analysis_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    PublicationStyle.setup()
    args.output.mkdir(parents=True, exist_ok=True)

    all_frames = []
    all_disp = []
    for sample in args.samples:
        frame_df, disp_df = analyze_sample(args, sample)
        all_frames.append(frame_df)
        all_disp.append(disp_df)

    global_frames = pd.concat(all_frames, ignore_index=True)
    global_disp = pd.concat(all_disp, ignore_index=True)
    global_frames.to_csv(args.output / "global_frame_summary.csv", index=False, float_format="%.6f")
    global_disp.to_csv(args.output / "global_displacement_summary.csv", index=False, float_format="%.6f")

    final_df = global_frames.sort_values(["sample", "step"]).groupby("sample", sort=False).tail(1)
    final_df.to_csv(args.output / "final_frame_comparison.csv", index=False, float_format="%.6f")

    plot_cross_sample(final_df, global_disp, args.output, args.formats)
    write_report(global_frames, global_disp, args.output)
    log.info("Done. Output -> %s", args.output)


if __name__ == "__main__":
    main()
