#!/usr/bin/env python3
"""
Análisis estructural por frame del lote 22_05 (script LAMMPS corregido).

Independiente del resto de muestras_ca/: estas 8 corridas usan la fórmula
vpka corregida (E_kin del PKA = E_nominal) y son solo fase balística, sin
relajación. Ver memoria [[lote-22-05]] y [[calibration-pka-velocity]].

Para cada corrida *_22_05:
  - frame_summary.csv : coordinación/hibridización, energías, KE máx por frame
  - displacement_summary.csv : átomos desplazados acumulado (vs t0) e incremental
  - static/step#####_{rdf,adf,sk}.csv : RDF, ADF y S(k) en frames submuestreados
  - figuras de evolución por corrida

Y a nivel lote:
  - global_frame_summary.csv, global_displacement_summary.csv
  - final_frame_comparison.csv
  - figuras comparativas + analysis_report_22_05.md

Uso:
    python scripts/analyze_lote_22_05.py
    python scripts/analyze_lote_22_05.py --heavy-frames 11 --cutoff 1.85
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
from ac_analyzer.analysis.coordination import hybridization_stats
from ac_analyzer.analysis.displacement import (
    DumpPositions, auto_threshold, displacements_pbc,
)
from ac_analyzer.analysis.rdf import rdf_from_frame, running_coordination
from ac_analyzer.analysis.structure_factor import calculate_structure_factor
from ac_analyzer.core.reader import parse_lammps_dump
from ac_analyzer.visualization.plots import PublicationStyle, save_figure

# El reader loguea a nivel INFO por cada archivo; lo silenciamos.
logging.getLogger("ac_analyzer.core.reader").setLevel(logging.WARNING)
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("lote_22_05")

DUMP_RE = re.compile(r"^dump\.ballistic\..*?\.(\d+)$")
NAME_RE = re.compile(r"(\d+)kev_sp3_(\d+)_22_05")

# color por fracción sp3 inicial, marcador por energía
SP3_COLOR = {"20": "#000000", "40": "#3498DB", "60": "#E74C3C"}
E_MARKER = {"5": "o", "10": "s", "15": "^"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", type=Path, default=ROOT / "muestras_ca")
    p.add_argument("--output", type=Path, default=ROOT / "output" / "lote_22_05")
    p.add_argument("--heavy-frames", type=int, default=11,
                   help="Nº de frames submuestreados para RDF/ADF/S(k) por corrida")
    p.add_argument("--cutoff", type=float, default=1.85,
                   help="Cutoff de enlace C-C en Å (1.85 = c_coord de LAMMPS)")
    p.add_argument("--r-max", type=float, default=6.0)
    p.add_argument("--rdf-bins", type=int, default=200)
    p.add_argument("--adf-bins", type=int, default=180)
    p.add_argument("--dt-fs", type=float, default=1.0,
                   help="dt nominal para time_ps; el dt real es adaptativo")
    p.add_argument("--formats", nargs="+", default=["png", "pdf"])
    p.add_argument("--plot-only", action="store_true",
                   help="No re-analiza: regenera figuras y reporte desde los CSV existentes")
    return p.parse_args()


def step_of(path: Path) -> int:
    m = DUMP_RE.match(path.name)
    return int(m.group(1)) if m else -1


def find_runs(base: Path) -> list[tuple[str, str, str, Path]]:
    """Devuelve [(dir_name, E_keV, sp3, path), ...] ordenado por (sp3, E)."""
    runs = []
    for d in sorted(base.iterdir()):
        if not d.is_dir():
            continue
        m = NAME_RE.fullmatch(d.name)
        if m:
            runs.append((d.name, m.group(1), m.group(2), d))
    runs.sort(key=lambda r: (int(r[2]), int(r[1])))
    return runs


def ballistic_dumps(run_dir: Path, E: str, sp3: str) -> list[Path]:
    """Dumps balísticos de ESTA corrida.

    Filtra por el prefijo exacto `sp3_<XX>_<E>kev` para ignorar dumps de
    otra corrida que puedan estar mal ubicados en la carpeta (pasó con
    sp3_60_10kev dentro de 15kev_sp3_60_22_05/).
    """
    pat = re.compile(rf"^dump\.ballistic\.sp3_{sp3}_{E}kev\.(\d+)$")
    dumps = [p for p in run_dir.iterdir() if p.is_file() and pat.match(p.name)]
    return sorted(dumps, key=step_of)


def heavy_indices(n: int, target: int) -> list[int]:
    """Índices equiespaciados incluyendo primero y último."""
    if n <= target:
        return list(range(n))
    return sorted({round(i * (n - 1) / (target - 1)) for i in range(target)})


def as_dump_positions(frame) -> DumpPositions:
    return DumpPositions(
        timestep=frame.timestep,
        box_lengths=np.asarray(frame.box_lengths, dtype=float),
        atom_id=np.asarray(frame.atom_id, dtype=np.int64),
        pos=np.asarray(frame.positions, dtype=np.float64),
    )


def new_fig(w: float = 5.6, h: float = 3.6):
    return plt.subplots(figsize=(w, h), constrained_layout=True)


# --------------------------------------------------------------- por corrida

def analyze_run(name: str, E: str, sp3: str, run_dir: Path,
                args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame]:
    out = args.output / name
    static = out / "static"
    static.mkdir(parents=True, exist_ok=True)

    dumps = ballistic_dumps(run_dir, E, sp3)
    if len(dumps) < 2:
        raise FileNotFoundError(f"{name}: menos de 2 dumps balísticos")

    heavy = set(heavy_indices(len(dumps), args.heavy_frames))
    log.info("%s: %d dumps (%d pesados para RDF/ADF/S(k))",
             name, len(dumps), len(heavy))

    frame_rows: list[dict] = []
    disp_rows: list[dict] = []
    ref_dp: DumpPositions | None = None
    prev_dp: DumpPositions | None = None

    skipped: list[str] = []
    for i, dump in enumerate(dumps):
        t0 = time.perf_counter()
        try:
            frame = parse_lammps_dump(dump, dt_fs=args.dt_fs)
        except (ValueError, IndexError, OSError) as e:
            skipped.append(dump.name)
            log.warning("  %s: dump corrupto/truncado, se omite (%s)",
                        dump.name, e)
            continue
        step = frame.timestep
        hs = hybridization_stats(frame.coordination)
        pka_idx = int(np.argmax(frame.ke_atom))

        frame_rows.append({
            "run": name, "E_keV": float(E), "sp3_sample": int(sp3),
            "step": step, "time_ps": frame.time_ps, "n_atoms": frame.n_atoms,
            "density_atoms_A3": frame.density,
            "sp_percent": hs["sp_percent"], "sp2_percent": hs["sp2_percent"],
            "sp3_percent": hs["sp3_percent"], "defect_percent": hs["defect_percent"],
            "mean_coord": hs["mean_coord"],
            "elastic_modulus_rel": hs["elastic_modulus_rel"],
            "mean_pe_eV": float(frame.pe_atom.mean()), "total_pe_eV": frame.total_pe,
            "mean_ke_eV": float(frame.ke_atom.mean()), "total_ke_eV": frame.total_ke,
            "max_ke_atom_id": int(frame.atom_id[pka_idx]),
            "max_ke_atom_eV": float(frame.ke_atom[pka_idx]),
        })

        # ---- desplazamientos (reusa el frame ya parseado) ----
        dp = as_dump_positions(frame)
        if ref_dp is None:
            ref_dp = dp
        else:
            dr_cum = displacements_pbc(ref_dp, dp)
            mag_cum = np.linalg.norm(dr_cum, axis=1)
            thr_cum = auto_threshold(mag_cum)
            dr_inc = displacements_pbc(prev_dp, dp)
            mag_inc = np.linalg.norm(dr_inc, axis=1)
            thr_inc = auto_threshold(mag_inc)
            m_cum = mag_cum > thr_cum.threshold
            m_inc = mag_inc > thr_inc.threshold
            disp_rows.append({
                "run": name, "E_keV": float(E), "sp3_sample": int(sp3),
                "step": step, "time_ps": frame.time_ps,
                "threshold_cumulative_A": thr_cum.threshold,
                "threshold_incremental_A": thr_inc.threshold,
                "n_displaced_cumulative": int(m_cum.sum()),
                "n_displaced_incremental": int(m_inc.sum()),
                "max_dr_cumulative_A": float(mag_cum.max()),
                "max_dr_incremental_A": float(mag_inc.max()),
                "mean_dr_cumulative_A": float(mag_cum[m_cum].mean()) if m_cum.any() else 0.0,
            })
        prev_dp = dp

        # ---- RDF / ADF / S(k) en frames pesados ----
        if i in heavy:
            r, g_r, g_err = rdf_from_frame(frame, r_max=args.r_max,
                                           n_bins=args.rdf_bins, r_min=0.5)
            n_r = running_coordination(r, g_r, frame.density)
            theta, adf = adf_from_frame(frame, cutoff=args.cutoff,
                                        n_bins=args.adf_bins)
            k, s_k = calculate_structure_factor(r, g_r, frame.density,
                                                k_max=20.0, n_k=500)
            slug = f"step{step:05d}"
            pd.DataFrame({"r_A": r, "g_r": g_r, "g_r_error": g_err,
                          "n_r": n_r}).to_csv(static / f"{slug}_rdf.csv",
                                              index=False, float_format="%.8f")
            pd.DataFrame({"theta_deg": theta, "adf": adf}).to_csv(
                static / f"{slug}_adf.csv", index=False, float_format="%.8f")
            pd.DataFrame({"k_invA": k, "S_k": s_k}).to_csv(
                static / f"{slug}_sk.csv", index=False, float_format="%.8f")

        log.info("  %s step %-6d  %.1fs", name, step, time.perf_counter() - t0)

    if skipped:
        log.warning("%s: %d dump(s) omitidos por corrupción: %s",
                    name, len(skipped), ", ".join(skipped))

    frame_df = pd.DataFrame(frame_rows)
    disp_df = pd.DataFrame(disp_rows)
    frame_df.to_csv(out / "frame_summary.csv", index=False, float_format="%.6f")
    disp_df.to_csv(out / "displacement_summary.csv", index=False,
                   float_format="%.6f")

    plot_run(name, E, sp3, frame_df, disp_df, out, args.formats)
    return frame_df, disp_df


def plot_run(name: str, E: str, sp3: str, fdf: pd.DataFrame, ddf: pd.DataFrame,
             out: Path, formats: list[str]) -> None:
    title = f"E={E} keV, {sp3}% sp3"
    cmap = plt.get_cmap("viridis")

    # coordinación
    fig, ax = new_fig()
    for col, lab in (("sp_percent", "sp"), ("sp2_percent", "sp2"),
                     ("sp3_percent", "sp3"), ("defect_percent", "defectos")):
        ax.plot(fdf["time_ps"], fdf[col], marker="o", ms=3, lw=1.2, label=lab)
    ax.set_xlabel(r"step ($\times10^3$)"); ax.set_ylabel("átomos (%)")
    ax.set_title(f"Evolución de coordinación — {title}")
    ax.legend(fontsize=8)
    save_figure(fig, out / "coordination_evolution", formats=formats)
    plt.close(fig)

    # energía cinética total
    fig, ax = new_fig()
    ax.plot(fdf["time_ps"], fdf["total_ke_eV"], marker="o", ms=3, lw=1.2,
            color="#C0392B")
    ax.set_xlabel(r"step ($\times10^3$)"); ax.set_ylabel("KE total (eV)")
    ax.set_title(f"Energía cinética — {title}")
    save_figure(fig, out / "kinetic_energy_evolution", formats=formats)
    plt.close(fig)

    # desplazamientos
    fig, ax = new_fig()
    ax.plot(ddf["time_ps"], ddf["n_displaced_cumulative"], marker="o", ms=3,
            lw=1.3, label="vs t0 (acumulado)")
    ax.plot(ddf["time_ps"], ddf["n_displaced_incremental"], marker="s", ms=3,
            lw=1.3, label="vs frame previo")
    ax.set_xlabel(r"step ($\times10^3$)"); ax.set_ylabel("átomos desplazados")
    ax.set_title(f"Desplazamientos — {title}")
    ax.legend(fontsize=8)
    save_figure(fig, out / "displacement_evolution", formats=formats)
    plt.close(fig)

    # overlays RDF / ADF / S(k)
    static = out / "static"
    for kind, xcol, ycol, xlab, ylab in (
        ("rdf", "r_A", "g_r", "r (Å)", "g(r)"),
        ("adf", "theta_deg", "adf", "θ (grados)", "densidad de probabilidad"),
        ("sk", "k_invA", "S_k", "k (1/Å)", "S(k)"),
    ):
        files = sorted(static.glob(f"*_{kind}.csv"),
                       key=lambda p: int(re.search(r"step(\d+)", p.name).group(1)))
        if not files:
            continue
        fig, ax = new_fig()
        for j, csv in enumerate(files):
            df = pd.read_csv(csv)
            step = int(re.search(r"step(\d+)", csv.name).group(1))
            color = cmap(0.12 + 0.76 * j / max(len(files) - 1, 1))
            ax.plot(df[xcol], df[ycol], lw=1.1, color=color, label=f"{step}")
        if kind == "adf":
            for ang, lab in ((120.0, "sp2"), (109.47, "sp3")):
                ax.axvline(ang, color="#888888", lw=0.7, ls=":")
        ax.set_xlabel(xlab); ax.set_ylabel(ylab)
        ax.set_title(f"{kind.upper()} — {title}")
        ax.legend(fontsize=6, ncol=2, title="step")
        save_figure(fig, out / f"{kind}_evolution", formats=formats)
        plt.close(fig)


# ------------------------------------------------------------------- lote

def plot_lote(gframe: pd.DataFrame, gdisp: pd.DataFrame, final: pd.DataFrame,
              out: Path, formats: list[str]) -> None:
    labels = [f"{int(r.E_keV)}keV\n{r.sp3_sample}%" for r in final.itertuples()]

    # hibridización final por corrida
    fig, ax = new_fig(7.2, 3.8)
    x = np.arange(len(final)); w = 0.27
    ax.bar(x - w, final["sp_percent"], w, label="sp", color="#9B59B6")
    ax.bar(x, final["sp2_percent"], w, label="sp2", color="#3498DB")
    ax.bar(x + w, final["sp3_percent"], w, label="sp3", color="#000000")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel("átomos (%)")
    ax.set_title("Hibridización en el último frame disponible")
    ax.legend(fontsize=8)
    save_figure(fig, out / "final_hybridization", formats=formats)
    plt.close(fig)

    # tamaño de cascada vs tiempo
    fig, ax = new_fig(6.4, 4.0)
    for run, sub in gdisp.groupby("run", sort=False):
        E = str(int(sub["E_keV"].iloc[0]))
        sp3 = str(int(sub["sp3_sample"].iloc[0]))
        ax.plot(sub["time_ps"], sub["n_displaced_cumulative"],
                marker=E_MARKER.get(E, "o"), ms=4, lw=1.2,
                color=SP3_COLOR.get(sp3, "#555555"),
                label=f"{E}keV {sp3}%")
    ax.set_xlabel(r"step ($\times10^3$)"); ax.set_ylabel("átomos desplazados (vs t0)")
    ax.set_title("Tamaño de cascada — color=sp3, marcador=energía")
    ax.legend(fontsize=7, ncol=2)
    save_figure(fig, out / "cascade_size_comparison", formats=formats)
    plt.close(fig)

    # tamaño de cascada, una figura por energía de PKA
    for E in sorted(gdisp["E_keV"].unique()):
        sub_e = gdisp[gdisp["E_keV"] == E]
        fig, ax = new_fig()
        for run, sub in sub_e.groupby("run", sort=False):
            sp3 = str(int(sub["sp3_sample"].iloc[0]))
            ax.plot(sub["time_ps"], sub["n_displaced_cumulative"],
                    marker="o", ms=4, lw=1.3, color=SP3_COLOR.get(sp3, "#555"),
                    label=f"{sp3}% sp3")
        ax.set_xlabel(r"step ($\times10^3$)")
        ax.set_ylabel("átomos desplazados (vs t0)")
        ax.set_title(f"Tamaño de cascada — E$_{{PKA}}$ = {int(E)} keV")
        ax.legend(fontsize=8, title="muestra")
        save_figure(fig, out / f"cascade_size_E{int(E)}keV", formats=formats)
        plt.close(fig)

    # Δsp3 por corrida
    fig, ax = new_fig(7.2, 3.8)
    colors = [SP3_COLOR.get(str(int(r.sp3_sample)), "#555") for r in final.itertuples()]
    ax.bar(x, final["delta_sp3_pp"], color=colors)
    ax.axhline(0, color="#000000", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel("Δsp3 (puntos porcentuales)")
    ax.set_title("Cambio de sp3 pre→post (red caliente, sin relajar)")
    save_figure(fig, out / "delta_sp3_summary", formats=formats)
    plt.close(fig)


def build_report(gframe: pd.DataFrame, gdisp: pd.DataFrame, final: pd.DataFrame,
                 out: Path) -> None:
    def md_table(df: pd.DataFrame, cols: list[str]) -> str:
        head = "| " + " | ".join(cols) + " |"
        sep = "| " + " | ".join("---" for _ in cols) + " |"
        rows = []
        for _, r in df.iterrows():
            vals = []
            for c in cols:
                v = r[c]
                vals.append(f"{v:.4f}" if isinstance(v, float) else str(v))
            rows.append("| " + " | ".join(vals) + " |")
        return "\n".join([head, sep, *rows])

    incompletas = final[final["step"] < 20000]["run"].tolist()
    borde = final["run"].tolist()  # detalle en pka_range.csv

    lines = [
        "# Análisis estructural — lote 22_05",
        "",
        "Lote de 8 corridas de cascada de PKA en a-C con el **script LAMMPS "
        "corregido** (E_kin del PKA = E_nominal). Solo fase balística, **sin "
        "relajación**: todas las métricas son de red caliente, no equilibrada.",
        "",
        "## Cobertura",
        "",
        f"- Corridas analizadas: {final['run'].nunique()}",
        f"- Frames totales: {len(gframe)}",
        "- Análisis: coordinación/hibridización, energía, RDF, ADF, S(k), "
        "desplazamientos acumulados e incrementales.",
        "",
    ]
    if incompletas:
        lines += [
            f"> ⚠️ Corridas que no llegaron a step 20000 (siguen corriendo o "
            f"se cortaron): {', '.join(incompletas)}. Las comparaciones entre "
            "muestras NO son a igual tiempo físico.",
            "",
        ]
    lines += [
        "## Último frame disponible por corrida",
        "",
        "> Nota: el `dt` es adaptativo; se reporta `step`, no tiempo físico "
        "(el tiempo real es ~8.6 ps al step 20000, no 20 ps).",
        "",
        md_table(final, ["run", "step", "sp_percent", "sp2_percent",
                          "sp3_percent", "defect_percent", "delta_sp3_pp",
                          "mean_coord"]),
        "",
        "## Desplazamiento acumulado final",
        "",
        md_table(final, ["run", "step", "n_displaced_final",
                          "max_dr_cumulative_A"]),
        "",
        "## Archivos",
        "",
        "- `global_frame_summary.csv`, `global_displacement_summary.csv`",
        "- `final_frame_comparison.csv`",
        "- Por corrida: `<run>/frame_summary.csv`, `<run>/displacement_summary.csv`, "
        "`<run>/static/*`, figuras de evolución.",
        "- Figuras del lote en este directorio.",
        "- Contención de cascada (rango del PKA vs caja): ver `pka_range.csv`.",
        "",
    ]
    (out / "analysis_report_22_05.md").write_text("\n".join(lines),
                                                  encoding="utf-8")


def main() -> None:
    args = parse_args()
    PublicationStyle.setup()
    args.output.mkdir(parents=True, exist_ok=True)

    runs = find_runs(args.base)
    if not runs:
        raise SystemExit(f"No hay corridas *_22_05 en {args.base}")
    log.info("Lote 22_05: %d corridas%s", len(runs),
             " (solo figuras)" if args.plot_only else "")

    all_frames, all_disp = [], []
    if args.plot_only:
        # Regenera figuras y reporte desde los CSV ya calculados.
        for name, E, sp3, run_dir in runs:
            out = args.output / name
            fdf = pd.read_csv(out / "frame_summary.csv")
            ddf = pd.read_csv(out / "displacement_summary.csv")
            plot_run(name, E, sp3, fdf, ddf, out, args.formats)
            all_frames.append(fdf)
            all_disp.append(ddf)
            log.info("  %s: figuras regeneradas", name)
        gframe = pd.concat(all_frames, ignore_index=True)
        gdisp = pd.concat(all_disp, ignore_index=True)
        final = pd.read_csv(args.output / "final_frame_comparison.csv")
        plot_lote(gframe, gdisp, final, args.output, args.formats)
        build_report(gframe, gdisp, final, args.output)
        log.info("Listo (solo figuras). Salida → %s", args.output)
        return

    for name, E, sp3, run_dir in runs:
        fdf, ddf = analyze_run(name, E, sp3, run_dir, args)
        all_frames.append(fdf)
        all_disp.append(ddf)

    gframe = pd.concat(all_frames, ignore_index=True)
    gdisp = pd.concat(all_disp, ignore_index=True)
    gframe.to_csv(args.output / "global_frame_summary.csv", index=False,
                  float_format="%.6f")
    gdisp.to_csv(args.output / "global_displacement_summary.csv", index=False,
                 float_format="%.6f")

    # tabla final: primer y último frame de cada corrida
    final_rows = []
    for name in gframe["run"].drop_duplicates():
        sub = gframe[gframe["run"] == name].sort_values("step")
        first, last = sub.iloc[0], sub.iloc[-1]
        dsub = gdisp[gdisp["run"] == name].sort_values("step")
        final_rows.append({
            "run": name, "E_keV": last["E_keV"], "sp3_sample": last["sp3_sample"],
            "step": int(last["step"]), "time_ps": last["time_ps"],
            "sp_percent": last["sp_percent"], "sp2_percent": last["sp2_percent"],
            "sp3_percent": last["sp3_percent"],
            "defect_percent": last["defect_percent"],
            "delta_sp3_pp": last["sp3_percent"] - first["sp3_percent"],
            "delta_sp2_pp": last["sp2_percent"] - first["sp2_percent"],
            "mean_coord": last["mean_coord"],
            "n_displaced_final": int(dsub["n_displaced_cumulative"].iloc[-1]) if len(dsub) else 0,
            "max_dr_cumulative_A": float(dsub["max_dr_cumulative_A"].iloc[-1]) if len(dsub) else 0.0,
        })
    final = pd.DataFrame(final_rows)
    final.to_csv(args.output / "final_frame_comparison.csv", index=False,
                 float_format="%.6f")

    plot_lote(gframe, gdisp, final, args.output, args.formats)
    build_report(gframe, gdisp, final, args.output)
    log.info("Listo. Salida → %s", args.output)


if __name__ == "__main__":
    main()
