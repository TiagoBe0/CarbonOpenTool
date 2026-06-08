#!/usr/bin/env python3
"""
Calcula y grafica N_FP vs step para dos sets de tres corridas seleccionadas.

Set 1 — 10 keV nominal, past_peak=sí:
    sp3=20 → 10kev_sp3_20_20_05   (E_real=2.830 keV)
    sp3=40 → 10kev_sp3_40_21_05   (E_real=4.717 keV)
    sp3=60 → 10kev_sp3_60_21_05   (E_real=4.717 keV)

Set 2 — corridas distintas, E_real ≤ 10 keV, past_peak=sí:
    sp3=20 → 10kev_sp3_20_18_05_  (E_real=1.832 keV)
    sp3=40 → sp3_40_15kev_19_05   (E_real=2.830 keV)
    sp3=60 → 30kev_sp3_60_18_05   (E_real=5.660 keV)

Salida:
    output/frenkel_timeseries_set{N}.csv          — serie temporal
    output/figures/frenkel_timeseries_set{N}.pdf  — figura

Uso:
    python scripts/compute_and_plot_frenkel_timeseries.py           # set 1
    python scripts/compute_and_plot_frenkel_timeseries.py --set 2   # set 2
    python scripts/compute_and_plot_frenkel_timeseries.py --show
    python scripts/compute_and_plot_frenkel_timeseries.py --stride 2
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from ac_analyzer.analysis.displacement import read_positions
from ac_analyzer.analysis.frenkel_pairs import wigner_seitz_trajectory
from ac_analyzer.core.lammps_log import (
    StepTimeTable, merge_step_time, parse_pka_velocity, parse_step_time,
)

MUESTRAS = Path("muestras_ca")
OTHERS   = MUESTRAS / "others"

# Each muestra is matched to a LAMMPS log by comparing the PKA initial
# velocity in dump.<step_pre> against ``velocity g_pka set vx vy vz`` in the
# log. The matches below were verified manually (see notes column).
#
# ``log_jobid`` ↦ both muestras_ca/others/log.<sp>.<id>.lammps and
# muestras_ca/others/slurm-pka_<sp>-<id>.out are loaded and merged.
# ``log_jobid = None`` means no log was found that matches the dump's PKA
# velocity (the original log was not preserved); in that case the time axis
# is fully extrapolated with dt = 1 fs from step 0 and the run is flagged.
LOG_FOR_DIR = {
    # E_real ≈ 2.83 keV
    "10kev_sp3_20_20_05":  {"jobid": "1175917", "sp": "sp3_20"},   # log covers step≤4400; extrapolate to 8500
    "sp3_40_15kev_19_05":  {"jobid": "1175923", "sp": "sp3_40"},   # log covers step≤10000 (full)
    # E_real ≈ 4.72 keV
    "10kev_sp3_40_21_05":  {"jobid": "1175925", "sp": "sp3_40"},   # log covers step≤3600; extrapolate to 12000
    "10kev_sp3_60_21_05":  {"jobid": "1175931", "sp": "sp3_60"},   # log covers step≤7800 (full)
    "sp3_60_25kev_18_05":  {"jobid": "1175931", "sp": "sp3_60"},   # same dynamics as above (full)
    # E_real ≈ 5.66 keV
    "30kev_sp3_20_18_05":  {"jobid": "1175920", "sp": "sp3_20"},   # log covers step≤4600; extrapolate to 9960
    "30kev_sp3_60_18_05":  {"jobid": "1175932", "sp": "sp3_60"},   # log covers step≤8400 (full)
    # E_real ≈ 1.89 keV
    "sp3_40_10kev_19_05":  {"jobid": "1175922", "sp": "sp3_40"},   # log covers step≤10000 (full)
    # E_real ≈ 1.83 keV — no matching log exists; PKA velocity in dump
    # (-1055.6, 1009.8, 899.2) does not appear in any preserved log file.
    "10kev_sp3_20_18_05_": {"jobid": None,      "sp": None},
}

ALL_CASES = {
    1: [
        {"dir": "10kev_sp3_20_20_05", "sp3": "20", "E_real": 2.830, "step_pre": 0,   "step_post": 8500},
        {"dir": "10kev_sp3_40_21_05", "sp3": "40", "E_real": 4.717, "step_pre": 0,   "step_post": 12000},
        {"dir": "10kev_sp3_60_21_05", "sp3": "60", "E_real": 4.717, "step_pre": 0,   "step_post": 7000},
    ],
    2: [
        {"dir": "10kev_sp3_20_18_05_", "sp3": "20", "E_real": 1.832, "step_pre": 135, "step_post": 8640},
        {"dir": "sp3_40_15kev_19_05",  "sp3": "40", "E_real": 2.830, "step_pre": 0,   "step_post": 9960},
        {"dir": "30kev_sp3_60_18_05",  "sp3": "60", "E_real": 5.660, "step_pre": 0,   "step_post": 8280},
    ],
    3: [
        {"dir": "30kev_sp3_20_18_05",  "sp3": "20", "E_real": 5.660, "step_pre": 0, "step_post": 9960},
        {"dir": "sp3_40_10kev_19_05",  "sp3": "40", "E_real": 1.887, "step_pre": 0, "step_post": 9960},
        {"dir": "sp3_60_25kev_18_05",  "sp3": "60", "E_real": 4.717, "step_pre": 0, "step_post": 7200},
    ],
}

SET_LABELS = {
    1: {
        "20": r"sp3=20%  $E_\mathrm{real}=2.83$ keV",
        "40": r"sp3=40%  $E_\mathrm{real}=4.72$ keV",
        "60": r"sp3=60%  $E_\mathrm{real}=4.72$ keV",
    },
    2: {
        "20": r"sp3=20%  $E_\mathrm{real}=1.83$ keV",
        "40": r"sp3=40%  $E_\mathrm{real}=2.83$ keV",
        "60": r"sp3=60%  $E_\mathrm{real}=5.66$ keV",
    },
    3: {
        "20": r"sp3=20%  $E_\mathrm{real}=5.66$ keV",
        "40": r"sp3=40%  $E_\mathrm{real}=1.89$ keV",
        "60": r"sp3=60%  $E_\mathrm{real}=4.72$ keV",
    },
}

SAMPLE_COLORS  = {"20": "#1f77b4", "40": "#d62728", "60": "#2ca02c"}
SAMPLE_MARKERS = {"20": "o",       "40": "s",        "60": "^"}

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
    "lines.markersize":   5,
})


def list_dumps(run_dir: Path, step_min: int, step_max: int,
               min_atoms: int = 10_000) -> list[tuple[int, Path]]:
    """Devuelve todos los dumps completos en [step_min, step_max], ordenados por step."""
    import re
    step_re = re.compile(r"\.(\d+)$")
    out = []
    for p in run_dir.iterdir():
        if not p.is_file() or not p.name.startswith("dump."):
            continue
        m = step_re.search(p.name)
        if not m:
            continue
        step = int(m.group(1))
        if step < step_min or step > step_max:
            continue
        try:
            with p.open() as fh:
                lines = [fh.readline() for _ in range(4)]
            n_atoms = int(lines[3].strip())
        except Exception:
            continue
        if n_atoms < min_atoms:
            continue
        out.append((step, p))
    out.sort(key=lambda t: t[0])
    return out


def load_step_time_for_dir(dir_name: str, dump_ref: Path) -> tuple[Optional[StepTimeTable], dict]:
    """Load the merged log/slurm-out (step,time) table for a muestra.

    Returns the table (or ``None`` if no log is available for this muestra)
    plus a ``meta`` dict with diagnostics (log_step_max, log_time_max,
    pka_velocity match status, etc.).
    """
    meta: dict = {"jobid": None, "log_files": [], "log_step_max": -1,
                  "log_time_max_ps": float("nan"), "pka_match": "no_log",
                  "extrap_dt_ps": float("nan")}

    entry = LOG_FOR_DIR.get(dir_name)
    if entry is None or entry.get("jobid") is None:
        return None, meta

    jobid = entry["jobid"]
    sp = entry["sp"]
    log_lammps = OTHERS / f"log.{sp}.{jobid}.lammps"
    slurm_out = OTHERS / f"slurm-pka_{sp}-{jobid}.out"
    sources: list[Path] = [p for p in (log_lammps, slurm_out) if p.exists()]
    if not sources:
        return None, meta

    tables = [parse_step_time(p) for p in sources]
    merged = merge_step_time(*tables)
    meta["jobid"] = jobid
    meta["log_files"] = [p.name for p in sources]
    meta["log_step_max"] = merged.step_max
    meta["log_time_max_ps"] = merged.time_max_ps
    meta["extrap_dt_ps"] = float(merged.dt_ps[-1]) if merged.dt_ps.size else float("nan")

    # Verify the log corresponds to this run by comparing the PKA velocity.
    pka_log = None
    for p in sources:
        v = parse_pka_velocity(p)
        if v is not None:
            pka_log = v
            break
    if pka_log is not None:
        with dump_ref.open() as fh:
            in_atoms = False
            for line in fh:
                if line.startswith("ITEM: ATOMS"):
                    in_atoms = True
                    continue
                if in_atoms:
                    parts = line.split()
                    if len(parts) >= 8 and parts[1] == "2":
                        vd = (float(parts[5]), float(parts[6]), float(parts[7]))
                        dv = max(abs(a - b) for a, b in zip(vd, pka_log))
                        meta["pka_match"] = "ok" if dv < 1.0 else f"mismatch_{dv:.2f}"
                        break
    return merged, meta


def compute_timeseries(case: dict, stride: int) -> list[dict]:
    """Calcula N_FP en función del step (y del tiempo físico) para un caso dado."""
    run_dir = MUESTRAS / case["dir"]
    sp3     = case["sp3"]

    print(f"\n[sp3={sp3}] {case['dir']}")
    t0 = time.perf_counter()

    # Referencia: dump en step_pre (step=0)
    ref_candidates = list(run_dir.glob(f"dump.*.{case['step_pre']}"))
    if not ref_candidates:
        raise FileNotFoundError(f"No se encontró dump de referencia (step={case['step_pre']}) en {run_dir}")
    dump_ref = ref_candidates[0]
    ref = read_positions(dump_ref)
    print(f"  Referencia: {dump_ref.name}  ({len(ref.atom_id)} átomos)")

    # Cargar mapping step→time desde el log LAMMPS
    step_time, meta = load_step_time_for_dir(case["dir"], dump_ref)
    if step_time is None:
        print("  [aviso] no hay log asociado → tiempo extrapolado con dt=0.001 ps desde step 0")
    else:
        print(f"  Log: {', '.join(meta['log_files'])}  "
              f"step_max={meta['log_step_max']}  t_max={meta['log_time_max_ps']:.3f} ps  "
              f"PKA-match={meta['pka_match']}  dt_extrap={meta['extrap_dt_ps']:.2e} ps")

    # Dumps de la trayectoria (excluyendo step_pre)
    all_dumps = list_dumps(run_dir, case["step_pre"] + 1, case["step_post"])
    if not all_dumps:
        raise RuntimeError(f"No hay dumps entre step {case['step_pre']+1} y {case['step_post']}")

    if stride > 1:
        selected = all_dumps[::stride]
        if all_dumps[-1] not in selected:
            selected.append(all_dumps[-1])
    else:
        selected = all_dumps

    print(f"  Dumps disponibles: {len(all_dumps)}  →  analizando: {len(selected)} (stride={stride})")

    frames = []
    for step, p in selected:
        try:
            frames.append(read_positions(p))
        except Exception as e:
            print(f"    [advertencia] no se pudo leer {p.name}: {e}")

    results = wigner_seitz_trajectory(ref, frames)

    nfp_max   = max(r["n_frenkel_pairs"] for r in results)
    nfp_final = results[-1]["n_frenkel_pairs"]

    dt = time.perf_counter() - t0
    print(f"  N_FP_max={nfp_max}  N_FP_final={nfp_final}  ratio={nfp_final/nfp_max:.3f}  [{dt:.1f}s]")

    log_step_max = meta["log_step_max"] if step_time is not None else -1
    rows = []
    for r in results:
        step_i = int(r["timestep"])
        if step_time is not None:
            time_ps = step_time.time_at(step_i)
        else:
            # No log: extrapolate the whole run with dt = 0.001 ps.
            time_ps = (step_i - case["step_pre"]) * 0.001
        rows.append({
            "dir":             case["dir"],
            "sp3":             sp3,
            "E_real_keV":      case["E_real"],
            "step":            step_i,
            "time_ps":         time_ps,
            "time_extrapolated": int(step_i > log_step_max),
            "n_frenkel_pairs": r["n_frenkel_pairs"],
            "n_vacancies":     r["n_vacancies"],
            "n_interstitials": r["n_interstitials"],
        })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set",    type=int, default=1, choices=[1, 2, 3],
                    help="Set de corridas a procesar (1 o 2)")
    ap.add_argument("--stride", type=int, default=1,
                    help="Analizar 1 de cada STRIDE dumps (default=1: todos)")
    ap.add_argument("--out-csv", default=None)
    ap.add_argument("--out-fig", default=None)
    ap.add_argument("--show",   action="store_true")
    args = ap.parse_args()

    cases        = ALL_CASES[args.set]
    sample_labels = SET_LABELS[args.set]
    out_csv = args.out_csv or f"output/frenkel_timeseries_set{args.set}.csv"
    out_fig = args.out_fig or f"output/figures/frenkel_timeseries_set{args.set}.pdf"

    # ── Computación ──────────────────────────────────────────────────────────
    all_rows: list[dict] = []
    for case in cases:
        rows = compute_timeseries(case, stride=args.stride)
        all_rows.extend(rows)

    # Guardar CSV con la serie temporal completa
    out_csv_path = Path(out_csv)
    out_csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["dir", "sp3", "E_real_keV", "step", "time_ps", "time_extrapolated",
                  "n_frenkel_pairs", "n_vacancies", "n_interstitials"]
    with open(out_csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(all_rows)
    print(f"\nSerie temporal guardada: {out_csv_path}")

    # ── Figura ───────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    fig.subplots_adjust(right=0.68)

    for sp3 in ["20", "40", "60"]:
        subset = [r for r in all_rows if r["sp3"] == sp3]
        if not subset:
            continue
        times      = np.array([r["time_ps"] for r in subset])
        nfp        = np.array([r["n_frenkel_pairs"] for r in subset])
        extrap_msk = np.array([r["time_extrapolated"] for r in subset], dtype=bool)

        # Línea continua sobre todo el rango.
        ax.plot(
            times, nfp,
            color=SAMPLE_COLORS[sp3],
            linewidth=1.0,
            label=sample_labels[sp3],
            zorder=3,
        )
        # Marcadores: huecos = puntos con tiempo extrapolado (log no llegó); llenos = exactos.
        if (~extrap_msk).any():
            ax.plot(
                times[~extrap_msk], nfp[~extrap_msk],
                color=SAMPLE_COLORS[sp3],
                marker=SAMPLE_MARKERS[sp3],
                markersize=4,
                linestyle="none",
                markerfacecolor="white",
                markeredgewidth=1.0,
                zorder=4,
            )
        if extrap_msk.any():
            ax.plot(
                times[extrap_msk], nfp[extrap_msk],
                color=SAMPLE_COLORS[sp3],
                marker=SAMPLE_MARKERS[sp3],
                markersize=4,
                linestyle="none",
                markerfacecolor=SAMPLE_COLORS[sp3],
                markeredgewidth=0.0,
                alpha=0.55,
                zorder=4,
            )

        # Marcar el máximo
        idx_max = int(np.argmax(nfp))
        ax.axvline(times[idx_max], color=SAMPLE_COLORS[sp3],
                   linestyle=":", linewidth=0.7, alpha=0.6)

    ax.set_xlabel(r"Tiempo (ps)", labelpad=4)
    ax.set_ylabel(r"$N_{\mathrm{FP}}$  (Wigner-Seitz)", labelpad=4)
    ax.set_title(f"Pares de Frenkel vs tiempo físico — set {args.set}", fontsize=10)
    ax.grid(True, axis="y", alpha=0.25, linestyle=":", linewidth=0.5)
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)

    handles, labels = ax.get_legend_handles_labels()
    ax.legend(
        handles, labels,
        fontsize=9, frameon=False,
        loc="upper left", bbox_to_anchor=(1.02, 1),
        borderaxespad=0, handletextpad=0.5,
    )

    out_fig_path = Path(out_fig)
    out_fig_path.parent.mkdir(parents=True, exist_ok=True)
    for ext, dpi in [("pdf", 300), ("png", 200)]:
        fig.savefig(out_fig_path.with_suffix(f".{ext}"), format=ext,
                    dpi=dpi, bbox_inches="tight")
    print(f"Figura guardada: {out_fig_path.with_suffix('.pdf')} y .png")

    if args.show:
        plt.show()

    plt.close(fig)
    print(f"\nSet {args.set} completado.")


if __name__ == "__main__":
    main()
