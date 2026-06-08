#!/usr/bin/env python3
"""Complete cascade-damage analysis for the PKA energy sweep.

Data layout (muestras/18_05_corridas):
    {E}kev_sp3_{C}_18_05/dump.ballistic_ac_{E}kev.sp3_{C}.{step}

with E in {10,15,20,25,30} keV and C in {20,40,60} % target sp3.

Per run (one E x C trajectory):
  - full-trajectory kinetics on EVERY frame: hybridization (%sp/sp2/sp3),
    defects, per-atom energies and displaced-atom counts (vs t0 and vs
    previous frame, with auto threshold).
  - full structural descriptors (RDF, ADF, S(k)) on the initial frame, the
    peak-damage frame and the final frame.
  - per-run CSVs and figures.

Across the sweep:
  - a master table indexed by (energy, sp3).
  - regression / correlation statistics (cascade size vs energy, surviving
    damage vs energy, sp3 change vs energy, recovery fraction).
  - cross-sweep figures (scaling curves, heatmaps, kinetics small-multiples).
  - a markdown report highlighting the detected patterns.
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless: safe for long background runs
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ac_analyzer.analysis.adf import adf_from_frame
from ac_analyzer.analysis.coordination import compute_coordination, hybridization_stats
from ac_analyzer.analysis.displacement import DumpPositions, auto_threshold, displacements_pbc
from ac_analyzer.analysis.rdf import rdf_from_frame, running_coordination
from ac_analyzer.analysis.structure_factor import calculate_structure_factor
from ac_analyzer.core.reader import parse_lammps_dump
from ac_analyzer.visualization.plots import PublicationStyle, save_figure

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("analyze_energy_sweep")

ENERGIES = (10, 15, 20, 25, 30)
SP3_LEVELS = (20, 40, 60)
SP3_COLORS = {20: "#000000", 40: "#3498DB", 60: "#E74C3C"}
ENERGY_CMAP = plt.get_cmap("plasma")

# Zoom-in theta windows for the ADF key-frame figures (deg).
ADF_ZOOM_BANDS = ((75.0, 100.0), (110.0, 120.0), (125.0, 150.0))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=ROOT / "muestras" / "18_05_corridas")
    p.add_argument("--output", type=Path, default=ROOT / "output" / "energy_sweep_18_05")
    p.add_argument("--energies", type=int, nargs="+", default=list(ENERGIES))
    p.add_argument("--sp3", type=int, nargs="+", default=list(SP3_LEVELS))
    p.add_argument("--r-max", type=float, default=6.0)
    p.add_argument("--rdf-bins", type=int, default=200)
    p.add_argument("--adf-bins", type=int, default=180)
    p.add_argument("--cutoff", type=float, default=2.064,
                   help="C-C bond cutoff = first g(r) minimum (A).")
    p.add_argument("--dt-fs", type=float, default=1.0)
    p.add_argument("--formats", nargs="+", default=["png", "pdf"])
    p.add_argument("--max-frames", type=int, default=0,
                   help="If >0, evenly subsample at most N frames per run.")
    p.add_argument("--regen-adf-zoom", action="store_true",
                   help="Skip analysis: only rebuild the ADF zoom figures "
                        "from existing static/*_adf.csv for every run dir.")
    p.add_argument("--combined-keyframes", action="store_true",
                   help="Skip analysis: build per-observable figures that "
                        "overlay every energy x keyframe for each --sp3, "
                        "from existing static CSVs.")
    return p.parse_args()


def step_from_name(path: Path) -> int:
    m = re.search(r"\.(\d+)$", path.name)
    return int(m.group(1)) if m else 0


def run_dir(input_dir: Path, energy: int, sp3: int) -> Path:
    return input_dir / f"{energy}kev_sp3_{sp3}_18_05"


def run_dumps(rdir: Path, energy: int, sp3: int) -> list[Path]:
    prefix = f"dump.ballistic_ac_{energy}kev.sp3_{sp3}"
    dumps = [p for p in rdir.glob(f"{prefix}.*") if p.is_file()]
    return sorted(dumps, key=step_from_name)


def subsample(items: list[Path], n: int) -> list[Path]:
    if n <= 0 or len(items) <= n:
        return items
    idx = np.unique(np.linspace(0, len(items) - 1, n).round().astype(int))
    keep = {0, len(items) - 1, *idx.tolist()}
    return [p for i, p in enumerate(items) if i in keep]


def positions_from_frame(frame) -> DumpPositions:
    """Build a DumpPositions (sorted by id) from a parsed AtomicSystem.

    Avoids a second pass over the dump file just to recover x/y/z.
    """
    order = np.argsort(frame.atom_id, kind="stable")
    return DumpPositions(
        timestep=frame.timestep,
        box_lengths=np.asarray(frame.box_lengths, dtype=np.float64),
        atom_id=frame.atom_id[order].astype(np.int64),
        pos=frame.positions[order].astype(np.float64),
    )


def peak_xy(x: np.ndarray, y: np.ndarray, x_min: float | None = None) -> tuple[float, float]:
    mask = np.ones_like(x, dtype=bool)
    if x_min is not None:
        mask &= x >= x_min
    idxs = np.where(mask)[0]
    idx = int(idxs[np.argmax(y[idxs])]) if idxs.size else int(np.argmax(y))
    return float(x[idx]), float(y[idx])


def structural_descriptors(frame, args, static_out: Path, slug: str) -> dict:
    r, g_r, g_err = rdf_from_frame(frame, r_max=args.r_max, n_bins=args.rdf_bins, r_min=0.5)
    n_r = running_coordination(r, g_r, frame.density)
    theta, adf = adf_from_frame(frame, cutoff=args.cutoff, n_bins=args.adf_bins)
    k, s_k = calculate_structure_factor(r, g_r, frame.density, k_max=20.0, n_k=500)

    pd.DataFrame({"r_A": r, "g_r": g_r, "g_r_error": g_err, "n_r": n_r}).to_csv(
        static_out / f"{slug}_rdf.csv", index=False, float_format="%.8f")
    pd.DataFrame({"theta_deg": theta, "adf": adf}).to_csv(
        static_out / f"{slug}_adf.csv", index=False, float_format="%.8f")
    pd.DataFrame({"k_invA": k, "S_k": s_k}).to_csv(
        static_out / f"{slug}_sk.csv", index=False, float_format="%.8f")

    rdf_peak_r, rdf_peak_g = peak_xy(r, g_r)
    adf_peak_t, adf_peak = peak_xy(theta, adf)
    sk_peak_k, sk_peak = peak_xy(k, s_k, x_min=1.0)
    cut_idx = int(np.argmin(np.abs(r - args.cutoff)))
    return {
        "rdf_peak1_r_A": rdf_peak_r,
        "rdf_peak1_g": rdf_peak_g,
        "coordination_at_cutoff": float(n_r[cut_idx]),
        "adf_peak_theta_deg": adf_peak_t,
        "adf_peak_density": adf_peak,
        "sk_peak_k_invA": sk_peak_k,
        "sk_peak": sk_peak,
    }


def analyze_run(args, energy: int, sp3: int):
    rdir = run_dir(args.input, energy, sp3)
    dumps = run_dumps(rdir, energy, sp3)
    if not dumps:
        log.warning("No dumps for %d keV / sp3 %d in %s", energy, sp3, rdir)
        return None
    dumps = subsample(dumps, args.max_frames)

    out = args.output / f"E{energy:02d}_sp3_{sp3}"
    static_out = out / "static"
    static_out.mkdir(parents=True, exist_ok=True)

    log.info("=== %d keV / sp3 %d : %d frames ===", energy, sp3, len(dumps))

    rows: list[dict] = []
    ref_pos = None
    prev_pos = None
    frame_cache: dict[int, object] = {}  # step -> AtomicSystem (key frames only)

    for j, dump in enumerate(dumps):
        t0 = time.perf_counter()
        step = step_from_name(dump)
        frame = parse_lammps_dump(dump, dt_fs=args.dt_fs)

        coord = frame.coordination
        if coord is None or not np.any(coord):
            coord = compute_coordination(frame.positions, frame.box_lengths, cutoff=args.cutoff)
        hs = hybridization_stats(coord)

        pos = positions_from_frame(frame)
        if ref_pos is None:
            ref_pos = pos
            prev_pos = pos

        row = {
            "energy_kev": energy,
            "sp3_target": sp3,
            "frame_index": j,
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
            "max_ke_atom_eV": float(frame.ke_atom.max()),
        }

        try:
            dr_cum = displacements_pbc(ref_pos, pos)
            mag_cum = np.linalg.norm(dr_cum, axis=1)
            thr_cum = auto_threshold(mag_cum)
            m_cum = mag_cum > thr_cum.threshold
            dr_inc = displacements_pbc(prev_pos, pos)
            mag_inc = np.linalg.norm(dr_inc, axis=1)
            thr_inc = auto_threshold(mag_inc)
            m_inc = mag_inc > thr_inc.threshold
            row.update({
                "threshold_cumulative_A": thr_cum.threshold,
                "n_displaced_cumulative": int(m_cum.sum()),
                "max_dr_cumulative_A": float(mag_cum.max()),
                "mean_dr_cumulative_A": float(mag_cum[m_cum].mean()) if m_cum.any() else 0.0,
                "n_displaced_incremental": int(m_inc.sum()),
                "max_dr_incremental_A": float(mag_inc.max()),
            })
        except (ValueError, IndexError) as exc:
            log.warning("displacement failed at step %d: %s", step, exc)
            row.update({
                "threshold_cumulative_A": np.nan,
                "n_displaced_cumulative": np.nan,
                "max_dr_cumulative_A": np.nan,
                "mean_dr_cumulative_A": np.nan,
                "n_displaced_incremental": np.nan,
                "max_dr_incremental_A": np.nan,
            })
        prev_pos = pos
        rows.append(row)

        # keep first / last always; cache others to find peak later cheaply
        if j == 0 or j == len(dumps) - 1:
            frame_cache[step] = frame
        log.info("  [%2d/%2d] step %-6d %.1fs (sp3=%.1f%% disp=%s)",
                 j + 1, len(dumps), step, time.perf_counter() - t0,
                 hs["sp3_percent"], row.get("n_displaced_cumulative"))

    frame_df = pd.DataFrame(rows)
    frame_df.to_csv(out / "frame_summary.csv", index=False, float_format="%.6f")

    # ---- key frames: initial / peak damage / final --------------------------
    disp = frame_df["n_displaced_cumulative"]
    peak_pos = int(disp.fillna(-1).to_numpy().argmax()) if disp.notna().any() else len(frame_df) - 1
    key_indices = sorted({0, peak_pos, len(frame_df) - 1})
    key_labels = {0: "initial", peak_pos: "peak", len(frame_df) - 1: "final"}

    struct_rows = []
    for ki in key_indices:
        step = int(frame_df.iloc[ki]["step"])
        label = key_labels.get(ki, f"idx{ki}")
        frame = frame_cache.get(step)
        if frame is None:
            frame = parse_lammps_dump(dumps[ki], dt_fs=args.dt_fs)
        slug = f"{label}_step{step:06d}"
        desc = structural_descriptors(frame, args, static_out, slug)
        desc.update({
            "label": label,
            "frame_index": ki,
            "step": step,
            "time_ps": float(frame_df.iloc[ki]["time_ps"]),
            "sp3_percent": float(frame_df.iloc[ki]["sp3_percent"]),
        })
        struct_rows.append(desc)
    struct_df = pd.DataFrame(struct_rows)
    struct_df.to_csv(out / "structural_keyframes.csv", index=False, float_format="%.6f")

    _plot_run(energy, sp3, frame_df, struct_df, out, static_out, args.formats)

    summary = _run_summary(energy, sp3, frame_df, struct_df)
    return frame_df, summary


def _adf_zoom_figures(static_out: Path, tag: str, out: Path, formats) -> None:
    """One ADF key-frame figure per zoom window, y-autoscaled to the band."""
    files = sorted(static_out.glob("*_adf.csv"))
    if not files:
        return
    cmap = plt.get_cmap("viridis")
    curves = [(f.name.split("_step")[0], pd.read_csv(f)) for f in files]
    for lo, hi in ADF_ZOOM_BANDS:
        fig, ax = plt.subplots(figsize=(5.4, 3.4), constrained_layout=True)
        ymax = 0.0
        for i, (lbl, d) in enumerate(curves):
            m = (d["theta_deg"] >= lo) & (d["theta_deg"] <= hi)
            ax.plot(d["theta_deg"], d["adf"], lw=1.4,
                    color=cmap(0.15 + 0.7 * i / max(len(curves) - 1, 1)), label=lbl)
            if m.any():
                ymax = max(ymax, float(d.loc[m, "adf"].max()))
        ax.set_xlim(lo, hi)
        if ymax > 0:
            ax.set_ylim(0, ymax * 1.08)
        ax.set_xlabel("theta (deg)"); ax.set_ylabel("densidad de prob.")
        ax.set_title(f"ADF zoom {lo:g}-{hi:g} deg - {tag}")
        ax.legend(fontsize=8)
        save_figure(fig, out / f"adf_keyframes_zoom_{lo:g}_{hi:g}",
                    formats=formats)
        plt.close(fig)


KEYFRAME_STYLE = {"initial": ":", "peak": "--", "final": "-"}


def combined_keyframe_figures(args, sp3: int) -> None:
    """One figure per observable overlaying every energy x keyframe for a sp3.

    Color encodes PKA energy; line style encodes the keyframe
    (initial=dotted, peak=dashed, final=solid).
    """
    from matplotlib.lines import Line2D

    energies = sorted(args.energies)
    out = args.output / f"combined_sp3_{sp3}"
    out.mkdir(parents=True, exist_ok=True)

    lo_e, hi_e = min(energies), max(energies)
    norm = plt.Normalize(lo_e, hi_e if hi_e > lo_e else lo_e + 1)

    specs = [
        ("rdf", "r_A", "g_r", "r (A)", "g(r)", None, "combined_rdf_keyframes"),
        ("sk", "k_invA", "S_k", "k (1/A)", "S(k)", None, "combined_sk_keyframes"),
        ("adf", "theta_deg", "adf", "theta (deg)", "densidad de prob.", None,
         "combined_adf_keyframes"),
    ]
    for lo, hi in ADF_ZOOM_BANDS:
        specs.append(("adf", "theta_deg", "adf", "theta (deg)",
                      "densidad de prob.", (lo, hi),
                      f"combined_adf_keyframes_zoom_{lo:g}_{hi:g}"))

    for kind, xcol, ycol, xlab, ylab, xlim, fname in specs:
        fig, ax = plt.subplots(figsize=(6.4, 4.0), constrained_layout=True)
        ymax = -np.inf
        ymin = np.inf
        n_plotted = 0
        for e in energies:
            static = args.output / f"E{e:02d}_sp3_{sp3}" / "static"
            color = ENERGY_CMAP(norm(e))
            for label, style in KEYFRAME_STYLE.items():
                hits = sorted(static.glob(f"{label}_step*_{kind}.csv"))
                if not hits:
                    continue
                d = pd.read_csv(hits[0])
                ax.plot(d[xcol], d[ycol], color=color, ls=style, lw=1.3,
                        alpha=0.9)
                n_plotted += 1
                if xlim is not None:
                    m = (d[xcol] >= xlim[0]) & (d[xcol] <= xlim[1])
                    if m.any():
                        ymax = max(ymax, float(d.loc[m, ycol].max()))
                        ymin = min(ymin, float(d.loc[m, ycol].min()))
        if n_plotted == 0:
            plt.close(fig)
            log.warning("No %s data for sp3 %d (%s)", kind, sp3, fname)
            continue
        if xlim is not None:
            ax.set_xlim(*xlim)
            if np.isfinite(ymin) and np.isfinite(ymax) and ymax > ymin:
                pad = 0.06 * (ymax - ymin)
                ax.set_ylim(ymin - pad, ymax + pad)
        ax.set_xlabel(xlab); ax.set_ylabel(ylab)
        ax.set_title(f"{kind.upper()} - sp3 {sp3}% - todas las energias "
                     f"(inicial/pico/final)")

        e_handles = [Line2D([0], [0], color=ENERGY_CMAP(norm(e)), lw=2.4,
                            label=f"{e} keV") for e in energies]
        k_handles = [Line2D([0], [0], color="#555555", ls=s, lw=1.8,
                            label=lbl) for lbl, s in KEYFRAME_STYLE.items()]
        leg1 = ax.legend(handles=e_handles, title="energia PKA",
                         fontsize=8, loc="upper right")
        ax.add_artist(leg1)
        ax.legend(handles=k_handles, title="frame", fontsize=8,
                  loc="lower right")
        save_figure(fig, out / fname, formats=args.formats)
        plt.close(fig)
        log.info("combined %s -> %s", kind, out / fname)


def _plot_run(energy, sp3, fdf, sdf, out, static_out, formats):
    col = SP3_COLORS.get(sp3, "#444444")
    tag = f"{energy} keV / {sp3}% sp3"

    fig, ax = plt.subplots(figsize=(5.4, 3.4), constrained_layout=True)
    ax.plot(fdf["time_ps"], fdf["n_displaced_cumulative"], "-o", ms=3, lw=1.2,
            color=col, label="vs t0 (acumulado)")
    ax.plot(fdf["time_ps"], fdf["n_displaced_incremental"], "-s", ms=3, lw=1.0,
            color="#888888", label="vs frame previo")
    ax.set_xlabel("tiempo (ps)"); ax.set_ylabel("atomos desplazados")
    ax.set_title(f"Cinetica de cascada - {tag}"); ax.legend(fontsize=8)
    save_figure(fig, out / "displacement_kinetics", formats=formats); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.4, 3.4), constrained_layout=True)
    for c, lbl in (("sp_percent", "sp"), ("sp2_percent", "sp2"),
                   ("sp3_percent", "sp3"), ("defect_percent", "defectos")):
        ax.plot(fdf["time_ps"], fdf[c], "-o", ms=3, lw=1.1, label=lbl)
    ax.set_xlabel("tiempo (ps)"); ax.set_ylabel("atomos (%)")
    ax.set_title(f"Evolucion de hibridacion - {tag}"); ax.legend(fontsize=8)
    save_figure(fig, out / "hybridization_kinetics", formats=formats); plt.close(fig)

    cmap = plt.get_cmap("viridis")
    for kind, xcol, ycol, xlab, ylab in (
        ("rdf", "r_A", "g_r", "r (A)", "g(r)"),
        ("adf", "theta_deg", "adf", "theta (deg)", "densidad de prob."),
        ("sk", "k_invA", "S_k", "k (1/A)", "S(k)"),
    ):
        fig, ax = plt.subplots(figsize=(5.4, 3.4), constrained_layout=True)
        files = sorted(static_out.glob(f"*_{kind}.csv"))
        for i, f in enumerate(files):
            d = pd.read_csv(f)
            lbl = f.name.split("_step")[0]
            ax.plot(d[xcol], d[ycol], lw=1.4,
                    color=cmap(0.15 + 0.7 * i / max(len(files) - 1, 1)), label=lbl)
        ax.set_xlabel(xlab); ax.set_ylabel(ylab)
        ax.set_title(f"{kind.upper()} (inicial/pico/final) - {tag}")
        ax.legend(fontsize=8)
        save_figure(fig, out / f"{kind}_keyframes", formats=formats); plt.close(fig)

    _adf_zoom_figures(static_out, tag, out, formats)


def _run_summary(energy, sp3, fdf, sdf) -> dict:
    init = fdf.iloc[0]
    final = fdf.iloc[-1]
    disp = fdf["n_displaced_cumulative"]
    peak_i = int(disp.fillna(-1).to_numpy().argmax()) if disp.notna().any() else len(fdf) - 1
    peak = fdf.iloc[peak_i]
    peak_disp = float(peak["n_displaced_cumulative"])
    final_disp = float(final["n_displaced_cumulative"])

    def sdesc(label, key):
        sub = sdf[sdf["label"] == label]
        return float(sub[key].iloc[0]) if len(sub) else np.nan

    return {
        "energy_kev": energy,
        "sp3_target": sp3,
        "n_frames": len(fdf),
        "n_atoms": int(init["n_atoms"]),
        "init_sp3_percent": float(init["sp3_percent"]),
        "final_sp3_percent": float(final["sp3_percent"]),
        "delta_sp3_percent": float(final["sp3_percent"] - init["sp3_percent"]),
        "delta_sp2_percent": float(final["sp2_percent"] - init["sp2_percent"]),
        "init_defect_percent": float(init["defect_percent"]),
        "final_defect_percent": float(final["defect_percent"]),
        "max_defect_percent": float(fdf["defect_percent"].max()),
        "peak_n_displaced": peak_disp,
        "peak_time_ps": float(peak["time_ps"]),
        "final_n_displaced": final_disp,
        "recovery_fraction": float((peak_disp - final_disp) / peak_disp) if peak_disp > 0 else np.nan,
        "max_dr_A": float(fdf["max_dr_cumulative_A"].max()),
        "displaced_per_keV_peak": peak_disp / energy,
        "displaced_per_keV_surviving": final_disp / energy,
        "delta_total_pe_eV": float(final["total_pe_eV"] - init["total_pe_eV"]),
        "rdf_peak_r_final_A": sdesc("final", "rdf_peak1_r_A"),
        "rdf_peak_r_init_A": sdesc("initial", "rdf_peak1_r_A"),
        "adf_peak_theta_final_deg": sdesc("final", "adf_peak_theta_deg"),
        "adf_peak_theta_init_deg": sdesc("initial", "adf_peak_theta_deg"),
    }


# ---------------------------------------------------------------------------
# Cross-sweep statistics & figures
# ---------------------------------------------------------------------------

def _fit_linear(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 2:
        return np.nan, np.nan, np.nan
    a, b = np.polyfit(x[ok], y[ok], 1)
    yhat = a * x[ok] + b
    ss_res = np.sum((y[ok] - yhat) ** 2)
    ss_tot = np.sum((y[ok] - y[ok].mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
    return float(a), float(b), float(r2)


def _fit_powerlaw(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    if ok.sum() < 2:
        return np.nan, np.nan
    p, _ = np.polyfit(np.log(x[ok]), np.log(y[ok]), 1)
    return float(p), float(np.exp(_))


def cross_sweep(master: pd.DataFrame, out: Path, formats):
    master = master.sort_values(["sp3_target", "energy_kev"]).reset_index(drop=True)
    master.to_csv(out / "master_summary.csv", index=False, float_format="%.6f")

    # ---- scaling statistics per sp3 level -------------------------------
    stat_rows = []
    for sp3, sub in master.groupby("sp3_target"):
        for metric in ("peak_n_displaced", "final_n_displaced",
                       "delta_sp3_percent", "max_defect_percent",
                       "recovery_fraction"):
            a, b, r2 = _fit_linear(sub["energy_kev"], sub[metric])
            exp, amp = _fit_powerlaw(sub["energy_kev"], sub[metric].abs())
            stat_rows.append({
                "sp3_target": sp3, "metric": metric,
                "lin_slope_per_keV": a, "lin_intercept": b, "lin_R2": r2,
                "power_exponent": exp,
                "corr_pearson": float(sub["energy_kev"].corr(sub[metric])),
            })
    stats = pd.DataFrame(stat_rows)
    stats.to_csv(out / "scaling_statistics.csv", index=False, float_format="%.6f")

    corr = master[[
        "energy_kev", "sp3_target", "peak_n_displaced", "final_n_displaced",
        "recovery_fraction", "delta_sp3_percent", "max_defect_percent",
        "max_dr_A", "delta_total_pe_eV",
    ]].corr()
    corr.to_csv(out / "correlation_matrix.csv", float_format="%.4f")

    _sweep_figures(master, out, formats)
    return master, stats, corr


def _line_per_sp3(master, ycol, ylabel, title, out, formats, fname):
    fig, ax = plt.subplots(figsize=(5.6, 3.6), constrained_layout=True)
    for sp3, sub in master.groupby("sp3_target"):
        sub = sub.sort_values("energy_kev")
        ax.plot(sub["energy_kev"], sub[ycol], "-o", ms=5, lw=1.5,
                color=SP3_COLORS.get(sp3, "#444"), label=f"{sp3}% sp3")
    ax.set_xlabel("energia PKA (keV)"); ax.set_ylabel(ylabel)
    ax.set_title(title); ax.legend(fontsize=8)
    save_figure(fig, out / fname, formats=formats); plt.close(fig)


def _heatmap(master, value, title, out, formats, fname):
    piv = master.pivot(index="sp3_target", columns="energy_kev", values=value)
    fig, ax = plt.subplots(figsize=(5.4, 3.2), constrained_layout=True)
    im = ax.imshow(piv.values, aspect="auto", cmap="magma", origin="lower")
    ax.set_xticks(range(len(piv.columns))); ax.set_xticklabels(piv.columns)
    ax.set_yticks(range(len(piv.index))); ax.set_yticklabels(piv.index)
    ax.set_xlabel("energia PKA (keV)"); ax.set_ylabel("sp3 objetivo (%)")
    ax.set_title(title)
    for i in range(piv.shape[0]):
        for k in range(piv.shape[1]):
            v = piv.values[i, k]
            if np.isfinite(v):
                ax.text(k, i, f"{v:.0f}" if abs(v) >= 10 else f"{v:.2f}",
                        ha="center", va="center", color="w", fontsize=8)
    fig.colorbar(im, ax=ax, shrink=0.85)
    save_figure(fig, out / fname, formats=formats); plt.close(fig)


def _sweep_figures(master, out, formats):
    _line_per_sp3(master, "peak_n_displaced", "atomos desplazados (pico)",
                  "Tamano de cascada (pico) vs energia", out, formats,
                  "cascade_peak_vs_energy")
    _line_per_sp3(master, "final_n_displaced", "atomos desplazados (final)",
                  "Dano residual vs energia", out, formats,
                  "surviving_damage_vs_energy")
    _line_per_sp3(master, "recovery_fraction", "fraccion de recuperacion",
                  "Recuperacion (pico->final) vs energia", out, formats,
                  "recovery_vs_energy")
    _line_per_sp3(master, "delta_sp3_percent", "delta sp3 (final - inicial) [%]",
                  "Cambio de hibridacion sp3 vs energia", out, formats,
                  "delta_sp3_vs_energy")
    _line_per_sp3(master, "max_defect_percent", "defectos maximos (%)",
                  "Pico de defectos vs energia", out, formats,
                  "max_defect_vs_energy")

    for val, title, fname in (
        ("peak_n_displaced", "Cascada pico (atomos)", "heatmap_peak_displaced"),
        ("final_n_displaced", "Dano residual (atomos)", "heatmap_surviving"),
        ("delta_sp3_percent", "Delta sp3 (%)", "heatmap_delta_sp3"),
        ("recovery_fraction", "Fraccion de recuperacion", "heatmap_recovery"),
    ):
        _heatmap(master, val, title, out, formats, fname)


def _md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |",
             "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, r in df.iterrows():
        vals = [f"{v:.3f}" if isinstance(v, float) else str(v) for v in r]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def write_report(master, stats, corr, out: Path):
    lines = ["# Analisis del barrido energetico del PKA (18_05_corridas)", ""]
    lines += [
        "## Cobertura", "",
        f"- Corridas analizadas: {len(master)}",
        f"- Energias: {sorted(master['energy_kev'].unique())} keV",
        f"- Niveles sp3 objetivo: {sorted(master['sp3_target'].unique())} %",
        "- Por frame: hibridacion, defectos, energias, desplazamientos (vs t0 y vs previo).",
        "- Estructura (RDF/ADF/S(k)) en frame inicial, pico de dano y final.", "",
        "## Resumen por corrida", "",
        _md_table(master[[
            "energy_kev", "sp3_target", "delta_sp3_percent",
            "peak_n_displaced", "final_n_displaced", "recovery_fraction",
            "max_defect_percent",
        ]]), "",
        "## Escalamiento con la energia (ajustes por nivel sp3)", "",
        _md_table(stats[stats["metric"].isin(
            ["peak_n_displaced", "final_n_displaced", "delta_sp3_percent"])]
            [["sp3_target", "metric", "lin_slope_per_keV", "lin_R2",
              "power_exponent", "corr_pearson"]]), "",
        "## Patrones detectados", "",
    ]

    obs = []
    for sp3, sub in master.groupby("sp3_target"):
        a, _, r2 = _fit_linear(sub["energy_kev"], sub["peak_n_displaced"])
        exp, _ = _fit_powerlaw(sub["energy_kev"], sub["peak_n_displaced"])
        obs.append(f"- sp3 {sp3}%: cascada pico ~ {a:.0f} atomos/keV "
                   f"(R2={r2:.2f}, exponente potencia={exp:.2f}).")
    rec = master.groupby("sp3_target")["recovery_fraction"].mean()
    most_tol = master.groupby("sp3_target")["final_n_displaced"].mean().idxmin()
    obs.append(f"- Recuperacion media por sp3: " +
               ", ".join(f"{k}%->{v:.2f}" for k, v in rec.items()) + ".")
    obs.append(f"- Menor dano residual promedio: nivel sp3 {most_tol}% "
               "(mayor tolerancia a la radiacion en este barrido).")
    c = corr.loc["energy_kev", "peak_n_displaced"]
    obs.append(f"- Correlacion energia vs cascada pico: r={c:.2f}.")
    lines += obs
    lines += ["", "## Archivos", "",
              "- `master_summary.csv`, `scaling_statistics.csv`, `correlation_matrix.csv`",
              "- Figuras de barrido en este directorio; por corrida en `E{e}_sp3_{c}/`.", ""]
    (out / "sweep_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    PublicationStyle.setup()
    args.output.mkdir(parents=True, exist_ok=True)

    if args.regen_adf_zoom:
        n = 0
        for sp3 in args.sp3:
            for energy in args.energies:
                out = args.output / f"E{energy:02d}_sp3_{sp3}"
                static_out = out / "static"
                if not static_out.is_dir():
                    continue
                _adf_zoom_figures(static_out, f"{energy} keV / {sp3}% sp3",
                                  out, args.formats)
                n += 1
                log.info("ADF zoom regenerated -> %s", out)
        log.info("Done. %d run dirs reprocessed.", n)
        return

    if args.combined_keyframes:
        for sp3 in args.sp3:
            combined_keyframe_figures(args, sp3)
        log.info("Done. Combined figures -> %s", args.output)
        return

    all_frames, summaries = [], []
    for sp3 in args.sp3:
        for energy in args.energies:
            res = analyze_run(args, energy, sp3)
            if res is None:
                continue
            fdf, summ = res
            all_frames.append(fdf)
            summaries.append(summ)
            # incremental persistence so a late crash keeps results
            pd.DataFrame(summaries).to_csv(
                args.output / "master_summary.csv", index=False, float_format="%.6f")

    if not summaries:
        log.error("No runs analyzed.")
        sys.exit(1)

    pd.concat(all_frames, ignore_index=True).to_csv(
        args.output / "global_frame_summary.csv", index=False, float_format="%.6f")
    master = pd.DataFrame(summaries)
    master, stats, corr = cross_sweep(master, args.output, args.formats)
    write_report(master, stats, corr, args.output)
    log.info("Done. Output -> %s", args.output)


if __name__ == "__main__":
    main()
