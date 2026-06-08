#!/usr/bin/env python3
"""Per-atom displacement analysis between dump 0 and later cascade snapshots.

Filters thermal noise via histogram-knee detection on log10(|Δr|) and isolates
the atoms physically involved in the PKA cascade.

Usage
-----
    python scripts/displacement_analysis.py muestras/20kev_sp3_20 \
        --steps 5000 10000 15000 20000 \
        --output output/20kev_sp3_20/displacements
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ac_analyzer.analysis.displacement import (
    DumpPositions,
    auto_threshold,
    displacements_pbc,
    identify_pka,
    read_positions,
)
from ac_analyzer.visualization.plots import PublicationStyle, save_figure

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("displacement_analysis")


# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------

def _new_fig(w: float = 5.0, h: float = 3.4):
    return plt.subplots(figsize=(w, h), constrained_layout=True)


def plot_histogram(
    dr_mag: np.ndarray,
    thr,
    out: Path,
    tag: str,
    slug: str,
    time_ps: float,
    formats,
):
    fig, ax = _new_fig()
    centers_lin = 10 ** thr.log_centers
    ax.bar(thr.log_centers, thr.raw_counts, width=thr.log_centers[1] - thr.log_centers[0],
           color="#BDC3C7", edgecolor="none", alpha=0.55, label="raw")
    ax.plot(thr.log_centers, thr.log_counts, color="#34495E", lw=1.2,
            label="smoothed")
    ax.axvline(np.log10(thr.threshold), color=PublicationStyle.COLORS["highlight"],
               lw=1.4, ls="--",
               label=f"threshold = {thr.threshold:.2f} Å ({thr.method})")
    ax.axvline(np.log10(thr.thermal_peak_loc), color=PublicationStyle.COLORS["secondary"],
               lw=1.0, ls=":", label=f"thermal peak ≈ {thr.thermal_peak_loc:.2f} Å")

    n_disp = int((dr_mag > thr.threshold).sum())
    ax.set_yscale("log")
    ax.set_xlabel(r"$\log_{10}\,|\Delta\mathbf{r}|$  (Å)")
    ax.set_ylabel("Atoms per bin")
    ax.set_title(rf"|Δr| histogram — {tag}, t = {time_ps:.2f} ps  (N$_\mathrm{{disp}}$ = {n_disp})")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_xlim(thr.log_centers[0], thr.log_centers[-1])
    save_figure(fig, out / f"hist_displacement_{slug}", formats=formats)
    plt.close(fig)


def plot_projections(
    ref_pos: np.ndarray,
    dr_mag: np.ndarray,
    threshold: float,
    box_lengths: np.ndarray,
    pka_origin: np.ndarray,
    out: Path,
    tag: str,
    slug: str,
    time_ps: float,
    formats,
):
    mask = dr_mag > threshold
    pts = ref_pos[mask]
    mags = dr_mag[mask]

    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.5), constrained_layout=True)
    pairs = [(0, 1, "x", "y"), (0, 2, "x", "z"), (1, 2, "y", "z")]
    box_half = box_lengths / 2.0
    vmax = np.percentile(mags, 99) if mags.size else 1.0

    sc = None
    for ax, (i, j, li, lj) in zip(axes, pairs):
        sc = ax.scatter(pts[:, i], pts[:, j], c=mags, s=5,
                        cmap="inferno", vmin=threshold, vmax=vmax,
                        rasterized=True, lw=0)
        ax.scatter([pka_origin[i]], [pka_origin[j]],
                   marker="x", color="cyan", s=80, lw=1.5, zorder=10,
                   label="PKA origin")
        ax.set_xlim(-box_half[i], box_half[i])
        ax.set_ylim(-box_half[j], box_half[j])
        ax.set_xlabel(f"{li} (Å)")
        ax.set_ylabel(f"{lj} (Å)")
        ax.set_aspect("equal")
        ax.set_title(f"{li}–{lj}")

    if sc is not None:
        cbar = fig.colorbar(sc, ax=axes, shrink=0.85, pad=0.02)
        cbar.set_label(r"$|\Delta\mathbf{r}|$ (Å)")
    axes[0].legend(loc="upper left", fontsize=8)
    fig.suptitle(rf"Displaced atoms (|Δr| > {threshold:.2f} Å) — {tag}, t = {time_ps:.2f} ps",
                 fontsize=12)

    save_figure(fig, out / f"projections_{slug}", formats=formats)
    plt.close(fig)


def plot_radial(
    ref_pos: np.ndarray,
    dr_mag: np.ndarray,
    threshold: float,
    pka_origin: np.ndarray,
    box_lengths: np.ndarray,
    out: Path,
    tag: str,
    slug: str,
    time_ps: float,
    formats,
):
    mask = dr_mag > threshold
    if mask.sum() < 5:
        log.warning("%s: only %d displaced atoms — skipping radial plot",
                    slug, int(mask.sum()))
        return

    # Distance from PKA origin in the *initial* frame (with PBC).
    delta = ref_pos[mask] - pka_origin
    delta -= box_lengths * np.round(delta / box_lengths)
    r = np.linalg.norm(delta, axis=1)

    r_max = float(np.percentile(r, 99) * 1.05)
    n_bins = 40
    edges = np.linspace(0, r_max, n_bins + 1)
    counts, _ = np.histogram(r, bins=edges)
    centers = 0.5 * (edges[:-1] + edges[1:])
    shell_vol = (4.0 / 3.0) * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    density = counts / shell_vol

    fig, ax = _new_fig()
    ax.plot(centers, density, color=PublicationStyle.COLORS["highlight"],
            lw=1.5, marker="o", ms=3)
    ax.set_xlabel(r"Distance from PKA origin $r$ (Å)")
    ax.set_ylabel(r"Displaced-atom density (Å$^{-3}$)")
    ax.set_title(rf"Cascade radial profile — {tag}, t = {time_ps:.2f} ps")
    ax.set_xlim(0, r_max)
    ax.set_yscale("log")
    save_figure(fig, out / f"radial_{slug}", formats=formats)
    plt.close(fig)


def plot_evolution(
    times: list[float],
    n_disp: list[int],
    max_dr: list[float],
    out: Path,
    tag: str,
    formats,
):
    fig, ax1 = _new_fig(5.5, 3.6)
    color1 = PublicationStyle.COLORS["data"]
    color2 = PublicationStyle.COLORS["highlight"]

    ax1.plot(times, n_disp, marker="o", ms=5, color=color1, lw=1.5,
             label=r"N$_\mathrm{disp}$")
    ax1.set_xlabel(r"Time (ps)")
    ax1.set_ylabel(r"Displaced atoms (count)", color=color1)
    ax1.tick_params(axis="y", labelcolor=color1)
    ax1.grid(True, axis="y", ls=":", lw=0.4, alpha=0.4)

    ax2 = ax1.twinx()
    ax2.plot(times, max_dr, marker="s", ms=5, color=color2, lw=1.5, ls="--",
             label=r"max |Δr|")
    ax2.set_ylabel(r"max $|\Delta\mathbf{r}|$ (Å)", color=color2)
    ax2.tick_params(axis="y", labelcolor=color2)

    fig.suptitle(rf"Cascade growth — {tag}", fontsize=12)
    save_figure(fig, out / "displaced_count_evolution", formats=formats)
    plt.close(fig)


def plot_histogram_overlay(
    snapshots: list[dict],
    out: Path,
    tag: str,
    formats,
    label_prefix: str = "t = ",
    title: str = "Displacement histograms",
    filename: str = "hist_displacement_overlay",
):
    fig, ax = _new_fig(5.5, 3.6)
    cmap = plt.get_cmap("viridis")
    n = len(snapshots)
    for i, s in enumerate(snapshots):
        c = cmap(0.15 + 0.7 * i / max(n - 1, 1))
        ax.plot(s["thr"].log_centers, s["thr"].log_counts,
                color=c, lw=1.4, label=f"{label_prefix}{s['label']}")
        ax.axvline(np.log10(s["thr"].threshold),
                   color=c, lw=0.9, ls="--", alpha=0.7)
    ax.set_yscale("log")
    ax.set_xlabel(r"$\log_{10}\,|\Delta\mathbf{r}|$  (Å)")
    ax.set_ylabel("Atoms per bin")
    ax.set_title(rf"{title} — {tag}")
    ax.legend(loc="upper right", fontsize=8, ncol=1)
    save_figure(fig, out / filename, formats=formats)
    plt.close(fig)


def plot_consecutive_vs_cumulative(
    times: list[float],
    n_cum:  list[int],
    n_inc:  list[int],
    out: Path,
    tag: str,
    formats,
):
    """Bar/line comparison of cumulative-from-t0 vs frame-to-frame N_disp."""
    fig, ax = _new_fig(5.5, 3.6)
    x = np.arange(len(times))
    w = 0.38

    ax.bar(x - w/2, n_cum, w, color=PublicationStyle.COLORS["data"],
           alpha=0.85, label=r"vs. reference (t$_0$)")
    ax.bar(x + w/2, n_inc, w, color=PublicationStyle.COLORS["highlight"],
           alpha=0.85, label="vs. previous snapshot")

    for i, (a, b) in enumerate(zip(n_cum, n_inc)):
        ax.text(i - w/2, a, str(a), ha="center", va="bottom", fontsize=8)
        ax.text(i + w/2, b, str(b), ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels([f"{t:.2f} ps" for t in times])
    ax.set_xlabel("Snapshot time")
    ax.set_ylabel("Displaced atoms (count)")
    ax.set_title(rf"Cumulative vs incremental displacement — {tag}")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(True, axis="y", ls=":", lw=0.4, alpha=0.4)
    save_figure(fig, out / "displaced_consecutive_vs_cumulative",
                formats=formats)
    plt.close(fig)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dump_dir", type=Path,
                   help="Directory containing dump.<prefix>.<step> files")
    p.add_argument("--prefix", type=str, default="dump.ballistic_ac.sp3_20",
                   help="Dump file prefix (default: dump.ballistic_ac.sp3_20)")
    p.add_argument("--ref-prefix", type=str, default=None,
                   help="Prefix for the reference dump (defaults to --prefix). "
                        "Use when the reference dump and the cascade snapshots "
                        "live under different prefixes in the same directory.")
    p.add_argument("--ref-step", type=int, default=0,
                   help="Reference (initial) step (default: 0)")
    p.add_argument("--steps", type=int, nargs="+",
                   default=[5000, 10000, 15000, 20000],
                   help="Snapshot steps to compare against the reference")
    p.add_argument("--extra-prefix", type=str, default=None,
                   help="Optional second dump prefix (e.g. dump.relax_ac.sp3_20) "
                        "whose snapshots are appended to the timeline")
    p.add_argument("--extra-steps", type=int, nargs="+", default=[],
                   help="Steps for --extra-prefix; filenames are tagged with a "
                        "phase slug derived from the prefix")
    p.add_argument("--dt-fs", type=float, default=1.0,
                   help="Nominal MD timestep in fs (used only when --log is absent)")
    p.add_argument("--log", type=Path, default=None,
                   help="Optional LAMMPS log file — physical time per step is read"
                        " from its `Step` & `Time` columns (handles adaptive Δt)")
    p.add_argument("--output", type=Path,
                   default=Path("output/20kev_sp3_20/displacements"))
    p.add_argument("--tag", type=str, default="20 keV PKA, 20% sp³")
    p.add_argument("--formats", nargs="+", default=["pdf", "png"])
    p.add_argument("--manual-threshold", type=float, default=None,
                   help="Override the auto-detected threshold (Å)")
    return p.parse_args()


def _times_from_log(log_path: Path, steps: list[int], dt_fs: float) -> dict[int, float]:
    """Map MD step → physical time (ps) using the log's `Step`/`Time` columns.

    For steps not in the log, extrapolate from the log's last point with Δt = dt_fs.
    """
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from plot_pka_log import parse_lammps_log
    df = parse_lammps_log(log_path)
    lookup = dict(zip(df["Step"].astype(int), df["Time"]))
    last_step = int(df["Step"].astype(int).max())
    last_time = float(df.loc[df["Step"].astype(int) == last_step, "Time"].iloc[0])
    out: dict[int, float] = {}
    for s in steps:
        if s in lookup:
            out[s] = float(lookup[s])
        elif s > last_step:
            out[s] = last_time + (s - last_step) * dt_fs * 1e-3
        else:
            out[s] = s * dt_fs * 1e-3
    return out


def _phase_slug(prefix: str) -> str:
    """Derive a short phase slug from a dump prefix (e.g. dump.relax_ac.sp3_20 → relax)."""
    parts = prefix.split(".")
    for tok in parts:
        for phase in ("ballistic", "relax", "anneal", "quench"):
            if phase in tok:
                return phase
    return "extra"


def main():
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    PublicationStyle.setup()

    ref_prefix = args.ref_prefix or args.prefix
    ref_path = args.dump_dir / f"{ref_prefix}.{args.ref_step}"
    if not ref_path.exists():
        log.error("Reference dump not found: %s", ref_path); sys.exit(1)

    log.info("Reading reference dump %s ...", ref_path.name)
    t0 = time.perf_counter()
    ref = read_positions(ref_path)
    log.info("  %d atoms loaded in %.1f s", ref.atom_id.size, time.perf_counter() - t0)
    log.info("  box lengths: %s Å", np.round(ref.box_lengths, 3).tolist())

    # ── Build snapshot specs (primary prefix + optional extra prefix) ─────
    snapshot_specs: list[dict] = []
    primary_slug = _phase_slug(args.prefix)
    for step in args.steps:
        p = args.dump_dir / f"{args.prefix}.{step}"
        if not p.exists():
            log.warning("missing snapshot, skipping: %s", p); continue
        snapshot_specs.append({
            "prefix": args.prefix, "step": step, "path": p,
            "slug": f"step{step:05d}", "phase": primary_slug,
        })

    if args.extra_prefix:
        extra_slug = _phase_slug(args.extra_prefix)
        for step in args.extra_steps:
            p = args.dump_dir / f"{args.extra_prefix}.{step}"
            if not p.exists():
                log.warning("missing snapshot, skipping: %s", p); continue
            snapshot_specs.append({
                "prefix": args.extra_prefix, "step": step, "path": p,
                "slug": f"{extra_slug}{step:05d}", "phase": extra_slug,
            })

    if not snapshot_specs:
        log.error("No snapshot dumps found"); sys.exit(1)

    # ── Resolve physical times (handles adaptive Δt) ──────────────────────
    primary_steps = [args.ref_step] + [s["step"] for s in snapshot_specs
                                       if s["phase"] == primary_slug]
    if args.log and args.log.exists():
        times_ps = _times_from_log(args.log, primary_steps, args.dt_fs)
        log.info("Times resolved from log %s", args.log.name)
    else:
        times_ps = {s: s * args.dt_fs * 1e-3 for s in primary_steps}

    # Extra-prefix steps: also resolve via the same log if available
    # (the log carries continuous Step→Time across phases for restart-style runs)
    extra_steps_unique = sorted({s["step"] for s in snapshot_specs
                                 if s["phase"] != primary_slug})
    if extra_steps_unique:
        if args.log and args.log.exists():
            times_extra = _times_from_log(args.log, extra_steps_unique, args.dt_fs)
        else:
            # Fall back to extrapolation from last primary snapshot.
            primary_max_step = max(primary_steps)
            primary_max_t = times_ps[primary_max_step]
            times_extra = {
                s: primary_max_t + (s - primary_max_step) * args.dt_fs * 1e-3
                for s in extra_steps_unique
            }
        # Per-spec time lookup uses (phase, step) as key to keep things unique.
    else:
        times_extra = {}

    def _spec_time(spec: dict) -> float:
        if spec["phase"] == primary_slug:
            return times_ps[spec["step"]]
        return times_extra[spec["step"]]

    # Sort snapshots by physical time so plots remain monotonic
    snapshot_specs.sort(key=_spec_time)

    # ── Load snapshots once ────────────────────────────────────────────────
    log.info("Loading %d snapshots ...", len(snapshot_specs))
    frames = []
    for spec in snapshot_specs:
        t = time.perf_counter()
        frames.append(read_positions(spec["path"]))
        log.info("  %s in %.1f s", spec["slug"], time.perf_counter() - t)

    # ── Identify PKA from cumulative max displacement ─────────────────────
    pka_id, pka_origin, pka_max_dr = identify_pka(ref, frames)
    log.info("PKA candidate: atom_id=%d, max|Δr|=%.2f Å, initial pos=%s",
             pka_id, pka_max_dr, np.round(pka_origin, 2).tolist())

    # ── Process each snapshot ─────────────────────────────────────────────
    summary_rows = []
    snapshots_meta = []
    for spec, frame in zip(snapshot_specs, frames):
        step = spec["step"]
        slug = spec["slug"]
        t_ps = _spec_time(spec)
        dr   = displacements_pbc(ref, frame)
        mag  = np.linalg.norm(dr, axis=1)

        thr = auto_threshold(mag)
        threshold = args.manual_threshold if args.manual_threshold else thr.threshold
        if args.manual_threshold:
            thr = thr.__class__(  # rebuild result with manual threshold
                threshold=threshold,
                log_centers=thr.log_centers,
                log_counts=thr.log_counts,
                raw_counts=thr.raw_counts,
                thermal_peak_loc=thr.thermal_peak_loc,
                method="manual",
            )

        mask = mag > threshold
        n_disp = int(mask.sum())
        log.info("%s  step %5d  t=%5.2f ps  thr=%.3f Å (%s)  N_disp=%d  max|Δr|=%.2f Å",
                 spec["phase"], step, t_ps, threshold, thr.method, n_disp, mag.max())

        # CSV: displaced atoms only
        df = pd.DataFrame({
            "atom_id": ref.atom_id[mask],
            "x0": ref.pos[mask, 0], "y0": ref.pos[mask, 1], "z0": ref.pos[mask, 2],
            "xt": frame.pos[mask, 0], "yt": frame.pos[mask, 1], "zt": frame.pos[mask, 2],
            "drx": dr[mask, 0], "dry": dr[mask, 1], "drz": dr[mask, 2],
            "dr_mag": mag[mask],
        }).sort_values("dr_mag", ascending=False)
        csv_path = args.output / f"displaced_atoms_{slug}.csv"
        df.to_csv(csv_path, index=False)
        log.info("  → %s", csv_path)

        # Per-snapshot figures
        plot_histogram(mag, thr, args.output, args.tag, slug, t_ps, args.formats)
        plot_projections(ref.pos, mag, threshold, ref.box_lengths,
                         pka_origin, args.output, args.tag, slug, t_ps, args.formats)
        plot_radial(ref.pos, mag, threshold, pka_origin, ref.box_lengths,
                    args.output, args.tag, slug, t_ps, args.formats)

        summary_rows.append({
            "phase": spec["phase"], "step": step, "slug": slug,
            "time_ps": t_ps, "threshold_A": threshold,
            "method": thr.method, "n_displaced": n_disp,
            "max_dr_A": float(mag.max()),
            "mean_dr_displaced_A": float(mag[mask].mean()) if n_disp else 0.0,
            "thermal_peak_A": thr.thermal_peak_loc,
        })
        snapshots_meta.append({
            "step": step, "slug": slug, "time_ps": t_ps, "thr": thr,
            "label": f"{t_ps:.2f} ps",
        })

    # ── Summary CSV + combined figures ────────────────────────────────────
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(args.output / "summary.csv", index=False)
    print("\n── Cascade summary ──────────────────────────────")
    print(summary.to_string(index=False, float_format="{:.3f}".format))
    print()

    plot_evolution(summary["time_ps"].tolist(),
                   summary["n_displaced"].tolist(),
                   summary["max_dr_A"].tolist(),
                   args.output, args.tag, args.formats)
    plot_histogram_overlay(snapshots_meta, args.output, args.tag, args.formats)

    # ── Consecutive (frame-to-frame) analysis ────────────────────────────
    log.info("Consecutive (frame-to-frame) displacements ...")
    consecutive_meta = []
    consecutive_rows = []
    prev_step, prev_slug, prev_t, prev_frame = (
        args.ref_step, f"step{args.ref_step:05d}", times_ps[args.ref_step], ref,
    )
    for spec, frame in zip(snapshot_specs, frames):
        step = spec["step"]
        slug = spec["slug"]
        t_ps = _spec_time(spec)
        dr = displacements_pbc(prev_frame, frame)
        mag = np.linalg.norm(dr, axis=1)

        thr = auto_threshold(mag)
        threshold = args.manual_threshold if args.manual_threshold else thr.threshold
        if args.manual_threshold:
            thr = thr.__class__(threshold=threshold,
                                log_centers=thr.log_centers,
                                log_counts=thr.log_counts,
                                raw_counts=thr.raw_counts,
                                thermal_peak_loc=thr.thermal_peak_loc,
                                method="manual")

        mask = mag > threshold
        n_inc = int(mask.sum())
        log.info("  Δ %s → %s  (%.2f → %.2f ps)  thr=%.3f Å  N_inc=%d  max=%.2f Å",
                 prev_slug, slug, prev_t, t_ps, threshold, n_inc, mag.max())

        df = pd.DataFrame({
            "atom_id": ref.atom_id[mask],
            "x_prev": prev_frame.pos[mask, 0], "y_prev": prev_frame.pos[mask, 1],
            "z_prev": prev_frame.pos[mask, 2],
            "x_curr": frame.pos[mask, 0], "y_curr": frame.pos[mask, 1],
            "z_curr": frame.pos[mask, 2],
            "drx": dr[mask, 0], "dry": dr[mask, 1], "drz": dr[mask, 2],
            "dr_mag": mag[mask],
        }).sort_values("dr_mag", ascending=False)
        df.to_csv(args.output / f"displaced_consecutive_{prev_slug}_to_{slug}.csv",
                  index=False)

        consecutive_meta.append({
            "step": step, "slug": slug, "time_ps": t_ps, "thr": thr,
            "label": f"{prev_t:.2f} → {t_ps:.2f} ps",
        })
        consecutive_rows.append({
            "phase": spec["phase"],
            "slug_from": prev_slug, "slug_to": slug,
            "step_from": prev_step, "step_to": step,
            "time_from_ps": prev_t, "time_to_ps": t_ps,
            "dt_ps": t_ps - prev_t,
            "threshold_A": threshold, "n_displaced_inc": n_inc,
            "max_dr_inc_A": float(mag.max()),
        })
        prev_step, prev_slug, prev_t, prev_frame = step, slug, t_ps, frame

    pd.DataFrame(consecutive_rows).to_csv(
        args.output / "summary_consecutive.csv", index=False)

    plot_histogram_overlay(consecutive_meta, args.output, args.tag, args.formats,
                           label_prefix="",
                           title="Frame-to-frame displacement histograms",
                           filename="hist_consecutive_overlay")

    plot_consecutive_vs_cumulative(
        times=[r["time_to_ps"] for r in consecutive_rows],
        n_cum=summary["n_displaced"].tolist(),
        n_inc=[r["n_displaced_inc"] for r in consecutive_rows],
        out=args.output, tag=args.tag, formats=args.formats,
    )

    print("── Consecutive (frame-to-frame) summary ─────────")
    print(pd.DataFrame(consecutive_rows).to_string(index=False,
          float_format="{:.3f}".format))
    print()

    # ── PKA card ──────────────────────────────────────────────────────────
    with (args.output / "pka_info.txt").open("w") as fh:
        fh.write(f"PKA atom_id      : {pka_id}\n")
        fh.write(f"PKA initial pos  : {pka_origin.tolist()}\n")
        fh.write(f"PKA max |Δr|     : {pka_max_dr:.4f} Å\n")
        fh.write(f"Box lengths (Å)  : {ref.box_lengths.tolist()}\n")

    log.info("Done. Output → %s", args.output)


if __name__ == "__main__":
    main()
