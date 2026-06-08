#!/usr/bin/env python3
"""First-look exploration of MultiSOM cluster assignments.

Reads the 7 *_distool dumps emitted by MultiSOM (each carries a `layer_1`
column with the cluster id per atom) and produces:

  1. Cluster physical labelling (feature means + histograms + q4-q6 scatter)
  2. Cluster population evolution across snapshots
  3. Spatial 2D projections coloured by cluster
  4. Atom-by-atom transition matrices between consecutive snapshots

Outputs land in `output/20kev_sp3_20/multisom_explore/`.

Usage
-----
    python scripts/multisom_explore.py
    python scripts/multisom_explore.py --max-points 30000  # scatter density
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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from ac_analyzer.visualization.plots import PublicationStyle, save_figure


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("multisom_explore")


def discover_snapshots(input_dir: Path, dt_fs: float = 1.0
                       ) -> list[tuple[str, str, float, str]]:
    """Auto-discover dumps in `input_dir`. Returns list of
    (label, file_name, time_ps, phase) sorted by (phase, step).
    """
    items = []
    for p in input_dir.glob("dump.*"):
        if not p.is_file():
            continue
        m = re.search(r"\.(\d+)$", p.name)
        if not m:
            continue
        step = int(m.group(1))
        phase = ("ballistic" if "ballistic" in p.name
                 else "relax" if "relax" in p.name
                 else "other")
        phase_rank = {"ballistic": 0, "relax": 1, "other": 2}[phase]
        time_ps = step * dt_fs * 1e-3
        short = "ball" if phase == "ballistic" else (
                "relax" if phase == "relax" else phase)
        label = f"{short} {time_ps:g} ps"
        items.append((phase_rank, step, label, p.name, time_ps, phase))
    items.sort(key=lambda x: (x[0], x[1]))
    # Disambiguate duplicate labels (e.g. ball 20 ps and relax 20 ps both
    # produce "20 ps" so the short-form prefix above already does that).
    return [(lbl, fn, t, ph) for _, _, lbl, fn, t, ph in items]

# Distinct, readable cluster colours (extend if N > 6)
CLUSTER_COLORS = ["#3498DB", "#E74C3C", "#2ECC71", "#F39C12",
                  "#9B59B6", "#1ABC9C"]


# ---------------------------------------------------------------------------
# Dump parsing (MultiSOM-style LAMMPS dump with ITEM: ATOMS ...)
# ---------------------------------------------------------------------------

def read_distool_dump(path: Path) -> tuple[pd.DataFrame, np.ndarray]:
    """Parse a MultiSOM-style dump. Returns (dataframe, box_lengths)."""
    with path.open() as fh:
        header = [next(fh) for _ in range(9)]
    bounds = np.array([list(map(float, ln.split())) for ln in header[5:8]])
    box_lengths = bounds[:, 1] - bounds[:, 0]
    columns = header[8].split()[2:]  # drop 'ITEM:' and 'ATOMS'

    df = pd.read_csv(path, sep=r"\s+", skiprows=9, names=columns, engine="c")
    return df, box_lengths


# ---------------------------------------------------------------------------
# 1) Cluster physical labelling
# ---------------------------------------------------------------------------

def cluster_feature_table(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Per-cluster summary statistics (mean, std, count, fraction)."""
    grp = df.groupby("layer_1")
    table = grp[features].agg(["mean", "std"])
    table.columns = [f"{f}_{s}" for f, s in table.columns]
    table["n_atoms"] = grp.size()
    table["fraction"] = table["n_atoms"] / len(df)
    table = table.reset_index()
    return table


def plot_feature_histograms(df: pd.DataFrame, features: list[str],
                            out: Path, formats):
    """One row per feature, overlay histograms per cluster."""
    clusters = sorted(df["layer_1"].unique())
    fig, axes = plt.subplots(len(features), 1,
                             figsize=(7.0, 2.0 * len(features)),
                             constrained_layout=True, sharex=False)
    if len(features) == 1:
        axes = [axes]

    for ax, feat in zip(axes, features):
        for c in clusters:
            vals = df.loc[df["layer_1"] == c, feat].to_numpy()
            color = CLUSTER_COLORS[c % len(CLUSTER_COLORS)]
            if feat == "coord":
                vmin, vmax = int(df[feat].min()), int(df[feat].max())
                bins = np.arange(vmin, vmax + 2) - 0.5
            else:
                bins = 60
            ax.hist(vals, bins=bins, density=True, histtype="step",
                    color=color, lw=1.3, label=f"cluster {c}")
        ax.set_xlabel(feat)
        ax.set_ylabel("density")
        ax.legend(fontsize=8, frameon=False)

    fig.suptitle("Feature distributions per SOM cluster — reference dump",
                 fontsize=12)
    save_figure(fig, out / "cluster_feature_histograms", formats=formats)
    plt.close(fig)


def plot_feature_pair_scatter(df: pd.DataFrame, out: Path, formats,
                              max_points: int,
                              xcol: str, ycol: str,
                              title: str, filename: str):
    """Generic scatter of two features coloured by cluster."""
    fig, ax = plt.subplots(figsize=(5.5, 4.5), constrained_layout=True)
    clusters = sorted(df["layer_1"].unique())
    per_c = max(max_points // max(len(clusters), 1), 200)
    rng = np.random.default_rng(7)
    for c in clusters:
        sub = df[df["layer_1"] == c]
        if len(sub) > per_c:
            sub = sub.iloc[rng.choice(len(sub), per_c, replace=False)]
        color = CLUSTER_COLORS[c % len(CLUSTER_COLORS)]
        ax.scatter(sub[xcol], sub[ycol], s=2, alpha=0.4,
                   color=color, rasterized=True,
                   label=f"cluster {c} (n={(df['layer_1'] == c).sum()})")
    ax.set_xlabel(xcol)
    ax.set_ylabel(ycol)
    ax.set_title(title)
    leg = ax.legend(fontsize=8, frameon=True, loc="best", markerscale=2)
    leg.get_frame().set_alpha(0.85)
    save_figure(fig, out / filename, formats=formats)
    plt.close(fig)


def plot_q4_q6_scatter(df: pd.DataFrame, out: Path, formats,
                       max_points: int):
    """q4_avg vs q6_avg, colour-coded by cluster."""
    fig, ax = plt.subplots(figsize=(5.5, 4.5), constrained_layout=True)
    clusters = sorted(df["layer_1"].unique())
    # subsample evenly across clusters so each is visible
    per_c = max(max_points // max(len(clusters), 1), 200)
    rng = np.random.default_rng(7)
    for c in clusters:
        sub = df[df["layer_1"] == c]
        if len(sub) > per_c:
            sub = sub.iloc[rng.choice(len(sub), per_c, replace=False)]
        color = CLUSTER_COLORS[c % len(CLUSTER_COLORS)]
        ax.scatter(sub["q4_avg"], sub["q6_avg"], s=2, alpha=0.4,
                   color=color, rasterized=True,
                   label=f"cluster {c} (n={(df['layer_1'] == c).sum()})")
    # Reference markers: ideal sp³ (diamond) and sp² (graphite) Lechner-Dellago
    ax.scatter([0.508], [0.629], marker="D", color="black", s=70,
               edgecolor="white", lw=1.0, zorder=10, label="ideal sp³ (diamond)")
    ax.scatter([0.097], [0.485], marker="s", color="black", s=70,
               edgecolor="white", lw=1.0, zorder=10, label="ideal sp² (graphite)")
    ax.set_xlabel(r"$\bar q_4$")
    ax.set_ylabel(r"$\bar q_6$")
    ax.set_title("Steinhardt fingerprint per cluster")
    leg = ax.legend(fontsize=8, frameon=True, loc="best", markerscale=2)
    leg.get_frame().set_alpha(0.85)
    save_figure(fig, out / "cluster_q4_q6_scatter", formats=formats)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 2) Population evolution
# ---------------------------------------------------------------------------

def population_table(snapshots: list[dict]) -> pd.DataFrame:
    rows = []
    for snap in snapshots:
        counts = snap["df"]["layer_1"].value_counts().sort_index()
        for c, n in counts.items():
            rows.append({"snapshot": snap["label"],
                         "time_ps": snap["time_ps"],
                         "phase": snap["phase"],
                         "cluster": int(c),
                         "count": int(n),
                         "fraction": float(n) / len(snap["df"])})
    return pd.DataFrame(rows)


def plot_population_evolution(pop: pd.DataFrame, out: Path, formats):
    pivot = pop.pivot_table(index="snapshot", columns="cluster",
                            values="fraction", aggfunc="sum")
    # Preserve snapshot order from input
    pivot = pivot.loc[pop["snapshot"].drop_duplicates().tolist()]

    fig, (ax_bar, ax_stk) = plt.subplots(1, 2, figsize=(11.0, 4.0),
                                         constrained_layout=True)
    clusters = sorted(pop["cluster"].unique())
    colors = [CLUSTER_COLORS[c % len(CLUSTER_COLORS)] for c in clusters]

    # Grouped bar chart
    x = np.arange(len(pivot.index))
    w = 0.8 / len(clusters)
    for i, c in enumerate(clusters):
        offset = (i - (len(clusters) - 1) / 2) * w
        ax_bar.bar(x + offset, pivot[c].to_numpy() * 100, w,
                   color=colors[i], label=f"cluster {c}",
                   edgecolor="black", lw=0.3)
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(pivot.index, rotation=20, ha="right")
    ax_bar.set_ylabel("Fraction of atoms (%)")
    ax_bar.set_title("Cluster populations per snapshot")
    ax_bar.legend(fontsize=8, ncol=2)
    ax_bar.grid(True, axis="y", ls=":", lw=0.4, alpha=0.4)

    # Stacked area for the time-ordered view
    ax_stk.stackplot(x, [pivot[c].to_numpy() * 100 for c in clusters],
                     colors=colors,
                     labels=[f"cluster {c}" for c in clusters], alpha=0.85)
    ax_stk.set_xticks(x)
    ax_stk.set_xticklabels(pivot.index, rotation=20, ha="right")
    ax_stk.set_ylabel("Fraction of atoms (%)")
    ax_stk.set_ylim(0, 100)
    ax_stk.set_title("Cluster populations — stacked")
    ax_stk.legend(fontsize=8, loc="upper right")

    save_figure(fig, out / "population_evolution", formats=formats)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 3) Spatial projections
# ---------------------------------------------------------------------------

def plot_spatial_projections(snap: dict, out: Path, formats,
                             max_points: int):
    df = snap["df"]
    box = snap["box"]
    clusters = sorted(df["layer_1"].unique())
    rng = np.random.default_rng(13)
    per_c = max(max_points // max(len(clusters), 1), 500)

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8),
                             constrained_layout=True)
    pairs = [(0, 1, "x", "y"), (0, 2, "x", "z"), (1, 2, "y", "z")]
    cols = ["x", "y", "z"]

    for c in clusters:
        sub = df[df["layer_1"] == c]
        if len(sub) > per_c:
            sub = sub.iloc[rng.choice(len(sub), per_c, replace=False)]
        color = CLUSTER_COLORS[c % len(CLUSTER_COLORS)]
        for ax, (i, j, li, lj) in zip(axes, pairs):
            ax.scatter(sub[cols[i]], sub[cols[j]], s=1.2, alpha=0.35,
                       color=color, rasterized=True,
                       label=f"cluster {c}" if ax is axes[0] else None)

    for ax, (i, j, li, lj) in zip(axes, pairs):
        ax.set_xlim(-box[i] / 2, box[i] / 2)
        ax.set_ylim(-box[j] / 2, box[j] / 2)
        ax.set_aspect("equal")
        ax.set_xlabel(f"{li} (Å)")
        ax.set_ylabel(f"{lj} (Å)")

    axes[0].legend(fontsize=8, markerscale=3, loc="upper left",
                   frameon=True).get_frame().set_alpha(0.85)
    fig.suptitle(f"Spatial cluster map — {snap['label']}", fontsize=12)
    slug = re.sub(r"\W+", "_", snap["label"])
    save_figure(fig, out / f"spatial_{slug}", formats=formats)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 4) Transition matrices
# ---------------------------------------------------------------------------

def transition_matrix(df_prev: pd.DataFrame, df_curr: pd.DataFrame,
                      clusters: list[int]) -> np.ndarray:
    """Row-normalized P(c_t+1 | c_t). Atoms aligned via atom_id."""
    a = df_prev[["id", "layer_1"]].rename(columns={"layer_1": "c_prev"})
    b = df_curr[["id", "layer_1"]].rename(columns={"layer_1": "c_curr"})
    merged = a.merge(b, on="id", how="inner")

    k = len(clusters)
    idx = {c: i for i, c in enumerate(clusters)}
    M = np.zeros((k, k), dtype=np.int64)
    for cp, cc in zip(merged["c_prev"].to_numpy(),
                      merged["c_curr"].to_numpy()):
        M[idx[cp], idx[cc]] += 1

    row_sums = M.sum(axis=1, keepdims=True)
    P = np.where(row_sums > 0, M / np.maximum(row_sums, 1), 0.0)
    return M, P


def plot_transition_matrix(M: np.ndarray, P: np.ndarray,
                           clusters: list[int],
                           label_from: str, label_to: str,
                           out: Path, formats):
    fig, ax = plt.subplots(figsize=(4.6, 4.0), constrained_layout=True)
    im = ax.imshow(P, cmap="viridis", vmin=0.0, vmax=1.0)
    for i in range(len(clusters)):
        for j in range(len(clusters)):
            txt_color = "white" if P[i, j] < 0.5 else "black"
            ax.text(j, i, f"{P[i, j]*100:.1f}%\nn={M[i, j]:,}",
                    ha="center", va="center", color=txt_color, fontsize=8)
    ax.set_xticks(range(len(clusters)))
    ax.set_yticks(range(len(clusters)))
    ax.set_xticklabels([f"c{c}" for c in clusters])
    ax.set_yticklabels([f"c{c}" for c in clusters])
    ax.set_xlabel(f"to ({label_to})")
    ax.set_ylabel(f"from ({label_from})")
    ax.set_title("Row-normalised transition  P(c_to | c_from)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    slug = re.sub(r"\W+", "_", f"{label_from}_to_{label_to}")
    save_figure(fig, out / f"transitions_{slug}", formats=formats)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-dir", type=Path,
                   default=Path("MultiSOM/SOM_data_sp3_20"))
    p.add_argument("--output",    type=Path,
                   default=Path("output/20kev_sp3_20/multisom_explore"))
    p.add_argument("--features",  nargs="+",
                   default=["coord", "q3_avg", "q4_avg", "q6_avg"])
    p.add_argument("--dt-fs", type=float, default=1.0,
                   help="Nominal MD timestep in fs (default 1.0)")
    p.add_argument("--max-points", type=int, default=20000,
                   help="Max points per scatter (subsampled for clarity)")
    p.add_argument("--formats", nargs="+", default=["pdf", "png"])
    return p.parse_args()


def main():
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    PublicationStyle.setup()

    # --- Load all snapshots ------------------------------------------------
    discovered = discover_snapshots(args.input_dir, dt_fs=args.dt_fs)
    if not discovered:
        log.error("No dump files found in %s", args.input_dir); sys.exit(1)
    log.info("Discovered %d snapshot(s) in %s", len(discovered), args.input_dir)

    snapshots = []
    for label, fname, t_ps, phase in discovered:
        path = args.input_dir / fname
        if not path.exists():
            log.warning("missing: %s — skipping", path); continue
        log.info("Loading %s ...", fname)
        t0 = time.perf_counter()
        df, box = read_distool_dump(path)
        log.info("  %d atoms in %.1f s", len(df), time.perf_counter() - t0)
        snapshots.append({"label": label, "file": fname,
                          "time_ps": t_ps, "phase": phase,
                          "df": df, "box": box})

    if not snapshots:
        log.error("No snapshots loaded"); sys.exit(1)

    clusters = sorted(snapshots[0]["df"]["layer_1"].unique())
    log.info("Found %d clusters: %s", len(clusters), clusters)

    # --- 1) Cluster labelling (uses the reference / first snapshot) -------
    ref_df = snapshots[0]["df"]
    feat_table = cluster_feature_table(ref_df, args.features)
    feat_table.insert(0, "snapshot", snapshots[0]["label"])
    feat_table.to_csv(args.output / "cluster_feature_table_reference.csv",
                      index=False, float_format="%.4f")
    log.info("Cluster feature table (reference snapshot):")
    print(feat_table.to_string(index=False, float_format="{:.3f}".format))

    plot_feature_histograms(ref_df, args.features, args.output, args.formats)
    if {"q4_avg", "q6_avg"} <= set(args.features):
        plot_q4_q6_scatter(ref_df, args.output, args.formats, args.max_points)
    elif {"dist_to_ref", "defect_prob"} <= set(args.features):
        plot_feature_pair_scatter(
            ref_df, args.output, args.formats, args.max_points,
            xcol="dist_to_ref", ycol="defect_prob",
            title="SOAP fingerprint per cluster",
            filename="cluster_dist_vs_defprob_scatter",
        )

    # Also dump a per-snapshot feature table (mean only) for cluster drift
    drift_rows = []
    for snap in snapshots:
        means = snap["df"].groupby("layer_1")[args.features].mean()
        for c, row in means.iterrows():
            drift_rows.append({"snapshot": snap["label"],
                               "time_ps": snap["time_ps"],
                               "phase": snap["phase"],
                               "cluster": int(c),
                               **{f: float(row[f]) for f in args.features}})
    pd.DataFrame(drift_rows).to_csv(
        args.output / "cluster_feature_means_by_snapshot.csv",
        index=False, float_format="%.4f")

    # --- 2) Population evolution ------------------------------------------
    pop = population_table(snapshots)
    pop.to_csv(args.output / "population_evolution.csv",
               index=False, float_format="%.4f")
    plot_population_evolution(pop, args.output, args.formats)
    log.info("Population evolution:")
    print(pop.pivot_table(index="snapshot", columns="cluster",
                          values="fraction", aggfunc="sum")
              .loc[[s["label"] for s in snapshots]]
              .to_string(float_format="{:.3f}".format))

    # --- 3) Spatial projections (one figure per snapshot) -----------------
    for snap in snapshots:
        plot_spatial_projections(snap, args.output, args.formats,
                                 args.max_points)

    # --- 4) Transition matrices (consecutive snapshots) -------------------
    log.info("Building transition matrices ...")
    transition_summary = []
    for prev, curr in zip(snapshots[:-1], snapshots[1:]):
        M, P = transition_matrix(prev["df"], curr["df"], clusters)
        plot_transition_matrix(M, P, clusters,
                               prev["label"], curr["label"],
                               args.output, args.formats)
        # Persistence = diagonal of P (atoms that stay in same cluster)
        for i, c in enumerate(clusters):
            transition_summary.append({
                "from": prev["label"], "to": curr["label"],
                "cluster": int(c),
                "persistence": float(P[i, i]),
                "n_started": int(M[i, :].sum()),
                "n_stayed":  int(M[i, i]),
                "n_left":    int(M[i, :].sum() - M[i, i]),
            })
    pd.DataFrame(transition_summary).to_csv(
        args.output / "transition_persistence.csv",
        index=False, float_format="%.4f")

    log.info("Done. Outputs in %s/", args.output)


if __name__ == "__main__":
    main()
