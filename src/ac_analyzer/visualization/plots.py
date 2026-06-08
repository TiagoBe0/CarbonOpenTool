"""Publication-quality figures for amorphous carbon analysis.

Targets Physical Review B / Nature Materials style:
- Serif font (Times New Roman / DejaVu Serif fallback)
- Vector PDF export at 300 dpi
- Subtle grid, inward ticks, no legend frame
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------

class PublicationStyle:
    SIZES = {
        "single": (4.0, 3.0),
        "double": (8.0, 3.5),
        "wide":   (7.0, 2.5),
        "quad":   (7.0, 6.0),
    }
    COLORS = {
        "data":      "#000000",
        "error":     "#AAAAAA",
        "highlight": "#E74C3C",
        "secondary": "#3498DB",
        "tertiary":  "#2ECC71",
    }

    @staticmethod
    def setup():
        mpl.rcParams.update({
            "font.family":        "serif",
            "font.serif":         ["Times New Roman", "DejaVu Serif", "serif"],
            "font.size":          11,
            "axes.labelsize":     12,
            "axes.titlesize":     13,
            "axes.linewidth":     1.0,
            "axes.grid":          True,
            "axes.grid.axis":     "y",
            "axes.axisbelow":     True,
            "grid.color":         "#CCCCCC",
            "grid.linestyle":     ":",
            "grid.linewidth":     0.5,
            "grid.alpha":         0.4,
            "xtick.labelsize":    11,
            "ytick.labelsize":    11,
            "xtick.direction":    "in",
            "ytick.direction":    "in",
            "xtick.major.size":   4,
            "ytick.major.size":   4,
            "xtick.minor.size":   2,
            "ytick.minor.size":   2,
            "legend.fontsize":    10,
            "legend.frameon":     False,
            "lines.linewidth":    1.5,
            "figure.dpi":         100,
            "savefig.dpi":        300,
            "savefig.bbox":       "tight",
            "savefig.pad_inches": 0.05,
        })


# ---------------------------------------------------------------------------
# Figure factory
# ---------------------------------------------------------------------------

def make_figure(layout: str = "single", nrows: int = 1, ncols: int = 1):
    figsize = PublicationStyle.SIZES.get(layout, PublicationStyle.SIZES["single"])
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, constrained_layout=True)
    return fig, axes


# ---------------------------------------------------------------------------
# RDF plot
# ---------------------------------------------------------------------------

def plot_rdf(
    r: np.ndarray,
    g_r: np.ndarray,
    g_r_err: Optional[np.ndarray] = None,
    *,
    cutoff: float = 2.064,
    label: str = "g(r)",
    title: Optional[str] = None,
    output_path: Optional[Path | str] = None,
    formats: Sequence[str] = ("pdf", "png"),
    ax: Optional[plt.Axes] = None,
) -> plt.Figure:
    """Plot g(r) with optional error band and C-C bond cutoff marker.

    Parameters
    ----------
    r, g_r, g_r_err : arrays from calculate_rdf()
    cutoff : vertical line position (C-C bond cutoff in Å)
    label : legend label for the g(r) curve
    title : optional figure title
    output_path : if provided, saves figure (without extension — appended per format)
    formats : export formats, e.g. ('pdf', 'png')
    ax : existing Axes to draw on (creates new figure if None)
    """
    PublicationStyle.setup()

    if ax is None:
        fig, ax = make_figure("single")
    else:
        fig = ax.get_figure()

    C = PublicationStyle.COLORS

    # Error band
    if g_r_err is not None:
        ax.fill_between(
            r, g_r - g_r_err, g_r + g_r_err,
            alpha=0.25, color=C["secondary"], lw=0,
        )

    # Main curve
    ax.plot(r, g_r, color=C["data"], lw=1.8, label=label)

    # Reference line g(r)=1
    ax.axhline(1.0, color=C["error"], lw=0.8, ls="--", alpha=0.6)

    # Bond cutoff marker
    ax.axvline(
        cutoff, color=C["highlight"], lw=1.0, ls="--", alpha=0.8,
        label=f"C–C cutoff ({cutoff} Å)",
    )

    ax.set_xlabel(r"Distance $r$ (Å)")
    ax.set_ylabel(r"$g(r)$")
    ax.set_xlim(0.0, float(r.max()))
    ax.set_ylim(bottom=0.0)

    if title:
        ax.set_title(title)

    ax.legend(loc="upper right")

    if output_path is not None:
        save_figure(fig, output_path, formats=formats)

    return fig


def plot_rdf_comparison(
    datasets: list[tuple[np.ndarray, np.ndarray, np.ndarray, str]],
    *,
    cutoff: float = 2.064,
    output_path: Optional[Path | str] = None,
    formats: Sequence[str] = ("pdf", "png"),
) -> plt.Figure:
    """Overlay multiple g(r) curves for multi-energy comparison.

    Parameters
    ----------
    datasets : list of (r, g_r, g_r_err, label) tuples
    """
    PublicationStyle.setup()
    fig, ax = make_figure("single")

    palette = [
        PublicationStyle.COLORS["data"],
        PublicationStyle.COLORS["secondary"],
        PublicationStyle.COLORS["highlight"],
        PublicationStyle.COLORS["tertiary"],
    ]

    for (r, g_r, g_r_err, lbl), color in zip(datasets, palette):
        if g_r_err is not None:
            ax.fill_between(r, g_r - g_r_err, g_r + g_r_err, alpha=0.15, color=color, lw=0)
        ax.plot(r, g_r, color=color, lw=1.6, label=lbl)

    ax.axhline(1.0, color="#AAAAAA", lw=0.8, ls="--", alpha=0.6)
    ax.axvline(cutoff, color="#888888", lw=0.8, ls=":", alpha=0.7, label=f"cutoff {cutoff} Å")

    ax.set_xlabel(r"Distance $r$ (Å)")
    ax.set_ylabel(r"$g(r)$")
    ax.set_xlim(0.0)
    ax.set_ylim(bottom=0.0)
    ax.legend(loc="upper right")

    if output_path is not None:
        save_figure(fig, output_path, formats=formats)

    return fig


# ---------------------------------------------------------------------------
# Save helper
# ---------------------------------------------------------------------------

def save_figure(
    fig: plt.Figure,
    output_path: Path | str,
    formats: Sequence[str] = ("pdf", "png"),
) -> list[Path]:
    """Save figure in one or more formats. Returns list of saved paths."""
    output_path = Path(output_path)
    saved = []
    for fmt in formats:
        dest = output_path.with_suffix(f".{fmt}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(dest, format=fmt, dpi=300, bbox_inches="tight", facecolor="white")
        print(f"  Saved: {dest}")
        saved.append(dest)
    return saved
