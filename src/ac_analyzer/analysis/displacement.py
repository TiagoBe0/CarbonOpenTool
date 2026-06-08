"""Per-atom displacement analysis between two LAMMPS dumps.

Given a reference dump and one or more later dumps from the same simulation,
compute |Δr| with periodic-boundary minimum image, separate cascade-induced
displacements from thermal noise via histogram-knee detection, and identify
the PKA as the atom with the largest cumulative displacement.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d


# ---------------------------------------------------------------------------
# Fast positions-only reader
# ---------------------------------------------------------------------------

@dataclass
class DumpPositions:
    timestep: int
    box_lengths: np.ndarray   # (3,) Å
    atom_id:  np.ndarray      # (N,) int, sorted ascending
    pos:      np.ndarray      # (N, 3) Å, sorted by atom_id


def read_positions(path: Path | str) -> DumpPositions:
    """Read only id + (x,y,z) from a LAMMPS custom dump, sorted by id.

    Avoids parsing velocity/PE/KE/coord columns to keep memory and CPU low.
    """
    path = Path(path)
    with path.open() as fh:
        head = [next(fh) for _ in range(9)]
    timestep = int(head[1])
    n_atoms  = int(head[3])
    bounds = np.array([list(map(float, ln.split())) for ln in head[5:8]])
    box_lengths = bounds[:, 1] - bounds[:, 0]

    cols = head[8].split()[2:]
    if not {"id", "x", "y", "z"} <= set(cols):
        raise ValueError(f"Dump {path} missing id/x/y/z columns")

    df = pd.read_csv(
        path, sep=r"\s+", skiprows=9, nrows=n_atoms,
        header=None, names=cols, engine="c",
    )
    df = df.sort_values("id", kind="stable").reset_index(drop=True)
    return DumpPositions(
        timestep=timestep,
        box_lengths=box_lengths,
        atom_id=df["id"].to_numpy(np.int64),
        pos=df[["x", "y", "z"]].to_numpy(np.float64),
    )


# ---------------------------------------------------------------------------
# Displacement with PBC minimum image
# ---------------------------------------------------------------------------

def displacements_pbc(ref: DumpPositions, frame: DumpPositions) -> np.ndarray:
    """Δr = r(t) - r(0) with minimum-image convention applied componentwise.

    Returns (N, 3) float array aligned to ref.atom_id ordering.
    """
    if not np.array_equal(ref.atom_id, frame.atom_id):
        raise ValueError("Atom IDs differ between reference and frame")
    if not np.allclose(ref.box_lengths, frame.box_lengths):
        raise ValueError("Box lengths differ — PBC ambiguous")

    L = ref.box_lengths
    dr = frame.pos - ref.pos
    dr -= L * np.round(dr / L)
    return dr


# ---------------------------------------------------------------------------
# Knee detection on log-|Δr| histogram
# ---------------------------------------------------------------------------

@dataclass
class ThresholdResult:
    threshold: float            # Å
    log_centers: np.ndarray     # log10(Å) bin centers
    log_counts:  np.ndarray     # smoothed counts (used for plotting)
    raw_counts:  np.ndarray
    thermal_peak_loc: float     # Å, position of the dominant low-|Δr| peak
    method: str                 # "knee" | "fallback_4sigma"


def auto_threshold(
    dr_mag: np.ndarray,
    log_range: tuple[float, float] = (-2.5, 2.0),
    n_bins: int = 220,
    smooth_sigma: float = 2.0,
) -> ThresholdResult:
    """Locate the first local minimum past the thermal peak in log10(|Δr|).

    Falls back to (mean + 4σ) if no clear knee can be found.
    """
    pos_mag = dr_mag[dr_mag > 0]
    if pos_mag.size == 0:
        return ThresholdResult(0.0, np.array([]), np.array([]), np.array([]), 0.0, "empty")

    log_dr = np.log10(pos_mag)
    edges  = np.linspace(*log_range, n_bins + 1)
    counts, _ = np.histogram(log_dr, bins=edges)
    centers = 0.5 * (edges[:-1] + edges[1:])

    smoothed = gaussian_filter1d(counts.astype(float), sigma=smooth_sigma)

    peak_idx = int(np.argmax(smoothed))
    # First local minimum to the right of the global (thermal) peak.
    knee_idx = -1
    for i in range(peak_idx + 1, n_bins - 1):
        if smoothed[i] < smoothed[i - 1] and smoothed[i] <= smoothed[i + 1]:
            # Demand a noticeable drop from the peak (≥ 10×) to avoid noise dips.
            if smoothed[i] < smoothed[peak_idx] * 0.1:
                knee_idx = i
                break

    if knee_idx > 0:
        threshold = float(10 ** centers[knee_idx])
        method    = "knee"
    else:
        threshold = float(dr_mag.mean() + 4 * dr_mag.std())
        method    = "fallback_4sigma"

    return ThresholdResult(
        threshold=threshold,
        log_centers=centers,
        log_counts=smoothed,
        raw_counts=counts,
        thermal_peak_loc=float(10 ** centers[peak_idx]),
        method=method,
    )


# ---------------------------------------------------------------------------
# PKA identification
# ---------------------------------------------------------------------------

def identify_pka(
    ref: DumpPositions,
    frames: list[DumpPositions],
) -> tuple[int, np.ndarray, float]:
    """Pick the atom with the largest |Δr| across all snapshots.

    Returns (atom_id, initial_position, max_dr).
    """
    max_dr = np.zeros(len(ref.atom_id))
    for frame in frames:
        dr = displacements_pbc(ref, frame)
        mag = np.linalg.norm(dr, axis=1)
        np.maximum(max_dr, mag, out=max_dr)

    idx = int(np.argmax(max_dr))
    return int(ref.atom_id[idx]), ref.pos[idx].copy(), float(max_dr[idx])
