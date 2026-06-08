"""Radial Distribution Function g(r) with full PBC support.

Algorithm
---------
1. Wrap positions into [0, L).
2. Build cKDTree with boxsize=L (PBC-aware).
3. query_pairs(r_max) → all unique (i,j) pairs within r_max, O(N log N).
4. Vectorized minimum-image distance computation.
5. Histogram and normalize.

Normalization:
    g(r) = hist_double / (N * rho * 4π r² dr)
where hist_double = 2 × unique_pairs (counting i→j and j→i).
"""

from __future__ import annotations

import warnings
from typing import Optional

import numpy as np
from scipy.spatial import cKDTree

from ..core.atoms import AtomicSystem, Trajectory


def calculate_rdf(
    positions: np.ndarray,
    box_lengths: np.ndarray,
    r_max: float = 6.0,
    n_bins: int = 150,
    r_min: float = 0.5,
    atom_types: Optional[np.ndarray] = None,
    type_filter: Optional[int] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute g(r) with PBC via cKDTree.query_pairs — no Python loops.

    Parameters
    ----------
    positions : (N, 3) array in Angstrom
    box_lengths : (3,) array — [Lx, Ly, Lz] in Angstrom
    r_max : maximum distance for g(r) in Å
    n_bins : number of histogram bins in [r_min, r_max]
    r_min : minimum distance in Å (skips the unphysical region near r=0)
    atom_types : (N,) int, required when type_filter is used
    type_filter : if set, only atoms of this type are used

    Returns
    -------
    r_centers : (n_bins,) bin centers in Å
    g_r : (n_bins,) radial distribution function
    g_r_err : (n_bins,) Poisson 1σ error
    """
    pos = np.asarray(positions, dtype=float)
    L = np.asarray(box_lengths, dtype=float)

    if type_filter is not None and atom_types is not None:
        pos = pos[atom_types == type_filter]

    N = len(pos)
    if N < 2:
        raise ValueError("Need at least 2 atoms to compute g(r)")

    # Minimum-image constraint: r_max < L/2
    r_max_safe = float(np.min(L) / 2.0) - 1e-6
    if r_max > r_max_safe:
        warnings.warn(
            f"r_max reduced from {r_max:.3f} to {r_max_safe:.3f} Å "
            "(minimum-image convention requires r_max < L/2).",
            UserWarning,
            stacklevel=2,
        )
        r_max = r_max_safe

    r_min = max(r_min, 0.0)

    # Wrap into [0, L) — required for cKDTree boxsize
    pos_w = pos % L

    # Build PBC-aware tree
    tree = cKDTree(pos_w, boxsize=L)

    # All unique pairs (i < j) within r_max — O(N log N) in C
    pairs = tree.query_pairs(r_max, output_type="ndarray")  # (n_pairs, 2)

    # Vectorized minimum-image distances
    diffs = pos_w[pairs[:, 1]] - pos_w[pairs[:, 0]]
    diffs -= L * np.round(diffs / L)
    dists = np.linalg.norm(diffs, axis=1)

    # Bin setup: n_bins bins in [r_min, r_max]
    edges = np.linspace(r_min, r_max, n_bins + 1)
    dr = edges[1] - edges[0]
    r_centers = edges[:-1] + dr / 2.0

    # Histogram unique pairs, then multiply by 2 for both directions
    hist, _ = np.histogram(dists, bins=edges)
    hist = hist.astype(float) * 2.0

    # Normalize: g(r) = hist / (N * rho * 4π r² dr)
    volume = float(np.prod(L))
    density = N / volume
    shell_vols = 4.0 * np.pi * r_centers**2 * dr

    g_r = hist / (N * density * shell_vols)
    g_r_err = np.sqrt(np.maximum(hist / 2.0, 1.0)) * 2.0 / (N * density * shell_vols)

    return r_centers, g_r, g_r_err


def rdf_from_frame(
    frame: AtomicSystem,
    r_max: float = 6.0,
    n_bins: int = 150,
    r_min: float = 0.5,
    type_filter: Optional[int] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convenience wrapper: compute g(r) from an AtomicSystem frame."""
    return calculate_rdf(
        positions=frame.positions,
        box_lengths=frame.box_lengths,
        r_max=r_max,
        n_bins=n_bins,
        r_min=r_min,
        atom_types=frame.atom_type,
        type_filter=type_filter,
    )


def running_coordination(
    r: np.ndarray,
    g_r: np.ndarray,
    density: float,
) -> np.ndarray:
    """Compute the running coordination number n(r) from g(r).

    n(r) = 4π ρ ∫₀ʳ g(r') r'² dr'

    The integral is cumulative — n(r_cutoff) gives the mean number of
    neighbors within the cutoff, equivalent to the coordination number.

    Parameters
    ----------
    r : (n_bins,) bin centers in Å
    g_r : (n_bins,) radial distribution function
    density : number density in atoms/Å³

    Returns
    -------
    n_r : (n_bins,) running coordination number
    """
    dr = r[1] - r[0]
    integrand = g_r * r**2
    n_r = 4.0 * np.pi * density * np.cumsum(integrand) * dr
    return n_r


def rdf_averaged(
    trajectory: Trajectory,
    r_max: float = 6.0,
    n_bins: int = 150,
    r_min: float = 0.5,
    type_filter: Optional[int] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Average g(r) over all frames in a Trajectory.

    Returns
    -------
    r_centers, g_r_mean, g_r_std
    """
    all_g = []
    r_ref = None

    for frame in trajectory:
        r, g, _ = rdf_from_frame(
            frame, r_max=r_max, n_bins=n_bins, r_min=r_min, type_filter=type_filter
        )
        if r_ref is None:
            r_ref = r
        all_g.append(g)

    g_array = np.array(all_g)
    return r_ref, g_array.mean(axis=0), g_array.std(axis=0)
