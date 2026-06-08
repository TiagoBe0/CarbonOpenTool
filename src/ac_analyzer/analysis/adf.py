"""Angular Distribution Function (ADF) for amorphous carbon.

Computes the distribution of bond angles B–A–B for all triplets where A
is the central atom and B are its nearest neighbors (within cutoff).

Key signatures:
    sp³  →  peak near 109.5° (tetrahedral)
    sp²  →  peak near 117–120° (trigonal planar)
    sp   →  peak near 180° (linear chains)

Algorithm: fully vectorized by coordination-number group — no Python loop
over atoms. Groups atoms by their coordination (k=2,3,4,...), stacks their
bond vectors into (n_k, k, 3) arrays, and computes all angle pairs with
batched matrix products.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.spatial import cKDTree

from ..core.atoms import AtomicSystem


def calculate_adf(
    positions: np.ndarray,
    box_lengths: np.ndarray,
    cutoff: float = 2.064,
    n_bins: int = 180,
    atom_types: Optional[np.ndarray] = None,
    type_filter: Optional[int] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute bond angle distribution, fully vectorized.

    Parameters
    ----------
    positions : (N, 3) array in Angstrom
    box_lengths : (3,) array [Lx, Ly, Lz]
    cutoff : neighbor cutoff in Å (use first g(r) minimum)
    n_bins : number of angular bins in [0°, 180°]
    atom_types : (N,) int, required if type_filter is set
    type_filter : if set, only atoms of this type act as central atoms

    Returns
    -------
    theta : (n_bins,) bin centers in degrees
    adf : (n_bins,) normalized probability density (deg⁻¹)
    """
    pos = np.asarray(positions, dtype=float)
    L = np.asarray(box_lengths, dtype=float)
    pos_w = pos % L

    tree = cKDTree(pos_w, boxsize=L)

    # All bonds (i < j) within cutoff — both directions needed for ADF
    pairs = tree.query_pairs(cutoff, output_type="ndarray")  # (n_pairs, 2)

    # Expand to directed bonds: i→j and j→i
    all_i = np.concatenate([pairs[:, 0], pairs[:, 1]])
    all_j = np.concatenate([pairs[:, 1], pairs[:, 0]])

    # Apply central-atom filter
    if type_filter is not None and atom_types is not None:
        center_mask = atom_types[all_i] == type_filter
        all_i = all_i[center_mask]
        all_j = all_j[center_mask]

    # Sort by central atom → contiguous bond blocks per atom
    order = np.argsort(all_i, kind="stable")
    all_i = all_i[order]
    all_j = all_j[order]

    # Minimum-image bond vectors A→B, normalized
    vecs = pos_w[all_j] - pos_w[all_i]
    vecs -= L * np.round(vecs / L)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    valid = norms[:, 0] > 1e-10
    vecs[~valid] = 0.0
    norms = np.where(norms > 1e-10, norms, 1.0)
    unit_vecs = vecs / norms  # (n_bonds, 3)

    # Group atoms by coordination number (number of directed bonds each has)
    unique_atoms, first_occ, counts = np.unique(
        all_i, return_index=True, return_counts=True
    )

    edges = np.linspace(0.0, 180.0, n_bins + 1)
    dtheta = edges[1] - edges[0]
    theta_centers = edges[:-1] + dtheta / 2.0
    hist = np.zeros(n_bins, dtype=np.float64)

    # Process each coordination shell in one vectorized batch
    for k in range(2, 8):
        k_mask = counts == k
        if not k_mask.any():
            continue

        starts = first_occ[k_mask]          # (n_k,)
        n_k = len(starts)

        # Gather bond unit vectors: (n_k, k, 3)
        idx_flat = (starts[:, None] + np.arange(k)[None, :]).ravel()
        uvecs = unit_vecs[idx_flat].reshape(n_k, k, 3)

        # Batch dot products: (n_k, k, k)
        dots = np.einsum("nik,njk->nij", uvecs, uvecs)
        np.clip(dots, -1.0, 1.0, out=dots)

        # Upper triangle → angles for each unique bond pair (i < j)
        ti, tj = np.triu_indices(k, k=1)
        angles_deg = np.degrees(np.arccos(dots[:, ti, tj]))  # (n_k, n_pairs)

        h, _ = np.histogram(angles_deg.ravel(), bins=edges)
        hist += h

    # Normalize to probability density (area = 1)
    total = hist.sum() * dtheta
    adf = hist / total if total > 0 else hist

    return theta_centers, adf


def adf_from_frame(
    frame: AtomicSystem,
    cutoff: float = 2.064,
    n_bins: int = 180,
    type_filter: Optional[int] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Convenience wrapper: compute ADF from an AtomicSystem frame."""
    return calculate_adf(
        positions=frame.positions,
        box_lengths=frame.box_lengths,
        cutoff=cutoff,
        n_bins=n_bins,
        atom_types=frame.atom_type,
        type_filter=type_filter,
    )
