"""Coordination number calculation and hybridization analysis.

Used when LAMMPS data files don't carry a precomputed coordination column.
Implemented with cKDTree for O(N log N) performance.

Hybridization definitions (from amorphous carbon literature):
    sp  : linear chains, carbyne-like
    sp² : trigonal planar, graphite-like
    sp³: tetrahedral, diamond-like
    under-coordinated : dangling bonds / vacancies
    over-coordinated   : interstitial-like defects

Elastic modulus estimate (Angus & Hayman, 1988):
    E ∝ (n̄ − 2.4)^2.4
where n̄ is the mean coordination number. Normalized to 1 at n̄=4 (diamond).
"""

from __future__ import annotations

import copy

import numpy as np
from scipy.spatial import cKDTree

from ..core.atoms import AtomicSystem

# Reference: n̄=4 → diamond-like, normalized to 1.0
_E_NORM = (4.0 - 2.4) ** 2.4  # ≈ 2.297


def compute_coordination(
    positions: np.ndarray,
    box_lengths: np.ndarray,
    cutoff: float = 2.064,
) -> np.ndarray:
    """Count neighbors within cutoff for each atom, respecting PBC.

    Parameters
    ----------
    positions : (N, 3) array in Angstrom
    box_lengths : (3,) array [Lx, Ly, Lz]
    cutoff : neighbor cutoff in Å (2.064 Å = first g(r) minimum for a-C)

    Returns
    -------
    coordination : (N,) int array
    """
    pos_w = positions % box_lengths
    tree = cKDTree(pos_w, boxsize=box_lengths)
    neighbor_lists = tree.query_ball_point(pos_w, r=cutoff, workers=-1)
    coordination = np.array([len(nbrs) - 1 for nbrs in neighbor_lists], dtype=int)
    return coordination


def hybridization_stats(coordination: np.ndarray) -> dict:
    """Full hybridization breakdown from a coordination array.

    Returns
    -------
    dict with keys:
        n_atoms, mean_coord,
        sp_count, sp_percent,          (coord = 2)
        sp2_count, sp2_percent,        (coord = 3)
        sp3_count, sp3_percent,        (coord = 4)
        under_count, under_percent,    (coord < 2)
        over_count, over_percent,      (coord > 4)
        defect_count, defect_percent,  (coord < 2 or coord > 4)
        elastic_modulus_rel,           (E / E_diamond, dimensionless)
    """
    n = len(coordination)
    mean_coord = float(coordination.mean())

    sp_c    = int((coordination == 2).sum())
    sp2_c   = int((coordination == 3).sum())
    sp3_c   = int((coordination == 4).sum())
    under_c = int((coordination < 2).sum())
    over_c  = int((coordination > 4).sum())
    defect_c = under_c + over_c

    def pct(x): return 100.0 * x / n

    # Relative elastic modulus (normalized to diamond = 1)
    e_rel = ((mean_coord - 2.4) ** 2.4) / _E_NORM if mean_coord > 2.4 else 0.0

    return {
        "n_atoms":          n,
        "mean_coord":       mean_coord,
        "sp_count":         sp_c,
        "sp_percent":       pct(sp_c),
        "sp2_count":        sp2_c,
        "sp2_percent":      pct(sp2_c),
        "sp3_count":        sp3_c,
        "sp3_percent":      pct(sp3_c),
        "under_count":      under_c,
        "under_percent":    pct(under_c),
        "over_count":       over_c,
        "over_percent":     pct(over_c),
        "defect_count":     defect_c,
        "defect_percent":   pct(defect_c),
        "elastic_modulus_rel": e_rel,
    }


def elastic_modulus_relative(mean_coord: float) -> float:
    """Relative elastic modulus estimate from mean coordination number.

    E_rel = (n̄ − 2.4)^2.4 / (4 − 2.4)^2.4

    Returns 1.0 for diamond-like (n̄=4), 0 for n̄≤2.4.
    Reference: Angus & Hayman (1988); also Fallon et al. (1993).
    """
    if mean_coord <= 2.4:
        return 0.0
    return ((mean_coord - 2.4) ** 2.4) / _E_NORM


def add_coordination(
    frame: AtomicSystem,
    cutoff: float = 2.064,
    overwrite: bool = False,
) -> AtomicSystem:
    """Return a new AtomicSystem with coordination computed from positions.

    Parameters
    ----------
    frame : input AtomicSystem (coordination may be all zeros)
    cutoff : C-C bond cutoff in Å
    overwrite : if False, skip when coordination is already non-zero
    """
    if not overwrite and frame.coordination.any():
        return frame

    coord = compute_coordination(frame.positions, frame.box_lengths, cutoff)
    new_frame = copy.copy(frame)
    object.__setattr__(new_frame, "coordination", coord)
    return new_frame
