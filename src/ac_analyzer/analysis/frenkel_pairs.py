"""Wigner-Seitz Frenkel pair counting for amorphous carbon.

Generalizes the Wigner-Seitz method to amorphous structures: each atom in the
current frame is assigned to its nearest reference site (using PBC). Sites
with zero occupancy are vacancy-analogues; excess occupancy above 1 counts
interstitial-analogues. By atom conservation, N_vac == N_int == N_FP.

Reference: Stukowski (2010), Modelling Simul. Mater. Sci. Eng. 18 015012.
This is the same algorithm used by OVITO's Wigner-Seitz modifier — it works
for any structure, crystalline or amorphous.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from ..analysis.displacement import DumpPositions


def wigner_seitz_frenkel_pairs(
    ref: DumpPositions,
    frame: DumpPositions,
) -> dict:
    """Count Frenkel-pair analogues via the Wigner-Seitz method.

    Parameters
    ----------
    ref   : reference (pre-cascade) dump
    frame : current (damaged) dump

    Returns
    -------
    dict with:
        n_frenkel_pairs : int — N_vac (== N_int by conservation)
        n_vacancies     : int — reference sites with occupancy == 0
        n_interstitials : int — excess atoms (occupancy > 1 summed)
        occupancy       : ndarray(N_ref,) int
    """
    L = ref.box_lengths

    # Wrap to [0, L) so cKDTree PBC works correctly
    ref_w = ref.pos % L
    cur_w = frame.pos % L

    # Build tree once — caller can cache it for multiple frames
    tree = cKDTree(ref_w, boxsize=L)
    _, nearest = tree.query(cur_w, k=1, workers=-1)

    occupancy = np.bincount(nearest, minlength=len(ref.atom_id))

    n_vac = int((occupancy == 0).sum())
    n_int = int(np.maximum(occupancy - 1, 0).sum())

    return {
        "n_frenkel_pairs": n_vac,
        "n_vacancies":     n_vac,
        "n_interstitials": n_int,
        "occupancy":       occupancy,
    }


def wigner_seitz_trajectory(
    ref: DumpPositions,
    frames: list[DumpPositions],
) -> list[dict]:
    """Apply wigner_seitz_frenkel_pairs to a list of frames, reusing one tree.

    Returns a list of dicts with the same keys as wigner_seitz_frenkel_pairs
    plus 'timestep'.
    """
    L = ref.box_lengths
    ref_w = ref.pos % L
    tree = cKDTree(ref_w, boxsize=L)

    results = []
    for frame in frames:
        cur_w = frame.pos % L
        _, nearest = tree.query(cur_w, k=1, workers=-1)
        occupancy = np.bincount(nearest, minlength=len(ref.atom_id))
        n_vac = int((occupancy == 0).sum())
        n_int = int(np.maximum(occupancy - 1, 0).sum())
        results.append({
            "timestep":        frame.timestep,
            "n_frenkel_pairs": n_vac,
            "n_vacancies":     n_vac,
            "n_interstitials": n_int,
        })
    return results
