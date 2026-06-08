"""Explicit bond and angle enumeration for amorphous carbon.

Where `adf.py` aggregates triplets into a P(θ) histogram, this module exposes
the raw bonds and angles so downstream code can compute per-atom features
(mean bond length, angular spread, hybridisation fingerprint), inspect local
environments, or feed bonded data into clustering / ML pipelines.

All routines respect PBC via cKDTree's ``boxsize`` (positions are wrapped to
``[0, L)`` first) and minimum-image bond vectors. They are fully vectorised:
no Python loop runs over atoms.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from ..core.atoms import AtomicSystem


# ---------------------------------------------------------------------------
# Public dataclasses
# ---------------------------------------------------------------------------

@dataclass
class Bonds:
    """All unique bonds (i < j) within `cutoff`.

    Arrays are aligned; M is the number of bonds in the frame.
    """
    i:   np.ndarray   # (M,) int64, atom_id of endpoint A
    j:   np.ndarray   # (M,) int64, atom_id of endpoint B  (j > i in id space)
    vec: np.ndarray   # (M, 3) float64, minimum-image vector r_j − r_i (Å)
    r:   np.ndarray   # (M,)   float64, |vec| (Å)

    @property
    def n_bonds(self) -> int:
        return int(self.i.size)


@dataclass
class Angles:
    """All bond angles j–apex–k with apex = central atom.

    Each unordered pair (j, k) is enumerated once per apex (j < k in array
    index, after sorting bond vectors by neighbour atom id). K is the total
    number of angles.
    """
    apex:  np.ndarray   # (K,) int64, atom_id of the apex (central) atom
    j:     np.ndarray   # (K,) int64, atom_id of one neighbour
    k:     np.ndarray   # (K,) int64, atom_id of the other neighbour
    theta: np.ndarray   # (K,) float64, angle j-apex-k in degrees

    @property
    def n_angles(self) -> int:
        return int(self.apex.size)


# ---------------------------------------------------------------------------
# Core enumeration
# ---------------------------------------------------------------------------

def _neighbour_pairs(positions: np.ndarray, box_lengths: np.ndarray,
                     cutoff: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (pairs, pos_w, L) for an unordered pair listing within cutoff.

    `pairs` is (n_pairs, 2) of array indices (not atom_ids), with pairs[:,0]
    < pairs[:,1]. Self-pairs and i>j duplicates are excluded by query_pairs.
    """
    pos = np.asarray(positions, dtype=np.float64)
    L = np.asarray(box_lengths, dtype=np.float64)
    pos_w = pos % L
    tree = cKDTree(pos_w, boxsize=L)
    pairs = tree.query_pairs(cutoff, output_type="ndarray")
    return pairs, pos_w, L


def compute_bonds(frame: AtomicSystem, cutoff: float = 2.064) -> Bonds:
    """Enumerate all unique bonds (each once) within cutoff.

    Returned atom_ids come from ``frame.atom_id`` so they are stable across
    snapshots when ids are preserved.
    """
    pairs, pos_w, L = _neighbour_pairs(frame.positions, frame.box_lengths,
                                       cutoff)
    if pairs.size == 0:
        return Bonds(
            i=np.empty(0, np.int64), j=np.empty(0, np.int64),
            vec=np.empty((0, 3), np.float64), r=np.empty(0, np.float64),
        )

    ia = pairs[:, 0]
    ib = pairs[:, 1]
    vec = pos_w[ib] - pos_w[ia]
    vec -= L * np.round(vec / L)
    r = np.linalg.norm(vec, axis=1)

    atom_id = frame.atom_id.astype(np.int64, copy=False)
    return Bonds(
        i=atom_id[ia], j=atom_id[ib],
        vec=vec.astype(np.float64, copy=False),
        r=r.astype(np.float64, copy=False),
    )


def compute_angles(frame: AtomicSystem,
                   cutoff: float = 2.064) -> Angles:
    """Enumerate all bond angles j-apex-k around every atom (j<k per apex).

    This is the per-triplet equivalent of the ADF aggregation in
    :mod:`ac_analyzer.analysis.adf`. Each unordered neighbour pair (j, k)
    around an apex is recorded once.
    """
    pairs, pos_w, L = _neighbour_pairs(frame.positions, frame.box_lengths,
                                       cutoff)
    if pairs.size == 0:
        return Angles(
            apex=np.empty(0, np.int64), j=np.empty(0, np.int64),
            k=np.empty(0, np.int64), theta=np.empty(0, np.float64),
        )

    # Expand to directed bonds  apex→neighbour: each undirected (a,b) → (a,b)+(b,a)
    apex_idx = np.concatenate([pairs[:, 0], pairs[:, 1]])
    nbr_idx  = np.concatenate([pairs[:, 1], pairs[:, 0]])

    # Sort so all bonds with the same apex are contiguous; secondary key on the
    # neighbour index keeps the (j<k) ordering deterministic.
    order = np.lexsort((nbr_idx, apex_idx))
    apex_idx = apex_idx[order]
    nbr_idx  = nbr_idx[order]

    # Minimum-image normalised bond vectors apex → neighbour
    vec = pos_w[nbr_idx] - pos_w[apex_idx]
    vec -= L * np.round(vec / L)
    r = np.linalg.norm(vec, axis=1)
    valid = r > 1e-10
    r = np.where(valid, r, 1.0)
    unit = vec / r[:, None]

    # Group by apex: how many directed bonds each atom has
    unique_apex, first, counts = np.unique(apex_idx, return_index=True,
                                           return_counts=True)
    atom_id = frame.atom_id.astype(np.int64, copy=False)

    apex_out_list:  list[np.ndarray] = []
    j_out_list:     list[np.ndarray] = []
    k_out_list:     list[np.ndarray] = []
    theta_out_list: list[np.ndarray] = []

    # Process each coordination shell in a single vectorised batch.
    max_k = int(counts.max(initial=0))
    for k_shell in range(2, max_k + 1):
        mask = counts == k_shell
        if not mask.any():
            continue
        starts = first[mask]
        n = starts.size

        # Gather unit vectors:  (n, k_shell, 3)
        idx_flat = (starts[:, None] + np.arange(k_shell)[None, :]).ravel()
        uvecs = unit[idx_flat].reshape(n, k_shell, 3)
        nbr_apex = atom_id[apex_idx[idx_flat]].reshape(n, k_shell)
        nbr_other = atom_id[nbr_idx[idx_flat]].reshape(n, k_shell)

        # Batch dot products  (n, k_shell, k_shell) — only upper triangle used.
        dots = np.einsum("nij,nkj->nik", uvecs, uvecs)
        np.clip(dots, -1.0, 1.0, out=dots)
        theta = np.degrees(np.arccos(dots))

        ti, tj = np.triu_indices(k_shell, k=1)
        # All triplets for this shell:
        apex_arr  = nbr_apex[:, 0]                  # (n,) — same apex per row
        j_arr     = nbr_other[:, ti]                # (n, n_pairs)
        k_arr     = nbr_other[:, tj]                # (n, n_pairs)
        theta_arr = theta[:, ti, tj]                # (n, n_pairs)

        # Broadcast apex column to (n, n_pairs)
        apex_arr_b = np.broadcast_to(apex_arr[:, None], j_arr.shape)

        apex_out_list.append(apex_arr_b.reshape(-1))
        j_out_list.append(j_arr.reshape(-1))
        k_out_list.append(k_arr.reshape(-1))
        theta_out_list.append(theta_arr.reshape(-1))

    if not apex_out_list:
        return Angles(
            apex=np.empty(0, np.int64), j=np.empty(0, np.int64),
            k=np.empty(0, np.int64), theta=np.empty(0, np.float64),
        )

    return Angles(
        apex=np.concatenate(apex_out_list).astype(np.int64, copy=False),
        j=np.concatenate(j_out_list).astype(np.int64, copy=False),
        k=np.concatenate(k_out_list).astype(np.int64, copy=False),
        theta=np.concatenate(theta_out_list).astype(np.float64, copy=False),
    )


# ---------------------------------------------------------------------------
# Per-atom aggregation
# ---------------------------------------------------------------------------

def per_atom_bond_stats(frame: AtomicSystem,
                        cutoff: float = 2.064) -> pd.DataFrame:
    """Per-atom summary of bond and angle statistics.

    Columns:
        atom_id, type, n_bonds,
        r_mean, r_std, r_min, r_max,
        theta_mean, theta_std, theta_min, theta_max

    Atoms with fewer than 1 bond have NaN in r_* columns; atoms with fewer
    than 2 bonds have NaN in theta_* columns.
    """
    bonds = compute_bonds(frame, cutoff=cutoff)
    angles = compute_angles(frame, cutoff=cutoff)
    atom_id = frame.atom_id.astype(np.int64, copy=False)
    n = atom_id.size

    # Count bonds per atom by appending both endpoints
    if bonds.n_bonds:
        all_endpoints = np.concatenate([bonds.i, bonds.j])
        all_r         = np.concatenate([bonds.r, bonds.r])
    else:
        all_endpoints = np.empty(0, np.int64)
        all_r         = np.empty(0, np.float64)

    df_bond = pd.DataFrame({"atom_id": all_endpoints, "r": all_r})
    r_stats = df_bond.groupby("atom_id")["r"].agg(
        n_bonds="count", r_mean="mean", r_std="std",
        r_min="min", r_max="max",
    )

    if angles.n_angles:
        df_ang = pd.DataFrame({"atom_id": angles.apex, "theta": angles.theta})
        theta_stats = df_ang.groupby("atom_id")["theta"].agg(
            theta_mean="mean", theta_std="std",
            theta_min="min", theta_max="max",
        )
    else:
        theta_stats = pd.DataFrame(columns=["theta_mean", "theta_std",
                                            "theta_min", "theta_max"])

    out = pd.DataFrame({"atom_id": atom_id,
                        "type": frame.atom_type.astype(np.int64, copy=False)})
    out = out.merge(r_stats, on="atom_id", how="left")
    out = out.merge(theta_stats, left_on="atom_id", right_index=True,
                    how="left")
    out["n_bonds"] = out["n_bonds"].fillna(0).astype(np.int64)
    return out
