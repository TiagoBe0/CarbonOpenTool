"""Tests para la detección de clusters sp² (ac_analyzer.analysis.sp2_clusters).

Run with:  pytest tests/ -v
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ac_analyzer.core.atoms import AtomicSystem
from ac_analyzer.analysis.sp2_clusters import (
    sp2_cluster_metrics,
    sp2_mask,
    estimate_gap_eV,
    find_sp2_clusters,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _frame_from_positions(positions, coord, L=50.0) -> AtomicSystem:
    n = len(positions)
    positions = np.asarray(positions, dtype=float)
    coord = np.asarray(coord, dtype=int)
    return AtomicSystem(
        atom_id=np.arange(1, n + 1),
        atom_type=np.ones(n, dtype=int),
        positions=positions,
        velocities=np.zeros((n, 3)),
        pe_atom=np.zeros(n),
        ke_atom=np.zeros(n),
        coordination=coord,
        stress=np.zeros((n, 6)),
        box_bounds=((0.0, L), (0.0, L), (0.0, L)),
        timestep=0,
        time_ps=0.0,
    )


def _hex_patch(spacing=1.42):
    """Pequeña lámina hexagonal (panal) de C en el plano xy, ~24 átomos."""
    a = spacing
    # vectores de red del grafeno
    a1 = np.array([1.5 * a, np.sqrt(3) / 2 * a, 0.0])
    a2 = np.array([1.5 * a, -np.sqrt(3) / 2 * a, 0.0])
    basis = [np.array([0.0, 0.0, 0.0]), np.array([a, 0.0, 0.0])]
    pts = []
    for i in range(4):
        for j in range(4):
            cell = i * a1 + j * a2
            for b in basis:
                pts.append(cell + b)
    return np.array(pts) + 5.0  # alejar del borde de la caja


# ---------------------------------------------------------------------------
# sp2_mask
# ---------------------------------------------------------------------------

def test_sp2_mask_selects_coord_three():
    coord = np.array([2, 3, 4, 3, 1])
    np.testing.assert_array_equal(sp2_mask(coord), [False, True, False, True, False])


# ---------------------------------------------------------------------------
# estimate_gap_eV — relación de Robertson E_g ∝ 1/√M
# ---------------------------------------------------------------------------

def test_gap_decreases_with_cluster_size():
    small = estimate_gap_eV(10)
    large = estimate_gap_eV(1000)
    assert small > large > 0.0


def test_gap_zero_for_tiny_cluster():
    assert estimate_gap_eV(1) == 0.0


# ---------------------------------------------------------------------------
# sp2_cluster_metrics — núcleo numérico
# ---------------------------------------------------------------------------

class TestClusterMetrics:
    def test_no_sp2_atoms(self):
        pos = np.random.default_rng(0).uniform(0, 20, (50, 3))
        mask = np.zeros(50, dtype=bool)
        m = sp2_cluster_metrics(pos, np.array([20.0] * 3), mask)
        assert m["n_sp2"] == 0
        assert m["n_clusters"] == 0
        assert m["largest_size"] == 0

    def test_isolated_sp2_are_singletons(self):
        # Átomos sp² muy separados ⇒ cada uno es su propio cluster de tamaño 1.
        pos = np.array([[2.0, 2.0, 2.0], [20.0, 20.0, 20.0], [40.0, 40.0, 40.0]])
        mask = np.ones(3, dtype=bool)
        m = sp2_cluster_metrics(pos, np.array([50.0] * 3), mask, bond_cutoff=1.85)
        assert m["n_clusters"] == 3
        assert m["largest_size"] == 1
        assert m["clustered_fraction"] == 0.0  # ninguno en cluster de ≥2

    def test_single_connected_cluster(self):
        patch = _hex_patch()
        n = len(patch)
        mask = np.ones(n, dtype=bool)
        m = sp2_cluster_metrics(patch, np.array([50.0] * 3), mask, bond_cutoff=1.85)
        assert m["n_clusters"] == 1
        assert m["largest_size"] == n
        assert m["largest_fraction"] == pytest.approx(1.0)
        assert m["clustered_fraction"] == pytest.approx(1.0)
        assert m["radius_gyration_largest"] > 0.0
        assert m["gap_estimate_eV"] > 0.0

    def test_two_separate_clusters(self):
        patch_a = _hex_patch()
        patch_b = _hex_patch() + np.array([25.0, 0.0, 0.0])
        pos = np.vstack([patch_a, patch_b])
        mask = np.ones(len(pos), dtype=bool)
        m = sp2_cluster_metrics(pos, np.array([60.0] * 3), mask, bond_cutoff=1.85)
        assert m["n_clusters"] == 2
        assert m["largest_size"] == len(patch_a)
        assert m["largest_fraction"] == pytest.approx(0.5)

    def test_labels_mark_non_sp2_as_minus_one(self):
        pos = np.array([[2.0, 2.0, 2.0], [3.42, 2.0, 2.0], [40.0, 40.0, 40.0]])
        mask = np.array([True, True, False])
        m = sp2_cluster_metrics(pos, np.array([50.0] * 3), mask, bond_cutoff=1.85)
        assert m["labels"][2] == -1
        # los dos sp² enlazados comparten label
        assert m["labels"][0] == m["labels"][1] >= 0

    def test_percolation_detected_for_spanning_chain(self):
        # Cadena de átomos que recorre toda la caja en x y se cierra por PBC.
        L = 21.0
        step = 1.5
        n = int(round(L / step))  # 14 → wrap 19.5→0 es 1.5 Å, cierra el anillo
        xs = np.arange(n) * step
        pos = np.column_stack([xs, np.full(n, 5.0), np.full(n, 5.0)])
        mask = np.ones(n, dtype=bool)
        m = sp2_cluster_metrics(pos, np.array([L, L, L]), mask, bond_cutoff=1.85)
        assert m["n_clusters"] == 1
        assert m["largest_percolates"] is True

    def test_no_percolation_for_compact_cluster(self):
        patch = _hex_patch()
        mask = np.ones(len(patch), dtype=bool)
        m = sp2_cluster_metrics(patch, np.array([50.0] * 3), mask, bond_cutoff=1.85)
        assert m["largest_percolates"] is False


# ---------------------------------------------------------------------------
# find_sp2_clusters — wrapper sobre AtomicSystem
# ---------------------------------------------------------------------------

class TestFindSp2Clusters:
    def test_uses_existing_coordination(self):
        patch = _hex_patch()
        n = len(patch)
        frame = _frame_from_positions(patch, coord=np.full(n, 3))
        m = find_sp2_clusters(frame, bond_cutoff=1.85)
        assert m["n_sp2"] == n
        assert m["n_clusters"] == 1

    def test_mixed_coordination_only_clusters_sp2(self):
        patch = _hex_patch()
        n = len(patch)
        coord = np.full(n, 3)
        coord[: n // 2] = 4  # mitad sp³ ⇒ no entran al cluster
        frame = _frame_from_positions(patch, coord=coord)
        m = find_sp2_clusters(frame, bond_cutoff=1.85)
        assert m["n_sp2"] == n - n // 2
        assert (m["labels"][:n // 2] == -1).all()

    def test_atomicsystem_method(self):
        patch = _hex_patch()
        n = len(patch)
        frame = _frame_from_positions(patch, coord=np.full(n, 3))
        m = frame.get_sp2_cluster_stats(bond_cutoff=1.85)
        assert m["largest_size"] == n
