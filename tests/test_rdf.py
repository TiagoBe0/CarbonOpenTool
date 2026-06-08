"""Unit tests for ac_analyzer.

Run with:  pytest tests/ -v
"""

import sys
from pathlib import Path

import numpy as np
import pytest

# Make package importable without installing
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ac_analyzer.core.atoms import AtomicSystem, Trajectory
from ac_analyzer.analysis.rdf import calculate_rdf, rdf_from_frame


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_frame(n=200, L=20.0, coord=4) -> AtomicSystem:
    """Random AtomicSystem inside a cubic box of side L."""
    rng = np.random.default_rng(42)
    positions = rng.uniform(0, L, size=(n, 3))
    return AtomicSystem(
        atom_id=np.arange(1, n + 1),
        atom_type=np.ones(n, dtype=int),
        positions=positions,
        velocities=np.zeros((n, 3)),
        pe_atom=rng.uniform(-8, -5, n),
        ke_atom=rng.uniform(0, 0.1, n),
        coordination=np.full(n, coord, dtype=int),
        stress=np.zeros((n, 6)),
        box_bounds=((0.0, L), (0.0, L), (0.0, L)),
        timestep=0,
        time_ps=0.0,
    )


# ---------------------------------------------------------------------------
# AtomicSystem
# ---------------------------------------------------------------------------

class TestAtomicSystem:
    def test_n_atoms(self):
        f = _make_frame(100)
        assert f.n_atoms == 100

    def test_box_lengths(self):
        f = _make_frame(L=15.0)
        np.testing.assert_allclose(f.box_lengths, [15.0, 15.0, 15.0])

    def test_volume(self):
        f = _make_frame(L=10.0)
        assert pytest.approx(f.volume) == 1000.0

    def test_density(self):
        f = _make_frame(n=1000, L=10.0)
        assert pytest.approx(f.density) == 1.0

    def test_coordination_stats_all_sp3(self):
        f = _make_frame(n=100, coord=4)
        stats = f.get_coordination_stats()
        assert pytest.approx(stats["sp3_percent"]) == 100.0
        assert stats["defect_count"] == 0

    def test_coordination_stats_all_sp2(self):
        f = _make_frame(n=100, coord=3)
        stats = f.get_coordination_stats()
        assert pytest.approx(stats["sp2_percent"]) == 100.0
        assert stats["defect_count"] == 0

    def test_pka_position_absent(self):
        f = _make_frame()
        assert f.get_pka_position() is None

    def test_pka_position_present(self):
        f = _make_frame(n=50)
        f.atom_type[0] = 2
        pos = f.get_pka_position()
        assert pos is not None
        np.testing.assert_array_equal(pos, f.positions[0])


# ---------------------------------------------------------------------------
# Trajectory
# ---------------------------------------------------------------------------

class TestTrajectory:
    def test_len(self):
        frames = [_make_frame() for _ in range(5)]
        traj = Trajectory(frames)
        assert len(traj) == 5

    def test_empty_raises(self):
        with pytest.raises(ValueError):
            Trajectory([])

    def test_time_array(self):
        frames = []
        for i in range(3):
            f = _make_frame()
            object.__setattr__(f, "time_ps", float(i))
            frames.append(f)
        traj = Trajectory(frames)
        np.testing.assert_array_equal(traj.time_array, [0.0, 1.0, 2.0])


# ---------------------------------------------------------------------------
# RDF
# ---------------------------------------------------------------------------

class TestRDF:
    def test_output_shapes(self):
        f = _make_frame(n=300, L=25.0)
        r, g, err = rdf_from_frame(f, r_max=5.0, n_bins=50)
        assert r.shape == (50,)
        assert g.shape == (50,)
        assert err.shape == (50,)

    def test_r_values_positive(self):
        f = _make_frame(n=300, L=25.0)
        r, g, _ = rdf_from_frame(f, r_max=5.0, n_bins=50)
        assert (r > 0).all()
        assert r[0] < r[-1]

    def test_g_r_nonnegative(self):
        f = _make_frame(n=300, L=25.0)
        _, g, _ = rdf_from_frame(f, r_max=5.0, n_bins=50)
        assert (g >= 0).all()

    def test_g_r_approaches_unity_large_r(self):
        """For a random (ideal gas) system g(r) → 1 at large r."""
        rng = np.random.default_rng(0)
        n, L = 2000, 40.0
        positions = rng.uniform(0, L, (n, 3))
        box_lengths = np.array([L, L, L])
        r, g, _ = calculate_rdf(positions, box_lengths, r_max=10.0, n_bins=100)
        # Last 20% of bins should be close to 1
        tail = g[int(0.8 * len(g)):]
        assert abs(tail.mean() - 1.0) < 0.15, f"g(r) tail mean = {tail.mean():.3f}, expected ~1"

    def test_type_filter(self):
        f = _make_frame(n=200, L=20.0)
        # Only half the atoms are type 1
        f.atom_type[100:] = 2
        r1, g1, _ = rdf_from_frame(f, r_max=5.0, n_bins=30, type_filter=1)
        r2, g2, _ = rdf_from_frame(f, r_max=5.0, n_bins=30, type_filter=2)
        assert g1.shape == g2.shape == (30,)

    def test_r_max_enforced_below_half_box(self):
        """r_max > L/2 should be silently reduced with a warning."""
        f = _make_frame(n=100, L=10.0)
        with pytest.warns(UserWarning, match="r_max reduced"):
            r, g, _ = rdf_from_frame(f, r_max=8.0, n_bins=30)
        assert r.max() < 5.0 + 1e-3

    def test_calculate_rdf_direct(self):
        rng = np.random.default_rng(7)
        positions = rng.uniform(0, 20, (500, 3))
        box_lengths = np.array([20.0, 20.0, 20.0])
        r, g, err = calculate_rdf(positions, box_lengths, r_max=6.0, n_bins=60)
        assert len(r) == len(g) == len(err) == 60
        assert (err >= 0).all()


# ---------------------------------------------------------------------------
# Reader (smoke test with real file if available)
# ---------------------------------------------------------------------------

class TestReader:
    DUMP = Path(__file__).resolve().parent.parent / "muestras" / "dump.bench_ball.0"

    def test_real_dump_loads(self):
        if not self.DUMP.exists():
            pytest.skip("dump.bench_ball.0 not present")

        from ac_analyzer.core.reader import parse_lammps_dump
        frame = parse_lammps_dump(self.DUMP)
        assert frame.n_atoms == 473_344
        assert frame.timestep == 0
        assert frame.positions.shape == (473_344, 3)
        # All C-type atoms
        assert set(frame.atom_type).issubset({1, 2})
        # Coordination present and sensible (mostly 3 or 4 for a-C)
        assert frame.coordination.min() >= 0
        assert frame.coordination.max() <= 8
