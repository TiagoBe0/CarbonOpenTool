from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator, List, Optional

import numpy as np


@dataclass
class AtomicSystem:
    """Single LAMMPS frame.

    Attributes
    ----------
    atom_id : (N,) int
    atom_type : (N,) int  — 1 = C in-situ, 2 = C PKA
    positions : (N, 3) float  — Angstrom
    velocities : (N, 3) float
    pe_atom : (N,) float  — eV
    ke_atom : (N,) float  — eV
    coordination : (N,) int
    stress : (N, 6) float  — [sxx, syy, szz, sxy, sxz, syz]
    box_bounds : ((xlo, xhi), (ylo, yhi), (zlo, zhi))
    timestep : int
    time_ps : float
    """

    atom_id: np.ndarray
    atom_type: np.ndarray
    positions: np.ndarray
    velocities: np.ndarray
    pe_atom: np.ndarray
    ke_atom: np.ndarray
    coordination: np.ndarray
    stress: np.ndarray
    box_bounds: tuple
    timestep: int
    time_ps: float

    @property
    def n_atoms(self) -> int:
        return len(self.atom_id)

    @property
    def box_lengths(self) -> np.ndarray:
        return np.array([hi - lo for lo, hi in self.box_bounds])

    @property
    def volume(self) -> float:
        return float(np.prod(self.box_lengths))

    @property
    def density(self) -> float:
        return self.n_atoms / self.volume

    @property
    def total_pe(self) -> float:
        return float(self.pe_atom.sum())

    @property
    def total_ke(self) -> float:
        return float(self.ke_atom.sum())

    @property
    def pka_energy(self) -> float:
        mask = self.atom_type == 2
        return float(self.ke_atom[mask].sum()) if mask.any() else 0.0

    def get_pka_position(self) -> Optional[np.ndarray]:
        mask = self.atom_type == 2
        return self.positions[mask][0].copy() if mask.any() else None

    def get_coordination_stats(self) -> dict:
        from ..analysis.coordination import hybridization_stats
        return hybridization_stats(self.coordination)


class Trajectory:
    """Ordered collection of AtomicSystem frames."""

    def __init__(self, frames: List[AtomicSystem]):
        if not frames:
            raise ValueError("Trajectory cannot be empty")
        self.frames = frames

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, idx) -> AtomicSystem:
        return self.frames[idx]

    def __iter__(self) -> Iterator[AtomicSystem]:
        return iter(self.frames)

    @property
    def time_array(self) -> np.ndarray:
        return np.array([f.time_ps for f in self.frames])

    @property
    def total_pe_evolution(self) -> np.ndarray:
        return np.array([f.total_pe for f in self.frames])

    @property
    def total_ke_evolution(self) -> np.ndarray:
        return np.array([f.total_ke for f in self.frames])

    @property
    def pka_ke_evolution(self) -> np.ndarray:
        return np.array([f.pka_energy for f in self.frames])

    def get_coordination_evolution(self) -> dict:
        keys = ("sp3_percent", "sp2_percent", "defect_percent")
        rows = [f.get_coordination_stats() for f in self.frames]
        return {k: np.array([r[k] for r in rows]) for k in keys}
