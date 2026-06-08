"""Bridge AtomicSystem ↔ pyscal3.System.

Centralized constructor used by steinhardt / voronoi / defect_clustering.
Avoids the ugly cross-import of a private function.
"""

from __future__ import annotations

import numpy as np

from ..core.atoms import AtomicSystem


def import_pyscal3():
    try:
        from pyscal3 import System, Atoms
        return System, Atoms
    except ImportError as e:
        raise ImportError(
            "pyscal3 no instalado. Activá el venv:\n"
            "  conda activate ac_analyzer\n"
            "o instalalo con `pip install pyscal3` en un venv."
        ) from e


def build_system(frame: AtomicSystem):
    """Construir un pyscal3.System (caja ortorrómbica + átomos)."""
    System, Atoms = import_pyscal3()

    Lx, Ly, Lz = frame.box_lengths
    pos_w = (frame.positions % frame.box_lengths).tolist()

    a = Atoms()
    a.from_dict({
        "positions": pos_w,
        "types":     frame.atom_type.tolist(),
        "ids":       frame.atom_id.tolist(),
    })

    sys = System()
    sys.box = [[Lx, 0, 0], [0, Ly, 0], [0, 0, Lz]]
    sys.atoms = a
    return sys


def real_atom_slice(sys) -> slice:
    """Devuelve un slice/máscara para quedarse solo con átomos reales (sin ghosts).

    pyscal3 expande con átomos fantasma para PBC; los primeros N son los reales.
    """
    return slice(0, sys.natoms)
