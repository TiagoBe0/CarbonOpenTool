from __future__ import annotations

import logging
import re
from pathlib import Path

import numpy as np

from .atoms import AtomicSystem

logger = logging.getLogger(__name__)

_DEFAULT_DT_FS = 1.0


# ---------------------------------------------------------------------------
# LAMMPS dump reader
# ---------------------------------------------------------------------------

def parse_lammps_dump(filepath: Path | str, dt_fs: float = _DEFAULT_DT_FS) -> AtomicSystem:
    """Parse a single LAMMPS custom dump file.

    Supports dynamic column detection. Required columns: id, type, x, y, z.
    Optional: vx vy vz c_pe_atom c_ke_atom c_coord c_stress[1-6].

    Parameters
    ----------
    filepath : path to the dump file
    dt_fs : timestep size in femtoseconds (used to compute time_ps)
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"Dump file not found: {filepath}")

    with open(filepath, "r") as fh:
        lines = fh.readlines()

    if lines[0].strip() != "ITEM: TIMESTEP":
        raise ValueError("Unrecognized LAMMPS dump format (line 1 must be ITEM: TIMESTEP)")

    timestep = int(lines[1].strip())

    if "ITEM: NUMBER OF ATOMS" not in lines[2]:
        raise ValueError("Expected 'ITEM: NUMBER OF ATOMS' at line 3")
    n_atoms = int(lines[3].strip())

    if "ITEM: BOX BOUNDS" not in lines[4]:
        raise ValueError("Expected 'ITEM: BOX BOUNDS' at line 5")
    box_bounds = _parse_box_bounds(lines[5:8])

    if "ITEM: ATOMS" not in lines[8]:
        raise ValueError("Expected 'ITEM: ATOMS' at line 9")

    col_tokens = lines[8].split()
    columns = col_tokens[2:]
    logger.info("Detected columns: %s", columns)

    data_lines = lines[9: 9 + n_atoms]
    if len(data_lines) < n_atoms:
        raise ValueError(f"Expected {n_atoms} atom lines, got {len(data_lines)}")

    raw = np.array([line.split() for line in data_lines], dtype=float)
    col_map = {col: i for i, col in enumerate(columns)}

    _require_cols(col_map, {"id", "type", "x", "y", "z"})

    atom_id   = raw[:, col_map["id"]].astype(int)
    atom_type = raw[:, col_map["type"]].astype(int)
    positions = raw[:, [col_map["x"], col_map["y"], col_map["z"]]]

    velocities = (
        raw[:, [col_map["vx"], col_map["vy"], col_map["vz"]]]
        if {"vx", "vy", "vz"} <= col_map.keys()
        else np.zeros((n_atoms, 3), dtype=float)
    )
    pe_atom = (
        raw[:, col_map["c_pe_atom"]]
        if "c_pe_atom" in col_map
        else np.zeros(n_atoms, dtype=float)
    )
    ke_atom = (
        raw[:, col_map["c_ke_atom"]]
        if "c_ke_atom" in col_map
        else np.zeros(n_atoms, dtype=float)
    )
    coordination = (
        raw[:, col_map["c_coord"]].astype(int)
        if "c_coord" in col_map
        else np.zeros(n_atoms, dtype=int)
    )

    stress_cols = [f"c_stress[{i}]" for i in range(1, 7)]
    stress = (
        raw[:, [col_map[c] for c in stress_cols]]
        if all(c in col_map for c in stress_cols)
        else np.zeros((n_atoms, 6), dtype=float)
    )

    time_ps = timestep * dt_fs * 1e-3

    logger.info(
        "Loaded %d atoms, timestep=%d, time=%.4f ps from %s",
        n_atoms, timestep, time_ps, filepath.name,
    )

    return AtomicSystem(
        atom_id=atom_id,
        atom_type=atom_type,
        positions=positions,
        velocities=velocities,
        pe_atom=pe_atom,
        ke_atom=ke_atom,
        coordination=coordination,
        stress=stress,
        box_bounds=box_bounds,
        timestep=timestep,
        time_ps=time_ps,
    )


# ---------------------------------------------------------------------------
# LAMMPS data file reader
# ---------------------------------------------------------------------------

def parse_lammps_data(filepath: Path | str, timestep: int = 0) -> AtomicSystem:
    """Parse a LAMMPS data file (write_data format).

    Supports 'atomic' and 'charge' atom styles.
    Atom line formats:
      atomic : atom_id  type  x  y  z  [ix iy iz]
      charge : atom_id  type  q  x  y  z  [ix iy iz]

    Parameters
    ----------
    filepath : path to the .data file
    timestep : optional timestep to embed in the returned AtomicSystem

    Returns
    -------
    AtomicSystem  (velocities, pe, ke, stress all zero — not stored in data files)
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"Data file not found: {filepath}")

    with open(filepath, "r") as fh:
        lines = fh.readlines()

    # Parse header metadata
    n_atoms = None
    box_bounds = [None, None, None]
    atom_style = "atomic"

    i = 0
    while i < len(lines):
        line = lines[i].strip()

        if re.match(r"^\d+\s+atoms\s*$", line):
            n_atoms = int(line.split()[0])

        elif "xlo xhi" in line:
            parts = line.split()
            box_bounds[0] = (float(parts[0]), float(parts[1]))
        elif "ylo yhi" in line:
            parts = line.split()
            box_bounds[1] = (float(parts[0]), float(parts[1]))
        elif "zlo zhi" in line:
            parts = line.split()
            box_bounds[2] = (float(parts[0]), float(parts[1]))

        elif line.startswith("Atoms"):
            # Detect atom style from comment: "Atoms # charge" or "Atoms # atomic"
            if "#" in line:
                atom_style = line.split("#")[-1].strip().lower()
            # Skip blank line after "Atoms" header
            i += 2
            break

        i += 1

    if n_atoms is None:
        raise ValueError("Could not find atom count in data file header")
    if any(b is None for b in box_bounds):
        raise ValueError("Could not parse box bounds from data file")

    # Read atom data block
    atom_lines = []
    while i < len(lines) and len(atom_lines) < n_atoms:
        stripped = lines[i].strip()
        if stripped and not stripped.startswith("#"):
            atom_lines.append(stripped)
        i += 1

    if len(atom_lines) < n_atoms:
        raise ValueError(
            f"Expected {n_atoms} atom lines, found {len(atom_lines)}"
        )

    raw = np.array([line.split() for line in atom_lines], dtype=float)

    # Column layout depends on atom style
    if atom_style == "charge":
        # atom_id  type  q  x  y  z  [ix iy iz]
        atom_id   = raw[:, 0].astype(int)
        atom_type = raw[:, 1].astype(int)
        positions  = raw[:, 3:6]
    else:
        # atom_id  type  x  y  z  [ix iy iz]  (atomic style)
        atom_id   = raw[:, 0].astype(int)
        atom_type = raw[:, 1].astype(int)
        positions  = raw[:, 2:5]

    n = len(atom_id)
    logger.info(
        "Loaded %d atoms (style=%s) from %s",
        n, atom_style, filepath.name,
    )

    return AtomicSystem(
        atom_id=atom_id,
        atom_type=atom_type,
        positions=positions,
        velocities=np.zeros((n, 3), dtype=float),
        pe_atom=np.zeros(n, dtype=float),
        ke_atom=np.zeros(n, dtype=float),
        coordination=np.zeros(n, dtype=int),
        stress=np.zeros((n, 6), dtype=float),
        box_bounds=tuple(box_bounds),
        timestep=timestep,
        time_ps=0.0,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _parse_box_bounds(lines: list) -> tuple:
    bounds = []
    for line in lines:
        parts = line.split()
        bounds.append((float(parts[0]), float(parts[1])))
    return tuple(bounds)


def _require_cols(col_map: dict, required: set) -> None:
    missing = required - col_map.keys()
    if missing:
        raise ValueError(
            f"Required columns not found in dump: {missing}. "
            f"Available: {set(col_map.keys())}"
        )
