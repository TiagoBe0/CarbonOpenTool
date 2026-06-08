"""Steinhardt bond-orientational order parameters via pyscal3.

q_l y q_l promediados (Lechner-Dellago) discriminan sp²/sp³ en a-C mejor
que el número de coordinación cuando hay ambigüedad (interfaces grafítico-
diamante, anillos distorsionados, defectos topológicos).

Referencias:
    Steinhardt, Nelson, Ronchetti (1983) PRB 28, 784.
    Lechner & Dellago (2008) JCP 129, 114707  — versión promediada.
    Marks (2000) PRB 63, 035401  — uso en a-C.

Este módulo es OPCIONAL. Requiere `pip install pyscal3`.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np

from ..core.atoms import AtomicSystem
from ._pyscal_bridge import build_system, real_atom_slice

_DEFAULT_Q = (3, 4, 6)
_DEFAULT_CUTOFF = 2.064  # Å, primer mínimo g(r) a-C


def compute_steinhardt(
    frame: AtomicSystem,
    q_values: Iterable[int] = _DEFAULT_Q,
    cutoff: float = _DEFAULT_CUTOFF,
    averaged: bool = True,
) -> dict:
    """Calcular q_l y q_l promediados para cada átomo.

    Parameters
    ----------
    frame : AtomicSystem
    q_values : índices l (default 3, 4, 6)
    cutoff : radio de corte para vecinos (Å)
    averaged : si True, devuelve también la versión promediada de Lechner-Dellago

    Returns
    -------
    dict con keys:
        "q3", "q4", "q6"        : (N,) arrays — q_l por átomo
        "q3_avg", "q4_avg", ... : (N,) arrays — q_l promediados (si averaged=True)
    """
    q_list = list(q_values)
    sys = build_system(frame)
    sys.find.neighbors(method="cutoff", cutoff=cutoff)
    sys.calculate.steinhardt_parameter(q_list, averaged=averaged)

    sl = real_atom_slice(sys)
    out: dict = {}
    for q in q_list:
        out[f"q{q}"] = np.asarray(sys.atoms[f"q{q}"])[sl].astype(float)
        if averaged:
            out[f"q{q}_avg"] = np.asarray(sys.atoms[f"avg_q{q}"])[sl].astype(float)

    n = frame.n_atoms
    assert all(len(v) == n for v in out.values()), \
        f"Steinhardt output length mismatch: expected {n}, got {[len(v) for v in out.values()]}"
    return out


def classify_hybridization(
    q_data: dict,
    q4_avg_threshold: float = 0.10,
    q6_avg_threshold: float = 0.40,
) -> np.ndarray:
    """Clasificación sp²/sp³ usando q4/q6 promediados.

    Heurística para a-C (calibrar por sistema):
        sp³ diamond-like : q4_avg alto, q6_avg alto
        sp² graphite-like: q4_avg bajo,  q6_avg medio
        amorphous/defect : valores intermedios

    Returns array de strings: "sp3" | "sp2" | "amorphous".
    """
    q4 = q_data.get("q4_avg", q_data.get("q4"))
    q6 = q_data.get("q6_avg", q_data.get("q6"))
    if q4 is None or q6 is None:
        raise ValueError("Faltan q4/q6 en q_data")

    labels = np.full(len(q4), "amorphous", dtype="<U10")
    sp3_mask = (q4 > q4_avg_threshold) & (q6 > q6_avg_threshold)
    sp2_mask = (q4 < q4_avg_threshold) & (q6 > 0.20) & ~sp3_mask
    labels[sp3_mask] = "sp3"
    labels[sp2_mask] = "sp2"
    return labels


def steinhardt_stats(q_data: dict) -> dict:
    """Estadística agregada de Steinhardt para un frame."""
    stats = {}
    for key, arr in q_data.items():
        stats[f"{key}_mean"] = float(np.mean(arr))
        stats[f"{key}_std"] = float(np.std(arr))
    return stats
