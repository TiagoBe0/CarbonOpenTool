"""Análisis de Voronoi por átomo vía pyscal3 (Voro++).

Métricas útiles para a-C:
    - volumen del poliedro: correlaciona con densidad local y daño por PKA
    - número de caras (vecinos topológicos): clasifica entorno geométrico
    - face-area weighted neighbors: vecinos robustos sin radio de corte arbitrario

Este módulo es OPCIONAL. Requiere `pip install pyscal3`.
"""

from __future__ import annotations

import numpy as np

from ..core.atoms import AtomicSystem
from ._pyscal_bridge import build_system, real_atom_slice


def compute_voronoi(frame: AtomicSystem, with_vorovector: bool = False) -> dict:
    """Calcular descriptores de Voronoi por átomo.

    Parameters
    ----------
    frame : AtomicSystem
    with_vorovector : si True intenta calcular vorovector (n3,n4,n5,n6 caras).
        Tiene un bug conocido en pyscal3 con sistemas amorfos grandes
        (inhomogeneous edge_lengths). Default False.

    Returns
    -------
    dict con keys:
        "volume"     : (N,) Å³   — volumen del poliedro
        "n_faces"    : (N,) int  — caras del poliedro (≈ vecinos topológicos)
        "vorovector" : (N, 4) int — (n3, n4, n5, n6) si with_vorovector=True
    """
    sys = build_system(frame)
    sys.find.neighbors(method="voronoi")
    sl = real_atom_slice(sys)

    volumes = np.asarray(sys.atoms["voronoi_volume"])[sl].astype(float)

    # vertex_numbers es lista (un int por cara) — n_faces = longitud de la lista por átomo
    vn = sys.atoms["vertex_numbers"][:sys.natoms]
    n_faces = np.array([len(face_list) for face_list in vn], dtype=int)

    out = {"volume": volumes, "n_faces": n_faces}

    if with_vorovector:
        try:
            sys.calculate.voronoi_vector()
            out["vorovector"] = np.asarray(
                sys.atoms["vorovector"][:sys.natoms], dtype=int,
            )
        except (ValueError, KeyError) as e:
            # pyscal3 bug con sistemas amorfos: edge_lengths inhomogéneos
            import logging
            logging.getLogger(__name__).warning(
                "vorovector falló (pyscal3 bug con a-C): %s. Omitido.", e,
            )

    return out


def voronoi_stats(vor_data: dict) -> dict:
    """Estadística agregada de Voronoi para un frame."""
    vol = vor_data["volume"]
    faces = vor_data["n_faces"]
    return {
        "vol_mean":   float(vol.mean()),
        "vol_std":    float(vol.std()),
        "vol_median": float(np.median(vol)),
        "faces_mean": float(faces.mean()),
        "faces_std":  float(faces.std()),
    }


def free_volume_atoms(vor_data: dict, percentile: float = 95.0) -> np.ndarray:
    """Identificar átomos con volumen libre anómalamente alto (defectos tipo vacancia).

    Returns máscara booleana (N,) — True si vol > percentil dado.
    """
    vol = vor_data["volume"]
    threshold = np.percentile(vol, percentile)
    return vol > threshold
