"""Clustering de defectos por propiedad arbitraria vía pyscal3.

Aplicación principal en a-C: identificar el volumen de cascada del PKA
clusterizando átomos sub-coordinados, sobre-coordinados, o con desplazamiento
alto. El cluster grande conexo define la envolvente de daño.

Este módulo es OPCIONAL. Requiere `pip install pyscal3`.
"""

from __future__ import annotations

import numpy as np

from ..core.atoms import AtomicSystem
from ._pyscal_bridge import build_system, real_atom_slice


def find_defect_clusters(
    frame: AtomicSystem,
    defect_mask: np.ndarray,
    cutoff: float = 2.5,
) -> dict:
    """Agrupar átomos marcados como defecto en clusters conectados.

    Parameters
    ----------
    frame : AtomicSystem
    defect_mask : (N,) bool — True para átomos considerados defectuosos
    cutoff : radio de corte para conexión (Å). Default 2.5 Å para a-C
             (un poco mayor que el primer mínimo de g(r)).

    Returns
    -------
    dict con keys:
        "cluster_id"     : (N,) int — id de cluster por átomo (-1 si no es defecto)
        "n_clusters"     : int — número total de clusters
        "sizes"          : (n_clusters,) int — átomos por cluster
        "largest_size"   : int — tamaño del cluster mayor
        "largest_atoms"  : (k,) int — índices de átomos del cluster mayor
        "radius_gyration": float — radio de giro del cluster mayor (Å)
    """
    if defect_mask.dtype != bool:
        defect_mask = defect_mask.astype(bool)
    if len(defect_mask) != frame.n_atoms:
        raise ValueError("defect_mask debe tener longitud N")

    sys = build_system(frame)
    sys.find.neighbors(method="cutoff", cutoff=cutoff)

    # pyscal3 acepta la condición como array directo
    sys.find.clusters(condition=defect_mask, largest=False)
    sl = real_atom_slice(sys)
    cluster_id = np.asarray(sys.atoms["cluster"])[sl].astype(int)

    unique_ids = np.unique(cluster_id[cluster_id >= 0])
    n_clusters = len(unique_ids)
    sizes = np.array(
        [int((cluster_id == cid).sum()) for cid in unique_ids],
        dtype=int,
    )

    if n_clusters == 0:
        return {
            "cluster_id":      cluster_id,
            "n_clusters":      0,
            "sizes":           sizes,
            "largest_size":    0,
            "largest_atoms":   np.array([], dtype=int),
            "radius_gyration": 0.0,
        }

    largest_cid = unique_ids[np.argmax(sizes)]
    largest_atoms = np.where(cluster_id == largest_cid)[0]
    rg = _radius_of_gyration(
        frame.positions[largest_atoms],
        frame.box_lengths,
    )

    return {
        "cluster_id":      cluster_id,
        "n_clusters":      n_clusters,
        "sizes":           sizes,
        "largest_size":    int(sizes.max()),
        "largest_atoms":   largest_atoms,
        "radius_gyration": rg,
    }


def _radius_of_gyration(positions: np.ndarray, box: np.ndarray) -> float:
    """Radio de giro de un grupo de átomos, con desenvoltura PBC.

    Usa el algoritmo del átomo de referencia: centra todo respecto al primer
    átomo aplicando minimum-image, luego calcula Rg estándar.
    """
    if len(positions) < 2:
        return 0.0
    ref = positions[0]
    delta = positions - ref
    delta -= box * np.round(delta / box)
    unwrapped = ref + delta
    com = unwrapped.mean(axis=0)
    rg2 = np.mean(np.sum((unwrapped - com) ** 2, axis=1))
    return float(np.sqrt(rg2))
