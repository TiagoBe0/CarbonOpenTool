"""Detección y caracterización de clusters de átomos sp² en carbono amorfo.

Motivación (Robertson & O'Reilly, *Phys. Rev. B* **35**, 2946 (1987))
----------------------------------------------------------------------
En el carbono amorfo los sitios sp² no se distribuyen al azar: los electrones π
favorecen configuraciones alineadas y los sitios sp² tienden a agruparse en
*clusters grafíticos* de anillos fusionados. Las propiedades electrónicas y la
susceptibilidad al daño por radiación dependen del **orden de medio alcance** —
el tamaño y la densidad de estos clusters — más que de la fracción sp² global.

Robertson muestra además que el gap electrónico escala como ``E_g ∝ 1/√M`` con
``M`` el número de anillos del cluster: clusters grandes ⇒ menor gap ⇒
comportamiento más grafítico y mayor facilidad para generar/propagar defectos.
Por eso, para cuantificar daño por radiación no basta la fracción sp²: hay que
seguir el **tamaño de los clusters sp²**, su número y su densidad.

Qué hace este módulo
---------------------
1. Identifica los átomos sp² (coordinación 3 por defecto).
2. Los agrupa en componentes conexas con un grafo de enlaces C–C bajo PBC.
3. Calcula métricas pensadas para daño por radiación:

   * número de clusters y densidad de clusters,
   * tamaño del cluster mayor (``M_max``) y su fracción,
   * distribución de tamaños (media, mediana, p90),
   * fracción de átomos sp² que pertenecen a clusters,
   * radio de giro del cluster mayor,
   * detección de percolación del cluster mayor a través de la caja,
   * estimación heurística del gap ``E_g`` (relación de Robertson).

Implementado solo con numpy + scipy (``cKDTree`` + ``connected_components``):
no requiere dependencias opcionales como pyscal3.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from ..core.atoms import AtomicSystem

# Integral de resonancia π del grafito (|β| ≈ 2.9 eV). Usada en la estimación
# del gap de Robertson E_g ≈ 2|β|/√M.
_BETA_EV = 2.9
# En una lámina grafítica compacta hay ~2 átomos sp² por anillo de 6 miembros,
# así que M (anillos) ≈ N_atoms / 2. Sirve para pasar de tamaño en átomos a
# "número de anillos" en la fórmula del gap.
_ATOMS_PER_RING = 2.0


def sp2_mask(coordination: np.ndarray, sp2_coord: int = 3) -> np.ndarray:
    """Máscara booleana de átomos sp² (coordinación == ``sp2_coord``)."""
    return np.asarray(coordination) == sp2_coord


def estimate_gap_eV(
    largest_cluster_size: int,
    beta_eV: float = _BETA_EV,
    atoms_per_ring: float = _ATOMS_PER_RING,
) -> float:
    """Estimación heurística del gap electrónico a partir del cluster mayor.

    Sigue la relación de Robertson para clusters grafíticos compactos de anillos
    de seis miembros fusionados::

        E_g ≈ 2 |β| / √M

    donde ``M`` es el número de anillos. El tamaño del cluster se convierte a
    anillos con ``M ≈ N_atoms / atoms_per_ring``. Es una **cota orientativa**:
    asume clusters compactos tipo grafeno, no cadenas ni anillos aislados.

    Devuelve 0.0 si el cluster es demasiado chico para definir un anillo.
    """
    n_rings = largest_cluster_size / atoms_per_ring
    if n_rings < 1.0:
        return 0.0
    return float(2.0 * beta_eV / np.sqrt(n_rings))


def _radius_of_gyration(positions: np.ndarray, box: np.ndarray) -> float:
    """Radio de giro de un grupo de átomos, desenvolviendo PBC.

    Centra todo respecto del primer átomo con minimum-image y luego calcula Rg
    estándar. Adecuado para clusters NO percolantes; para uno percolante el
    valor pierde sentido físico (ver ``_percolates``).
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


def _sp2_edges(
    positions: np.ndarray,
    box_lengths: np.ndarray,
    bond_cutoff: float,
) -> np.ndarray:
    """Pares de átomos enlazados (índices locales) dentro de ``bond_cutoff``, con PBC.

    ``positions`` son SOLO las posiciones de los átomos sp². Devuelve un array
    (n_edges, 2) de índices en ese subconjunto.
    """
    if len(positions) < 2:
        return np.empty((0, 2), dtype=int)
    pos_w = positions % box_lengths
    tree = cKDTree(pos_w, boxsize=box_lengths)
    pairs = tree.query_pairs(r=bond_cutoff, output_type="ndarray")
    return pairs


def _percolates(
    local_pos: np.ndarray,
    box_lengths: np.ndarray,
    edges: np.ndarray,
    member_idx: np.ndarray,
) -> bool:
    """¿El cluster percola (se conecta consigo mismo a través de la caja)?

    Hace un BFS sobre el grafo del cluster asignando a cada átomo una posición
    *desenvuelta* (sumando el desplazamiento de imagen mínima de cada enlace).
    Si al cerrar un ciclo un átomo se alcanza con un offset que difiere en un
    vector de red NO nulo, el cluster se conecta con su propia imagen periódica:
    es una red grafítica percolante a través de la celda — relevante para daño
    por radiación porque indica grafitización extendida.

    Parameters
    ----------
    local_pos : posiciones (envueltas) de TODOS los átomos sp²
    edges : (n_edges, 2) índices locales en el subconjunto sp²
    member_idx : índices locales (en el subconjunto sp²) de los átomos del cluster
    """
    members = set(int(i) for i in member_idx)
    if len(members) < 3:
        return False

    # Adyacencia con el vector de imagen mínima de cada enlace.
    adj: dict[int, list[tuple[int, np.ndarray]]] = {m: [] for m in members}
    for i, j in edges:
        i, j = int(i), int(j)
        if i in members and j in members:
            delta = local_pos[j] - local_pos[i]
            mic = delta - box_lengths * np.round(delta / box_lengths)
            adj[i].append((j, mic))
            adj[j].append((i, -mic))

    start = next(iter(members))
    unwrapped = {start: np.zeros(3)}
    stack = [start]
    while stack:
        u = stack.pop()
        for v, mic in adj[u]:
            new_pos = unwrapped[u] + mic
            if v not in unwrapped:
                unwrapped[v] = new_pos
                stack.append(v)
            else:
                # Inconsistencia ⇒ ciclo que cruza la frontera periódica.
                drift = new_pos - unwrapped[v]
                if np.any(np.abs(drift) > 0.5 * box_lengths):
                    return True
    return False


def sp2_cluster_metrics(
    positions: np.ndarray,
    box_lengths: np.ndarray,
    mask: np.ndarray,
    bond_cutoff: float = 1.85,
    min_cluster_size: int = 1,
) -> dict:
    """Núcleo numérico: agrupa los átomos marcados y calcula métricas de cluster.

    Parameters
    ----------
    positions : (N, 3) posiciones de TODOS los átomos (Å)
    box_lengths : (3,) longitudes de caja (Å)
    mask : (N,) bool — True para los átomos a clusterizar (p. ej. sp²)
    bond_cutoff : radio de enlace C–C para conectar átomos (Å). 1.85 Å cae en el
        primer mínimo de g(r) del a-C, entre el 1er y 2do vecino.
    min_cluster_size : tamaño mínimo (en átomos) para contar un cluster en las
        métricas "clustered" / "n_clusters_min". Los clusters menores se siguen
        etiquetando pero no inflan los conteos de agregados relevantes.

    Returns
    -------
    dict — ver ``find_sp2_clusters`` para la lista completa de claves.
    """
    positions = np.asarray(positions, dtype=float)
    box_lengths = np.asarray(box_lengths, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    n_atoms = len(positions)
    n_sel = int(mask.sum())
    volume = float(np.prod(box_lengths))

    labels = np.full(n_atoms, -1, dtype=int)

    base = {
        "n_atoms":                 n_atoms,
        "n_sp2":                   n_sel,
        "sp2_fraction":            (n_sel / n_atoms) if n_atoms else 0.0,
        "labels":                  labels,
        "n_clusters":              0,
        "n_clusters_min":          0,
        "sizes":                   np.array([], dtype=int),
        "largest_size":            0,
        "largest_fraction":        0.0,
        "mean_size":               0.0,
        "median_size":             0.0,
        "size_p90":                0.0,
        "clustered_fraction":      0.0,
        "cluster_number_density":  0.0,
        "radius_gyration_largest": 0.0,
        "largest_percolates":      False,
        "gap_estimate_eV":         0.0,
        "largest_atoms":           np.array([], dtype=int),
    }
    if n_sel == 0:
        return base

    sel_idx = np.where(mask)[0]          # índices globales de los sp²
    sel_pos = positions[sel_idx]
    edges = _sp2_edges(sel_pos, box_lengths, bond_cutoff)

    # Componentes conexas sobre el subgrafo de átomos sp².
    if len(edges):
        data = np.ones(len(edges))
        graph = coo_matrix(
            (data, (edges[:, 0], edges[:, 1])),
            shape=(n_sel, n_sel),
        )
        n_comp, comp_labels = connected_components(
            graph, directed=False, connection="weak"
        )
    else:
        n_comp = n_sel
        comp_labels = np.arange(n_sel)

    labels[sel_idx] = comp_labels

    sizes = np.bincount(comp_labels, minlength=n_comp)
    order = np.argsort(sizes)[::-1]
    sizes_sorted = sizes[order]

    largest_label = int(order[0])
    largest_local = np.where(comp_labels == largest_label)[0]
    largest_atoms = sel_idx[largest_local]
    largest_size = int(sizes_sorted[0])

    sizes_min = sizes_sorted[sizes_sorted >= min_cluster_size]
    n_clustered = int(sizes[sizes >= max(min_cluster_size, 2)].sum())

    rg = _radius_of_gyration(positions[largest_atoms], box_lengths)
    perc = _percolates(sel_pos, box_lengths, edges, largest_local)

    base.update({
        "n_clusters":              int(n_comp),
        "n_clusters_min":          int(len(sizes_min)),
        "sizes":                   sizes_sorted,
        "largest_size":            largest_size,
        "largest_fraction":        largest_size / n_sel,
        "mean_size":               float(sizes_sorted.mean()),
        "median_size":             float(np.median(sizes_sorted)),
        "size_p90":                float(np.percentile(sizes_sorted, 90)),
        "clustered_fraction":      n_clustered / n_sel,
        "cluster_number_density":  (n_comp / volume) if volume else 0.0,
        "radius_gyration_largest": rg,
        "largest_percolates":      bool(perc),
        "gap_estimate_eV":         estimate_gap_eV(largest_size),
        "largest_atoms":           largest_atoms,
    })
    return base


def find_sp2_clusters(
    frame: AtomicSystem,
    bond_cutoff: float = 1.85,
    sp2_coord: int = 3,
    coord_cutoff: float = 2.064,
    min_cluster_size: int = 1,
) -> dict:
    """Detecta y caracteriza los clusters sp² de un frame de LAMMPS.

    Si el frame no trae coordinación precalculada, se computa con
    ``coord_cutoff`` (mismo criterio que :mod:`ac_analyzer.analysis.coordination`).

    Parameters
    ----------
    frame : AtomicSystem
    bond_cutoff : radio de enlace C–C para conectar sp² (Å, default 1.85)
    sp2_coord : coordinación que define un sitio sp² (default 3)
    coord_cutoff : cutoff para coordinación si hay que calcularla (Å, default 2.064)
    min_cluster_size : tamaño mínimo para los conteos de agregados (default 1)

    Returns
    -------
    dict con claves:
        n_atoms, n_sp2, sp2_fraction,
        labels                  : (N,) id de cluster por átomo (-1 si no es sp²)
        n_clusters              : nº total de componentes conexas sp²
        n_clusters_min          : nº de clusters con tamaño ≥ min_cluster_size
        sizes                   : (n_clusters,) tamaños ordenados de mayor a menor
        largest_size            : átomos en el cluster mayor (M_max)
        largest_fraction        : largest_size / n_sp2
        mean_size, median_size, size_p90 : estadísticos de la distribución
        clustered_fraction      : fracción de sp² en clusters de ≥2 átomos
        cluster_number_density  : clusters por Å³
        radius_gyration_largest : Rg del cluster mayor (Å)
        largest_percolates      : True si el cluster mayor cruza la caja (PBC)
        gap_estimate_eV         : gap heurístico E_g ≈ 2|β|/√M (Robertson)
        largest_atoms           : (k,) índices del cluster mayor
    """
    coord = frame.coordination
    if coord is None or not np.asarray(coord).any():
        from .coordination import compute_coordination
        coord = compute_coordination(frame.positions, frame.box_lengths, coord_cutoff)

    mask = sp2_mask(coord, sp2_coord)
    return sp2_cluster_metrics(
        frame.positions,
        frame.box_lengths,
        mask,
        bond_cutoff=bond_cutoff,
        min_cluster_size=min_cluster_size,
    )
