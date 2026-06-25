"""Implementación de los subcomandos del CLI `ca`.

Cada función `cmd_*` recibe el `argparse.Namespace` ya parseado, orquesta los
módulos de `ac_analyzer` sobre las corridas descubiertas y escribe CSVs. El
graficado NO se hace acá: los CSVs quedan listos para los scripts de graficado.
"""

from __future__ import annotations

import copy
import csv
import sys
from pathlib import Path

from tqdm import tqdm

from .discovery import Run, discover_runs


# ---------------------------------------------------------------------------
# Utilidades comunes
# ---------------------------------------------------------------------------

def _log(msg: str) -> None:
    """Imprime sin romper barras de progreso activas."""
    tqdm.write(msg)


def _runs_or_exit(base: Path) -> list[Run]:
    runs = discover_runs(base)
    if not runs:
        _log(f"No se encontraron corridas con dumps en {base}")
        sys.exit(1)
    _log(f"Corridas encontradas: {len(runs)}")
    return runs


def _bar(runs: list[Run], label: str):
    """Barra de progreso sobre corridas, mostrando el nombre actual."""
    return tqdm(runs, desc=label, unit="corrida", dynamic_ncols=True)


def _select_dumps(run: Run, which: str, stride: int):
    """Devuelve la lista de dumps a procesar según `which`."""
    if which == "first":
        return [run.first]
    if which == "last":
        return [run.last]
    # "all" — submuestreado por stride, garantizando incluir el último
    sel = run.dumps[::stride]
    if run.last not in sel:
        sel.append(run.last)
    return sel


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


# ---------------------------------------------------------------------------
# inventory — resumen de una fila por corrida
# ---------------------------------------------------------------------------

def cmd_inventory(args) -> None:
    from ..core.reader import parse_lammps_dump

    runs = _runs_or_exit(args.base)
    rows = []
    for run in _bar(runs, "inventario"):
        n_atoms = -1
        try:
            frame = parse_lammps_dump(run.first.path)
            n_atoms = frame.n_atoms
        except Exception as e:  # noqa: BLE001
            _log(f"  [aviso] {run.name}: no se pudo leer el primer dump ({e})")
        rows.append({
            "corrida": run.name,
            "energia_keV": run.energy_keV,
            "sp3": run.sample_sp3,
            "n_dumps": run.n_dumps,
            "step_min": run.first.timestep,
            "step_max": run.last.timestep,
            "n_atoms": n_atoms,
        })

    out = args.out / "inventario.csv"
    _write_csv(out, list(rows[0].keys()), rows)
    _log(f"Inventario escrito → {out}")


# ---------------------------------------------------------------------------
# rdf — g(r) por corrida
# ---------------------------------------------------------------------------

def cmd_rdf(args) -> None:
    import numpy as np
    from ..core.reader import parse_lammps_dump
    from ..analysis.rdf import rdf_from_frame

    runs = _runs_or_exit(args.base)
    out_dir = args.out / "rdf"
    for run in _bar(runs, "g(r)"):
        if args.frame == "all":
            dumps = _select_dumps(run, "all", args.stride)
        else:
            dumps = [run.last if args.frame == "last" else run.first]

        r = None
        g_list, last_err = [], None
        inner = tqdm(dumps, desc=run.name, unit="frame", leave=False) if len(dumps) > 1 else dumps
        for d in inner:
            try:
                frame = parse_lammps_dump(d.path)
                r, g_r, last_err = rdf_from_frame(frame, r_max=args.r_max, n_bins=args.n_bins)
                g_list.append(g_r)
            except Exception as e:  # noqa: BLE001
                _log(f"  [error] {run.name} paso {d.timestep}: {e}")
        if not g_list:
            continue

        g_arr = np.array(g_list)
        g_mean = g_arr.mean(axis=0)
        # error = dispersión entre frames si hay varios; si no, el error del propio g(r)
        g_err = g_arr.std(axis=0) if len(g_list) > 1 else last_err
        rows = [
            {"r_angstrom": f"{ri:.6f}", "g_r": f"{gi:.6f}", "g_r_error": f"{ei:.6f}"}
            for ri, gi, ei in zip(r, g_mean, g_err)
        ]
        _write_csv(out_dir / f"{run.name}.csv", ["r_angstrom", "g_r", "g_r_error"], rows)
    _log(f"CSVs de g(r) → {out_dir}/")


# ---------------------------------------------------------------------------
# coord — hibridación sp2/sp3 a lo largo de la trayectoria
# ---------------------------------------------------------------------------

def cmd_coord(args) -> None:
    from ..core.reader import parse_lammps_dump
    from ..analysis.coordination import add_coordination, hybridization_stats

    runs = _runs_or_exit(args.base)
    out_dir = args.out / "coord"
    summary = []
    for run in _bar(runs, "sp2/sp3"):
        dumps = _select_dumps(run, args.frame, args.stride)
        rows = []
        inner = tqdm(dumps, desc=run.name, unit="frame", leave=False) if len(dumps) > 1 else dumps
        for d in inner:
            try:
                frame = parse_lammps_dump(d.path)
            except Exception as e:  # noqa: BLE001
                _log(f"  [error] {run.name} paso {d.timestep}: {e}")
                continue
            if not frame.coordination.any():
                frame = add_coordination(frame, cutoff=args.cutoff)
            s = hybridization_stats(frame.coordination)
            rows.append({
                "timestep": d.timestep,
                "n_atoms": s["n_atoms"],
                "mean_coord": f"{s['mean_coord']:.4f}",
                "sp2_percent": f"{s['sp2_percent']:.4f}",
                "sp3_percent": f"{s['sp3_percent']:.4f}",
                "defect_percent": f"{s['defect_percent']:.4f}",
                "elastic_modulus_rel": f"{s['elastic_modulus_rel']:.4f}",
            })
        if not rows:
            continue
        _write_csv(out_dir / f"{run.name}.csv", list(rows[0].keys()), rows)
        last = rows[-1]
        summary.append({
            "corrida": run.name, "energia_keV": run.energy_keV, "sp3": run.sample_sp3,
            "timestep": last["timestep"], "sp2_percent": last["sp2_percent"],
            "sp3_percent": last["sp3_percent"], "defect_percent": last["defect_percent"],
            "mean_coord": last["mean_coord"],
        })

    if summary:
        _write_csv(args.out / "coord_resumen.csv", list(summary[0].keys()), summary)
    _log(f"CSVs por corrida → {out_dir}/   |   resumen → {args.out}/coord_resumen.csv")


# ---------------------------------------------------------------------------
# frenkel — pares de Frenkel y átomos desplazados a lo largo de la trayectoria
# ---------------------------------------------------------------------------

def cmd_frenkel(args) -> None:
    import numpy as np
    from ..analysis.displacement import read_positions, displacements_pbc
    from ..analysis.frenkel_pairs import wigner_seitz_frenkel_pairs

    runs = _runs_or_exit(args.base)
    out_dir = args.out / "frenkel"
    disp_col = f"n_displaced_gt_{args.threshold:g}A"
    summary = []
    for run in _bar(runs, "Frenkel"):
        if run.n_dumps < 2:
            _log(f"  {run.name}: <2 dumps, se omite")
            continue
        try:
            ref = read_positions(run.first.path)
        except Exception as e:  # noqa: BLE001
            _log(f"  {run.name}: [error] referencia ilegible ({e})")
            continue

        frames = run.dumps[1::args.stride]
        if run.last not in frames:
            frames.append(run.last)

        rows = []
        inner = tqdm(frames, desc=run.name, unit="frame", leave=False) if len(frames) > 1 else frames
        for d in inner:
            try:
                cur = read_positions(d.path)
                fp = wigner_seitz_frenkel_pairs(ref, cur)
                dr = displacements_pbc(ref, cur)
                n_disp = int((np.linalg.norm(dr, axis=1) > args.threshold).sum())
            except Exception as e:  # noqa: BLE001
                _log(f"  [error] {run.name} paso {d.timestep}: {e}")
                continue
            rows.append({
                "timestep": d.timestep,
                "n_frenkel_pairs": fp["n_frenkel_pairs"],
                "n_vacancies": fp["n_vacancies"],
                "n_interstitials": fp["n_interstitials"],
                disp_col: n_disp,
            })
        if not rows:
            continue
        _write_csv(out_dir / f"{run.name}.csv", list(rows[0].keys()), rows)
        last = rows[-1]
        summary.append({
            "corrida": run.name, "energia_keV": run.energy_keV, "sp3": run.sample_sp3,
            "timestep_final": last["timestep"],
            "n_frenkel_pairs_final": last["n_frenkel_pairs"],
            "n_displaced_final": last[disp_col],
        })

    if summary:
        _write_csv(args.out / "frenkel_resumen.csv", list(summary[0].keys()), summary)
    _log(f"CSVs por corrida → {out_dir}/   |   resumen → {args.out}/frenkel_resumen.csv")


# ---------------------------------------------------------------------------
# sp2 — clusters de átomos sp² (orden de medio alcance, grafitización)
# ---------------------------------------------------------------------------

def cmd_sp2(args) -> None:
    """Detecta clusters sp² conectados a lo largo de la trayectoria.

    Métricas clave para daño por radiación (Robertson, PRB 35, 2946 (1987)):
    tamaño del cluster mayor, densidad de clusters, fracción agrupada y un
    estimador del gap E_g ∝ 1/√M. El crecimiento del cluster mayor o de la
    fracción agrupada señala grafitización inducida por la cascada.
    """
    from ..core.reader import parse_lammps_dump
    from ..analysis.coordination import add_coordination
    from ..analysis.sp2_clusters import find_sp2_clusters

    runs = _runs_or_exit(args.base)
    out_dir = args.out / "sp2"
    summary = []
    for run in _bar(runs, "clusters sp2"):
        dumps = _select_dumps(run, args.frame, args.stride)
        rows = []
        inner = tqdm(dumps, desc=run.name, unit="frame", leave=False) if len(dumps) > 1 else dumps
        for d in inner:
            try:
                frame = parse_lammps_dump(d.path)
            except Exception as e:  # noqa: BLE001
                _log(f"  [error] {run.name} paso {d.timestep}: {e}")
                continue
            if not frame.coordination.any():
                frame = add_coordination(frame, cutoff=args.cutoff)
            m = find_sp2_clusters(
                frame,
                bond_cutoff=args.bond_cutoff,
                coord_cutoff=args.cutoff,
                min_cluster_size=args.min_size,
            )
            rows.append({
                "timestep": d.timestep,
                "n_sp2": m["n_sp2"],
                "sp2_fraction": f"{m['sp2_fraction']:.4f}",
                "n_clusters": m["n_clusters"],
                "n_clusters_min": m["n_clusters_min"],
                "largest_size": m["largest_size"],
                "largest_fraction": f"{m['largest_fraction']:.4f}",
                "mean_size": f"{m['mean_size']:.4f}",
                "median_size": f"{m['median_size']:.4f}",
                "size_p90": f"{m['size_p90']:.4f}",
                "clustered_fraction": f"{m['clustered_fraction']:.4f}",
                "cluster_number_density": f"{m['cluster_number_density']:.6e}",
                "radius_gyration_largest": f"{m['radius_gyration_largest']:.4f}",
                "largest_percolates": int(m["largest_percolates"]),
                "gap_estimate_eV": f"{m['gap_estimate_eV']:.4f}",
            })
        if not rows:
            continue
        _write_csv(out_dir / f"{run.name}.csv", list(rows[0].keys()), rows)
        last = rows[-1]
        summary.append({
            "corrida": run.name, "energia_keV": run.energy_keV, "sp3": run.sample_sp3,
            "timestep": last["timestep"],
            "n_clusters": last["n_clusters"],
            "largest_size": last["largest_size"],
            "largest_fraction": last["largest_fraction"],
            "clustered_fraction": last["clustered_fraction"],
            "cluster_number_density": last["cluster_number_density"],
            "largest_percolates": last["largest_percolates"],
            "gap_estimate_eV": last["gap_estimate_eV"],
        })

    if summary:
        _write_csv(args.out / "sp2_resumen.csv", list(summary[0].keys()), summary)
    _log(f"CSVs por corrida → {out_dir}/   |   resumen → {args.out}/sp2_resumen.csv")


# ---------------------------------------------------------------------------
# all — corre todos los análisis sobre el mismo directorio, en una pasada
# ---------------------------------------------------------------------------

def cmd_all(args) -> None:
    _log("══ inventory ══")
    cmd_inventory(args)

    _log("══ rdf ══")
    a = copy.copy(args)
    a.frame = "last"          # rdf solo acepta first/last; en 'all' usamos last
    cmd_rdf(a)

    _log("══ coord (sp2/sp3) ══")
    a = copy.copy(args)
    a.frame = args.coord_frame
    cmd_coord(a)

    _log("══ sp2 (clusters) ══")
    a = copy.copy(args)
    a.frame = args.coord_frame
    cmd_sp2(a)

    _log("══ frenkel ══")
    cmd_frenkel(args)

    _log("\nTodo listo. CSVs en " + str(args.out) + "/")
