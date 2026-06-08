#!/usr/bin/env python3
"""Análisis Steinhardt + Voronoi + clustering sobre una trayectoria completa.

Procesa todos los dumps en un directorio (ordenados por timestep), exporta:
  - 1 CSV por frame con per-atom data (q3/q4/q6 avg, voronoi vol/faces, cluster_id)
  - 1 CSV resumen con stats agregadas por frame

Uso
---
    python scripts/run_trajectory_steinhardt.py muestras/20kev_sp3_20/ \
        --output output/20kev_sp3_20/steinhardt/
"""

import argparse
import logging
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ac_analyzer.core.reader import parse_lammps_dump
from ac_analyzer.analysis.coordination import compute_coordination, hybridization_stats
from ac_analyzer.analysis.steinhardt import (
    classify_hybridization, compute_steinhardt, steinhardt_stats,
)
from ac_analyzer.analysis.voronoi import compute_voronoi, voronoi_stats
from ac_analyzer.analysis.defect_clustering import find_defect_clusters

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("run_traj_steinhardt")


def parse_args():
    p = argparse.ArgumentParser(description="Steinhardt + Voronoi + clustering sobre trayectoria.")
    p.add_argument("directory", type=Path, help="Directorio con dumps de LAMMPS")
    p.add_argument("--pattern", default="dump.*", help="Glob pattern (default 'dump.*')")
    p.add_argument("--cutoff", type=float, default=2.064, help="Cutoff C-C (default 2.064 Å)")
    p.add_argument("--output", type=Path, required=True, help="Directorio de salida")
    p.add_argument("--skip-voronoi", action="store_true")
    p.add_argument("--skip-clusters", action="store_true")
    return p.parse_args()


def sort_key(path: Path) -> tuple:
    """Ordenar dumps por (fase, timestep): primero ballistic, luego relax."""
    name = path.name
    phase_order = 0 if "ballistic" in name else (1 if "relax" in name else 2)
    m = re.search(r"\.(\d+)$", name)
    ts = int(m.group(1)) if m else 0
    return (phase_order, ts)


def process_frame(path: Path, cutoff: float, do_vor: bool, do_clu: bool) -> dict:
    """Procesa un dump y devuelve resumen + DataFrame per-atom."""
    log.info("→ %s", path.name)

    t0 = time.perf_counter()
    frame = parse_lammps_dump(path)
    log.info("   leído (%d atoms) en %.1fs", frame.n_atoms, time.perf_counter() - t0)

    # Coordinación: usar c_coord del dump si está; si no, recalcular
    if frame.coordination.any():
        coord = frame.coordination
    else:
        coord = compute_coordination(frame.positions, frame.box_lengths, cutoff=cutoff)

    coord_stats = hybridization_stats(coord)

    # Steinhardt
    t0 = time.perf_counter()
    q = compute_steinhardt(frame, q_values=(3, 4, 6), cutoff=cutoff, averaged=True)
    log.info("   Steinhardt en %.1fs", time.perf_counter() - t0)
    st_stats = steinhardt_stats(q)
    labels = classify_hybridization(q)

    df = pd.DataFrame({
        "atom_id": frame.atom_id,
        "type":    frame.atom_type,
        "x":       frame.positions[:, 0],
        "y":       frame.positions[:, 1],
        "z":       frame.positions[:, 2],
        "coord":   coord,
        "q3":      q["q3"],
        "q4":      q["q4"],
        "q6":      q["q6"],
        "q3_avg":  q["q3_avg"],
        "q4_avg":  q["q4_avg"],
        "q6_avg":  q["q6_avg"],
        "label":   labels,
    })

    summary = {
        "dump":         path.name,
        "timestep":     frame.timestep,
        "n_atoms":      frame.n_atoms,
        "mean_coord":   coord_stats["mean_coord"],
        "sp3_percent":  coord_stats["sp3_percent"],
        "sp2_percent":  coord_stats["sp2_percent"],
        "sp_percent":   coord_stats["sp_percent"],
        "def_percent":  coord_stats["defect_percent"],
        "stein_sp3_percent": float((labels == "sp3").sum()) / frame.n_atoms * 100,
        "stein_sp2_percent": float((labels == "sp2").sum()) / frame.n_atoms * 100,
        "stein_amorph_percent": float((labels == "amorphous").sum()) / frame.n_atoms * 100,
        **{f"stein_{k}": v for k, v in st_stats.items()},
    }

    if do_vor:
        t0 = time.perf_counter()
        vor = compute_voronoi(frame)
        log.info("   Voronoi en %.1fs", time.perf_counter() - t0)
        df["vor_volume"] = vor["volume"]
        df["vor_faces"]  = vor["n_faces"]
        vs = voronoi_stats(vor)
        summary.update({f"vor_{k}": v for k, v in vs.items()})

    if do_clu:
        defect_mask = (coord < 3) | (coord > 4)
        t0 = time.perf_counter()
        clu = find_defect_clusters(frame, defect_mask, cutoff=2.5)
        log.info("   Clustering en %.1fs", time.perf_counter() - t0)
        df["cluster_id"] = clu["cluster_id"]
        summary.update({
            "n_defect_atoms": int(defect_mask.sum()),
            "n_clusters":     clu["n_clusters"],
            "largest_size":   clu["largest_size"],
            "rg_largest":     clu["radius_gyration"],
        })

    return summary, df


def main():
    args = parse_args()
    if not args.directory.exists():
        log.error("Directorio no existe: %s", args.directory)
        sys.exit(1)

    args.output.mkdir(parents=True, exist_ok=True)

    dumps = sorted(args.directory.glob(args.pattern), key=sort_key)
    dumps = [d for d in dumps if d.is_file() and "slurm" not in d.name]
    if not dumps:
        log.error("No se encontraron dumps con patrón %s en %s", args.pattern, args.directory)
        sys.exit(1)

    log.info("Procesando %d dumps:", len(dumps))
    for d in dumps:
        log.info("  - %s", d.name)
    print()

    summaries = []
    for d in dumps:
        summary, df = process_frame(
            d, args.cutoff, not args.skip_voronoi, not args.skip_clusters,
        )
        summaries.append(summary)
        out_csv = args.output / f"atoms_{d.name}.csv"
        df.to_csv(out_csv, index=False, float_format="%.6f")
        log.info("   guardado → %s", out_csv.name)
        print()

    summary_df = pd.DataFrame(summaries)
    summary_path = args.output / "summary.csv"
    summary_df.to_csv(summary_path, index=False, float_format="%.6f")
    log.info("Resumen guardado → %s", summary_path)

    print("\n══ Resumen ═══════════════════════════════════════════════════════")
    cols = ["dump", "timestep", "sp3_percent", "sp2_percent", "def_percent"]
    if not args.skip_voronoi:
        cols += ["vor_vol_mean"]
    if not args.skip_clusters:
        cols += ["n_clusters", "largest_size", "rg_largest"]
    print(summary_df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
