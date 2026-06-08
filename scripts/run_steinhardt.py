#!/usr/bin/env python3
"""CLI de validación: Steinhardt + Voronoi + clustering de defectos.

Requiere pyscal3 instalado (`pip install pyscal3` dentro de un venv).

Uso
---
    python scripts/run_steinhardt.py muestras/data_carbon_sp3_40.data
    python scripts/run_steinhardt.py muestras/data_carbon_sp3_40.data --cutoff 1.9
    python scripts/run_steinhardt.py muestras/data_carbon_sp3_40.data --output output/steinhardt_sp3_40
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ac_analyzer.core.reader import parse_lammps_data, parse_lammps_dump
from ac_analyzer.analysis.coordination import compute_coordination

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("run_steinhardt")


def parse_args():
    p = argparse.ArgumentParser(description="Steinhardt q_l + Voronoi + clustering de defectos.")
    p.add_argument("input", type=Path, help="Archivo .data o dump de LAMMPS")
    p.add_argument("--cutoff", type=float, default=2.064, help="Cutoff C-C en Å (default 2.064)")
    p.add_argument("--output", type=Path, default=Path("output/steinhardt"), help="Directorio de salida")
    p.add_argument("--skip-voronoi", action="store_true", help="Saltar análisis de Voronoi (más lento)")
    p.add_argument("--skip-clusters", action="store_true", help="Saltar clustering de defectos")
    return p.parse_args()


def load_frame(path: Path):
    """Detecta tipo de archivo (.data vs dump)."""
    if path.suffix == ".data" or "data" in path.name:
        return parse_lammps_data(path)
    return parse_lammps_dump(path)


def main():
    args = parse_args()

    if not args.input.exists():
        log.error("Archivo no encontrado: %s", args.input)
        sys.exit(1)

    args.output.mkdir(parents=True, exist_ok=True)

    # ── 1. Leer frame ───────────────────────────────────────────────────────
    log.info("Leyendo %s ...", args.input)
    frame = load_frame(args.input)
    log.info("  %d átomos, box=%s Å", frame.n_atoms, frame.box_lengths.round(2).tolist())

    # ── 2. Coordinación (referencia con scipy) ──────────────────────────────
    coord = compute_coordination(frame.positions, frame.box_lengths, cutoff=args.cutoff)
    print("\n── Coordinación (cKDTree) ──────────────────")
    print(f"  ⟨n⟩  : {coord.mean():.3f}")
    print(f"  sp³  : {(coord == 4).sum() / len(coord) * 100:6.2f}%")
    print(f"  sp²  : {(coord == 3).sum() / len(coord) * 100:6.2f}%")
    print(f"  sp   : {(coord == 2).sum() / len(coord) * 100:6.2f}%")
    print(f"  def  : {((coord < 2) | (coord > 4)).sum() / len(coord) * 100:6.2f}%")

    # ── 3. Steinhardt q_l ───────────────────────────────────────────────────
    try:
        from ac_analyzer.analysis.steinhardt import (
            compute_steinhardt, classify_hybridization, steinhardt_stats,
        )
    except ImportError as e:
        log.error("%s", e)
        sys.exit(1)

    log.info("Calculando Steinhardt q3/q4/q6 (averaged) ...")
    t0 = time.perf_counter()
    q_data = compute_steinhardt(frame, q_values=(3, 4, 6), cutoff=args.cutoff, averaged=True)
    log.info("  Steinhardt en %.1f s", time.perf_counter() - t0)

    stats = steinhardt_stats(q_data)
    print("\n── Steinhardt (medias ± std) ──────────────────")
    for q in (3, 4, 6):
        m, s = stats[f"q{q}_mean"], stats[f"q{q}_std"]
        ma, sa = stats[f"q{q}_avg_mean"], stats[f"q{q}_avg_std"]
        print(f"  q{q}      : {m:.4f} ± {s:.4f}    q{q}_avg : {ma:.4f} ± {sa:.4f}")

    labels = classify_hybridization(q_data)
    print("\n── Clasificación por q4_avg / q6_avg ──────────────")
    for tag in ("sp3", "sp2", "amorphous"):
        n = int((labels == tag).sum())
        print(f"  {tag:9s}: {n / len(labels) * 100:6.2f}%  ({n:,})")

    # Guardar por átomo
    df = pd.DataFrame({
        "atom_id": frame.atom_id,
        "coord":   coord,
        "q3":      q_data["q3"],
        "q4":      q_data["q4"],
        "q6":      q_data["q6"],
        "q3_avg":  q_data["q3_avg"],
        "q4_avg":  q_data["q4_avg"],
        "q6_avg":  q_data["q6_avg"],
        "label":   labels,
    })

    # ── 4. Voronoi ──────────────────────────────────────────────────────────
    if not args.skip_voronoi:
        from ac_analyzer.analysis.voronoi import (
            compute_voronoi, voronoi_stats, free_volume_atoms,
        )
        log.info("Calculando Voronoi ...")
        t0 = time.perf_counter()
        vor = compute_voronoi(frame)
        log.info("  Voronoi en %.1f s", time.perf_counter() - t0)

        vs = voronoi_stats(vor)
        print("\n── Voronoi ───────────────────────────────────")
        print(f"  vol/átomo  : {vs['vol_mean']:.3f} ± {vs['vol_std']:.3f} Å³  (median {vs['vol_median']:.3f})")
        print(f"  caras/átomo: {vs['faces_mean']:.2f} ± {vs['faces_std']:.2f}")

        df["vor_volume"] = vor["volume"]
        df["vor_faces"]  = vor["n_faces"]
        df["high_vol"]   = free_volume_atoms(vor, percentile=95.0)

    # ── 5. Clustering de defectos ───────────────────────────────────────────
    if not args.skip_clusters:
        from ac_analyzer.analysis.defect_clustering import find_defect_clusters
        defect_mask = (coord < 3) | (coord > 4)
        log.info("Clustering de %d defectos ...", int(defect_mask.sum()))
        clusters = find_defect_clusters(frame, defect_mask, cutoff=2.5)
        print("\n── Clusters de defectos ──────────────────────")
        print(f"  Total clusters    : {clusters['n_clusters']}")
        print(f"  Cluster más grande: {clusters['largest_size']} átomos")
        print(f"  R_g (cluster max) : {clusters['radius_gyration']:.2f} Å")
        df["cluster_id"] = clusters["cluster_id"]

    # ── 6. Guardar CSV ──────────────────────────────────────────────────────
    csv_path = args.output / f"steinhardt_{args.input.stem}.csv"
    df.to_csv(csv_path, index=False, float_format="%.6f")
    log.info("Guardado → %s", csv_path)


if __name__ == "__main__":
    main()
