#!/usr/bin/env python3
"""
Calcula N_displaced (átomos desplazados) en el step final de cada run.

Para cada run en pka_range.csv:
  - referencia = dump en step_pre (el mismo que usa pka_range.py)
  - final      = dump en step_post (último step analizado)
  - umbral     = auto_threshold sobre la distribución de |Δr|
  - N_displaced = átomos con |Δr| > umbral

Salida: n_displaced.csv (una fila por run)

Uso:
    python scripts/compute_n_displaced.py
    python scripts/compute_n_displaced.py --manual-threshold 1.0
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from ac_analyzer.analysis.displacement import (
    auto_threshold,
    displacements_pbc,
    read_positions,
)

MUESTRAS = Path("muestras_ca")


def find_dump(run_dir: Path, step: int) -> Path | None:
    """Busca el dump de un step concreto en run_dir (cualquier prefijo)."""
    candidates = list(run_dir.glob(f"dump.*.{step}"))
    # preferir dumps balísticos sobre relax
    for c in candidates:
        if "ballistic" in c.name:
            return c
    return candidates[0] if candidates else None


def process_run(row: dict, threshold_override: float | None) -> dict:
    run = row["dir_name"]
    step_pre = int(row["step_pre"])
    step_post = int(row["step_post"])
    run_dir = MUESTRAS / run

    dump_pre = find_dump(run_dir, step_pre)
    dump_post = find_dump(run_dir, step_post)

    if dump_pre is None:
        return {"dir_name": run, "error": f"no dump at step {step_pre}"}
    if dump_post is None:
        return {"dir_name": run, "error": f"no dump at step {step_post}"}

    t0 = time.perf_counter()
    ref   = read_positions(dump_pre)
    final = read_positions(dump_post)
    dt = time.perf_counter() - t0

    dr  = displacements_pbc(ref, final)
    mag = np.linalg.norm(dr, axis=1)

    thr = auto_threshold(mag)
    threshold = threshold_override if threshold_override else thr.threshold

    n_disp = int((mag > threshold).sum())
    max_dr = float(mag.max())
    mean_dr_disp = float(mag[mag > threshold].mean()) if n_disp else 0.0

    print(f"  {run:40s}  N={n_disp:5d}  thr={threshold:.3f}Å  max={max_dr:.1f}Å  [{dt:.1f}s]")
    return {
        "dir_name": run,
        "E_keV": row["E_keV"],
        "sample_sp3": row["sample_sp3"],
        "step_pre": step_pre,
        "step_post": step_post,
        "n_displaced": n_disp,
        "threshold_A": round(threshold, 4),
        "threshold_method": "manual" if threshold_override else thr.method,
        "max_dr_A": round(max_dr, 3),
        "mean_dr_displaced_A": round(mean_dr_disp, 3),
        "error": "",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--range", default="pka_range.csv")
    ap.add_argument("--out", default="n_displaced.csv")
    ap.add_argument("--manual-threshold", type=float, default=None,
                    help="Umbral fijo en Å (anula auto_threshold)")
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.range)))
    print(f"Procesando {len(rows)} runs...\n")

    results = []
    for row in rows:
        try:
            results.append(process_run(row, args.manual_threshold))
        except Exception as e:
            print(f"  ERROR en {row['dir_name']}: {e}")
            results.append({"dir_name": row["dir_name"], "error": str(e)})

    ok  = [r for r in results if not r.get("error")]
    err = [r for r in results if r.get("error")]

    fieldnames = ["dir_name", "E_keV", "sample_sp3", "step_pre", "step_post",
                  "n_displaced", "threshold_A", "threshold_method",
                  "max_dr_A", "mean_dr_displaced_A", "error"]
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(results)

    print(f"\nOK: {len(ok)}   Errores: {len(err)}")
    if err:
        for r in err:
            print(f"  FAIL  {r['dir_name']}: {r['error']}")
    print(f"\nGuardado: {args.out}")


if __name__ == "__main__":
    main()
