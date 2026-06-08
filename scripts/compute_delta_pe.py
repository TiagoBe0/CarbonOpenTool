#!/usr/bin/env python3
"""
Calcula la energía potencial almacenada por la cascada:

  ΔPE_total   = Σ(PE_post - PE_pre)  sobre todos los átomos  [eV]
  ΔPE_disp    = ΔPE_total / N_displaced                       [eV/átomo desplazado]
  eficiencia  = ΔPE_total / E_PKA_real                        [adimensional]

La columna c_pe_atom en los dumps es la energía potencial por átomo
calculada online por LAMMPS con el potencial AIREBO/ReaxFF.

Salida: delta_pe.csv
"""

from __future__ import annotations

import csv
import time
from pathlib import Path

import numpy as np

MUESTRAS = Path("muestras_ca")
_M_C_COEFF = 0.5 * 12.011 * 1.0364e-4 / 1000   # keV / (Å/ps)²


def ekin_real(v: float) -> float:
    return _M_C_COEFF * v ** 2


def parse_dump_pe(path: Path) -> np.ndarray:
    """Lee c_pe_atom de un dump LAMMPS. Devuelve array ordenado por atom_id."""
    with open(path) as f:
        lines = f.readlines()

    # buscar cabecera ATOMS
    header_idx = next(i for i, l in enumerate(lines) if l.startswith("ITEM: ATOMS"))
    cols = lines[header_idx].split()[2:]   # quitar "ITEM:" y "ATOMS"

    id_col = cols.index("id")
    pe_col = cols.index("c_pe_atom")

    data = []
    for line in lines[header_idx + 1:]:
        parts = line.split()
        if not parts:
            continue
        data.append((int(parts[id_col]), float(parts[pe_col])))

    data.sort(key=lambda x: x[0])
    return np.array([pe for _, pe in data])


def find_dump(run_dir: Path, step: int) -> Path | None:
    candidates = list(run_dir.glob(f"dump.*.{step}"))
    for c in candidates:
        if "ballistic" in c.name:
            return c
    return candidates[0] if candidates else None


def process_run(row: dict, ndisp_lookup: dict) -> dict:
    run       = row["dir_name"]
    step_pre  = int(row["step_pre"])
    step_post = int(row["step_post"])
    v_pka     = float(row["pka_v_pre"])
    E_real_keV = ekin_real(v_pka)
    run_dir   = MUESTRAS / run

    dump_pre  = find_dump(run_dir, step_pre)
    dump_post = find_dump(run_dir, step_post)

    if dump_pre is None or dump_post is None:
        return {"dir_name": run, "error": "dump missing"}

    t0 = time.perf_counter()
    pe_pre  = parse_dump_pe(dump_pre)
    pe_post = parse_dump_pe(dump_post)
    dt = time.perf_counter() - t0

    delta_pe = pe_post - pe_pre          # por átomo
    dpe_total = float(delta_pe.sum())    # eV

    nd = ndisp_lookup.get(run)
    dpe_per_disp = dpe_total / nd if nd and nd > 0 else None
    efficiency   = dpe_total / (E_real_keV * 1000) if E_real_keV > 0 else None

    print(f"  {run:40s}  ΔPE={dpe_total:+8.1f}eV  eff={efficiency:+.4f}  [{dt:.1f}s]")
    return {
        "dir_name":        run,
        "E_keV":           row["E_keV"],
        "sample_sp3":      row["sample_sp3"],
        "E_real_keV":      round(E_real_keV, 3),
        "step_pre":        step_pre,
        "step_post":       step_post,
        "dpe_total_eV":    round(dpe_total, 3),
        "dpe_per_disp_eV": round(dpe_per_disp, 4) if dpe_per_disp is not None else "",
        "efficiency":      round(efficiency, 5)    if efficiency   is not None else "",
        "error":           "",
    }


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--range",  default="pka_range.csv")
    ap.add_argument("--ndisp",  default="n_displaced_thr1A.csv")
    ap.add_argument("--out",    default="delta_pe.csv")
    args = ap.parse_args()

    range_rows = list(csv.DictReader(open(args.range)))
    ndisp_lookup = {r["dir_name"]: int(r["n_displaced"])
                    for r in csv.DictReader(open(args.ndisp))}

    print(f"Procesando {len(range_rows)} runs...\n")
    results = []
    for row in range_rows:
        try:
            results.append(process_run(row, ndisp_lookup))
        except Exception as e:
            print(f"  ERROR {row['dir_name']}: {e}")
            results.append({"dir_name": row["dir_name"], "error": str(e)})

    ok  = [r for r in results if not r.get("error")]
    err = [r for r in results if r.get("error")]

    fieldnames = ["dir_name", "E_keV", "sample_sp3", "E_real_keV",
                  "step_pre", "step_post",
                  "dpe_total_eV", "dpe_per_disp_eV", "efficiency", "error"]
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(results)

    print(f"\nOK: {len(ok)}   Errores: {len(err)}")
    if err:
        for r in err: print(f"  FAIL  {r['dir_name']}: {r['error']}")
    print(f"Guardado: {args.out}")


if __name__ == "__main__":
    main()
