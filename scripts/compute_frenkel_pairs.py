#!/usr/bin/env python3
"""
Calcula pares de Frenkel análogos por el método de Wigner-Seitz para cada run.

Para cada run en pka_range.csv (canónico, status OK):
  - referencia = dump en step_pre (pre-PKA)
  - recorre TODOS los dumps entre step_pre y step_post (con --stride para reducir)
  - N_FP_max   = máximo de N_FP durante la cascada (fase balística)
  - N_FP_final = N_FP en el último dump disponible (step_post)

Método: Wigner-Seitz generalizado a estructuras amorfas.
  Cada átomo actual se asigna al sitio de referencia más cercano (con PBC).
  Sitios con 0 átomos = vacantes; exceso por sitio = intersticiales.
  N_FP = N_vacantes = N_intersticiales  (por conservación de átomos).

Ref: Stukowski (2010), Modelling Simul. Mater. Sci. Eng. 18 015012.

Salida: frenkel_pairs.csv

Uso:
    python scripts/compute_frenkel_pairs.py
    python scripts/compute_frenkel_pairs.py --stride 3   # analizar 1 de cada 3 dumps
    python scripts/compute_frenkel_pairs.py --out mi_resultado.csv
    python scripts/compute_frenkel_pairs.py --runs 10kev_sp3_20_22_05  # solo un run
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from ac_analyzer.analysis.displacement import read_positions
from ac_analyzer.analysis.frenkel_pairs import wigner_seitz_trajectory

MUESTRAS = Path("muestras_ca")
_M_C_COEFF = 0.5 * 12.011 * 1.0364e-4 / 1000  # keV / (Å/ps)²
_DUMP_STEP_RE = re.compile(r"\.(\d+)$")

STATUSES_OK = {"OK", "NOMBRE_RARO", "OK_DISPLACEMENT"}


def ekin_real(v: float) -> float:
    return _M_C_COEFF * v ** 2


def find_dump(run_dir: Path, step: int) -> Path | None:
    candidates = list(run_dir.glob(f"dump.*.{step}"))
    for c in candidates:
        if "ballistic" in c.name:
            return c
    return candidates[0] if candidates else None


def list_full_dumps(run_dir: Path, step_min: int, step_max: int,
                    min_atoms: int = 10_000) -> list[tuple[int, Path]]:
    """All 'full' (non-displacement) dumps with step in [step_min, step_max], sorted.

    Displacement-only dumps contain far fewer atoms — excluded by min_atoms threshold.
    """
    out = []
    for p in run_dir.iterdir():
        if not p.is_file() or not p.name.startswith("dump."):
            continue
        m = _DUMP_STEP_RE.search(p.name)
        if not m:
            continue
        step = int(m.group(1))
        if step < step_min or step > step_max:
            continue
        # Read n_atoms from header line 4 (fast, no full parse)
        try:
            with p.open() as fh:
                lines = [fh.readline() for _ in range(4)]
            n_atoms = int(lines[3].strip())
        except Exception:
            continue
        if n_atoms < min_atoms:
            continue  # displacement-only dump
        out.append((step, p))
    out.sort(key=lambda t: t[0])
    return out


def process_run(row: dict, stride: int, verbose: bool) -> dict | None:
    run = row["dir_name"]
    step_pre  = int(row["step_pre"])
    step_post = int(row["step_post"])
    run_dir   = MUESTRAS / run

    if not run_dir.is_dir():
        return {"dir_name": run, "error": f"directorio no encontrado: {run_dir}"}

    dump_ref = find_dump(run_dir, step_pre)
    if dump_ref is None:
        return {"dir_name": run, "error": f"no hay dump en step {step_pre}"}

    t0 = time.perf_counter()
    ref = read_positions(dump_ref)

    all_dumps = list_full_dumps(run_dir, step_pre + 1, step_post)
    if not all_dumps:
        return {"dir_name": run, "error": "no hay dumps después de step_pre"}

    # Apply stride: keep reference + last frame always
    if stride > 1:
        selected = all_dumps[::stride]
        # Ensure last dump (step_post) is always included
        if all_dumps[-1] not in selected:
            selected.append(all_dumps[-1])
    else:
        selected = all_dumps

    # Load frames
    frames = []
    for _, p in selected:
        try:
            frames.append(read_positions(p))
        except Exception as e:
            if verbose:
                print(f"    [advertencia] no se pudo leer {p.name}: {e}")

    if not frames:
        return {"dir_name": run, "error": "no se pudieron cargar frames"}

    # Compute Frenkel pairs for all frames (tree built once)
    results = wigner_seitz_trajectory(ref, frames)

    nfp_values = [r["n_frenkel_pairs"] for r in results]
    idx_max    = int(np.argmax(nfp_values))
    n_fp_max   = nfp_values[idx_max]
    step_max   = results[idx_max]["timestep"]
    n_fp_final = results[-1]["n_frenkel_pairs"]
    step_final = results[-1]["timestep"]

    dt = time.perf_counter() - t0
    E_real = ekin_real(float(row["pka_v_pre"]))

    print(
        f"  {run:42s}  "
        f"N_FP_max={n_fp_max:5d}@step{step_max:7d}  "
        f"N_FP_final={n_fp_final:5d}  "
        f"dumps={len(frames):3d}  [{dt:.1f}s]"
    )

    return {
        "dir_name":      run,
        "E_keV":         float(row["E_keV"]),
        "E_real_keV":    round(E_real, 3),
        "sample_sp3":    row["sample_sp3"],
        "step_pre":      step_pre,
        "step_post":     step_post,
        "step_max_nfp":  step_max,
        "step_final":    step_final,
        "n_frenkel_max": n_fp_max,
        "n_frenkel_final": n_fp_final,
        "n_dumps_analyzed": len(frames),
        "stride":        stride,
        "final_state":   row.get("final_state", ""),
        "error":         "",
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Calcula pares de Frenkel (Wigner-Seitz) para todas las corridas.")
    ap.add_argument("--pka-range", default="pka_range.csv")
    ap.add_argument("--inventory", default="inventory.csv")
    ap.add_argument("--out",       default="frenkel_pairs.csv")
    ap.add_argument("--stride",    type=int, default=1,
                    help="Analizar 1 de cada STRIDE dumps (1=todos; 3-5 reduce tiempo ~3-5x)")
    ap.add_argument("--runs",      nargs="+", default=None,
                    help="Procesar solo estos dir_name (para pruebas)")
    ap.add_argument("--verbose",   action="store_true")
    args = ap.parse_args()

    # Load canonical status from inventory
    inv_status = {}
    with open(args.inventory) as f:
        for r in csv.DictReader(f):
            if r.get("canonical", "").strip().lower() in ("true", "1"):
                inv_status[r["dir_name"]] = r.get("status", "")

    rows_all = list(csv.DictReader(open(args.pka_range)))

    # Filter: canonical + OK status
    rows = []
    for r in rows_all:
        d = r["dir_name"]
        status = inv_status.get(d, "")
        if status not in STATUSES_OK:
            continue
        if args.runs and d not in args.runs:
            continue
        rows.append(r)

    print(f"Runs a procesar: {len(rows)} (stride={args.stride})")
    if args.stride > 1:
        print(f"  (stride={args.stride}: analizando ~1/{args.stride} de los dumps intermedios)")

    results = []
    errors  = []
    for i, row in enumerate(rows, 1):
        print(f"[{i:2d}/{len(rows)}] {row['dir_name']}")
        res = process_run(row, stride=args.stride, verbose=args.verbose)
        if res is None:
            errors.append({"dir_name": row["dir_name"], "error": "proceso retornó None"})
        elif res.get("error"):
            print(f"    ERROR: {res['error']}")
            errors.append(res)
        else:
            results.append(res)

    # Write output CSV
    out_path = Path(args.out)
    fieldnames = [
        "dir_name", "E_keV", "E_real_keV", "sample_sp3",
        "step_pre", "step_post",
        "n_frenkel_max", "step_max_nfp",
        "n_frenkel_final", "step_final",
        "n_dumps_analyzed", "stride", "final_state", "error",
    ]
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)
        for e in errors:
            writer.writerow({k: e.get(k, "") for k in fieldnames})

    print(f"\nResultados OK: {len(results)}  Errores: {len(errors)}")
    print(f"Guardado en: {out_path}")


if __name__ == "__main__":
    main()
