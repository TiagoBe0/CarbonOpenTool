#!/usr/bin/env python3
"""
Calcula Δsp³ / Δsp² pre-post para cada corrida con dumps 'full' válidos.

Lee inventory.csv, filtra las corridas analizables (OK / E_INCONSISTENTE /
NOMBRE_RARO), y para cada una abre el primer dump y el último dump 'full',
cuenta átomos por coordinación (columna c_coord ya provista por LAMMPS),
y reporta fracciones sp¹/sp²/sp³/otros pre y post.

Salida: delta_sp3.csv

Uso:
    python scripts/delta_sp3.py
    python scripts/delta_sp3.py --inventory inventory.csv --out delta_sp3.csv
"""

from __future__ import annotations

import argparse
import csv
import re
from collections import Counter
from dataclasses import dataclass, asdict
from pathlib import Path


DUMP_RE = re.compile(r"^dump\..*?\.(\d+)$")
RELAX_RE = re.compile(r"^dump\.relax")
STATUSES_OK = {"OK", "NOMBRE_RARO"}


@dataclass
class DeltaResult:
    dir_name: str
    E_keV: float           # E_inferida si era inconsistente, si no E_nominal
    sample_sp3: str
    final_state: str       # "relax" o "ballistic_hot"
    n_atoms_pre: int
    n_atoms_post: int
    step_pre: int
    step_post: int
    sp1_pre: float
    sp2_pre: float
    sp3_pre: float
    other_pre: float       # coord < 2 ó > 4
    sp1_post: float
    sp2_post: float
    sp3_post: float
    other_post: float
    delta_sp3: float       # post - pre
    delta_sp2: float
    delta_sp1: float
    delta_other: float
    notes: str


def find_dumps(d: Path) -> list[tuple[int, Path]]:
    out = []
    for p in d.iterdir():
        if not p.is_file() or not p.name.startswith("dump."):
            continue
        m = DUMP_RE.match(p.name)
        if m:
            out.append((int(m.group(1)), p))
    out.sort()
    return out


def is_full_dump(path: Path) -> tuple[bool, int, int]:
    """Devuelve (is_full, timestep, n_atoms). is_full=False si las columnas
    incluyen 'Displacement' (dump filtrado)."""
    timestep = -1
    n_atoms = -1
    with path.open() as f:
        for _ in range(20):
            line = f.readline()
            if not line:
                return False, timestep, n_atoms
            if "TIMESTEP" in line:
                timestep = int(f.readline().strip())
            elif "NUMBER OF ATOMS" in line:
                n_atoms = int(f.readline().strip())
            elif line.startswith("ITEM: ATOMS"):
                if "Displacement" in line:
                    return False, timestep, n_atoms
                return True, timestep, n_atoms
    return False, timestep, n_atoms


def coord_histogram(path: Path) -> Counter:
    """Cuenta átomos por valor entero de c_coord. Devuelve Counter."""
    hist: Counter[int] = Counter()
    with path.open() as f:
        cols = None
        for _ in range(20):
            line = f.readline()
            if not line:
                return hist
            if line.startswith("ITEM: ATOMS"):
                cols = line.strip().split()[2:]
                break
        if cols is None or "c_coord" not in cols:
            return hist
        ic = cols.index("c_coord")
        for line in f:
            parts = line.split()
            if len(parts) <= ic:
                continue
            try:
                c = int(round(float(parts[ic])))
            except ValueError:
                continue
            hist[c] += 1
    return hist


def fractions(hist: Counter) -> tuple[float, float, float, float, int]:
    """Devuelve (f_sp1, f_sp2, f_sp3, f_other, n_total)."""
    total = sum(hist.values())
    if total == 0:
        return 0.0, 0.0, 0.0, 0.0, 0
    sp1 = hist.get(2, 0) / total
    sp2 = hist.get(3, 0) / total
    sp3 = hist.get(4, 0) / total
    other = 1.0 - sp1 - sp2 - sp3
    return sp1, sp2, sp3, other, total


def process_run(row: dict) -> DeltaResult | None:
    d = Path("muestras_ca") / row["dir_name"]
    dumps = find_dumps(d)
    if not dumps:
        return None

    # primer dump full
    pre = None
    for ts_fname, p in dumps:
        ok, ts, n = is_full_dump(p)
        if ok and n > 0:
            pre = (ts if ts >= 0 else ts_fname, p)
            break
    if pre is None:
        return None

    # último dump full — preferir relax si existe
    relax_dumps = [(ts, p) for ts, p in dumps if RELAX_RE.match(p.name)]
    candidates = relax_dumps[::-1] if relax_dumps else list(reversed(dumps))
    final_state = "relax" if relax_dumps else "ballistic_hot"

    post = None
    for ts_fname, p in candidates:
        ok, ts, n = is_full_dump(p)
        if ok and n > 0:
            post = (ts if ts >= 0 else ts_fname, p)
            break
    if post is None or post[1] == pre[1]:
        return None

    hist_pre = coord_histogram(pre[1])
    hist_post = coord_histogram(post[1])

    sp1a, sp2a, sp3a, oa, na = fractions(hist_pre)
    sp1b, sp2b, sp3b, ob, nb = fractions(hist_post)

    if na == 0 or nb == 0:
        return None

    # energía a reportar: respeto el nombre (E nominal de input LAMMPS)
    E_nominal = row["energy_keV"]
    try:
        E_use = float(E_nominal)
        notes = ""
    except ValueError:
        # NOMBRE_RARO sin energía en el nombre → no se puede graficar
        return None

    if na != nb:
        notes = (notes + "; " if notes else "") + f"N_atomos pre/post difiere: {na}/{nb}"

    return DeltaResult(
        dir_name=row["dir_name"],
        E_keV=E_use,
        sample_sp3=row["sample_sp3"],
        final_state=final_state,
        n_atoms_pre=na, n_atoms_post=nb,
        step_pre=pre[0], step_post=post[0],
        sp1_pre=round(sp1a, 4), sp2_pre=round(sp2a, 4),
        sp3_pre=round(sp3a, 4), other_pre=round(oa, 4),
        sp1_post=round(sp1b, 4), sp2_post=round(sp2b, 4),
        sp3_post=round(sp3b, 4), other_post=round(ob, 4),
        delta_sp1=round(sp1b - sp1a, 4),
        delta_sp2=round(sp2b - sp2a, 4),
        delta_sp3=round(sp3b - sp3a, 4),
        delta_other=round(ob - oa, 4),
        notes=notes,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inventory", default="inventory.csv")
    ap.add_argument("--out", default="delta_sp3.csv")
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.inventory)))
    todo = [r for r in rows
            if r["status"] in STATUSES_OK and r.get("canonical", "True") == "True"]
    print(f"Procesando {len(todo)} corridas canónicas analizables...")

    results: list[DeltaResult] = []
    for r in todo:
        try:
            res = process_run(r)
        except Exception as e:
            print(f"  ! {r['dir_name']}: {e}")
            continue
        if res is None:
            print(f"  - {r['dir_name']}: sin dumps full válidos")
            continue
        results.append(res)
        print(f"  ✓ {r['dir_name']:30s} E={res.E_keV:5.1f}keV "
              f"sp3_pre={res.sp3_pre:.3f} → sp3_post={res.sp3_post:.3f} "
              f"Δsp3={res.delta_sp3:+.4f}")

    if not results:
        print("Sin resultados.")
        return

    fields = list(asdict(results[0]).keys())
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in results:
            w.writerow(asdict(r))

    print(f"\nEscrito {args.out} ({len(results)} filas)")


if __name__ == "__main__":
    main()
