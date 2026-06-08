#!/usr/bin/env python3
"""
Rango del PKA y diagnóstico de contención de cascada.

Para cada corrida canónica analizable:
  - identifica el PKA = átomo con |v|_max en el dump inicial (step 0)
  - busca su posición final en el último dump full (preferir relax)
  - calcula |Δr| con mínima imagen (PBC)
  - flag 'cascada_borde' si |Δr| > 0.45 * L_min (margen 10%)

Salida: pka_range.csv

Uso:
    python scripts/pka_range.py
"""

from __future__ import annotations

import argparse
import csv
import math
import re
from dataclasses import dataclass, asdict
from pathlib import Path


DUMP_RE = re.compile(r"^dump\..*?\.(\d+)$")
RELAX_RE = re.compile(r"^dump\.relax")
STATUSES_OK = {"OK", "NOMBRE_RARO"}
BORDE_MARGIN = 0.45  # |Δr| ≥ 0.45·L_min → considerar que toca borde


@dataclass
class PKARangeResult:
    dir_name: str
    E_keV: float
    sample_sp3: str
    pka_id: int
    pka_v_pre: float            # |v|_max en dump pre (Å/ps)
    step_pre: int
    step_post: int
    final_state: str
    x_pre: float
    y_pre: float
    z_pre: float
    x_post: float
    y_post: float
    z_post: float
    range_minimg: float         # |Δr| con mínima imagen (Å)
    range_naive: float          # |Δr| sin PBC (Å) — útil si dump trae unwrapped
    Lx: float
    Ly: float
    Lz: float
    L_min_half: float           # min(Lx,Ly,Lz)/2 (Å)
    cascada_borde: bool         # True si range_minimg >= BORDE_MARGIN * L_min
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


def parse_dump(path: Path) -> tuple[dict, float, float, float, list[str], list[list]]:
    """Devuelve (header_info, Lx, Ly, Lz, columns, atoms).
    atoms es lista de listas string (sin convertir aún)."""
    with path.open() as f:
        header = {}
        Lx = Ly = Lz = -1.0
        cols = []
        atoms = []
        while True:
            line = f.readline()
            if not line:
                break
            if line.startswith("ITEM: TIMESTEP"):
                header["timestep"] = int(f.readline())
            elif line.startswith("ITEM: NUMBER OF ATOMS"):
                header["n_atoms"] = int(f.readline())
            elif line.startswith("ITEM: BOX BOUNDS"):
                parts = []
                for _ in range(3):
                    ln = f.readline().split()
                    a, b = float(ln[0]), float(ln[1])
                    if len(ln) >= 4:  # triclínico abc origin
                        parts.append(a)
                    else:
                        parts.append(b - a)
                Lx, Ly, Lz = parts
            elif line.startswith("ITEM: ATOMS"):
                cols = line.strip().split()[2:]
                for ln in f:
                    atoms.append(ln.split())
                break
    return header, Lx, Ly, Lz, cols, atoms


def find_pka(cols: list[str], atoms: list[list]) -> tuple[int, float, tuple[float, float, float]]:
    """Devuelve (pka_id, |v|_max, (x,y,z))."""
    ix = cols.index("id")
    ivx, ivy, ivz = cols.index("vx"), cols.index("vy"), cols.index("vz")
    ixp, iyp, izp = cols.index("x"), cols.index("y"), cols.index("z")
    max_v2 = 0.0
    pka_id = -1
    pka_pos = (0.0, 0.0, 0.0)
    for a in atoms:
        v2 = float(a[ivx])**2 + float(a[ivy])**2 + float(a[ivz])**2
        if v2 > max_v2:
            max_v2 = v2
            pka_id = int(a[ix])
            pka_pos = (float(a[ixp]), float(a[iyp]), float(a[izp]))
    return pka_id, math.sqrt(max_v2), pka_pos


def find_atom(cols: list[str], atoms: list[list], atom_id: int) -> tuple[float, float, float] | None:
    ix = cols.index("id")
    ixp, iyp, izp = cols.index("x"), cols.index("y"), cols.index("z")
    aid = str(atom_id)
    for a in atoms:
        if a[ix] == aid:
            return float(a[ixp]), float(a[iyp]), float(a[izp])
    return None


def minimum_image_distance(a: tuple[float, float, float],
                           b: tuple[float, float, float],
                           L: tuple[float, float, float]) -> float:
    d = 0.0
    for ai, bi, Li in zip(a, b, L):
        di = bi - ai
        di -= Li * round(di / Li)
        d += di * di
    return math.sqrt(d)


def naive_distance(a, b):
    return math.sqrt(sum((bi - ai)**2 for ai, bi in zip(a, b)))


def is_full_dump_path(p: Path) -> bool:
    """Sin leer entero: chequea las primeras 20 líneas si las columnas tienen Displacement."""
    with p.open() as f:
        for _ in range(20):
            line = f.readline()
            if not line:
                return False
            if line.startswith("ITEM: ATOMS"):
                return "Displacement" not in line
    return False


def process_run(row: dict) -> PKARangeResult | None:
    d = Path("muestras_ca") / row["dir_name"]
    dumps = find_dumps(d)
    if not dumps:
        return None

    # primer dump full
    pre_path = None
    for ts_fname, p in dumps:
        if is_full_dump_path(p):
            pre_path = p
            break
    if pre_path is None:
        return None

    # último dump full — preferir relax
    relax_full = [p for ts, p in dumps if RELAX_RE.match(p.name) and is_full_dump_path(p)]
    if relax_full:
        post_path = relax_full[-1]
        final_state = "relax"
    else:
        post_path = None
        for ts, p in reversed(dumps):
            if is_full_dump_path(p):
                post_path = p
                break
        final_state = "ballistic_hot"
    if post_path is None or post_path == pre_path:
        return None

    header_pre, Lx, Ly, Lz, cols_pre, atoms_pre = parse_dump(pre_path)
    header_post, Lxp, Lyp, Lzp, cols_post, atoms_post = parse_dump(post_path)

    pka_id, v_max, pos_pre = find_pka(cols_pre, atoms_pre)
    pos_post = find_atom(cols_post, atoms_post, pka_id)
    notes = []
    if pos_post is None:
        notes.append("PKA id no encontrado en dump post")
        return None

    L = (Lx, Ly, Lz)
    r_minimg = minimum_image_distance(pos_pre, pos_post, L)
    r_naive = naive_distance(pos_pre, pos_post)
    L_min_half = min(Lx, Ly, Lz) / 2.0
    cascada_borde = r_minimg >= BORDE_MARGIN * 2 * L_min_half  # >= 0.45 * L_min

    # energía a reportar: respeto el nombre (E nominal de input LAMMPS)
    try:
        E_use = float(row["energy_keV"])
    except ValueError:
        return None

    if abs(r_minimg - r_naive) > 1.0:
        notes.append(f"naive={r_naive:.1f} vs minimg={r_minimg:.1f} (PBC importa)")

    return PKARangeResult(
        dir_name=row["dir_name"],
        E_keV=E_use,
        sample_sp3=row["sample_sp3"],
        pka_id=pka_id,
        pka_v_pre=round(v_max, 1),
        step_pre=header_pre.get("timestep", -1),
        step_post=header_post.get("timestep", -1),
        final_state=final_state,
        x_pre=round(pos_pre[0], 3), y_pre=round(pos_pre[1], 3), z_pre=round(pos_pre[2], 3),
        x_post=round(pos_post[0], 3), y_post=round(pos_post[1], 3), z_post=round(pos_post[2], 3),
        range_minimg=round(r_minimg, 2),
        range_naive=round(r_naive, 2),
        Lx=round(Lx, 2), Ly=round(Ly, 2), Lz=round(Lz, 2),
        L_min_half=round(L_min_half, 2),
        cascada_borde=cascada_borde,
        notes="; ".join(notes),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inventory", default="inventory.csv")
    ap.add_argument("--out", default="pka_range.csv")
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.inventory)))
    todo = [r for r in rows
            if r["status"] in STATUSES_OK and r.get("canonical", "True") == "True"]
    print(f"Procesando {len(todo)} corridas canónicas analizables...")

    results: list[PKARangeResult] = []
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
        flag = "[BORDE]" if res.cascada_borde else "[OK]   "
        print(f"  ✓ {r['dir_name']:32s} E={res.E_keV:5.1f}keV "
              f"range={res.range_minimg:6.1f}Å (L/2={res.L_min_half:.1f}) {flag} {res.final_state}")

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
    n_borde = sum(1 for r in results if r.cascada_borde)
    print(f"Corridas con cascada que toca el borde: {n_borde}/{len(results)}")


if __name__ == "__main__":
    main()
