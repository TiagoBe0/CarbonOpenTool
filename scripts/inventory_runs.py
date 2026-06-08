#!/usr/bin/env python3
"""
Inventario read-only de muestras_ca/.

Para cada subdirectorio extrae metadatos del nombre y escanea los archivos
sin moverlos. Salida: CSV ordenable por columna.

Uso:
    python scripts/inventory_runs.py
    python scripts/inventory_runs.py --base muestras_ca --out inventory.csv
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
from dataclasses import dataclass, asdict
from pathlib import Path


DUMP_RE = re.compile(r"^dump\..*?\.(\d+)$")
RELAX_RE = re.compile(r"^dump\.relax")
BALLISTIC_RE = re.compile(r"^dump\.ballistic")


@dataclass
class RunInfo:
    dir_name: str
    energy_keV: str       # "5", "10", "20", "25", "30" o "?"
    sample_sp3: str       # "20", "40", "60" o "?"
    date: str             # "DD_MM" o ""
    rerun_suffix: str     # "_" si tiene sufijo, "" si no
    n_dumps: int
    step_min: int
    step_max: int
    n_unique_steps: int
    first_dump_atoms: int  # -1 si no se pudo leer
    last_dump_atoms: int   # -1 si no se pudo leer
    dump_kind: str         # "full" (sistema completo) o "displacement" (filtrado)
    has_log: bool
    has_slurm: bool
    has_data: bool
    has_restart: bool
    total_MB: float
    v_pka_max: float       # |v|_max del primer dump (A/ps); -1 si no se pudo medir
    E_inferred_keV: float  # (v/550.6)^2; -1 si no aplica
    box_Lx: float          # ancho de caja en X (Å); -1 si no se pudo leer
    box_Ly: float
    box_Lz: float
    final_state: str       # "relax" / "ballistic_hot" / "none"
    md5_first_dump: str    # hash del primer dump full (= muestra inicial)
    md5_last_dump: str     # hash del último dump full (= resultado de simulación)
    canonical: bool        # True si es el representante de su grupo md5
    duplicate_of: str      # nombre del directorio canónico si es duplicado, "" si no
    status: str           # OK / SIN_DUMPS / DUMP_VACIO / POCOS_PASOS / NOMBRE_RARO
    notes: str


# ------------------------------------------------------------------ parsing

def parse_dir_name(name: str) -> tuple[str, str, str, str, str]:
    """Devuelve (energy_keV, sample_sp3, date, rerun_suffix, notes)."""
    notes = []
    rerun_suffix = "_" if name.endswith("_") else ""
    clean = name.rstrip("_")
    clean = clean.replace("-", "_")  # 20kev_15-05 → 20kev_15_05

    if clean == "others":
        return "?", "?", "", rerun_suffix, "directorio de logs sueltos"

    # energía: busca primer NN kev
    m_e = re.search(r"(\d+)\s*kev", clean, re.IGNORECASE)
    if m_e:
        energy = m_e.group(1)
    else:
        energy = "?"
        notes.append("sin energia en nombre")

    # typo "kevv"
    if "kevv" in clean.lower():
        notes.append("typo 'kevv'")

    # sample sp3: busca sp3_NN
    m_s = re.search(r"sp3_(\d+)", clean)
    if m_s:
        sample = m_s.group(1)
        if sample not in {"20", "40", "60"}:
            notes.append(f"sp3={sample} fuera de 20/40/60")
    else:
        sample = "?"
        notes.append("sin sp3 en nombre")

    # fecha DD_MM al final
    m_d = re.search(r"(\d{2})_(\d{2})$", clean)
    date = f"{m_d.group(1)}_{m_d.group(2)}" if m_d else ""

    return energy, sample, date, rerun_suffix, "; ".join(notes)


# ------------------------------------------------------------------ scan

def md5_of_file(path: Path) -> str:
    h = hashlib.md5()
    try:
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return ""


def read_box_dims(path: Path) -> tuple[float, float, float]:
    """Lee BOX BOUNDS del header y devuelve (Lx, Ly, Lz). (-1,-1,-1) si falla."""
    try:
        with path.open() as f:
            for _ in range(20):
                line = f.readline()
                if not line:
                    return -1.0, -1.0, -1.0
                if "BOX BOUNDS" in line:
                    parts = []
                    for _ in range(3):
                        ln = f.readline().split()
                        # formato ortogonal: "lo hi"; triclínico "abc origin": "len 0.0 0.0 -lo/2"
                        if len(ln) >= 2:
                            try:
                                a, b = float(ln[0]), float(ln[1])
                                if len(ln) >= 4:  # triclínico abc origin
                                    parts.append(a)  # longitud directa
                                else:
                                    parts.append(b - a)
                            except ValueError:
                                parts.append(-1.0)
                    return tuple(parts) if len(parts) == 3 else (-1.0, -1.0, -1.0)
    except OSError:
        pass
    return -1.0, -1.0, -1.0


def measure_pka_velocity(path: Path) -> float:
    """Lee el dump entero y devuelve |v|_max del átomo más rápido (Å/ps).
    -1 si no hay columnas vx/vy/vz o si el dump está vacío."""
    try:
        with path.open() as f:
            cols = None
            for _ in range(20):
                line = f.readline()
                if not line:
                    return -1.0
                if line.startswith("ITEM: ATOMS"):
                    cols = line.strip().split()[2:]
                    break
            if cols is None or not all(c in cols for c in ("vx", "vy", "vz")):
                return -1.0
            ix, iy, iz = cols.index("vx"), cols.index("vy"), cols.index("vz")
            max_v2 = 0.0
            for line in f:
                p = line.split()
                if len(p) <= max(ix, iy, iz):
                    continue
                v2 = float(p[ix])**2 + float(p[iy])**2 + float(p[iz])**2
                if v2 > max_v2:
                    max_v2 = v2
            return max_v2 ** 0.5 if max_v2 > 0 else -1.0
    except Exception:
        return -1.0


# calibración empírica: v[Å/ps] = V_PER_SQRT_KEV * sqrt(E[keV])
V_PER_SQRT_KEV = 550.6


def read_dump_header(path: Path) -> tuple[int, int, str]:
    """Devuelve (timestep, n_atoms, kind). kind='displacement' si las columnas
    incluyen 'Displacement', 'full' en caso contrario. (-1, -1, 'unknown') si falla."""
    try:
        with path.open() as f:
            timestep = -1
            n_atoms = -1
            kind = "full"
            for _ in range(20):
                line = f.readline()
                if not line:
                    break
                if "TIMESTEP" in line:
                    timestep = int(f.readline().strip())
                elif "NUMBER OF ATOMS" in line:
                    n_atoms = int(f.readline().strip())
                elif line.startswith("ITEM: ATOMS"):
                    if "Displacement" in line:
                        kind = "displacement"
                    return timestep, n_atoms, kind
            return timestep, n_atoms, kind
    except Exception:
        return -1, -1, "unknown"


def scan_dir(d: Path) -> RunInfo:
    energy, sample, date, suffix, parse_notes = parse_dir_name(d.name)

    dumps: list[tuple[int, Path]] = []
    relax_dumps: list[tuple[int, Path]] = []
    ballistic_dumps: list[tuple[int, Path]] = []
    has_log = False
    has_slurm = False
    has_data = False
    has_restart = False
    total_bytes = 0

    for p in d.iterdir():
        if not p.is_file():
            continue
        try:
            total_bytes += p.stat().st_size
        except OSError:
            pass
        n = p.name
        if n.startswith("dump."):
            m = DUMP_RE.match(n)
            if m:
                t = (int(m.group(1)), p)
                dumps.append(t)
                if RELAX_RE.match(n):
                    relax_dumps.append(t)
                elif BALLISTIC_RE.match(n):
                    ballistic_dumps.append(t)
        elif n.startswith("log.") and n.endswith(".lammps"):
            has_log = True
        elif n.startswith("slurm-"):
            has_slurm = True
        elif n.endswith(".data"):
            has_data = True
        elif n.endswith(".restart"):
            has_restart = True

    dumps.sort()
    relax_dumps.sort()
    ballistic_dumps.sort()
    n_dumps = len(dumps)
    step_min = dumps[0][0] if dumps else -1
    step_max = dumps[-1][0] if dumps else -1
    n_unique_steps = len({s for s, _ in dumps})

    if dumps:
        first_ts, first_atoms, first_kind = read_dump_header(dumps[0][1])
        last_ts, last_atoms, last_kind = read_dump_header(dumps[-1][1])
        dump_kind = last_kind if last_kind != "full" else first_kind
        if last_ts > step_max:
            step_max = last_ts
        if first_ts >= 0 and first_ts < step_min:
            step_min = first_ts
        # medir velocidad del PKA y md5 del primer dump full
        if first_kind == "full" and first_atoms > 0:
            v_pka = measure_pka_velocity(dumps[0][1])
            md5_first = md5_of_file(dumps[0][1])
            Lx, Ly, Lz = read_box_dims(dumps[0][1])
        else:
            v_pka = -1.0
            md5_first = ""
            Lx = Ly = Lz = -1.0
        # md5 del último dump (full o filtrado)
        md5_last = md5_of_file(dumps[-1][1])
    else:
        first_atoms = last_atoms = -1
        dump_kind = "none"
        v_pka = -1.0
        md5_first = ""
        md5_last = ""
        Lx = Ly = Lz = -1.0

    # estado final: si hay relax y termina en relax → "relax"; si solo ballistic → "ballistic_hot"
    if relax_dumps and (not ballistic_dumps or relax_dumps[-1][0] >= ballistic_dumps[-1][0]):
        final_state = "relax"
    elif ballistic_dumps:
        final_state = "ballistic_hot"
    else:
        final_state = "none"

    E_inferred = round((v_pka / V_PER_SQRT_KEV) ** 2, 2) if v_pka > 0 else -1.0

    # status
    status = "OK"
    notes = [parse_notes] if parse_notes else []

    if n_dumps == 0:
        status = "SIN_DUMPS"
    elif dump_kind == "displacement":
        # dumps filtrados (post-procesamiento); válidos si llegan al paso umbral
        if step_max < 5000:
            status = "POCOS_PASOS"
            notes.append(f"max_step={step_max} < 5000")
        else:
            status = "OK_DISPLACEMENT"
            notes.append(f"dumps filtrados (N={last_atoms})")
    elif first_atoms == 0 or last_atoms == 0:
        status = "DUMP_VACIO"
        notes.append(f"first_atoms={first_atoms} last_atoms={last_atoms}")
    elif step_max < 5000:
        status = "POCOS_PASOS"
        notes.append(f"max_step={step_max} < 5000")
    elif first_atoms != last_atoms and first_atoms > 0 and last_atoms > 0:
        notes.append(f"N_atoms cambia: {first_atoms} -> {last_atoms}")

    if energy == "?" or sample == "?":
        if status == "OK":
            status = "NOMBRE_RARO"

    # E_inferida queda como referencia diagnóstica (E_kin del PKA según LAMMPS),
    # pero no genera estado problemático: el setup del script LAMMPS de las
    # corridas tiene un factor sqrt(2) faltante en vpka que hace que la E_kin
    # real del PKA sea aprox 1/2 (o ~1/5 en corridas viejas) de la E nominal
    # pedida. El nombre del directorio refleja la E nominal de input.
    if energy != "?" and E_inferred > 0:
        try:
            E_nom = float(energy)
            ratio = E_inferred / E_nom
            if abs(ratio - 0.5) < 0.1:
                notes.append(f"E_kin/E_nom={ratio:.2f} (script nuevo, sqrt(2) faltante)")
            elif abs(ratio - 0.2) < 0.05:
                notes.append(f"E_kin/E_nom={ratio:.2f} (script viejo)")
            else:
                notes.append(f"E_kin/E_nom={ratio:.2f}")
        except ValueError:
            pass

    return RunInfo(
        dir_name=d.name,
        energy_keV=energy,
        sample_sp3=sample,
        date=date,
        rerun_suffix=suffix,
        n_dumps=n_dumps,
        step_min=step_min,
        step_max=step_max,
        n_unique_steps=n_unique_steps,
        first_dump_atoms=first_atoms,
        last_dump_atoms=last_atoms,
        has_log=has_log,
        has_slurm=has_slurm,
        has_data=has_data,
        has_restart=has_restart,
        total_MB=round(total_bytes / (1024 * 1024), 1),
        v_pka_max=round(v_pka, 1),
        E_inferred_keV=E_inferred,
        box_Lx=round(Lx, 2),
        box_Ly=round(Ly, 2),
        box_Lz=round(Lz, 2),
        final_state=final_state,
        md5_first_dump=md5_first,
        md5_last_dump=md5_last,
        canonical=True,           # se ajusta en segunda pasada
        duplicate_of="",
        status=status,
        notes="; ".join(n for n in notes if n),
        dump_kind=dump_kind,
    )


# ------------------------------------------------------------------ main

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="muestras_ca",
                    help="Directorio base con las corridas (default: muestras_ca)")
    ap.add_argument("--out", default="inventory.csv",
                    help="Archivo CSV de salida (default: inventory.csv)")
    args = ap.parse_args()

    base = Path(args.base)
    if not base.is_dir():
        raise SystemExit(f"No existe {base}")

    runs = [scan_dir(d) for d in sorted(base.iterdir()) if d.is_dir()]

    # detectar duplicados por md5 del último dump (resultado de simulación)
    from collections import defaultdict
    by_md5_last: dict[str, list[RunInfo]] = defaultdict(list)
    for r in runs:
        if r.md5_last_dump:
            by_md5_last[r.md5_last_dump].append(r)
    for md5, group in by_md5_last.items():
        if len(group) == 1:
            continue
        def sort_key(r):
            status_rank = 0 if r.status.startswith("OK") else 1
            return (status_rank, -len(r.dir_name), r.dir_name)
        group.sort(key=sort_key)
        canonical = group[0]
        for r in group[1:]:
            r.canonical = False
            r.duplicate_of = canonical.dir_name
            r.notes = (r.notes + "; " if r.notes else "") + f"resultado=igual a {canonical.dir_name}"

    fields = list(asdict(runs[0]).keys())
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in runs:
            w.writerow(asdict(r))

    # resumen por estado
    from collections import Counter
    counts = Counter(r.status for r in runs)
    print(f"\nInventario escrito a {args.out}")
    print(f"Total directorios: {len(runs)}")
    print("Estado:")
    for status, n in sorted(counts.items()):
        print(f"  {status:15s} {n}")

    # listar los no-OK para revisión inmediata
    print("\n--- Corridas que requieren atención ---")
    for r in runs:
        if r.status != "OK":
            print(f"  [{r.status:13s}] {r.dir_name}  ({r.notes})")


if __name__ == "__main__":
    main()
