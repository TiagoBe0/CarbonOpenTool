"""Descubrimiento de corridas y dumps dentro de un directorio.

Lógica compartida por todos los subcomandos: dado un directorio, encuentra las
corridas de simulación y, dentro de cada una, los dumps de LAMMPS ordenados por
timestep. Acepta tanto un directorio que contiene varias corridas (cada
subdirectorio = una corrida) como un único directorio de corrida.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

# dump.<lo-que-sea>.<timestep>   ej: dump.ballistic.sp3_60_10kev.10500
_DUMP_RE = re.compile(r"^dump\..*?\.(\d+)$")


@dataclass(frozen=True)
class Dump:
    timestep: int
    path: Path


@dataclass
class Run:
    """Una corrida de simulación: un directorio con su trayectoria de dumps."""

    name: str
    path: Path
    energy_keV: str = "?"
    sample_sp3: str = "?"
    dumps: list[Dump] = field(default_factory=list)

    @property
    def first(self) -> Dump:
        return self.dumps[0]

    @property
    def last(self) -> Dump:
        return self.dumps[-1]

    @property
    def n_dumps(self) -> int:
        return len(self.dumps)


def parse_run_name(name: str) -> tuple[str, str]:
    """Extrae (energía_keV, sp3) del nombre del directorio. '?' si no aparece."""
    clean = name.replace("-", "_")
    m_e = re.search(r"(\d+)\s*kev", clean, re.IGNORECASE)
    energy = m_e.group(1) if m_e else "?"
    m_s = re.search(r"sp3_(\d+)", clean)
    sample = m_s.group(1) if m_s else "?"
    return energy, sample


def _collect_dumps(directory: Path) -> list[Dump]:
    """Devuelve los dumps de un directorio ordenados por timestep."""
    dumps: list[Dump] = []
    try:
        entries = list(directory.iterdir())
    except (PermissionError, OSError):
        return dumps
    for p in entries:
        if not p.is_file():
            continue
        m = _DUMP_RE.match(p.name)
        if m:
            dumps.append(Dump(timestep=int(m.group(1)), path=p))
    dumps.sort(key=lambda d: d.timestep)
    return dumps


def _run_name(directory: Path, root: Path) -> str:
    """Nombre de corrida = ruta relativa a `root`, con separadores como '__'.

    Para corridas en el primer nivel queda igual al nombre del directorio
    (compatibilidad con la salida previa); para corridas anidadas desambigua,
    p. ej. '20kevv_18_05/20kevv_sp3_20' -> '20kevv_18_05__20kevv_sp3_20'.
    """
    try:
        rel = directory.relative_to(root)
    except ValueError:
        return directory.name
    return "__".join(rel.parts) if rel.parts else directory.name


def _make_run(directory: Path, root: Path) -> Run:
    name = _run_name(directory, root)
    # Los parámetros físicos viven en el nombre de la carpeta-corrida (la hoja);
    # el padre solo desambigua la salida y puede contener fechas/energías que
    # contaminan el regex. Parseamos la hoja y, si falta algo, el nombre completo.
    energy, sample = parse_run_name(directory.name)
    if energy == "?" or sample == "?":
        e_full, s_full = parse_run_name(name)
        if energy == "?":
            energy = e_full
        if sample == "?":
            sample = s_full
    return Run(
        name=name,
        path=directory,
        energy_keV=energy,
        sample_sp3=sample,
        dumps=_collect_dumps(directory),
    )


def _iter_subdirs(directory: Path) -> list[Path]:
    """Subdirectorios legibles, ordenados. Ignora los que no se pueden abrir."""
    try:
        entries = sorted(directory.iterdir())
    except (PermissionError, OSError):
        return []
    out = []
    for p in entries:
        try:
            if p.is_dir():
                out.append(p)
        except OSError:
            continue
    return out


def _walk_runs(directory: Path, root: Path, depth: int, runs: list[Run]) -> None:
    """Recorre `directory` en profundidad acumulando corridas en `runs`.

    Un subdirectorio con dumps directos es una corrida (no se desciende más).
    Uno sin dumps se explora recursivamente hasta `depth` niveles.
    """
    if depth < 0:
        return
    for d in _iter_subdirs(directory):
        run = _make_run(d, root)
        if run.dumps:
            runs.append(run)
        else:
            _walk_runs(d, root, depth - 1, runs)


def discover_runs(base: Path, max_depth: int = 4) -> list[Run]:
    """Descubre las corridas bajo `base`.

    - Si `base` contiene dumps directamente, se trata como una sola corrida.
    - Si no, se exploran los subdirectorios recursivamente (hasta `max_depth`
      niveles): cada carpeta con dumps es una corrida. Esto recupera corridas
      anidadas un nivel extra, p. ej. ``muestras_ca/20kevv_18_05/20kevv_sp3_20``.

    Los directorios ilegibles y las carpetas sin dumps se omiten.
    """
    base = Path(base)
    if not base.is_dir():
        raise NotADirectoryError(f"No existe el directorio: {base}")

    # ¿base es ella misma una corrida?
    if _collect_dumps(base):
        return [_make_run(base, base)]

    runs: list[Run] = []
    _walk_runs(base, base, max_depth, runs)
    return runs
