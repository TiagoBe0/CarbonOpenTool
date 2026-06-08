"""Tests para el descubrimiento de corridas y dumps (ac_analyzer.cli.discovery).

Run with:  pytest tests/ -v
"""

import sys
from pathlib import Path

import pytest

# Make package importable without installing
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ac_analyzer.cli.discovery import discover_runs, parse_run_name


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_DUMP_HEADER = (
    "ITEM: TIMESTEP\n{step}\n"
    "ITEM: NUMBER OF ATOMS\n2\n"
    "ITEM: BOX BOUNDS pp pp pp\n0 10\n0 10\n0 10\n"
    "ITEM: ATOMS id type x y z\n"
    "1 1 0.0 0.0 0.0\n2 1 1.0 1.0 1.0\n"
)


def _make_dump(directory: Path, step: int) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"dump.ballistic.run.{step}").write_text(
        _DUMP_HEADER.format(step=step)
    )


# ---------------------------------------------------------------------------
# parse_run_name
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name, energy, sp3", [
    ("10kev_sp3_60_22_05", "10", "60"),
    ("sp3_20_30kev_19_05", "30", "20"),
    ("20kevv_sp3_40", "20", "40"),       # 'kevv' typo aún engancha 20kev
    ("sp3_60_15_05", "?", "60"),         # sin energía en el nombre
])
def test_parse_run_name(name, energy, sp3):
    assert parse_run_name(name) == (energy, sp3)


# ---------------------------------------------------------------------------
# discover_runs — casos base
# ---------------------------------------------------------------------------

def test_single_run_directory(tmp_path):
    """Un directorio con dumps directos es una sola corrida con su nombre."""
    run = tmp_path / "10kev_sp3_60"
    _make_dump(run, 0)
    _make_dump(run, 100)

    runs = discover_runs(run)
    assert len(runs) == 1
    assert runs[0].name == "10kev_sp3_60"
    assert runs[0].n_dumps == 2
    # dumps ordenados por timestep
    assert [d.timestep for d in runs[0].dumps] == [0, 100]


def test_flat_batch(tmp_path):
    """Cada subdirectorio con dumps es una corrida; el nombre no lleva '__'."""
    _make_dump(tmp_path / "5kev_sp3_40", 0)
    _make_dump(tmp_path / "10kev_sp3_60", 0)

    runs = discover_runs(tmp_path)
    names = sorted(r.name for r in runs)
    assert names == ["10kev_sp3_60", "5kev_sp3_40"]
    assert all("__" not in n for n in names)


def test_dirs_without_dumps_are_skipped(tmp_path):
    """Carpetas sin dumps no generan corridas."""
    _make_dump(tmp_path / "con_dumps", 0)
    (tmp_path / "vacia").mkdir()

    runs = discover_runs(tmp_path)
    assert [r.name for r in runs] == ["con_dumps"]


# ---------------------------------------------------------------------------
# discover_runs — descubrimiento anidado (el bug que motivó el fix)
# ---------------------------------------------------------------------------

def test_nested_runs_are_recovered(tmp_path):
    """Corridas un nivel más profundo no deben perderse en silencio."""
    _make_dump(tmp_path / "20kevv_18_05" / "20kevv_sp3_20", 0)
    _make_dump(tmp_path / "20kevv_18_05" / "20kevv_sp3_40", 0)

    runs = {r.name: r for r in discover_runs(tmp_path)}
    assert "20kevv_18_05__20kevv_sp3_20" in runs
    assert "20kevv_18_05__20kevv_sp3_40" in runs


def test_nested_name_disambiguation_and_leaf_parsing(tmp_path):
    """El nombre incluye el padre, pero energía/sp3 salen de la hoja.

    Caso real: el padre 'sp3_15kev_17_05' contiene 'sp3_15', que no debe
    pisar el sp3_20 verdadero de la hoja.
    """
    _make_dump(tmp_path / "sp3_15kev_17_05" / "sp3_20_15kev_17_05", 0)

    runs = discover_runs(tmp_path)
    assert len(runs) == 1
    run = runs[0]
    assert run.name == "sp3_15kev_17_05__sp3_20_15kev_17_05"
    assert run.energy_keV == "15"
    assert run.sample_sp3 == "20"     # de la hoja, no el '15' del padre


def test_run_with_dumps_is_not_descended(tmp_path):
    """Si una carpeta tiene dumps, no se desciende a sus subcarpetas."""
    run = tmp_path / "corrida"
    _make_dump(run, 0)
    _make_dump(run / "subcarpeta_interna", 0)  # no debe contar aparte

    runs = discover_runs(tmp_path)
    assert [r.name for r in runs] == ["corrida"]


def test_missing_directory_raises(tmp_path):
    with pytest.raises(NotADirectoryError):
        discover_runs(tmp_path / "no_existe")
