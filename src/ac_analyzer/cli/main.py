"""Punto de entrada del comando `ca` — analizador de carbono amorfo.

Estilo git: `ca <subcomando> <directorio> [opciones]`.

Ejemplos
--------
    ca inventory muestras_ca/
    ca rdf       muestras_ca/ --r-max 8
    ca coord     muestras_ca/ --frame all --stride 5
    ca frenkel   muestras_ca/10kev_sp3_60_22_05/ --threshold 1.0

Todos los subcomandos escriben CSVs en --out (por defecto: output/ca/).
Los CSVs quedan listos para los scripts de graficado de calidad del proyecto.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from . import commands


def _add_common(sp: argparse.ArgumentParser) -> None:
    sp.add_argument("base", type=Path,
                    help="Directorio con corridas (o una sola corrida)")
    sp.add_argument("--out", type=Path, default=Path("output/ca"),
                    help="Carpeta de salida para los CSV (default: output/ca)")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="ca",
        description="Analizador de simulaciones de carbono amorfo. "
                    "Recorre directorios de corridas y guarda resultados en CSV.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    sub = p.add_subparsers(dest="command", required=True, metavar="<subcomando>")

    # inventory
    sp = sub.add_parser("inventory", help="Resumen de una fila por corrida")
    _add_common(sp)
    sp.set_defaults(func=commands.cmd_inventory)

    # rdf
    sp = sub.add_parser("rdf", help="Función de distribución radial g(r) por corrida")
    _add_common(sp)
    sp.add_argument("--r-max", type=float, default=6.0, help="Distancia máx. en Å (default 6.0)")
    sp.add_argument("--n-bins", type=int, default=150, help="Número de bins (default 150)")
    sp.add_argument("--frame", choices=["first", "last", "all"], default="last",
                    help="first/last = un dump; all = promedio sobre la trayectoria (default: last)")
    sp.add_argument("--stride", type=int, default=1,
                    help="Con --frame all, promedia 1 de cada N dumps (default 1)")
    sp.set_defaults(func=commands.cmd_rdf)

    # coord
    sp = sub.add_parser("coord", help="Hibridación sp2/sp3 (porcentaje de coordinación) por corrida")
    _add_common(sp)
    sp.add_argument("--frame", choices=["first", "last", "all"], default="last",
                    help="first/last = un dump; all = toda la trayectoria (default: last)")
    sp.add_argument("--stride", type=int, default=1,
                    help="Con --frame all, procesa 1 de cada N dumps (default 1)")
    sp.add_argument("--cutoff", type=float, default=2.064,
                    help="Cutoff de enlace C-C en Å si el dump no trae coordinación (default 2.064)")
    sp.set_defaults(func=commands.cmd_coord)

    # sp2 — clusters de átomos sp² (orden de medio alcance / grafitización)
    sp = sub.add_parser("sp2", help="Clusters de átomos sp² (tamaño, densidad, percolación, gap)")
    _add_common(sp)
    sp.add_argument("--frame", choices=["first", "last", "all"], default="last",
                    help="first/last = un dump; all = toda la trayectoria (default: last)")
    sp.add_argument("--stride", type=int, default=1,
                    help="Con --frame all, procesa 1 de cada N dumps (default 1)")
    sp.add_argument("--cutoff", type=float, default=2.064,
                    help="Cutoff de coordinación C-C en Å si el dump no la trae (default 2.064)")
    sp.add_argument("--bond-cutoff", type=float, default=1.85,
                    help="Cutoff de enlace para conectar átomos sp² en clusters (Å, default 1.85)")
    sp.add_argument("--min-size", type=int, default=2,
                    help="Tamaño mínimo (átomos) para contar un cluster como agregado (default 2)")
    sp.set_defaults(func=commands.cmd_sp2)

    # frenkel
    sp = sub.add_parser("frenkel", help="Pares de Frenkel y átomos desplazados vs. estado inicial")
    _add_common(sp)
    sp.add_argument("--stride", type=int, default=1,
                    help="Procesa 1 de cada N dumps de la trayectoria (default 1)")
    sp.add_argument("--threshold", type=float, default=1.0,
                    help="Umbral de desplazamiento en Å para contar átomos desplazados (default 1.0)")
    sp.set_defaults(func=commands.cmd_frenkel)

    # all — corre los cuatro análisis de una pasada
    sp = sub.add_parser("all", help="Corre inventory + rdf + coord + frenkel sobre el directorio")
    _add_common(sp)
    sp.add_argument("--r-max", type=float, default=6.0, help="rdf: distancia máx. en Å (default 6.0)")
    sp.add_argument("--n-bins", type=int, default=150, help="rdf: número de bins (default 150)")
    sp.add_argument("--coord-frame", choices=["first", "last", "all"], default="last",
                    help="coord: un dump (first/last) o toda la trayectoria (all) (default: last)")
    sp.add_argument("--stride", type=int, default=1,
                    help="coord/frenkel: procesa 1 de cada N dumps (default 1)")
    sp.add_argument("--cutoff", type=float, default=2.064,
                    help="coord/sp2: cutoff de coordinación C-C en Å (default 2.064)")
    sp.add_argument("--bond-cutoff", type=float, default=1.85,
                    help="sp2: cutoff de enlace para conectar clusters sp² (Å, default 1.85)")
    sp.add_argument("--min-size", type=int, default=2,
                    help="sp2: tamaño mínimo de cluster para contar como agregado (default 2)")
    sp.add_argument("--threshold", type=float, default=1.0,
                    help="frenkel: umbral de desplazamiento en Å (default 1.0)")
    sp.set_defaults(func=commands.cmd_all)

    return p


def main(argv=None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.out = Path(args.out)
    args.func(args)


if __name__ == "__main__":
    main()
