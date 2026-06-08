#!/usr/bin/env python3
"""Agrupa las corridas OVITO-filtradas (atomos con |desplazamiento| > 2 A
respecto al frame 0) y grafica la cinetica de danio para un nivel sp3 dado.

Cada dump de muestras/camorfo_18_05_ovito/<E>kev_sp3_<C>/dump.*.<idx>
contiene SOLO los atomos desplazados, asi que NUMBER OF ATOMS por frame es
la cuenta de danio directa de OVITO. timestep -> ps con factor 1e-3.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SRC = Path("muestras/camorfo_18_05_ovito")
# Fuente complementaria: corridas mas nuevas (esquema <E>kev_<C>, sin sp3_)
# que rellenan energias que no existen en 18_05 (p.ej. 5 keV).
SRC_FALLBACK = Path("muestras/camorfo_19_05_ovito")
# Overrides explicitos para corridas OVITO-filtradas sueltas en muestras/
# que deben ganar sobre lo que se encuentre en SRC / SRC_FALLBACK.
EXTRA_OVITO_SRC: dict[tuple[int, int], Path] = {
    (20, 60): Path("muestras/20kev_sp3_60_19_05"),
    (20, 40): Path("muestras/20kev_sp3_40_19_05"),
}
# Cota para distinguir dumps OVITO-filtrados de dumps completos: si un
# frame trae > 10k atomos casi seguro es la sample entera (~470k), no
# los desplazados. Salteamos esos frames para no falsear los picos.
OVITO_MAX_ATOMS = 10000
TS_TO_PS = 1e-3
ENERGY_CMAP = plt.get_cmap("plasma")
DIR_RE = re.compile(r"(\d+)kevv?_sp3_(\d+)", re.IGNORECASE)
DIR_RE_NEW = re.compile(r"(\d+)kev_(\d+)", re.IGNORECASE)


def _run_extent(run_dir: Path) -> tuple[int, int]:
    """Cuanto cubre la corrida: (ultimo_timestep, n_frames).
    Se usa como criterio objetivo para elegir entre duplicados (energia, sp3):
    gana la corrida que llega mas lejos en el tiempo. Esto resuelve casos
    donde una corrida "nueva" quedo truncada (p.ej. 20kevv_sp3_20_18_05
    llega a t=5160 mientras 20kev_sp3_20 llega a t=10000)."""
    dumps = sorted(run_dir.glob("dump.*"),
                   key=lambda p: int(p.name.rsplit(".", 1)[1]))
    last_ts = -1
    n = 0
    for d in dumps:
        try:
            with d.open() as fh:
                header = [next(fh) for _ in range(2)]
            ts = int(header[1])
        except (StopIteration, ValueError):
            continue
        n += 1
        if ts > last_ts:
            last_ts = ts
    return last_ts, n


def _frame_stats(dump: Path) -> tuple[int, int]:
    """Return (timestep, n_atoms) leyendo solo las cabeceras."""
    with dump.open() as fh:
        lines = [next(fh) for _ in range(4)]
    return int(lines[1]), int(lines[3])


def _run_curve(run_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    dumps = sorted(run_dir.glob("dump.*"),
                   key=lambda p: int(p.name.rsplit(".", 1)[1]))
    ts, n = [], []
    for d in dumps:
        try:
            t, a = _frame_stats(d)
        except (StopIteration, ValueError):
            # Frame a medio escribir (corridas 19_05 en curso): saltarlo.
            continue
        if a > OVITO_MAX_ATOMS:
            # Dump completo mezclado en una carpeta OVITO; lo ignoramos.
            print(f"  WARN: salteo {d.name} (n_atoms={a}, no OVITO-filtered)")
            continue
        ts.append(t)
        n.append(a)
    order = np.argsort(ts)
    return np.array(ts)[order] * TS_TO_PS, np.array(n)[order]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sp3", type=int, default=20)
    ap.add_argument("--out", type=Path,
                    default=Path("output/energy_sweep_18_05/ovito_displaced"))
    ap.add_argument("--formats", nargs="+", default=["png", "pdf"])
    ap.add_argument("--exclude", type=int, nargs="*", default=[30],
                    help="energias (keV) a omitir; default 30")
    ap.add_argument("--style", choices=["bars", "line"], default="bars",
                    help="bars: pico y final vs energia (default); "
                         "line: cinetica en ps (timestep adaptativo)")
    args = ap.parse_args()
    excluded = set(args.exclude)

    # Una corrida por (energia, sp3); ante duplicados gana la que llega
    # mas lejos en el tiempo (last_timestep, n_frames). Asi una corrida
    # truncada no le gana a una completa por tener un sufijo "mas nuevo".
    chosen: dict[int, Path] = {}
    extents: dict[int, tuple[int, int]] = {}
    for d in sorted(SRC.iterdir()):
        if not d.is_dir():
            continue
        m = DIR_RE.search(d.name)
        if not m or int(m.group(2)) != args.sp3:
            continue
        energy = int(m.group(1))
        if energy in excluded:
            continue
        ext = _run_extent(d)
        if energy not in chosen or ext > extents[energy]:
            chosen[energy] = d
            extents[energy] = ext
    # Rellenar energias faltantes desde las corridas 19_05 (esquema <E>kev_<C>).
    # No pisa lo que ya esta en 18_05; solo agrega lo nuevo (p.ej. 5 keV).
    if SRC_FALLBACK.exists():
        for d in sorted(SRC_FALLBACK.iterdir()):
            if not d.is_dir():
                continue
            m = DIR_RE_NEW.search(d.name)
            if not m or int(m.group(2)) != args.sp3:
                continue
            energy = int(m.group(1))
            if energy in excluded:
                continue
            if energy not in chosen:
                chosen[energy] = d
    # Overrides explicitos: ganan sobre cualquier match anterior.
    for (energy, sp3), path in EXTRA_OVITO_SRC.items():
        if sp3 != args.sp3 or energy in excluded:
            continue
        if path.exists():
            chosen[energy] = path
    runs = sorted(chosen.items())
    print("  Corridas usadas:")
    for e, d in runs:
        print(f"    {e:>3} keV -> {d.name}")
    if not runs:
        raise SystemExit(f"No hay corridas sp3 {args.sp3} en {SRC}")

    energies = [e for e, _ in runs]

    # Acumular (energia, pico, t_pico_ps, final) para todos los estilos.
    peak_rows = []
    curves = []
    for energy, run_dir in runs:
        t_ps, n_disp = _run_curve(run_dir)
        pi = int(n_disp.argmax()) if n_disp.size else 0
        if n_disp.size:
            peak_rows.append((energy, n_disp[pi], t_ps[pi], n_disp[-1]))
            curves.append((energy, t_ps, n_disp))

    args.out.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.6, 4.2), constrained_layout=True)

    if args.style == "bars":
        # Barras agrupadas pico/final por energia. Independiente del paso
        # temporal: util cuando el timestep adaptativo hace los ejes en ps
        # no comparables entre corridas.
        x = np.arange(len(peak_rows))
        peaks = [r[1] for r in peak_rows]
        finals = [r[3] for r in peak_rows]
        w = 0.38
        b1 = ax.bar(x - w/2, peaks, w, label="pico", color="tab:blue")
        b2 = ax.bar(x + w/2, finals, w, label="final", color="tab:orange")
        ax.bar_label(b1, fontsize=7, padding=2)
        ax.bar_label(b2, fontsize=7, padding=2)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{r[0]}" for r in peak_rows])
        ax.set_xlabel("energia PKA (keV)")
        ax.set_ylabel("atomos desplazados > 2 A (OVITO)")
        ax.set_title(f"Danio pico vs final - sp3 {args.sp3}%")
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.25)
    else:
        norm = plt.Normalize(min(energies),
                              max(energies) if len(energies) > 1 else min(energies) + 1)
        for energy, t_ps, n_disp in curves:
            color = ENERGY_CMAP(norm(energy))
            ax.plot(t_ps, n_disp, "-o", ms=3, lw=1.4, color=color,
                    label=f"{energy} keV")
            pi = int(n_disp.argmax())
            ax.annotate(f"{n_disp[pi]}", (t_ps[pi], n_disp[pi]),
                        fontsize=7, color=color,
                        xytext=(0, 4), textcoords="offset points", ha="center")
        ax.set_xlabel("tiempo (ps)")
        ax.set_ylabel("atomos desplazados > 2 A (OVITO)")
        ax.set_title(f"Cinetica de danio - sp3 {args.sp3}% - todas las energias")
        ax.legend(title="energia PKA", fontsize=8)
        ax.grid(alpha=0.25)

    suffix = "" if args.style == "bars" else "_line"
    stem = args.out / f"ovito_displaced_sp3_{args.sp3}{suffix}"
    for fmt in args.formats:
        fig.savefig(f"{stem}.{fmt}", dpi=200)
        print(f"  Saved: {stem}.{fmt}")
    plt.close(fig)

    print(f"\n  {'E(keV)':>7} {'pico':>6} {'t_pico(ps)':>11} {'final':>6}")
    for e, pk, tp, fn in peak_rows:
        print(f"  {e:>7} {pk:>6} {tp:>11.3f} {fn:>6}")


if __name__ == "__main__":
    main()
