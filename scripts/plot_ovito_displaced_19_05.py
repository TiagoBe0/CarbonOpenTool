#!/usr/bin/env python3
"""Cinetica de danio para las corridas nuevas OVITO-filtradas (19_05).

Igual que plot_ovito_displaced.py pero para muestras/camorfo_19_05_ovito,
cuyos directorios se llaman <E>kev_<C> (sin el token sp3_). Cada dump
contiene SOLO los atomos con |desplazamiento| > 2 A respecto al frame 0,
asi que NUMBER OF ATOMS por frame es la cuenta de danio de OVITO.

La simulacion sigue corriendo: se grafica solo lo que ya existe en disco.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SRC = Path("muestras/camorfo_19_05_ovito")
TS_TO_PS = 1e-3
ENERGY_CMAP = plt.get_cmap("plasma")
DIR_RE = re.compile(r"(\d+)kev_(\d+)", re.IGNORECASE)
# Overrides explicitos para corridas OVITO-filtradas sueltas en muestras/
# que deben ganar sobre lo que se encuentre en SRC.
EXTRA_OVITO_SRC: dict[tuple[int, int], Path] = {
    (20, 60): Path("muestras/20kev_sp3_60_19_05"),
    (20, 40): Path("muestras/20kev_sp3_40_19_05"),
}
# Cota para distinguir dumps OVITO-filtrados de dumps completos.
OVITO_MAX_ATOMS = 10000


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
            # Frame a medio escribir por la corrida en curso: lo salteamos.
            continue
        if a > OVITO_MAX_ATOMS:
            print(f"  WARN: salteo {d.name} (n_atoms={a}, no OVITO-filtered)")
            continue
        ts.append(t)
        n.append(a)
    order = np.argsort(ts)
    return np.array(ts)[order] * TS_TO_PS, np.array(n)[order]


def _plot_sp3(sp3: int, out_dir: Path, formats: list[str],
              excluded: set[int], style: str) -> None:
    runs: dict[int, Path] = {}
    for d in sorted(SRC.iterdir()):
        if not d.is_dir():
            continue
        m = DIR_RE.search(d.name)
        if not m or int(m.group(2)) != sp3:
            continue
        energy = int(m.group(1))
        if energy in excluded:
            continue
        runs[energy] = d
    # Overrides explicitos: ganan sobre el directorio escaneado.
    for (energy, sp3_o), path in EXTRA_OVITO_SRC.items():
        if sp3_o != sp3 or energy in excluded:
            continue
        if path.exists():
            runs[energy] = path
    items = sorted(runs.items())
    if not items:
        print(f"  sp3 {sp3}%: sin corridas, salteado")
        return

    print(f"  sp3 {sp3}% -> corridas usadas:")
    for e, d in items:
        print(f"    {e:>3} keV -> {d.name}")

    energies = [e for e, _ in items]

    peak_rows = []
    curves = []
    for energy, run_dir in items:
        t_ps, n_disp = _run_curve(run_dir)
        if n_disp.size == 0:
            continue
        pi = int(n_disp.argmax())
        peak_rows.append((energy, n_disp[pi], t_ps[pi], n_disp[-1]))
        curves.append((energy, t_ps, n_disp))

    fig, ax = plt.subplots(figsize=(6.6, 4.2), constrained_layout=True)

    if style == "bars":
        # Barras pico/final por energia: elimina la dependencia del paso
        # temporal adaptativo, que hace los ejes en ps no comparables.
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
        ax.set_title(f"Danio pico vs final (19_05) - sp3 {sp3}%")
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
        ax.set_title(f"Cinetica de danio (19_05) - sp3 {sp3}% - todas las energias")
        ax.legend(title="energia PKA", fontsize=8)
        ax.grid(alpha=0.25)

    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if style == "bars" else "_line"
    stem = out_dir / f"ovito_displaced_sp3_{sp3}{suffix}"
    for fmt in formats:
        fig.savefig(f"{stem}.{fmt}", dpi=200)
        print(f"  Saved: {stem}.{fmt}")
    plt.close(fig)

    print(f"\n  {'E(keV)':>7} {'pico':>6} {'t_pico(ps)':>11} {'final':>6}")
    for e, pk, tp, fn in peak_rows:
        print(f"  {e:>7} {pk:>6} {tp:>11.3f} {fn:>6}")
    print()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sp3", type=int, default=None,
                    help="nivel sp3 unico; por defecto grafica todos los presentes")
    ap.add_argument("--out", type=Path,
                    default=Path("output/energy_sweep_19_05/ovito_displaced"))
    ap.add_argument("--formats", nargs="+", default=["png", "pdf"])
    ap.add_argument("--exclude", type=int, nargs="*", default=[30],
                    help="energias (keV) a omitir; default 30")
    ap.add_argument("--style", choices=["bars", "line"], default="bars",
                    help="bars: pico y final vs energia (default); "
                         "line: cinetica en ps")
    args = ap.parse_args()
    excluded = set(args.exclude)

    if args.sp3 is not None:
        levels = [args.sp3]
    else:
        levels = sorted({int(m.group(2))
                         for d in SRC.iterdir() if d.is_dir()
                         for m in [DIR_RE.search(d.name)] if m})
    for sp3 in levels:
        _plot_sp3(sp3, args.out, args.formats, excluded, args.style)


if __name__ == "__main__":
    main()
