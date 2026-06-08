#!/usr/bin/env python3
"""
Carbono amorfo irradiado: distribucion de angulos de enlace (bonds & angles)
y cambio de hibridacion sp3 entre el estado inicial y final de cada corrida.
Para cada subcarpeta de --data se toma el primer dump LAMMPS (estado pre) y el
ultimo dump completo (estado post), se cuentan los atomos sp1/sp2/sp3 a partir
de la coordinacion (columna c_coord si existe, si no se calcula con el cutoff)
y se enumeran todos los angulos de enlace dentro del cutoff. Escribe un CSV
resumen, los histogramas de angulos y de longitudes de enlace por corrida, y
un grafico del cambio de sp3.

Comando base:
    python analisis_bonds_angles_sp3.py --data simulaciones_5kev --out resultados_5kev
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

REF_ANGLES = [(109.47, "sp3"), (120.0, "sp2"), (180.0, "sp")]
REF_BONDS = [(1.42, "grafito sp2"), (1.54, "diamante sp3")]


def dump_step(path):
    return int(path.name.split(".")[-1])


def find_runs(data_dir):
    runs = []
    if any(p.name.split(".")[-1].isdigit() for p in data_dir.glob("dump.*")):
        runs.append(data_dir)
    for sub in sorted(p for p in data_dir.iterdir() if p.is_dir()):
        if any(p.name.split(".")[-1].isdigit() for p in sub.glob("dump.*")):
            runs.append(sub)
    return runs


def list_dumps(run_dir):
    dumps = [p for p in run_dir.glob("dump.*") if p.name.split(".")[-1].isdigit()]
    dumps.sort(key=dump_step)
    return dumps


def read_dump(path):
    with open(path) as f:
        f.readline()
        step = int(f.readline())
        f.readline()
        n_atoms = int(f.readline())
        f.readline()
        box = []
        for _ in range(3):
            lo, hi = f.readline().split()
            box.append(float(hi) - float(lo))
        columns = f.readline().split()[2:]
    table = pd.read_csv(path, sep=r"\s+", skiprows=9, nrows=n_atoms,
                        header=None, names=columns)
    if len(table) < n_atoms:
        return None
    return step, np.array(box, dtype=float), table


def first_full(dumps):
    for p in dumps:
        frame = read_dump(p)
        if frame is not None:
            return frame
    return None


def last_full(dumps, skip_step):
    for p in reversed(dumps):
        frame = read_dump(p)
        if frame is not None and frame[0] != skip_step:
            return frame
    return None


def wrapped_positions(table, box):
    pos = table[["x", "y", "z"]].to_numpy(dtype=float)
    pos = np.mod(pos, box)
    pos = np.minimum(pos, box - 1e-9)
    return pos


def coordination(table, pos, box, cutoff):
    if "c_coord" in table.columns:
        return table["c_coord"].to_numpy().round().astype(int)
    tree = cKDTree(pos, boxsize=box)
    neighbours = tree.query_ball_point(pos, cutoff)
    return np.array([len(n) - 1 for n in neighbours], dtype=int)


def hybridization_fractions(coord):
    total = coord.size
    sp1 = np.count_nonzero(coord == 2) / total
    sp2 = np.count_nonzero(coord == 3) / total
    sp3 = np.count_nonzero(coord == 4) / total
    other = 1.0 - sp1 - sp2 - sp3
    return sp1, sp2, sp3, other


def bond_lengths(pos, box, cutoff):
    tree = cKDTree(pos, boxsize=box)
    pairs = tree.query_pairs(cutoff, output_type="ndarray")
    if pairs.size == 0:
        return np.array([])
    vec = pos[pairs[:, 1]] - pos[pairs[:, 0]]
    vec -= box * np.round(vec / box)
    return np.linalg.norm(vec, axis=1)


def bond_angles(pos, box, cutoff):
    tree = cKDTree(pos, boxsize=box)
    neighbours = tree.query_ball_point(pos, cutoff)
    angles = []
    for i, nbrs in enumerate(neighbours):
        nbrs = [j for j in nbrs if j != i]
        if len(nbrs) < 2:
            continue
        vec = pos[nbrs] - pos[i]
        vec -= box * np.round(vec / box)
        unit = vec / np.linalg.norm(vec, axis=1)[:, None]
        cosines = unit @ unit.T
        a, b = np.triu_indices(len(nbrs), k=1)
        angles.append(np.degrees(np.arccos(np.clip(cosines[a, b], -1.0, 1.0))))
    if not angles:
        return np.array([])
    return np.concatenate(angles)


def plot_angles(theta_pre, theta_post, bins, out_path, title):
    edges = np.linspace(0.0, 180.0, bins + 1)
    fig, ax = plt.subplots(figsize=(6.0, 3.8), constrained_layout=True)
    ax.hist(theta_pre, bins=edges, density=True, alpha=0.55, color="#4C72B0", label="pre")
    ax.hist(theta_post, bins=edges, density=True, alpha=0.55, color="#C44E52", label="post")
    for ref, name in REF_ANGLES:
        ax.axvline(ref, color="gray", ls="--", lw=0.9)
        ax.text(ref, ax.get_ylim()[1] * 0.95, f" {name}", fontsize=8, va="top", rotation=90)
    ax.set_xlabel("angulo de enlace (grados)")
    ax.set_ylabel("densidad de probabilidad")
    ax.set_xlim(40, 180)
    ax.set_title(title)
    ax.legend()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_bonds(r_pre, r_post, cutoff, out_path, title):
    edges = np.linspace(0.8, cutoff, 80)
    fig, ax = plt.subplots(figsize=(6.0, 3.8), constrained_layout=True)
    ax.hist(r_pre, bins=edges, density=True, alpha=0.55, color="#4C72B0", label="pre")
    ax.hist(r_post, bins=edges, density=True, alpha=0.55, color="#C44E52", label="post")
    for ref, name in REF_BONDS:
        ax.axvline(ref, color="gray", ls="--", lw=0.9)
        ax.text(ref, ax.get_ylim()[1] * 0.95, f" {name}", fontsize=8, va="top", rotation=90)
    ax.set_xlabel("longitud de enlace (A)")
    ax.set_ylabel("densidad de probabilidad")
    ax.set_title(title)
    ax.legend()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_delta_sp3(resumen, out_path):
    nombres = [r["corrida"] for r in resumen]
    deltas = [r["delta_sp3"] for r in resumen]
    fig, ax = plt.subplots(figsize=(7.0, 0.5 * len(nombres) + 1.5), constrained_layout=True)
    colores = ["#C44E52" if d < 0 else "#4C72B0" for d in deltas]
    ax.barh(nombres, deltas, color=colores)
    ax.axvline(0.0, color="black", lw=0.8)
    ax.set_xlabel("cambio de fraccion sp3 (post - pre)")
    ax.set_title("Cambio de hibridacion sp3 por corrida")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def process_run(run, cutoff, bins, out_dir):
    dumps = list_dumps(run)
    pre = first_full(dumps)
    if pre is None:
        print(f"  {run.name}: sin dump inicial valido, se omite")
        return None
    post = last_full(dumps, pre[0])
    if post is None:
        print(f"  {run.name}: sin dump final valido distinto del inicial, se omite")
        return None

    step_pre, box_pre, table_pre = pre
    step_post, box_post, table_post = post

    pos_pre = wrapped_positions(table_pre, box_pre)
    pos_post = wrapped_positions(table_post, box_post)

    coord_pre = coordination(table_pre, pos_pre, box_pre, cutoff)
    coord_post = coordination(table_post, pos_post, box_post, cutoff)
    sp1a, sp2a, sp3a, othera = hybridization_fractions(coord_pre)
    sp1b, sp2b, sp3b, otherb = hybridization_fractions(coord_post)

    r_pre = bond_lengths(pos_pre, box_pre, cutoff)
    r_post = bond_lengths(pos_post, box_post, cutoff)
    theta_pre = bond_angles(pos_pre, box_pre, cutoff)
    theta_post = bond_angles(pos_post, box_post, cutoff)

    plot_angles(theta_pre, theta_post, bins, out_dir / f"angulos_{run.name}.png", run.name)
    plot_bonds(r_pre, r_post, cutoff, out_dir / f"enlaces_{run.name}.png", run.name)

    print(f"  {run.name}: sp3 {sp3a:.3f} -> {sp3b:.3f}  (delta {sp3b - sp3a:+.4f})")

    return {
        "corrida": run.name,
        "n_atomos": int(coord_post.size),
        "step_pre": step_pre,
        "step_post": step_post,
        "sp1_pre": round(sp1a, 4), "sp2_pre": round(sp2a, 4),
        "sp3_pre": round(sp3a, 4), "otros_pre": round(othera, 4),
        "sp1_post": round(sp1b, 4), "sp2_post": round(sp2b, 4),
        "sp3_post": round(sp3b, 4), "otros_post": round(otherb, 4),
        "delta_sp1": round(sp1b - sp1a, 4),
        "delta_sp2": round(sp2b - sp2a, 4),
        "delta_sp3": round(sp3b - sp3a, 4),
        "r_medio_pre": round(float(r_pre.mean()), 4) if r_pre.size else float("nan"),
        "r_medio_post": round(float(r_post.mean()), 4) if r_post.size else float("nan"),
        "theta_medio_pre": round(float(theta_pre.mean()), 3) if theta_pre.size else float("nan"),
        "theta_medio_post": round(float(theta_post.mean()), 3) if theta_post.size else float("nan"),
    }


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--data", required=True, type=Path,
                    help="carpeta con las corridas (subcarpetas con dumps LAMMPS)")
    ap.add_argument("--cutoff", type=float, default=2.064,
                    help="cutoff de vecinos C-C en A (primer minimo de g(r))")
    ap.add_argument("--bins", type=int, default=90,
                    help="numero de bins del histograma de angulos")
    ap.add_argument("--out", type=Path, default=Path("resultados"),
                    help="carpeta de salida para CSV y figuras")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)

    runs = find_runs(args.data)
    if not runs:
        raise SystemExit(f"No se encontraron dumps LAMMPS en {args.data}")

    print(f"Procesando {len(runs)} corrida(s) con cutoff = {args.cutoff} A")
    resumen = []
    for run in runs:
        fila = process_run(run, args.cutoff, args.bins, args.out)
        if fila is not None:
            resumen.append(fila)

    if not resumen:
        raise SystemExit("Ninguna corrida produjo resultados validos")

    df = pd.DataFrame(resumen)
    df.to_csv(args.out / "resumen.csv", index=False)
    plot_delta_sp3(resumen, args.out / "delta_sp3.png")

    print(f"\nListo. {len(resumen)} corrida(s) en {args.out}/")
    print(f"  resumen.csv, delta_sp3.png, angulos_*.png, enlaces_*.png")


if __name__ == "__main__":
    main()
