# CarbonOpenTool

A Python toolkit for post-processing and analysis of molecular dynamics (MD) simulations of amorphous carbon (a-C). Built around LAMMPS dump files, it computes structural, dynamic, and defect properties and produces publication-quality figures.

---

## Calcular g(r) para una muestra de carbono amorfo

La función de distribución radial g(r) describe cómo varía la densidad atómica en función de la distancia a un átomo de referencia. Para un material amorfo, el primer pico de g(r) indica la distancia de enlace más probable (~1.5 Å en a-C).

### Desde la CLI

```bash
# Un único frame final
ca rdf --input dump.final_ac.0 --output results/

# Promediado sobre una trayectoria de relajación
ca rdf --input "dump.relax_ac.*" --output results/ --average
```

### Desde Python

```python
from ac_analyzer.core.reader import read_lammps_dump
from ac_analyzer.analysis.rdf import rdf_from_frame, running_coordination
import matplotlib.pyplot as plt

# Leer el dump de LAMMPS
frame = read_lammps_dump("dump.final_ac.0")

# Calcular g(r)  (r_max en Å, 150 bins entre 0.5 y 6.0 Å)
r, g_r, g_r_err = rdf_from_frame(frame, r_max=6.0, n_bins=150, r_min=0.5)

# Número de coordinación corriente n(r)
density = len(frame.positions) / frame.box_lengths.prod()
n_r = running_coordination(r, g_r, density)
# n_r evaluado al primer mínimo (~1.85 Å) da el número de coordinación medio

# Graficar
fig, ax = plt.subplots()
ax.plot(r, g_r)
ax.fill_between(r, g_r - g_r_err, g_r + g_r_err, alpha=0.3)
ax.set_xlabel("r (Å)")
ax.set_ylabel("g(r)")
ax.set_title("Función de distribución radial — a-C")
plt.savefig("results/rdf.pdf", dpi=300)
```

El algoritmo usa `cKDTree` con condiciones periódicas de contorno (PBC) y normalización estándar:

$$g(r) = \frac{\text{hist}(r)}{N \cdot \rho \cdot 4\pi r^2 \Delta r}$$

---

## Detección de clusters sp² (daño por radiación)

Siguiendo a **Robertson & O'Reilly (PRB 35, 2946, 1987)**, en el carbono amorfo
los sitios sp² no se distribuyen al azar sino que se agrupan en *clusters
grafíticos*. El **tamaño y la densidad de esos clusters** (orden de medio
alcance) describen el daño por radiación mejor que la fracción sp² global: una
cascada que rompe enlaces sp³ y reconstruye sp² hace crecer y conectar estos
clusters (grafitización inducida).

Este análisis identifica los átomos sp² (coordinación 3), los agrupa en
componentes conexas con un grafo de enlaces C–C bajo PBC y reporta métricas
pensadas para cuantificar daño:

| Métrica | Qué indica |
| ------- | ---------- |
| `largest_size` (M_max) | tamaño del cluster grafítico mayor (átomos) |
| `largest_fraction` | qué fracción del sp² está en el cluster mayor |
| `n_clusters`, `cluster_number_density` | número y densidad de clusters |
| `clustered_fraction` | fracción de sp² en clusters de ≥2 átomos |
| `radius_gyration_largest` | extensión espacial del cluster mayor (Å) |
| `largest_percolates` | si el cluster mayor cruza la caja (grafitización extendida) |
| `gap_estimate_eV` | gap heurístico `E_g ≈ 2|β|/√M` (Robertson) |

### Desde la CLI

```bash
# Estado final de cada corrida
ca sp2 muestras_ca/ --out results/

# Evolución a lo largo de la cascada (1 de cada 5 dumps)
ca sp2 muestras_ca/ --frame all --stride 5
```

Genera `results/sp2/<corrida>.csv` (una fila por frame) y `results/sp2_resumen.csv`.

### Desde Python

```python
from ac_analyzer import parse_lammps_dump, find_sp2_clusters

frame = parse_lammps_dump("dump.final_ac.0")
m = find_sp2_clusters(frame, bond_cutoff=1.85)
print(m["largest_size"], m["n_clusters"], m["gap_estimate_eV"])

# Evolución temporal de la grafitización
from ac_analyzer import Trajectory
traj = Trajectory([parse_lammps_dump(p) for p in dumps])
ev = traj.get_sp2_cluster_evolution()   # arrays vs. frame
```

---

## Features

- **Structural analysis** — Radial Distribution Function (RDF), Angular Distribution Function (ADF), coordination number distributions, bond/angle statistics
- **sp² cluster detection** — connected graphitic clusters, size distribution, largest-cluster tracking, percolation, gap estimate (radiation-damage metrics, Robertson 1987)
- **Defect characterization** — Frenkel pair counting, defect clustering, atom displacement tracking, Voronoi tessellation
- **Order parameters** — Steinhardt parameters, static structure factor
- **Energy & dynamics** — potential energy evolution, PKA cascade analysis (20 / 40 / 60 keV)
- **Visualization** — publication-ready plots (PDF, 300 dpi, Nature/Science style)
- **CLI interface** — `ca` command with auto-discovery of analysis modules

---

## Installation

```bash
git clone https://github.com/TiagoBe0/CarbonOpenTool.git
cd CarbonOpenTool
pip install -e .
```

**Requirements:** Python ≥ 3.9, numpy, scipy, pandas, matplotlib, tqdm, pyyaml

Optional dependencies for extended analysis:
```bash
pip install MDAnalysis ase pyscal seaborn plotly
```

---

## Quick Start

```bash
# Run RDF analysis on a LAMMPS dump file
ca rdf --input dump.final_ac.* --output results/

# Compute coordination numbers
ca coordination --input dump.final_ac.*

# Analyze Frenkel pairs across a trajectory
python scripts/compute_frenkel_pairs.py --config config_example.yaml
```

See `config_example.yaml` for all available parameters.

---

## Project Structure

```
CarbonOpenTool/
├── src/ac_analyzer/
│   ├── core/          # Data classes, LAMMPS readers
│   ├── analysis/      # RDF, ADF, coordination, defects, Steinhardt, Voronoi...
│   ├── cli/           # Command-line interface
│   └── visualization/ # Plotting utilities
├── scripts/           # Standalone analysis and batch-processing scripts
├── scripts_lammps/    # LAMMPS input files for PKA cascade simulations
├── tests/
└── config_example.yaml
```

---

## Scientific Context

This tool was developed for CONICET doctoral research on radiation damage in amorphous carbon. The simulations use the CEDIP (C-EDP) interatomic potential with ZBL correction in LAMMPS. Analysis targets PKA cascade events at 20, 40, and 60 keV to characterize:

- sp² / sp³ hybridization evolution
- Residual defect populations
- Structural recovery during thermal relaxation

---

## Input Data Format

The toolkit reads **LAMMPS custom dump files** with columns:

```
id type x y z vx vy vz c_pe_atom c_ke_atom c_coord c_stress[1-6]
```

Expected file naming:
- `dump.ballistic_ac.*.*` — cascade evolution (Δt = 5 fs)
- `dump.relax_ac.*.*` — relaxation phase (Δt = 20 fs)
- `dump.final_ac.*` — final state with stress

---

## License

MIT
