# CarbonOpenTool

A Python toolkit for post-processing and analysis of molecular dynamics (MD) simulations of amorphous carbon (a-C). Built around LAMMPS dump files, it computes structural, dynamic, and defect properties and produces publication-quality figures.

---

## Features

- **Structural analysis** — Radial Distribution Function (RDF), Angular Distribution Function (ADF), coordination number distributions, bond/angle statistics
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
