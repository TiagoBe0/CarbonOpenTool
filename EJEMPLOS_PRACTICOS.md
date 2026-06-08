# EJEMPLOS PRÁCTICOS DE USO
## Herramienta Análisis Carbono Amorfo

---

## Ejemplo 1: Uso Básico - Carga y RDF

### Escenario
Tienes un archivo `dump.ballistic_ac.test.00000` de tu simulación PKA 40 keV.
Quieres calcular y plotear la RDF del estado final.

### Código

```python
#!/usr/bin/env python
"""
Ejemplo 1: Cargar dump LAMMPS y calcular RDF
"""

from pathlib import Path
from amorphous_carbon_analyzer.core.reader import read_lammps_dump
from amorphous_carbon_analyzer.analysis.structural import calculate_rdf
from amorphous_carbon_analyzer.visualization.publication_plots import plot_rdf_publication

# Configuración
dump_file = Path("data/dump.ballistic_ac.test.00000")
output_dir = Path("output/figures")
output_dir.mkdir(parents=True, exist_ok=True)

# 1. Leer archivo dump
print(f"Leyendo {dump_file}...")
frame = read_lammps_dump(dump_file, coord_cutoff=1.85)
print(f"✓ Cargado: {frame.n_atoms} átomos, timestep={frame.timestep}, t={frame.time_ps} ps")

# 2. Calcular RDF
print("Calculando RDF...")
r, g_r, g_r_error = calculate_rdf(
    frame.positions,
    frame.box_bounds,
    r_max=6.0,
    n_bins=150
)
print(f"✓ RDF calculada: {len(r)} bins")

# 3. Plotear
print("Generando figura...")
fig = plot_rdf_publication(
    r, g_r, g_r_error,
    cutoff=1.85,
    output_path=output_dir / "rdf_final_40keV"
)
print(f"✓ Guardado: {output_dir}/rdf_final_40keV.pdf")

# 4. Información del sistema
print("\nEstadísticas del sistema:")
print(f"  Energía total: {frame.total_pe:.2f} eV")
print(f"  Coordinación sp³: {frame.get_coordination_stats()['sp3_percent']:.1f}%")
print(f"  Coordinación sp²: {frame.get_coordination_stats()['sp2_percent']:.1f}%")
print(f"  Defectos: {frame.get_coordination_stats()['defect_count']}")
```

### Salida Esperada
```
Leyendo data/dump.ballistic_ac.test.00000...
✓ Cargado: 2000 átomos, timestep=1000, t=1.0 ps
Calculando RDF...
✓ RDF calculada: 150 bins
Generando figura...
✓ Guardado: output/figures/rdf_final_40keV.pdf

Estadísticas del sistema:
  Energía total: -8234.56 eV
  Coordinación sp³: 65.3%
  Coordinación sp²: 32.1%
  Defectos: 45
```

---

## Ejemplo 2: Análisis de Trayectoria Completa

### Escenario
Tienes la **trayectoria completa** (ballistic + relaxation) en múltiples frames.
Quieres analizar la evolución de energía, temperatura y defectos.

### Código

```python
#!/usr/bin/env python
"""
Ejemplo 2: Análisis temporal de trayectoria completa
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from amorphous_carbon_analyzer.core.reader import read_lammps_dump
from amorphous_carbon_analyzer.core.trajectory import Trajectory
from amorphous_carbon_analyzer.analysis.dynamics import (
    extract_energy_evolution,
    identify_relaxation_time,
    smooth_energy
)
from amorphous_carbon_analyzer.visualization.styles import PublicationStyle
from amorphous_carbon_analyzer.visualization.publication_plots import (
    create_publication_figure,
    save_publication_figure
)

# Configuración
data_dir = Path("data/pka_40keV")
output_dir = Path("output/figures")
output_dir.mkdir(parents=True, exist_ok=True)

# 1. Cargar trayectoria
print("Cargando trayectoria...")
dump_files = sorted(data_dir.glob("dump.ballistic*"))
dump_files += sorted(data_dir.glob("dump.relax*"))

traj = Trajectory.from_lammps_dumps(dump_files, coord_cutoff=1.85)
print(f"✓ Trayectoria: {len(traj)} frames, {traj[0].n_atoms} átomos")

# 2. Extraer energía
print("Extrayendo evolución energética...")
energy_data = extract_energy_evolution(traj)
time = energy_data['time_array']
pe = smooth_energy(energy_data['pe_evolution'], window=10)
ke = smooth_energy(energy_data['ke_evolution'], window=10)
pka_ke = energy_data['pka_ke_evolution']

# 3. Identificar fin de cascada
print("Identificando fase balística...")
t_relax = identify_relaxation_time(pka_ke, time, threshold=0.1)
print(f"✓ Fin de cascada: {t_relax:.2f} ps")

# 4. Crear figura
PublicationStyle.setup_nature_style()
fig, axes = create_publication_figure(figsize=(8, 6), nrows=2, ncols=2)

# Subplot 1: PE
axes[0, 0].plot(time, pe, 'k-', linewidth=2)
axes[0, 0].axvline(t_relax, color='red', linestyle='--', alpha=0.7)
axes[0, 0].fill_between(time[time < t_relax], pe.min(), pe.max(), 
                         alpha=0.1, color='gray', label='Ballistic phase')
axes[0, 0].set_ylabel('Total PE (eV)')
axes[0, 0].legend(loc='best', frameon=False)
axes[0, 0].grid(True, alpha=0.3)

# Subplot 2: KE total
axes[0, 1].plot(time, ke, 'b-', linewidth=2)
axes[0, 1].axvline(t_relax, color='red', linestyle='--', alpha=0.7)
axes[0, 1].set_ylabel('Total KE (eV)')
axes[0, 1].grid(True, alpha=0.3)

# Subplot 3: KE PKA (más importante)
axes[1, 0].plot(time, pka_ke, 'r-', linewidth=2, label='PKA KE')
axes[1, 0].axvline(t_relax, color='red', linestyle='--', alpha=0.7)
axes[1, 0].axhline(pka_ke[0] * 0.1, color='gray', linestyle=':', alpha=0.7, 
                    label='10% threshold')
axes[1, 0].set_ylabel('PKA KE (eV)')
axes[1, 0].set_xlabel('Time (ps)')
axes[1, 0].legend(loc='best', frameon=False)
axes[1, 0].grid(True, alpha=0.3)

# Subplot 4: Coordinación
coord_evolution = traj.get_coordination_evolution()
axes[1, 1].plot(time, coord_evolution['sp3_percent'], 'b-', 
                linewidth=2, label='sp³ (%)')
axes[1, 1].plot(time, coord_evolution['sp2_percent'], 'r-', 
                linewidth=2, label='sp² (%)')
axes[1, 1].axvline(t_relax, color='red', linestyle='--', alpha=0.7)
axes[1, 1].set_ylabel('Coordination (%)')
axes[1, 1].set_xlabel('Time (ps)')
axes[1, 1].legend(loc='best', frameon=False)
axes[1, 1].grid(True, alpha=0.3)

# Etiqueta común
fig.suptitle(f'PKA 40 keV - Temporal Evolution', fontsize=14, weight='bold')

# Guardar
save_publication_figure(fig, output_dir / "temporal_evolution_40keV")
print(f"✓ Guardado: {output_dir}/temporal_evolution_40keV.pdf")

plt.close()

# 5. Resumen
print("\n" + "="*60)
print("RESUMEN ANÁLISIS - PKA 40 keV")
print("="*60)
print(f"Número de frames: {len(traj)}")
print(f"Duración total: {time[-1]:.1f} ps")
print(f"Energía inicial: {energy_data['pe_evolution'][0]:.2f} eV")
print(f"Energía final: {energy_data['pe_evolution'][-1]:.2f} eV")
print(f"ΔE (final-inicial): {energy_data['pe_evolution'][-1] - energy_data['pe_evolution'][0]:.2f} eV")
print(f"Fin de cascada: {t_relax:.2f} ps")
print(f"sp³% inicial: {coord_evolution['sp3_percent'][0]:.1f}%")
print(f"sp³% final: {coord_evolution['sp3_percent'][-1]:.1f}%")
print("="*60)
```

### Salida Esperada
```
Cargando trayectoria...
✓ Trayectoria: 12 frames, 2000 átomos
Extrayendo evolución energética...
Identificando fase balística...
✓ Fin de cascada: 4.23 ps
✓ Guardado: output/figures/temporal_evolution_40keV.pdf

============================================================
RESUMEN ANÁLISIS - PKA 40 keV
============================================================
Número de frames: 12
Duración total: 41.0 ps
Energía inicial: -8245.32 eV
Energía final: -8238.95 eV
ΔE (final-inicial): 6.37 eV
Fin de cascada: 4.23 ps
sp³% inicial: 63.2%
sp³% final: 64.8%
============================================================
```

---

## Ejemplo 3: Comparación Multi-Energía

### Escenario
Tienes simulaciones de PKA a **3 energías diferentes** (20, 40, 60 keV).
Quieres comparar RDF y daño residual.

### Código

```python
#!/usr/bin/env python
"""
Ejemplo 3: Análisis comparativo multi-energía
"""

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from amorphous_carbon_analyzer.core.reader import read_lammps_dump
from amorphous_carbon_analyzer.analysis.structural import calculate_rdf
from amorphous_carbon_analyzer.visualization.styles import PublicationStyle
from amorphous_carbon_analyzer.visualization.publication_plots import (
    create_publication_figure,
    save_publication_figure
)

# Configuración
energies = [20, 40, 60]
data_base = Path("data")
output_dir = Path("output/figures")
output_dir.mkdir(parents=True, exist_ok=True)

# Colores para cada energía
colors = {
    20: '#1f77b4',  # Azul
    40: '#ff7f0e',  # Naranja
    60: '#d62728'   # Rojo
}

# Diccionario para resultados
results = {}

# ========== ANÁLISIS INDIVIDUAL ==========
print("Analizando cada energía...")
for energy in energies:
    print(f"\n  PKA {energy} keV:")
    
    # Buscar archivo final
    final_files = list((data_base / f"pka_{energy}keV").glob("dump.final*"))
    if not final_files:
        print(f"    ✗ No encontrado dump.final")
        continue
    
    dump_file = final_files[0]
    
    # Cargar frame final
    frame_final = read_lammps_dump(dump_file, coord_cutoff=1.85)
    print(f"    ✓ {frame_final.n_atoms} átomos")
    
    # Cargar frame inicial (para defectos)
    initial_files = list((data_base / f"pka_{energy}keV").glob("dump.ballistic*00000*"))
    if initial_files:
        frame_initial = read_lammps_dump(initial_files[0], coord_cutoff=1.85)
        displacement = np.linalg.norm(
            frame_final.positions - frame_initial.positions,
            axis=1
        )
        max_displacement = displacement.max()
        defects = (frame_final.coordination < 3).sum()
    else:
        max_displacement = 0.0
        defects = 0
    
    # Calcular RDF
    r, g_r, g_r_err = calculate_rdf(
        frame_final.positions,
        frame_final.box_bounds,
        r_max=6.0,
        n_bins=150
    )
    
    coord_stats = frame_final.get_coordination_stats()
    
    results[energy] = {
        'r': r,
        'g_r': g_r,
        'g_r_err': g_r_err,
        'sp3_percent': coord_stats['sp3_percent'],
        'sp2_percent': coord_stats['sp2_percent'],
        'n_defects': defects,
        'max_displacement': max_displacement,
        'pe_total': frame_final.total_pe
    }
    
    print(f"    Defectos: {defects}")
    print(f"    Max displacement: {max_displacement:.2f} Å")

# ========== FIGURA COMPARATIVA ==========
print("\nGenerando figura comparativa...")
PublicationStyle.setup_nature_style()
fig, axes = create_publication_figure(figsize=(12, 4), nrows=1, ncols=3)

# Subplot 1: RDF
for energy in energies:
    if energy not in results:
        continue
    r = results[energy]['r']
    g_r = results[energy]['g_r']
    g_r_err = results[energy]['g_r_err']
    
    axes[0].fill_between(r, g_r - g_r_err, g_r + g_r_err,
                         alpha=0.15, color=colors[energy])
    axes[0].plot(r, g_r, color=colors[energy], linewidth=2,
                label=f'{energy} keV')

axes[0].axvline(1.85, color='black', linestyle='--', alpha=0.5, linewidth=1)
axes[0].set_xlabel(r'Distance $r$ (Å)')
axes[0].set_ylabel(r'g(r)')
axes[0].set_xlim(0, 6)
axes[0].legend(loc='upper right', frameon=False)
axes[0].grid(True, alpha=0.3, axis='y')

# Subplot 2: Defectos
energies_present = [e for e in energies if e in results]
defects = [results[e]['n_defects'] for e in energies_present]
bars = axes[1].bar(range(len(energies_present)), defects, 
                   color=[colors[e] for e in energies_present],
                   alpha=0.7, edgecolor='black', linewidth=1.5)
axes[1].set_xticks(range(len(energies_present)))
axes[1].set_xticklabels([f'{e} keV' for e in energies_present])
axes[1].set_ylabel('Number of Defects')
axes[1].grid(True, alpha=0.3, axis='y')

# Añadir valores en barras
for bar in bars:
    height = bar.get_height()
    axes[1].text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height)}',
                ha='center', va='bottom', fontsize=10)

# Subplot 3: Desplazamiento máximo
displacements = [results[e]['max_displacement'] for e in energies_present]
bars = axes[2].bar(range(len(energies_present)), displacements,
                   color=[colors[e] for e in energies_present],
                   alpha=0.7, edgecolor='black', linewidth=1.5)
axes[2].set_xticks(range(len(energies_present)))
axes[2].set_xticklabels([f'{e} keV' for e in energies_present])
axes[2].set_ylabel(r'Max Displacement (Å)')
axes[2].grid(True, alpha=0.3, axis='y')

# Añadir valores en barras
for bar in bars:
    height = bar.get_height()
    axes[2].text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.2f}',
                ha='center', va='bottom', fontsize=10)

fig.suptitle('Multi-Energy Comparison', fontsize=14, weight='bold')
save_publication_figure(fig, output_dir / "comparison_multiE")
print(f"✓ Guardado: {output_dir}/comparison_multiE.pdf")

# ========== TABLA RESUMEN ==========
print("\nGenerando tabla resumen...")
summary_data = []
for energy in energies_present:
    summary_data.append({
        'Energy (keV)': energy,
        'Defects': results[energy]['n_defects'],
        'Max Disp (Å)': f"{results[energy]['max_displacement']:.2f}",
        'sp³ (%)': f"{results[energy]['sp3_percent']:.1f}",
        'sp² (%)': f"{results[energy]['sp2_percent']:.1f}"
    })

df = pd.DataFrame(summary_data)
df.to_csv(output_dir / "comparison_summary.csv", index=False)
print(f"✓ Tabla: {output_dir}/comparison_summary.csv")
print("\n" + df.to_string(index=False))

plt.close()
```

### Salida Esperada
```
Analizando cada energía...

  PKA 20 keV:
    ✓ 2000 átomos
    Defectos: 12
    Max displacement: 2.34 Å

  PKA 40 keV:
    ✓ 2000 átomos
    Defectos: 45
    Max displacement: 3.87 Å

  PKA 60 keV:
    ✓ 2000 átomos
    Defectos: 78
    Max displacement: 5.12 Å

Generando figura comparativa...
✓ Guardado: output/figures/comparison_multiE.pdf
✓ Tabla: output/figures/comparison_summary.csv

  Energy (keV)  Defects Max Disp (Å) sp³ (%) sp² (%)
             20       12         2.34   65.3    31.2
             40       45         3.87   64.1    32.5
             60       78         5.12   62.8    33.8
```

---

## Ejemplo 4: Uso con Configuración YAML

### Escenario
Quieres usar un archivo **config.yaml** para parametrizar tu análisis
sin cambiar código.

### config.yaml
```yaml
# configuracion_mi_proyecto.yaml

structural_analysis:
  rdf:
    r_max: 6.0
    n_bins: 150
    c_c_bond_cutoff: 1.85

defect_analysis:
  defect_detection:
    method: "coordination"
    vacancy_coord_threshold: 2.5

visualization:
  style: "publication"
  colors:
    primary: "#000000"
    highlight: "#E74C3C"

project_info:
  title: "My PKA Study"
```

### Código
```python
#!/usr/bin/env python
"""
Ejemplo 4: Uso con configuración YAML
"""

import yaml
from pathlib import Path

# Cargar configuración
with open("configuracion_mi_proyecto.yaml") as f:
    config = yaml.safe_load(f)

# Usar parámetros
r_max = config['structural_analysis']['rdf']['r_max']
n_bins = config['structural_analysis']['rdf']['n_bins']
cutoff = config['structural_analysis']['rdf']['c_c_bond_cutoff']

print(f"Configuración cargada:")
print(f"  r_max: {r_max} Å")
print(f"  n_bins: {n_bins}")
print(f"  cutoff: {cutoff} Å")
print(f"  Proyecto: {config['project_info']['title']}")

# Usar en análisis
from amorphous_carbon_analyzer.analysis.structural import calculate_rdf

frame = load_frame()  # Tu código
r, g_r, g_r_err = calculate_rdf(
    frame.positions,
    frame.box_bounds,
    r_max=r_max,
    n_bins=n_bins
)
```

---

## Ejemplo 5: Automatización Completa con Logging

### Código
```python
#!/usr/bin/env python
"""
Ejemplo 5: Pipeline completo con logging
"""

import logging
from pathlib import Path
from datetime import datetime

# Configurar logging
log_file = Path("output") / f"analysis_{datetime.now():%Y%m%d_%H%M%S}.log"
log_file.parent.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_file),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

logger.info("="*70)
logger.info("INICIANDO ANÁLISIS CARBONO AMORFO")
logger.info("="*70)

try:
    logger.info("Configuración cargada")
    
    # Análisis
    logger.info("Cargando trayectoria...")
    traj = load_trajectory("data/pka_40keV")
    logger.info(f"✓ {len(traj)} frames cargados")
    
    logger.info("Calculando RDF...")
    r, g_r, g_r_err = analyze_rdf(traj)
    logger.info(f"✓ RDF calculada (r_max={r.max():.2f} Å)")
    
    logger.info("Generando figuras...")
    generate_figures(traj, output_dir="output/figures")
    logger.info(f"✓ Figuras guardadas en output/figures/")
    
    logger.info("="*70)
    logger.info("ANÁLISIS COMPLETADO EXITOSAMENTE")
    logger.info("="*70)
    
except Exception as e:
    logger.error(f"Error durante análisis: {e}", exc_info=True)
    raise

```

---

## Tips de Debugging

### Ver estructura de un dump
```python
from amorphous_carbon_analyzer.core.reader import read_lammps_dump
frame = read_lammps_dump("dump.ballistic_ac.00000")

print(frame)
# AtomicSystem(
#   n_atoms=2000,
#   timestep=0,
#   time_ps=0.0,
#   total_pe=-8245.32,
#   ...
# )
```

### Inspeccionar columnas detectadas
```python
with open("dump.ballistic_ac.00000") as f:
    lines = f.readlines()
    header = lines[6]
    print("Columnas encontradas:", header)
```

### Validar RDF
```python
# La integral de RDF debe acercarse a N
integral = np.trapz(4 * np.pi * r**2 * g_r, r)
print(f"Integral g(r): {integral:.1f} (debe ser ~{frame.n_atoms})")
```

### Benchmark de velocidad
```python
import time

start = time.time()
r, g_r, g_r_err = calculate_rdf(...)
elapsed = time.time() - start

print(f"RDF calculada en {elapsed:.2f} segundos")
```

---

## Próximos Pasos

1. **Copia ejemplos** a tu proyecto
2. **Ejecuta** con tus datos reales
3. **Verifica** que las figuras se generan correctamente
4. **Ajusta parámetros** en config.yaml
5. **Automatiza** con scripts batch

¡Éxito con tu análisis!
