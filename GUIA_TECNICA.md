# GUÍA TÉCNICA Y MEJORES PRÁCTICAS
## Análisis de Carbono Amorfo con Python - Calidad Publicación

---

## 1. ESTRUCTURA DE DATOS FUNDAMENTAL

### 1.1 Clase AtomicSystem
```python
"""
Contenedor para un frame único de la simulación
Representa el estado de átomos en un momento específico
"""

from dataclasses import dataclass
from typing import Optional
import numpy as np

@dataclass
class AtomicSystem:
    """Frame único de simulación LAMMPS
    
    Attributes:
        atom_id: array(N,) - IDs de átomos (1-indexed)
        atom_type: array(N,) - Tipos (1=C in sitio, 2=C PKA)
        positions: array(N, 3) - Coordenadas x,y,z (Angstrom)
        velocities: array(N, 3) - Velocidades vx,vy,vz
        pe_atom: array(N,) - Energía potencial por átomo (eV)
        ke_atom: array(N,) - Energía cinética por átomo (eV)
        coordination: array(N,) - Número de coordinación
        stress: array(N, 6) - Tensor de estrés [σxx, σyy, σzz, σxy, σxz, σyz]
        box_bounds: tuple - ((xlo, xhi), (ylo, yhi), (zlo, zhi))
        timestep: int - Paso de simulación
        time_ps: float - Tiempo en picosegundos
    """
    atom_id: np.ndarray
    atom_type: np.ndarray
    positions: np.ndarray
    velocities: np.ndarray
    pe_atom: np.ndarray
    ke_atom: np.ndarray
    coordination: np.ndarray
    stress: np.ndarray
    box_bounds: tuple
    timestep: int
    time_ps: float
    
    @property
    def n_atoms(self) -> int:
        """Número total de átomos"""
        return len(self.atom_id)
    
    @property
    def total_pe(self) -> float:
        """Energía potencial total (eV)"""
        return self.pe_atom.sum()
    
    @property
    def total_ke(self) -> float:
        """Energía cinética total (eV)"""
        return self.ke_atom.sum()
    
    @property
    def pka_energy(self) -> float:
        """Energía cinética del PKA (eV) - type 2"""
        pka_mask = self.atom_type == 2
        return self.ke_atom[pka_mask].sum() if pka_mask.any() else 0.0
    
    def get_pka_position(self) -> Optional[np.ndarray]:
        """Retorna posición del PKA, None si no existe"""
        pka_mask = self.atom_type == 2
        if pka_mask.any():
            return self.positions[pka_mask][0]
        return None
    
    def get_coordination_stats(self) -> dict:
        """Estadísticas de coordinación
        
        Returns:
            dict con sp3_percent, sp2_percent, defect_count
        """
        sp3 = (self.coordination == 4).sum()
        sp2 = (self.coordination == 3).sum()
        defects = np.sum((self.coordination < 3) | (self.coordination > 4))
        
        return {
            'sp3_percent': 100 * sp3 / self.n_atoms,
            'sp2_percent': 100 * sp2 / self.n_atoms,
            'defect_percent': 100 * defects / self.n_atoms,
            'defect_count': int(defects)
        }
```

### 1.2 Clase Trajectory
```python
"""
Contenedor para trayectoria completa (múltiples frames)
Gestiona lectura y análisis temporal
"""

from typing import List, Iterator
from pathlib import Path

class Trajectory:
    """Trayectoria completa de simulación MD
    
    Gestiona múltiples frames (AtomicSystem) y proporciona
    funciones de análisis temporal
    """
    
    def __init__(self, frames: List[AtomicSystem]):
        """
        Args:
            frames: Lista de AtomicSystem en orden temporal
        """
        self.frames = frames
        self._validate()
    
    def _validate(self):
        """Validar consistencia de datos"""
        if not self.frames:
            raise ValueError("Trayectoria vacía")
        
        n_atoms = self.frames[0].n_atoms
        for i, frame in enumerate(self.frames):
            if frame.n_atoms != n_atoms:
                raise ValueError(
                    f"Frame {i}: inconsistencia en número de átomos "
                    f"({frame.n_atoms} vs {n_atoms})"
                )
    
    def __len__(self) -> int:
        return len(self.frames)
    
    def __getitem__(self, idx) -> AtomicSystem:
        return self.frames[idx]
    
    def __iter__(self) -> Iterator[AtomicSystem]:
        return iter(self.frames)
    
    @property
    def time_array(self) -> np.ndarray:
        """Array de tiempos en ps"""
        return np.array([f.time_ps for f in self.frames])
    
    @property
    def total_pe_evolution(self) -> np.ndarray:
        """Evolución de energía potencial total"""
        return np.array([f.total_pe for f in self.frames])
    
    @property
    def total_ke_evolution(self) -> np.ndarray:
        """Evolución de energía cinética total"""
        return np.array([f.total_ke for f in self.frames])
    
    @property
    def pka_ke_evolution(self) -> np.ndarray:
        """Evolución de energía cinética del PKA"""
        return np.array([f.pka_energy for f in self.frames])
    
    def get_coordination_evolution(self) -> dict:
        """Evolución de coordinación en tiempo
        
        Returns:
            dict con keys 'sp3_percent', 'sp2_percent', 'defect_percent'
            cada uno es array(n_frames,)
        """
        sp3_pct = []
        sp2_pct = []
        defect_pct = []
        
        for frame in self.frames:
            stats = frame.get_coordination_stats()
            sp3_pct.append(stats['sp3_percent'])
            sp2_pct.append(stats['sp2_percent'])
            defect_pct.append(stats['defect_percent'])
        
        return {
            'sp3_percent': np.array(sp3_pct),
            'sp2_percent': np.array(sp2_pct),
            'defect_percent': np.array(defect_pct)
        }
    
    @classmethod
    def from_lammps_dumps(cls, dump_files: List[Path], 
                          coord_cutoff: float = 1.85) -> 'Trajectory':
        """Construir desde archivos LAMMPS dump
        
        Args:
            dump_files: Lista de archivos .* en orden temporal
            coord_cutoff: Cutoff para cálculo de coordinación (Å)
        
        Returns:
            Trajectory object completamente poblado
        """
        frames = []
        for dump_file in sorted(dump_files):
            frame = read_lammps_dump(dump_file, coord_cutoff)
            frames.append(frame)
        return cls(frames)
```

---

## 2. LECTURA ROBUSTA DE ARCHIVOS LAMMPS

### 2.1 Parsingeo del Formato Dump
```python
"""
Lectura robusta de archivos dump LAMMPS con manejo de variaciones de formato
"""

import re
from pathlib import Path
import numpy as np
import logging

logger = logging.getLogger(__name__)

def read_lammps_dump(filepath: Path, coord_cutoff: float = 1.85) -> AtomicSystem:
    """Lee un archivo dump LAMMPS en formato 'custom'
    
    Args:
        filepath: Path al archivo dump
        coord_cutoff: Cutoff para calcular coordinación (Å)
    
    Returns:
        AtomicSystem con todos los datos extraídos
    
    Raises:
        ValueError: Si formato es inválido
        IOError: Si archivo no existe o no es legible
    
    Ejemplo:
        >>> frame = read_lammps_dump(Path("dump.ballistic.00000"))
        >>> print(frame.n_atoms, frame.time_ps)
        2000 0.5
    """
    
    if not filepath.exists():
        raise IOError(f"Archivo no encontrado: {filepath}")
    
    with open(filepath, 'r') as f:
        lines = f.readlines()
    
    # Parse header
    if lines[0].strip() != "ITEM: TIMESTEP":
        raise ValueError("Formato LAMMPS dump no reconocido (línea 1)")
    
    timestep = int(lines[1].strip())
    
    # Box bounds
    if "ITEM: BOX BOUNDS" not in lines[2]:
        raise ValueError("ITEM: BOX BOUNDS no encontrado")
    
    box_bounds = _parse_box_bounds(lines[3:6])
    
    # Data section
    if "ITEM: ATOMS" not in lines[6]:
        raise ValueError("ITEM: ATOMS no encontrado")
    
    # Detectar columnas dinámicamente
    header_line = lines[6].split()
    columns = header_line[2:]  # Saltar "ITEM:" y "ATOMS"
    
    logger.info(f"Columnas detectadas: {columns}")
    
    # Parsear datos
    data_lines = lines[7:]
    n_atoms = _parse_num_atoms(lines[5])
    
    data_array = np.zeros((n_atoms, len(columns)))
    
    for i, line in enumerate(data_lines[:n_atoms]):
        try:
            values = line.split()
            data_array[i] = np.array(values, dtype=float)
        except (ValueError, IndexError) as e:
            raise ValueError(f"Error parsando línea {7+i}: {line}") from e
    
    # Asignar columnas según el diccionario de mapeo
    col_map = {col: i for i, col in enumerate(columns)}
    
    # Validar columnas requeridas
    required = {'id', 'type', 'x', 'y', 'z'}
    if not required.issubset(col_map.keys()):
        raise ValueError(
            f"Columnas requeridas no encontradas. Requiere {required}, "
            f"encontró {set(col_map.keys())}"
        )
    
    # Extraer datos básicos
    atom_id = data_array[:, col_map['id']].astype(int)
    atom_type = data_array[:, col_map['type']].astype(int)
    positions = np.column_stack([
        data_array[:, col_map['x']],
        data_array[:, col_map['y']],
        data_array[:, col_map['z']]
    ])
    
    # Velocidades (pueden no estar)
    if all(v in col_map for v in ['vx', 'vy', 'vz']):
        velocities = np.column_stack([
            data_array[:, col_map['vx']],
            data_array[:, col_map['vy']],
            data_array[:, col_map['vz']]
        ])
    else:
        velocities = np.zeros_like(positions)
    
    # Energías (pueden no estar)
    pe_atom = (data_array[:, col_map['c_pe_atom']] 
               if 'c_pe_atom' in col_map else np.zeros(n_atoms))
    ke_atom = (data_array[:, col_map['c_ke_atom']] 
               if 'c_ke_atom' in col_map else np.zeros(n_atoms))
    
    # Coordinación (puede no estar)
    coordination = (data_array[:, col_map['c_coord']].astype(int)
                    if 'c_coord' in col_map 
                    else _calculate_coordination(positions, coord_cutoff))
    
    # Estrés (6 componentes)
    stress_cols = [f'c_stress[{i}]' for i in range(1, 7)]
    if all(col in col_map for col in stress_cols):
        stress = np.column_stack([
            data_array[:, col_map[col]] for col in stress_cols
        ])
    else:
        stress = np.zeros((n_atoms, 6))
    
    # Calcular time_ps (asumiendo timestep 0.001 ps en metal units)
    time_ps = timestep * 0.001
    
    return AtomicSystem(
        atom_id=atom_id,
        atom_type=atom_type,
        positions=positions,
        velocities=velocities,
        pe_atom=pe_atom,
        ke_atom=ke_atom,
        coordination=coordination,
        stress=stress,
        box_bounds=box_bounds,
        timestep=timestep,
        time_ps=time_ps
    )


def _parse_box_bounds(lines: list) -> tuple:
    """Parse BOX BOUNDS lines"""
    bounds = []
    for line in lines:
        vals = line.split()
        bounds.append((float(vals[0]), float(vals[1])))
    return tuple(bounds)


def _parse_num_atoms(line: str) -> int:
    """Extract número de átomos de línea ITEM: NUMBER OF ATOMS"""
    return int(line.strip())


def _calculate_coordination(positions: np.ndarray, 
                           cutoff: float = 1.85) -> np.ndarray:
    """Calcular coordinación por fuerza bruta (O(n²), solo si es necesario)
    
    Args:
        positions: array(n_atoms, 3)
        cutoff: distancia cutoff en Angstrom
    
    Returns:
        array(n_atoms,) con número de coordinación
    """
    n_atoms = len(positions)
    coord = np.zeros(n_atoms, dtype=int)
    
    for i in range(n_atoms):
        for j in range(i+1, n_atoms):
            dist = np.linalg.norm(positions[i] - positions[j])
            if dist < cutoff:
                coord[i] += 1
                coord[j] += 1
    
    return coord
```

---

## 3. CÁLCULO DE RDF - PUBLICACIÓN

### 3.1 Implementación Eficiente
```python
"""
Radial Distribution Function con normalización correcta
Implementación compatible con sistemas periódicos
"""

from scipy import stats

def calculate_rdf(positions: np.ndarray,
                 box_bounds: tuple,
                 r_max: float = 6.0,
                 n_bins: int = 150,
                 particle_type: Optional[np.ndarray] = None,
                 type_filter: Optional[int] = None) -> tuple:
    """Calcula RDF g(r) con caja periódica
    
    Args:
        positions: array(N, 3) - coordenadas atómicas
        box_bounds: ((xlo, xhi), (ylo, yhi), (zlo, zhi))
        r_max: distancia máxima (Å)
        n_bins: número de bins
        particle_type: array(N,) - tipo de cada átomo (opcional)
        type_filter: si especificado, solo usar átomos de este tipo
    
    Returns:
        (r_values, g_r, g_r_error)
        - r_values: array(n_bins) - centros de bins
        - g_r: array(n_bins) - RDF
        - g_r_error: array(n_bins) - error estadístico
    
    Referencia:
        Evans & Searles (2011) - "The fluctuation theorem"
        Frenkel & Smit (2002) - "Understanding Molecular Simulation"
    """
    
    # Masking si es necesario
    if type_filter is not None and particle_type is not None:
        mask = particle_type == type_filter
        positions = positions[mask]
    
    N = len(positions)
    box_lengths = np.array([
        box_bounds[0][1] - box_bounds[0][0],
        box_bounds[1][1] - box_bounds[1][0],
        box_bounds[2][1] - box_bounds[2][0]
    ])
    
    volume = np.prod(box_lengths)
    density = N / volume
    
    # Bins
    r_values = np.linspace(0, r_max, n_bins)
    dr = r_max / n_bins
    bin_centers = r_values[:-1] + dr/2
    
    # Calcular distancias con PBC (imagen mínima)
    hist = np.zeros(n_bins - 1)
    
    for i in range(N):
        # Vector diferencia con PBC
        diffs = positions - positions[i]
        
        # Aplicar condiciones periódicas (imagen mínima)
        for dim in range(3):
            diffs[:, dim] = diffs[:, dim] - box_lengths[dim] * np.round(
                diffs[:, dim] / box_lengths[dim]
            )
        
        # Distancias
        dists = np.linalg.norm(diffs, axis=1)
        dists = dists[dists > 0]  # Excluir self
        
        # Histogram
        hist_i, _ = np.histogram(dists, bins=r_values)
        hist += hist_i
    
    # Normalizar
    # g(r) = (hist / N) / (density * 4π r² dr)
    shell_volumes = 4 * np.pi * bin_centers**2 * dr
    g_r = hist / (N * density * shell_volumes)
    
    # Error (Poisson statistics)
    g_r_error = np.sqrt(hist) / (N * density * shell_volumes)
    
    return bin_centers, g_r, g_r_error


def rdf_multiple_frames(trajectory: Trajectory,
                        r_max: float = 6.0,
                        n_bins: int = 150) -> tuple:
    """Promediar RDF sobre múltiples frames
    
    Returns:
        (r_values, g_r_mean, g_r_std)
    """
    
    rdf_list = []
    
    for frame in trajectory:
        r, g, _ = calculate_rdf(
            frame.positions,
            frame.box_bounds,
            r_max=r_max,
            n_bins=n_bins
        )
        rdf_list.append(g)
    
    rdf_array = np.array(rdf_list)
    g_r_mean = rdf_array.mean(axis=0)
    g_r_std = rdf_array.std(axis=0)
    
    return r, g_r_mean, g_r_std
```

---

## 4. GRÁFICOS DE PUBLICACIÓN - MATPLOTLIB

### 4.1 Estilos Tipo Nature/Science
```python
"""
Configuración de matplotlib para gráficos de publicación
Consistente con Nature, Science, Physical Review
"""

import matplotlib as mpl
import matplotlib.pyplot as plt
from pathlib import Path

class PublicationStyle:
    """Gestor de estilos para gráficos de publicación"""
    
    # Configuración global
    FONTS = {
        'serif': ['Times New Roman', 'DejaVu Serif', 'serif'],
        'sans-serif': ['Arial', 'Helvetica', 'sans-serif'],
    }
    
    SIZES = {
        'figure_single': (4.0, 3.0),      # inches
        'figure_double': (8.0, 3.5),
        'figure_wide': (7.0, 2.5),
        'font_title': 14,
        'font_axis': 12,
        'font_label': 11,
        'font_legend': 10,
        'font_annotation': 9,
    }
    
    COLORS = {
        'data': '#000000',          # Negro
        'error': '#666666',         # Gris
        'highlight': '#E74C3C',     # Rojo
        'secondary': '#3498DB',     # Azul
        'background': '#F8F9FA',    # Gris claro
    }
    
    @staticmethod
    def setup_nature_style():
        """Aplicar estilo Nature"""
        mpl.rcParams.update({
            # Fuentes
            'font.family': 'serif',
            'font.serif': PublicationStyle.FONTS['serif'],
            'font.size': PublicationStyle.SIZES['font_axis'],
            
            # Figura
            'figure.figsize': PublicationStyle.SIZES['figure_single'],
            'figure.dpi': 100,
            'savefig.dpi': 300,
            'savefig.bbox': 'tight',
            'savefig.pad_inches': 0.05,
            
            # Ejes
            'axes.linewidth': 1.0,
            'axes.labelsize': PublicationStyle.SIZES['font_label'],
            'axes.titlesize': PublicationStyle.SIZES['font_title'],
            'axes.grid': True,
            'axes.grid.axis': 'y',
            'axes.axisbelow': True,
            
            # Grid
            'grid.color': '#CCCCCC',
            'grid.linestyle': ':',
            'grid.linewidth': 0.5,
            'grid.alpha': 0.3,
            
            # Ticks
            'xtick.labelsize': PublicationStyle.SIZES['font_axis'],
            'ytick.labelsize': PublicationStyle.SIZES['font_axis'],
            'xtick.major.size': 4,
            'ytick.major.size': 4,
            'xtick.major.width': 0.8,
            'ytick.major.width': 0.8,
            'xtick.direction': 'in',
            'ytick.direction': 'in',
            
            # Leyenda
            'legend.fontsize': PublicationStyle.SIZES['font_legend'],
            'legend.frameon': False,
            'legend.loc': 'best',
            
            # Líneas
            'lines.linewidth': 1.5,
            'lines.markersize': 6,
            
            # Export
            'ps.usedistiller': 'xpdf',  # Para PDF vectorial
        })


def create_publication_figure(figsize: tuple = None, 
                             nrows: int = 1, 
                             ncols: int = 1) -> tuple:
    """Crear figura compatible con publicación
    
    Returns:
        (fig, axes) - fig es matplotlib.figure.Figure
    """
    if figsize is None:
        figsize = PublicationStyle.SIZES['figure_single']
    
    fig, axes = plt.subplots(
        nrows, ncols, 
        figsize=figsize,
        constrained_layout=True
    )
    
    return fig, axes


def save_publication_figure(fig: plt.Figure, 
                           filepath: Path,
                           dpi: int = 300,
                           format: str = 'pdf'):
    """Guardar figura para publicación
    
    Args:
        fig: matplotlib Figure
        filepath: destino (sin extensión)
        dpi: resolución (300 para impresión)
        format: 'pdf' o 'png'
    """
    
    output_path = filepath.with_suffix(f'.{format}')
    
    fig.savefig(
        output_path,
        dpi=dpi,
        format=format,
        bbox_inches='tight',
        pad_inches=0.05,
        transparent=False,
        facecolor='white'
    )
    
    print(f"Guardado: {output_path}")
```

### 4.2 Ejemplo: RDF con Calidad Publicación
```python
def plot_rdf_publication(r_values: np.ndarray,
                        g_r: np.ndarray,
                        g_r_error: np.ndarray,
                        cutoff: float = 1.85,
                        output_path: Path = None) -> plt.Figure:
    """Plot RDF estilo publicación
    
    Args:
        r_values: array de r en Angstrom
        g_r: RDF g(r)
        g_r_error: error estadístico
        cutoff: línea vertical en cutoff C-C
        output_path: si se proporciona, guarda figura
    
    Returns:
        matplotlib Figure object
    """
    
    PublicationStyle.setup_nature_style()
    fig, ax = create_publication_figure()
    
    # Plot principal
    ax.fill_between(r_values, g_r - g_r_error, g_r + g_r_error,
                    alpha=0.2, color=PublicationStyle.COLORS['secondary'],
                    label='Error (1σ)')
    ax.plot(r_values, g_r, 
            color=PublicationStyle.COLORS['data'],
            linewidth=2.0,
            label='g(r)')
    
    # Cutoff line
    ax.axvline(cutoff, color='red', linestyle='--', 
               linewidth=1.0, alpha=0.7, label=f'C-C cutoff ({cutoff} Å)')
    
    # Etiquetas
    ax.set_xlabel(r'Distance $r$ (Å)', fontsize=PublicationStyle.SIZES['font_label'])
    ax.set_ylabel(r'Radial Distribution Function $g(r)$', 
                  fontsize=PublicationStyle.SIZES['font_label'])
    ax.set_xlim(0, r_values.max())
    ax.set_ylim(0, None)
    
    # Leyenda
    ax.legend(loc='upper right', frameon=False)
    
    # Grid
    ax.grid(True, axis='y', alpha=0.3)
    
    if output_path:
        save_publication_figure(fig, output_path, dpi=300, format='pdf')
    
    return fig
```

---

## 5. PROCESAMIENTO EN BATCH

### 5.1 Pipeline Modular
```python
"""
Procesamiento de múltiples energías de PKA (20, 40, 60 keV)
con generación automática de reportes
"""

from pathlib import Path
from typing import Dict, List
import json

class AnalysisPipeline:
    """Pipeline para análisis completo de múltiples casos"""
    
    def __init__(self, data_dir: Path, output_dir: Path):
        """
        Args:
            data_dir: Directorio con subdirectorios por energía
            output_dir: Directorio para resultados
        """
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.results = {}
    
    def process_all_energies(self, energies: List[int] = [20, 40, 60]):
        """Procesar múltiples energías de PKA
        
        Args:
            energies: lista de energías en keV
        """
        
        for energy in energies:
            logger.info(f"Procesando PKA {energy} keV...")
            
            # Directorio específico
            energy_dir = self.data_dir / f'pka_{energy}keV'
            if not energy_dir.exists():
                logger.warning(f"Directorio no encontrado: {energy_dir}")
                continue
            
            # Archivos dump
            dump_files = list(energy_dir.glob('dump.*'))
            if not dump_files:
                logger.warning(f"No hay archivos dump en {energy_dir}")
                continue
            
            # Cargar trayectoria
            try:
                traj = Trajectory.from_lammps_dumps(dump_files)
            except Exception as e:
                logger.error(f"Error cargando {energy_dir}: {e}")
                continue
            
            # Análisis
            result = self._analyze_single_case(traj, energy)
            self.results[energy] = result
            
            # Generar figuras
            self._generate_figures(traj, energy)
        
        # Comparación global
        self._generate_comparison_figure()
        self._generate_summary_table()
    
    def _analyze_single_case(self, traj: Trajectory, energy: int) -> dict:
        """Análisis completo de un caso"""
        
        # RDF del frame final
        final_frame = traj.frames[-1]
        r, g_r, g_r_err = calculate_rdf(
            final_frame.positions,
            final_frame.box_bounds,
            r_max=6.0,
            n_bins=150
        )
        
        # Coordinación final
        coord_stats = final_frame.get_coordination_stats()
        
        # Daño
        damage = self._calculate_damage(traj)
        
        return {
            'energy': energy,
            'rdf': (r, g_r, g_r_err),
            'coordination': coord_stats,
            'damage': damage,
            'pe_evolution': traj.total_pe_evolution,
            'ke_evolution': traj.total_ke_evolution,
            'pka_ke_evolution': traj.pka_ke_evolution,
            'time_array': traj.time_array
        }
    
    def _calculate_damage(self, traj: Trajectory) -> dict:
        """Cuantificar daño residual"""
        
        initial_pos = traj.frames[0].positions
        final_pos = traj.frames[-1].positions
        
        displacement = np.linalg.norm(final_pos - initial_pos, axis=1)
        max_displacement = displacement.max()
        
        # Defectos finales
        defects = traj.frames[-1].coordination < 3
        n_defects = defects.sum()
        
        return {
            'max_displacement_angstrom': float(max_displacement),
            'n_defects': int(n_defects),
            'defect_ratio': float(n_defects / len(initial_pos))
        }
    
    def _generate_figures(self, traj: Trajectory, energy: int):
        """Generar figuras estándar"""
        # [Implementar plots específicos]
        pass
    
    def _generate_comparison_figure(self):
        """Figura comparativa de múltiples energías"""
        # [Implementar comparación]
        pass
    
    def _generate_summary_table(self):
        """Tabla resumen en CSV y JSON"""
        
        summary_data = []
        for energy, result in self.results.items():
            summary_data.append({
                'energy_keV': energy,
                'max_displacement_A': result['damage']['max_displacement_angstrom'],
                'n_defects': result['damage']['n_defects'],
                'sp3_percent': result['coordination']['sp3_percent'],
                'sp2_percent': result['coordination']['sp2_percent'],
            })
        
        # CSV
        import pandas as pd
        df = pd.DataFrame(summary_data)
        df.to_csv(self.output_dir / 'summary.csv', index=False)
        
        # JSON
        with open(self.output_dir / 'summary.json', 'w') as f:
            json.dump(self.results, f, indent=2, default=str)
        
        logger.info("Tabla resumen guardada")
```

---

## 6. VALIDACIÓN Y TESTING

### 6.1 Test básicos
```python
"""
Tests unitarios para módulos core
"""

import unittest
import numpy as np
from pathlib import Path

class TestAtomicSystem(unittest.TestCase):
    
    def setUp(self):
        """Crear sistema de prueba"""
        self.n_atoms = 100
        self.positions = np.random.rand(self.n_atoms, 3) * 10
        self.atom_id = np.arange(1, self.n_atoms + 1)
        self.atom_type = np.ones(self.n_atoms, dtype=int)
        self.atom_type[0] = 2  # PKA
        
        self.system = AtomicSystem(
            atom_id=self.atom_id,
            atom_type=self.atom_type,
            positions=self.positions,
            velocities=np.zeros((self.n_atoms, 3)),
            pe_atom=np.random.rand(self.n_atoms) * -5,
            ke_atom=np.random.rand(self.n_atoms) * 0.1,
            coordination=np.full(self.n_atoms, 4),
            stress=np.zeros((self.n_atoms, 6)),
            box_bounds=((0, 10), (0, 10), (0, 10)),
            timestep=1000,
            time_ps=1.0
        )
    
    def test_n_atoms(self):
        self.assertEqual(self.system.n_atoms, self.n_atoms)
    
    def test_pka_detection(self):
        pka_pos = self.system.get_pka_position()
        self.assertIsNotNone(pka_pos)
        np.testing.assert_array_equal(pka_pos, self.positions[0])
    
    def test_coordination_stats(self):
        stats = self.system.get_coordination_stats()
        self.assertIn('sp3_percent', stats)
        self.assertGreater(stats['sp3_percent'], 0)

class TestLAMMPSReader(unittest.TestCase):
    
    def test_read_valid_dump(self):
        # Usar archivo de prueba real
        test_file = Path("tests/data/test_dump.out")
        if test_file.exists():
            frame = read_lammps_dump(test_file)
            self.assertGreater(frame.n_atoms, 0)


if __name__ == '__main__':
    unittest.main()
```

---

## 7. GUÍA DE MEJORES PRÁCTICAS

### 7.1 Eficiencia Computacional
```
✓ Usar numpy vectorización (evitar loops Python)
✓ Pre-asignar arrays con np.zeros()
✓ Usar memory-mapping para archivos grandes
✓ Implementar progress bars (tqdm) para operaciones largas
✓ Perfilar con cProfile para bottlenecks

✗ No cargar toda la trayectoria en RAM (chunking)
✗ No recalcular lo mismo múltiples veces (cache)
```

### 7.2 Reproducibilidad
```
✓ Guardar parámetros en config.yaml
✓ Usar random seeds fijos
✓ Documentar versiones de dependencias
✓ Generar logs detallados
✓ Versionar código (git)

✗ Hardcodear valores mágicos
✗ No guardar estado intermedios
```

### 7.3 Visualización para Publicación
```
✓ PDF vectorial (no rasterizado)
✓ Colores accesibles (colorblind-friendly)
✓ Leyendas sin fondo
✓ Grid sutil (alpha=0.3)
✓ DPI=300 para impresión

✗ Colores predeterminados matplotlib
✗ 3D plots (prefieren 2D proyecciones)
✗ Demasiadas colores (máx 3-4)
```

---

## NOTAS FINALES

Este documento es tu guía técnica para desarrollo en Claude Code. 
Los fragmentos de código son punto de partida - adaptarlos a tu 
contexto específico y tus requerimientos únicos.

**Lectura recomendada paralela**:
- Evans & Searles (2011) - Fluctuation Theorem
- Frenkel & Smit (2002) - Understanding Molecular Simulation Ch.4 (RDF)
- Mishin et al. (2005) - Structural stability & lattice defects (defects)
