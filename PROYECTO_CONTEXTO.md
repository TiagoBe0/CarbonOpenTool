# HERRAMIENTA DE ANÁLISIS DE CARBONO AMORFO (a-C)
## Contexto Completo para Desarrollo con Claude Code

---

## 1. CONTEXTO CIENTÍFICO

### 1.1 Proyecto de Investigación
- **Institución**: CONICET, Argentina
- **Orientación**: Doctorado en Física - Ciencia de Materiales
- **Foco**: Simulaciones de Dinámica Molecular (MD) de carbono amorfo
- **Herramienta de Simulación**: LAMMPS (Large-scale Atomic/Molecular Massively Parallel Simulator)
- **Potencial Interatómico**: CEDIP (C-EDP) con corrección ZBL

### 1.2 Propiedades de Carbono Amorfo Estudiadas
El carbono amorfo es un material con átomos de carbono sp² y sp³ desordenados sin estructura cristalina. Las simulaciones MD estudian:

- **Defectos de Punto y Cascadas de PKA** (Primary Knock-on Atom)
  - Energías del PKA: 20 keV, 40 keV, 60 keV
  - Comportamiento balístico y relajación
  - Generación de vacancias y átomos intersticiales
  
- **Propiedades Estructurales**
  - Distribución de Distancias Interatómicas (RDF - Radial Distribution Function)
  - Distribución de Ángulos de Enlace
  - Distribución de Coordinación Atómica
  - Densidad de Electrones (DOS) - si datos disponibles
  
- **Propiedades Dinámicas**
  - Energía Potencial (PE) durante la cascada
  - Energía Cinética (KE) del PKA
  - Temperatura Local (Tactive)
  - Estrés y Virial
  
- **Caracterización de Daño**
  - Desplazamientos de átomos (displacement)
  - Identificación de defectos residuales
  - Número de defectos de Frenkel
  - Radio de daño

---

## 2. REQUISITOS TÉCNICOS

### 2.1 Entradas (Input Data)
La herramienta debe procesar archivos de LAMMPS:

**Archivos dump.custom**
```
Formato: id type x y z vx vy vz c_pe_atom c_ke_atom c_coord 
         c_stress[1-6]
Generados: 
  - dump.ballistic_ac.*.* (evolución durante cascada, Δt=5fs)
  - dump.relax_ac.*.* (relajación, Δt=20fs)
  - dump.final_ac.* (estado final con estrés)
```

**Archivos de configuración LAMMPS**
```
- run_pka_sp3_20.slurm, run_pka_sp3_40.slurm, run_pka_sp3_60.slurm
- pka_camorfo.txt (script LAMMPS master)
```

### 2.2 Dependencias Python
```python
# Core
numpy >= 1.21
scipy >= 1.7
pandas >= 1.3

# Análisis molecular
MDAnalysis >= 2.3 (lectura/análisis de trayectorias)
ase >= 3.22 (Atomic Simulation Environment - análisis estructural)

# Visualización (PUBLICACIÓN)
matplotlib >= 3.5 (con backend PDF/SVG)
seaborn >= 0.12 (estilización)
plotly >= 5.0 (gráficos interactivos - opcional)

# Estadística
scikit-learn >= 1.0
statsmodels >= 0.13

# Utilidades
tqdm >= 4.62 (barras de progreso)
pyyaml >= 5.4 (configuración)
pathlib, logging (stdlib)
```

---

## 3. ARQUITECTURA DE LA HERRAMIENTA

### 3.1 Módulos Principales

```
amorphous_carbon_analyzer/
│
├── __init__.py
├── config.yaml                    # Configuración (cutoffs, estilos, etc)
│
├── core/
│   ├── __init__.py
│   ├── reader.py                 # Lectura de dump LAMMPS
│   ├── trajectory.py             # Clase Trajectory (contenedor de frames)
│   └── atoms.py                  # Clase AtomicSystem
│
├── analysis/
│   ├── __init__.py
│   ├── structural.py             # RDF, ADF, coordinación
│   ├── dynamics.py               # Energía, temperatura, estrés
│   ├── defects.py                # Identificación de defectos
│   └── damage.py                 # Cuantificación de daño
│
├── visualization/
│   ├── __init__.py
│   ├── publication_plots.py      # Gráficos tipo publicación
│   ├── styles.py                 # Estilos matplotlib (Nature, Science)
│   └── utils.py                  # Funciones auxiliares
│
├── io/
│   ├── __init__.py
│   ├── export.py                 # Exportar a PDF, PNG (DPI=300)
│   └── report.py                 # Generar reportes
│
└── main.py                        # Script principal
```

### 3.2 Flujo de Trabajo

```
1. CARGAR DATOS
   - Leer archivos dump LAMMPS
   - Validar datos
   - Construir Trajectory object

2. ANÁLISIS ESTRUCTURAL (por frame o promediado)
   - Calcular RDF (g(r))
   - Calcular ADF (g(θ))
   - Coordinación atómica
   - Distancias de enlace

3. ANÁLISIS DINÁMICO (series temporales)
   - Energía potencial vs tiempo
   - Energía cinética del PKA
   - Temperatura local
   - Estrés virial

4. IDENTIFICACIÓN DE DEFECTOS
   - Vacancias (coordinación < 3)
   - Átomos intersticiales
   - Cambios de coordinación

5. CUANTIFICACIÓN DE DAÑO
   - Número de defectos de Frenkel
   - Radio de daño
   - Distribución espacial de defectos

6. VISUALIZACIÓN
   - Gráficos de calidad publicación
   - Estilos: Nature, Physical Review
   - Exportar: PDF/PNG (300 dpi)
   - Generar figura compilada
```

---

## 4. ESPECIFICACIONES DE ANÁLISIS

### 4.1 Análisis Estructural

**Radial Distribution Function (RDF)**
- Rango: 0.5 - 6.0 Å
- Bins: 100-200
- Cutoff para enlaces: 1.85 Å (C-C)
- Normalización: por densidad media

**Angular Distribution Function (ADF)**
- Rango: 0° - 180°
- Bins: 50-100
- Tipos de ángulos: C-C-C

**Distribución de Coordinación**
- sp³ (coordinación 4): distancia < 1.85 Å
- sp² (coordinación 3): distancia < 1.85 Å
- Defectos: coordinación ≠ 3,4

### 4.2 Análisis de Energía

**Energía Potencial**
- Extraer c_pe_atom (energía por átomo)
- Promediar (eV/átomo)
- Gráfico vs tiempo (ps)

**Energía Cinética del PKA**
- Extraer c_ke_pka (energía total del PKA)
- Gráfico vs tiempo
- Identificar threshold de relajación

**Temperatura**
- Extraer c_Tactive (región activa)
- Gráfico vs tiempo
- Calcular Tmax, tiempo de equilibración

### 4.3 Defectología

**Identificación de Defectos**
```
Vacancia: átomo con coordinación < 3
Intersticial: "defecto inverso" - región con densidad aumentada
Defectos de Frenkel: parejas vacancia-intersticial
```

**Distancia de Daño Residual**
- Desplazamiento máximo desde estructura inicial
- Radio envolvente de defectos
- Volumen afectado

---

## 5. ESPECIFICACIONES DE GRÁFICOS (PUBLICACIÓN)

### 5.1 Estilo y Formato
- **Tipo de letra**: Serif (preferiblemente Times New Roman) para consistencia con publicaciones
- **Tamaño de fuente**: 
  - Títulos: 14pt
  - Ejes: 12pt
  - Leyendas: 10pt
- **Ancho líneas**: 1.5-2.0 pt (visible en impresión)
- **Marcadores**: 5-7pt de diámetro
- **Resolución**: 300 dpi (impresión) / 100 dpi (web)

### 5.2 Figura 1: Propiedades Estructurales
```
Subplots:
(a) RDF - g(r) vs r (Å)
    - Línea continua negra, grosor 2pt
    - Sombreado gris para picos
    - Línea vertical punteada en r=1.85Å
    
(b) ADF - g(θ) vs θ (°)
    - Línea continua, 2pt
    
(c) Distribución de Coordinación (histograma)
    - Barras separadas: sp³, sp², defectos
    - Colores: azul, rojo, negro
    
(d) Número de coordinación vs energía (scatter)
    - Puntos con transparencia 0.6
```

### 5.3 Figura 2: Evolución Temporal (Dinámica)
```
Subplots (paneles de 4):
(a) Energía potencial normalizada
(b) Energía cinética del PKA
(c) Temperatura región activa
(d) Número de defectos de Frenkel

Eje X común: tiempo (ps)
Línea vertical discontinua en t_relajación
Sombreado gris: fase balística (0-5ps típicamente)
```

### 5.4 Figura 3: Mapa de Daño
```
Visualización 3D/2D de defectos
- Estructura inicial: puntos grises pequeños
- Defectos finales: coloreados por tipo
  * Vacancias: rojo
  * Intersticiales: azul
  * Coordinación anómala: naranja
- Vista XY, XZ, perspectiva
```

### 5.5 Comparación Multi-energía
```
Paneles por energía PKA (20, 40, 60 keV)
- RDF superpuestos (colores diferentes)
- Evolución energética comparada
- Tabla: resumen de daño para cada energía
```

---

## 6. PARÁMETROS Y CONFIGURACIÓN

### 6.1 Cutoffs Moleculares
```yaml
# C-C bond distances
c_c_bond_min: 1.5    # Å (umbral bajo)
c_c_bond_max: 1.85   # Å (umbral estándar CEDIP)
c_c_bond_loose: 2.0  # Å (análisis flexible)

# Coordinación
coord_cutoff: 1.85   # Å

# RDF/ADF
rdf_rmax: 6.0        # Å
rdf_nbins: 150
adf_nbins: 90

# Defectos
vacancy_coord_threshold: 2.5
intersticial_distance: 0.8  # Å (movimiento mínimo)

# Daño
damage_identification_method: "vacancy"  # o "displacement"
damage_distance_radius: 10.0  # Å
```

### 6.2 Configuración de Visualización
```yaml
# Estilos
style: "publication"  # "publication" o "presentation"
color_scheme: "nature"  # "nature", "science", "custom"
figure_size_single: [4.0, 3.0]  # inches
figure_size_double: [8.0, 3.5]

# Resolución
dpi_screen: 100
dpi_print: 300

# Exportación
formats: ["pdf", "png"]
transparent: false
```

---

## 7. SALIDAS (OUTPUT)

### 7.1 Datos Tabulares
- `rdf_results.csv`: r, g(r), g(r)_error
- `coordination_stats.csv`: frame, sp3%, sp2%, defects%
- `energy_evolution.csv`: time(ps), PE, KE, T
- `damage_summary.csv`: energía, n_vacancies, n_interstitials, n_frenkel

### 7.2 Gráficos Publicables
- `fig1_structural_properties.pdf` (300 dpi)
- `fig2_temporal_evolution.pdf` (300 dpi)
- `fig3_damage_map.pdf` (300 dpi)
- `fig4_comparison_multiE.pdf` (300 dpi)
- `figS1_supplementary.pdf` (datos adicionales)

### 7.3 Reportes
- `analysis_report.txt`: resumen de análisis
- `README_figures.txt`: descripción de figuras para manuscrito
- `raw_data/`: archivos .npy, .h5 con datos procesados

---

## 8. ESTÁNDARES DE CÓDIGO

### 8.1 Estilo Python
- **PEP 8** completo
- **Type hints** en funciones públicas
- **Docstrings** (Google style): todas las funciones/clases
- **Logging** en lugar de print()
- **Testeo**: unittest para módulos core

### 8.2 Documentación
- Docstrings extensos con ejemplos
- README.md con instrucciones de uso
- Ejemplos en notebooks (si aplica)
- Inline comments en lógica compleja

### 8.3 Validación de Datos
- Verificar integridad de archivos LAMMPS
- Manejo de excepciones robusto
- Warnings para datos inconsistentes
- Logs de auditoría

---

## 9. CASOS DE USO INMEDIATOS

### Caso 1: Análisis Básico de PKA 40 keV
```
Input: dump.ballistic_ac.test.*, dump.relax_ac.test.*, dump.final_ac.test
Output: 
  - RDF en estado final
  - Evolución energética
  - Identificación de defectos
  - 3 figuras PDF publicables
```

### Caso 2: Comparación Multi-Energía
```
Input: 6 conjunto de archivos (20, 40, 60 keV x2)
Output:
  - RDF superpuestos
  - Energía comparativa
  - Tabla de daño
  - Figura síntesis
```

### Caso 3: Batch Processing
```
Input: directorio con subdirectorios por energía
Output: reportes automáticos para cada, tabla comparativa global
```

---

## 10. REFERENCIAS Y CONTEXTO BIBLIOGRÁFICO

### Papers Relevantes (en tu proyecto)
- **CEDIP Potential**: Físet al., Phys. Rev. B (parametrización)
- **Cascadas en a-C**: Estudios con LAMMPS en sistemas similares
- **Defects in a-C**: Análisis estructural de carbono amorfo

### Métodos Computacionales
- **RDF**: Standard en análisis de vidrios y materiales amorfos
- **Defect ID**: Por coordinación atómica (método estándar)
- **Energy evolution**: Análisis de cascadas de radiación en Phys. Rev. B

---

## 11. NOTAS ESPECIALES PARA CLAUDE CODE

### Prioridades
1. **Robustez**: Manejo de archivos LAMMPS con formato variable
2. **Escalabilidad**: Procesar trayectorias de 60,000+ frames
3. **Visualización**: Gráficos que compitan con publicaciones
4. **Reproducibilidad**: Seeds, parámetros guardados en config

### Restricciones Conocidas
- LAMMPS dump format puede variar (orden de columnas)
- Eficiencia memoria: no cargar todo en RAM si N > 50,000 frames
- Matplotlib backend debe soportar PDF vectorial (evitar rasterizado)

### Mejoras Futuras
- Integración con OVITO (visualización 3D)
- Machine Learning para predicción de defectos
- Análisis de vibraciones (phonon DOS)
- GUI con Tkinter o web app (Streamlit/Dash)

---

## 12. ESTRUCTURA DE CARPETAS DEL PROYECTO

```
project_amorphous_carbon/
├── data/
│   ├── raw/                    # Archivos dump LAMMPS originales
│   │   ├── pka_20keV/
│   │   ├── pka_40keV/
│   │   └── pka_60keV/
│   └── processed/              # Datos procesados (.npy, .h5)
│
├── src/
│   └── amorphous_carbon_analyzer/
│       └── [módulos descritos en 3.1]
│
├── notebooks/
│   ├── 01_explore_data.ipynb
│   ├── 02_rdf_analysis.ipynb
│   └── 03_damage_assessment.ipynb
│
├── config/
│   ├── default.yaml
│   ├── styles/
│   │   ├── nature.mplstyle
│   │   └── science.mplstyle
│   └── colormaps/
│
├── output/
│   ├── figures/                # PDF/PNG generados
│   ├── tables/                 # CSV de resultados
│   └── reports/                # Reportes de texto
│
├── tests/
│   ├── test_reader.py
│   ├── test_analysis.py
│   └── test_visualization.py
│
├── requirements.txt
├── setup.py
├── README.md
└── PROYECTO_CONTEXTO.md        # Este archivo
```

---

## RESUMEN: NEXT STEPS PARA CLAUDE CODE

1. **Crear skeleton** de módulos con docstrings
2. **Implementar reader.py** robusto para LAMMPS dumps
3. **Implementar análisis estructural** (RDF, ADF, coordinación)
4. **Crear publication_plots.py** con estilos (Nature/Science)
5. **Integrar exportación** PDF/PNG de alta resolución
6. **Batch processing** para múltiples energías
7. **Testing** exhaustivo con tus datos reales

---

**Versión**: 1.0  
**Autor**: CONICET Doctoral Research Context  
**Última actualización**: 2026-05-09  
**Estado**: Listo para Claude Code Development
