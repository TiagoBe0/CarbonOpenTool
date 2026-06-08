# CHECKLIST IMPLEMENTACIÓN HERRAMIENTA ANÁLISIS CARBONO AMORFO
## Para desarrollo con Claude Code

---

## FASE 1: INFRAESTRUCTURA BASE (Sprint 1 - Día 1-2)

### 1.1 Estructura de Directorios y Setup
```
☐ Crear estructura de carpetas (ver PROYECTO_CONTEXTO.md §12)
☐ Crear setup.py con dependencias
☐ Crear requirements.txt actualizado
☐ Inicializar git repo con .gitignore
☐ Crear README.md básico
```

### 1.2 Módulos Core - Estructuras de Datos
**Archivo: src/amorphous_carbon_analyzer/core/atoms.py**

```
☐ Clase AtomicSystem (dataclass)
  ☐ Propiedades básicas (positions, velocities, etc.)
  ☐ Properties: n_atoms, total_pe, total_ke, pka_energy
  ☐ Method: get_pka_position()
  ☐ Method: get_coordination_stats()
  ☐ Docstrings completos (Google style)
  ☐ Type hints en todos los parámetros
  ☐ Validación en __init__

☐ Clase Trajectory
  ☐ Constructor que recibe lista de frames
  ☐ Métodos __len__, __getitem__, __iter__
  ☐ Properties: time_array, total_pe_evolution, total_ke_evolution
  ☐ Method: get_coordination_evolution()
  ☐ Classmethod: from_lammps_dumps() - IMPORTANTE
  ☐ Docstrings y ejemplos
```

### 1.3 Sistema de Logging
```
☐ Crear logger global en __init__.py
☐ Configurar niveles DEBUG, INFO, WARNING
☐ Log a archivo + consola
☐ Usar logging en lugar de print()
```

---

## FASE 2: LECTURA DE ARCHIVOS (Sprint 1 - Día 2-3)

### 2.1 Parser LAMMPS Robusto
**Archivo: src/amorphous_carbon_analyzer/core/reader.py**

```
☐ Function read_lammps_dump(filepath, coord_cutoff)
  ☐ Validar que archivo existe
  ☐ Parse línea ITEM: TIMESTEP
  ☐ Parse BOX BOUNDS (detectar formato)
  ☐ Parse ATOMS header (detectar columnas dinámicamente)
  ☐ Detección automática de columnas
    ☐ Requeridas: id, type, x, y, z
    ☐ Opcionales: vx, vy, vz, c_pe_atom, c_ke_atom, c_coord, c_stress[1-6]
  ☐ Manejo robusto de errores
  ☐ Logging detallado de parsed columns
  ☐ Tests con archivos reales

☐ Function _parse_box_bounds(lines)
  ☐ Extraer (xlo, xhi), (ylo, yhi), (zlo, zhi)
  ☐ Manejo de formato con/sin "pp pp pp"

☐ Function _calculate_coordination(positions, cutoff)
  ☐ Si no está en dump, calcular por distancia
  ☐ Implementación O(n²) aceptable para ~2000 átomos
  ☐ Usar NearestNeighbors de sklearn si es lenta

☐ Function read_multiple_dumps(dump_files: list)
  ☐ Iterar en orden temporal
  ☐ Validar consistencia (mismo N)
  ☐ Return Trajectory object
  ☐ Progress bar (tqdm)
```

### 2.2 Validación de Datos
```
☐ Función validate_trajectory(traj)
  ☐ Verificar N constante
  ☐ Verificar posiciones dentro de box_bounds
  ☐ Verificar energías razonables
  ☐ Warnings si hay anomalías

☐ Tests unitarios
  ☐ test_reader.py con archivos de prueba
  ☐ Casos: archivo válido, formato inválido, archivo vacío
```

---

## FASE 3: ANÁLISIS ESTRUCTURAL (Sprint 2 - Día 1-2)

### 3.1 RDF - Radial Distribution Function
**Archivo: src/amorphous_carbon_analyzer/analysis/structural.py**

```
☐ Function calculate_rdf(positions, box_bounds, r_max, n_bins, ...)
  ☐ Implementar PBC (Periodic Boundary Conditions)
    ☐ Imagen mínima correcta
  ☐ Histograma de distancias
  ☐ Normalización correcta
    ☐ g(r) = hist / (N * density * shell_volume)
  ☐ Error estadístico (Poisson)
  ☐ Return: (r_values, g_r, g_r_error)
  
☐ Function rdf_multiple_frames(trajectory, r_max, n_bins)
  ☐ Iterar sobre frames
  ☐ Promediar g(r)
  ☐ Desviación estándar
  ☐ Return: (r, g_mean, g_std)

☐ Optimización (si es necesario)
  ☐ Benchmarking para N=2000
  ☐ Si lento, usar numba o scipy.spatial

☐ Tests
  ☐ test_structural.py
  ☐ Validar normalización (∫g(r)4πr²dr ≈ N)
  ☐ Comparar con estructura conocida (FCC, BCC)
```

### 3.2 Coordinación Atómica
```
☐ Function analyze_coordination(frame, cutoff=1.85)
  ☐ Ya disponible en AtomicSystem (usar)
  ☐ Retornar estadísticas por tipo

☐ Function get_sp3_sp2_ratio(frame)
  ☐ sp³ = 4 vecinos
  ☐ sp² = 3 vecinos
  ☐ Defectos = resto
```

### 3.3 Angular Distribution Function (Opcional para V1.0)
```
☐ Function calculate_adf(positions, coordination, cutoff, theta_bins)
  ☐ Para cada trío de átomos enlazados
  ☐ Calcular ángulos
  ☐ Histograma de ángulos
  ☐ Return: (theta, g_theta)
```

---

## FASE 4: ANÁLISIS DINÁMICO (Sprint 2 - Día 3)

### 4.1 Evolución Temporal de Energía
**Archivo: src/amorphous_carbon_analyzer/analysis/dynamics.py**

```
☐ Function extract_energy_evolution(trajectory)
  ☐ time_array = trajectory.time_array
  ☐ pe_evolution = trajectory.total_pe_evolution
  ☐ ke_evolution = trajectory.total_ke_evolution
  ☐ pka_ke = trajectory.pka_ke_evolution
  ☐ Return: dict con arrays

☐ Function smooth_energy(energy_array, window=10)
  ☐ Moving average
  ☐ Savitzky-Golay (opcional)

☐ Function identify_relaxation_time(pka_ke, time_array, threshold=0.1)
  ☐ Encontrar cuándo KE_PKA < threshold × KE_inicial
  ☐ Return: tiempo en ps
  ☐ Log el resultado
```

### 4.2 Temperatura y Estrés
```
☐ Function extract_temperature_evolution(trajectory)
  ☐ Si Tactive está en dump, usar
  ☐ Si no, calcular de velocidades (KE = 3/2 k_B T)

☐ Function calculate_stress_tensor(frame)
  ☐ Usar c_stress si disponible
  ☐ Return: matrix 3x3 de estrés
```

---

## FASE 5: DEFECTOLOGÍA (Sprint 3 - Día 1)

### 5.1 Identificación de Defectos
**Archivo: src/amorphous_carbon_analyzer/analysis/defects.py**

```
☐ Function identify_vacancies(frame, coord_threshold=2.5)
  ☐ Encontrar átomos con coord < threshold
  ☐ Return: array de índices de vacancias

☐ Function identify_interstitials(initial_frame, final_frame, 
                                   displacement_threshold=0.5)
  ☐ Detectar átomos con movimiento anómalo
  ☐ Return: array de índices

☐ Function count_frenkel_pairs(vacancy_atoms, interstitial_atoms)
  ☐ Simple: defects_frenkel = min(n_vac, n_int)
  ☐ Sofisticado: emparejar por proximidad
```

### 5.2 Desplazamientos
```
☐ Function calculate_displacement_field(initial_frame, final_frame)
  ☐ displacement = ||pos_final - pos_inicial||
  ☐ Return: array(N,) de desplazamientos en Å

☐ Function find_damage_radius(displacement_array, 
                               box_bounds,
                               pka_position,
                               threshold=0.1)
  ☐ Encontrar radio máximo con atoms desplazados > threshold
  ☐ Medido desde posición del PKA
  ☐ Return: radio en Å
```

---

## FASE 6: VISUALIZACIÓN (Sprint 3 - Día 2-3)

### 6.1 Setup de Matplotlib
**Archivo: src/amorphous_carbon_analyzer/visualization/styles.py**

```
☐ Class PublicationStyle
  ☐ FONTS, SIZES, COLORS constantes
  ☐ setup_nature_style() - aplicar rcParams
  ☐ setup_science_style() - alternativa

☐ Validar estilos
  ☐ Test que figuras se ven correctas
  ☐ Verificar PDF es vectorial (no rasterizado)
```

### 6.2 Función Base para Gráficos
**Archivo: src/amorphous_carbon_analyzer/visualization/publication_plots.py**

```
☐ Function create_publication_figure(figsize, nrows, ncols)
  ☐ Return: (fig, axes) con constrained_layout
  ☐ Aplicar estilo automáticamente

☐ Function save_publication_figure(fig, filepath, dpi=300, format='pdf')
  ☐ Guardar PDF vectorial con bbox_inches='tight'
  ☐ Guardar PNG con dpi=300
  ☐ Logging del archivo guardado
```

### 6.3 Figura 1: Propiedades Estructurales
**plot_structural_properties()**

```
☐ Subplot (a): RDF
  ☐ plot_rdf(r, g_r, error, cutoff=1.85)
  ☐ Línea principal negra 2pt
  ☐ Error sombreado gris 0.2α
  ☐ Línea vertical cutoff rojo discontinua
  ☐ Etiquetas: "Distance r (Å)", "g(r)"

☐ Subplot (b): ADF (si disponible)
  ☐ Similar a RDF
  ☐ Eje X: ángulo (°)

☐ Subplot (c): Histograma Coordinación
  ☐ Barras sp³ (azul), sp² (rojo), defectos (negro)
  ☐ Eje Y: porcentaje

☐ Exportar como PDF 300 dpi
```

### 6.4 Figura 2: Evolución Temporal
**plot_temporal_evolution()**

```
☐ 4 subplots en grid 2x2
  ☐ (1,1): PE normalizada vs tiempo
  ☐ (1,2): KE_PKA vs tiempo
  ☐ (2,1): Temperatura vs tiempo
  ☐ (2,2): Número de defectos vs tiempo

☐ Características comunes:
  ☐ Eje X común: tiempo (ps)
  ☐ Sombreado gris: fase balística (0-5ps)
  ☐ Línea vertical: fin cascada
  ☐ Leyendas sin fondo

☐ Exportar como PDF 300 dpi
```

### 6.5 Figura 3: Mapa de Daño (opcional v1.0)
```
☐ Visualización 3D de defectos
  ☐ Estructura inicial: puntos grises pequeños
  ☐ Defectos finales: coloreados
  ☐ Puede ser 2D proyección si 3D es lento
```

### 6.6 Comparación Multi-Energía
**plot_multi_energy_comparison()**

```
☐ RDF superpuestos para 3 energías
  ☐ Colores distintos (negro, azul, rojo)
  ☐ Leyenda con energías

☐ Tabla resumen
  ☐ Energía | n_defects | max_displacement | sp3_%
  ☐ Guardar como imagen PNG o en figura

☐ Exportar como PDF
```

---

## FASE 7: EXPORTACIÓN E IO (Sprint 4 - Día 1)

### 7.1 Guardado de Datos
**Archivo: src/amorphous_carbon_analyzer/io/export.py**

```
☐ Function save_rdf_csv(r, g_r, g_r_error, filepath)
  ☐ Columnas: r, g(r), error
  ☐ Header comentado con parámetros

☐ Function save_energy_evolution(trajectory, filepath)
  ☐ Columnas: time(ps), PE, KE, KE_PKA
  ☐ Formato CSV

☐ Function save_coordinates_xyz(frame, filepath)
  ☐ Formato XYZ (para OVITO si quieren visualizar)

☐ Function save_results_hdf5(trajectory, analysis_results, filepath)
  ☐ Opción avanzada: almacenar en HDF5 (eficiente)
```

### 7.2 Generación de Reportes
**Archivo: src/amorphous_carbon_analyzer/io/report.py**

```
☐ Function generate_text_report(analysis_results, output_path)
  ☐ Resumen de análisis en texto
  ☐ Energía inicial/final
  ☐ Defectos detectados
  ☐ Parámetros usados
  
☐ Function generate_figure_captions(analysis_results)
  ☐ Generar captions de figuras para manuscrito
  ☐ Guardar en README_figures.txt
```

---

## FASE 8: PIPELINE Y BATCH (Sprint 4 - Día 2)

### 8.1 Clase AnalysisPipeline
**Archivo: src/amorphous_carbon_analyzer/main.py**

```
☐ Class AnalysisPipeline
  ☐ __init__(data_dir, output_dir, config)
  ☐ process_all_energies(energies=[20, 40, 60])
  ☐ _analyze_single_case(traj, energy)
  ☐ _generate_figures(traj, energy)
  ☐ _generate_comparison_figure()
  ☐ _generate_summary_table()

☐ Script principal: main.py
  ☐ Argparse para línea de comandos
  ☐ Opciones: --data, --output, --config, --energies
  ☐ Logging hacia consola y archivo
```

### 8.2 Tests Integrales
```
☐ test_pipeline.py
  ☐ Test con datos reales (subset)
  ☐ Verificar que se generan todas las figuras
  ☐ Verificar que CSV se escriben correctamente
```

---

## FASE 9: DOCUMENTACIÓN (Sprint 4 - Día 3)

### 9.1 Docstrings Completos
```
☐ Revisar todos los módulos
☐ Docstrings Google-style en cada función
☐ Incluir Args, Returns, Raises, Examples
☐ Type hints en todas las funciones públicas
```

### 9.2 README y Ejemplos
```
☐ README.md completo
  ☐ Instalación
  ☐ Quick Start
  ☐ Uso básico con ejemplo
  ☐ Configuración
  ☐ Output description

☐ notebook_example.ipynb
  ☐ Ejemplo paso a paso
  ☐ Carga datos
  ☐ Ejecuta análisis
  ☐ Genera figuras

☐ API_documentation.md (opcional)
  ☐ Referencia de clases y funciones
```

### 9.3 Guía de Mejores Prácticas
```
☐ CONTRIBUTING.md
☐ DEVELOPMENT.md con instrucciones para extender
```

---

## FASE 10: TESTING Y QA (Sprint 5)

### 10.1 Unit Tests
```
☐ tests/test_core.py
  ☐ TestAtomicSystem
  ☐ TestTrajectory

☐ tests/test_reader.py
  ☐ TestLAMMPSReader
  ☐ Casos: archivo válido, inválido, vacío

☐ tests/test_analysis.py
  ☐ TestRDF
  ☐ TestCoordination
  ☐ TestDefectDetection

☐ tests/test_visualization.py
  ☐ TestPublicationStyle
  ☐ TestFigureGeneration (verificar que no hay errores)

☐ Ejecutar: pytest -v --cov
```

### 10.2 Validación de Salidas
```
☐ Verificar figuras:
  ☐ PDF es vectorial (inspeccionar con editor)
  ☐ Resolución 300 dpi para PNG
  ☐ Colores correctos
  ☐ Fuentes correctas (Times New Roman)

☐ Verificar datos:
  ☐ CSV bien formados
  ☐ Valores razonables (sin NaN, Inf)
  ☐ Consistencia entre archivos
```

---

## FASE 11: OPTIMIZACIÓN (Sprint 5)

### 11.1 Performance
```
☐ Perfilar con cProfile
  ☐ Identificar bottlenecks
  ☐ Optimizar si es necesario

☐ Memory usage
  ☐ Verificar con memory_profiler
  ☐ Para trayectorias grandes, usar chunking

☐ Benchmarking
  ☐ Tiempo para trayectoria típica (N=2000, frames=60000)
  ☐ Target: < 5 minutos para análisis completo
```

### 11.2 Escalabilidad
```
☐ Preparar para sistemas más grandes
  ☐ Implementar procesamiento por chunks si necesario
  ☐ Opción de paralelización (multiprocessing)
```

---

## FASE 12: DESPLIEGUE (Sprint 5-6)

### 12.1 Entrega Final
```
☐ Limpieza de código
  ☐ Ejecutar linter (flake8, pylint)
  ☐ Remover código de debug
  ☐ Remover archivos temporales

☐ Versionamiento
  ☐ Crear tag v1.0 en git
  ☐ Escribir CHANGELOG

☐ Empaquetado
  ☐ Verificar setup.py
  ☐ Crear distribución sdist + wheel
  ☐ Probar instalación en ambiente limpio
```

### 12.2 Documentación Final
```
☐ Manual de usuario
  ☐ Installation guide
  ☐ Quick start
  ☐ Detailed usage with examples

☐ Manual técnico
  ☐ Architecture overview
  ☐ Module descriptions
  ☐ Extension guide

☐ Troubleshooting
  ☐ Problemas comunes
  ☐ Solutions
```

---

## CRITERIOS DE ÉXITO

### Funcionalidad ✓
- [x] Lee archivos LAMMPS dump correctamente
- [x] Calcula RDF con normalización correcta
- [x] Identifica defectos (vacancias, intersticiales)
- [x] Extrae evolución energética
- [x] Procesa múltiples energías PKA

### Visualización ✓
- [x] Genera figuras estilo publicación (PDF vectorial)
- [x] Calidad 300 dpi para impresión
- [x] Colores y fuentes profesionales
- [x] Leyendas claras sin fondo
- [x] Comparativas multi-energía

### Robustez ✓
- [x] Maneja variaciones de formato LAMMPS
- [x] Validación de datos
- [x] Manejo de excepciones
- [x] Logging detallado
- [x] Tests exhaustivos

### Performance ✓
- [x] Procesa trayectorias de ~60,000 frames en minutos
- [x] Uso eficiente de memoria
- [x] Operaciones vectorizadas (numpy)

### Documentación ✓
- [x] Docstrings completos
- [x] README claro
- [x] Ejemplos de uso
- [x] Guía de extensión

---

## TIMELINE SUGERIDO

| Fase | Descripción | Duración | Fin |
|------|-------------|----------|-----|
| 1-2 | Infraestructura + lectura de archivos | 3 días | Día 3 |
| 3-4 | Análisis estructural y dinámico | 2 días | Día 5 |
| 5 | Defectología | 1 día | Día 6 |
| 6 | Visualización (lo más tiempo) | 3 días | Día 9 |
| 7-8 | IO, Pipeline, Batch | 2 días | Día 11 |
| 9-10 | Documentación y Testing | 2 días | Día 13 |
| 11-12 | Optimización y Despliegue | 2-3 días | Día 16 |

**Total estimado: 2-2.5 semanas de trabajo full-time**

---

## COMANDOS ÚTILES PARA CLAUDE CODE

```bash
# Setup inicial
mkdir -p project_amorphous_carbon/{src,tests,data/{raw,processed},output/{figures,data,reports}}
cd project_amorphous_carbon
python -m venv venv
source venv/bin/activate  # o venv\Scripts\activate en Windows
pip install -r requirements.txt

# Desarrollo
pytest -v --cov=src tests/
flake8 src/
black src/  # Formatter automático

# Ejecución
python -m amorphous_carbon_analyzer.main --data ./data/raw --output ./output --energies 20 40 60

# Generación de figuras
python -c "from amorphous_carbon_analyzer import AnalysisPipeline; p=AnalysisPipeline('./data', './output'); p.process_all_energies()"
```

---

**Estado**: LISTO PARA IMPLEMENTACIÓN CON CLAUDE CODE  
**Fecha**: 2026-05-09  
**Versión**: 1.0
