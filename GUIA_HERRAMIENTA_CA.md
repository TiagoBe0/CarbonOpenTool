# `ca` — Analizador de simulaciones de carbono amorfo

Herramienta de consola única para analizar **directorios enteros** de corridas y
guardar los resultados en **CSV** (listos para los scripts de graficado de calidad).
No hace falta saber Python: se usa como `git`, con subcomandos.

## Instalación (una sola vez)

```bash
pip install -e .
```

Esto deja disponible el comando `ca` en la terminal. (Sin instalar, también funciona
con `PYTHONPATH=src python -m ac_analyzer.cli ...`).

## Uso

```bash
ca <subcomando> <directorio> [opciones]
```

`<directorio>` puede ser:
- una carpeta con **muchas corridas** (cada subcarpeta = una corrida), p. ej. `muestras_ca/`
- **una sola corrida**, p. ej. `muestras_ca/10kev_sp3_60_22_05/`

El descubrimiento es **recursivo**: si una subcarpeta no tiene dumps directos, se
exploran sus subcarpetas (p. ej. `muestras_ca/20kevv_18_05/20kevv_sp3_20/`). Las
corridas anidadas reciben un nombre con el padre para no colisionar
(`20kevv_18_05__20kevv_sp3_20`); la energía y el % sp3 se leen del nombre de la
carpeta-corrida (la hoja). Las carpetas ilegibles se omiten sin abortar el lote.

Todos los resultados se guardan en `output/ca/` (cambiable con `--out`).

### Subcomandos

| Comando | Qué hace | Salida |
|---|---|---|
| `ca inventory <dir>` | Resumen de 1 fila por corrida (energía, sp3, nº dumps, pasos, nº átomos) | `inventario.csv` |
| `ca rdf <dir>` | g(r) función de distribución radial | `rdf/<corrida>.csv` |
| `ca coord <dir>` | Hibridación sp²/sp³ (% coordinación, módulo elástico relativo) | `coord/<corrida>.csv` + `coord_resumen.csv` |
| `ca frenkel <dir>` | Pares de Frenkel y átomos desplazados vs. estado inicial | `frenkel/<corrida>.csv` + `frenkel_resumen.csv` |

### Ejemplos

```bash
ca inventory muestras_ca/
ca rdf       muestras_ca/ --r-max 8 --n-bins 200
ca coord     muestras_ca/ --frame all --stride 5     # evolución en la trayectoria
ca frenkel   muestras_ca/10kev_sp3_60_22_05/ --threshold 1.0
```

### Opciones útiles

- `--out CARPETA` — dónde guardar los CSV (default `output/ca`).
- `rdf`: `--r-max`, `--n-bins`, `--frame {first,last}`.
- `coord`: `--frame {first,last,all}`, `--stride N` (1 de cada N dumps), `--cutoff`.
- `frenkel`: `--stride N`, `--threshold Å`.

Ayuda en cualquier momento: `ca --help` o `ca <subcomando> --help`.

## Notas

- El motor de análisis es el paquete `ac_analyzer` (`src/`); esta herramienta solo
  lo orquesta sobre directorios. No reemplaza a los scripts sueltos de `scripts/`.
- El graficado se hace aparte, con los scripts de graficado del proyecto, leyendo
  estos CSV.
