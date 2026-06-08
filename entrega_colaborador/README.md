# Análisis de carbono amorfo: bonds & angles + cambio de hibridación sp³

Un solo script, `analisis_bonds_angles_sp3.py`, calcula para cada corrida de
irradiación dos cosas:

1. **Bonds & angles**: distribución de longitudes de enlace y de ángulos de
   enlace (todos los tripletes vecino–átomo central–vecino dentro del cutoff),
   comparando el estado inicial (pre) con el final (post).
2. **Cambio de hibridación sp³**: fracción de átomos sp¹/sp²/sp³ antes y después
   de la irradiación y su variación (Δsp³ = sp³_post − sp³_pre).

## Instalación

```bash
pip install -r requirements.txt
```

Requiere Python ≥ 3.9 con numpy, scipy, pandas y matplotlib.

## Datos de entrada

`--data` apunta a una carpeta con **una subcarpeta por corrida**; cada subcarpeta
contiene los dumps de LAMMPS de esa corrida:

```
simulaciones_5kev/
├── 5kev_sp3_20_22_05/
│   ├── dump.ballistic.sp3_20_5kev.0       <- estado inicial (pre)
│   ├── dump.ballistic.sp3_20_5kev.500
│   ├── ...
│   └── dump.ballistic.sp3_20_5kev.15000   <- estado final (post)
├── 5kev_sp3_40_22_05/
└── 5kev_sp3_60_22_05/
```

El nombre del dump debe terminar en el número de paso (`.0`, `.500`, ...). Se usa
el primer dump completo como **pre** y el último dump completo como **post**
(los dumps truncados/incompletos se descartan automáticamente). Cada dump es un
dump `custom` de LAMMPS con cabecera estándar y columnas que incluyen
`id type x y z ...`; si está la columna `c_coord` se usa para la coordinación,
si no existe la coordinación se calcula con el cutoff.

Si `--data` apunta directamente a una carpeta con dumps (sin subcarpetas), se
analiza como una única corrida.

## Uso

Comando base:

```bash
python analisis_bonds_angles_sp3.py --data simulaciones_5kev --out resultados_5kev
```

Parámetros:

| parámetro  | por defecto  | descripción |
|------------|--------------|-------------|
| `--data`   | (obligatorio)| carpeta con las corridas |
| `--cutoff` | `2.064`      | cutoff de vecinos C–C en Å (primer mínimo de g(r)) |
| `--bins`   | `90`         | número de bins del histograma de ángulos |
| `--out`    | `resultados` | carpeta de salida para CSV y figuras |

## Salidas (en `--out`)

- `resumen.csv` — una fila por corrida: fracciones sp¹/sp²/sp³ pre y post, sus
  Δ, longitud de enlace media y ángulo medio pre/post, nº de átomos y los pasos
  usados como pre/post.
- `angulos_<corrida>.png` — histograma de ángulos de enlace pre vs post, con
  líneas de referencia sp (180°), sp² (120°) y sp³ (109.47°).
- `enlaces_<corrida>.png` — histograma de longitudes de enlace pre vs post, con
  referencias grafito (1.42 Å) y diamante (1.54 Å).
- `delta_sp3.png` — barras de Δsp³ por corrida.

## Convención de coordinación → hibridación

`c_coord = 2 → sp¹`, `3 → sp²`, `4 → sp³`; coordinaciones < 2 o > 4 se agrupan en
"otros".
