# Casos controlados, desglose por sub-etapa y mejora `--heredar`

Complementa `../verificacion_2026-12-10/`. Mismo equipo (WSL2, RTX 4050
Laptop de 6 GB, 7,5 GiB de RAM, 20 hilos OpenMP).

## Cambios en el código

- Las tres versiones imprimen por etapa una línea `Desglose (s): balance=…
  generacion=… clasificacion=… poda=…` (CUDA y OpenMP; no con `--quiet`).
  `balance` incluye las marcas iniciales, el índice de claves (CUDA) y la
  propagación; `generacion`, el resto del refinamiento.
- Opción `--heredar` (mejora, desactivada por defecto): los hijos de una hoja
  INSIDE nacen INSIDE y la clasificación salta las hojas ya clasificadas. La
  malla no cambia: `igualdad.log` compara hoja por hoja ambas variantes en las
  cuatro superficies, ambos modos, nivel 7.

## Casos controlados (`casos_controlados.sh`, `casos_controlados.log`)

`generar_casos.py` crea un cubo girado (12 triángulos), una icosfera de 80
triángulos y una cáscara (cubo con un hueco de icosaedro, 12 + 20
triángulos). `verificar_vtk geometria` clasifica cada hoja con la geometría
exacta en doble precisión (planos de las caras y ejes separadores caja-poliedro,
un método distinto del de los programas) y comprueba con 2 millones de puntos
al azar que la poda no eliminó celdas que tocan el sólido. «Dudosas» son hojas
cuya decisión está a menos de 1e-6 × lado de la raíz de la frontera, donde
manda el redondeo en float de los programas. El control negativo altera una
salida (100 estados y 200 hojas) y el verificador debe rechazarla.

## Mediciones (`mediciones.sh`, `mediciones/`)

- `cortex`: CUDA adaptativo 11 y uniforme 9 (3 repeticiones); OpenMP
  adaptativo 8 y uniforme 9 (1 repetición); con y sin `--heredar`.
- `esfera_s1` a `esfera_s6` (80 a 81.920 triángulos, misma esfera): adaptativo
  7 y uniforme 6, ambas implementaciones, con y sin `--heredar`.
- `parse_desglose.py mediciones` genera `desglose.csv` (por etapa) y
  `resumen_desglose.csv` (mediana por configuración).

## Reproducir

```bash
B=$HOME/trabajo_comp; mkdir -p $B/run/output
cp -r Makefile src cpu_multi cpu_single $B/        # desde la raíz del repo
make -C $B && make -C $B/cpu_multi && make -C $B/cpu_single
V=benchmark_logs/validacion_desglose
g++ -O2 -fopenmp -std=c++17 -o $B/verificar_vtk $V/verificar_vtk.cpp
python3 $V/generar_casos.py $B/casos
bash $V/igualdad.sh
bash $V/casos_controlados.sh
for g in cortex_gpu cortex_cpu_adaptativo cortex_cpu_uniforme triangulos; do bash $V/mediciones.sh $g; done
python3 $V/parse_desglose.py $B/mediciones
```
