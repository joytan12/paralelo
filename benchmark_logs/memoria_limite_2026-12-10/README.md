# CUDA (base) vs cpu_multi hasta el límite de memoria — cortex.mdl

Fecha: 2026-12-10. Equipo: RTX 4050 Laptop (6 GB VRAM), WSL2 con 7,5 GB de RAM y
2 GB de swap, 20 hilos OpenMP, notebook enchufado. Se ejecuta un proceso por nivel
subiendo desde el nivel 1 hasta que el programa falla. Ambas versiones parten del
mismo cubo raíz y generan **la misma malla, hoja por hoja**, gracias a dos correcciones
hechas antes de esta medición:

1. `cubesTouch` en `cpu_single` y `cpu_multi`: la tolerancia `1e-5` era menor que el
   redondeo de los centros en `float` y el balance 2:1 dejaba violaciones desde el nivel 7.
   Ahora es `0,25 × semilado menor`.
2. CUDA se compila con `--fmad=false`: con FMA la clasificación redondeaba distinto que
   en CPU y desde el nivel 9 había 17 hojas de diferencia.

Comprobado hoja por hoja con un comparador de VTK en uniforme 5, 7 y 9 y adaptativo
7 y 8; en adaptativo 9 coinciden los conteos (dentro y borde). La columna "Iguales"
compara el número de hojas de cada ejecución. Los logs de la primera corrida de CUDA,
compilada con FMA, quedan en `logs_cuda_con_fma/` como referencia; las tablas usan la
corrida sin FMA.

Columnas:
- **refinamiento**: "Tiempo total de refinamiento" que imprime cada programa (refinar,
  clasificar y podar todas las etapas; no incluye carga del modelo ni escritura VTK).
  Mediana de 3 ejecuciones cuando el proceso dura menos de 20 s; si no, una sola.
- **pico calculado**: pico del algoritmo según los tamaños de los buffers.
- **VRAM driver**: pico medido con `cudaMemGetInfo`, sin la línea base del contexto CUDA (~1 GB).
- **RAM proceso / VmHWM**: RSS máximo del proceso (`/usr/bin/time -v` en CUDA, VmHWM en cpu_multi).
  En CUDA incluye ~108 MB del runtime y la copia final de las hojas al host.

## Adaptativo (balance 2:1)

| Nivel | Hojas CUDA | Hojas cpu_multi | Iguales | CUDA refinamiento (s) | cpu_multi refinamiento (s) | Aceleración | CUDA pico calculado | CUDA VRAM driver | CUDA RAM proceso | cpu_multi pico calculado | cpu_multi RAM (VmHWM) |
|---:|---:|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 8 | sí | 0,005 | 0,000 | — | 0,1 MB | 4,0 MB | 108,2 MB | 0,1 MB | 3,9 MB |
| 2 | 55 | 55 | sí | 0,008 | 0,042 | 5× | 0,1 MB | 4,0 MB | 108,6 MB | 0,1 MB | 4,1 MB |
| 3 | 252 | 252 | sí | 0,011 | 0,077 | 7× | 0,1 MB | 4,0 MB | 108,8 MB | 0,1 MB | 4,1 MB |
| 4 | 1.173 | 1.173 | sí | 0,013 | 0,042 | 3× | 0,3 MB | 4,0 MB | 108,5 MB | 0,2 MB | 3,9 MB |
| 5 | 5.501 | 5.501 | sí | 0,018 | 0,115 | 6× | 0,8 MB | 4,0 MB | 108,7 MB | 0,5 MB | 4,1 MB |
| 6 | 24.917 | 24.917 | sí | 0,028 | 0,388 | 14× | 3,0 MB | 6,0 MB | 109,4 MB | 1,7 MB | 3,9 MB |
| 7 | 105.634 | 105.634 | sí | 0,060 | 4,488 | 75× | 12,3 MB | 20,0 MB | 112,8 MB | 6,6 MB | 9,4 MB |
| 8 | 435.534 | 435.534 | sí | 0,142 | 87,711 | 618× | 50,5 MB | 56,0 MB | 128,3 MB | 26,9 MB | 29,3 MB |
| 9 | 1.774.792 | 1.774.792 | sí | 0,549 | 1783,946 | 3249× | 204,2 MB | 212,0 MB | 189,6 MB | 108,8 MB | 111,3 MB |
| 10 | 7.161.941 | solo CUDA | — | 2,028 | — | — | 822,0 MB | 828,0 MB | 436,1 MB | — | — |
| 11 | 28.786.868 | solo CUDA | — | 7,760 | — | — | 3,22 GB | 3,23 GB | 1,39 GB | — | — |
| 12 | sin memoria (GPU) | no ejecutado | — | — | — | — | — | — | — | — | — |

## Uniforme

| Nivel | Hojas CUDA | Hojas cpu_multi | Iguales | CUDA refinamiento (s) | cpu_multi refinamiento (s) | Aceleración | CUDA pico calculado | CUDA VRAM driver | CUDA RAM proceso | cpu_multi pico calculado | cpu_multi RAM (VmHWM) |
|---:|---:|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 8 | sí | 0,009 | 0,061 | 7× | 0,1 MB | 4,0 MB | 108,5 MB | 0,1 MB | 4,1 MB |
| 2 | 55 | 55 | sí | 0,006 | 0,135 | 22× | 0,1 MB | 4,0 MB | 108,4 MB | 0,1 MB | 4,1 MB |
| 3 | 259 | 259 | sí | 0,009 | 0,203 | 23× | 0,1 MB | 4,0 MB | 108,3 MB | 0,1 MB | 4,1 MB |
| 4 | 1.572 | 1.572 | sí | 0,014 | 0,224 | 16× | 0,3 MB | 4,0 MB | 108,4 MB | 0,2 MB | 4,1 MB |
| 5 | 10.646 | 10.646 | sí | 0,017 | 0,420 | 25× | 1,3 MB | 4,0 MB | 108,8 MB | 0,7 MB | 3,9 MB |
| 6 | 78.019 | 78.019 | sí | 0,035 | 0,896 | 26× | 7,9 MB | 12,0 MB | 111,6 MB | 4,5 MB | 6,9 MB |
| 7 | 596.068 | 596.068 | sí | 0,129 | 5,797 | 45× | 57,2 MB | 64,0 MB | 135,4 MB | 32,8 MB | 36,0 MB |
| 8 | 4.653.818 | 4.653.818 | sí | 0,878 | 42,041 | 48× | 436,7 MB | 444,0 MB | 321,2 MB | 252,2 MB | 254,7 MB |
| 9 | 36.775.618 | 36.775.618 | sí | 6,401 | 312,597 | 49× | 3,33 GB | 3,34 GB | 1,75 GB | 1,93 GB | 1,93 GB |
| 10 | sin memoria (GPU) | sin memoria (RAM) | — | — | — | — | — | — | — | — | — |

## Límites alcanzados

- CUDA adaptativo: nivel 12 falla con `out of memory` en la GPU.
- CUDA uniforme: nivel 10 falla con `out of memory` en la GPU.
- cpu_multi uniforme: nivel 10 agota la RAM y el swap de WSL; el proceso se detuvo a mano.
- cpu_multi adaptativo: se ejecutó hasta el nivel 9, el último común con la comparación;
  los niveles 10 y 11 tardarían horas o días por el balance 2:1 secuencial y cuadrático,
  mientras su memoria seguiría siendo baja.

## Archivos

- `bench.py`: el benchmark (`python3 bench.py [timeout_s] [version:modo[:nivel_max] ...]`).
- `resultados.csv`: una fila por ejecución, con todos los campos medidos.
- `logs/`: salida completa de cada ejecución.
- `logs_cuda_con_fma/`: primera corrida de CUDA, antes de `--fmad=false` (no usada en las tablas).
- `salida.txt`: resumen impreso durante la corrida.
- `resumen.py`: genera este archivo a partir del CSV.
