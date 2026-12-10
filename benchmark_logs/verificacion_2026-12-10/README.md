# Verificación y campaña de cuatro superficies (10 de diciembre de 2026)

Repite las pruebas con el código corregido (commit `6e702f1`: tolerancia relativa
en `cubesTouch` y CUDA con `--fmad=false`) más el control de memoria en las
versiones CPU (`checkedMalloc`).

## Equipo

WSL2 (Ubuntu) sobre Windows 11; RTX 4050 Laptop de 6 GB; 7,5 GiB de RAM y 2 GiB
de intercambio para WSL; 20 hilos; notebook enchufado.

## Protocolo

Profundidad 10; límite de 3600 s por corrida y 1800 s en OpenMP adaptativo.
Si el nivel 10 no se completa, se compara en el nivel 9.

## Archivos

| Archivo | Contenido |
|---|---|
| `<modelo>_<gpu\|cpu>_<modo>.log/.time/.exit` | salida, `/usr/bin/time -v` y código de salida de cada corrida |
| `master.log` | bitácora: orden, comparaciones y balance |
| `verificacion_cortex.log` | balance 2:1 e igualdad en cortex, con control sobre el código `a38c1f3` |
| `resumen.csv`, `niveles.csv` | tiempos y memoria por corrida y por nivel |
| `verificaciones.csv` | balance 2:1 y comparación hoja por hoja |
| `verificar_vtk.cpp` | verificador exacto (hojas convertidas a índices enteros) |
| `run_campana.sh`, `verificar_cortex.sh` | scripts de ejecución |
| `run_campana_inicial.sh` | primer intento, interrumpido por memoria |

## Reproducir

```bash
B=$HOME/verif; mkdir -p $B/run/output
cp -r Makefile src cpu_multi cpu_single vtk_refinement_analyzer $B/   # desde la raíz del repo
make -C $B && make -C $B/cpu_multi
g++ -O2 -o $B/verificar_vtk benchmark_logs/verificacion_2026-12-10/verificar_vtk.cpp
bash benchmark_logs/verificacion_2026-12-10/run_campana.sh
python3 benchmark_logs/verificacion_2026-12-10/parse_resultados.py $B/campana
```

El control de `verificar_cortex.sh` necesita además
`git archive a38c1f3 cpu_multi | tar -x -C $B/old` y compilarlo.
Las mallas VTK no se guardan; los scripts las regeneran.

## Resultados y límites

- Balance 2:1: 0 violaciones y 0 solapes en todas las salidas corregidas
  verificadas. El control con el código anterior da 7 violaciones.
- Igualdad CPU/GPU: 0 diferencias en todas las comparaciones.
- Memoria: `cortex_cpu_uniform` en nivel 10 termina con error informado.
- `cortex_gpu_*` provienen del intento inicial; el resto, de la campaña final.
- El control de memoria de `cpu_single` está compilado pero no se probó.
- `sein` uniforme se comparó en el nivel 9 (`run_sein_uniforme9.sh`; GPU en
  `sein_gpu_uniform_r2`, CPU en `sein_cpu_uniform`): mallas idénticas. La
  corrida de nivel 10 en GPU (`sein_gpu_uniform`) quedó sin `.time` ni `.exit`
  porque la campaña se detuvo por falta de memoria mientras escribía su salida;
  por eso `resumen.csv` la marca como error. En CPU no se intentó el nivel 10.
