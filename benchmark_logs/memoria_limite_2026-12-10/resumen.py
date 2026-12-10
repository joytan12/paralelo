#!/usr/bin/env python3
"""Genera README.md con las tablas CUDA vs cpu_multi a partir de resultados.csv."""
import csv, os

AQUI = os.path.dirname(os.path.abspath(__file__))
rows = list(csv.DictReader(open(os.path.join(AQUI, 'resultados.csv'))))
R = {(r['version'], r['modo'], int(r['nivel'])): r for r in rows}

def num(x, fmt):
    return fmt.format(float(x)).replace(',', 'X').replace('.', ',').replace('X', '.') if x else '—'

def mem(x):
    if not x:
        return '—'
    v = float(x)
    return num(v / 1024, '{:.2f}') + ' GB' if v >= 1024 else num(v, '{:.1f}') + ' MB'

def hojas(x):
    return f'{int(x):,}'.replace(',', '.') if x else '—'

def estado(r):
    if r is None:
        return 'no ejecutado'
    if r['estado'] == 'ok' and r['version'] == 'cuda':
        return hojas(r['hojas'])
    return {'falla': 'sin memoria (GPU)' if 'out of memory' in r['error'] else 'falla',
            'sin_memoria': 'sin memoria (RAM)', 'timeout': 'límite de tiempo'}.get(r['estado'], r['estado'])

def tabla(modo):
    niveles = sorted({k[2] for k in R if k[1] == modo})
    out = ['| Nivel | Hojas CUDA | Hojas cpu_multi | Iguales | CUDA refinamiento (s) | cpu_multi refinamiento (s) '
           '| Aceleración | CUDA pico calculado | CUDA VRAM driver | CUDA RAM proceso '
           '| cpu_multi pico calculado | cpu_multi RAM (VmHWM) |',
           '|---:|---:|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for L in niveles:
        c, p = R.get(('cuda', modo, L)), R.get(('cpu_multi', modo, L))
        ok = lambda r: r is not None and r['estado'] == 'ok'
        acel = (num(float(p['t_refinamiento_s']) / float(c['t_refinamiento_s']), '{:.0f}') + '×'
                if ok(c) and ok(p) and float(p['t_refinamiento_s']) > 0 else '—')
        igual = ('sí' if c['hojas'] == p['hojas'] else 'NO') if ok(c) and ok(p) else '—'
        cpu_txt = hojas(p['hojas']) if ok(p) else ('solo CUDA' if p is None and ok(c) else estado(p))
        out.append('| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |'.format(
            L,
            hojas(c['hojas']) if ok(c) else estado(c),
            cpu_txt, igual,
            num(c['t_refinamiento_s'], '{:.3f}') if ok(c) else '—',
            num(p['t_refinamiento_s'], '{:.3f}') if ok(p) else '—',
            acel,
            mem(c['pico_calculado_mb']) if ok(c) else '—',
            mem(c['pico_vram_driver_mb']) if ok(c) else '—',
            mem(c['rss_max_mb']) if ok(c) else '—',
            mem(p['pico_calculado_mb']) if ok(p) else '—',
            mem(p['vmhwm_mb']) if ok(p) else '—'))
    return '\n'.join(out)

texto = f'''# CUDA (base) vs cpu_multi hasta el límite de memoria — cortex.mdl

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

{tabla('adaptive')}

## Uniforme

{tabla('uniform')}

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
'''
open(os.path.join(AQUI, 'README.md'), 'w').write(texto)
print(texto)
