#!/usr/bin/env python3
"""Pico de memoria del mallado en MixedOcTree, experimental4 y la versión base.

  MixedOcTree   : RAM residente máxima del proceso (VmHWM) leída justo al
                  terminar el octree; luego se detiene, antes de la malla mixta.
  experimental4 : pico de VRAM de sus buffers propios.
  base          : "pico calculado del algoritmo" (VRAM, tamaño de sus buffers).
Las cifras de GPU no incluyen temporales de Thrust ni el contexto CUDA.

Uso: python3 memoria.py [modelo.mdl]    (requiere haber hecho `make all ref`
y compilado la versión base). Escribe resultados/memoria_<modelo>.csv.
"""
import os
import re
import subprocess
import sys
import tempfile

AQUI = os.path.dirname(os.path.abspath(__file__))
MDL = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(AQUI, '..', 'cortex.mdl'))
UNIDAD = {'B': 1 / 1048576, 'KB': 1 / 1024, 'MB': 1.0, 'GB': 1024.0}


def ram_mixed(flag, nivel, carpeta):
    proc = subprocess.Popen([os.path.join(AQUI, 'build/ref/mesher_roi'), '-d', MDL, flag, str(nivel),
                             '-u', 'mem'], cwd=carpeta, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)
    pico = None
    for linea in proc.stdout:
        if 'generateOctreeMesh in' in linea:
            with open(f'/proc/{proc.pid}/status') as f:
                pico = int(re.search(r'VmHWM:\s+(\d+) kB', f.read()).group(1)) / 1024
            proc.kill()
            break
    proc.wait()
    return pico      # None si no terminó (sin memoria)


def vram(cmd, patron, carpeta):
    salida = subprocess.run(cmd, cwd=carpeta, capture_output=True, text=True).stdout
    m = re.search(patron + r'\s*:\s*([\d.]+) (B|KB|MB|GB)', salida)
    return float(m.group(1)) * UNIDAD[m.group(2)] if m else None


def main():
    os.makedirs(os.path.join(AQUI, 'resultados'), exist_ok=True)
    nombre = os.path.splitext(os.path.basename(MDL))[0]
    csv = os.path.join(AQUI, 'resultados', f'memoria_{nombre}.csv')
    fmt = lambda x: '' if x is None else f'{x:.2f}'
    with tempfile.TemporaryDirectory() as tmp, open(csv, 'w') as out:
        os.mkdir(os.path.join(tmp, 'output'))
        out.write('modo,nivel,mixedoctree_ram_mb,experimental4_vram_mb,base_vram_mb\n')
        for modo, flag, niveles in (('adaptive', '-s', range(3, 9)), ('uniform', '-a', range(3, 8))):
            for n in niveles:
                a = ram_mixed(flag, n, tmp)
                b = vram([os.path.join(AQUI, 'octree_mixed'), str(n), MDL, f'--{modo}', '--quiet'],
                         'Pico de VRAM', tmp)
                c = vram([os.path.join(AQUI, '..', 'octree'), str(n), MDL, f'--{modo}', '--quiet'],
                         'Pico calculado del algoritmo', tmp)
                for f in os.listdir(os.path.join(tmp, 'output')):
                    os.remove(os.path.join(tmp, 'output', f))
                out.write(f'{modo},{n},{fmt(a)},{fmt(b)},{fmt(c)}\n')
                print(f'{modo:8s} {n}: MixedOcTree {fmt(a)} MB RAM | experimental4 {fmt(b)} MB VRAM '
                      f'| base {fmt(c)} MB VRAM', flush=True)
    print('Detalle:', csv)


if __name__ == '__main__':
    main()
