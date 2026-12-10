#!/usr/bin/env python3
"""Benchmark CUDA (base) vs cpu_multi: sube de nivel, una ejecución por nivel,
hasta que el programa falla por memoria (o supera el tiempo límite).

Por cada ejecución registra el tiempo de refinamiento y el pico de memoria que
reporta el programa, más el tiempo total y el RSS máximo medidos con
/usr/bin/time. Las corridas de menos de 20 s se repiten 3 veces (mediana).

Uso: python3 bench.py [timeout_s] [version:modo[:nivel_max] ...]
     (por defecto 3600 s por ejecución y las cuatro series hasta nivel 20).
     Las filas se agregan a resultados.csv sin borrar las anteriores.
"""
import csv, os, re, shutil, statistics, subprocess, sys, tempfile, time

AQUI = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(AQUI, '..', '..'))
MDL = os.path.join(REPO, 'cortex.mdl')
TIMEOUT = int(sys.argv[1]) if len(sys.argv) > 1 else 3600
LOGS = os.path.join(AQUI, 'logs')
os.makedirs(LOGS, exist_ok=True)

BIN = {'cuda': os.path.join(REPO, 'octree'),
       'cpu_multi': os.path.join(REPO, 'cpu_multi', 'octree_cpu_mt')}

def mb(text):
    """'12.35 MB' -> 12.35 (en MB)."""
    v, u = text.split()
    return float(v) * {'B': 1 / 2**20, 'KB': 1 / 2**10, 'MB': 1, 'GB': 2**10}[u]

def grab(pat, out, conv=float):
    m = re.search(pat, out)
    return conv(m.group(1)) if m else None

def run(version, mode, level):
    tmp = tempfile.mkdtemp(prefix='bench_')
    os.makedirs(os.path.join(tmp, 'output'))
    cmd = ['/usr/bin/time', '-v', 'timeout', str(TIMEOUT), BIN[version], str(level), MDL,
           '--' + mode]
    t0 = time.time()
    p = subprocess.run(cmd, cwd=tmp, capture_output=True, text=True, errors='replace')
    wall = time.time() - t0
    shutil.rmtree(tmp, ignore_errors=True)   # el VTK no se conserva
    out = p.stdout + '\n' + p.stderr
    with open(os.path.join(LOGS, f'{version}_{mode}_{level}.log'), 'a') as f:
        f.write(f'### {" ".join(cmd)}\n{out}\nEXIT={p.returncode}\n\n')
    ok = p.returncode == 0 and 'Resultado final' in out
    r = {'version': version, 'modo': mode, 'nivel': level, 'exit': p.returncode,
         'estado': 'ok' if ok else ('timeout' if p.returncode == 124 else 'falla'),
         'hojas': grab(r'Resultado final: (\d+)', out, int),
         't_refinamiento_s': grab(r'Tiempo total de refinamiento\s*:\s*([\d.]+)', out),
         't_proceso_s': round(wall, 3),
         'pico_calculado_mb': grab(r'Pico calculado del algoritmo\s*:\s*([\d.]+ \w+)', out, mb),
         'pico_vram_driver_mb': grab(r'Pico medido por el driver\s*:\s*([\d.]+ \w+)', out, mb),
         'vmhwm_mb': grab(r'Pico real del proceso \(VmHWM\)\s*:\s*([\d.]+ \w+)', out, mb),
         'rss_max_mb': grab(r'Maximum resident set size \(kbytes\): (\d+)', out, lambda s: int(s) / 1024),
         'error': ''}
    if not ok:
        err = [l for l in out.splitlines() if re.search(r'(?i)error|memory|bad_alloc|signal|killed', l)]
        r['error'] = ' | '.join(err[:3])[:300]
    return r

def main():
    csv_path = os.path.join(AQUI, 'resultados.csv')
    filas, campos = [], None
    if os.path.exists(csv_path):
        with open(csv_path, newline='') as f:
            rd = csv.DictReader(f)
            campos, filas = rd.fieldnames, list(rd)
    # el orden deja al final la serie más lenta (cpu_multi adaptativo)
    series = [s.split(':') for s in sys.argv[2:]] or [
        ['cuda', 'adaptive'], ['cuda', 'uniform'], ['cpu_multi', 'uniform'], ['cpu_multi', 'adaptive']]
    for s in series:
        version, mode = s[0], s[1]
        for level in range(1, int(s[2]) + 1 if len(s) > 2 else 21):
            r = run(version, mode, level)
            if r['estado'] == 'ok' and r['t_proceso_s'] < 20:
                reps = [r] + [run(version, mode, level) for _ in range(2)]
                if all(x['estado'] == 'ok' for x in reps):
                    for k in ('t_refinamiento_s', 't_proceso_s'):
                        r[k] = statistics.median(x[k] for x in reps)
            r['repeticiones'] = 3 if r['estado'] == 'ok' and r['t_proceso_s'] < 20 else 1
            filas.append(r)
            campos = campos or list(r)
            with open(csv_path, 'w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=campos)
                w.writeheader(); w.writerows(filas)
            print(f"{version:9} {mode:8} L{level:2} {r['estado']:7} hojas={r['hojas']} "
                  f"t_ref={r['t_refinamiento_s']} t_proc={r['t_proceso_s']} "
                  f"pico={r['pico_calculado_mb']} vram={r['pico_vram_driver_mb']} "
                  f"vmhwm={r['vmhwm_mb']} rss={r['rss_max_mb']} {r['error']}", flush=True)
            if r['estado'] != 'ok':
                break

if __name__ == '__main__':
    main()
