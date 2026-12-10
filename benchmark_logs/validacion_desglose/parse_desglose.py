#!/usr/bin/env python3
"""Resume los registros de mediciones.sh en desglose.csv y resumen_desglose.csv.

desglose.csv: una fila por corrida y etapa (balance, generación, clasificación,
poda y total de la etapa). resumen_desglose.csv: mediana por configuración de
la suma de cada sub-etapa sobre todas las etapas.
Uso: python3 parse_desglose.py carpeta
"""
import csv, glob, os, re, statistics, sys

C = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
RN = re.compile(r'^(?P<modelo>.+)_(?P<impl>gpu|cpu)_(?P<modo>adaptive|uniform)_L(?P<nivel>\d+)_(?P<var>base|heredar)_r(?P<rep>\d+)$')
RE = re.compile(r'^--- Etapa (\d+) ---')
RD = re.compile(r'Desglose \(s\): balance=([\d.]+) generacion=([\d.-]+) clasificacion=([\d.]+) poda=([\d.]+)')
RT = re.compile(r'(?:V?RAM) etapa: pico ([\d.]+) MB \| tiempo ([\d.]+) s')
RP = re.compile(r'Poda: \d+ -> (\d+) hojas')
RTRI = re.compile(r'Tri.ngulos: (\d+)')
filas, corridas = [], {}
for ruta in sorted(glob.glob(os.path.join(C, '*.log'))):
    nombre = os.path.basename(ruta)[:-4]
    m = RN.match(nombre)
    if not m:
        continue
    k = m.groupdict()
    etapa, tri, hojas = None, None, None
    tot = {'balance': 0, 'generacion': 0, 'clasificacion': 0, 'poda': 0, 'etapas': 0}
    for l in open(ruta, encoding='utf-8', errors='replace'):
        if tri is None and RTRI.search(l): tri = int(RTRI.search(l).group(1))
        e = RE.match(l)
        if e: etapa = {'etapa': int(e.group(1))}; continue
        if etapa is None: continue
        if RP.search(l): hojas = int(RP.search(l).group(1)); etapa['hojas'] = hojas
        d = RD.search(l)
        if d:
            etapa.update(zip(['balance', 'generacion', 'clasificacion', 'poda'], map(float, d.groups())))
        t = RT.search(l)
        if t and 'balance' in etapa:
            etapa['tiempo_etapa'] = float(t.group(2))
            for x in ('balance', 'generacion', 'clasificacion', 'poda'): tot[x] += etapa[x]
            tot['etapas'] += etapa['tiempo_etapa']
            filas.append(dict(k, triangulos=tri, **etapa)); etapa = None
    corridas.setdefault((k['modelo'], k['impl'], k['modo'], k['nivel'], k['var']), []).append(dict(tot, hojas=hojas, triangulos=tri))
cols = ['modelo', 'impl', 'modo', 'nivel', 'var', 'rep', 'triangulos', 'etapa', 'hojas', 'balance', 'generacion', 'clasificacion', 'poda', 'tiempo_etapa']
with open(os.path.join(C, 'desglose.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, cols); w.writeheader(); w.writerows(filas)
with open(os.path.join(C, 'resumen_desglose.csv'), 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['modelo', 'impl', 'modo', 'nivel', 'variante', 'repeticiones', 'triangulos', 'hojas', 'balance_s', 'generacion_s', 'clasificacion_s', 'poda_s', 'total_s'])
    for (mo, im, md, nv, va), rs in sorted(corridas.items()):
        med = lambda x: statistics.median(r[x] for r in rs)
        w.writerow([mo, im, md, nv, va, len(rs), rs[0]['triangulos'], rs[0]['hojas']] + ['%.4f' % med(x) for x in ('balance', 'generacion', 'clasificacion', 'poda', 'etapas')])
print(open(os.path.join(C, 'resumen_desglose.csv')).read())
