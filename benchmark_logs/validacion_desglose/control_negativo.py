#!/usr/bin/env python3
"""Control negativo del verificador: altera una salida VTK de texto.

Cambia a BORDER el estado de 100 hojas INSIDE y elimina otras 200 hojas INSIDE.
El verificador debe informar 100 mal clasificadas y puntos sin cubrir.
Uso: control_negativo.py entrada.vtk salida.vtk
"""
import sys

lineas = open(sys.argv[1]).read().split('\n')
i = next(k for k, l in enumerate(lineas) if l.startswith('POINTS'))
npts = int(lineas[i].split()[1]); n = npts // 8
puntos = lineas[i + 1:i + 1 + npts]
j = next(k for k, l in enumerate(lineas) if l.startswith('SCALARS level'))
nivel = lineas[j + 2:j + 2 + n]
k = next(k for k, l in enumerate(lineas) if l.startswith('SCALARS state'))
estado = lineas[k + 2:k + 2 + n]
dentro = [c for c in range(n) if estado[c].strip() == '1']
cambiar, quitar = set(dentro[200:300]), set(dentro[:200])
for c in cambiar:
    estado[c] = '2'
quedan = [c for c in range(n) if c not in quitar]
m = len(quedan)
out = lineas[:4] + ['POINTS %d float' % (8 * m)]
for c in quedan:
    out += puntos[8 * c:8 * c + 8]
out.append('CELLS %d %d' % (m, 9 * m))
out += ['8 ' + ' '.join(str(8 * q + p) for p in range(8)) for q in range(m)]
out.append('CELL_TYPES %d' % m)
out += ['12'] * m
out += ['CELL_DATA %d' % m, 'SCALARS level int 1', 'LOOKUP_TABLE default']
out += [nivel[c] for c in quedan]
out += ['SCALARS state int 1', 'LOOKUP_TABLE default']
out += [estado[c] for c in quedan]
open(sys.argv[2], 'w').write('\n'.join(out) + '\n')
print('hojas %d -> %d; estados cambiados 100; hojas eliminadas 200' % (n, m))
