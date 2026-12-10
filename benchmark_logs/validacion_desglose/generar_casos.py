#!/usr/bin/env python3
"""Genera las mallas de los casos controlados en formato .mdl.

  cubo.mdl          cubo girado (12 triángulos)
  icosfera1.mdl     icosaedro subdividido una vez (80 triángulos)
  cascara.mdl       cubo girado con un icosaedro hueco dentro (12 + 20 triángulos)
  esfera_s<k>.mdl   icosaedro subdividido k veces (20 * 4^k triángulos), para
                    medir el efecto del número de triángulos

Las figuras se giran con ángulos arbitrarios y se desplazan, para que ningún
rayo ni cara quede alineado con los ejes. La escala es similar a la de cortex.
Uso: python3 generar_casos.py carpeta_salida
"""
import math, os, sys


def rot(ax, ay, az):
    cx, sx, cy, sy, cz, sz = math.cos(ax), math.sin(ax), math.cos(ay), math.sin(ay), math.cos(az), math.sin(az)
    rx = [[1, 0, 0], [0, cx, -sx], [0, sx, cx]]
    ry = [[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]
    rz = [[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]
    mul = lambda a, b: [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
    return mul(rz, mul(ry, rx))


def transformar(verts, escala, r, t):
    return [[sum(r[i][k] * v[k] for k in range(3)) * escala + t[i] for i in range(3)] for v in verts]


def cubo():
    v = [[x, y, z] for z in (-1, 1) for y in (-1, 1) for x in (-1, 1)]
    caras = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    t = []
    for a, b, c, d in caras:
        t += [(a, b, c), (a, c, d)]
    return v, t


def icosaedro():
    p = (1 + 5 ** 0.5) / 2
    v = [[-1, p, 0], [1, p, 0], [-1, -p, 0], [1, -p, 0], [0, -1, p], [0, 1, p],
         [0, -1, -p], [0, 1, -p], [p, 0, -1], [p, 0, 1], [-p, 0, -1], [-p, 0, 1]]
    v = [[c / math.sqrt(1 + p * p) for c in x] for x in v]
    t = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4),
         (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8),
         (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    return v, t


def subdividir(v, t, veces):
    for _ in range(veces):
        medio, nuevas = {}, []

        def m(a, b):
            k = (min(a, b), max(a, b))
            if k not in medio:
                x = [(v[a][i] + v[b][i]) / 2 for i in range(3)]
                n = math.sqrt(sum(c * c for c in x))
                v.append([c / n for c in x])
                medio[k] = len(v) - 1
            return medio[k]
        for a, b, c in t:
            ab, bc, ca = m(a, b), m(b, c), m(c, a)
            nuevas += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        t = nuevas
    return v, t


def escribir(ruta, v, t):
    with open(ruta, 'w') as f:
        f.write('[Name, STRING]\n%s\n\n' % os.path.basename(ruta)[:-4])
        f.write('[Vertices, ARRAY1<POINT3D>]\n%d\n\n' % len(v))
        for x in v:
            f.write(' %+.8E %+.8E %+.8E\n' % tuple(x))
        f.write('\n[Triangles, ARRAY1<STRING>]\n%d\n\n' % len(t))
        for a, b, c in t:
            f.write('%d %d %d 0 0 0\n' % (a, b, c))
    print('%-16s %6d vértices %7d triángulos' % (os.path.basename(ruta), len(v), len(t)))


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else '.'
    os.makedirs(out, exist_ok=True)
    centro = [131.37, 118.91, 97.23]
    ra, rb = rot(0.31, 0.72, 1.13), rot(1.27, 0.43, 2.05)

    v, t = cubo()
    escribir(os.path.join(out, 'cubo.mdl'), transformar(v, 60.0, ra, centro), t)

    v, t = subdividir(*icosaedro(), 1)
    escribir(os.path.join(out, 'icosfera1.mdl'), transformar(v, 70.0, rb, centro), t)

    # Cáscara: los triángulos del cubo van primero (12) y los del icosaedro después.
    vc, tc = cubo()
    vi, ti = icosaedro()
    hueco = [centro[0] + 2.17, centro[1] - 3.41, centro[2] + 1.53]
    v = transformar(vc, 70.0, ra, centro) + transformar(vi, 35.0, rb, hueco)
    t = tc + [(a + 8, b + 8, c + 8) for a, b, c in ti]
    escribir(os.path.join(out, 'cascara.mdl'), v, t)

    for k in range(1, 7):
        v, t = subdividir(*icosaedro(), k)
        escribir(os.path.join(out, 'esfera_s%d.mdl' % k), transformar(v, 80.0, rb, centro), t)


if __name__ == '__main__':
    main()
