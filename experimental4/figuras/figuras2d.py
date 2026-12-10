"""Figuras 2D (cortes) de experimental4 y de la versión base, con la misma
paleta por nivel que el GIF 3D, más figuras que comparan ambas versiones."""
import os
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.collections import PatchCollection, LineCollection
from matplotlib.patches import Rectangle, Patch
from matplotlib.lines import Line2D
from matplotlib import animation

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/'
out = root + 'output/'
img = root + 'img/'
COLORS = {1: (128, 0, 128), 2: (49, 54, 149), 3: (33, 113, 181), 4: (26, 160, 140),
          5: (102, 189, 70), 6: (253, 190, 40), 7: (215, 48, 39)}
RGB = {k: tuple(c / 255 for c in v) for k, v in COLORS.items()}
Z = 86.5

# versión -> (carpeta con los VTK, prefijo de las imágenes, nombre)
VERSIONES = {
    'exp4': (out, 'cortex_', 'experimental4 (grilla de MixedOcTree)'),
    'base': (out + 'base/', 'base_cortex_', 'Versión base (un cubo raíz)'),
}

def read(path):
    data = open(path, 'rb').read()
    def after(tag, start=0):
        i = data.index(tag, start); j = data.index(b'\n', i)
        return data[i:j].split(), j + 1
    hdr, p = after(b'POINTS')
    n = int(hdr[1]) // 8
    pts = np.frombuffer(data, '>f4', n * 24, p).reshape(n, 8, 3)
    _, q = after(b'SCALARS level'); _, q = after(b'LOOKUP_TABLE', q - 1)
    return pts.min(1), pts.max(1), np.frombuffer(data, '>i4', n, q)

tok = open(root + '../cortex.mdl').read().split()
i = tok.index('ARRAY1<POINT3D>]'); nv = int(tok[i + 1])
V = np.array(tok[i + 2:i + 2 + 3 * nv], float).reshape(nv, 3)
i = tok.index('ARRAY1<STRING>]'); nt = int(tok[i + 1])
T = np.array(tok[i + 2:i + 2 + 6 * nt], int).reshape(nt, 6)[:, :3]
SEGS = []
for t, dd in zip(T, V[:, 2][T] - Z):
    p = [V[t[a]] + (V[t[b]] - V[t[a]]) * (dd[a] / (dd[a] - dd[b]))
         for a, b in ((0, 1), (1, 2), (2, 0)) if (dd[a] < 0) != (dd[b] < 0)]
    if len(p) == 2:
        SEGS.append([p[0][:2], p[1][:2]])

# Mismo encuadre para ambas versiones: centrado en la malla.
cx, cy = (V[:, :2].min(0) + V[:, :2].max(0)) / 2
LIM = (cx - 138, cx + 138, cy - 138, cy + 138)
ZOOM = (95, 135, 132, 167)

def draw(ax, mesh, edge=0.25, model=1.0):
    lo, hi, lev = mesh
    m = (lo[:, 2] <= Z) & (Z < hi[:, 2])
    rects = [Rectangle((a[0], a[1]), b[0] - a[0], b[1] - a[1]) for a, b in zip(lo[m], hi[m])]
    ax.add_collection(PatchCollection(rects, facecolors=[RGB[int(l)] for l in lev[m]],
                                      edgecolors='black', linewidths=edge))
    lines = LineCollection(SEGS, colors='black', linewidths=model)
    lines.set_path_effects([pe.Stroke(linewidth=model + 1.6, foreground='white'), pe.Normal()])
    ax.add_collection(lines)
    ax.set_aspect('equal')
    ax.autoscale()
    return int(m.sum())

def legend(fig, used, y=0.0):
    h = [Patch(facecolor=RGB[k], edgecolor='black', label=f'nivel {k}') for k in used]
    h.append(Line2D([], [], color='black', label='modelo original'))
    fig.legend(handles=h, loc='lower center', ncol=len(h), frameon=False, bbox_to_anchor=(0.5, y))

def load(version):
    src = VERSIONES[version][0]
    capas = [read(f'{src}capas/cortex_{L}.vtk') for L in range(1, 8)]
    tres = [(read(src + f'cortex_{n}.vtk'), t) for n, t in
            (('adaptive_5', 'Adaptativo nivel 5'), ('adaptive_7', 'Adaptativo nivel 7'),
             ('uniform_6', 'Uniforme nivel 6'))]
    return capas, tres

def figuras(version, capas, tres):
    _, pref, nombre = VERSIONES[version]

    # 1) corte de las tres mallas
    fig, axes = plt.subplots(1, 3, figsize=(18, 6.6))
    for ax, (mesh, title) in zip(axes, tres):
        draw(ax, mesh, 0.25, 0.8)
        ax.set_title(f'{title}: {len(mesh[2]):,} hojas')
    fig.suptitle(f'{nombre} - cortex.mdl, corte en z = {Z} (color = nivel del octante)')
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    legend(fig, range(3, 8))
    fig.savefig(img + pref + 'corte.png', dpi=150)
    plt.close(fig)

    # 2) contra el modelo original, con acercamiento
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    for col, (mesh, title) in enumerate(tres):
        for row in (0, 1):
            ax = axes[row, col]
            draw(ax, mesh, 0.25 if row == 0 else 0.7, 1.0 if row == 0 else 2.2)
            if row == 0:
                ax.set_title(title)
                ax.add_patch(Rectangle((ZOOM[0], ZOOM[2]), ZOOM[1] - ZOOM[0], ZOOM[3] - ZOOM[2],
                                       fill=False, edgecolor='blue', linewidth=1.8))
            else:
                ax.set_xlim(ZOOM[:2]); ax.set_ylim(ZOOM[2:]); ax.set_title(title + ' (acercamiento)')
    fig.suptitle(f'{nombre} vs cortex.mdl, corte z = {Z} (color = nivel, negro = modelo original)')
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    legend(fig, range(3, 8))
    fig.savefig(img + pref + 'vs_modelo.png', dpi=130)
    plt.close(fig)

    # 3) los siete niveles lado a lado
    fig, axes = plt.subplots(2, 4, figsize=(20, 11))
    for k, ax in enumerate(axes.flat):
        if k == 7:
            ax.axis('off'); continue
        draw(ax, capas[k], 0.6 if k < 4 else 0.25, 1.0)
        ax.set_xlim(LIM[:2]); ax.set_ylim(LIM[2:])
        ax.set_title(f'nivel {k + 1}: {len(capas[k][2]):,} hojas')
    fig.suptitle(nombre, fontsize=16)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    legend(fig, range(1, 8))
    fig.savefig(img + pref + 'capas.png', dpi=100)
    plt.close(fig)

    # 4) GIF 2D del refinamiento
    fig, ax = plt.subplots(figsize=(9, 9.6))
    fig.subplots_adjust(bottom=0.1, top=0.92, left=0.08, right=0.97)
    legend(fig, range(1, 8), 0.01)
    def step(k):
        ax.clear()
        n = draw(ax, capas[k], 0.6 if k < 4 else 0.25, 1.0)
        ax.set_xlim(LIM[:2]); ax.set_ylim(LIM[2:])
        ax.set_title(f'{nombre}\nnivel {k + 1}: {len(capas[k][2]):,} hojas, {n:,} en este corte')
    frames = [k for k in range(7) for _ in range(3)] + [6] * 3
    animation.FuncAnimation(fig, step, frames=frames).save(
        img + pref + 'capas.gif', writer=animation.PillowWriter(fps=2), dpi=130)
    plt.close(fig)

def comparar(datos):
    filas = [('base', datos['base']), ('exp4', datos['exp4'])]

    # Los siete niveles: arriba la base, abajo experimental4.
    fig, axes = plt.subplots(2, 7, figsize=(30, 9.4))
    for row, (version, (capas, _)) in enumerate(filas):
        for k in range(7):
            ax = axes[row, k]
            draw(ax, capas[k], 0.5 if k < 4 else 0.2, 0.8)
            ax.set_xlim(LIM[:2]); ax.set_ylim(LIM[2:])
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f'nivel {k + 1}: {len(capas[k][2]):,} hojas')
        axes[row, 0].set_ylabel(VERSIONES[version][2], fontsize=14)
    fig.suptitle(f'cortex.mdl, corte z = {Z}: versión base (arriba) y experimental4 (abajo)',
                 fontsize=16)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    legend(fig, range(1, 8))
    fig.savefig(img + 'comparacion_capas.png', dpi=90)
    plt.close(fig)

    # Adaptativo nivel 7 contra el modelo, completo y con acercamiento.
    fig, axes = plt.subplots(2, 2, figsize=(14, 14))
    for row, (version, (_, tres)) in enumerate(filas):
        mesh = tres[1][0]
        draw(axes[row, 0], mesh, 0.25, 1.0)
        axes[row, 0].add_patch(Rectangle((ZOOM[0], ZOOM[2]), ZOOM[1] - ZOOM[0], ZOOM[3] - ZOOM[2],
                                         fill=False, edgecolor='blue', linewidth=1.8))
        axes[row, 0].set_title(f'{VERSIONES[version][2]}: {len(mesh[2]):,} hojas')
        draw(axes[row, 1], mesh, 0.7, 2.2)
        axes[row, 1].set_xlim(ZOOM[:2]); axes[row, 1].set_ylim(ZOOM[2:])
        axes[row, 1].set_title('acercamiento')
    fig.suptitle(f'Adaptativo nivel 7 contra cortex.mdl, corte z = {Z}', fontsize=15)
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    legend(fig, range(1, 8))
    fig.savefig(img + 'comparacion_vs_modelo.png', dpi=110)
    plt.close(fig)

datos = {}
for version in VERSIONES:
    datos[version] = load(version)
    figuras(version, *datos[version])
    print('figuras 2D:', version, flush=True)
comparar(datos)
print('figuras 2D: comparación', flush=True)
