"""GIF 3D del refinamiento (experimental4 y versión base): ray casting
ortográfico sobre una grilla de vóxeles, con un color por nivel."""
import os, numpy as np
from PIL import Image, ImageDraw, ImageFont

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/'
img = root + 'img/'
out = root + 'output/'
LMAX = 7
W, H = 800, 640
Z = 86.5            # corte: se elimina todo lo que está sobre este plano
VIEW = 275.0        # ancho visible, en unidades del modelo (igual para ambas versiones)

VERSIONES = {
    'exp4': (out + 'capas/', 'cortex_', 'experimental4'),
    'base': (out + 'base/capas/', 'base_cortex_', 'Versión base'),
}

COLORS = {1: (128, 0, 128), 2: (49, 54, 149), 3: (33, 113, 181), 4: (26, 160, 140),
          5: (102, 189, 70), 6: (253, 190, 40), 7: (215, 48, 39)}

def read(path):
    data = open(path, 'rb').read()
    def after(tag, start=0):
        i = data.index(tag, start); j = data.index(b'\n', i)
        return data[i:j].split(), j + 1
    hdr, p = after(b'POINTS')
    n = int(hdr[1]) // 8
    pts = np.frombuffer(data, '>f4', n * 24, p).reshape(n, 8, 3)
    _, q = after(b'SCALARS level'); _, q = after(b'LOOKUP_TABLE', q - 1)
    return pts.min(1).astype(float), pts.max(1).astype(float), np.frombuffer(data, '>i4', n, q).astype(int)

# Centro de la vista: centro de la malla en x, y; mitad de lo que queda bajo el corte en z.
tok = open(root + '../cortex.mdl').read().split()
i = tok.index('ARRAY1<POINT3D>]'); nv = int(tok[i + 1])
V = np.array(tok[i + 2:i + 2 + 3 * nv], float).reshape(nv, 3)
CENTER = np.array([(V[:, 0].min() + V[:, 0].max()) / 2, (V[:, 1].min() + V[:, 1].max()) / 2,
                   (V[:, 2].min() + Z) / 2 + 8])

def font(size):
    try:
        return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', size)
    except OSError:
        return ImageFont.load_default()

class Escena:
    """Grilla de vóxeles al tamaño de la celda más fina, que cubre las hojas de nivel 1."""

    def __init__(self, levels):
        self.levels = levels
        lo, hi, _ = levels[0]
        self.h = (hi[0, 0] - lo[0, 0]) / 2 ** (LMAX - 1)
        self.origin = lo.min(0)
        self.dims = np.rint((hi.max(0) - self.origin) / self.h).astype(int)
        self.zcut = int(round((Z - self.origin[2]) / self.h))

    def voxels(self, k):
        lo, hi, lev = self.levels[k]
        i0 = np.rint((lo - self.origin) / self.h).astype(int)
        size = np.rint((hi[:, 0] - lo[:, 0]) / self.h).astype(int)
        ids = np.zeros(self.dims, np.int32)       # 0 = vacío; si no, hoja + 1
        for s in np.unique(size):
            sel = np.nonzero(size == s)[0]
            if s <= 4:
                off = np.stack(np.meshgrid(*[np.arange(s)] * 3, indexing='ij'), -1).reshape(-1, 3)
                for o in off:
                    j = i0[sel] + o
                    ids[j[:, 0], j[:, 1], j[:, 2]] = sel + 1
            else:
                for n in sel:
                    a = i0[n]
                    ids[a[0]:a[0] + s, a[1]:a[1] + s, a[2]:a[2] + s] = n + 1
        ids[:, :, self.zcut:] = 0
        return ids, np.concatenate([[0], lev])

    def render(self, ids, azim, elev=48.0):
        a, e = np.radians(azim), np.radians(elev)
        d = -np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
        right = np.cross(d, [0, 0, 1]); right /= np.linalg.norm(right)
        up = np.cross(right, d)
        center = (CENTER - self.origin) / self.h
        scale = VIEW / self.h / W                    # vóxeles por píxel
        u = (np.arange(W) - W / 2 + 0.5) * scale
        v = (H / 2 - np.arange(H) - 0.5) * scale
        o = center + u[None, :, None] * right + v[:, None, None] * up - d * 4000
        o = o.reshape(-1, 3)
        d = np.where(np.abs(d) < 1e-9, 1e-9, d)
        limit = np.array([self.dims[0], self.dims[1], self.zcut])
        t0 = (0 - o) / d; t1 = (limit - o) / d
        tn = np.minimum(t0, t1); tin = tn.max(1); tout = np.maximum(t0, t1).min(1)
        hit = np.zeros(len(o), np.int32); axis = np.zeros(len(o), np.int8)
        act = np.nonzero(tout > tin)[0]
        ax = tn[act].argmax(1).astype(np.int8)
        p = o[act] + d * (tin[act] + 1e-6)[:, None]
        cell = np.clip(np.floor(p).astype(int), 0, limit - 1)
        sg = np.sign(d).astype(int)
        tdelta = np.abs(1 / d)
        tmax = (cell + (sg > 0) - o[act]) / d
        while len(act):
            val = ids[cell[:, 0], cell[:, 1], cell[:, 2]]
            done = val != 0
            hit[act[done]] = val[done]; axis[act[done]] = ax[done]
            keep = ~done
            act, cell, tmax, ax = act[keep], cell[keep], tmax[keep], ax[keep]
            if not len(act):
                break
            ax = tmax.argmin(1).astype(np.int8)
            r = np.arange(len(act))
            cell[r, ax] += sg[ax]
            tmax[r, ax] += tdelta[ax]
            inside = (cell[r, ax] >= 0) & (cell[r, ax] < limit[ax])
            act, cell, tmax, ax = act[inside], cell[inside], tmax[inside], ax[inside]
        return hit.reshape(H, W), axis.reshape(H, W)

    def frame(self, vox, azim, title, count):
        ids, lev = vox
        hit, axis = self.render(ids, azim)
        level = lev[hit]
        lut = np.full((LMAX + 1, 3), 255, float)
        for k, c in COLORS.items():
            lut[k] = c
        shade = np.array([0.66, 0.82, 1.0])[axis]
        pic = lut[level] * np.where(hit > 0, shade, 1.0)[..., None]
        # aristas: cambia la hoja o la cara vista respecto del píxel vecino
        key = hit.astype(np.int64) * 4 + axis
        edge = np.zeros((H, W), bool)
        edge[:, 1:] |= key[:, 1:] != key[:, :-1]
        edge[1:, :] |= key[1:, :] != key[:-1, :]
        # en celdas de pocos píxeles las aristas se atenúan para no tapar el color
        weight = np.array([1, .8, .8, .8, .75, .6, .4, .15])[level]
        weight = np.where(hit > 0, weight, 0.8)
        pic = np.where(edge[..., None], pic * (1 - weight[..., None]), pic)
        im = Image.fromarray(pic.astype(np.uint8))
        draw = ImageDraw.Draw(im)
        draw.text((14, 10), title, fill=(0, 0, 0), font=font(20))
        draw.text((14, 38), f'{count:,} hojas (la mitad superior está cortada)',
                  fill=(60, 60, 60), font=font(14))
        for i, k in enumerate(range(1, LMAX + 1)):
            y = H - 24 * (LMAX - i) - 8
            draw.rectangle([14, y, 32, y + 18], fill=COLORS[k], outline=(0, 0, 0))
            draw.text((40, y + 1), f'nivel {k}', fill=(0, 0, 0), font=font(14))
        return im

finales = {}
for version, (capas, pref, nombre) in VERSIONES.items():
    escena = Escena([read(f'{capas}cortex_{L}.vtk') for L in range(1, LMAX + 1)])
    frames, durations = [], []
    for k in range(LMAX):
        vox = escena.voxels(k)
        n = len(escena.levels[k][2])
        frames.append(escena.frame(vox, -55, f'{nombre} - refinamiento hasta nivel {k + 1}', n))
        durations.append(1400)
        if k == LMAX - 1:
            finales[version] = frames[-1]
            frames[-1].save(img + pref + '3d_nivel7.png')
            for j in range(1, 36):
                frames.append(escena.frame(vox, -55 + 10 * j, f'{nombre} - nivel {LMAX} (girando)', n))
                durations.append(150)
    pal = [f.quantize(colors=128, dither=Image.Dither.NONE) for f in frames]
    pal[0].save(img + pref + '3d.gif', save_all=True, append_images=pal[1:],
                duration=durations, loop=0, optimize=True)
    print('figura 3D:', version, flush=True)

# Comparación lado a lado del nivel 7.
lado = Image.new('RGB', (2 * W, H), 'white')
lado.paste(finales['base'], (0, 0))
lado.paste(finales['exp4'], (W, 0))
lado.save(img + 'comparacion_3d_nivel7.png')
