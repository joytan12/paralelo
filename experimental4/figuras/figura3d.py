"""GIF 3D del refinamiento: ray casting ortografico sobre una grilla de voxeles."""
import os, numpy as np
from PIL import Image, ImageDraw, ImageFont

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/'
img = root + 'img/'
capas = root + 'output/capas/'
LMAX = 7
W, H = 800, 640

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

levels = [read(f'{capas}cortex_{L}.vtk') for L in range(1, LMAX + 1)]
origin = levels[0][0].min(0)                     # esquina de la grilla de raices (x, y)
step = (levels[0][1] - levels[0][0])[0, 0] * 2   # lado del cubo raiz
h = step / 2 ** LMAX
origin[2] = levels[0][0][:, 2].min()
dims = np.array([2, 2, 1]) * 2 ** LMAX
ZCUT = int(round((86.5 - origin[2]) / h))

def voxels(k):
    lo, hi, lev = levels[k]
    i0 = np.rint((lo - origin) / h).astype(int)
    size = np.rint((hi[:, 0] - lo[:, 0]) / h).astype(int)
    ids = np.zeros(dims, np.int32)               # 0 = vacio; si no, hoja + 1
    for s in np.unique(size):
        sel = np.nonzero(size == s)[0]
        off = np.stack(np.meshgrid(*[np.arange(s)] * 3, indexing='ij'), -1).reshape(-1, 3)
        for c in range(0, len(sel), 20000):
            part = sel[c:c + 20000]
            for o in off if s <= 4 else []:
                j = i0[part] + o
                ids[j[:, 0], j[:, 1], j[:, 2]] = part + 1
            if s > 4:
                for n in part:
                    a = i0[n]
                    ids[a[0]:a[0] + s, a[1]:a[1] + s, a[2]:a[2] + s] = n + 1
    ids[:, :, ZCUT:] = 0
    return ids, np.concatenate([[0], lev])

def render(ids, lev, azim, elev=48.0):
    a, e = np.radians(azim), np.radians(elev)
    d = -np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])  # hacia la escena
    right = np.cross(d, [0, 0, 1]); right /= np.linalg.norm(right)
    up = np.cross(right, d)
    center = np.array([dims[0] / 2, dims[1] / 2, ZCUT / 2 + 8])
    scale = 1.02 * dims[0] / W                    # voxeles por pixel
    u = (np.arange(W) - W / 2 + 0.5) * scale
    v = (H / 2 - np.arange(H) - 0.5) * scale
    o = center + u[None, :, None] * right + v[:, None, None] * up - d * 1000
    o = o.reshape(-1, 3)
    d = np.where(np.abs(d) < 1e-9, 1e-9, d)
    t0 = (0 - o) / d; t1 = (np.array([dims[0], dims[1], ZCUT]) - o) / d
    tn = np.minimum(t0, t1); tin = tn.max(1); tout = np.maximum(t0, t1).min(1)
    hit = np.zeros(len(o), np.int32); axis = np.zeros(len(o), np.int8); depth = np.zeros(len(o))
    act = np.nonzero(tout > tin)[0]
    ax = tn[act].argmax(1).astype(np.int8)
    p = o[act] + d * (tin[act] + 1e-6)[:, None]
    cell = np.clip(np.floor(p).astype(int), 0, [dims[0] - 1, dims[1] - 1, ZCUT - 1])
    sg = np.sign(d).astype(int)
    tdelta = np.abs(1 / d)
    tmax = (cell + (sg > 0) - o[act]) / d
    tcur = tin[act]
    limit = np.array([dims[0], dims[1], ZCUT])
    while len(act):
        val = ids[cell[:, 0], cell[:, 1], cell[:, 2]]
        done = val != 0
        hit[act[done]] = val[done]; axis[act[done]] = ax[done]; depth[act[done]] = tcur[done]
        keep = ~done
        act, cell, tmax, ax, tcur = act[keep], cell[keep], tmax[keep], ax[keep], tcur[keep]
        if not len(act):
            break
        ax = tmax.argmin(1).astype(np.int8)
        r = np.arange(len(act))
        tcur = tmax[r, ax].copy()
        cell[r, ax] += sg[ax]
        tmax[r, ax] += tdelta[ax]
        inside = (cell[r, ax] >= 0) & (cell[r, ax] < limit[ax])
        act, cell, tmax, ax, tcur = act[inside], cell[inside], tmax[inside], ax[inside], tcur[inside]
    return hit.reshape(H, W), axis.reshape(H, W), lev

COLORS = {1: (128, 0, 128), 2: (49, 54, 149), 3: (33, 113, 181), 4: (26, 160, 140),
          5: (102, 189, 70), 6: (253, 190, 40), 7: (215, 48, 39)}

def font(size):
    try:
        return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', size)
    except OSError:
        return ImageFont.load_default()

def frame(vox, azim, title, count, maxlevel):
    ids, lev = vox
    hit, axis, lev = render(ids, lev, azim)
    level = lev[hit]
    lut = np.full((LMAX + 1, 3), 255, float)
    for k, c in COLORS.items():
        lut[k] = c
    shade = np.array([0.66, 0.82, 1.0])[axis]
    img = lut[level] * np.where(hit > 0, shade, 1.0)[..., None]
    # aristas: cambia la hoja o la cara vista respecto del pixel vecino
    key = hit.astype(np.int64) * 4 + axis
    edge = np.zeros((H, W), bool)
    edge[:, 1:] |= key[:, 1:] != key[:, :-1]
    edge[1:, :] |= key[1:, :] != key[:-1, :]
    # en celdas de pocos pixeles las aristas se atenuan para no tapar el color
    weight = np.array([1, .8, .8, .8, .75, .6, .4, .15])[level]
    weight = np.where(hit > 0, weight, 0.8)
    img = np.where(edge[..., None], img * (1 - weight[..., None]), img)
    out = Image.fromarray(img.astype(np.uint8))
    draw = ImageDraw.Draw(out)
    draw.text((14, 10), title, fill=(0, 0, 0), font=font(20))
    draw.text((14, 38), f'{count:,} hojas (la mitad superior esta cortada)', fill=(60, 60, 60), font=font(14))
    for i, k in enumerate(range(1, maxlevel + 1)):
        y = H - 24 * (maxlevel - i) - 8
        draw.rectangle([14, y, 32, y + 18], fill=COLORS[k], outline=(0, 0, 0))
        draw.text((40, y + 1), f'nivel {k}', fill=(0, 0, 0), font=font(14))
    return out

frames, durations = [], []
for k in range(LMAX):
    vox = voxels(k)
    frames.append(frame(vox, -55, f'cortex.mdl - refinamiento hasta nivel {k + 1}', len(levels[k][2]), LMAX))
    durations.append(1400)
    print('nivel', k + 1, flush=True)
    if k == LMAX - 1:
        frames[-1].save(img + 'cortex_3d_nivel7.png')
        for j in range(1, 36):
            frames.append(frame(vox, -55 + 10 * j, f'cortex.mdl - nivel {LMAX} (girando)',
                                len(levels[k][2]), LMAX))
            durations.append(150)
            if j % 10 == 0:
                print('giro', j, flush=True)
pal = [f.quantize(colors=128, dither=Image.Dither.NONE) for f in frames]
pal[0].save(img + 'cortex_3d.gif', save_all=True, append_images=pal[1:],
            duration=durations, loop=0, optimize=True)
