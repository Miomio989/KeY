#!/usr/bin/env python3
"""
KeY - GUI / HUD art toolkit (v0.00.0.6)
=======================================
Same production chain as the stage pipeline (dev_assets/pipeline/stages/stagelib.py), applied to UI:

  1. 3D BASE      every element is stamped into a height field (bevels, domes, rivets, embossing)
  2. VECTOR WORK  supersampled vector shapes (chamfered plates, filigree strokes, arabesques)
  3. PAINTING     directional brush-stroke field modulating albedo AND height (Wacom-like impasto)
  4. SHADING      toon-ish wrap lighting + specular, cavity AO, emissive jewels -> glow
  5. POST         tone-map / grade / dark contour / unsharp, premultiplied downscale K -> 1

Everything is authored at K x the internal (640x360) resolution and reduced, so the final raster
assets are crisp "hi-res pixel art" once the engine upscales the framebuffer x2 with nearest neighbour.
"""
import math
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'pipeline', 'stages'))
from stagelib import (Layer, VD, Brush, ramp, tonemap, grade, glow_field, glow_over, to_u8,  # noqa: E402
                      vignette, smoothstep, mixc, fbm, F32, ndi)

K = 3
OUT = os.path.abspath(os.path.join(HERE, '..', '..', 'assets', 'game', 'ui'))

LIGHTS = [
    {'dir': (-0.45, -0.75, 0.55), 'col': (1.00, 0.93, 0.80), 'wrap': 0.30, 'gain': 1.05},
    {'dir': (0.70, 0.30, 0.45), 'col': (0.30, 0.38, 0.75), 'wrap': 0.55, 'gain': 0.55, 'spec': False},
    {'dir': (0.0, 0.9, 0.35), 'col': (0.55, 0.22, 0.12), 'wrap': 0.6, 'gain': 0.35, 'spec': False},
]

GOLD = [(0.00, (1.00, 0.95, 0.68)), (0.22, (0.96, 0.74, 0.27)), (0.48, (0.60, 0.34, 0.09)),
        (0.62, (0.42, 0.22, 0.07)), (0.82, (0.93, 0.70, 0.28)), (1.00, (0.68, 0.42, 0.14))]
SILVER = [(0.00, (0.95, 0.97, 1.00)), (0.25, (0.70, 0.78, 0.92)), (0.50, (0.32, 0.38, 0.52)),
          (0.64, (0.22, 0.26, 0.38)), (0.84, (0.72, 0.80, 0.95)), (1.00, (0.45, 0.52, 0.70))]
LACQUER_R = [(0.0, (0.62, 0.09, 0.11)), (0.5, (0.34, 0.04, 0.08)), (1.0, (0.16, 0.02, 0.06))]
LACQUER_B = [(0.0, (0.20, 0.26, 0.62)), (0.5, (0.10, 0.12, 0.38)), (1.0, (0.05, 0.05, 0.20))]
LACQUER_K = [(0.0, (0.30, 0.22, 0.30)), (0.5, (0.13, 0.09, 0.15)), (1.0, (0.06, 0.04, 0.08))]


def km(v):
    return int(round(v * K))


def odd(v):
    v = int(v)
    return v if v % 2 else v + 1


class Draw:
    """Vector canvas in INTERNAL pixel units (internally K x supersampled)."""

    def __init__(self, w, h, ss=2):
        self.vd = VD(int(w * K), int(h * K), 0, 0, ss)

    def _s(self, pts):
        return [(x * K, y * K) for x, y in pts]

    def poly(self, pts, v=255):
        self.vd.poly(self._s(pts), v)

    def line(self, pts, w=1.0, v=255):
        self.vd.line(self._s(pts), w * K, v)

    def circle(self, cx, cy, r, v=255):
        self.vd.circle(cx * K, cy * K, r * K, v)

    def ellipse(self, cx, cy, rx, ry, v=255, rot=0.0):
        self.vd.ellipse(cx * K, cy * K, rx * K, ry * K, v, rot)

    def stroke(self, pts, widths, v=255):
        if not np.isscalar(widths):
            widths = [x * K for x in widths]
        else:
            widths = widths * K
        self.vd.stroke(self._s(pts), widths, v)

    def spline(self, pts, w0, w1, v=255, n=10):
        self.vd.spline_stroke(self._s(pts), w0 * K, w1 * K, n, v)

    def result(self):
        return self.vd.result()


def chamfer(x0, y0, x1, y1, tl=0, tr=0, br=0, bl=0):
    """Plate outline with individually chamfered corners (gothic / lacquer-box silhouette)."""
    pts = [(x0 + tl, y0), (x1 - tr, y0)]
    if tr:
        pts.append((x1, y0 + tr))
    pts.append((x1, y1 - br))
    if br:
        pts.append((x1 - br, y1))
    pts.append((x0 + bl, y1))
    if bl:
        pts.append((x0, y1 - bl))
    pts.append((x0, y0 + tl))
    return pts


def rrect_pts(x0, y0, x1, y1, r, n=7):
    pts = []
    for cx, cy, a0 in ((x1 - r, y0 + r, -90), (x1 - r, y1 - r, 0), (x0 + r, y1 - r, 90), (x0 + r, y0 + r, 180)):
        for i in range(n + 1):
            a = math.radians(a0 + 90 * i / n)
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return pts


def metal(stops, ya, yb):
    """Colour callable: vertical polished-metal banding between absolute rows ya..yb (K-space)."""
    def f(mh, mw, x0, y0):
        t = np.clip((np.arange(mh, dtype=F32) + y0 - ya) / max(yb - ya, 1), 0, 1)
        col = ramp(t, stops)
        return np.repeat(col[:, None, :], mw, axis=1)
    return f


def paint(seed, amp=0.22, hamp=0.35, ang=0.0, cov=1.3, length=(6, 18), width=(0.8, 1.8)):
    return Brush(coverage=cov, length=(length[0] * K, length[1] * K), width=(width[0] * K, width[1] * K),
                 angle=(ang, 0.12), amp=amp, hamp=hamp, seed=seed)


def stamp_metal(L, mask, stops, ya, yb, relief=2.5, rsize=15, spec=0.9, seed=1, amp=0.2, hamp=0.3, ang=0.0, emi=None):
    L.stamp(mask, 0, 0, color=metal(stops, km(ya), km(yb)), relief=relief * K, rsize=odd(rsize * K),
            spec=spec, brush=paint(seed, amp, hamp, ang), emi=emi)


def stamp_flat(L, mask, color, relief=0.0, rsize=9, spec=0.2, brush=None, hbase=0.0, emi=None):
    L.stamp(mask, 0, 0, color=color, relief=relief * K, rsize=odd(rsize * K), spec=spec, brush=brush,
            hbase=hbase * K, emi=emi)


def jewel(L, cx, cy, r, color, emi_scale=0.8):
    d = Draw(L.w / K, L.h / K)
    d.circle(cx, cy, r)
    col = np.array(color, F32)
    L.stamp(d.result(), 0, 0, color=col * 0.85, relief=r * 1.25 * K, rsize=odd(r * 2.4 * K), spec=1.0,
            emi=col * emi_scale, hbase=0.5 * K)


def rivet(L, cx, cy, r=1.1, stops=GOLD):
    d = Draw(L.w / K, L.h / K)
    d.circle(cx, cy, r)
    stamp_metal(L, d.result(), stops, cy - r, cy + r, relief=r * 1.1, rsize=r * 2.2, spec=1.0, seed=int(cx * 7 + cy))


# ----------------------------------------------------------------------------------------------
# post
# ----------------------------------------------------------------------------------------------
def finish(L, glow=0.0, glow_sig=(1.2, 3.5, 9.0), nstr=1.0, ao=0.6, spec_power=30.0, contour=0.6,
           sat=1.12, contrast=1.08, amb_sky=(0.34, 0.31, 0.42), amb_ground=(0.16, 0.12, 0.16),
           contour_col=(0.035, 0.012, 0.02), ring=1.0):
    col, _ = L.shade(LIGHTS, amb_sky=amb_sky, amb_ground=amb_ground, nstrength=nstr, ao=ao,
                     ao_sigma=2.5 * K, spec_power=spec_power)
    col = tonemap(grade(col, sat=sat, contrast=contrast))
    a = np.clip(L.a, 0, 1)
    if glow > 0:
        g = glow_field(np.clip(L.emi, 0, 2), tuple(s * K for s in glow_sig), (0.45, 0.35, 0.2)) * glow
        col, a = glow_over(col, a, g)
        col = tonemap(col, 0.9)
    if contour > 0:  # inner contour: thin dark band just inside the silhouette (dynamic-weight outline)
        er = ndi.minimum_filter(a, size=int(1.6 * K) | 1)
        inner = np.clip(a - er, 0, 1)
        col = col * (1 - contour * inner[..., None]) + np.array(contour_col, F32) * contour * inner[..., None]
    if ring > 0:  # outer contour
        dil = ndi.maximum_filter(a, size=int(1.8 * K) | 1)
        ra = np.clip(dil - a, 0, 1) * ring
        na = np.clip(a + ra * (1 - a), 0, 1)
        col = (col * a[..., None] + np.array(contour_col, F32) * (na - a)[..., None]) / np.maximum(na[..., None], 1e-4)
        a = na
    return col, a


def downscale_rgba(col, a, k=K):
    arr = np.dstack([to_u8(col), np.clip(a * 255 + 0.5, 0, 255).astype(np.uint8)])
    im = Image.fromarray(arr, 'RGBA')
    size = (max(1, im.width // k), max(1, im.height // k))
    pm = im.convert('RGBa').resize(size, Image.LANCZOS).convert('RGBA')
    r, g, b, al = pm.split()
    rgb = Image.merge('RGB', (r, g, b)).filter(ImageFilter.UnsharpMask(radius=0.7, percent=35, threshold=2))
    r, g, b = rgb.split()
    return Image.merge('RGBA', (r, g, b, al))


def save_img(im, name):
    os.makedirs(OUT, exist_ok=True)
    im.save(os.path.join(OUT, name), optimize=True)
    return im


def save_layer(L, name, **kw):
    col, a = finish(L, **kw)
    return save_img(downscale_rgba(col, a), name)


def dev_passes(L, name, devdir):
    """Dev-only passes (README: all base data is kept in the repo)."""
    from stagelib import compute_normals, export_passes
    n = compute_normals(L.hgt, 1.0, 3.0)
    export_passes(L, n, devdir, name)


# ----------------------------------------------------------------------------------------------
# bitmap fonts
# ----------------------------------------------------------------------------------------------
def _disk(r):
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    return (x * x + y * y) <= r * r + 0.5


def over(layers):
    """Composite [(rgb, alpha), ...] bottom->top (straight alpha) -> (rgb, alpha)."""
    rgb, a = layers[0]
    rgb = rgb.copy()
    a = a.copy()
    for c, al in layers[1:]:
        na = al + a * (1 - al)
        rgb = (c * al[..., None] + rgb * (a * (1 - al))[..., None]) / np.maximum(na[..., None], 1e-5)
        a = na
    return rgb, a


def _cell_metal(stops, ch_h, pad, th):
    def f(mh, mw, x0, y0):
        ys = (np.arange(mh, dtype=F32) + y0) % ch_h
        t = np.clip((ys - pad) / max(th, 1), 0, 1)
        col = ramp(t, stops)
        return np.repeat(col[:, None, :], mw, axis=1)
    return f


def make_font(name, ttf, weight, px, charset, style, atlas_w=512):
    f = ImageFont.truetype(ttf, int(px * K))
    try:
        f.set_variation_by_axes([weight])
    except Exception:
        pass
    asc, desc = f.getmetrics()
    pad = int(style.get('pad', 2)) * K
    ch_h = int(math.ceil((asc + desc + 2 * pad) / K) * K)
    cells = []
    x = y = 0
    aw = atlas_w * K
    for ch in charset:
        adv = f.getlength(ch)
        cw = int(math.ceil((adv + 2 * pad + K) / K) * K)
        if x + cw > aw:
            x = 0
            y += ch_h
        cells.append((ch, x, y, cw, adv))
        x += cw
    ah = y + ch_h
    im = Image.new('L', (aw, ah), 0)
    d = ImageDraw.Draw(im)
    for ch, cx, cy, cw, adv in cells:
        d.text((cx + pad, cy + pad), ch, font=f, fill=255)
    mask = np.asarray(im, F32) / 255.0
    yy = np.arange(ah)[:, None] % ch_h
    tloc = np.clip((yy - pad) / max(asc + desc, 1), 0, 1)
    tloc = np.repeat(tloc, aw, axis=1).astype(F32)

    if style['kind'] == 'relief':
        L = Layer(aw, ah)
        ow = style.get('outline', 1.5)
        dil = ndi.binary_dilation(mask > 0.4, structure=_disk(km(ow))).astype(F32)
        dil = ndi.gaussian_filter(dil, 0.6)
        stamp_flat(L, dil, style['outline_col'], relief=0.9, rsize=7, spec=0.15)
        L.stamp(mask, 0, 0, color=_cell_metal(style['stops'], ch_h, pad, asc + desc),
                relief=style.get('relief', 2.0) * K, rsize=odd(style.get('rsize', 6) * K), spec=0.95,
                brush=paint(7, 0.16, 0.22, 0.0, 1.0, (3, 9), (0.6, 1.2)),
                emi=np.array(style.get('emi', (0, 0, 0)), F32))
        col, a = finish(L, glow=style.get('glow', 0.0), nstr=style.get('nstr', 1.0), ring=0.0, contour=0.0,
                        spec_power=24.0)
        sh = style.get('shadow', 1.2)
        if sh > 0:
            sd = np.roll(np.roll(dil, km(sh), axis=0), km(sh), axis=1)
            sd = ndi.gaussian_filter(sd, 0.8) * 0.55
            col, a = over([(np.zeros_like(col) + np.array((0.0, 0.0, 0.02), F32), sd), (col, a)])
    else:  # small UI text: vertical 2-tone gradient, dark outline, drop shadow
        top = np.array(style['top'], F32)
        bot = np.array(style['bottom'], F32)
        rgb = top[None, None, :] * (1 - tloc[..., None]) + bot[None, None, :] * tloc[..., None]
        ow = style.get('outline', 1.0)
        dil = ndi.binary_dilation(mask > 0.35, structure=_disk(km(ow))).astype(F32)
        dil = ndi.gaussian_filter(dil, 0.5)
        sd = np.roll(np.roll(dil, K, axis=0), K, axis=1) * 0.6
        oc = np.zeros_like(rgb) + np.array(style.get('outline_col', (0.04, 0.02, 0.05)), F32)
        col, a = over([(np.zeros_like(rgb), sd), (oc, dil), (rgb, np.clip(mask * 1.15, 0, 1))])
    save_img(downscale_rgba(col, a), f'font_{name}.png')
    meta = {'h': ch_h // K, 'pad': pad // K, 'asc': round(asc / K, 2), 'glyphs': {}}
    for ch, cx, cy, cw, adv in cells:
        meta['glyphs'][ch] = [cx // K, cy // K, cw // K, ch_h // K, round(adv / K, 2)]
    return meta
