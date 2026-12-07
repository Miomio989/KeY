#!/usr/bin/env python3
"""
Keurimseun Yuporia (KeY) - Stage Art Pipeline Library
=====================================================
Shared toolkit used by the stage builders (stage1_gallows.py, stage2_shrine.py).

Pipeline (mirrors the production approach described in the README):
  1. BASE 3D GEOMETRY  - every object is stamped into a height field ("hgt") using a rounded
                         distance-field profile (cylinders for trunks, domes for rocks/skulls...).
                         The height field is the displacement map and drives the normal map.
  2. VECTOR WORK       - supersampled (3x) vector shapes (VD class) -> clean anti-aliased masks.
  3. DIGITAL PAINTING  - procedural oil/acrylic brushwork (stroke_field): every mask can receive
                         textured, directional, tone-varied brush strokes which modulate albedo
                         AND height (impasto), so strokes catch the light.
  4. SHADING           - smooth anime/toon ramp with wrap lighting, coloured shadows, hemispheric
                         ambient, cavity AO, specular highlights, emissive + glow passes.
  5. POSTPRODUCTION    - tone-map, grade, bloom, grain, dithered 8-bit quantisation.
Dev passes (albedo / height / normal / emissive / specular / alpha) can be exported per layer.
"""
import math
import os

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

F32 = np.float32
LUMA = np.array([0.299, 0.587, 0.114], F32)


# ----------------------------------------------------------------------------------------------
# small math helpers
# ----------------------------------------------------------------------------------------------
def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0 + 1e-9), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def mixc(a, b, t):
    a = np.asarray(a, F32)
    b = np.asarray(b, F32)
    t = np.asarray(t, F32)[..., None]
    return a * (1.0 - t) + b * t


def ramp(t, stops):
    pos = [s[0] for s in stops]
    out = np.empty(np.shape(t) + (3,), F32)
    for c in range(3):
        out[..., c] = np.interp(t, pos, [s[1][c] for s in stops])
    return out


def lum(rgb):
    return rgb @ LUMA


def value_noise(h, w, cx, cy, seed):
    r = np.random.default_rng(seed)
    gw = int(math.ceil(w / max(cx, 1.0))) + 2
    gh = int(math.ceil(h / max(cy, 1.0))) + 2
    g = r.random((gh, gw)).astype(F32)
    im = Image.fromarray(g).resize((w, h), Image.BICUBIC)
    return np.asarray(im, F32)


def fbm(h, w, cell=128, octaves=5, seed=0, gain=0.5, ax=1.0, ay=1.0):
    acc = np.zeros((h, w), F32)
    amp, tot = 1.0, 0.0
    for i in range(octaves):
        acc += amp * value_noise(h, w, cell * ax / 2 ** i, cell * ay / 2 ** i, seed + i * 101)
        tot += amp
        amp *= gain
    acc /= tot
    lo, hi = np.percentile(acc, 0.5), np.percentile(acc, 99.5)
    return np.clip((acc - lo) / (hi - lo + 1e-9), 0, 1)


def wave_noise(h, w, phase, nwaves=56, kmin=0.004, kmax=0.07, seed=0, harmonics=(-2, -1, 1, 2), vscale=1.0, falloff=0.75):
    """Perfectly looping cloud-like noise: sum of travelling plane waves with integer temporal harmonics."""
    r = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(F32)
    acc = np.zeros((h, w), F32)
    tot = 0.0
    for _ in range(nwaves):
        k = math.exp(r.uniform(math.log(kmin), math.log(kmax)))
        th = r.uniform(0, 2 * math.pi)
        ph = r.uniform(0, 2 * math.pi)
        m = int(r.choice(harmonics))
        amp = (k / kmin) ** -falloff
        acc += amp * np.sin(k * (xx * math.cos(th) + yy * vscale * math.sin(th)) + ph + 2 * math.pi * m * phase)
        tot += amp * amp
    acc /= math.sqrt(tot / 2.0)
    return 0.5 + 0.5 * np.tanh(acc * 1.1)


def catmull(pts, n=12):
    pts = np.asarray(pts, float)
    P = np.vstack([pts[0], pts, pts[-1]])
    out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        for t in np.linspace(0, 1, n, endpoint=False):
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t
                              + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    out.append(P[-2])
    return np.array(out)


def lerp_list(vals, n):
    xs = np.linspace(0, 1, len(vals))
    return list(np.interp(np.linspace(0, 1, n), xs, vals))


# ----------------------------------------------------------------------------------------------
# vector drawing (supersampled)
# ----------------------------------------------------------------------------------------------
class VD:
    """Supersampled vector canvas -> anti-aliased float mask. Coordinates are in layer space."""

    def __init__(self, w, h, ox=0, oy=0, ss=3):
        self.w, self.h, self.ox, self.oy, self.ss = int(w), int(h), int(ox), int(oy), ss
        self.im = Image.new('L', (self.w * ss, self.h * ss), 0)
        self.d = ImageDraw.Draw(self.im)

    def _p(self, pts):
        return [((x - self.ox) * self.ss, (y - self.oy) * self.ss) for x, y in pts]

    def poly(self, pts, v=255):
        if len(pts) >= 3:
            self.d.polygon(self._p(pts), fill=v)

    def line(self, pts, w=1.0, v=255):
        self.d.line(self._p(pts), fill=v, width=max(1, int(round(w * self.ss))), joint='curve')

    def ellipse(self, cx, cy, rx, ry, v=255, rot=0.0):
        if abs(rot) < 1e-6:
            self.d.ellipse(self._p([(cx - rx, cy - ry), (cx + rx, cy + ry)]), fill=v)
        else:
            c, s = math.cos(rot), math.sin(rot)
            pts = []
            for k in range(36):
                a = 2 * math.pi * k / 36
                ex, ey = rx * math.cos(a), ry * math.sin(a)
                pts.append((cx + ex * c - ey * s, cy + ex * s + ey * c))
            self.poly(pts, v)

    def circle(self, cx, cy, r, v=255):
        self.ellipse(cx, cy, r, r, v)

    def stroke(self, pts, widths, v=255):
        n = len(pts)
        if np.isscalar(widths):
            widths = [widths] * n
        for i in range(n - 1):
            (x0, y0), (x1, y1) = pts[i], pts[i + 1]
            w0, w1 = widths[i], widths[i + 1]
            dx, dy = x1 - x0, y1 - y0
            l = math.hypot(dx, dy) + 1e-6
            nx, ny = -dy / l, dx / l
            self.poly([(x0 + nx * w0 / 2, y0 + ny * w0 / 2), (x1 + nx * w1 / 2, y1 + ny * w1 / 2),
                       (x1 - nx * w1 / 2, y1 - ny * w1 / 2), (x0 - nx * w0 / 2, y0 - ny * w0 / 2)], v)
            self.circle(x1, y1, max(w1 / 2, 0.3), v)
        self.circle(pts[0][0], pts[0][1], max(widths[0] / 2, 0.3), v)

    def spline_stroke(self, pts, w0, w1, n=10, v=255):
        sp = catmull(pts, n)
        self.stroke([tuple(p) for p in sp], lerp_list([w0, w1], len(sp)), v)

    def result(self):
        im = self.im.resize((self.w, self.h), Image.LANCZOS) if self.ss > 1 else self.im
        return np.asarray(im, F32) / 255.0


def shape(x0, y0, w, h, fn, ss=3):
    """Run fn(vd) on a local vector canvas, return (mask, x0, y0) ready for Layer.stamp(*shape(...))."""
    vd = VD(w, h, x0, y0, ss)
    fn(vd)
    return vd.result(), int(x0), int(y0)


# ----------------------------------------------------------------------------------------------
# geometry helpers
# ----------------------------------------------------------------------------------------------
def round_profile(mask, size=31):
    """Rounded 'inflated' profile from a distance field (semicircle across local width). Pixels in px units."""
    m = mask > 0.5
    if not m.any():
        return np.zeros(mask.shape, F32)
    d = ndi.distance_transform_edt(m).astype(F32)
    R = ndi.maximum_filter(d, size=size)
    R = ndi.gaussian_filter(R, size / 4.0)
    R = np.maximum(R, 1.0)
    t = np.clip(d / R, 0, 1)
    return (R * np.sqrt(1 - (1 - t) ** 2)).astype(F32)


def compute_normals(hgt, strength=1.0, clampg=3.0, blur=0.7):
    hb = ndi.gaussian_filter(hgt, blur)
    gy, gx = np.gradient(hb)
    gx = np.clip(gx * strength, -clampg, clampg)
    gy = np.clip(gy * strength, -clampg, clampg)
    n = np.stack([-gx, -gy, np.ones_like(gx)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return n.astype(F32)


def _unit(v):
    v = np.asarray(v, F32)
    return v / np.linalg.norm(v)


def stroke_field(mask, coverage, length, width, angle, seed, ss=2):
    """Digital-painting pass: random directional brush strokes with per-stroke tone. Returns [-1,1] field."""
    mh, mw = mask.shape
    ys, xs = np.nonzero(mask > 0.5)
    if len(xs) == 0:
        return np.zeros((mh, mw), F32)
    r = np.random.default_rng(abs(int(seed)))
    area = len(xs)
    n = int(coverage * area / (0.5 * (length[0] + length[1]) * 0.5 * (width[0] + width[1]) + 1e-6))
    n = int(np.clip(n, 1, 90000))
    idx = r.integers(0, len(xs), n)
    cx = xs[idx] + r.random(n)
    cy = ys[idx] + r.random(n)
    L = r.uniform(length[0], length[1], n)
    Wd = r.uniform(width[0], width[1], n)
    if callable(angle):
        ang = angle(cx, cy)
    else:
        ang = np.full(n, angle[0], F32) + r.normal(0, angle[1], n)
    val = np.clip(r.normal(0, 0.55, n), -1, 1)
    im = Image.new('L', (mw * ss, mh * ss), 128)
    d = ImageDraw.Draw(im)
    ca, sa = np.cos(ang) * L / 2, np.sin(ang) * L / 2
    for i in range(n):
        v = int(128 + val[i] * 127)
        d.line([((cx[i] - ca[i]) * ss, (cy[i] - sa[i]) * ss), ((cx[i] + ca[i]) * ss, (cy[i] + sa[i]) * ss)],
               fill=v, width=max(1, int(Wd[i] * ss)))
    arr = np.asarray(im.resize((mw, mh), Image.BOX), F32)
    return ndi.gaussian_filter((arr - 128.0) / 127.0, 0.5)


def apply_brush(rgb, v, amp, hi=(1.08, 1.0, 0.86), lo=(0.86, 0.9, 1.1)):
    vp = np.clip(v, 0, 1)[..., None]
    vn = np.clip(-v, 0, 1)[..., None]
    tint = (1 + vp * (np.array(hi, F32) - 1)) * (1 + vn * (np.array(lo, F32) - 1))
    return rgb * (1 + amp * v[..., None]) * tint


def vgrad(top, bottom, y_from=None, y_to=None):
    """Colour callable: vertical gradient across the stamped mask bounding box (or an absolute y range)."""
    top, bottom = np.array(top, F32), np.array(bottom, F32)

    def f(mh, mw, x0, y0):
        ys = np.arange(mh, dtype=F32) + y0
        a = y_from if y_from is not None else y0
        b = y_to if y_to is not None else y0 + mh
        t = np.clip((ys - a) / max(b - a, 1), 0, 1)
        col = top[None, :] * (1 - t[:, None]) + bottom[None, :] * t[:, None]
        return np.repeat(col[:, None, :], mw, axis=1)
    return f


class Brush:
    def __init__(self, coverage=1.6, length=(10, 26), width=(2, 5), angle=(0.0, 0.4), amp=0.22, hamp=0.8,
                 seed=1, hi=(1.08, 1.0, 0.86), lo=(0.86, 0.9, 1.1)):
        self.coverage, self.length, self.width, self.angle = coverage, length, width, angle
        self.amp, self.hamp, self.seed, self.hi, self.lo = amp, hamp, seed, hi, lo


# ----------------------------------------------------------------------------------------------
# layer: multi-pass raster (albedo / alpha / height / specular / emissive)
# ----------------------------------------------------------------------------------------------
class Layer:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.rgb = np.zeros((h, w, 3), F32)
        self.a = np.zeros((h, w), F32)
        self.hgt = np.zeros((h, w), F32)
        self.spec = np.zeros((h, w), F32)
        self.emi = np.zeros((h, w, 3), F32)

    def _region(self, x0, y0, mw, mh):
        X0, Y0 = max(0, x0), max(0, y0)
        X1, Y1 = min(self.w, x0 + mw), min(self.h, y0 + mh)
        if X1 <= X0 or Y1 <= Y0:
            return None
        return (slice(Y0, Y1), slice(X0, X1)), (slice(Y0 - y0, Y1 - y0), slice(X0 - x0, X1 - x0))

    def stamp(self, mask, x0, y0, color=(0.5, 0.5, 0.5), hbase=0.0, relief=0.0, rsize=31, hadd=0.0,
              spec=0.0, emi=None, brush=None, alpha=1.0):
        mh, mw = mask.shape
        reg = self._region(x0, y0, mw, mh)
        if reg is None:
            return
        h_loc = np.zeros((mh, mw), F32) + hbase
        if relief > 0:
            h_loc = h_loc + relief * round_profile(mask, rsize)
        if callable(color):
            col = color(mh, mw, x0, y0).astype(F32)
        else:
            col = np.empty((mh, mw, 3), F32)
            col[:] = np.asarray(color, F32)
        if brush is not None:
            v = stroke_field(mask, brush.coverage, brush.length, brush.width, brush.angle, brush.seed)
            col = apply_brush(col, v, brush.amp, brush.hi, brush.lo)
            h_loc = h_loc + v * brush.hamp
        sl, ml = reg
        m = (mask[ml] * alpha).astype(F32)
        m3 = m[..., None]
        self.rgb[sl] = self.rgb[sl] * (1 - m3) + col[ml] * m3
        self.a[sl] = self.a[sl] + m * (1 - self.a[sl])
        self.hgt[sl] = self.hgt[sl] * (1 - m) + h_loc[ml] * m
        if hadd != 0:
            self.hgt[sl] += hadd * m
        self.spec[sl] = self.spec[sl] * (1 - m) + spec * m
        if callable(emi):
            e = emi(mh, mw, x0, y0)[ml]
        elif emi is None:
            e = np.zeros(3, F32)
        else:
            e = np.asarray(emi, F32)
        self.emi[sl] = self.emi[sl] * (1 - m3) + e * m3

    def carve(self, mask, x0, y0, depth, color=None, strength=1.0):
        """Additive height change (+/-) with optional albedo tint, used for sockets/cracks/engraving."""
        mh, mw = mask.shape
        reg = self._region(x0, y0, mw, mh)
        if reg is None:
            return
        sl, ml = reg
        m = (mask[ml] * strength).astype(F32)
        self.hgt[sl] += depth * m
        if color is not None:
            m3 = m[..., None]
            self.rgb[sl] = self.rgb[sl] * (1 - m3) + np.asarray(color, F32) * m3

    def erase(self, mask, x0, y0):
        mh, mw = mask.shape
        reg = self._region(x0, y0, mw, mh)
        if reg is None:
            return
        sl, ml = reg
        m = mask[ml]
        self.a[sl] *= (1 - m)
        self.hgt[sl] *= (1 - m)
        self.emi[sl] *= (1 - m)[..., None]

    # ---- shading ---------------------------------------------------------------------------
    def shade(self, lights, amb_sky=(0.3, 0.28, 0.45), amb_ground=(0.12, 0.1, 0.14), nstrength=1.0,
              ao=0.9, ao_sigma=7.0, spec_power=34.0, nclamp=3.0):
        n = compute_normals(self.hgt, nstrength, nclamp)
        up = np.clip(-n[..., 1] * 0.5 + 0.5, 0, 1)
        amb = mixc(amb_ground, amb_sky, up)
        lit = np.zeros_like(self.rgb)
        spec_col = np.zeros_like(self.rgb)
        for Lt in lights:
            d = _unit(Lt['dir'])
            ndl = n[..., 0] * d[0] + n[..., 1] * d[1] + n[..., 2] * d[2]
            wrap = Lt.get('wrap', 0.35)
            t = smoothstep(0.0, 1.0, np.clip((ndl + wrap) / (1 + wrap), 0, 1))
            t = t * Lt.get('gain', 1.0)
            if 'mask' in Lt:
                t = t * Lt['mask']
            lit += t[..., None] * np.asarray(Lt['col'], F32)
            if Lt.get('spec', True):
                hv = _unit(d + np.array([0, 0, 1.0], F32))
                ndh = np.clip(n[..., 0] * hv[0] + n[..., 1] * hv[1] + n[..., 2] * hv[2], 0, 1)
                sp = ndh ** spec_power
                if 'mask' in Lt:
                    sp = sp * Lt['mask']
                spec_col += sp[..., None] * np.asarray(Lt['col'], F32)
        cav = ndi.gaussian_filter(self.hgt, ao_sigma) - self.hgt
        aom = np.exp(-np.clip(cav, 0, None) * ao * 0.18)[..., None].astype(F32)
        col = self.rgb * (amb + lit) * aom + spec_col * self.spec[..., None] + self.emi
        return col, n


# ----------------------------------------------------------------------------------------------
# post-production
# ----------------------------------------------------------------------------------------------
def tonemap(c, knee=0.82):
    out = np.where(c > knee, knee + (1 - knee) * np.tanh((c - knee) / (1 - knee)), c)
    return np.clip(out, 0, 1).astype(F32)


def grade(rgb, sat=1.0, contrast=1.0, lift=(0, 0, 0), gain=(1, 1, 1), gamma=1.0):
    g = lum(rgb)[..., None]
    rgb = g + (rgb - g) * sat
    rgb = (rgb - 0.5) * contrast + 0.5
    rgb = rgb * np.array(gain, F32) + np.array(lift, F32)
    return np.clip(rgb, 0, None) ** (1.0 / gamma)


def glow_field(src, sigmas=(4, 14, 40), weights=(0.5, 0.35, 0.25)):
    acc = np.zeros_like(src)
    for s, w in zip(sigmas, weights):
        acc += ndi.gaussian_filter(src, (s, s, 0) if src.ndim == 3 else s) * w
    return acc


def glow_over(rgb, a, glow):
    """Additive glow on a straight-alpha layer (glow may spill into transparent pixels)."""
    pm = rgb * a[..., None] + glow
    na = np.clip(a + lum(glow), 0, 1)
    out = pm / np.maximum(na[..., None], 1e-4)
    return out, na


def vignette(rgb, strength=0.25, power=2.2):
    h, w = rgb.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(F32)
    d = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2) / 1.414
    return rgb * (1 - strength * d ** power)[..., None]


def grain(rgb, amount=0.012, seed=5, canvas=0.02):
    r = np.random.default_rng(seed)
    h, w = rgb.shape[:2]
    g = r.normal(0, amount, (h, w)).astype(F32)
    if canvas > 0:  # fine canvas-weave texture
        weave = (np.sin(np.arange(w) * 1.9)[None, :] * np.sin(np.arange(h) * 1.9)[:, None]).astype(F32)
        g = g + weave * canvas * 0.35
    return rgb * (1 + g[..., None] * 2.0) + g[..., None] * 0.2


# ----------------------------------------------------------------------------------------------
# output
# ----------------------------------------------------------------------------------------------
def to_u8(rgb, seed=3):
    r = np.random.default_rng(seed)
    noise = (r.random(rgb.shape) - 0.5) / 255.0
    return np.clip((np.clip(rgb, 0, 1) + noise) * 255.0 + 0.5, 0, 255).astype(np.uint8)


def save_rgb(path, rgb):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(to_u8(rgb), 'RGB').save(path, optimize=True)


def save_rgba(path, rgb, a):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    arr = np.dstack([to_u8(rgb), np.clip(a * 255 + 0.5, 0, 255).astype(np.uint8)])
    Image.fromarray(arr, 'RGBA').save(path, optimize=True)


def export_passes(layer, normals, outdir, name):
    """Dev-only resources: height (16-bit displacement), tangent normal map, flat albedo, emissive, specular."""
    os.makedirs(outdir, exist_ok=True)
    hg = layer.hgt - layer.hgt.min()
    hg = hg / max(hg.max(), 1e-6)
    Image.fromarray((hg * 65535).astype(np.uint16)).save(os.path.join(outdir, f'{name}_displacement.png'))
    nm = ((normals * 0.5 + 0.5) * 255).astype(np.uint8)
    Image.fromarray(nm, 'RGB').save(os.path.join(outdir, f'{name}_normal.png'), optimize=True)
    alb = np.dstack([to_u8(np.clip(layer.rgb, 0, 1)), (layer.a * 255).astype(np.uint8)])
    Image.fromarray(alb, 'RGBA').save(os.path.join(outdir, f'{name}_albedo.png'), optimize=True)
    Image.fromarray(to_u8(np.clip(layer.emi, 0, 1)), 'RGB').save(os.path.join(outdir, f'{name}_emissive.png'), optimize=True)
    Image.fromarray((np.clip(layer.spec, 0, 1) * 255).astype(np.uint8), 'L').save(os.path.join(outdir, f'{name}_specular.png'), optimize=True)
