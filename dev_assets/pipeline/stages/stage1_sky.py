#!/usr/bin/env python3
"""
STAGE 1 - 'Gallows Hollow' / Layer 0: SKY  (night sky, skull moon, distant forest)  1700x768
Reference: stage1 (skull-moon sky layer). Re-implemented at target resolution:
  clouds   = fbm height field, domain-warped, lit from below (horizon glow) with the toon pipeline
  moon     = 3D sphere + skull relief (displacement) -> normals -> shaded, bloom + halo
  forest   = vector conifers/bare trees/bushes -> inflated height -> shaded with moon rim light
"""
import math
import os
import random
import sys

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stagelib import *  # noqa
from flora import pine_fn, twig

SKY_W, SKY_H = 1700, 768
MOON = (1010, 360, 68)  # cx, cy, r


def sky_gradient(W, H):
    yy = np.mgrid[0:H, 0:W][0].astype(F32) / H
    stops = [(0.00, (0.17, 0.010, 0.105)), (0.14, (0.22, 0.012, 0.125)), (0.28, (0.36, 0.025, 0.20)),
             (0.38, (0.42, 0.035, 0.30)), (0.46, (0.24, 0.04, 0.55)), (0.54, (0.08, 0.05, 0.72)),
             (0.62, (0.06, 0.10, 0.86)), (0.70, (0.12, 0.20, 0.90)), (0.76, (0.04, 0.05, 0.30)), (1.00, (0.01, 0.01, 0.05))]
    return ramp(yy, stops)


def clouds(W, H, sky):
    seed = 11
    n1 = fbm(H, W, cell=300, octaves=6, seed=seed, ax=2.8, ay=0.8)
    n2 = fbm(H, W, cell=120, octaves=4, seed=seed + 9, ax=3.0, ay=1.0)
    wx = fbm(H, W, cell=200, octaves=3, seed=seed + 3)
    wy = fbm(H, W, cell=150, octaves=3, seed=seed + 4)
    yy, xx = np.mgrid[0:H, 0:W].astype(F32)
    dens = ndi.map_coordinates(0.65 * n1 + 0.35 * n2, [yy + 55 * (wy - 0.5), xx + 150 * (wx - 0.5)], order=1, mode='nearest')
    # three cloud bands: high magenta wisps, main band, lower bright underlit banks
    env = (np.exp(-((yy - 345) / 46) ** 2) * 0.9 + np.exp(-((yy - 405) / 44) ** 2) * 1.0
           + np.exp(-((yy - 458) / 26) ** 2) * 0.85)
    env *= 0.55 + 0.9 * fbm(H, W, cell=380, octaves=3, seed=seed + 21, ax=2.5)
    env *= 1.0 - 0.95 * np.exp(-(((xx - MOON[0]) / 150) ** 2 + ((yy - MOON[1]) / 140) ** 2))
    raw = np.clip((dens - 0.28) / 0.42, 0, 1) * np.clip(env, 0, 1.3)
    c = smoothstep(0.05, 0.85, raw)
    det = fbm(H, W, cell=30, octaves=3, seed=seed + 33, ax=3.2)
    # shade clouds as a height field lit from below / from the horizon glow
    hf = ndi.gaussian_filter(c, 1.5) * 30.0 + 10.0 * (det - 0.5) * c
    n = compute_normals(hf, 1.0, 3.0, 0.6)
    L1 = np.array([0.15, 0.75, 0.55], F32)
    L1 /= np.linalg.norm(L1)
    dif = np.clip(n[..., 0] * L1[0] + n[..., 1] * L1[1] + n[..., 2] * L1[2], 0, 1)
    # underside brightness: density minus density sampled just below
    below = ndi.shift(c, (-9, 0), order=1, mode='nearest')
    under = np.clip((c - below) * 3.2, 0, 1)
    base = ramp(c, [(0.0, (0.28, 0.03, 0.46)), (0.5, (0.50, 0.06, 0.60)), (1.0, (0.62, 0.10, 0.66))])
    lit = mixc(base, (1.0, 0.70, 1.0), np.clip(smoothstep(0.45, 1.0, dif) * 0.8 + under * 0.9, 0, 1))
    deep = mixc(lit, (0.10, 0.02, 0.22), smoothstep(0.55, 0.0, dif) * 0.35 * c)
    alpha = smoothstep(0.03, 0.5, c) * 0.97
    return mixc(sky, deep, alpha), c


def moon_patch(sky):
    mx, my, r = MOON
    pad = 40
    S = 2 * r + 2 * pad
    yy, xx = np.mgrid[0:S, 0:S].astype(F32)
    u = (xx - S / 2) / r
    v = (yy - S / 2) / r
    rho = np.sqrt(u * u + v * v)
    # skull relief (vector work, 4x supersampled)
    ss = 4
    vb = VD(S, S, 0, 0, ss)
    vs = VD(S, S, 0, 0, ss)
    vt = VD(S, S, 0, 0, ss)
    cx = cy = S / 2

    def P(a, b):
        return (cx + a * r, cy + b * r)
    vb.ellipse(*P(0, -0.22), 0.58 * r, 0.54 * r)      # cranium
    vb.poly([P(-0.50, -0.10), P(0.50, -0.10), P(0.36, 0.34), P(-0.36, 0.34)])       # cheek / maxilla block
    vb.ellipse(*P(-0.40, 0.12), 0.18 * r, 0.20 * r)   # zygomatic arches
    vb.ellipse(*P(0.40, 0.12), 0.18 * r, 0.20 * r)
    vb.poly([P(-0.36, 0.40), P(0.36, 0.40), P(0.30, 0.66), P(0.14, 0.76), P(-0.14, 0.76), P(-0.30, 0.66)])  # mandible
    for sx in (-1, 1):                                  # eye sockets
        vs.ellipse(*P(sx * 0.26, -0.05), 0.20 * r, 0.17 * r, rot=sx * 0.5)
    vs.poly([P(0, 0.08), P(-0.075, 0.27), P(-0.03, 0.25), P(0, 0.3), P(0.03, 0.25), P(0.075, 0.27)])  # nasal cavity
    for k in range(-4, 5):                              # teeth, upper + lower row
        vt.poly([P(k * 0.058 - 0.026, 0.30), P(k * 0.058 + 0.026, 0.30), P(k * 0.058 + 0.024, 0.38), P(k * 0.058 - 0.024, 0.38)])
    for k in range(-3, 4):
        vt.poly([P(k * 0.058 - 0.026, 0.46), P(k * 0.058 + 0.026, 0.46), P(k * 0.058 + 0.022, 0.55), P(k * 0.058 - 0.022, 0.55)])
    bone, sock, teeth = vb.result(), vs.result(), vt.result()
    er = fbm(S, S, cell=11, octaves=3, seed=91)
    bone = np.clip(bone * (0.62 + 0.85 * er), 0, 1)
    sock = np.clip(sock * (0.75 + 0.55 * er), 0, 1)
    teeth = np.clip(teeth * (0.7 + 0.6 * er), 0, 1)
    # moon base: sphere with maria / craters
    sph = np.sqrt(np.clip(1 - rho ** 2, 0, 1))
    mott = fbm(S, S, cell=40, octaves=5, seed=77)
    mott2 = fbm(S, S, cell=14, octaves=3, seed=78)
    h = r * 0.9 * sph + 2.6 * ndi.gaussian_filter(bone, 2.5) - 7.0 * ndi.gaussian_filter(sock, 2.0) \
        + 2.4 * ndi.gaussian_filter(teeth, 0.8) + 5.0 * (mott - 0.5) + 2.0 * (mott2 - 0.5)
    nrm = compute_normals(h, 1.0, 3.0, 0.8)
    Lk = np.array([-0.35, -0.55, 0.78], F32)
    Lk /= np.linalg.norm(Lk)
    dif = np.clip(nrm[..., 0] * Lk[0] + nrm[..., 1] * Lk[1] + nrm[..., 2] * Lk[2], 0, 1)
    alb = ramp(np.clip(rho, 0, 1), [(0.0, (1.0, 0.80, 0.36)), (0.55, (1.0, 0.66, 0.20)), (0.85, (0.98, 0.46, 0.08)), (1.0, (0.90, 0.28, 0.04))])
    alb = alb * (0.86 + 0.40 * (mott - 0.5))[..., None]
    alb = mixc(alb, (1.0, 0.90, 0.55), np.clip(bone * 0.30 + teeth * 0.18, 0, 1))
    alb = mixc(alb, (0.62, 0.17, 0.02), np.clip(sock * 0.8, 0, 1))
    col = alb * (0.58 + 0.66 * dif)[..., None] + 0.10 * np.array([1.0, 0.5, 0.1], F32)
    # sockets read as glowing orange cavities
    disc = np.clip((1.0 - rho) * r / 1.3, 0, 1)
    return col, disc, (mx - S // 2, my - S // 2, S)


def build_forest(W, H):
    rnd = random.Random(3)
    L = Layer(W, H)
    base_y = 548
    yy, xx = np.mgrid[0:H, 0:W].astype(F32)
    # distant mountain ridge (valley around the moon)
    ridge = 528 - 34 * np.exp(-(((np.arange(W) - 1010) / 230.0) ** 2)) + 20 * (fbm(1, W, cell=120, octaves=4, seed=5)[0] - 0.5)
    ridge = ndi.gaussian_filter1d(ridge, 3)

    def ridge_fn(vd):
        pts = [(x, ridge[x]) for x in range(0, W, 4)]
        vd.poly([(0, H)] + pts + [(W, H)])
    L.stamp(*shape(0, 440, W, 260, ridge_fn), color=vgrad((0.14, 0.42, 0.40), (0.02, 0.08, 0.10), 480, 600),
            relief=22, rsize=161, brush=Brush(1.4, (14, 30), (2, 4), (0.15, 0.25), 0.2, 0.8, 9))
    # pine rows: far -> near (valley dips in the middle so the moon sits in a clearing)
    rows = [  # base_y, step, hmin,hmax, wid ratio, colour, valley depth
        (546, 30, 70, 120, 0.22, (0.03, 0.15, 0.16), 0.55),
        (556, 38, 90, 160, 0.24, (0.07, 0.22, 0.14), 0.50),
        (566, 56, 120, 205, 0.25, (0.11, 0.30, 0.15), 0.40),
    ]
    for (by, step, hmin, hmax, wr, colr, vd_) in rows:
        x = -20
        while x < W + 20:
            dist = abs(x - 900)
            m = 1 - vd_ * (1 - smoothstep(60, 760, dist))
            if dist < 330 and by > 560:
                x += step
                continue
            hh = rnd.uniform(hmin, hmax) * m
            wd = hh * wr
            c = tuple(np.clip(np.array(colr) * rnd.uniform(0.85, 1.2), 0, 1))
            mw_, mh_ = int(2 * wd + 12), int(hh * 1.1 + 12)
            y0_ = int(by - hh - 6)
            tiers_ = max(5, int(hh / 16))
            spacing = hh * 0.78 / (tiers_ - 1)
            saw = (((np.arange(mh_) + y0_ - (by - hh)) / spacing) % 1.0).astype(F32)
            hb = (spacing * 0.6 * saw)[:, None] * np.ones((1, mw_), F32)
            L.stamp(*shape(x - wd - 6, by - hh - 6, mw_, mh_, pine_fn(x, by, hh, wd, rnd)),
                    color=vgrad(tuple(np.array(c) * 1.3), tuple(np.array(c) * 0.5)), hbase=hb, relief=wd * 0.55, rsize=int(wd) | 1,
                    spec=0.22, brush=Brush(0.9, (5, 11), (1.5, 2.8), (1.1, 0.5), 0.28, 0.7, int(abs(x)) + 4))
            x += step * rnd.uniform(0.8, 1.2)
    # bare, thin dead trees (silhouettes from the reference at left and right)
    for tx in (300, 360, 1470, 1590):
        hh = rnd.uniform(110, 150)
        def tfn(vd, tx=tx, hh=hh):
            vd.spline_stroke([(tx, 585), (tx + rnd.uniform(-6, 6), 585 - hh * 0.5), (tx + rnd.uniform(-8, 8), 585 - hh)], 5, 2)
            for k in range(4):
                yb = 585 - hh * (0.45 + 0.14 * k)
                twig(vd, tx, yb, -math.pi / 2 + rnd.choice([-1, 1]) * rnd.uniform(0.5, 0.9), rnd.uniform(18, 34), 2.4, 1, rnd, tuft=False)
        L.stamp(*shape(tx - 60, 585 - int(hh) - 40, 120, int(hh) + 70, tfn), color=(0.05, 0.28, 0.26), relief=2.0, spec=0.2)
    # bush mass along the horizon
    def bush_fn(vd):
        x = -30
        while x < W + 30:
            vd.ellipse(x, 586 + rnd.uniform(-6, 8), rnd.uniform(34, 72), rnd.uniform(16, 36))
            x += rnd.uniform(22, 48)
        vd.poly([(0, 590), (W, 590), (W, H), (0, H)])
    L.stamp(*shape(0, 520, W, H - 520, bush_fn), color=vgrad((0.06, 0.20, 0.19), (0.008, 0.025, 0.035), 560, 625),
            relief=9, rsize=41, brush=Brush(1.6, (8, 20), (2, 4), (0.0, 0.5), 0.3, 1.0, 17))
    # bottom of the layer: deep forest-floor black (hidden by the foreground in-game)
    def floor_fn(vd):
        vd.poly([(0, 640), (W, 640), (W, H), (0, H)])
    L.stamp(*shape(0, 600, W, H - 600, floor_fn), color=(0.006, 0.007, 0.022))
    lights = [dict(dir=(0.50, -0.55, 0.65), col=(1.0, 0.98, 0.42), wrap=0.2, gain=1.1),
              dict(dir=(-0.65, -0.15, 0.6), col=(0.05, 0.28, 0.34), wrap=0.3, gain=0.9, spec=False)]
    col, nrm = L.shade(lights, amb_sky=(0.10, 0.17, 0.30), amb_ground=(0.03, 0.06, 0.10), ao=0.8, ao_sigma=6)
    return col, L, nrm


def build_sky(out_dir, dev_dir):
    W, H = SKY_W, SKY_H
    sky = sky_gradient(W, H)
    sky, cmask = clouds(W, H, sky)
    mx, my, r = MOON
    yy, xx = np.mgrid[0:H, 0:W].astype(F32)
    d = np.sqrt((xx - mx) ** 2 + (yy - my) ** 2)
    dd = np.clip(d - r, 0, None)
    halo = (np.exp(-dd / 16) * 0.55 + np.exp(-dd / 55) * 0.22 + np.exp(-dd / 170) * 0.06)
    sky = sky + halo[..., None] * np.array([1.0, 0.42, 0.06], F32) * (1.0 - 0.35 * cmask[..., None])
    # moon disc
    mcol, disc, (px, py, S) = moon_patch(sky)
    x0, y0 = max(px, 0), max(py, 0)
    x1, y1 = min(px + S, W), min(py + S, H)
    sub = sky[y0:y1, x0:x1]
    mc = mcol[y0 - py:y1 - py, x0 - px:x1 - px]
    dm = disc[y0 - py:y1 - py, x0 - px:x1 - px, None]
    sky[y0:y1, x0:x1] = sub * (1 - dm) + mc * dm
    # forest layer composited over the sky
    fcol, fl, nrm = build_forest(W, H)
    a = np.clip(fl.a, 0, 1)[..., None]
    img = sky * (1 - a) + fcol * a
    # bloom + post
    br = np.clip(img - 0.78, 0, None)
    img = img + glow_field(br, (6, 22, 60), (0.5, 0.4, 0.3)) * 0.55
    img = tonemap(grade(img, sat=1.08, contrast=1.06))
    img = vignette(img, 0.22)
    img = np.clip(grain(img, 0.010, 7, 0.015), 0, 1)
    save_rgb(os.path.join(out_dir, 'stage1_layer0_sky.png'), img)
    export_passes(fl, nrm, dev_dir, 'stage1_layer0_forest')
    return img


if __name__ == '__main__':
    out = sys.argv[1] if len(sys.argv) > 1 else '/tmp/out/assets'
    dev = sys.argv[2] if len(sys.argv) > 2 else '/tmp/out/dev'
    build_sky(out, dev)
    print('sky done')
