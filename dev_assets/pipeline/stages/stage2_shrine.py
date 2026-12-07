#!/usr/bin/env python3
"""
STAGE 2 - 'Vermilion Shrine' (stage-2 reference: parallax shrine stage with 2 layers + animated parts)
  Layer 1  1700x768 RGB   storm sky, cliff, braided shimenawa rope, shide streamers, glowing glyphs, fog
  Layer 2  2048x768 RGBA  vermilion/gold shrine, jade crystals, two four-armed guardian statues, lanterns,
                          cracked jade slabs, blood trail, skull
  Anim A   lightning x3   (4 frames each, RGBA overlays for layer 1)
  Anim B   shrine front   (8 frame seamless loop: billowing mist, doorway flicker, shide sway, embers)
"""
import json
import math
import os
import random
import sys

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stagelib import *  # noqa
from flora import grass_fn, skull_bone_fn, skull_holes_fn, bone_fn

L1W, L1H = 1700, 768
L2W, L2H = 2048, 768
X0, GY = 1024, 598
ANIM = dict(x=800, y=380, w=450, h=250)


def S(L, bbox, fn, ss=3, **kw):
    x0, y0, w, h = [int(v) for v in bbox]
    m, _, _ = shape(x0, y0, w, h, fn, ss)
    L.stamp(m, x0, y0, **kw)


def blob_poly(vd, rnd, cx, cy, rx, ry, n=26, jit=0.2):
    ph = rnd.uniform(0, 6.28)
    pts = []
    for k in range(n):
        t = 2 * math.pi * k / n
        j = 1 + jit * (math.sin(3 * t + ph) * 0.6 + math.sin(7 * t + ph * 2) * 0.4) + rnd.uniform(-0.04, 0.04)
        pts.append((cx + rx * j * math.cos(t), cy + ry * j * math.sin(t)))
    vd.poly(pts)


def ring(vd, cx, cy, r, w):
    vd.circle(cx, cy, r)
    vd.circle(cx, cy, r - w, 0)


def mirror(pts, x0=X0):
    return [(2 * x0 - x, y) for x, y in reversed(pts)]


GOLD = (0.92, 0.68, 0.20)
GOLD_D = (0.55, 0.36, 0.08)


# =============================================================================================
# LAYER 1 - storm cliff
# =============================================================================================
def bolt_pts(p0, p1, rnd, disp, depth):
    if depth == 0:
        return [p0, p1]
    mx = (p0[0] + p1[0]) / 2 + rnd.uniform(-disp, disp)
    my = (p0[1] + p1[1]) / 2 + rnd.uniform(-disp * 0.4, disp * 0.4)
    a = bolt_pts(p0, (mx, my), rnd, disp / 2, depth - 1)
    b = bolt_pts((mx, my), p1, rnd, disp / 2, depth - 1)
    return a + b[1:]


def glyph(vd, cx, cy, s, rnd):
    """Pseudo-siddham glowing seal glyph: calligraphic bar, stem curve, loop, crescent, dot."""
    vd.line([(cx - 0.55 * s, cy - 0.55 * s), (cx + 0.55 * s, cy - 0.58 * s)], w=0.13 * s)
    sp = catmull([(cx + rnd.uniform(-0.1, 0.1) * s, cy - 0.55 * s), (cx + rnd.uniform(-0.3, 0.3) * s, cy - 0.1 * s), (cx + rnd.uniform(-0.3, 0.3) * s, cy + 0.3 * s), (cx + rnd.uniform(-0.5, 0.5) * s, cy + 0.6 * s)], 8)
    vd.stroke([tuple(p) for p in sp], lerp_vals(0.15 * s, 0.05 * s, len(sp)))
    for _ in range(rnd.randint(1, 2)):
        ox, oy = cx + rnd.uniform(-0.3, 0.3) * s, cy + rnd.uniform(-0.2, 0.35) * s
        ring(vd, ox, oy, rnd.uniform(0.17, 0.3) * s, 0.09 * s)
    a = rnd.uniform(0, 3.14)
    arc = [(cx + math.cos(a + t) * 0.5 * s, cy + 0.45 * s + math.sin(a + t) * 0.28 * s) for t in np.linspace(0.3, 2.6, 9)]
    vd.stroke(arc, lerp_vals(0.04 * s, 0.1 * s, len(arc)))
    vd.circle(cx + rnd.uniform(-0.4, 0.4) * s, cy - 0.78 * s, 0.07 * s)


def lerp_vals(a, b, n):
    return list(np.linspace(a, b, n))


def build_layer1(out, dev):
    rnd = random.Random(21)
    W, H = L1W, L1H
    yy, xx = np.mgrid[0:H, 0:W].astype(F32)
    t = yy / H
    sky = ramp(t, [(0, (0.010, 0.014, 0.020)), (0.35, (0.034, 0.048, 0.056)), (0.62, (0.10, 0.13, 0.13)), (0.80, (0.05, 0.07, 0.07)), (1, (0.014, 0.022, 0.022))])
    n1 = fbm(H, W, cell=260, octaves=6, seed=41, ax=2.2)
    n2 = fbm(H, W, cell=70, octaves=4, seed=42, ax=2.5)
    wx, wy = fbm(H, W, cell=200, octaves=3, seed=43), fbm(H, W, cell=150, octaves=3, seed=44)
    dens = ndi.map_coordinates(0.7 * n1 + 0.3 * n2, [yy + 40 * (wy - 0.5), xx + 120 * (wx - 0.5)], order=1, mode='nearest')
    c = smoothstep(0.36, 0.85, dens) * (1 - 0.45 * smoothstep(0.55, 0.9, t))
    hf = ndi.gaussian_filter(c, 1.5) * 40 + 8 * (n2 - 0.5) * c
    nrm = compute_normals(hf, 1, 3, 0.7)
    Lk = np.array([-0.4, -0.6, 0.7], F32)
    Lk /= np.linalg.norm(Lk)
    dif = np.clip(nrm[..., 0] * Lk[0] + nrm[..., 1] * Lk[1] + nrm[..., 2] * Lk[2], 0, 1)
    sky = mixc(sky, mixc((0.014, 0.02, 0.03), (0.32, 0.38, 0.38), dif ** 1.3), c * 0.92)

    R = Layer(W, H)
    # cliff mass
    cp = [(-20, 650), (0, 430), (120, 388), (250, 306), (380, 198), (560, 128), (760, 98), (980, 90), (1180, 108), (1360, 172), (1470, 262), (1560, 362), (1700, 424), (1720, 650)]
    sp = catmull(cp, 7)
    pts = [(float(x + rnd.uniform(-3, 3)), float(y + rnd.uniform(-3, 3))) for x, y in sp]
    terr = 36 * fbm(H, W, cell=60, octaves=5, seed=45)
    S(R, (0, 0, W, 700), lambda vd: vd.poly(pts), color=vgrad((0.10, 0.11, 0.12), (0.04, 0.05, 0.05), 100, 640), hbase=terr[:700], relief=40, rsize=201, spec=0.1,
      brush=Brush(2.0, (14, 44), (3, 7), (1.35, 0.35), 0.30, 1.6, 71))
    # ground below the cliff
    S(R, (0, 600, W, 168), lambda vd: vd.poly([(0, 628), (W, 628), (W, H), (0, H)]), color=(0.04, 0.06, 0.06), hbase=terr[600:, :] * 0.5, spec=0.05,
      brush=Brush(1.5, (12, 30), (3, 6), (0.0, 0.2), 0.3, 0.8, 72))
    # braided shimenawa rope
    rope = [(260, 322), (540, 286), (850, 276), (1150, 280), (1440, 306)]
    rsp = catmull(rope, 30)
    rope_y = lambda x: float(np.interp(x, rsp[:, 0], rsp[:, 1]))
    S(R, (200, 220, 1300, 160), lambda vd: vd.spline_stroke(rope, 28, 26), color=vgrad((0.92, 0.76, 0.46), (0.52, 0.38, 0.20)), relief=13, rsize=31, spec=0.45,
      brush=Brush(3.0, (9, 15), (2.4, 3.4), (0.95, 0.12), 0.45, 1.8, 73))
    S(R, (200, 220, 1300, 160), lambda vd: [vd.line([(x - 4, rope_y(x) - 14), (x + 4, rope_y(x) + 14)], w=3) for x in range(280, 1440, 30)],
      color=(0.12, 0.09, 0.05), hadd=-1.2, alpha=0.7)
    # shide paper streamers
    def shide(vd):
        for x in range(320, 1420, 68):
            y = rope_y(x) + 12
            lpts, rpts = [], []
            for i in range(5):
                off = (7 if i % 2 else -7) + rnd.uniform(-1.5, 1.5)
                lpts.append((x + off - 7, y + i * 15))
                rpts.append((x + off + 7, y + i * 15))
            vd.poly(lpts + rpts[::-1])
    S(R, (250, 250, 1250, 160), shide, color=vgrad((0.92, 0.92, 0.96), (0.62, 0.66, 0.74)), relief=1.5, spec=0.15)
    # glowing glyph rows
    def glyphs(vd):
        for i, gx in enumerate(range(420, 1300, 92)):
            glyph(vd, gx + rnd.uniform(-6, 6), 214, 44 + rnd.uniform(-4, 6), rnd)
        for i, gx in enumerate(range(466, 1260, 106)):
            glyph(vd, gx + rnd.uniform(-6, 6), 372, 36 + rnd.uniform(-4, 4), rnd)
        glyph(vd, 850, 160, 70, rnd)
    S(R, (300, 100, 1200, 320), glyphs, color=(0.72, 0.96, 1.0), emi=(0.55, 0.9, 1.0), spec=0.0, hadd=0.6)
    # pale reeds both sides
    for (a, b) in [(0, 520), (1260, W)]:
        S(R, (a, 360, b - a, 280), grass_fn(a, b, lambda x: 590 - 28 * math.sin(x / 130), 40, 130, rnd, 5.0), color=vgrad((0.72, 0.84, 0.72), (0.18, 0.26, 0.2), 440, 600), relief=1.5, spec=0.4)

    lights = [dict(dir=(-0.5, -0.55, 0.65), col=(0.55, 0.70, 0.78), wrap=0.3, gain=1.0),
              dict(dir=(0.7, -0.2, 0.6), col=(0.35, 0.45, 0.95), wrap=0.2, gain=0.8, spec=False)]
    col, nrm2 = R.shade(lights, amb_sky=(0.07, 0.10, 0.11), amb_ground=(0.02, 0.03, 0.03), ao=1.0, ao_sigma=7, spec_power=26)
    a = np.clip(R.a, 0, 1)[..., None]
    img = sky * (1 - a) + col * a
    # fog bank (drifting layer baked statically)
    fn_ = fbm(H, W, cell=240, octaves=5, seed=47, ax=2.8, ay=0.6)
    prof = smoothstep(400, 560, yy) * (1 - smoothstep(600, 690, yy))
    fa = np.clip(prof * (0.45 + 0.75 * fn_), 0, 0.9)[..., None]
    fcol = mixc((0.30, 0.37, 0.36), (0.62, 0.70, 0.66), fn_)
    img = img * (1 - fa) + fcol * fa
    img = img + glow_field(np.clip(R.emi, 0, None), (5, 16, 48), (0.5, 0.4, 0.3)) * 0.8
    img = tonemap(grade(img, sat=1.05, contrast=1.1))
    img = vignette(img, 0.35)
    img = np.clip(grain(img, 0.010, 11, 0.015), 0, 1)
    save_rgb(os.path.join(out, 'stage2_layer1_stormcliff.png'), img)
    export_passes(R, nrm2, dev, 'stage2_layer1_stormcliff')
    return img


# =============================================================================================
# LAYER 2 - shrine
# =============================================================================================
def crystal(L, x, y, h, w, tilt, ground=None):
    c, s = math.cos(tilt), math.sin(tilt)
    T = lambda u, v: (x + u * c + v * s, y + u * s - v * c)
    bx, by, bw = int(x - (h + w)), int(y - (h + w)), int(2 * (h + w))
    lf = [T(-w / 2, 0), T(-w / 2, 0.72 * h), T(0, h), T(0, 0)]
    rf = [T(0, 0), T(0, h), T(w / 2, 0.72 * h), T(w / 2, 0)]
    ramp_x = np.arange(bw, dtype=F32)[None, :] * np.ones((bw, 1), F32)
    S(L, (bx, by, bw, bw), lambda vd: vd.poly(lf), color=vgrad((0.90, 1.0, 0.82), (0.40, 0.66, 0.50), y - h, y), hbase=0.8 * ramp_x, spec=0.9, emi=(0.012, 0.05, 0.03))
    S(L, (bx, by, bw, bw), lambda vd: vd.poly(rf), color=vgrad((0.34, 0.60, 0.50), (0.05, 0.14, 0.13), y - h, y), hbase=-0.8 * ramp_x + 0.8 * bw, spec=0.7)


def statue(L, cx, gy, m, rnd):
    X = lambda dx: cx + m * dx
    P = lambda dx, dy: (X(dx), gy - dy)
    bb = (cx - 280, gy - 740, 560, 780)

    # lotus pedestal
    def ped(vd):
        vd.ellipse(cx, gy - 14, 160, 30)
        vd.ellipse(cx, gy - 44, 132, 26)
        for k in range(26):
            a = 2 * math.pi * k / 26
            vd.circle(cx + 150 * math.cos(a), gy - 14 + 24 * math.sin(a), 12)
    S(L, bb, ped, color=vgrad((0.40, 0.25, 0.17), (0.14, 0.08, 0.07)), relief=18, rsize=61, spec=0.25, brush=Brush(1.6, (8, 20), (2, 4), (0.0, 0.4), 0.3, 1.0, int(cx)))
    S(L, bb, lambda vd: (vd.ellipse(cx, gy - 58, 128, 24), vd.ellipse(cx, gy - 62, 118, 20, 0)), color=GOLD, relief=3, spec=0.8, hbase=2)

    # flaming halo + weapons (behind the body)
    def halo(vd):
        hc = P(0, 430)
        r = 205
        circ = [(hc[0] + r * math.cos(a), hc[1] + r * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 100)]
        vd.stroke(circ, 10)
        for k in range(18):
            a = -math.pi * (0.04 + 0.92 * k / 17)
            bx_, by_ = hc[0] + r * math.cos(a), hc[1] + r * math.sin(a)
            d = (math.cos(a), math.sin(a))
            pp = (-d[1], d[0])
            Ln = rnd.uniform(36, 76)
            vd.poly([(bx_ - pp[0] * 8, by_ - pp[1] * 8), (bx_ + d[0] * Ln * .55 - pp[0] * 5, by_ + d[1] * Ln * .55 - pp[1] * 5),
                     (bx_ + d[0] * Ln + pp[0] * 15, by_ + d[1] * Ln + pp[1] * 15), (bx_ + d[0] * Ln * .5 + pp[0] * 10, by_ + d[1] * Ln * .5 + pp[1] * 10), (bx_ + pp[0] * 8, by_ + pp[1] * 8)])
    S(L, bb, halo, color=vgrad((1.0, 0.82, 0.34), (0.62, 0.38, 0.10)), relief=4, rsize=15, spec=0.9, emi=(0.05, 0.03, 0.0))

    def weapons(vd):
        vd.line([P(168, 40), P(168, 650)], w=8)
        vd.line([P(168, 640), P(168, 715)], w=6)
        for sx in (-1, 1):
            vd.stroke([P(168 + sx * 2, 640), P(168 + sx * 26, 660), P(168 + sx * 26, 712)], 5)
    S(L, bb, weapons, color=vgrad((0.9, 0.7, 0.3), (0.3, 0.2, 0.1)), relief=3, spec=0.9)
    S(L, bb, lambda vd: vd.stroke([P(-168, 250), P(-176, 420), P(-186, 560)], [9, 8, 4]), color=(0.78, 0.82, 0.88), relief=3, spec=1.0)

    # wooden body
    def body(vd):
        for sx in (-1, 1):
            vd.stroke([P(sx * 26, 300), P(sx * 34, 200), P(sx * 40, 80)], [60, 52, 44])
            vd.ellipse(*P(sx * 48, 62), 36, 17)
        vd.poly([P(-84, 458), P(84, 458), P(98, 420), P(62, 300), P(-62, 300), P(-98, 420)])
        vd.stroke([P(0, 455), P(0, 492)], 42)
        vd.ellipse(*P(-48, 510), 30, 35)
        vd.ellipse(*P(48, 510), 30, 35)
        vd.ellipse(*P(0, 522), 38, 43)
        for k in range(9):  # flame hair
            a = -math.pi / 2 + (k - 4) * 0.2
            bx_, by_ = P(0, 548)
            vd.poly([(bx_ - 12 + k * 3, by_ + 6), (bx_ + math.cos(a) * 30 + rnd.uniform(-5, 5), by_ + math.sin(a) * 50 - 12), (bx_ + 14 + k * 3 - 24, by_ + 8)])
        arms = [([P(88, 445), P(142, 500), P(120, 578)], [36, 30, 26]), ([P(-88, 445), P(-144, 492), P(-134, 572)], [36, 30, 26]),
                ([P(84, 432), P(62, 382), P(-4, 372)], [32, 27, 24]), ([P(-84, 432), P(-62, 378), P(12, 368)], [32, 27, 24]),
                ([P(94, 420), P(152, 392), P(166, 336)], [34, 28, 24]), ([P(-94, 420), P(-152, 380), P(-168, 322)], [34, 28, 24])]
        for pts, ws in arms:
            vd.stroke(pts, ws)
            vd.circle(pts[-1][0], pts[-1][1], ws[-1] * 0.85)
    S(L, bb, body, color=vgrad((0.56, 0.34, 0.21), (0.20, 0.11, 0.08), gy - 600, gy), relief=24, rsize=61, spec=0.3,
      brush=Brush(2.6, (14, 38), (2.2, 4.4), (math.pi / 2, 0.14), 0.36, 1.5, int(cx) + 3))
    # cloth
    S(L, bb, lambda vd: (vd.poly([P(-92, 312), P(92, 312), P(106, 172), P(72, 150), P(32, 172), P(-32, 150), P(-72, 172), P(-106, 172)]), vd.stroke([P(-62, 312), P(-102, 200), P(-86, 126)], 22)),
      color=vgrad((0.50, 0.15, 0.12), (0.17, 0.05, 0.06), gy - 320, gy - 120), relief=9, rsize=41, spec=0.12,
      brush=Brush(2.0, (12, 30), (2, 4), (math.pi / 2 + 0.1, 0.2), 0.35, 1.6, int(cx) + 9))
    # gold jewellery
    def gold(vd):
        for pts_end in (P(120, 578), P(-134, 572), P(166, 336), P(-168, 322)):
            ring(vd, pts_end[0], pts_end[1] + 24, 21, 8)
        vd.stroke([P(-62, 312), P(62, 312)], 14)
        for k in range(9):
            a = math.pi * (0.15 + 0.7 * k / 8)
            vd.circle(X(60 * math.cos(a + math.pi / 2 * 0)), gy - 440 + 36 * math.sin(a) - 18, 7)
        for sx in (-1, 1):
            ring(vd, *P(sx * 46, 70), 24, 8)
        vd.poly([P(-20, 552), P(-14, 580), P(0, 560), P(14, 580), P(20, 552)])
        vd.stroke([P(-96, 440), P(96, 440)], 8)
    S(L, bb, gold, color=vgrad((1.0, 0.85, 0.36), (0.70, 0.46, 0.12)), relief=4, rsize=15, spec=0.95)
    # faces
    def face(vd):
        for (fx, fy, s_) in [(0, 522, 1.0), (-48, 510, 0.8), (48, 510, 0.8)]:
            for sx in (-1, 1):
                vd.line([P(fx + sx * 6 * s_, fy + 12 * s_), P(fx + sx * 17 * s_, fy + 6 * s_)], w=3.8 * s_)   # eye slit
                vd.line([P(fx + sx * 5 * s_, fy + 21 * s_), P(fx + sx * 21 * s_, fy + 14 * s_)], w=4.6 * s_)  # brow
            vd.line([P(fx - 10 * s_, fy - 16 * s_), P(fx + 10 * s_, fy - 16 * s_)], w=3.5 * s_)           # mouth
    S(L, bb, face, color=(0.05, 0.025, 0.02), hadd=-3.0)


def build_layer2(out, dev):
    rnd = random.Random(33)
    L = Layer(L2W, L2H)
    yy, xx = np.mgrid[0:L2H, 0:L2W].astype(F32)

    # white shard spikes
    def spikes(vd):
        for _ in range(34):
            x = rnd.uniform(580, 1480)
            a = -math.pi / 2 + ((x - X0) / 700) * 0.9 + rnd.uniform(-0.3, 0.3)
            ln = rnd.uniform(130, 280)
            y = rnd.uniform(430, 580)
            vd.poly([(x - 6, y + 30), (x + math.cos(a) * ln, y + math.sin(a) * ln), (x + 6, y + 30)])
    S(L, (480, 200, 1100, 420), spikes, color=(0.80, 0.90, 0.92), relief=0.0, spec=0.0, emi=(0.10, 0.14, 0.14))

    # ---- crystals behind the shrine ----
    cr = []
    for _ in range(46):
        x = rnd.uniform(540, 1510)
        d = abs(x - X0)
        h = rnd.uniform(110, 230) + 90 * smoothstep(120, 500, d) * rnd.random()
        cr.append((h, x))
    cr.sort(reverse=True)
    for h, x in cr:
        tilt = (x - X0) / 1500 * 1.0 + rnd.uniform(-0.25, 0.25)
        crystal(L, x, rnd.uniform(578, 604), h, h * rnd.uniform(0.28, 0.42), tilt)
    # ---- shrine ----
    tile = lambda: vgrad((0.74, 0.86, 0.72), (0.26, 0.38, 0.33))
    def saw(y0, h, w, step=9, amp=3.2):
        s_ = (((np.arange(h) + y0) / step) % 1.0).astype(F32)
        return (amp * s_)[:, None] * np.ones((1, w), F32)
    upper_l = [(800, 380), (836, 334), (900, 290), (970, 256), (1024, 242)]
    up_poly = upper_l + mirror(upper_l)[:-0 or None] + [(1248, 380), (1024, 372)]
    S(L, (780, 230, 500, 170), lambda vd: vd.poly(up_poly), color=vgrad((0.78, 0.9, 0.76), (0.30, 0.42, 0.36), 242, 380), hbase=saw(230, 170, 500), relief=6, rsize=81, spec=0.25,
      brush=Brush(1.6, (16, 44), (1.6, 2.4), (0.0, 0.03), 0.28, 0.8, 5))
    S(L, (780, 230, 500, 170), lambda vd: (vd.stroke(upper_l + mirror(upper_l), 7)), color=vgrad((1.0, 0.85, 0.36), (0.66, 0.42, 0.10)), relief=3, spec=0.9, hbase=2.0)
    # wall
    S(L, (820, 392, 410, 180), lambda vd: vd.poly([(838, 408), (1210, 408), (1210, 568), (838, 568)]), color=vgrad((0.78, 0.10, 0.08), (0.30, 0.03, 0.04), 408, 568), relief=3, rsize=31, spec=0.35,
      brush=Brush(1.4, (12, 30), (2, 3.5), (math.pi / 2, 0.1), 0.25, 0.6, 6))
    S(L, (960, 430, 130, 130), lambda vd: vd.poly([(966, 436), (1082, 436), (1082, 548), (966, 548)]), color=(0.018, 0.008, 0.016), hadd=-7)
    for px in (846, 958, 1090, 1202):
        S(L, (px - 20, 396, 40, 190), lambda vd, px=px: vd.poly([(px - 8, 400), (px + 8, 400), (px + 8, 572), (px - 8, 572)]), color=vgrad((0.66, 0.07, 0.06), (0.26, 0.02, 0.03), 400, 572), relief=7, rsize=17, spec=0.45)
    for (a, b) in [(866, 940), (1108, 1182)]:
        S(L, (a - 10, 430, b - a + 20, 90), lambda vd, a=a, b=b: vd.poly([(a, 440), (b, 440), (b, 504), (a, 504)]), color=GOLD, relief=2, spec=0.9, hbase=1.5)
        S(L, (a - 10, 430, b - a + 20, 90), lambda vd, a=a, b=b: [vd.poly([(a + 5 + i * 18, 446 + j * 20), (a + 18 + i * 18, 446 + j * 20), (a + 18 + i * 18, 458 + j * 20), (a + 5 + i * 18, 458 + j * 20)]) for i in range(4) for j in range(3)],
          color=(0.34, 0.03, 0.04), hadd=-2)
    S(L, (820, 392, 410, 40), lambda vd: (vd.poly([(830, 402), (1218, 402), (1218, 416), (830, 416)]), vd.poly([(950, 420), (1098, 420), (1098, 432), (950, 432)])), color=GOLD, relief=3, spec=0.95, hbase=2)
    S(L, (820, 392, 410, 40), lambda vd: [vd.circle(838 + k * 16, 409, 4.2) for k in range(24)], color=GOLD_D, hadd=-1.5)
    # lower hip roof
    lower_l = [(770, 360), (738, 392), (702, 420), (668, 410), (686, 436), (760, 446), (900, 452), (1024, 454)]
    lo_poly = lower_l + mirror(lower_l)
    S(L, (650, 350, 750, 120), lambda vd: vd.poly(lo_poly), color=vgrad((0.78, 0.90, 0.76), (0.24, 0.35, 0.30), 360, 452), hbase=saw(350, 120, 750), relief=8, rsize=81, spec=0.25,
      brush=Brush(1.6, (16, 44), (1.6, 2.4), (0.0, 0.03), 0.28, 0.8, 7))
    S(L, (650, 350, 750, 120), lambda vd: vd.stroke(lower_l[2:] + mirror(lower_l)[:len(lower_l) - 2], 6), color=GOLD, relief=3, spec=0.9, hbase=2.5)
    S(L, (650, 440, 750, 40), lambda vd: vd.poly([(704, 440), (1344, 440), (1334, 456), (1024, 464), (714, 456)]), color=(0.40, 0.04, 0.05), relief=3, spec=0.3)
    # gable ornament + finial
    S(L, (900, 230, 250, 160), lambda vd: vd.poly([(932, 374), (1024, 296), (1116, 374), (1090, 380), (1024, 330), (958, 380)]), color=vgrad((0.84, 0.12, 0.09), (0.40, 0.04, 0.05)), relief=3, spec=0.5, hbase=2)
    S(L, (900, 230, 250, 160), lambda vd: (vd.stroke([(930, 376), (1024, 294), (1118, 376)], 6), ring(vd, 1024, 346, 15, 6), vd.line([(1024, 250), (978, 202)], 9), vd.line([(1024, 250), (1070, 202)], 9),
                                          vd.circle(1024, 258, 10), vd.line([(1024, 250), (1024, 190)], 6)), color=GOLD, relief=4, rsize=15, spec=0.95, hbase=3)
    # rail, foundation, steps
    S(L, (780, 520, 490, 90), lambda vd: vd.poly([(800, 562), (1248, 562), (1248, 602), (800, 602)]), color=vgrad((0.26, 0.26, 0.29), (0.09, 0.09, 0.11)), relief=5, rsize=31, spec=0.2,
      brush=Brush(1.5, (10, 24), (3, 5), (0.0, 0.1), 0.3, 1.0, 8))
    for sx in (-1, 1):
        xs = [X0 + sx * v for v in range(86, 232, 22)]
        S(L, (780, 500, 490, 80), lambda vd, xs=xs, sx=sx: (vd.line([(xs[0], 540), (xs[-1], 540)], w=6), [vd.line([(x, 568), (x, 534)], w=6) for x in xs], [vd.circle(x, 530, 5) for x in xs]),
          color=vgrad((0.74, 0.09, 0.07), (0.34, 0.03, 0.04)), relief=3, spec=0.5)
    for i, (wd, y) in enumerate([(205, 592), (190, 584), (174, 576), (158, 568)]):
        S(L, (X0 - 120, y - 12, 240, 28), lambda vd, wd=wd, y=y: vd.poly([(X0 - wd / 2, y - 8), (X0 + wd / 2, y - 8), (X0 + wd / 2 + 4, y + 8), (X0 - wd / 2 - 4, y + 8)]),
          color=vgrad((1.0, 0.82, 0.34), (0.62, 0.38, 0.08)), relief=3, spec=0.8, hbase=i * 2.2)

    # ---- dark rocks + plateau ----
    terr = 18 * fbm(L2H, L2W, cell=70, octaves=5, seed=51)
    S(L, (0, 596, L2W, 110), lambda vd: vd.poly([(0, 612 + 6 * math.sin(0)), *[(float(x), 604 + 8 * math.sin(x / 140) + rnd.uniform(-2, 2)) for x in range(0, L2W + 8, 8)], (L2W, 704), (0, 704)]),
      color=vgrad((0.15, 0.21, 0.20), (0.05, 0.08, 0.08), 600, 700), hbase=terr[596:706, :], spec=0.12, brush=Brush(1.8, (14, 40), (3, 6), (0.0, 0.2), 0.3, 1.2, 12))
    for (bx, by, brx, bry) in [(520, 596, 125, 62), (690, 608, 100, 44), (1352, 604, 110, 50), (1530, 594, 132, 66), (430, 614, 90, 38), (1630, 610, 100, 42), (790, 618, 70, 26), (1260, 618, 70, 26)]:
        S(L, (bx - brx * 1.5, by - bry * 1.6, brx * 3, bry * 3.2), lambda vd, bx=bx, by=by, brx=brx, bry=bry: blob_poly(vd, rnd, bx, by, brx, bry, 22, 0.18),
          color=vgrad((0.20, 0.27, 0.25), (0.035, 0.05, 0.05), by - bry, by + bry * 0.5), relief=bry * 0.8, rsize=int(bry * 3) | 1, spec=0.25, brush=Brush(1.8, (12, 34), (3, 6), (0.3, 0.5), 0.34, 1.4, bx))

    # ---- guardians ----
    statue(L, 468, 626, 1, rnd)
    statue(L, 1580, 626, -1, rnd)
    # lanterns
    for lx in (868, 1180):
        S(L, (lx - 50, 450, 100, 170), lambda vd, lx=lx: (vd.poly([(lx - 26, 612), (lx + 26, 612), (lx + 18, 592), (lx - 18, 592)]), vd.poly([(lx - 8, 592), (lx + 8, 592), (lx + 8, 540), (lx - 8, 540)]),
                                                      vd.poly([(lx - 26, 540), (lx + 26, 540), (lx + 22, 528), (lx - 22, 528)]), vd.poly([(lx - 17, 528), (lx + 17, 528), (lx + 17, 490), (lx - 17, 490)]),
                                                      vd.poly([(lx - 36, 490), (lx + 36, 490), (lx + 14, 464), (lx - 14, 464)]), vd.circle(lx, 458, 6)),
          color=vgrad((0.34, 0.34, 0.38), (0.10, 0.10, 0.12), 460, 612), relief=6, rsize=21, spec=0.55, brush=Brush(1.4, (6, 14), (2, 4), (0.2, 0.5), 0.3, 0.6, lx))
        S(L, (lx - 20, 480, 40, 50), lambda vd, lx=lx: vd.poly([(lx - 9, 520), (lx + 9, 520), (lx + 9, 496), (lx - 9, 496)]), color=(1.0, 0.62, 0.22), emi=(0.95, 0.5, 0.15), hadd=-2.5)

    # ---- foreground jade slabs ----
    for (sx_, sy_, srx, sry) in [(1010, 686, 210, 24), (250, 722, 250, 60), (560, 738, 270, 56), (830, 726, 190, 40), (1160, 742, 250, 52), (1480, 728, 260, 56), (1800, 722, 240, 62)]:
        S(L, (sx_ - srx * 1.3, sy_ - sry * 1.5, srx * 2.6, sry * 3), lambda vd, sx_=sx_, sy_=sy_, srx=srx, sry=sry: blob_poly(vd, rnd, sx_, sy_, srx, sry, 16, 0.10),
          color=vgrad((0.70, 0.88, 0.76), (0.28, 0.42, 0.38), sy_ - sry, sy_ + sry), relief=sry * 0.55, rsize=int(sry * 3) | 1, spec=0.3, hbase=4.0,
          brush=Brush(1.9, (14, 44), (3, 6), (0.0, 0.25), 0.30, 1.0, int(sx_)))
    S(L, (200, 660, 1700, 108), lambda vd: [vd.line([(x, y), (x + rnd.uniform(-30, 30), y + rnd.uniform(16, 36)), (x + rnd.uniform(-50, 50), y + rnd.uniform(40, 70))], w=rnd.uniform(1.2, 2.4))
                                         for x, y in [(rnd.uniform(220, 1900), rnd.uniform(668, 700)) for _ in range(13)]], color=(0.02, 0.04, 0.04), hadd=-2.0, alpha=0.85)

    # ---- blood trail + splatters ----
    def blood(vd):
        path = [(1024, 600), (1008, 628), (1040, 656), (1004, 690), (1050, 722), (996, 760)]
        sp_ = catmull(path, 8)
        vd.stroke([tuple(p) for p in sp_], [rnd.uniform(0.7, 1.3) * w_ for w_ in lerp_vals(5, 17, len(sp_))])
        for k_ in range(5):
            q = sp_[rnd.randint(3, len(sp_) - 4)]
            vd.stroke([(q[0], q[1]), (q[0] + rnd.uniform(-34, 34), q[1] + rnd.uniform(8, 26))], [5, 1.5])
        vd.poly([(520, 728), (700, 700), (760, 706), (640, 722), (560, 736)])           # splash on left slab
        vd.poly([(1240, 724), (1360, 708), (1410, 716), (1330, 728)])
        for _ in range(70):
            vd.circle(rnd.uniform(500, 780) if rnd.random() < 0.6 else rnd.uniform(960, 1400), rnd.uniform(684, 760), rnd.uniform(1, 3.4))
    S(L, (480, 590, 960, 178), blood, color=vgrad((0.78, 0.04, 0.05), (0.40, 0.01, 0.03)), relief=0.35, spec=0.8, hbase=2.0, emi=(0.08, 0.0, 0.0))
    # skull + bones on the plateau
    sk = (872, 650, 18)
    S(L, (sk[0] - 40, sk[1] - 40, 80, 80), skull_bone_fn(sk[0], sk[1], sk[2], 0.3), color=(0.80, 0.76, 0.62), relief=9, rsize=31, spec=0.3, hbase=6)
    S(L, (sk[0] - 40, sk[1] - 40, 80, 80), skull_holes_fn(sk[0], sk[1], sk[2], 0.3), color=(0.03, 0.02, 0.02), hadd=-8)
    for (bx0, by0, bx1, by1) in [(930, 666, 986, 676), (780, 668, 830, 656), (1300, 664, 1346, 674), (1360, 656, 1394, 668)]:
        S(L, (min(bx0, bx1) - 20, min(by0, by1) - 20, abs(bx1 - bx0) + 40, abs(by1 - by0) + 40), bone_fn(bx0, by0, bx1, by1, 5), color=(0.78, 0.74, 0.60), relief=3, rsize=11, spec=0.2, hbase=4)

    # ======================= shading =======================
    dgl = np.exp(-(((xx - 1024) / 360) ** 2 + ((yy - 520) / 190) ** 2)).astype(F32)
    lights = [dict(dir=(-0.45, -0.55, 0.70), col=(0.78, 0.88, 0.95), wrap=0.35, gain=0.95),
              dict(dir=(0.80, -0.20, 0.55), col=(0.95, 0.66, 0.36), wrap=0.15, gain=0.65),
              dict(dir=(0.0, -0.15, 0.95), col=(1.0, 0.24, 0.10), wrap=0.3, gain=0.9, mask=dgl, spec=False)]
    col, nrm = L.shade(lights, amb_sky=(0.20, 0.30, 0.28), amb_ground=(0.06, 0.08, 0.08), ao=1.0, ao_sigma=6, spec_power=36)
    glow = glow_field(np.clip(L.emi * L.a[..., None], 0, None), (4, 14, 40), (0.5, 0.4, 0.3)) * 0.6
    col, a = glow_over(col, np.clip(L.a, 0, 1), glow)
    col = tonemap(grade(col, sat=1.08, contrast=1.10))
    col = np.clip(grain(col, 0.010, 13, 0.015), 0, 1)
    save_rgba(os.path.join(out, 'stage2_layer2_shrine.png'), col, a)
    export_passes(L, nrm, dev, 'stage2_layer2_shrine')
    return col, a


# =============================================================================================
# ANIMATIONS
# =============================================================================================
def build_lightning(out):
    cw, ch = 264, 364
    specs = [('left_lower', 7, (60, 20), (170, 340), dict(x=110, y=300)),
             ('left_upper', 11, (130, 10), (90, 300), dict(x=150, y=40)),
             ('right', 17, (150, 10), (110, 350), dict(x=1290, y=110))]
    sheet = np.zeros((3 * ch, 4 * cw, 3), F32)
    alpha = np.zeros((3 * ch, 4 * cw), F32)
    yy, xx = np.mgrid[0:ch, 0:cw].astype(F32)
    meta = []
    for r_, (name, seed, p0, p1, place) in enumerate(specs):
        rnd = random.Random(seed)
        main = bolt_pts(p0, p1, rnd, 46, 5)
        branches = []
        for _ in range(4):
            k = rnd.randint(len(main) // 5, len(main) - 4)
            bx, by = main[k]
            ang = rnd.choice([-1, 1]) * rnd.uniform(0.4, 0.9) + math.pi / 2
            ln = rnd.uniform(50, 110)
            branches.append(bolt_pts((bx, by), (bx + math.cos(ang) * ln, by + math.sin(ang) * ln), rnd, 18, 3))
        for f in range(4):
            vd = VD(cw, ch, 0, 0, 3)
            wid = [4.2, 3.0, 1.8, 1.0][f]
            if f < 3:
                npts = len(main) if f < 2 else int(len(main) * 0.6)
                vd.stroke(main[:npts], lerp_vals(wid, wid * 0.4, npts))
                for b in branches[: [4, 3, 1, 0][f]]:
                    vd.stroke(b, lerp_vals(wid * 0.55, 0.8, len(b)))
            core = vd.result()
            gl = ndi.gaussian_filter(core, 5) * 1.6 + ndi.gaussian_filter(core, 18) * 2.2
            cloud = np.exp(-(((xx - (p0[0] + p1[0]) / 2) / 110) ** 2 + ((yy - ch * 0.38) / 120) ** 2)) * [0.35, 0.22, 0.12, 0.05][f]
            gcol = np.array([0.45, 0.62, 1.0], F32)
            glow = (gl[..., None] * gcol + cloud[..., None] * np.array([0.3, 0.42, 0.7], F32)) * [1.0, 0.8, 0.5, 0.25][f]
            rgb = np.clip(core[..., None] * np.array([1.0, 1.0, 1.0], F32) + glow, 0, 1.4)
            a = np.clip(core + lum(glow) * 1.1, 0, 1)
            col = rgb / np.maximum(a[..., None], 1e-3)
            sheet[r_ * ch:(r_ + 1) * ch, f * cw:(f + 1) * cw] = np.clip(col, 0, 1)
            alpha[r_ * ch:(r_ + 1) * ch, f * cw:(f + 1) * cw] = a
        meta.append(dict(name=name, row=r_, **place))
    save_rgba(os.path.join(out, 'stage2_anim_lightning_sheet.png'), sheet, alpha)
    return dict(file='stage2_anim_lightning_sheet.png', cell_w=cw, cell_h=ch, cols=4, rows=3, frames=4, fps=14, strips=meta, layer='stage2_layer1_stormcliff')


def build_shrine_anim(out):
    fw, fh = ANIM['w'], ANIM['h']
    yy, xx = np.mgrid[0:fh, 0:fw].astype(F32)
    sheet = np.zeros((2 * fh, 4 * fw, 3), F32)
    alpha = np.zeros((2 * fh, 4 * fw), F32)
    door = (224, 120)  # doorway centre in frame coords
    for k in range(8):
        ph = k / 8
        n = wave_noise(fh, fw, ph, nwaves=70, kmin=0.010, kmax=0.060, seed=5, vscale=1.9, falloff=0.2)
        n2 = wave_noise(fh, fw, ph, nwaves=70, kmin=0.025, kmax=0.12, seed=6, vscale=1.5, falloff=0.2)
        prof = smoothstep(85, 190, yy) * (1 - smoothstep(200, 246, yy)) * smoothstep(0, 70, xx) * smoothstep(fw, fw - 70, xx)
        dens = ndi.gaussian_filter(np.clip((0.62 * n + 0.38 * n2 - 0.27) * 2.7, 0, 1), 1.5) * prof
        ma = smoothstep(0.04, 0.9, dens) * 0.96
        nrm = compute_normals(ndi.gaussian_filter(dens, 2.0) * 34, 1, 3, 0.6)
        dif = np.clip(nrm[..., 0] * -0.3 + nrm[..., 1] * -0.7 + nrm[..., 2] * 0.65, 0, 1)
        warm = np.exp(-(((xx - door[0]) / 120) ** 2 + ((yy - 170) / 60) ** 2))
        mcol = mixc((0.46, 0.54, 0.64), (0.96, 0.97, 1.0), dif)
        mcol = mcol + warm[..., None] * np.array([0.34, 0.12, 0.02], F32)
        flick = 0.55 + 0.25 * math.sin(2 * math.pi * ph * 2 + 0.7) + 0.15 * math.sin(2 * math.pi * ph * 3 + 2.1)
        g = np.exp(-(((xx - door[0]) / 62) ** 2 + ((yy - door[1]) / 52) ** 2))
        glow = g[..., None] * np.array([1.0, 0.42, 0.10], F32) * 0.30 * flick
        for lxw in (72, 376):  # lantern windows
            lf = 0.6 + 0.3 * math.sin(2 * math.pi * ph * 3 + lxw)
            gl = np.exp(-(((xx - lxw) / 20) ** 2 + ((yy - 125) / 20) ** 2))
            glow += gl[..., None] * np.array([1.0, 0.55, 0.2], F32) * 0.45 * lf
        # embers (seamless: particle i is offset by i frames)
        for i in range(10):
            ex = 168 + (i * 37) % 116 + 6 * math.sin(2 * math.pi * ph + i)
            ey = 168 - (((k + i * 0.8) % 8) / 8.0) * 120
            ge = np.exp(-(((xx - ex) / 3.0) ** 2 + ((yy - ey) / 3.0) ** 2))
            glow += ge[..., None] * np.array([1.0, 0.5, 0.2], F32) * 1.1 * (1 - ((k + i * 0.8) % 8) / 8.0)
        # shide streamers in the doorway
        vd = VD(fw, fh, 0, 0, 3)
        for i in range(6):
            sx = 178 + i * 19
            sway = 3.5 * math.sin(2 * math.pi * ph + i * 0.9)
            lp, rp = [], []
            for j in range(5):
                off = (4 if j % 2 else -4) * (0.6 + 0.4 * j / 4) + sway * (j / 4)
                lp.append((sx + off - 5, 62 + j * 14))
                rp.append((sx + off + 5, 62 + j * 14))
            vd.poly(lp + rp[::-1])
        sh = vd.result()
        shcol = np.array([0.88, 0.84, 0.86], F32) * (0.38 + 0.5 * flick) + np.array([0.15, 0.04, 0.0], F32)
        pm = mcol * ma[..., None]
        pm = pm * (1 - sh[..., None]) + shcol * sh[..., None]
        a = ma + sh * (1 - ma)
        pm = pm + glow
        a = np.clip(a + lum(glow), 0, 1)
        col = pm / np.maximum(a[..., None], 1e-3)
        r_, c_ = divmod(k, 4)
        sheet[r_ * fh:(r_ + 1) * fh, c_ * fw:(c_ + 1) * fw] = np.clip(col, 0, 1)
        alpha[r_ * fh:(r_ + 1) * fh, c_ * fw:(c_ + 1) * fw] = a
    save_rgba(os.path.join(out, 'stage2_anim_shrine_front_sheet.png'), sheet, alpha)
    return dict(file='stage2_anim_shrine_front_sheet.png', frame_w=fw, frame_h=fh, cols=4, rows=2, frames=8, fps=8, loop=True, place_x=ANIM['x'], place_y=ANIM['y'], layer='stage2_layer2_shrine')


def build_stage2(root):
    sid = 'stage2_vermilion_shrine'
    out = os.path.join(root, 'assets', 'stages', sid)
    dev = os.path.join(root, 'dev_assets', 'stages', sid)
    os.makedirs(out, exist_ok=True)
    os.makedirs(dev, exist_ok=True)
    build_layer1(out, dev)
    build_layer2(out, dev)
    lt = build_lightning(out)
    sa = build_shrine_anim(out)
    meta = dict(id=sid, name='Vermilion Shrine', viewport=[1366, 768], layers=[
        dict(file='stage2_layer1_stormcliff.png', size=[L1W, L1H], parallax=0.5, kind='background'),
        dict(file='stage2_layer2_shrine.png', size=[L2W, L2H], parallax=1.0, kind='foreground-alpha')], animations=[lt, sa])
    json.dump(meta, open(os.path.join(out, 'stage.json'), 'w'), indent=1)
    # quick-look preview: viewport crop of both layers + lightning frame 1 + shrine frame 0
    vw, vh = 1366, 768
    comp = Image.new('RGBA', (vw, vh), (0, 0, 0, 255))
    l1 = Image.open(os.path.join(out, 'stage2_layer1_stormcliff.png')).convert('RGBA')
    o1 = (l1.width - vw) // 2
    comp.alpha_composite(l1, (0, 0), (o1, 0, o1 + vw, vh))
    ls = Image.open(os.path.join(out, 'stage2_anim_lightning_sheet.png')).convert('RGBA')
    for st in lt['strips']:
        cell = ls.crop((0, st['row'] * 364, 264, st['row'] * 364 + 364))
        comp.alpha_composite(cell, (max(0, st['x'] - o1), st['y']))
    l2 = Image.open(os.path.join(out, 'stage2_layer2_shrine.png')).convert('RGBA')
    o2 = (l2.width - vw) // 2
    comp.alpha_composite(l2, (0, 0), (o2, 0, o2 + vw, vh))
    sf = Image.open(os.path.join(out, 'stage2_anim_shrine_front_sheet.png')).convert('RGBA').crop((0, 0, ANIM['w'], ANIM['h']))
    comp.alpha_composite(sf, (ANIM['x'] - o2, ANIM['y']))
    comp.convert('RGB').save(os.path.join(out, 'stage2_preview.png'), optimize=True)
    return meta


if __name__ == '__main__':
    root = sys.argv[1] if len(sys.argv) > 1 else '/tmp/out'
    build_stage2(root)
    print('stage2 done')
