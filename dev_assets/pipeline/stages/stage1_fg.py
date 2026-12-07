#!/usr/bin/env python3
"""
STAGE 1 - 'Gallows Hollow' / Layer 1: FOREGROUND (2048x768, RGBA)
Gnarled gallows tree, autumn niwaki pine, well, skull heap, glowing blood pool, pond, cart, jizo, willow,
spider-lily bushes. (The hanging corpse + crow are separate animated sprites: stage1_anim.py.)
"""
import math
import os
import random
import sys

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stagelib import *  # noqa
from flora import *  # noqa

FW, FH = 2048, 768
ROPE_ANCHOR = (955, 301)
PILE = dict(cx=1030, base=622, width=420, height=176)


def gy(x):
    return 600 + 9 * np.sin(np.asarray(x, float) / 170.0) + 5 * np.sin(np.asarray(x, float) / 47.0 + 1.0)


def S(L, bbox, fn, ss=3, **kw):
    x0, y0, w, h = [int(v) for v in bbox]
    m, _, _ = shape(x0, y0, w, h, fn, ss)
    L.stamp(m, x0, y0, **kw)


def limb_twigs(vd, pts, n, rnd, lmin, lmax, w, depth, curl=0.0, skip=None):
    sp = catmull(pts, 12)
    for _ in range(n):
        k = rnd.randint(2, len(sp) - 3)
        x, y = sp[k]
        dx, dy = sp[k + 1] - sp[k - 1]
        a = math.atan2(dy, dx)
        ang = a + rnd.choice([-1, 1]) * rnd.uniform(0.5, 1.15)
        if skip and skip(x, y, ang):
            continue
        twig(vd, x, y, ang, rnd.uniform(lmin, lmax), w * (1.0 - 0.5 * k / len(sp)), depth, rnd, curl)


def wheel_fn(cx, cy, r):
    def fn(vd):
        vd.circle(cx, cy, r)
        vd.circle(cx, cy, r - 8, 0)
        vd.circle(cx, cy, r - 15)
        vd.circle(cx, cy, r - 19, 0)
        for k in range(12):
            a = 2 * math.pi * k / 12 + 0.2
            vd.line([(cx, cy), (cx + math.cos(a) * (r - 8), cy + math.sin(a) * (r - 8))], w=3.4)
        vd.circle(cx, cy, 10)
        vd.circle(cx, cy, 3.5, 0)
    return fn


def flowers_fn(cx, cy, rx, ry, n, rnd):
    def fn(vd):
        for _ in range(n):
            a = rnd.uniform(0, 6.28)
            rr = math.sqrt(rnd.random())
            x, y = cx + math.cos(a) * rx * rr, cy + math.sin(a) * ry * rr - 12
            vd.line([(x, y + 16), (x + rnd.uniform(-2, 2), y)], w=1.5)
            for k in range(7):
                ang = -math.pi / 2 + (k - 3) * 0.40 + rnd.uniform(-0.1, 0.1)
                ln = rnd.uniform(8, 13)
                x1, y1 = x + math.cos(ang) * ln, y + math.sin(ang) * ln
                vd.line([(x, y), (x1, y1), (x1 + math.cos(ang + 0.9) * 3.2, y1 + math.sin(ang + 0.9) * 3.2)], w=1.7)
    return fn


def build_fg(out_dir, dev_dir):
    rnd = random.Random(7)
    L = Layer(FW, FH)
    yy, xx = np.mgrid[0:FH, 0:FW].astype(F32)
    BARK_V = Brush(1.8, (14, 34), (2, 5), (math.pi / 2, 0.25), 0.30, 1.0, 21)

    # ---- horizon grass (dark silhouette band behind everything) -----------------------------
    S(L, (0, 500, FW, 160), grass_fn(0, FW, gy, 16, 48, rnd, 3.2), color=vgrad((0.14, 0.22, 0.12), (0.02, 0.04, 0.04), 545, 640), relief=1.2)

    # ---- left autumn niwaki pine -----------------------------------------------------------
    S(L, (0, 340, 270, 320), lambda vd: (vd.spline_stroke([(165, 650), (140, 590), (95, 540), (60, 490), (88, 440), (138, 405), (178, 372)], 74, 26),
                                       vd.spline_stroke([(100, 470), (50, 440), (20, 400)], 34, 14)),
      color=vgrad((0.26, 0.16, 0.15), (0.10, 0.19, 0.08), 400, 640), relief=30, rsize=91, spec=0.15, brush=BARK_V)
    for (cx, cy, rx, ry, dr) in [(88, 215, 72, 34, 4), (68, 276, 120, 42, 6), (104, 338, 152, 46, 7), (182, 392, 106, 34, 5), (24, 392, 62, 30, 3)]:
        S(L, (cx - rx - 20, cy - ry - 20, 2 * rx + 40, 2 * ry + 150), pad_fn(cx, cy, rx, ry, rnd, drips=dr),
          color=vgrad((0.60, 0.36, 0.17), (0.13, 0.06, 0.06), cy - ry, cy + ry * 0.7), relief=22, rsize=51, spec=0.14,
          brush=Brush(2.4, (7, 16), (1.6, 3.2), (0.35, 0.9), 0.5, 2.2, cx + cy))

    # ---- gnarled gallows tree ---------------------------------------------------------------
    bx, by, bw, bh = 270, 30, 850, 640
    trunk = lambda vd: (vd.spline_stroke([(548, 650), (540, 590), (548, 530), (570, 470), (592, 410), (588, 355), (566, 300), (548, 250)], 176, 62),
                        vd.ellipse(545, 618, 118, 38), vd.ellipse(522, 530, 82, 66), vd.ellipse(590, 432, 60, 54), vd.ellipse(572, 348, 48, 50), vd.spline_stroke([(420, 650), (470, 610), (520, 560)], 46, 60),
                        vd.spline_stroke([(690, 650), (640, 612), (600, 560)], 44, 58))
    limbs = [[(585, 332), (650, 302), (725, 266), (800, 259), (880, 283), (955, 301), (1035, 289)],
             [(572, 300), (525, 238), (458, 178), (390, 140), (312, 126)],
             [(556, 262), (535, 190), (490, 115), (430, 66)],
             [(556, 402), (496, 386), (432, 346), (372, 318)]]
    wl = [(60, 9), (46, 7), (34, 6), (34, 6)]

    def arms(vd):
        for pts, (a, b) in zip(limbs, wl):
            vd.spline_stroke(pts, a, b)

    def thin(vd):
        skip_corpse = lambda x, y, a: abs(x - 955) < 55 and math.sin(a) > 0
        for pts, n in zip(limbs, (14, 9, 7, 7)):
            limb_twigs(vd, pts, n, rnd, 55, 110, 7, 3, curl=-0.03, skip=skip_corpse)
        for (x, y, a) in [(556, 250, -2.0), (548, 250, -1.2), (552, 262, -1.6)]:
            twig(vd, x, y, a, 70, 12, 3, rnd, curl=0.04)
    S(L, (bx, by, bw, bh), thin, color=(0.075, 0.05, 0.14), relief=1.8, spec=0.1)
    S(L, (bx, by, bw, bh), arms, color=vgrad((0.15, 0.12, 0.25), (0.09, 0.07, 0.17), 60, 400), relief=18, rsize=61, spec=0.3,
      brush=Brush(1.8, (12, 30), (2, 4), (0.0, 0.5), 0.3, 1.0, 31))
    S(L, (bx, by, bw, bh), trunk, color=vgrad((0.20, 0.16, 0.31), (0.10, 0.08, 0.18), 250, 640), relief=62, rsize=181, spec=0.32,
      brush=BARK_V)
    # hanging vines under the left limb
    def vines(vd):
        for _ in range(9):
            sp = catmull(limbs[1], 10)
            x, y = sp[rnd.randint(4, len(sp) - 2)]
            willow_strand(vd, x, y, rnd.uniform(50, 120), rnd, 0.6, 3.6, (4, 8))
    S(L, (bx, by, bw, bh), vines, color=(0.05, 0.16, 0.14), relief=1.0)

    # ---- well + barrel ----------------------------------------------------------------------
    wx, wy = 604, 614
    def well_wood(vd):
        for sx in (-1, 1):
            vd.poly([(wx + sx * 44 - 4, wy - 24), (wx + sx * 44 + 4, wy - 24), (wx + sx * 44 + 4, wy - 150), (wx + sx * 44 - 4, wy - 150)])
        vd.line([(wx - 54, wy - 128), (wx + 54, wy - 128)], w=8)
        vd.line([(wx - 50, wy - 98), (wx + 50, wy - 98)], w=5)
    S(L, (wx - 80, wy - 200, 160, 210), well_wood, color=vgrad((0.50, 0.29, 0.16), (0.24, 0.12, 0.08)), relief=3.2, spec=0.2,
      brush=Brush(1.6, (10, 24), (1.5, 3), (math.pi / 2, 0.15), 0.3, 0.6, 5))
    S(L, (wx - 80, wy - 40, 160, 60), lambda vd: (vd.poly([(wx - 54, wy - 28), (wx + 54, wy - 28), (wx + 54, wy - 6), (wx - 54, wy - 6)]),
                                               vd.ellipse(wx, wy - 6, 54, 14), vd.ellipse(wx, wy - 28, 54, 16)),
      color=vgrad((0.50, 0.47, 0.42), (0.24, 0.23, 0.22)), relief=7, rsize=31, spec=0.12, brush=Brush(1.8, (8, 18), (3, 6), (0.0, 0.5), 0.3, 1.2, 8))
    S(L, (wx - 60, wy - 44, 120, 30), lambda vd: vd.ellipse(wx, wy - 28, 40, 11), color=(0.015, 0.02, 0.03), hadd=-5)
    S(L, (wx - 90, wy - 215, 180, 80), lambda vd: (vd.poly([(wx - 74, wy - 144), (wx, wy - 192), (wx + 74, wy - 144), (wx + 62, wy - 134), (wx - 62, wy - 134)])),
      color=vgrad((0.50, 0.31, 0.18), (0.20, 0.11, 0.09)), relief=6, rsize=41, spec=0.18, brush=Brush(2.0, (8, 16), (1.5, 3), (0.2, 0.2), 0.34, 1.2, 6))
    S(L, (wx - 8, wy - 130, 16, 80), lambda vd: (vd.line([(wx, wy - 128), (wx, wy - 72)], w=1.8), vd.ellipse(wx, wy - 66, 7, 8)), color=(0.15, 0.1, 0.07), relief=1.5)
    S(L, (470, 585, 80, 60), lambda vd: (vd.ellipse(508, 618, 31, 22, rot=0.15), ), color=vgrad((0.50, 0.30, 0.16), (0.2, 0.1, 0.07)), relief=15, rsize=31, spec=0.2,
      brush=Brush(1.6, (10, 22), (2, 3), (0.0, 0.2), 0.3, 0.8, 9))
    for dy in (-12, 0, 12):
        S(L, (470, 585, 80, 60), lambda vd, dy=dy: vd.line([(480, 618 + dy), (537, 612 + dy)], w=2.6), color=(0.07, 0.06, 0.07), hadd=1.5, alpha=0.8)

    # ---- willow (right-centre) ---------------------------------------------------------------
    wil_arcs = [[(1532, 424), (1500, 372), (1520, 322), (1572, 302)], [(1535, 432), (1590, 384), (1650, 364)],
                [(1526, 446), (1472, 404), (1426, 384)], [(1530, 410), (1555, 340), (1610, 318)]]
    S(L, (1380, 280, 340, 380), lambda vd: (vd.spline_stroke([(1500, 650), (1495, 560), (1510, 500), (1535, 450), (1530, 410)], 56, 24),
                                           [vd.spline_stroke(p, 18, 6) for p in wil_arcs]),
      color=vgrad((0.30, 0.18, 0.15), (0.10, 0.07, 0.10), 300, 640), relief=20, rsize=51, spec=0.15, brush=BARK_V)
    for layer_i, (c_top, c_bot, n) in enumerate([((0.04, 0.15, 0.13), (0.18, 0.36, 0.18), 58), ((0.08, 0.24, 0.18), (0.36, 0.56, 0.24), 52)]):
        def strands(vd, n=n):
            for _ in range(n):
                arc = catmull(rnd.choice(wil_arcs), 12)
                x, y = arc[rnd.randint(1, len(arc) - 1)]
                willow_strand(vd, x + rnd.uniform(-8, 8), y, rnd.uniform(110, 270), rnd, 1.0, 6.5)
        S(L, (1360, 280, 380, 420), strands, color=vgrad(c_top, c_bot, 300, 560), relief=2.2, spec=0.2,
          brush=Brush(1.3, (6, 14), (1.5, 2.5), (1.3, 0.4), 0.25, 0.5, 40 + layer_i))

    # ---- right trees -------------------------------------------------------------------------
    S(L, (1700, 330, 200, 330), lambda vd: vd.spline_stroke([(1792, 650), (1796, 570), (1776, 510), (1802, 452), (1850, 412), (1884, 382)], 66, 24),
      color=vgrad((0.30, 0.13, 0.12), (0.12, 0.06, 0.08), 380, 640), relief=26, rsize=81, spec=0.2, brush=BARK_V)
    S(L, (1880, 400, 168, 260), lambda vd: vd.spline_stroke([(1966, 650), (1950, 580), (1976, 520), (1986, 470), (2012, 432)], 54, 22),
      color=vgrad((0.40, 0.18, 0.11), (0.14, 0.07, 0.07), 430, 640), relief=24, rsize=71, spec=0.25, brush=BARK_V)
    for (cx, cy, rx, ry, dr) in [(1892, 330, 98, 38, 3), (1962, 288, 112, 42, 3), (1896, 396, 88, 30, 2), (2006, 352, 76, 32, 2), (1982, 424, 62, 26, 2)]:
        S(L, (cx - rx - 20, cy - ry - 20, 2 * rx + 40, 2 * ry + 100), pad_fn(cx, cy, rx, ry, rnd, drips=dr),
          color=vgrad((0.13, 0.38, 0.31), (0.012, 0.06, 0.07), cy - ry, cy + ry * 0.7), relief=22, rsize=51, spec=0.16,
          brush=Brush(2.4, (7, 16), (1.6, 3.2), (0.35, 0.9), 0.5, 2.2, cx + cy))

    # ---- skull heap -------------------------------------------------------------------------
    P = PILE
    def top_y(x):
        t = np.clip(1 - ((x - P['cx']) / (P['width'] / 2)) ** 2, 0, 1)
        return P['base'] - P['height'] * t ** 0.6
    def mound(vd):
        xs = np.arange(P['cx'] - P['width'] / 2, P['cx'] + P['width'] / 2 + 1, 3)
        pts = [(x, top_y(x) + rnd.uniform(-3, 3)) for x in xs]
        vd.poly([(xs[0], P['base'] + 14)] + pts + [(xs[-1], P['base'] + 14)])
    mb = (P['cx'] - P['width'] // 2 - 30, P['base'] - P['height'] - 30, P['width'] + 60, P['height'] + 60)
    S(L, mb, mound, color=(0.17, 0.12, 0.07), relief=44, rsize=161, spec=0.05, brush=Brush(1.8, (8, 20), (3, 6), (0.0, 1.2), 0.3, 2.0, 71))
    items = []
    for _ in range(380):
        x = P['cx'] + rnd.uniform(-1, 1) * P['width'] / 2 * 0.96
        y = rnd.uniform(top_y(x) + 6, P['base'] - 2)
        items.append((y, x, rnd.random()))
    items.sort()
    for (y, x, k) in items:
        f = (y - (P['base'] - P['height'])) / P['height']
        r = 9 + 10 * np.clip(f, 0, 1) + rnd.uniform(-1.5, 2.5)
        rot = rnd.uniform(-0.9, 0.9)
        hb = float(L.hgt[int(np.clip(y, 0, FH - 1)), int(np.clip(x, 0, FW - 1))])
        if k < 0.62:
            tone = np.array([0.62, 0.52, 0.34]) * rnd.uniform(0.55, 1.15) + np.array([rnd.uniform(-.04, .04), rnd.uniform(-.02, .05), rnd.uniform(-.05, .02)])
            S(L, (x - 1.6 * r, y - 1.6 * r, 3.2 * r, 3.2 * r), skull_bone_fn(x, y, r, rot), color=tuple(np.clip(tone, 0, 1)), hbase=hb, relief=0.55 * r,
              rsize=int(2 * r) | 1, spec=0.2)
            S(L, (x - 1.6 * r, y - 1.6 * r, 3.2 * r, 3.2 * r), skull_holes_fn(x, y, r, rot), color=(0.03, 0.02, 0.015), hadd=-0.45 * r)
        elif k < 0.88:
            a = rnd.uniform(0, math.pi)
            ln = rnd.uniform(18, 40)
            w = rnd.uniform(3.6, 5.4)
            x0, y0 = x - math.cos(a) * ln / 2, y - math.sin(a) * ln / 2
            x1, y1 = x + math.cos(a) * ln / 2, y + math.sin(a) * ln / 2
            S(L, (x - ln, y - ln, 2 * ln, 2 * ln), bone_fn(x0, y0, x1, y1, w), color=tuple(np.array([0.66, 0.58, 0.40]) * rnd.uniform(0.6, 1.05)), hbase=hb,
              relief=0.7 * w, rsize=int(w * 2) | 1, spec=0.15)
        else:
            cx_, cy_ = x, y
            S(L, (x - 40, y - 28, 80, 56), lambda vd, cx_=cx_, cy_=cy_: vd.ellipse(cx_, cy_, rnd.uniform(16, 30), rnd.uniform(9, 15), rot=rnd.uniform(-0.6, 0.6)),
              color=tuple(rnd.choice([(0.30, 0.12, 0.09), (0.24, 0.20, 0.10), (0.20, 0.12, 0.10)])), hbase=hb, relief=7, rsize=21,
              brush=Brush(1.5, (6, 14), (2, 3), (0.2, 0.6), 0.35, 0.8, int(x)))

    # ---- cart ---------------------------------------------------------------------------------
    S(L, (1500, 430, 330, 220), lambda vd: [vd.line([(1650, 542), (1520, 632)], w=6), vd.line([(1672, 552), (1560, 636)], w=6)],
      color=(0.14, 0.09, 0.07), relief=2.5, spec=0.15)
    S(L, (1560, 490, 120, 150), wheel_fn(1622, 566, 56), color=(0.07, 0.055, 0.06), relief=2.5, spec=0.2)
    S(L, (1620, 490, 140, 150), wheel_fn(1694, 560, 62), color=(0.16, 0.12, 0.13), relief=3.0, spec=0.45)
    S(L, (1640, 430, 190, 140), lambda vd: vd.poly([(1650, 512), (1762, 470), (1802, 497), (1700, 548)]), color=vgrad((0.62, 0.10, 0.07), (0.30, 0.04, 0.04)), relief=4, rsize=21, spec=0.3,
      brush=Brush(1.5, (8, 18), (1.5, 3), (-0.4, 0.15), 0.3, 0.5, 14))
    S(L, (1680, 420, 140, 80), lambda vd: vd.poly([(1702, 452), (1778, 438), (1798, 468), (1724, 486)]), color=(0.80, 0.74, 0.62), relief=2.0, spec=0.1)
    S(L, (1680, 420, 140, 80), lambda vd: [vd.line([(1712 + 14 * i, 468 - 2 * i), (1722 + 14 * i, 450 - 2 * i)], w=3.5) for i in range(5)], color=(0.62, 0.05, 0.05), hadd=0.6)

    # ---- jizo statues + sotoba --------------------------------------------------------------
    S(L, (1980 - 170, 560, 200, 80), lambda vd: [vd.poly([(1936 + 0.12 * h_, 622), (1946 + 0.12 * h_, 622), (1946 + 0.12 * h_, 622 - h_), (1941 + 0.12 * h_, 622 - h_ - 14), (1936 + 0.12 * h_, 622 - h_)]) for h_ in ()],
      color=(0.6, 0.55, 0.45))
    for (sx_, sh_) in [(1944, 150), (1980, 128)]:
        S(L, (sx_ - 30, 460, 70, 180), lambda vd, sx_=sx_, sh_=sh_: vd.poly([(sx_ - 7, 624), (sx_ + 7, 624), (sx_ + 7 + 0.14 * sh_, 624 - sh_), (sx_ + 0.14 * sh_, 624 - sh_ - 15), (sx_ - 7 + 0.14 * sh_, 624 - sh_)]),
          color=vgrad((0.74, 0.70, 0.58), (0.38, 0.34, 0.30)), relief=3.5, rsize=15, spec=0.12, brush=Brush(1.4, (8, 20), (1.5, 2.5), (math.pi / 2, 0.1), 0.3, 0.6, 3))
    S(L, (1810, 590, 170, 50), lambda vd: vd.poly([(1822, 618), (1966, 618), (1976, 636), (1812, 636)]), color=vgrad((0.50, 0.50, 0.44), (0.24, 0.25, 0.22)), relief=9, rsize=31, spec=0.1,
      brush=Brush(1.5, (8, 20), (2, 4), (0.0, 0.3), 0.3, 0.8, 12))
    for (jx, jy, jh, bib) in [(1856, 622, 108, True), (1914, 628, 84, True), (1962, 626, 64, False)]:
        def jizo(vd, jx=jx, jy=jy, jh=jh):
            vd.poly([(jx - 0.23 * jh, jy), (jx + 0.23 * jh, jy), (jx + 0.17 * jh, jy - 0.64 * jh), (jx - 0.17 * jh, jy - 0.64 * jh)])
            vd.ellipse(jx, jy - 0.76 * jh, 0.20 * jh, 0.21 * jh)
            vd.ellipse(jx, jy - 0.6 * jh, 0.2 * jh, 0.1 * jh)
        S(L, (jx - 50, jy - 140, 100, 150), jizo, color=vgrad((0.60, 0.60, 0.48), (0.26, 0.28, 0.24)), relief=0.2 * jh, rsize=31, spec=0.16,
          brush=Brush(1.6, (6, 14), (1.5, 3), (0.2, 1.2), 0.38, 0.6, jx))
        S(L, (jx - 50, jy - 140, 100, 150), lambda vd, jx=jx, jy=jy, jh=jh: vd.poly([(jx - 0.17 * jh, jy - 0.58 * jh), (jx + 0.17 * jh, jy - 0.58 * jh), (jx + 0.11 * jh, jy - 0.30 * jh), (jx - 0.11 * jh, jy - 0.30 * jh)]),
          color=(0.72, 0.07, 0.06) if bib else (0.40, 0.42, 0.34), hadd=1.2, spec=0.12, alpha=1.0)

    # ---- foreground mud ground ----------------------------------------------------------------
    terr = 16 * fbm(FH, FW, cell=70, octaves=5, seed=3)
    moss_n = fbm(FH, FW, cell=90, octaves=4, seed=13)
    dark_n = fbm(FH, FW, cell=120, octaves=4, seed=17)

    def mud_color(mh, mw, x0, y0):
        mn = moss_n[y0:y0 + mh, x0:x0 + mw]
        dn = dark_n[y0:y0 + mh, x0:x0 + mw]
        c = mixc((0.22, 0.14, 0.13), (0.09, 0.06, 0.09), dn)
        return mixc(c, (0.12, 0.21, 0.10), smoothstep(0.62, 0.8, mn) * 0.7).astype(F32)

    def mud_fn(vd):
        xs = np.arange(0, FW + 8, 8)
        vd.poly([(0, FH)] + [(float(x), float(gy(x)) + (rnd.uniform(-2.5, 2.5))) for x in xs] + [(FW, FH)])
    S(L, (0, 560, FW, FH - 560), mud_fn, color=mud_color, hbase=terr[560:, :], spec=0.08, brush=Brush(1.9, (16, 46), (3, 7), (0.0, 0.25), 0.30, 1.4, 99))

    # ---- pond + mud islands -------------------------------------------------------------------
    def pond_top(x):
        return 676 + 10 * math.sin(x / 120 + 0.5) + 6 * math.sin(x / 37)

    def pond_fn(vd):
        pts = [(270, 730)]
        for x in range(270, 1720, 6):
            edge = 1.0 if 330 < x < 1660 else 0.0
            f = smoothstep(270, 360, x) * smoothstep(1720, 1620, x)
            pts.append((float(x), float(768 - (768 - pond_top(x)) * f)))
        pts.append((1720, 730))
        pts += [(1720, FH + 10), (270, FH + 10)]
        vd.poly(pts)
    S(L, (240, 640, 1520, FH - 640), pond_fn, color=vgrad((0.06, 0.38, 0.42), (0.02, 0.13, 0.22), 672, 768), hbase=-9.0, spec=0.9,
      brush=Brush(1.6, (30, 90), (1.4, 2.6), (0.0, 0.06), 0.40, 0.25, 55, hi=(1.2, 1.1, 1.0), lo=(0.8, 0.9, 1.0)))
    def blob_poly(vd, cx, cy, rx, ry, n=26, jit=0.28):
        ph = rnd.uniform(0, 6.28)
        pts = []
        for k in range(n):
            t = 2 * math.pi * k / n
            j = 1 + jit * (math.sin(3 * t + ph) * 0.6 + math.sin(7 * t + ph * 2) * 0.4) + rnd.uniform(-0.06, 0.06)
            pts.append((cx + rx * j * math.cos(t), cy + ry * j * math.sin(t)))
        vd.poly(pts)
    for _ in range(9):
        ix, iy = rnd.uniform(380, 1620), rnd.uniform(712, 752)
        irx, iry = rnd.uniform(28, 80), rnd.uniform(7, 14)
        S(L, (ix - irx * 1.6, iy - iry * 2, irx * 3.2, iry * 4), lambda vd, ix=ix, iy=iy, irx=irx, iry=iry: blob_poly(vd, ix, iy, irx, iry),
          color=(0.17, 0.11, 0.11), relief=iry * 0.55, rsize=int(iry * 3) | 1, hbase=-5.0, spec=0.06, brush=Brush(1.6, (10, 26), (2, 5), (0.0, 0.3), 0.34, 0.7, int(ix)))
    # ---- blood pool ----------------------------------------------------------------------------
    pcx, pcy = 1030, 652
    pool_noise = fbm(FH, FW, cell=40, octaves=4, seed=23)

    def pool_g(mh, mw, x0, y0):
        yy_, xx_ = np.mgrid[y0:y0 + mh, x0:x0 + mw].astype(F32)
        g = (0.95 * np.exp(-(((xx_ - 905) / 130) ** 2 + ((yy_ - 654) / 22) ** 2)) + 0.95 * np.exp(-(((xx_ - 1140) / 120) ** 2 + ((yy_ - 656) / 20) ** 2))
             + 0.55 * np.exp(-(((xx_ - 1030) / 300) ** 2 + ((yy_ - 650) / 34) ** 2)) + 0.30 * np.exp(-(((xx_ - 800) / 90) ** 2 + ((yy_ - 668) / 12) ** 2)))
        g = np.clip(g + 0.22 * (pool_noise[y0:y0 + mh, x0:x0 + mw] - 0.5), 0, 1.1)
        return g

    pool_stops = [(0.0, (0.26, 0.012, 0.015)), (0.22, (0.60, 0.05, 0.03)), (0.5, (1.0, 0.28, 0.04)), (0.8, (1.0, 0.55, 0.12)), (1.0, (1.0, 0.78, 0.32))]
    pool_col = lambda mh, mw, x0, y0: ramp(pool_g(mh, mw, x0, y0), pool_stops) * 0.45
    pool_emi = lambda mh, mw, x0, y0: ramp(pool_g(mh, mw, x0, y0) * 0.78, pool_stops) * 0.62

    def pool_fn(vd):
        pts = []
        for k in range(180):
            t = 2 * math.pi * k / 180
            rx = 335 + 28 * math.sin(3 * t + 1) + 16 * math.sin(7 * t + 2) + 10 * math.sin(13 * t)
            ry = 40 + 7 * math.sin(5 * t + 0.5) + 4 * math.sin(11 * t)
            pts.append((pcx + rx * math.cos(t), pcy + ry * math.sin(t)))
        vd.poly(pts)
        vd.poly([(730, 646), (620, 668), (500, 686), (640, 664), (750, 636)])
        vd.poly([(1330, 650), (1470, 676), (1560, 690), (1450, 664), (1320, 640)])
    S(L, (440, 590, 1240, 130), pool_fn, color=pool_col, emi=pool_emi, hbase=-3.0, spec=0.5, brush=Brush(1.2, (24, 70), (1.6, 3), (0.0, 0.05), 0.25, 0.3, 61, hi=(1.2, 1.1, 1.0), lo=(0.7, 0.8, 1.0)))
    S(L, (960, 600, 160, 100), lambda vd: [vd.line([(1000, 608), (1022, 640), (1008, 664), (1036, 696)], w=3.2), vd.line([(1040, 640), (1070, 662), (1058, 690)], w=2.4)],
      color=(0.12, 0.01, 0.01), hadd=-1.5, alpha=0.8)

    # ---- muddy foreground rocks / banks ---------------------------------------------------------
    for (rx_, ry_, rw, rh) in [(1500, 735, 140, 22), (1730, 724, 170, 30), (1950, 735, 150, 34), (140, 738, 170, 30), (330, 756, 120, 20), (1180, 758, 160, 16), (800, 760, 120, 14)]:
        def blob(vd, rx_=rx_, ry_=ry_, rw=rw, rh=rh):
            for k in range(8):
                vd.ellipse(rx_ + rnd.uniform(-0.55, 0.55) * rw, ry_ + rnd.uniform(-0.3, 0.3) * rh, rw * rnd.uniform(0.4, 0.8), rh * rnd.uniform(0.6, 1.0))
        S(L, (rx_ - rw * 1.5, ry_ - rh * 2, rw * 3, rh * 4), blob, color=(0.20, 0.13, 0.13), relief=rh * 0.8, rsize=int(rh * 3) | 1, hbase=2.0, spec=0.06,
          brush=Brush(1.7, (12, 34), (3, 6), (0.0, 0.3), 0.32, 1.1, rx_))
    S(L, (1980, 650, 60, 60), lambda vd: [vd.ellipse(2006, 690, 22, 15), vd.ellipse(2010, 678, 15, 14)], color=(0.34, 0.37, 0.28), relief=9, rsize=21, hbase=2.0, spec=0.1,
      brush=Brush(1.4, (6, 14), (2, 3), (0.2, 1.0), 0.35, 0.7, 4))

    # ---- spider-lily bushes ----------------------------------------------------------------------
    for (bcx, bcy, brx, bry, nf) in [(62, 648, 96, 46, 60), (1996, 616, 80, 42, 48), (1722, 650, 40, 22, 14)]:
        def bush(vd, bcx=bcx, bcy=bcy, brx=brx, bry=bry):
            vd.ellipse(bcx, bcy, brx, bry)
            for _ in range(int(brx / 4)):
                x = bcx + rnd.uniform(-brx, brx)
                h_ = rnd.uniform(18, 40)
                vd.poly([(x - 3, bcy), (x + rnd.uniform(-8, 8), bcy - bry - h_ * 0.4), (x + 3, bcy)])
        S(L, (bcx - brx - 20, bcy - bry - 60, 2 * brx + 40, 2 * bry + 90), bush, color=vgrad((0.10, 0.28, 0.12), (0.02, 0.07, 0.05)), relief=14, rsize=41, spec=0.1,
          brush=Brush(1.8, (8, 18), (1.6, 3), (math.pi / 2, 0.5), 0.35, 1.0, bcx))
        S(L, (bcx - brx - 30, bcy - bry - 60, 2 * brx + 60, 2 * bry + 90), flowers_fn(bcx, bcy - 6, brx * 0.9, bry * 0.9, nf, rnd),
          color=(0.92, 0.07, 0.09), emi=(0.34, 0.01, 0.02), relief=1.6, spec=0.5, hbase=2.0)

    # ---- foreground dark blades (framing) ---------------------------------------------------------
    for (a, b) in [(0, 360), (1700, FW)]:
        S(L, (a, 690, b - a, 90), grass_fn(a, b, lambda x: 776, 30, 84, rnd, 4.0), color=vgrad((0.04, 0.09, 0.07), (0.006, 0.012, 0.014)), relief=1.2, spec=0.1)

    # ======================= shading + post =======================
    pe = lum(L.emi)
    gmask = ndi.gaussian_filter(pe, 80)
    gmask = np.clip(gmask / max(gmask.max(), 1e-6) * 1.7, 0, 1).astype(F32)
    lights = [dict(dir=(-0.45, -0.55, 0.70), col=(0.62, 0.55, 0.95), wrap=0.35, gain=0.95),
              dict(dir=(0.80, -0.20, 0.55), col=(1.0, 0.72, 0.36), wrap=0.15, gain=0.85),
              dict(dir=(0.0, 0.85, 0.45), col=(1.0, 0.36, 0.08), wrap=0.2, gain=1.7, mask=gmask)]
    col, nrm = L.shade(lights, amb_sky=(0.27, 0.22, 0.44), amb_ground=(0.11, 0.08, 0.12), ao=1.0, ao_sigma=6, spec_power=30)
    # radiosity glow of the pool onto the surroundings and halo
    pool_zone = np.zeros((FH, FW, 1), F32)
    pool_zone[585:730, 430:1690] = 1.0
    glow = glow_field(L.emi * pool_zone, (10, 36, 100), (0.55, 0.45, 0.35)) * 0.40
    glow += glow_field(L.emi * (1 - pool_zone), (3, 9), (0.6, 0.4)) * 0.5
    col = col + L.rgb * gmask[..., None] * np.array([0.30, 0.09, 0.015], F32) * 0.6
    col, a = glow_over(col, np.clip(L.a, 0, 1), glow)
    col = tonemap(grade(col, sat=1.10, contrast=1.08))
    col = np.clip(grain(col, 0.010, 9, 0.015), 0, 1)
    save_rgba(os.path.join(out_dir, 'stage1_layer1_foreground.png'), col, a)
    export_passes(L, nrm, dev_dir, 'stage1_layer1_foreground')
    return col, a


if __name__ == '__main__':
    out = sys.argv[1] if len(sys.argv) > 1 else '/tmp/out/assets'
    dev = sys.argv[2] if len(sys.argv) > 2 else '/tmp/out/dev'
    build_fg(out, dev)
    print('fg done')
