#!/usr/bin/env python3
"""Vector shape generators shared by the stage builders (trees, foliage, grass, skulls, bones...)."""
import math

import numpy as np

from stagelib import lerp_list


def twig(vd, x, y, ang, length, w, depth, rnd, curl=0.0, tuft=True, split=(2, 3), tip_w=0.55):
    """Recursive, gnarled branch with tapering width; ends in a small sprig tuft."""
    n = max(3, int(length / 13))
    pts = [(x, y)]
    a = ang
    for _ in range(n):
        a += rnd.gauss(0, 0.20) + curl
        x += math.cos(a) * length / n
        y += math.sin(a) * length / n
        pts.append((x, y))
    ws = lerp_list([w, max(w * tip_w, 1.2)], len(pts))
    vd.stroke(pts, ws)
    if depth > 0:
        for _ in range(rnd.randint(*split)):
            k = rnd.randint(max(1, len(pts) // 4), len(pts) - 1)
            px, py = pts[k]
            side = rnd.choice([-1, 1])
            twig(vd, px, py, a + side * rnd.uniform(0.45, 1.0), length * rnd.uniform(0.42, 0.68),
                 max(ws[k] * 0.62, 1.3), depth - 1, rnd, curl, tuft, split, tip_w)
    elif tuft:
        for _ in range(rnd.randint(4, 6)):
            ta = a + rnd.uniform(-1.1, 1.1)
            tl = rnd.uniform(7, 15)
            vd.line([(x, y), (x + math.cos(ta) * tl, y + math.sin(ta) * tl)], w=1.5)


def pine_fn(x, base, hgt, wid, rnd):
    """Layered conifer silhouette with jagged tier hems."""
    def fn(vd):
        vd.line([(x, base + hgt * 0.05), (x, base - hgt)], w=max(2.0, hgt * 0.03))
        tiers = max(5, int(hgt / 16))
        for i in range(tiers):
            f = i / (tiers - 1)
            yt = base - hgt + hgt * 0.78 * f
            th = hgt * (0.20 + 0.12 * f)
            half = wid * (0.16 + 0.84 * f ** 0.85) * rnd.uniform(0.88, 1.1)
            yb = yt + th
            pts = [(x, yt), (x - half * 0.5, yt + th * 0.5)]
            m = 5 + int(6 * f)
            for j in range(m + 1):
                u = j / m
                pts.append((x - half + 2 * half * u, yb - (0.0 if j % 2 == 0 else th * 0.2) + rnd.uniform(-1.2, 1.2)))
            pts.append((x + half * 0.5, yt + th * 0.5))
            vd.poly(pts)
    return fn


def pad_fn(cx, cy, rx, ry, rnd, drips=0, drip_len=(20, 70)):
    """Niwaki 'cloud pad' of foliage: lobed top, flatter hanging bottom, optional hanging strands."""
    def fn(vd):
        vd.ellipse(cx, cy - ry * 0.1, rx * 0.95, ry * 0.7)
        n = int(rx / 9) + 6
        for k in range(n):
            t = math.pi + math.pi * (k + rnd.uniform(-0.3, 0.3)) / (n - 1)
            px = cx + rx * 0.9 * math.cos(t)
            py = cy - ry * 0.1 + ry * 0.72 * math.sin(t)
            vd.ellipse(px, py, rnd.uniform(9, 20), rnd.uniform(7, 14), rot=rnd.uniform(-0.5, 0.5))
        for k in range(n // 2):
            u = rnd.uniform(-0.9, 0.9)
            vd.ellipse(cx + u * rx, cy + ry * 0.38 * (1 - 0.5 * u * u), rnd.uniform(8, 17), rnd.uniform(5, 10))
        for _ in range(drips):
            u = rnd.uniform(-0.85, 0.85)
            x0, y0 = cx + u * rx, cy + ry * 0.4
            L = rnd.uniform(*drip_len)
            vd.stroke([(x0, y0), (x0 + rnd.uniform(-3, 3), y0 + L * 0.5), (x0 + rnd.uniform(-5, 5), y0 + L)], [5, 3, 1])
    return fn


def grass_fn(x0, x1, base_fn, hmin, hmax, rnd, step=3.0):
    def fn(vd):
        x = x0
        while x < x1:
            b = base_fn(x) + rnd.uniform(-2, 6)
            h = rnd.uniform(hmin, hmax)
            lean = rnd.uniform(-h * 0.35, h * 0.35)
            w = rnd.uniform(1.6, 3.6)
            vd.poly([(x - w, b), (x + lean * 0.6, b - h * 0.6), (x + lean, b - h), (x + lean * 0.6 + w * 0.4, b - h * 0.6), (x + w, b)])
            x += rnd.uniform(step * 0.4, step * 1.3)
    return fn


def skull_bone_fn(cx, cy, r, rot):
    c, s = math.cos(rot), math.sin(rot)

    def T(u, v):
        return cx + u * c - v * s, cy + u * s + v * c

    def fn(vd):
        x, y = T(0, -0.08 * r)
        vd.ellipse(x, y, r * 0.95, r * 0.86, rot=rot)
        x, y = T(0, 0.66 * r)
        vd.ellipse(x, y, r * 0.55, r * 0.36, rot=rot)
        x, y = T(0, 0.38 * r)
        vd.ellipse(x, y, r * 0.7, r * 0.4, rot=rot)
    return fn


def skull_holes_fn(cx, cy, r, rot):
    c, s = math.cos(rot), math.sin(rot)

    def T(u, v):
        return cx + u * c - v * s, cy + u * s + v * c

    def fn(vd):
        for sx in (-1, 1):
            x, y = T(sx * 0.38 * r, 0.02 * r)
            vd.ellipse(x, y, r * 0.27, r * 0.24, rot=rot + sx * 0.25)
        vd.poly([T(0, 0.14 * r), T(-0.12 * r, 0.42 * r), T(0.12 * r, 0.42 * r)])
        for k in range(-3, 4):  # tooth gaps
            vd.line([T(k * 0.14 * r, 0.52 * r), T(k * 0.14 * r, 0.68 * r)], w=max(0.6, r * 0.05))
    return fn


def bone_fn(x0, y0, x1, y1, w):
    def fn(vd):
        vd.stroke([(x0, y0), (x1, y1)], [w, w])
        for (x, y) in ((x0, y0), (x1, y1)):
            dx, dy = (x1 - x0), (y1 - y0)
            l = math.hypot(dx, dy) + 1e-6
            nx, ny = -dy / l, dx / l
            vd.circle(x + nx * w * 0.5, y + ny * w * 0.5, w * 0.72)
            vd.circle(x - nx * w * 0.5, y - ny * w * 0.5, w * 0.72)
    return fn


def willow_strand(vd, x, y, length, rnd, sway=1.0, w0=6.0, leaf=(7, 13)):
    n = max(4, int(length / 8))
    pts = []
    ph = rnd.uniform(0, 6.28)
    for i in range(n + 1):
        t = i / n
        pts.append((x + sway * math.sin(t * 2.4 + ph) * t * 15, y + length * t))
    vd.stroke(pts, lerp_list([w0, 1.4], len(pts)))
    for i in range(2, n + 1):
        px, py = pts[i]
        ln = rnd.uniform(*leaf) * (1 - 0.45 * i / n)
        for side in (-1, 1):
            vd.line([(px, py), (px + side * ln * 0.55, py + ln)], w=2.0)
