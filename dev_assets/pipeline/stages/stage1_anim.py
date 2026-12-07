#!/usr/bin/env python3
"""
STAGE 1 - animated part: hanging corpse swinging on the gallows limb + a crow on the skull heap.
8-frame seamless loop (pendulum with lagging body + slow twist, crow head-bob and wing flutter).
Rendered with the same toon pipeline (3D-ish relief -> normals -> lights) as the foreground.
"""
import json
import math
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stagelib import *  # noqa
from stage1_fg import ROPE_ANCHOR

FRAME = dict(x=790, y=285, w=460, h=230)
NFRAMES = 8


def rot(p, a, c=(0.0, 0.0)):
    x, y = p[0] - c[0], p[1] - c[1]
    ca, sa = math.cos(a), math.sin(a)
    return (c[0] + x * ca - y * sa, c[1] + x * sa + y * ca)


def render_frame(k, rnd_seed=4):
    rnd = random.Random(rnd_seed)  # same rag layout every frame
    ph = 2 * math.pi * k / NFRAMES
    th = 0.115 * math.sin(ph)                     # rope swing
    thb = th + 0.07 * math.sin(ph - 0.9)          # body lags behind the rope
    tw = 0.90 + 0.10 * math.cos(ph * 2 + 0.6)     # slow twist = apparent width change
    ax, ay = ROPE_ANCHOR
    fx, fy, fw, fh = FRAME['x'], FRAME['y'], FRAME['w'], FRAME['h']
    L = Layer(fw, fh)
    neck_rel = (0.0, 40.0)
    pn = rot(neck_rel, th)

    def W(p):  # body-space point (relative to anchor) -> world coords
        q = (p[0] * tw, p[1])
        r = rot(q, thb, neck_rel)
        # translate so that neck_rel maps to rotated neck position pn
        return (ax + pn[0] + (r[0] - neck_rel[0]), ay + pn[1] + (r[1] - neck_rel[1]))

    def S(fn, **kw):
        m, _, _ = shape(fx, fy, fw, fh, fn)
        L.stamp(m, 0, 0, **kw)

    # hair (behind head)
    def hair(vd):
        vd.ellipse(*W((2, 50)), 13 * tw, 14, rot=thb)
        for i in range(7):
            x0 = -9 + i * 3.2
            vd.stroke([W((x0, 56)), W((x0 + rnd.uniform(-4, 4), 76)), W((x0 + rnd.uniform(-6, 6), 98 + rnd.uniform(0, 10)))], [3.2, 2.2, 1.0])
    S(hair, color=(0.045, 0.035, 0.05), relief=3.0, rsize=15, spec=0.25)
    # arms hanging
    def arms(vd):
        for sx in (-1, 1):
            vd.stroke([W((sx * 15, 72)), W((sx * 19, 98)), W((sx * 17, 124))], [9, 7.5, 6])
    S(arms, color=vgrad((0.30, 0.24, 0.18), (0.45, 0.40, 0.32)), relief=3.6, rsize=11, spec=0.12)
    # legs + feet
    def legs(vd):
        for sx in (-1, 1):
            vd.stroke([W((sx * 7, 136)), W((sx * 8.5, 164)), W((sx * 7.5, 186))], [13, 10, 8])
            vd.poly([W((sx * 7.5 - 5, 184)), W((sx * 7.5 + 5, 184)), W((sx * 7.5 + 4, 198)), W((sx * 7.5 - 4, 198))])
    S(legs, color=vgrad((0.20, 0.16, 0.12), (0.46, 0.41, 0.33), 136 + ay - fy, 198 + ay - fy), relief=4.5, rsize=13, spec=0.1)
    # robe / torso
    def robe(vd):
        hem = []
        for i in range(9):
            u = i / 8
            hem.append(W((-19 + 38 * u, 150 + (6 if i % 2 else 0) + rnd.uniform(-2, 3))))
        vd.poly([W((-14, 64)), W((14, 64)), W((17, 76)), W((20, 110)), *hem[::-1][:0], W((20, 150)), *hem[::-1], W((-20, 150)), W((-20, 110)), W((-17, 76))])
    S(robe, color=vgrad((0.27, 0.21, 0.15), (0.12, 0.09, 0.075), 64 + ay - fy, 154 + ay - fy), relief=9, rsize=25, spec=0.1,
      brush=Brush(1.8, (5, 12), (1.5, 2.6), (math.pi / 2 + thb, 0.25), 0.35, 0.8, 12))
    def wraps(vd):
        for y in (82, 96, 110, 126, 140):
            vd.line([W((-17, y + rnd.uniform(-2, 2))), W((17, y + rnd.uniform(-3, 3)))], w=2.3)
        vd.line([W((-10, 70)), W((12, 100)), W((-9, 130))], w=1.8)
    S(wraps, color=(0.07, 0.055, 0.05), hadd=-0.8, alpha=0.85)
    # head + noose
    S(lambda vd: vd.ellipse(*W((0, 52)), 11.5 * tw, 13, rot=thb - 0.22), color=vgrad((0.56, 0.52, 0.42), (0.34, 0.31, 0.26)), relief=7, rsize=21, spec=0.18)
    S(lambda vd: (vd.stroke([(ax, ay), (ax + pn[0], ay + pn[1] - 2)], [3.2, 2.6]), vd.ellipse(*W((0, 40)), 9 * tw, 4.5, rot=thb)), color=(0.36, 0.26, 0.14), relief=1.8, spec=0.1,
      brush=Brush(1.2, (3, 6), (1, 1.6), (0.9, 0.3), 0.3, 0.4, 3))
    # ---- crow on the heap (faces the corpse), flutters in frames 3..6 ----------------------------
    cx, cy = 1132, 476
    wing = [0.0, 0.05, 0.25, 0.85, 1.25, 0.70, 0.15, 0.0][k]
    bob = [0, -1, -2, -1, 0, 1, 1, 0][k]
    hd = [0.0, 0.1, 0.25, 0.1, -0.1, -0.2, -0.1, 0.0][k]

    def crow(vd):
        by = cy + bob
        vd.ellipse(cx, by - 15, 17, 9.5, rot=-0.45)                     # body
        vd.poly([(cx + 10, by - 12), (cx + 38, by - 3), (cx + 36, by + 4), (cx + 10, by - 4)])  # tail
        hx, hy = cx - 16, by - 27 + hd * 3
        vd.circle(hx, hy, 6.6)                                          # head
        vd.poly([(hx - 5, hy - 2), (hx - 17, hy + 1 + hd * 2), (hx - 5, hy + 3.5)])  # beak
        for lx in (-3, 4):
            vd.line([(cx + lx, by - 7), (cx + lx - 1, by + 1)], w=1.8)
        # wing: folded -> raised fan of primaries
        sx_, sy_ = cx - 2, by - 21
        for i in range(7):
            a = math.pi * 0.78 - wing * 1.45 - i * 0.045 * (1 + wing)
            ln = 26 + i * 2.2 - wing * 3
            vd.stroke([(sx_, sy_), (sx_ + math.cos(a) * ln * 0.55 + 0, sy_ - math.sin(a) * ln * 0.55 * (0.4 + wing)),
                       (sx_ + math.cos(a) * ln, sy_ - math.sin(a) * ln * (0.25 + 0.75 * wing))], [7.5, 5.5, 2.2])
    S(crow, color=vgrad((0.10, 0.11, 0.19), (0.025, 0.025, 0.045)), relief=5.5, rsize=17, spec=0.75)
    S(lambda vd: vd.circle(cx - 17, cy + bob - 28 + hd * 3, 1.5), color=(1.0, 0.45, 0.1), emi=(0.9, 0.3, 0.05), hadd=-0.3)
    S(lambda vd: vd.poly([(cx - 21, cy + bob - 27 + hd * 3), (cx - 33, cy + bob - 26 + hd * 5), (cx - 21, cy + bob - 24 + hd * 3)]), color=(0.20, 0.17, 0.16), spec=0.3, hadd=0.6)

    # lights: same rig as the foreground + glow from the blood pool below
    gm = np.tile(np.linspace(0.1, 0.9, fh, dtype=F32)[:, None], (1, fw))
    lights = [dict(dir=(-0.45, -0.55, 0.70), col=(0.62, 0.55, 0.95), wrap=0.35, gain=0.95),
              dict(dir=(0.80, -0.20, 0.55), col=(1.0, 0.72, 0.36), wrap=0.15, gain=0.85),
              dict(dir=(0.0, 0.85, 0.45), col=(1.0, 0.36, 0.08), wrap=0.2, gain=0.6, mask=gm)]
    col, nrm = L.shade(lights, amb_sky=(0.27, 0.22, 0.44), amb_ground=(0.11, 0.08, 0.12), ao=0.8, ao_sigma=4, spec_power=30)
    col = tonemap(grade(col, sat=1.10, contrast=1.08))
    return col, np.clip(L.a, 0, 1)


def build_anim(out_dir, dev_dir=None):
    cols, rows = 4, 2
    fw, fh = FRAME['w'], FRAME['h']
    sheet = np.zeros((rows * fh, cols * fw, 3), F32)
    alpha = np.zeros((rows * fh, cols * fw), F32)
    for k in range(NFRAMES):
        c, a = render_frame(k)
        r_, c_ = divmod(k, cols)
        sheet[r_ * fh:(r_ + 1) * fh, c_ * fw:(c_ + 1) * fw] = c
        alpha[r_ * fh:(r_ + 1) * fh, c_ * fw:(c_ + 1) * fw] = a
    save_rgba(os.path.join(out_dir, 'stage1_anim_gallows_corpse_sheet.png'), sheet, alpha)
    meta = dict(file='stage1_anim_gallows_corpse_sheet.png', frame_w=fw, frame_h=fh, cols=cols, rows=rows, frames=NFRAMES,
                fps=9, loop=True, place_x=FRAME['x'], place_y=FRAME['y'], layer='stage1_layer1_foreground', rope_anchor=list(ROPE_ANCHOR))
    return meta


if __name__ == '__main__':
    out = sys.argv[1] if len(sys.argv) > 1 else '/tmp/out/assets'
    print(json.dumps(build_anim(out), indent=1))
