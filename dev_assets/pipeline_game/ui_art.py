#!/usr/bin/env python3
"""
KeY - GUI/HUD asset builder (v0.00.0.6)
=======================================
Generates every raster UI asset of the engine into assets/game/ui (internal 640x360 resolution; the
engine upscales the framebuffer x2, nearest neighbour).  See uikit.py for the technique.

Usage:  python3 dev_assets/pipeline_game/ui_art.py [group ...]      groups: fonts hud menu fx all
"""
import json
import math
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from uikit import *  # noqa

REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
DEVDIR = os.path.join(REPO, 'dev_assets', 'ui')
LAYOUT = {}


def new(w, h):
    return Layer(int(w * K), int(h * K))


def D(L):
    return Draw(L.w / K, L.h / K)


def pmask(L, pts):
    d = D(L)
    d.poly(pts)
    return d.result()


def erase_poly(L, pts):
    L.erase(pmask(L, pts), 0, 0)


def engrave(L, mask, depth=-1.0, color=None):
    L.carve(mask, 0, 0, depth * K, color)


def vine(d, x0, x1, y, amp=0.55, per=0.55, w=0.6):
    pts = [(x, y + amp * math.sin(x * per)) for x in np.arange(x0, x1, 0.8)]
    d.line(pts, w)


# ==============================================================================================
# fonts
# ==============================================================================================
def build_fonts():
    cs = ''.join(chr(c) for c in range(32, 127))
    CIN = os.path.join(HERE, '..', 'fonts', 'Cinzel[wght].ttf')
    OSW = os.path.join(HERE, '..', 'fonts', 'Oswald[wght].ttf')
    meta = {}
    gold_hi = [(0.0, (1.0, 0.97, 0.75)), (0.28, (1.0, 0.80, 0.30)), (0.52, (0.80, 0.45, 0.10)),
               (0.66, (0.55, 0.26, 0.06)), (0.85, (1.0, 0.78, 0.34)), (1.0, (0.85, 0.55, 0.18))]
    cream = [(0.0, (1.0, 1.0, 0.95)), (0.35, (1.0, 0.92, 0.6)), (0.6, (0.95, 0.6, 0.2)), (1.0, (0.8, 0.35, 0.1))]
    silver_red = [(0.0, (1.0, 1.0, 1.0)), (0.4, (0.80, 0.86, 0.98)), (0.58, (0.40, 0.46, 0.62)), (1.0, (0.85, 0.9, 1.0))]
    meta['banner'] = make_font('banner', CIN, 900, 40, cs, dict(
        kind='relief', stops=gold_hi, outline_col=(0.30, 0.03, 0.05), outline=1.6, relief=3.0, rsize=8, pad=3,
        shadow=1.6, emi=(0.10, 0.03, 0.0)))
    meta['title'] = make_font('title', CIN, 800, 15, cs, dict(
        kind='relief', stops=gold_hi, outline_col=(0.16, 0.02, 0.04), outline=1.0, relief=1.4, rsize=5, pad=2,
        shadow=1.0))
    meta['timer'] = make_font('timer', CIN, 900, 27, '0123456789', dict(
        kind='relief', stops=cream, outline_col=(0.28, 0.03, 0.03), outline=1.3, relief=2.4, rsize=7, pad=2,
        shadow=1.0, emi=(0.15, 0.05, 0.0), glow=0.5))
    meta['combo'] = make_font('combo', CIN, 900, 26, cs, dict(
        kind='relief', stops=silver_red, outline_col=(0.45, 0.02, 0.05), outline=1.5, relief=2.2, rsize=7, pad=3,
        shadow=1.4))
    meta['vs'] = make_font('vs', CIN, 900, 70, 'VS', dict(
        kind='relief', stops=gold_hi, outline_col=(0.35, 0.02, 0.04), outline=2.0, relief=4.5, rsize=12, pad=6,
        shadow=2.0, emi=(0.25, 0.06, 0.0), glow=0.9))
    ui = {
        'white': ((1.0, 1.0, 1.0), (0.78, 0.84, 0.98)),
        'gold': ((1.0, 0.96, 0.62), (0.96, 0.60, 0.16)),
        'red': ((1.0, 0.60, 0.52), (0.88, 0.12, 0.12)),
        'cyan': ((0.82, 1.0, 1.0), (0.28, 0.72, 0.96)),
        'grey': ((0.72, 0.72, 0.78), (0.42, 0.42, 0.52)),
    }
    for k, (t, b) in ui.items():
        meta[f'ui_{k}'] = make_font(f'ui_{k}', OSW, 500, 12, cs, dict(kind='flat', top=t, bottom=b, outline=1.0, pad=2))
        meta[f'small_{k}'] = make_font(f'small_{k}', OSW, 500, 9, cs, dict(kind='flat', top=t, bottom=b, outline=0.9, pad=2))
    json.dump(meta, open(os.path.join(OUT, 'fonts.json'), 'w'), separators=(',', ':'))
    print('fonts ok')


# ==============================================================================================
# HUD
# ==============================================================================================
def fill_tex(w, h, stops, name, seed=3, stripes=0.12):
    W, H = w * K, h * K
    t = (np.arange(H, dtype=F32) + 0.5) / H
    col = ramp(t, stops)
    img = np.repeat(col[:, None, :], W, axis=1)
    r = np.random.default_rng(seed)
    nz = ndi.gaussian_filter(r.random((H, W)).astype(F32), (0.5 * K, 16 * K))
    nz = (nz - nz.mean()) / (nz.std() + 1e-6)
    img = img * (1 + 0.07 * nz[..., None])
    tt = np.repeat(t[:, None], W, axis=1)
    gloss = smoothstep(0.06, 0.30, tt) * (1 - smoothstep(0.30, 0.52, tt))
    img = img + gloss[..., None] * np.array([0.30, 0.28, 0.22], F32)
    img = img + (np.clip(1 - tt / 0.10, 0, 1) * 0.28)[..., None]
    xs = (np.arange(W, dtype=F32) / K)[None, :]
    ys = (np.arange(H, dtype=F32) / K)[:, None]
    diag = np.sin((xs + ys * 1.5) * 0.62)
    img = img + (smoothstep(0.82, 1.0, diag) * stripes * (0.4 + gloss))[..., None]
    img = img * (1 - 0.40 * smoothstep(0.80, 1.0, tt))[..., None]
    img = np.clip(img, 0, 1.2)
    save_img(downscale_rgba(tonemap(img, 0.9), np.ones((H, W), F32)), name)


def bar_frame(name, w, h, win, rim=GOLD, lacq=LACQUER_R, tr=10, ticks=0, jewel_col=(1.0, 0.18, 0.16), seed=3):
    L = new(w, h)
    outer = chamfer(0, 0, w, h, tl=6, tr=tr, br=3, bl=6)
    stamp_metal(L, pmask(L, outer), rim, 0, h, relief=2.4, rsize=10, seed=seed)
    inner = chamfer(2.7, 2.7, w - 2.7, h - 2.7, tl=3.5, tr=max(tr - 3, 0), br=1.5, bl=3.5)
    stamp_metal(L, pmask(L, inner), lacq, 0, h, relief=1.2, rsize=8, spec=0.55, seed=seed + 1, amp=0.12)
    x0, y0, x1, y1 = win
    ring = chamfer(x0 - 1.5, y0 - 1.5, x1 + 1.5, y1 + 1.5, tr=6)
    stamp_metal(L, pmask(L, ring), rim, y0 - 2, y1 + 2, relief=1.1, rsize=5, seed=seed + 2)
    erase_poly(L, chamfer(x0, y0, x1, y1, tr=5))
    d = D(L)
    vine(d, x0 + 6, w - tr - 6, 1.5 + (y0 - 1.5) / 2 - 0.2, 0.5, 0.6, 0.55)
    vine(d, x0 + 6, w - 12, (y1 + 1.5 + h - 1.8) / 2, 0.45, 0.6, 0.55)
    stamp_metal(L, d.result(), rim, 0, h, relief=0.5, rsize=3, seed=seed + 3, amp=0.1)
    d = D(L)
    for i in range(1, ticks):
        x = x0 + (x1 - x0) * i / ticks
        d.poly([(x - 1.6, y0 - 1.6), (x + 1.6, y0 - 1.6), (x, y0 + 0.3)])
        d.poly([(x - 1.6, y1 + 1.6), (x + 1.6, y1 + 1.6), (x, y1 - 0.3)])
    if ticks:
        stamp_metal(L, d.result(), rim, 0, h, relief=1.0, rsize=3, seed=seed + 9)
    # left end boss + rivets
    d = D(L)
    d.circle(5.2, h / 2, 3.6)
    stamp_metal(L, d.result(), rim, 2, h - 2, relief=2.6, rsize=7, spec=1.0, seed=seed + 4)
    jewel(L, 5.2, h / 2, 1.7, jewel_col, 0.7)
    for (rx, ry) in ((3.2, 2.2), (3.2, h - 2.2), (w - tr - 1, 1.6), (w - 3, h - 1.8)):
        rivet(L, rx, ry, 0.9, rim)
    jewel(L, w - 4.2, h * 0.62, 1.6, jewel_col, 0.7)
    save_layer(L, name + '.png', glow=0.5)
    dev_passes(L, name, DEVDIR)


def medallion(name, size=46, ring=GOLD, jew=(1.0, 0.2, 0.15), portrait=None, seed=11, hole=17.0):
    L = new(size, size)
    c = size / 2
    d = D(L)
    d.circle(c, c, size / 2 - 0.4)
    stamp_metal(L, d.result(), ring, 0, size, relief=3.2, rsize=14, seed=seed)
    # petal points at the cardinal directions (vector work)
    d = D(L)
    for a in range(8):
        ang = math.radians(a * 45 + 22.5)
        r0, r1 = size / 2 - 3.2, size / 2 + 0.2
        w = 0.17
        d.poly([(c + r0 * math.cos(ang - w), c + r0 * math.sin(ang - w)), (c + r1 * math.cos(ang), c + r1 * math.sin(ang)),
                (c + r0 * math.cos(ang + w), c + r0 * math.sin(ang + w))])
    stamp_metal(L, d.result(), ring, 0, size, relief=1.4, rsize=4, seed=seed + 1)
    d = D(L)
    d.circle(c, c, hole + 3.2)
    stamp_metal(L, d.result(), LACQUER_R, 0, size, relief=1.0, rsize=6, spec=0.5, seed=seed + 2, amp=0.1)
    d = D(L)
    d.circle(c, c, hole + 1.6)
    stamp_metal(L, d.result(), ring, c - hole, c + hole, relief=1.3, rsize=4, seed=seed + 3)
    d = D(L)
    d.circle(c, c, hole)
    L.erase(d.result(), 0, 0)
    for a in range(8):
        ang = math.radians(a * 45)
        rivet(L, c + (size / 2 - 2.7) * math.cos(ang), c + (size / 2 - 2.7) * math.sin(ang), 0.8, ring)
    jewel(L, c, size - 2.8, 1.7, jew, 0.8)
    jewel(L, c, 2.8, 1.5, jew, 0.8)
    col, a = finish(L, glow=0.5)
    fr = downscale_rgba(col, a)
    if portrait is not None:
        pm = Image.open(portrait).convert('RGBA').resize((int(hole * 2) + 2, int(hole * 2) + 2), Image.LANCZOS)
        base = Image.new('RGBA', (size, size), (0, 0, 0, 0))
        mk = Image.new('L', (size * 4, size * 4), 0)
        from PIL import ImageDraw
        ImageDraw.Draw(mk).ellipse([(c - hole + 0.5) * 4, (c - hole + 0.5) * 4, (c + hole - 0.5) * 4, (c + hole - 0.5) * 4], fill=255)
        mk = mk.resize((size, size), Image.LANCZOS)
        bg = Image.new('RGBA', (size, size), (20, 6, 10, 255))
        base.paste(bg, (0, 0), mk)
        pl = Image.new('RGBA', (size, size), (0, 0, 0, 0))
        pl.paste(pm, (int(c - hole - 1), int(c - hole - 1)))
        pr = Image.composite(pl, Image.new('RGBA', (size, size), (0, 0, 0, 0)), mk)
        base.alpha_composite(pr)
        # inner shade (digital post)
        arr = np.asarray(base, F32)
        yy, xx = np.mgrid[0:size, 0:size].astype(F32)
        dd = np.sqrt((xx - c) ** 2 + (yy - c) ** 2) / hole
        arr[..., :3] *= (1 - 0.35 * np.clip(dd - 0.55, 0, 1) ** 1.6)[..., None]
        base = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), 'RGBA')
        base.alpha_composite(fr)
        fr = base
    save_img(fr, name + '.png')


def timer_plaque(name='hud_timer', size=50):
    L = new(size, size)
    c = size / 2
    ch = size * 0.27
    oct_ = chamfer(0, 0, size, size, ch, ch, ch, ch)
    stamp_metal(L, pmask(L, oct_), GOLD, 0, size, relief=3.2, rsize=14, seed=21)
    inner = chamfer(3, 3, size - 3, size - 3, ch - 2, ch - 2, ch - 2, ch - 2)
    stamp_metal(L, pmask(L, inner), LACQUER_R, 0, size, relief=0.8, rsize=8, spec=0.6, seed=22, amp=0.1)
    # sunburst embossing (vector -> height)
    d = D(L)
    for i in range(24):
        a0 = math.radians(i * 15)
        a1 = math.radians(i * 15 + 6)
        d.poly([(c, c), (c + 22 * math.cos(a0), c + 22 * math.sin(a0)), (c + 22 * math.cos(a1), c + 22 * math.sin(a1))])
    engrave(L, d.result() * pmask(L, inner), 0.55, (0.30, 0.04, 0.05))
    ring = chamfer(6.2, 6.2, size - 6.2, size - 6.2, ch - 4, ch - 4, ch - 4, ch - 4)
    stamp_metal(L, pmask(L, ring), GOLD, 5, size - 5, relief=0.9, rsize=4, seed=23)
    inner2 = chamfer(7.6, 7.6, size - 7.6, size - 7.6, ch - 5, ch - 5, ch - 5, ch - 5)
    stamp_metal(L, pmask(L, inner2), [(0.0, (0.16, 0.02, 0.04)), (0.5, (0.07, 0.01, 0.03)), (1.0, (0.03, 0.0, 0.02))],
                0, size, relief=-0.8, rsize=8, spec=0.35, seed=24, amp=0.08)
    for (x, y) in ((ch * 0.6, ch * 0.6), (size - ch * 0.6, ch * 0.6), (ch * 0.6, size - ch * 0.6), (size - ch * 0.6, size - ch * 0.6)):
        rivet(L, x, y, 1.0)
    jewel(L, c, 2.6, 1.9, (1.0, 0.2, 0.15), 0.9)
    jewel(L, c, size - 2.6, 1.9, (1.0, 0.2, 0.15), 0.9)
    save_layer(L, name + '.png', glow=0.6)


def pip(name, full, size=16):
    L = new(size, size)
    c = size / 2
    pts = [(c, 0.4), (size - 0.4, c), (c, size - 0.4), (0.4, c)]
    stamp_metal(L, pmask(L, pts), GOLD, 0, size, relief=2.6, rsize=9, seed=31)
    pts2 = [(c, 3.0), (size - 3.0, c), (c, size - 3.0), (3.0, c)]
    if full:
        stamp_metal(L, pmask(L, pts2), LACQUER_R, 0, size, relief=0.4, rsize=4, seed=32)
        jewel(L, c, c, 3.5, (1.0, 0.22, 0.12), 1.1)
    else:
        stamp_metal(L, pmask(L, pts2), LACQUER_K, 0, size, relief=-1.0, rsize=6, spec=0.3, seed=32)
    save_layer(L, name + '.png', glow=0.9 if full else 0.0)


def nameplate(name, w=132, h=15, lacq=LACQUER_R, jew=(1.0, 0.2, 0.15), rim=GOLD):
    L = new(w, h)
    stamp_metal(L, pmask(L, chamfer(0, 0, w, h, tl=0, tr=7, br=0, bl=3)), rim, 0, h, relief=1.8, rsize=7, seed=41)
    stamp_metal(L, pmask(L, chamfer(1.6, 1.6, w - 1.6, h - 1.6, tl=0, tr=5.5, br=0, bl=2)), lacq, 0, h,
                relief=0.8, rsize=6, spec=0.5, seed=42, amp=0.1)
    d = D(L)
    vine(d, 6, w - 14, h - 2.4, 0.4, 0.7, 0.5)
    stamp_metal(L, d.result(), rim, 0, h, relief=0.4, rsize=3, seed=43, amp=0.05)
    jewel(L, w - 6, h / 2, 1.5, jew, 0.8)
    save_layer(L, name + '.png', glow=0.4)


def build_hud():
    portraits = {}
    gdir = os.path.join(REPO, 'assets', 'game', 'characters')
    for cid in os.listdir(gdir):
        portraits[cid] = os.path.join(gdir, cid, 'portrait_head.png')
    win = (12, 6, 243, 18)
    bar_frame('hud_bar_frame', 252, 24, win, tr=10, ticks=0)
    LAYOUT['bar'] = {'size': [252, 24], 'win': [12, 6, 231, 12]}
    ww, wh = 231, 12
    fill_tex(ww, wh, [(0.0, (1.0, 0.95, 0.55)), (0.35, (1.0, 0.72, 0.12)), (0.7, (0.86, 0.38, 0.05)), (1.0, (0.50, 0.14, 0.02))],
             'hud_fill_hp.png', 3)
    fill_tex(ww, wh, [(0.0, (1.0, 0.7, 0.62)), (0.35, (1.0, 0.22, 0.14)), (0.7, (0.75, 0.07, 0.08)), (1.0, (0.36, 0.02, 0.06))],
             'hud_fill_low.png', 4)
    fill_tex(ww, wh, [(0.0, (1.0, 1.0, 0.95)), (0.4, (1.0, 0.90, 0.78)), (1.0, (0.85, 0.4, 0.3))], 'hud_fill_trail.png', 5, 0.0)
    fill_tex(ww, wh, [(0.0, (0.35, 0.05, 0.08)), (0.5, (0.12, 0.01, 0.04)), (1.0, (0.05, 0.0, 0.02))], 'hud_bar_back.png', 6, 0.04)
    # super meter
    mwin = (12, 5, 187, 13)
    bar_frame('hud_meter_frame', 198, 17, mwin, rim=SILVER, lacq=LACQUER_B, tr=7, ticks=3, jewel_col=(0.3, 0.7, 1.0), seed=51)
    LAYOUT['meter'] = {'size': [198, 17], 'win': [12, 5, 175, 8]}
    fill_tex(175, 8, [(0.0, (0.85, 1.0, 1.0)), (0.35, (0.25, 0.80, 1.0)), (0.7, (0.30, 0.35, 0.95)), (1.0, (0.16, 0.10, 0.50))], 'hud_meter_fill.png', 7)
    fill_tex(175, 8, [(0.0, (1.0, 1.0, 0.9)), (0.35, (1.0, 0.85, 0.35)), (0.7, (1.0, 0.45, 0.15)), (1.0, (0.7, 0.15, 0.1))], 'hud_meter_max.png', 8, 0.25)
    fill_tex(175, 8, [(0.0, (0.10, 0.12, 0.30)), (0.5, (0.04, 0.05, 0.16)), (1.0, (0.02, 0.02, 0.08))], 'hud_meter_back.png', 9, 0.03)
    for cid, p in portraits.items():
        medallion(f'hud_portrait_{cid}', 46, portrait=p, jew=(1.0, 0.2, 0.15))
    medallion('hud_medallion_empty', 46)
    timer_plaque()
    pip('hud_pip_empty', False)
    pip('hud_pip_full', True)
    nameplate('hud_name_p1')
    nameplate('hud_name_p2', lacq=LACQUER_B, jew=(0.3, 0.7, 1.0), rim=SILVER)
    # shadow blob
    W, H = 96, 20
    yy, xx = np.mgrid[0:H, 0:W].astype(F32)
    dd = np.sqrt(((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2)
    a = np.clip(1 - dd, 0, 1) ** 0.9 * 0.55
    arr = np.dstack([np.zeros((H, W, 3), np.uint8), (a * 255).astype(np.uint8)])
    save_img(Image.fromarray(arr, 'RGBA'), 'shadow.png')
    # screen vignette
    W, H = 640, 360
    yy, xx = np.mgrid[0:H, 0:W].astype(F32)
    dd = np.sqrt(((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2) / 1.414
    a = np.clip((dd - 0.45) / 0.55, 0, 1) ** 1.8 * 0.55
    arr = np.dstack([np.zeros((H, W, 3), np.uint8), (a * 255).astype(np.uint8)])
    save_img(Image.fromarray(arr, 'RGBA'), 'vignette.png')
    print('hud ok')


# ==============================================================================================
# menus
# ==============================================================================================
def panel9(name, size=64, border=16, rim=GOLD, lacq=LACQUER_K, seed=61):
    L = new(size, size)
    stamp_metal(L, pmask(L, chamfer(0, 0, size, size, 9, 9, 9, 9)), rim, 0, size, relief=2.2, rsize=10, seed=seed)
    stamp_metal(L, pmask(L, chamfer(2, 2, size - 2, size - 2, 7.5, 7.5, 7.5, 7.5)), lacq, 0, size, relief=0.6, rsize=8, spec=0.3,
                seed=seed + 1, amp=0.1)
    stamp_metal(L, pmask(L, chamfer(5, 5, size - 5, size - 5, 5, 5, 5, 5)), rim, 0, size, relief=0.7, rsize=3, seed=seed + 2)
    stamp_metal(L, pmask(L, chamfer(6.2, 6.2, size - 6.2, size - 6.2, 4, 4, 4, 4)), lacq, 0, size, relief=-0.6, rsize=6, spec=0.2,
                seed=seed + 3, amp=0.08)
    d = D(L)
    for sx, sy in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
        ox = 0 if sx > 0 else size
        oy = 0 if sy > 0 else size
        d.poly([(ox + sx * 3, oy + sy * 3), (ox + sx * 15, oy + sy * 3), (ox + sx * 15, oy + sy * 5.2), (ox + sx * 5.2, oy + sy * 5.2),
                (ox + sx * 5.2, oy + sy * 15), (ox + sx * 3, oy + sy * 15)])
    stamp_metal(L, d.result(), rim, 0, size, relief=1.4, rsize=4, seed=seed + 4)
    for sx, sy in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
        jewel(L, (4.4 if sx > 0 else size - 4.4), (4.4 if sy > 0 else size - 4.4), 1.5, (1.0, 0.2, 0.15), 0.7)
    col, a = finish(L, glow=0.3)
    a = a * 0.94
    save_img(downscale_rgba(col, a), name + '.png')


def button(name, selected, w=168, h=24):
    L = new(w, h)
    rim = GOLD
    stamp_metal(L, pmask(L, chamfer(0, 0, w, h, 7, 7, 7, 7)), rim if selected else SILVER, 0, h, relief=2.0, rsize=9, seed=71)
    lac = [(0.0, (0.55, 0.08, 0.10)), (0.5, (0.28, 0.03, 0.06)), (1.0, (0.14, 0.01, 0.04))] if selected else LACQUER_K
    stamp_metal(L, pmask(L, chamfer(1.8, 1.8, w - 1.8, h - 1.8, 5.5, 5.5, 5.5, 5.5)), lac, 0, h, relief=0.9, rsize=7, spec=0.55,
                seed=72, amp=0.1)
    d = D(L)
    vine(d, 14, w - 14, 4.0, 0.5, 0.7, 0.5)
    vine(d, 14, w - 14, h - 4.0, 0.5, 0.7, 0.5)
    stamp_metal(L, d.result(), rim if selected else SILVER, 0, h, relief=0.4, rsize=3, seed=73, amp=0.05)
    jc = (1.0, 0.25, 0.12) if selected else (0.5, 0.55, 0.7)
    for x in (7, w - 7):
        jewel(L, x, h / 2, 2.2, jc, 1.0 if selected else 0.3)
    save_layer(L, name + '.png', glow=0.8 if selected else 0.1)


def square_frame(name, outer, hole, rim=GOLD, jew=(1.0, 0.2, 0.15), glow=0.4, seed=81, lacq=LACQUER_R):
    ow, oh = outer
    hw, hh = hole
    L = new(ow, oh)
    stamp_metal(L, pmask(L, chamfer(0, 0, ow, oh, 6, 6, 6, 6)), rim, 0, oh, relief=2.4, rsize=11, seed=seed)
    stamp_metal(L, pmask(L, chamfer(2, 2, ow - 2, oh - 2, 4.5, 4.5, 4.5, 4.5)), lacq, 0, oh, relief=0.8, rsize=7, spec=0.5,
                seed=seed + 1, amp=0.1)
    x0, y0 = (ow - hw) / 2, (oh - hh) / 2
    stamp_metal(L, pmask(L, chamfer(x0 - 1.5, y0 - 1.5, x0 + hw + 1.5, y0 + hh + 1.5, 2, 2, 2, 2)), rim, 0, oh, relief=1.0, rsize=4,
                seed=seed + 2)
    erase_poly(L, chamfer(x0, y0, x0 + hw, y0 + hh))
    for (x, y) in ((3.2, 3.2), (ow - 3.2, 3.2), (3.2, oh - 3.2), (ow - 3.2, oh - 3.2)):
        jewel(L, x, y, 1.5, jew, 0.7)
    for (x, y) in ((ow / 2, 2.4), (ow / 2, oh - 2.4)):
        rivet(L, x, y, 1.0, rim)
    save_layer(L, name + '.png', glow=glow)


def cursor(name, col, rim):
    s = 72
    L = new(s, s)
    d = D(L)
    for sx, sy in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
        ox = 1.5 if sx > 0 else s - 1.5
        oy = 1.5 if sy > 0 else s - 1.5
        d.poly([(ox, oy), (ox + sx * 18, oy), (ox + sx * 18, oy + sy * 3.2), (ox + sx * 3.2, oy + sy * 3.2), (ox + sx * 3.2, oy + sy * 18), (ox, oy + sy * 18)])
    stamp_metal(L, d.result(), rim, 0, s, relief=1.8, rsize=5, seed=91, emi=np.array(col, F32) * 0.45)
    for sx, sy in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
        jewel(L, (5.2 if sx > 0 else s - 5.2), (5.2 if sy > 0 else s - 5.2), 1.8, col, 1.0)
    save_layer(L, name + '.png', glow=1.0)


def arrow(name, left):
    w, h = 14, 18
    L = new(w, h)
    pts = [(w - 1.5, 1.5), (1.5, h / 2), (w - 1.5, h - 1.5)] if left else [(1.5, 1.5), (w - 1.5, h / 2), (1.5, h - 1.5)]
    stamp_metal(L, pmask(L, pts), GOLD, 0, h, relief=2.4, rsize=8, spec=1.0, seed=95, emi=np.array((0.25, 0.08, 0.0), F32))
    save_layer(L, name + '.png', glow=0.7)


def logo():
    from PIL import ImageFont, ImageDraw
    CIN = os.path.join(HERE, '..', 'fonts', 'Cinzel[wght].ttf')
    W, H = 460, 136
    L = new(W, H)
    im = Image.new('L', (W * K, H * K), 0)
    dr = ImageDraw.Draw(im)

    def line(text, px, y, spacing):
        f = ImageFont.truetype(CIN, int(px * K))
        f.set_variation_by_axes([900])
        wd = sum(f.getlength(c) for c in text) + spacing * K * (len(text) - 1)
        x = (W * K - wd) / 2
        for ch in text:
            dr.text((x, y * K), ch, font=f, fill=255)
            x += f.getlength(ch) + spacing * K
    line('KEURIMSEUN', 40, 6, 5)
    line('YUPORIA', 56, 60, 9)
    mask = np.asarray(im, F32) / 255.0
    dil = ndi.gaussian_filter(ndi.binary_dilation(mask > 0.4, structure=np.ones((2 * K + 1, 2 * K + 1), bool)).astype(F32), 0.7)
    stamp_flat(L, dil, (0.30, 0.03, 0.05), relief=0.9, rsize=7, spec=0.2)
    gold = [(0.0, (1.0, 0.98, 0.78)), (0.2, (1.0, 0.82, 0.32)), (0.45, (0.82, 0.46, 0.10)), (0.58, (0.50, 0.22, 0.05)),
            (0.80, (1.0, 0.78, 0.34)), (1.0, (0.80, 0.50, 0.16))]

    def logo_metal(mh, mw, x0, y0):
        # two stacked rows, each with its own metal banding
        ys = np.arange(mh, dtype=F32) + y0
        t1 = np.clip((ys - 6 * K) / (40 * K), 0, 1)
        t2 = np.clip((ys - 60 * K) / (56 * K), 0, 1)
        t = np.where(ys < 56 * K, t1, t2)
        return np.repeat(ramp(t, gold)[:, None, :], mw, axis=1)
    L.stamp(mask, 0, 0, color=logo_metal, relief=3.6 * K, rsize=odd(9 * K), spec=1.0,
            brush=paint(5, 0.2, 0.3, 0.0, 1.2, (4, 12), (0.8, 1.6)), emi=np.array((0.14, 0.04, 0.0), F32))
    # flourishes (vector)
    d = D(L)
    for sx in (1, -1):
        cx = W / 2
        pts = [(cx + sx * 24, 54.5), (cx + sx * 70, 54.5), (cx + sx * 96, 52), (cx + sx * 130, 54.5), (cx + sx * 190, 54.5)]
        d.spline(pts, 1.5, 0.6)
    stamp_metal(L, d.result(), GOLD, 40, 60, relief=1.0, rsize=3, seed=96, amp=0.08)
    d = D(L)
    d.poly([(W / 2, 49.5), (W / 2 + 6, 54.5), (W / 2, 59.5), (W / 2 - 6, 54.5)])
    stamp_metal(L, d.result(), GOLD, 40, 60, relief=2.6, rsize=6, spec=1.0, seed=97)
    jewel(L, W / 2, 54.5, 2.4, (1.0, 0.15, 0.12), 1.0)
    save_layer(L, 'logo.png', glow=0.6, contour=0.6)


def menu_bg(name='menu_bg', S=2):
    W, H = 640 * S, 360 * S
    L = Layer(W, H)
    yy = np.arange(H, dtype=F32)[:, None] / H
    base = np.repeat(ramp(yy[:, 0], [(0.0, (0.05, 0.02, 0.10)), (0.55, (0.17, 0.03, 0.12)), (1.0, (0.06, 0.01, 0.04))])[:, None, :], W, axis=1)
    L.rgb[:] = base
    L.a[:] = 1.0
    # seigaiha (wave) brocade: concentric ring bands, rows overlapping top -> bottom
    vd = VD(W, H, 0, 0, 1)
    R = 17 * S
    rows = int(H / (R * 0.5)) + 3
    for row in range(rows):
        cy = row * R * 0.5
        for i in range(-1, int(W / (2 * R)) + 2):
            cx = i * 2 * R + (R if row % 2 else 0)
            for rr, v in ((R, 255), (R * 0.84, 0), (R * 0.66, 255), (R * 0.50, 0), (R * 0.33, 255), (R * 0.17, 0)):
                vd.circle(cx, cy, rr, v)
    mask = vd.result()
    vmod = (0.55 + 0.45 * np.sin(np.arange(H, dtype=F32) / H * math.pi))[:, None]
    L.stamp(mask, 0, 0, color=lambda mh, mw, x0, y0: np.zeros((mh, mw, 3), F32) + np.array([0.34, 0.10, 0.12], F32),
            relief=0.9 * S, rsize=odd(6 * S), spec=0.35, brush=Brush(1.0, (8 * S, 20 * S), (1 * S, 2 * S), (0.2, 0.3), 0.18, 0.2, 4))
    # big mandala behind the centre (gold rings + spokes)
    vd = VD(W, H, 0, 0, 2)
    cx, cy = W / 2, H * 0.52
    for rr, w in ((150, 1.6), (142, 0.8), (110, 1.2), (80, 2.0), (52, 1.0)):
        vd.circle(cx, cy, rr * S, 255)
        vd.circle(cx, cy, (rr - w) * S, 0)
    for i in range(24):
        a = math.radians(i * 15)
        vd.line([(cx + 52 * S * math.cos(a), cy + 52 * S * math.sin(a)), (cx + 150 * S * math.cos(a), cy + 150 * S * math.sin(a))], 0.9 * S)
    m2 = vd.result()
    L.stamp(m2, 0, 0, color=lambda mh, mw, x0, y0: np.zeros((mh, mw, 3), F32) + np.array([0.62, 0.38, 0.12], F32),
            relief=0.8 * S, rsize=odd(4 * S), spec=0.6, alpha=0.30)
    # glowing centre
    r2 = np.sqrt(((np.arange(W)[None, :] - cx) / (W * 0.42)) ** 2 + ((np.arange(H)[:, None] - cy) / (H * 0.62)) ** 2).astype(F32)
    L.emi[:] = (np.clip(1 - r2, 0, 1) ** 2.2)[..., None] * np.array([0.30, 0.05, 0.16], F32)
    # top / bottom lacquer bands with gothic arcade
    for (y0, y1, flip) in ((0, 17, 1), (343, 360, -1)):
        d = Draw(640, 360, 1)
        d.poly([(0, y0), (640, y0), (640, y1), (0, y1)])
        band = d.result()
        band = np.asarray(Image.fromarray((band * 255).astype(np.uint8)).resize((W, H), Image.LANCZOS), F32) / 255.0
        stamp_metal(L, band, LACQUER_R, y0 * S, y1 * S, relief=1.0 * S, rsize=odd(8 * S), spec=0.5, seed=5)
        d = Draw(640, 360, 1)
        edge = y1 if flip > 0 else y0
        d.line([(0, edge), (640, edge)], 1.6)
        for x in np.arange(10, 640, 20):
            k = flip
            d.poly([(x - 9, y0 + (1 if flip > 0 else 0)), (x + 9, y0 + (1 if flip > 0 else 0)), (x + 9, y0 + k * 0.1 + (8 if flip > 0 else 16)),
                    (x, y0 + (14 if flip > 0 else 2)), (x - 9, y0 + k * 0.1 + (8 if flip > 0 else 16))], 255)
        m3 = np.asarray(Image.fromarray((d.result() * 255).astype(np.uint8)).resize((W, H), Image.LANCZOS), F32) / 255.0
        stamp_metal(L, np.clip(m3, 0, 1), GOLD, y0 * S, y1 * S, relief=0.5 * S, rsize=odd(3 * S), spec=0.9, seed=6, amp=0.1)
    col, _ = L.shade(LIGHTS, amb_sky=(0.38, 0.30, 0.46), amb_ground=(0.20, 0.12, 0.18), ao=0.6, ao_sigma=3 * S, spec_power=28.0)
    col = grade(col, sat=1.1, contrast=1.1)
    col = vignette(col, 0.55, 2.0)
    col = tonemap(col * 0.85, 0.85)
    arr = to_u8(col)
    im = Image.fromarray(arr, 'RGB').resize((640, 360), Image.LANCZOS)
    os.makedirs(OUT, exist_ok=True)
    im.save(os.path.join(OUT, name + '.png'), optimize=True)


def build_menu():
    panel9('panel9')
    panel9('panel9_blue', rim=SILVER, lacq=LACQUER_B, seed=65)
    button('btn_normal', False)
    button('btn_selected', True)
    square_frame('tile_frame', (62, 62), (52, 52))
    square_frame('tile_frame_blue', (62, 62), (52, 52), rim=SILVER, jew=(0.3, 0.7, 1.0), lacq=LACQUER_B, seed=85)
    square_frame('thumb_frame', (172, 102), (160, 90), glow=0.3, seed=87)
    square_frame('thumb_frame_sel', (172, 102), (160, 90), glow=1.0, jew=(1.0, 0.7, 0.2), seed=89)
    cursor('cursor_p1', (1.0, 0.18, 0.12), GOLD)
    cursor('cursor_p2', (0.25, 0.65, 1.0), SILVER)
    arrow('arrow_l', True)
    arrow('arrow_r', False)
    logo()
    menu_bg()
    print('menu ok')


# ==============================================================================================
# FX sheets
# ==============================================================================================
def spark_sheet(name, kind, n=6, S=64):
    from PIL import ImageDraw
    SS = 4
    frames = []
    rng = np.random.default_rng(7 if kind == 'hit' else 9)
    nr = 9 if kind == 'hit' else 12
    ang0 = rng.uniform(0, math.tau, nr)
    lens = rng.uniform(0.55, 1.0, nr)
    pal = {'hit': ((1.0, 0.45, 0.10), (1.0, 0.82, 0.25), (1.0, 1.0, 0.92)),
           'block': ((0.20, 0.50, 1.0), (0.55, 0.85, 1.0), (1.0, 1.0, 1.0))}[kind]
    for i in range(n):
        t = i / (n - 1)
        img = Image.new('RGBA', (S * SS, S * SS), (0, 0, 0, 0))
        dr = ImageDraw.Draw(img)
        c = S * SS / 2
        grow = math.sin(math.pi * min(1.0, 0.25 + t * 0.85)) ** 0.8
        fade = 1.0 - smoothstep(0.55, 1.0, t)
        for scale, color, wmul in ((1.0, pal[0], 1.0), (0.78, pal[1], 0.7), (0.5, pal[2], 0.45)):
            for k in range(nr):
                a = ang0[k] + (0.0 if kind == 'hit' else 0.15 * t)
                Lr = (S * 0.46) * lens[k] * grow * scale * SS
                w = (3.4 * SS) * wmul * (1 - 0.5 * t)
                pts = [(c + math.cos(a + math.pi / 2) * w, c + math.sin(a + math.pi / 2) * w),
                       (c + math.cos(a) * Lr, c + math.sin(a) * Lr),
                       (c + math.cos(a - math.pi / 2) * w, c + math.sin(a - math.pi / 2) * w)]
                col = tuple(int(v * 255) for v in color) + (int(255 * fade),)
                dr.polygon(pts, fill=col)
        rr = (S * 0.12 + S * 0.30 * t) * SS
        ca = int(255 * (1 - t) ** 1.2)
        dr.ellipse([c - rr, c - rr, c + rr, c + rr], outline=tuple(int(v * 255) for v in pal[1]) + (ca,), width=max(1, int((2.4 - 1.6 * t) * SS)))
        if kind == 'block':
            rr2 = (S * 0.22 + S * 0.16 * t) * SS
            dr.arc([c - rr2, c - rr2, c + rr2, c + rr2], -70, 70, fill=(255, 255, 255, ca), width=int(2.6 * SS))
        cr = (1 - t) * S * 0.16 * SS
        dr.ellipse([c - cr, c - cr, c + cr, c + cr], fill=(255, 255, 240, int(255 * fade)))
        arr = np.asarray(img.resize((S, S), Image.LANCZOS), F32) / 255.0
        a = arr[..., 3]
        rgb = arr[..., :3] / np.maximum(a[..., None], 1e-4)
        g = ndi.gaussian_filter(arr[..., :3] * a[..., None], (2.2, 2.2, 0)) * 0.9
        rgb, a = glow_over(rgb, a, g)
        frames.append(downscale_rgba(np.clip(rgb, 0, 1), a, 1))
    sheet = Image.new('RGBA', (S * n, S), (0, 0, 0, 0))
    for i, f in enumerate(frames):
        sheet.paste(f, (i * S, 0))
    save_img(sheet, name + '.png')


def dust_sheet(name='fx_dust', n=6, W=40, H=26):
    r = np.random.default_rng(3)
    frames = []
    blobs = [(r.uniform(-1, 1), r.uniform(0.2, 1.0), r.uniform(0.6, 1.2)) for _ in range(7)]
    for i in range(n):
        t = i / (n - 1)
        yy, xx = np.mgrid[0:H * 3, 0:W * 3].astype(F32)
        a = np.zeros((H * 3, W * 3), F32)
        for bx, by, bs in blobs:
            cx = W * 1.5 + bx * (6 + t * 26) * 3
            cy = H * 3 - 8 * 3 - by * (4 + t * 10) * 3
            rad = (3 + bs * (4 + t * 5)) * 3
            a = np.maximum(a, np.clip(1 - np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / rad, 0, 1) ** 0.6)
        a = ndi.gaussian_filter(a, 1.5) * (1 - t) ** 1.3 * 0.85
        shade = np.clip(0.55 + 0.35 * (1 - yy / (H * 3)), 0, 1)
        rgb = np.stack([shade * 0.92, shade * 0.86, shade * 0.8], -1)
        frames.append(downscale_rgba(rgb, a))
    sheet = Image.new('RGBA', (W * n, H), (0, 0, 0, 0))
    for i, f in enumerate(frames):
        sheet.paste(f, (i * W, 0))
    save_img(sheet, name + '.png')


def build_fx():
    spark_sheet('fx_hit', 'hit')
    spark_sheet('fx_block', 'block')
    dust_sheet()
    print('fx ok')


if __name__ == '__main__':
    groups = sys.argv[1:] or ['all']
    os.makedirs(OUT, exist_ok=True)
    lay = os.path.join(OUT, 'layout.json')
    if os.path.exists(lay):
        LAYOUT.update(json.load(open(lay)))
    if 'fonts' in groups or 'all' in groups:
        build_fonts()
    if 'hud' in groups or 'all' in groups:
        build_hud()
    if 'menu' in groups or 'all' in groups:
        build_menu()
    if 'fx' in groups or 'all' in groups:
        build_fx()
    json.dump(LAYOUT, open(lay, 'w'), indent=1)
