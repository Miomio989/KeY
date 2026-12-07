#!/usr/bin/env python3
"""
Keurimseun Yuporia (KeY) - AAA Painterly 2K Multi-Channel Texture Baker
Generates hand-painted-style Albedo, Normal, Roughness, Specular, Displacement,
and Emissive 2048x2048 UV atlas textures matching the studio art direction
(texture_style_examples + target-style-visual + dark-gothic vibrant anime).

UV Atlas Layout (2048x2048, 4x4 grid of 512x512 tiles, Blender UV origin bottom-left):
  Col 0..3 (x = col*512), Row 0..3 from TOP in image space (UV v = 1 - y/2048):
  - Tile (0,0) [UV u:0.00..0.25, v:0.75..1.00]: Face & Anime Eyes
  - Tile (1,0) [UV u:0.25..0.50, v:0.75..1.00]: Hair Strands / Shinobi Cowl + Hachigane
  - Tile (2,0) [UV u:0.50..0.75, v:0.75..1.00]: Skin & Subsurface Shading
  - Tile (3,0) [UV u:0.75..1.00, v:0.75..1.00]: Primary Armor Plates (Pauldrons / Cuirass)
  - Tile (0,1) [UV u:0.00..0.25, v:0.50..0.75]: Primary Cloth (Hakama / Royal Surcoat)
  - Tile (1,1) [UV u:0.25..0.50, v:0.50..0.75]: Secondary Cloth (Crimson Scarf / Inner Lining)
  - Tile (2,1) [UV u:0.50..0.75, v:0.50..0.75]: Burnished Gold / Bronze Trim & Greaves
  - Tile (3,1) [UV u:0.75..1.00, v:0.50..0.75]: Tights, Boots, Leather Straps & Wraps
  - Tile (0,2) [UV u:0.00..0.25, v:0.25..0.50]: Weapon Blade, Guard, Hilt, Scabbard
  - Tile (1,2) [UV u:0.25..0.50, v:0.25..0.50]: Ornate Emblems, Gems & Emissive Runes
"""
import os
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.ndimage import gaussian_filter, sobel

TILE = 512
ATLAS = 2048


def fbm_noise(h, w, octaves=(4, 8, 16, 32, 64), weights=(0.45, 0.25, 0.15, 0.10, 0.05), seed=42, aniso_x=1.0, aniso_y=1.0):
    rng = np.random.default_rng(seed)
    acc = np.zeros((h, w), dtype=np.float32)
    for freq, wt in zip(octaves, weights):
        gh = max(2, int(freq * aniso_y))
        gw = max(2, int(freq * aniso_x))
        grid = rng.uniform(0.0, 1.0, (gh, gw)).astype(np.float32)
        im = Image.fromarray((grid * 255).astype(np.uint8)).resize((w, h), Image.Resampling.BICUBIC)
        acc += (np.asarray(im, dtype=np.float32) / 255.0) * wt
    acc = (acc - acc.min()) / (acc.max() - acc.min() + 1e-6)
    return acc


def painterly_brush_field(h, w, seed=10, angle_vertical=False):
    if angle_vertical:
        n1 = fbm_noise(h, w, (6, 14, 32, 64), (0.35, 0.30, 0.20, 0.15), seed=seed, aniso_x=3.0, aniso_y=0.5)
    else:
        n1 = fbm_noise(h, w, (6, 14, 32, 64), (0.35, 0.30, 0.20, 0.15), seed=seed, aniso_x=1.4, aniso_y=0.9)
    n2 = fbm_noise(h, w, (12, 28, 64), (0.5, 0.3, 0.2), seed=seed + 77)
    return np.clip(n1 * 0.65 + n2 * 0.35, 0.0, 1.0)


def lerp_rgb(c0, c1, t):
    t = np.clip(t, 0.0, 1.0)[..., None]
    return c0 * (1.0 - t) + c1 * t


def height_to_normal(height_map, strength=3.2):
    gx = sobel(height_map, axis=1) * strength
    gy = sobel(height_map, axis=0) * strength
    nx = -gx
    ny = gy
    nz = np.ones_like(height_map)
    length = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
    nx /= length
    ny /= length
    nz /= length
    out = np.stack([(nx * 0.5 + 0.5), (ny * 0.5 + 0.5), (nz * 0.5 + 0.5)], axis=-1)
    return np.clip(out * 255.0, 0, 255).astype(np.uint8)


def put_tile(atlas_arr, col, row, tile_arr):
    x0, y0 = col * TILE, row * TILE
    atlas_arr[y0:y0 + TILE, x0:x0 + TILE] = tile_arr


def make_face_char1():
    """Hanzo Hattori: hooded dark-indigo shinobi mask with intense crimson-amber anime eyes."""
    im = Image.new("RGB", (TILE, TILE), (24, 34, 46))
    dr = ImageDraw.Draw(im)
    # Subtle woven cloth base
    base = np.asarray(im, dtype=np.float32) / 255.0
    brush = painterly_brush_field(TILE, TILE, seed=101)
    dark_cowl = np.array([0.07, 0.11, 0.17], dtype=np.float32)
    mid_cowl = np.array([0.14, 0.21, 0.29], dtype=np.float32)
    alb = lerp_rgb(dark_cowl, mid_cowl, brush)

    # Diagonal cloth folds across lower mask (nose/mouth wrap)
    yy, xx = np.mgrid[0:TILE, 0:TILE].astype(np.float32) / TILE
    fold = 0.5 + 0.5 * np.sin((yy * 18.0 + np.abs(xx - 0.5) * 6.0) * math.pi)
    mask_lower = np.clip((yy - 0.50) * 14.0, 0.0, 1.0)
    alb = alb * (1.0 - 0.18 * mask_lower[..., None] * (1.0 - fold[..., None]))

    # Skin window across eyes (y: 0.34..0.52, x: 0.22..0.78)
    win_y = np.exp(-((yy - 0.43) / 0.075) ** 6)
    win_x = np.exp(-((xx - 0.50) / 0.27) ** 6)
    eye_win = np.clip(win_y * win_x * 1.15, 0.0, 1.0)
    skin_lo = np.array([0.62, 0.42, 0.34], dtype=np.float32)
    skin_hi = np.array([0.92, 0.75, 0.63], dtype=np.float32)
    nose_ridge = np.exp(-((xx - 0.5) / 0.035) ** 2) * 0.25
    skin_col = lerp_rgb(skin_lo, skin_hi, np.clip(0.55 + brush * 0.25 + nose_ridge, 0, 1))
    # Shadow rim inside cowl opening
    edge_ao = np.clip((eye_win * (1.0 - eye_win)) * 3.5, 0, 1)
    alb = alb * (1.0 - eye_win[..., None]) + skin_col * eye_win[..., None]
    alb *= (1.0 - 0.35 * edge_ao[..., None])

    im_alb = Image.fromarray(np.clip(alb * 255, 0, 255).astype(np.uint8))
    dr = ImageDraw.Draw(im_alb)

    # Metallic gilded hachigane forehead band (y: 0.18..0.30)
    for y in range(int(0.18 * TILE), int(0.30 * TILE)):
        t = (y - 0.18 * TILE) / (0.12 * TILE)
        spec = math.exp(-((t - 0.38) / 0.20) ** 2)
        c = (
            int(np.clip(115 + 125 * spec, 0, 255)),
            int(np.clip(92 + 115 * spec, 0, 255)),
            int(np.clip(48 + 75 * spec, 0, 255)),
        )
        dr.line([(int(0.16 * TILE), y), (int(0.84 * TILE), y)], fill=c)
    dr.rectangle([int(0.16 * TILE), int(0.18 * TILE), int(0.84 * TILE), int(0.30 * TILE)], outline=(55, 38, 18), width=4)
    # Engraved shinobi clan crescent emblem at center forehead
    cx, cy = TILE // 2, int(0.24 * TILE)
    dr.ellipse([cx - 20, cy - 18, cx + 20, cy + 18], fill=(185, 35, 30), outline=(245, 210, 120), width=3)
    dr.ellipse([cx - 10, cy - 16, cx + 18, cy + 12], fill=(130, 102, 52))
    # Rivets on hachigane
    for rx in [0.22, 0.32, 0.68, 0.78]:
        px = int(rx * TILE)
        dr.ellipse([px - 6, cy - 6, px + 6, cy + 6], fill=(240, 215, 130), outline=(65, 45, 20), width=2)

    # Sharp intense anime shinobi eyes (L & R)
    for side in (-1, 1):
        ex = int((0.5 + side * 0.135) * TILE)
        ey = int(0.435 * TILE)
        # Eye sclera (angled fiercely inward)
        pts_sclera = [
            (ex - side * 34, ey - 10),
            (ex, ey - 17),
            (ex + side * 38, ey - 6),
            (ex + side * 30, ey + 13),
            (ex - side * 24, ey + 14),
        ]
        dr.polygon(pts_sclera, fill=(242, 238, 236))
        # Fierce dark upper lash & brow
        dr.line([pts_sclera[0], pts_sclera[1], pts_sclera[2]], fill=(18, 14, 22), width=7)
        dr.line([(ex - side * 38, ey - 22), (ex + side * 42, ey - 32)], fill=(25, 22, 28), width=8)
        # Crimson-amber piercing anime iris
        ir = 14
        dr.ellipse([ex - ir, ey - ir + 1, ex + ir, ey + ir + 1], fill=(175, 48, 28), outline=(45, 14, 14), width=3)
        dr.ellipse([ex - 10, ey - 7, ex + 10, ey + 11], fill=(235, 118, 42))
        dr.ellipse([ex - 5, ey - 4, ex + 5, ey + 6], fill=(24, 12, 16))
        # Anime specular catchlights
        dr.ellipse([ex - 9, ey - 10, ex - 2, ey - 3], fill=(255, 252, 240))
        dr.ellipse([ex + 4, ey + 4, ex + 8, ey + 8], fill=(255, 210, 140))

    alb_final = np.asarray(im_alb, dtype=np.float32) / 255.0
    # Height, roughness, specular, emissive
    height = 0.45 + 0.15 * brush + 0.25 * (1.0 - eye_win) * fold
    hach_mask = ((yy >= 0.18) & (yy <= 0.30) & (xx >= 0.16) & (xx <= 0.84)).astype(np.float32)
    height += hach_mask * 0.28
    rough = np.full((TILE, TILE), 0.72, dtype=np.float32)
    rough = rough * (1.0 - eye_win) + 0.46 * eye_win
    rough = rough * (1.0 - hach_mask) + 0.22 * hach_mask
    spec = np.full((TILE, TILE), 0.25, dtype=np.float32)
    spec = spec * (1.0 - hach_mask) + 0.92 * hach_mask
    emiss = np.zeros((TILE, TILE, 3), dtype=np.float32)
    # Subtle piercing eye glint
    for side in (-1, 1):
        d = np.sqrt((xx - (0.5 + side * 0.135)) ** 2 + (yy - 0.435) ** 2)
        g = np.exp(-(d / 0.024) ** 2) * 0.35
        emiss[..., 0] += g * 1.0
        emiss[..., 1] += g * 0.38
        emiss[..., 2] += g * 0.12
    return alb_final, height, rough, spec, emiss


def make_face_char2():
    """Charlotte: refined anime noble fencer face matching char2 portrait + Pixiv/danbooru shading."""
    yy, xx = np.mgrid[0:TILE, 0:TILE].astype(np.float32) / TILE
    brush = painterly_brush_field(TILE, TILE, seed=202)
    skin_hi = np.array([0.99, 0.88, 0.80], dtype=np.float32)
    skin_mid = np.array([0.95, 0.79, 0.69], dtype=np.float32)
    skin_shd = np.array([0.80, 0.59, 0.55], dtype=np.float32)

    # Painterly face shading: brighter center T-zone, soft cool-rose shadows on temples/jaw
    radial = np.sqrt(((xx - 0.5) * 1.35) ** 2 + ((yy - 0.48) * 1.05) ** 2)
    alb = lerp_rgb(skin_hi, skin_mid, np.clip(radial * 1.2 + brush * 0.15, 0, 1))
    jaw_shd = np.clip((radial - 0.36) * 2.4, 0, 1)
    alb = lerp_rgb(alb, skin_shd, jaw_shd * 0.72)

    # Warm anime cheek blush
    for side in (-1, 1):
        d_blush = np.sqrt(((xx - (0.5 + side * 0.17)) / 0.10) ** 2 + ((yy - 0.58) / 0.065) ** 2)
        bl = np.exp(-(d_blush ** 2)) * 0.32
        alb = lerp_rgb(alb, np.array([0.98, 0.56, 0.54], dtype=np.float32), bl)

    # Subtle golden forehead hairline glow
    hair_top = np.clip((0.16 - yy) * 12.0, 0, 1)
    alb = lerp_rgb(alb, np.array([0.85, 0.68, 0.25], dtype=np.float32), hair_top)

    im_alb = Image.fromarray(np.clip(alb * 255, 0, 255).astype(np.uint8))
    dr = ImageDraw.Draw(im_alb)

    # Expressive large royal anime eyes (sapphire-emerald crystalline gradient!)
    for side in (-1, 1):
        ex = int((0.5 + side * 0.155) * TILE)
        ey = int(0.455 * TILE)
        # Soft eyelid crease shadow
        dr.arc([ex - 44, ey - 38, ex + 44, ey + 18], start=200, end=340, fill=(165, 110, 98), width=4)
        # Sclera
        sclera = [
            (ex - side * 38, ey - 10),
            (ex - side * 8, ey - 24),
            (ex + side * 36, ey - 15),
            (ex + side * 42, ey + 6),
            (ex + side * 24, ey + 21),
            (ex - side * 28, ey + 19),
        ]
        dr.polygon(sclera, fill=(248, 248, 252))
        # Upper sclera shadow band (classic Pixiv anime depth)
        dr.polygon([sclera[0], sclera[1], sclera[2], (ex + side * 36, ey - 4), (ex - side * 34, ey - 2)], fill=(208, 212, 232))
        # Lush sapphire-violet-aqua anime iris
        dr.ellipse([ex - 21, ey - 21, ex + 21, ey + 22], fill=(32, 62, 138), outline=(20, 26, 56), width=3)
        dr.ellipse([ex - 17, ey - 11, ex + 17, ey + 20], fill=(55, 128, 212))
        dr.ellipse([ex - 13, ey + 2, ex + 13, ey + 18], fill=(118, 205, 245))
        # Deep jewel pupil
        dr.ellipse([ex - 9, ey - 8, ex + 9, ey + 9], fill=(18, 22, 48))
        # Upper crescent shadow over iris
        dr.chord([ex - 20, ey - 21, ex + 20, ey + 2], start=180, end=360, fill=(24, 34, 78))
        # Crisp glossy anime catchlights
        dr.ellipse([ex - 14, ey - 14, ex - 2, ey - 2], fill=(255, 255, 255))
        dr.ellipse([ex + 6, ey + 7, ex + 13, ey + 14], fill=(225, 250, 255))
        dr.ellipse([ex + 7, ey - 13, ex + 12, ey - 8], fill=(240, 248, 255))
        # Sweeping aristocratic upper eyelashes & golden-brown arched eyebrow
        dr.line([sclera[0], sclera[1], sclera[2], (ex + side * 46, ey - 10)], fill=(38, 24, 32), width=9)
        dr.line([sclera[4], sclera[5]], fill=(120, 82, 78), width=3)
        dr.line([(ex - side * 38, ey - 32), (ex + side * 6, ey - 40), (ex + side * 44, ey - 34)], fill=(158, 114, 42), width=7)

    # Refined anime nose highlight & tiny cast shadow
    nx, ny = TILE // 2, int(0.585 * TILE)
    dr.polygon([(nx - 5, ny + 6), (nx + 2, ny - 14), (nx + 8, ny + 7)], fill=(214, 166, 148))
    dr.line([(nx - 1, ny - 18), (nx - 1, ny + 4)], fill=(255, 242, 234), width=3)

    # Aristocratic rose-tinted anime lips
    mx, my = TILE // 2, int(0.695 * TILE)
    dr.polygon([(mx - 28, my), (mx - 10, my - 9), (mx, my - 5), (mx + 10, my - 9), (mx + 28, my), (mx, my + 12)], fill=(218, 108, 112))
    dr.line([(mx - 27, my), (mx, my + 2), (mx + 27, my)], fill=(148, 62, 72), width=3)
    dr.ellipse([mx - 9, my + 2, mx + 9, my + 9], fill=(250, 185, 185))

    alb_final = np.asarray(im_alb, dtype=np.float32) / 255.0
    height = 0.5 + 0.08 * brush + 0.12 * np.exp(-(((xx - 0.5) / 0.04) ** 2 + ((yy - 0.56) / 0.12) ** 2))
    rough = np.full((TILE, TILE), 0.45, dtype=np.float32)
    # Glossy eyes & lips
    eye_gloss = np.exp(-(((np.abs(xx - 0.5) - 0.155) / 0.06) ** 2 + ((yy - 0.455) / 0.06) ** 2))
    lip_gloss = np.exp(-(((xx - 0.5) / 0.06) ** 2 + ((yy - 0.70) / 0.025) ** 2))
    rough = np.clip(rough - 0.34 * eye_gloss - 0.25 * lip_gloss, 0.08, 0.9)
    spec = np.clip(0.28 + 0.65 * eye_gloss + 0.40 * lip_gloss, 0, 1)
    emiss = np.zeros((TILE, TILE, 3), dtype=np.float32)
    return alb_final, height, rough, spec, emiss


def make_hair_or_cowl(char_id):
    yy, xx = np.mgrid[0:TILE, 0:TILE].astype(np.float32) / TILE
    if char_id == "char1":
        # Dark midnight-slate shinobi cowl fabric + subtle leather stitching
        b = painterly_brush_field(TILE, TILE, seed=111)
        weave = 0.5 + 0.5 * np.sin(xx * 180) * np.sin(yy * 180)
        c0 = np.array([0.07, 0.12, 0.18], dtype=np.float32)
        c1 = np.array([0.16, 0.24, 0.32], dtype=np.float32)
        alb = lerp_rgb(c0, c1, b * 0.75 + weave * 0.25)
        height = 0.5 + 0.2 * b + 0.15 * weave
        rough = np.full((TILE, TILE), 0.74, dtype=np.float32) - 0.1 * b
        spec = np.full((TILE, TILE), 0.24, dtype=np.float32)
        return alb, height, rough, spec, np.zeros((TILE, TILE, 3), dtype=np.float32)
    else:
        # Charlotte: vibrant layered golden-blonde brushed anime hair with specular angel-halo!
        strands = fbm_noise(TILE, TILE, (8, 20, 48, 96), (0.35, 0.30, 0.22, 0.13), seed=211, aniso_x=4.5, aniso_y=0.35)
        fine = 0.5 + 0.5 * np.sin(xx * 240.0 + strands * 9.0)
        s = np.clip(strands * 0.70 + fine * 0.30, 0, 1)
        root_shd = np.clip((0.18 - yy) * 4.0, 0, 1)
        halo = np.exp(-((yy - 0.36 - 0.05 * np.sin(xx * 25.0)) / 0.075) ** 2) * (0.55 + 0.45 * fine)

        c_shadow = np.array([0.52, 0.31, 0.10], dtype=np.float32)
        c_mid = np.array([0.92, 0.70, 0.22], dtype=np.float32)
        c_bright = np.array([1.00, 0.90, 0.52], dtype=np.float32)
        c_halo = np.array([1.00, 0.98, 0.84], dtype=np.float32)

        alb = lerp_rgb(c_shadow, c_mid, np.clip(s * 1.25 - root_shd * 0.55, 0, 1))
        alb = lerp_rgb(alb, c_bright, np.clip((s - 0.55) * 2.2, 0, 1))
        alb = lerp_rgb(alb, c_halo, np.clip(halo * 0.85, 0, 1))

        height = 0.35 + 0.45 * s + 0.20 * fine
        rough = np.clip(0.38 - 0.22 * halo - 0.08 * fine, 0.12, 0.65)
        spec = np.clip(0.55 + 0.42 * halo + 0.12 * fine, 0, 1)
        return alb, height, rough, spec, np.zeros((TILE, TILE, 3), dtype=np.float32)


def make_skin_tile(char_id):
    b = painterly_brush_field(TILE, TILE, seed=120 if char_id == "char1" else 220)
    if char_id == "char1":
        # Tanned athletic shinobi skin tone
        c0 = np.array([0.62, 0.40, 0.30], dtype=np.float32)
        c1 = np.array([0.88, 0.67, 0.54], dtype=np.float32)
    else:
        # Fair radiant anime porcelain-peach skin
        c0 = np.array([0.85, 0.65, 0.58], dtype=np.float32)
        c1 = np.array([0.99, 0.87, 0.79], dtype=np.float32)
    alb = lerp_rgb(c0, c1, 0.35 + 0.65 * b)
    height = 0.5 + 0.06 * b
    rough = np.full((TILE, TILE), 0.48, dtype=np.float32)
    spec = np.full((TILE, TILE), 0.32, dtype=np.float32)
    return alb, height, rough, spec, np.zeros((TILE, TILE, 3), dtype=np.float32)


def make_armor_tile(char_id):
    """Hand-painted forged armor plate with engraved borders & specular brushwork (sample1..3 style)."""
    yy, xx = np.mgrid[0:TILE, 0:TILE].astype(np.float32) / TILE
    b = painterly_brush_field(TILE, TILE, seed=130 if char_id == "char1" else 230)
    scratches = fbm_noise(TILE, TILE, (16, 40, 96), (0.4, 0.35, 0.25), seed=333, aniso_x=3.5, aniso_y=0.6)

    # Border trim & panel bevels
    border = ((xx < 0.09) | (xx > 0.91) | (yy < 0.09) | (yy > 0.91)).astype(np.float32)
    inner_line = ((np.abs(xx - 0.11) < 0.014) | (np.abs(xx - 0.89) < 0.014) |
                  (np.abs(yy - 0.11) < 0.014) | (np.abs(yy - 0.89) < 0.014)).astype(np.float32)
    flute = 0.5 + 0.5 * np.sin(xx * math.pi * 10.0)
    dome = np.clip(1.0 - np.sqrt((xx - 0.5) ** 2 + (yy - 0.42) ** 2) * 1.4, 0, 1)

    if char_id == "char1":
        # Hanzo: Dark midnight-teal forged steel plate + hammered burnished gold trim & brass rivets
        c_dk = np.array([0.07, 0.14, 0.19], dtype=np.float32)
        c_md = np.array([0.16, 0.29, 0.34], dtype=np.float32)
        c_hi = np.array([0.36, 0.54, 0.58], dtype=np.float32)
        g_dk = np.array([0.48, 0.32, 0.10], dtype=np.float32)
        g_hi = np.array([0.96, 0.78, 0.34], dtype=np.float32)

        t = np.clip(0.35 * dome + 0.45 * b + 0.20 * scratches, 0, 1)
        alb = lerp_rgb(c_dk, c_md, t)
        alb = lerp_rgb(alb, c_hi, np.clip((dome * 0.7 + scratches * 0.5 - 0.55) * 2.5, 0, 1))
        gold = lerp_rgb(g_dk, g_hi, np.clip(0.35 + 0.5 * b + 0.25 * dome, 0, 1))
        alb = alb * (1.0 - border[..., None]) + gold * border[..., None]
        alb *= (1.0 - 0.55 * inner_line[..., None])

        # Draw metallic rivets along armor border
        im = Image.fromarray(np.clip(alb * 255, 0, 255).astype(np.uint8))
        dr = ImageDraw.Draw(im)
        for rx in np.linspace(0.14, 0.86, 6):
            for ry in [0.045, 0.955]:
                px, py = int(rx * TILE), int(ry * TILE)
                dr.ellipse([px - 9, py - 9, px + 9, py + 9], fill=(245, 212, 118), outline=(58, 36, 14), width=3)
                dr.ellipse([px - 5, py - 5, px, py], fill=(255, 248, 215))
        # Large signature shoulder boss emblem (from char1.png!)
        cx, cy = TILE // 2, TILE // 2
        dr.ellipse([cx - 48, cy - 48, cx + 48, cy + 48], fill=(198, 152, 62), outline=(42, 30, 16), width=5)
        dr.ellipse([cx - 34, cy - 34, cx + 34, cy + 34], fill=(242, 206, 112))
        dr.ellipse([cx - 18, cy - 22, cx + 8, cy + 4], fill=(255, 246, 200))
        alb = np.asarray(im, dtype=np.float32) / 255.0

        height = 0.45 + 0.18 * b + 0.20 * border - 0.18 * inner_line + 0.28 * np.exp(-(((xx - 0.5) / 0.10) ** 2 + ((yy - 0.5) / 0.10) ** 2))
        rough = np.clip(0.30 - 0.12 * border - 0.08 * scratches, 0.12, 0.52)
        spec = np.clip(0.78 + 0.20 * border, 0, 1)
    else:
        # Charlotte: Gleaming gothic-baroque silver-steel plate with sapphire-cool reflections & gold filigree!
        c_dk = np.array([0.24, 0.30, 0.44], dtype=np.float32)
        c_md = np.array([0.66, 0.74, 0.86], dtype=np.float32)
        c_hi = np.array([0.96, 0.98, 1.00], dtype=np.float32)
        g_dk = np.array([0.56, 0.40, 0.12], dtype=np.float32)
        g_hi = np.array([1.00, 0.86, 0.42], dtype=np.float32)

        t = np.clip(0.42 * dome + 0.25 * flute + 0.33 * b, 0, 1)
        alb = lerp_rgb(c_dk, c_md, t)
        alb = lerp_rgb(alb, c_hi, np.clip((dome * 0.65 + flute * 0.35 + scratches * 0.25 - 0.68) * 3.0, 0, 1))
        gold = lerp_rgb(g_dk, g_hi, np.clip(0.35 + 0.5 * b + 0.25 * dome, 0, 1))
        alb = alb * (1.0 - border[..., None]) + gold * border[..., None]
        alb *= (1.0 - 0.48 * inner_line[..., None])

        # Baroque gothic scrollwork & fleur-de-lis crest in center
        im = Image.fromarray(np.clip(alb * 255, 0, 255).astype(np.uint8))
        dr = ImageDraw.Draw(im)
        cx, cy = TILE // 2, TILE // 2
        dr.polygon([(cx, cy - 75), (cx + 22, cy - 15), (cx + 55, cy - 30), (cx + 25, cy + 25),
                    (cx, cy + 70), (cx - 25, cy + 25), (cx - 55, cy - 30), (cx - 22, cy - 15)],
                   fill=(235, 198, 88), outline=(72, 52, 22), width=4)
        dr.ellipse([cx - 14, cy - 14, cx + 14, cy + 14], fill=(42, 118, 224), outline=(255, 240, 165), width=3)
        alb = np.asarray(im, dtype=np.float32) / 255.0

        height = 0.45 + 0.22 * flute + 0.22 * border - 0.16 * inner_line + 0.12 * b
        rough = np.clip(0.18 - 0.06 * dome + 0.06 * (1.0 - scratches), 0.07, 0.38)
        spec = np.clip(0.92 + 0.08 * dome, 0, 1)
    return alb, height, rough, spec, np.zeros((TILE, TILE, 3), dtype=np.float32)


def make_primary_cloth(char_id):
    yy, xx = np.mgrid[0:TILE, 0:TILE].astype(np.float32) / TILE
    b = painterly_brush_field(TILE, TILE, seed=140 if char_id == "char1" else 240, angle_vertical=True)
    pleats = 0.5 + 0.5 * np.sin(xx * math.pi * 16.0 + b * 1.4)
    weave = 0.5 + 0.5 * np.sin(xx * 260.0) * np.sin(yy * 260.0)

    if char_id == "char1":
        # Dark shinobi teal-charcoal hakama cloth with subtle shadow pleats
        c0 = np.array([0.07, 0.14, 0.18], dtype=np.float32)
        c1 = np.array([0.16, 0.27, 0.31], dtype=np.float32)
        alb = lerp_rgb(c0, c1, np.clip(0.45 * pleats + 0.40 * b + 0.15 * weave, 0, 1))
        # Subtle gold-stitched bottom hem
        hem = ((yy > 0.89) & (yy < 0.96)).astype(np.float32)
        alb = alb * (1.0 - hem[..., None]) + np.array([0.78, 0.58, 0.22], dtype=np.float32) * hem[..., None]
        height = 0.42 + 0.28 * pleats + 0.14 * b + 0.08 * weave + 0.12 * hem
        rough = np.full((TILE, TILE), 0.72, dtype=np.float32) - 0.15 * hem
        spec = np.full((TILE, TILE), 0.24, dtype=np.float32) + 0.45 * hem
    else:
        # Charlotte: Iconic vivid royal sapphire-blue velvet surcoat with ornate golden baroque hem & side borders!
        c0 = np.array([0.06, 0.13, 0.38], dtype=np.float32)
        c1 = np.array([0.14, 0.30, 0.76], dtype=np.float32)
        c2 = np.array([0.28, 0.50, 0.94], dtype=np.float32)
        t = np.clip(0.45 * pleats + 0.42 * b + 0.13 * weave, 0, 1)
        alb = lerp_rgb(c0, c1, t)
        alb = lerp_rgb(alb, c2, np.clip((pleats * 0.6 + b * 0.5 - 0.62) * 2.4, 0, 1))

        # Thick gilded gold trim along bottom & vertical split borders (exact char2.png look!)
        gold_hem = ((yy > 0.84) & (yy < 0.95) | (xx < 0.08) | (xx > 0.92)).astype(np.float32)
        gold_inner = ((np.abs(yy - 0.82) < 0.015) | (np.abs(xx - 0.10) < 0.015) | (np.abs(xx - 0.90) < 0.015)).astype(np.float32)
        filigree = 0.5 + 0.5 * np.sin(xx * math.pi * 32.0) * np.sin(yy * math.pi * 32.0)
        g_col = lerp_rgb(np.array([0.65, 0.46, 0.14], dtype=np.float32),
                         np.array([1.00, 0.86, 0.38], dtype=np.float32),
                         0.45 + 0.4 * b + 0.15 * filigree)
        alb = alb * (1.0 - gold_hem[..., None]) + g_col * gold_hem[..., None]
        alb = alb * (1.0 - gold_inner[..., None] * 0.6)
        height = 0.42 + 0.25 * pleats + 0.12 * b + 0.22 * gold_hem + 0.10 * filigree * gold_hem
        rough = np.clip(0.58 - 0.34 * gold_hem - 0.08 * pleats, 0.16, 0.78)
        spec = np.clip(0.36 + 0.52 * gold_hem, 0, 1)
    return alb, height, rough, spec, np.zeros((TILE, TILE, 3), dtype=np.float32)


def make_secondary_cloth(char_id):
    yy, xx = np.mgrid[0:TILE, 0:TILE].astype(np.float32) / TILE
    b = painterly_brush_field(TILE, TILE, seed=150 if char_id == "char1" else 250, angle_vertical=True)
    ripples = 0.5 + 0.5 * np.sin(yy * math.pi * 12.0 + xx * 4.0 + b * 2.5)
    if char_id == "char1":
        # Hanzo's iconic dramatic vibrant crimson-vermilion shinobi scarf!
        c_shd = np.array([0.36, 0.04, 0.08], dtype=np.float32)
        c_mid = np.array([0.82, 0.10, 0.12], dtype=np.float32)
        c_hi = np.array([1.00, 0.28, 0.20], dtype=np.float32)
        t = np.clip(0.45 * ripples + 0.55 * b, 0, 1)
        alb = lerp_rgb(c_shd, c_mid, t)
        alb = lerp_rgb(alb, c_hi, np.clip((t - 0.60) * 2.5, 0, 1))
        height = 0.40 + 0.35 * ripples + 0.20 * b
        rough = np.full((TILE, TILE), 0.54, dtype=np.float32)
        spec = np.full((TILE, TILE), 0.42, dtype=np.float32)
    else:
        # Charlotte: Rich crimson-rose & deep royal velvet sash / inner cape trim
        c_shd = np.array([0.28, 0.04, 0.14], dtype=np.float32)
        c_mid = np.array([0.68, 0.12, 0.28], dtype=np.float32)
        c_hi = np.array([0.95, 0.34, 0.48], dtype=np.float32)
        t = np.clip(0.45 * ripples + 0.55 * b, 0, 1)
        alb = lerp_rgb(c_shd, c_mid, t)
        alb = lerp_rgb(alb, c_hi, np.clip((t - 0.62) * 2.5, 0, 1))
        height = 0.40 + 0.30 * ripples + 0.18 * b
        rough = np.full((TILE, TILE), 0.50, dtype=np.float32)
        spec = np.full((TILE, TILE), 0.46, dtype=np.float32)
    return alb, height, rough, spec, np.zeros((TILE, TILE, 3), dtype=np.float32)


def make_gold_trim_tile(char_id):
    """Rich painterly burnished gold/bronze greaves & ornate trim inspired by texture_style_examples/sample3.png."""
    yy, xx = np.mgrid[0:TILE, 0:TILE].astype(np.float32) / TILE
    b = painterly_brush_field(TILE, TILE, seed=160 if char_id == "char1" else 260)
    bands = 0.5 + 0.5 * np.sin(yy * math.pi * 10.0)
    vert_spec = np.exp(-((xx - 0.42) / 0.22) ** 2)
    if char_id == "char1":
        # Antique burnished bronze-gold shinobi greaves & gauntlets
        c0 = np.array([0.36, 0.22, 0.06], dtype=np.float32)
        c1 = np.array([0.84, 0.62, 0.20], dtype=np.float32)
        c2 = np.array([1.00, 0.90, 0.55], dtype=np.float32)
    else:
        # Luminous baroque gold filigree & buckle trim
        c0 = np.array([0.46, 0.30, 0.08], dtype=np.float32)
        c1 = np.array([0.94, 0.74, 0.24], dtype=np.float32)
        c2 = np.array([1.00, 0.95, 0.68], dtype=np.float32)
    t = np.clip(0.45 * b + 0.30 * vert_spec + 0.25 * bands, 0, 1)
    alb = lerp_rgb(c0, c1, t)
    alb = lerp_rgb(alb, c2, np.clip((vert_spec * 0.7 + b * 0.45 - 0.68) * 3.0, 0, 1))
    # Dark engraved horizontal strap lines
    straps = ((np.abs(yy - 0.22) < 0.025) | (np.abs(yy - 0.50) < 0.025) | (np.abs(yy - 0.78) < 0.025)).astype(np.float32)
    alb = alb * (1.0 - straps[..., None] * 0.65)
    height = 0.48 + 0.20 * bands + 0.14 * b - 0.24 * straps
    rough = np.clip(0.22 - 0.10 * vert_spec + 0.30 * straps, 0.08, 0.65)
    spec = np.clip(0.92 - 0.45 * straps, 0.2, 1.0)
    return alb, height, rough, spec, np.zeros((TILE, TILE, 3), dtype=np.float32)


def make_boots_tights_tile(char_id):
    yy, xx = np.mgrid[0:TILE, 0:TILE].astype(np.float32) / TILE
    b = painterly_brush_field(TILE, TILE, seed=170 if char_id == "char1" else 270)
    wraps = 0.5 + 0.5 * np.sin((yy * 22.0 + xx * 4.0) * math.pi)
    if char_id == "char1":
        # Dark leather & shinobi cloth wraps
        c0 = np.array([0.08, 0.07, 0.08], dtype=np.float32)
        c1 = np.array([0.22, 0.18, 0.16], dtype=np.float32)
        alb = lerp_rgb(c0, c1, 0.55 * wraps + 0.45 * b)
        height = 0.42 + 0.32 * wraps + 0.12 * b
        rough = np.full((TILE, TILE), 0.62, dtype=np.float32)
        spec = np.full((TILE, TILE), 0.35, dtype=np.float32)
    else:
        # Charlotte: Glossy steel-indigo gothic tights & thigh-high armored boots!
        c0 = np.array([0.08, 0.12, 0.22], dtype=np.float32)
        c1 = np.array([0.22, 0.30, 0.46], dtype=np.float32)
        c2 = np.array([0.52, 0.64, 0.82], dtype=np.float32)
        sheen = np.exp(-((xx - 0.45) / 0.18) ** 2)
        alb = lerp_rgb(c0, c1, 0.45 * b + 0.55 * sheen)
        alb = lerp_rgb(alb, c2, np.clip((sheen - 0.55) * 2.0, 0, 1))
        height = 0.48 + 0.10 * b + 0.10 * wraps
        rough = np.clip(0.28 - 0.12 * sheen, 0.12, 0.55)
        spec = np.clip(0.75 + 0.22 * sheen, 0, 1)
    return alb, height, rough, spec, np.zeros((TILE, TILE, 3), dtype=np.float32)


def make_weapon_tile(char_id):
    """High-detail weapon blade, hamon/runes, ornate hilt & scabbard (inspired by sample3.png)."""
    yy, xx = np.mgrid[0:TILE, 0:TILE].astype(np.float32) / TILE
    b = painterly_brush_field(TILE, TILE, seed=180 if char_id == "char1" else 280)
    emiss = np.zeros((TILE, TILE, 3), dtype=np.float32)

    if char_id == "char1":
        # Left half: forged katana steel + fiery wavy hamon; Right half: crimson/gold wrapped hilt & black-gold saya
        blade_mask = (xx < 0.52).astype(np.float32)
        hamon = np.clip((xx - (0.32 + 0.04 * np.sin(yy * 40.0))) * 22.0, 0, 1) * blade_mask
        steel_dk = np.array([0.22, 0.26, 0.32], dtype=np.float32)
        steel_hi = np.array([0.86, 0.90, 0.96], dtype=np.float32)
        blade_col = lerp_rgb(steel_dk, steel_hi, np.clip(0.35 + 0.55 * hamon + 0.20 * b, 0, 1))

        # Diamond tsuka wrap & lacquer scabbard on right half
        diamond = 0.5 + 0.5 * np.sin((xx + yy) * 80.0) * np.sin((xx - yy) * 80.0)
        hilt_col = lerp_rgb(np.array([0.12, 0.04, 0.06], dtype=np.float32),
                            np.array([0.62, 0.10, 0.14], dtype=np.float32), diamond)
        alb = blade_col * blade_mask[..., None] + hilt_col * (1.0 - blade_mask[..., None])
        height = 0.45 + 0.25 * hamon + 0.22 * diamond * (1.0 - blade_mask)
        rough = 0.14 * blade_mask + 0.45 * (1.0 - blade_mask)
        spec = 0.96 * blade_mask + 0.45 * (1.0 - blade_mask)
        # Subtle glowing temper line on katana edge
        edge_glow = np.exp(-((xx - 0.46) / 0.025) ** 2) * 0.45
        emiss[..., 0] = edge_glow * 1.0
        emiss[..., 1] = edge_glow * 0.55
        emiss[..., 2] = edge_glow * 0.15
    else:
        # Charlotte: Gleaming silver-white estoc/rapier blade with glowing azure-cyan runic fuller (like sample3.png!)
        blade_mask = (xx < 0.55).astype(np.float32)
        ridge = 1.0 - np.abs(xx - 0.275) / 0.275
        blade_col = lerp_rgb(np.array([0.48, 0.58, 0.72], dtype=np.float32),
                             np.array([0.97, 0.99, 1.00], dtype=np.float32),
                             np.clip(ridge * 0.85 + b * 0.25, 0, 1))
        # Luminous runic channel along center of blade
        rune = np.exp(-((xx - 0.275) / 0.032) ** 2) * np.clip((yy - 0.12) * 5.0, 0, 1) * np.clip((0.88 - yy) * 5.0, 0, 1)
        blade_col = lerp_rgb(blade_col, np.array([0.55, 0.95, 1.00], dtype=np.float32), rune)
        # Gold & silver pierced basket hilt on right half
        hilt_col = lerp_rgb(np.array([0.58, 0.42, 0.14], dtype=np.float32),
                            np.array([0.98, 0.86, 0.44], dtype=np.float32), 0.4 + 0.6 * b)
        alb = blade_col * blade_mask[..., None] + hilt_col * (1.0 - blade_mask[..., None])
        height = 0.45 + 0.35 * ridge * blade_mask + 0.18 * b
        rough = np.full((TILE, TILE), 0.12, dtype=np.float32)
        spec = np.full((TILE, TILE), 0.98, dtype=np.float32)
        emiss[..., 0] = rune * 0.35
        emiss[..., 1] = rune * 0.88
        emiss[..., 2] = rune * 1.00
    return alb, height, rough, spec, emiss


def make_emblem_tile(char_id):
    yy, xx = np.mgrid[0:TILE, 0:TILE].astype(np.float32) / TILE
    d = np.sqrt((xx - 0.5) ** 2 + (yy - 0.5) ** 2)
    glow = np.exp(-(d / 0.28) ** 2)
    if char_id == "char1":
        alb = lerp_rgb(np.array([0.35, 0.05, 0.05], dtype=np.float32),
                       np.array([1.00, 0.68, 0.18], dtype=np.float32), glow)
        emiss = alb * glow[..., None] * 1.4
    else:
        alb = lerp_rgb(np.array([0.08, 0.25, 0.55], dtype=np.float32),
                       np.array([0.55, 0.96, 1.00], dtype=np.float32), glow)
        emiss = alb * glow[..., None] * 1.4
    height = 0.5 + 0.35 * glow
    rough = np.full((TILE, TILE), 0.15, dtype=np.float32)
    spec = np.full((TILE, TILE), 0.95, dtype=np.float32)
    return alb, height, rough, spec, emiss


def bake_character_textures(char_id, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    albedo = np.zeros((ATLAS, ATLAS, 3), dtype=np.float32)
    height = np.full((ATLAS, ATLAS), 0.5, dtype=np.float32)
    rough = np.full((ATLAS, ATLAS), 0.5, dtype=np.float32)
    spec = np.full((ATLAS, ATLAS), 0.5, dtype=np.float32)
    emiss = np.zeros((ATLAS, ATLAS, 3), dtype=np.float32)

    tiles = [
        (0, 0, make_face_char1() if char_id == "char1" else make_face_char2()),
        (1, 0, make_hair_or_cowl(char_id)),
        (2, 0, make_skin_tile(char_id)),
        (3, 0, make_armor_tile(char_id)),
        (0, 1, make_primary_cloth(char_id)),
        (1, 1, make_secondary_cloth(char_id)),
        (2, 1, make_gold_trim_tile(char_id)),
        (3, 1, make_boots_tights_tile(char_id)),
        (0, 2, make_weapon_tile(char_id)),
        (1, 2, make_emblem_tile(char_id)),
    ]
    for col, row, (a, h, r, s, e) in tiles:
        put_tile(albedo, col, row, a)
        put_tile(height, col, row, h)
        put_tile(rough, col, row, r)
        put_tile(spec, col, row, s)
        put_tile(emiss, col, row, e)

    # Smooth painterly normal & displacement maps
    height_smooth = gaussian_filter(height, sigma=0.8)
    normal_u8 = height_to_normal(height_smooth, strength=4.2)

    Image.fromarray(np.clip(albedo * 255, 0, 255).astype(np.uint8)).save(os.path.join(out_dir, f"{char_id}_albedo_2k.png"))
    Image.fromarray(normal_u8).save(os.path.join(out_dir, f"{char_id}_normal_2k.png"))
    Image.fromarray(np.clip(rough * 255, 0, 255).astype(np.uint8)).save(os.path.join(out_dir, f"{char_id}_roughness_2k.png"))
    Image.fromarray(np.clip(spec * 255, 0, 255).astype(np.uint8)).save(os.path.join(out_dir, f"{char_id}_specular_2k.png"))
    Image.fromarray(np.clip(height_smooth * 255, 0, 255).astype(np.uint8)).save(os.path.join(out_dir, f"{char_id}_displacement_2k.png"))
    Image.fromarray(np.clip(emiss * 255, 0, 255).astype(np.uint8)).save(os.path.join(out_dir, f"{char_id}_emissive_2k.png"))
    print(f"[texture_painter] Baked 6x 2048x2048 PBR/Toon maps for {char_id} -> {out_dir}")


if __name__ == "__main__":
    bake_character_textures("char1", "/tmp/key-repo/dev_assets/models/char1_hanzo/textures")
    bake_character_textures("char2", "/tmp/key-repo/dev_assets/models/char2_charlotte/textures")
