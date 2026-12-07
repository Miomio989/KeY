"""
Keurimseun Yuporia (KeY) - Chinese-MMO / Arcade Fighting Game HDR VFX & Sprite Post-Compositor
Synthesizes crisp, vibrant, multi-layered glowing combat VFX aligned directly to 3D projected
weapon tip/hilt & hand/foot trajectories:
  - Curved crescent sword slash arcs (hot white-gold core + crimson/amber/cyan plasma edge + sparks)
  - High-velocity fencing rapier thrust lances & multi-spear Splash Fount volleys
  - Hanzo's Baku'en Ryuu spiraling flame dragon pillar + blazing ember particles
  - Hanzo's Shizune ink-smoke burst + glowing shinobi seal + spinning shuriken trails
  - Charlotte's Power Gradation soaring emerald-cyan radiant energy geyser
  - Charlotte's Tri-Slash glowing cyan-gold prism triangle
  - Charlotte's Crystal Rose blooming rose emblem + swirling crimson-pink petal vortex + starburst
  - Ground contact ambient occlusion shadow + subtle luminous sprite bloom polish
"""
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def additive_composite(base_rgba, vfx_rgba):
    """Screen/Additive luminous blend preserving crisp transparent sprite alpha."""
    b = np.asarray(base_rgba, dtype=np.float32) / 255.0
    v = np.asarray(vfx_rgba, dtype=np.float32) / 255.0
    va = v[..., 3:4]
    ba = b[..., 3:4]
    # Premultiplied additive glow: luminous VFX shines over character AND into transparent space!
    out_rgb = np.clip(b[..., :3] * ba + v[..., :3] * va * 1.15, 0.0, 1.0)
    out_a = np.clip(ba + va * (1.0 - ba * 0.82), 0.0, 1.0)
    # Unpremultiply safely
    safe_a = np.maximum(out_a, 1e-4)
    final_rgb = np.where(out_a > 1e-3, np.clip(out_rgb / safe_a, 0.0, 1.0), 0.0)
    out = np.concatenate([final_rgb, out_a], axis=-1)
    return Image.fromarray(np.clip(out * 255.0, 0, 255).astype(np.uint8), mode="RGBA")


def draw_glow_layer(w, h, draw_fn, blur_radii=(14, 6, 2), outer_col=(255, 120, 20), mid_col=(255, 220, 80), core_col=(255, 255, 240)):
    """Render a 3-pass HDR Chinese-MMO glow layer: wide outer aura -> mid plasma -> blazing white core."""
    out = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    for r, col, width_scale, alpha_mul in [
        (blur_radii[0], outer_col, 2.3, 0.72),
        (blur_radii[1], mid_col,   1.4, 0.88),
        (blur_radii[2], core_col,  0.65, 1.00),
    ]:
        lay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        dr = ImageDraw.Draw(lay)
        draw_fn(dr, (*col, int(255 * alpha_mul)), width_scale)
        if r > 0:
            lay = lay.filter(ImageFilter.GaussianBlur(radius=r))
        out = additive_composite(out, lay)
    return out


def render_crescent_slash(w, h, cx, cy, radius_x, radius_y, start_deg, end_deg, thickness=34,
                          outer_col=(255, 70, 15), mid_col=(255, 195, 45), core_col=(255, 254, 228), seed=1):
    """Multi-layered sweeping curved crescent blade slash trail with sparks (sprites-target-style)."""
    rng = np.random.default_rng(seed)

    def draw_arc(dr, rgba, wscale):
        steps = 36
        outer_pts = []
        inner_pts = []
        for i in range(steps + 1):
            t = i / steps
            ang = math.radians(start_deg + (end_deg - start_deg) * t)
            # Taper sharply at trailing tail (t=0) and flare brightly near leading blade edge (t=0.88)
            taper = math.sin(min(1.0, t ** 0.72) * math.pi) * (0.35 + 0.65 * t)
            th = thickness * wscale * taper
            ox = cx + math.cos(ang) * (radius_x + th * 0.45)
            oy = cy + math.sin(ang) * (radius_y + th * 0.45)
            ix = cx + math.cos(ang) * max(12.0, radius_x - th * 0.75)
            iy = cy + math.sin(ang) * max(12.0, radius_y - th * 0.75)
            outer_pts.append((ox, oy))
            inner_pts.append((ix, iy))
        poly = outer_pts + list(reversed(inner_pts))
        if len(poly) >= 3:
            dr.polygon(poly, fill=rgba)
        # Trailing spark embers along outer slash rim
        if wscale < 1.6:
            for _ in range(14):
                t = rng.uniform(0.15, 0.98)
                ang = math.radians(start_deg + (end_deg - start_deg) * t)
                rr = rng.uniform(0.85, 1.22)
                sx = cx + math.cos(ang) * radius_x * rr + rng.uniform(-10, 10)
                sy = cy + math.sin(ang) * radius_y * rr + rng.uniform(-10, 10)
                sr = rng.uniform(2.0, 5.5) * wscale
                dr.ellipse([sx - sr, sy - sr, sx + sr, sy + sr], fill=rgba)

    return draw_glow_layer(w, h, draw_arc, blur_radii=(14, 5, 1), outer_col=outer_col, mid_col=mid_col, core_col=core_col)


def render_thrust_lance(w, h, x0, y0, x1, y1, thickness=22,
                        outer_col=(40, 210, 255), mid_col=(255, 225, 70), core_col=(255, 255, 250), seed=1):
    """Razor-sharp fencing rapier thrust beam / energy lance (char2.png Light/Med/Splash Fount!)."""
    rng = np.random.default_rng(seed)
    dx, dy = x1 - x0, y1 - y0
    dist = max(math.hypot(dx, dy), 1.0)
    ux, uy = dx / dist, dy / dist
    nx, ny = -uy, ux

    def draw_beam(dr, rgba, wscale):
        hw = thickness * 0.5 * wscale
        # Diamond spearhead energy burst
        p0 = (x0 - ux * 18, y0 - uy * 18)
        p1 = (x0 + dx * 0.45 + nx * hw, y0 + dy * 0.45 + ny * hw)
        p2 = (x1 + ux * 36, y1 + uy * 36)
        p3 = (x0 + dx * 0.45 - nx * hw, y0 + dy * 0.45 - ny * hw)
        dr.polygon([p0, p1, p2, p3], fill=rgba)
        # High-speed shockwave rings around base
        if wscale < 1.6:
            for frac in (0.28, 0.55):
                rx = x0 + dx * frac
                ry = y0 + dy * frac
                rr = hw * (1.5 - frac * 0.5)
                dr.line([(rx - nx * rr, ry - ny * rr), (rx + nx * rr, ry + ny * rr)], fill=rgba, width=max(2, int(3 * wscale)))
            for _ in range(10):
                f = rng.uniform(0.1, 1.05)
                sp = rng.uniform(-hw * 1.4, hw * 1.4)
                sx = x0 + dx * f + nx * sp
                sy = y0 + dy * f + ny * sp
                dr.line([(sx - ux * 14, sy - uy * 14), (sx + ux * 14, sy + uy * 14)], fill=rgba, width=2)

    return draw_glow_layer(w, h, draw_beam, blur_radii=(12, 4, 1), outer_col=outer_col, mid_col=mid_col, core_col=core_col)


def render_flame_pillar(w, h, cx, base_y, height_px, width_px, phase=0.5, seed=1):
    """Hanzo's Baku'en Ryuu & Weapon Flipping towering spiral Chinese-MMO flame dragon pillar!"""
    rng = np.random.default_rng(seed)

    def draw_flames(dr, rgba, wscale):
        # Multiple braided roaring flame tongues rising from ground baseline
        for k in range(5):
            off_x = (k - 2) * (width_px * 0.22)
            kh = height_px * (1.0 - 0.14 * abs(k - 2)) * (0.85 + 0.15 * math.sin(phase * 9 + k))
            hw = width_px * (0.34 - 0.04 * abs(k - 2)) * wscale
            pts_l, pts_r = [], []
            steps = 16
            for i in range(steps + 1):
                t = i / steps
                y = base_y - t * kh
                wob = math.sin(t * 7.5 + phase * 10.0 + k * 1.3) * (14.0 * t)
                tw = hw * ((1.0 - t) ** 0.65) * (0.65 + 0.35 * math.sin(t * math.pi))
                pts_l.append((cx + off_x + wob - tw, y))
                pts_r.append((cx + off_x + wob + tw, y))
            dr.polygon(pts_l + list(reversed(pts_r)), fill=rgba)
        # Base ground shockwave ellipse
        dr.ellipse([cx - width_px * 0.85 * wscale, base_y - 18 * wscale,
                    cx + width_px * 0.85 * wscale, base_y + 12 * wscale], fill=rgba)
        # Rising fiery sparks
        if wscale < 1.6:
            for _ in range(22):
                t = rng.uniform(0.05, 1.05)
                sx = cx + rng.uniform(-width_px * 0.9, width_px * 0.9)
                sy = base_y - t * height_px * 1.08
                sr = rng.uniform(2.0, 6.0)
                dr.ellipse([sx - sr, sy - sr, sx + sr, sy + sr], fill=rgba)

    return draw_glow_layer(w, h, draw_flames, blur_radii=(16, 6, 2),
                           outer_col=(245, 38, 12), mid_col=(255, 165, 22), core_col=(255, 252, 210))


def render_smoke_and_shuriken(w, h, cx, cy, phase=0.5, show_shuriken=False, seed=1):
    """Hanzo's Shizune ink-smoke teleport burst + glowing crimson shinobi seal + spinning shuriken."""
    rng = np.random.default_rng(seed)
    out = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    # Billowing stylized ninja smoke cloud (cool indigo-white anime cel cloud)
    if phase < 0.68:
        smoke = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        dr = ImageDraw.Draw(smoke)
        grow = math.sin(min(1.0, phase / 0.68) * math.pi)
        for i in range(18):
            ang = i * (2 * math.pi / 18) + phase * 1.4
            dist = rng.uniform(12, 95) * grow
            rad = rng.uniform(24, 54) * (0.55 + 0.55 * grow)
            px = cx + math.cos(ang) * dist
            py = cy + math.sin(ang) * dist * 1.15
            shade = int(205 + 45 * (i % 3) / 2)
            a = int(175 * grow)
            dr.ellipse([px - rad, py - rad, px + rad, py + rad], fill=(shade - 18, shade - 8, shade + 12, a))
        smoke = smoke.filter(ImageFilter.GaussianBlur(radius=6))
        out = additive_composite(out, smoke)
        # Glowing crimson-gold mystic seal ring inside smoke
        def draw_seal(dr, rgba, wscale):
            rr = 72 * grow
            dr.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], outline=rgba, width=max(2, int(4 * wscale)))
            for k in range(6):
                a1 = math.radians(k * 60 + phase * 180)
                a2 = math.radians((k + 2) * 60 + phase * 180)
                dr.line([(cx + math.cos(a1) * rr, cy + math.sin(a1) * rr),
                         (cx + math.cos(a2) * rr, cy + math.sin(a2) * rr)], fill=rgba, width=max(2, int(3 * wscale)))
        seal = draw_glow_layer(w, h, draw_seal, blur_radii=(10, 4, 1),
                               outer_col=(255, 45, 25), mid_col=(255, 185, 50), core_col=(255, 250, 225))
        out = additive_composite(out, seal)

    if show_shuriken:
        def draw_stars(dr, rgba, wscale):
            for idx, (oy, speed) in enumerate([(-34, 1.0), (0, 1.18), (32, 0.92)]):
                px = cx + 65 + phase * 220 * speed
                py = cy - 18 + oy
                if px > w - 12:
                    continue
                # Motion trail
                dr.line([(px - 75, py), (px, py)], fill=rgba, width=max(2, int(4 * wscale)))
                # 4-point spinning shuriken star
                spin = phase * 18.0 + idx
                pts = []
                for k in range(8):
                    a = spin + k * (math.pi / 4)
                    rr = (16 if k % 2 == 0 else 5) * (0.85 + 0.25 * wscale)
                    pts.append((px + math.cos(a) * rr, py + math.sin(a) * rr))
                dr.polygon(pts, fill=rgba)
        stars = draw_glow_layer(w, h, draw_stars, blur_radii=(8, 3, 1),
                                outer_col=(45, 190, 255), mid_col=(200, 240, 255), core_col=(255, 255, 255))
        out = additive_composite(out, stars)
    return out


def render_power_gradation_pillar(w, h, cx, base_y, height_px, phase=0.5, seed=1):
    """Charlotte's iconic Power Gradation emerald-cyan-white towering vertical slash wave!"""
    rng = np.random.default_rng(seed)

    def draw_wave(dr, rgba, wscale):
        hw = (36 + 22 * math.sin(phase * math.pi)) * wscale
        pts = [
            (cx - hw * 0.75, base_y),
            (cx - hw * 1.05, base_y - height_px * 0.45),
            (cx - hw * 0.35, base_y - height_px),
            (cx + hw * 0.65, base_y - height_px * 0.94),
            (cx + hw * 1.15, base_y - height_px * 0.40),
            (cx + hw * 0.70, base_y),
        ]
        dr.polygon(pts, fill=rgba)
        # Rising crystalline sparkle crosses
        if wscale < 1.6:
            for _ in range(18):
                sx = cx + rng.uniform(-hw * 1.5, hw * 1.5)
                sy = base_y - rng.uniform(0.05, 1.05) * height_px
                sz = rng.uniform(4, 11)
                dr.line([(sx - sz, sy), (sx + sz, sy)], fill=rgba, width=2)
                dr.line([(sx, sy - sz), (sx, sy + sz)], fill=rgba, width=2)

    return draw_glow_layer(w, h, draw_wave, blur_radii=(16, 6, 2),
                           outer_col=(18, 225, 145), mid_col=(120, 250, 240), core_col=(250, 255, 255))


def render_tri_slash_prism(w, h, cx, cy, radius=108, phase=0.5):
    """Charlotte's iconic Tri-Slash glowing cyan-gold geometric prism triangle!"""
    def draw_tri(dr, rgba, wscale):
        rot = phase * 2.2
        pts = []
        for k in range(3):
            a = rot + math.radians(-90 + k * 120)
            pts.append((cx + math.cos(a) * radius, cy + math.sin(a) * radius))
        for k in range(3):
            p0, p1 = pts[k], pts[(k + 1) % 3]
            dr.line([p0, p1], fill=rgba, width=max(3, int(9 * wscale)))
        # Inner counter-rotated shard triangle
        pts2 = []
        for k in range(3):
            a = -rot * 1.2 + math.radians(90 + k * 120)
            pts2.append((cx + math.cos(a) * radius * 0.56, cy + math.sin(a) * radius * 0.56))
        for k in range(3):
            dr.line([pts2[k], pts2[(k + 1) % 3]], fill=rgba, width=max(2, int(4 * wscale)))

    return draw_glow_layer(w, h, draw_tri, blur_radii=(14, 5, 1),
                           outer_col=(30, 185, 255), mid_col=(145, 250, 235), core_col=(255, 255, 255))


def render_crystal_rose_super(w, h, cx, cy, phase=0.5, seed=1):
    """Charlotte's Crystal Rose Super: glowing starburst blades + crimson-pink blooming rose & swirling petals!"""
    rng = np.random.default_rng(seed)

    # 1. Radiant cyan-gold 6-point starburst slash lines (matching char2.png Weapon Flipping Super!)
    def draw_star(dr, rgba, wscale):
        r_out = (75 + 95 * math.sin(min(1.0, phase) * math.pi))
        rot = phase * 1.6
        for k in range(6):
            a = rot + k * (math.pi / 3.0)
            p0 = (cx + math.cos(a) * r_out, cy + math.sin(a) * r_out)
            p1 = (cx - math.cos(a) * r_out * 0.55, cy - math.sin(a) * r_out * 0.55)
            dr.line([p0, p1], fill=rgba, width=max(2, int(7 * wscale)))

    star = draw_glow_layer(w, h, draw_star, blur_radii=(14, 5, 1),
                           outer_col=(45, 210, 255), mid_col=(255, 230, 120), core_col=(255, 255, 255))

    # 2. Blooming glowing crimson-rose & swirling rose petals!
    def draw_roses(dr, rgba, wscale):
        # Central stylized glowing rose bloom
        bloom = math.sin(min(1.0, phase) * math.pi)
        if bloom > 0.15:
            for ring in range(3):
                rr = (16 + ring * 13) * bloom * (0.85 + 0.15 * wscale)
                for p in range(5):
                    a = ring * 0.7 + p * (2 * math.pi / 5) + phase * 2.0
                    px = cx + math.cos(a) * rr * 0.55
                    py = cy + math.sin(a) * rr * 0.55
                    dr.ellipse([px - rr * 0.55, py - rr * 0.45, px + rr * 0.55, py + rr * 0.45], fill=rgba)
        # Swirling crimson-pink petals across screen
        for i in range(24):
            ang = i * 0.65 + phase * 4.5
            dist = (30 + (i * 8.5) + phase * 120) % 210
            px = cx + math.cos(ang) * dist
            py = cy + math.sin(ang) * dist * 0.72 - phase * 25
            pw, ph = rng.uniform(5, 11), rng.uniform(3, 7)
            dr.ellipse([px - pw, py - ph, px + pw, py + ph], fill=rgba)

    roses = draw_glow_layer(w, h, draw_roses, blur_radii=(10, 4, 1),
                            outer_col=(235, 24, 98), mid_col=(255, 115, 175), core_col=(255, 235, 245))
    return additive_composite(star, roses)


def add_ground_contact_shadow(sprite_rgba, baseline_y=468, shadow_x=256, spread_x=78, opacity=0.42, airborne_height=0.0):
    """Add crisp subtle arcade fighting-game contact shadow cleanly anchored under the fighter's feet."""
    w, h = sprite_rgba.size
    scale = max(0.32, 1.0 - airborne_height * 0.55)
    alpha = int(255 * opacity * scale)
    rx = int(spread_x * scale)
    ry = max(5, int(13 * scale))
    sh = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    dr = ImageDraw.Draw(sh)
    dr.ellipse([shadow_x - rx, baseline_y - ry, shadow_x + rx, baseline_y + ry], fill=(12, 10, 24, alpha))
    sh = sh.filter(ImageFilter.GaussianBlur(radius=5))
    # Composite character OVER ground shadow
    out = Image.alpha_composite(sh, sprite_rgba)
    return out


def apply_vfx_for_frame(sprite_rgba, vfx_spec, proj_pts, baseline_y=468, frame_idx=0, total_frames=10):
    """
    Composite frame-accurate Chinese-MMO VFX + subtle contact shadow onto a rendered 3D sprite frame.
    proj_pts: dict of 2D screen pixel coords {'weapon_hilt': (x,y), 'weapon_tip': (x,y), 'pelvis': (x,y), 'hand_r': (x,y)}
    """
    w, h = sprite_rgba.size
    airborne = vfx_spec.get("airborne_height", 0.0) if vfx_spec else 0.0
    pelvis_x = int(proj_pts.get("pelvis", (w // 2, h // 2))[0])
    img = add_ground_contact_shadow(sprite_rgba, baseline_y=baseline_y, shadow_x=pelvis_x, spread_x=74, airborne_height=airborne)

    if not vfx_spec or not vfx_spec.get("type"):
        return img

    vtype = vfx_spec["type"]
    t = vfx_spec.get("phase", frame_idx / max(1, total_frames - 1))
    hilt = proj_pts.get("weapon_hilt", (w * 0.52, h * 0.52))
    tip = proj_pts.get("weapon_tip", (w * 0.78, h * 0.45))

    vfx_img = None
    if vtype == "hanzo_slash":
        cx = int(vfx_spec.get("cx", hilt[0] + 15))
        cy = int(vfx_spec.get("cy", hilt[1] - 10))
        vfx_img = render_crescent_slash(
            w, h, cx, cy,
            radius_x=vfx_spec.get("rx", 132), radius_y=vfx_spec.get("ry", 108),
            start_deg=vfx_spec.get("a0", -120), end_deg=vfx_spec.get("a1", 40),
            thickness=vfx_spec.get("thick", 34),
            outer_col=vfx_spec.get("outer", (255, 68, 14)),
            mid_col=vfx_spec.get("mid", (255, 198, 42)),
            core_col=(255, 254, 232), seed=frame_idx + 17,
        )
    elif vtype == "charlotte_thrust":
        x0, y0 = hilt[0] + 12, hilt[1]
        x1 = max(tip[0], hilt[0] + 95) + vfx_spec.get("ext_x", 96)
        y1 = hilt[1] + vfx_spec.get("ext_y", 0)
        vfx_img = render_thrust_lance(
            w, h, x0, y0, x1, y1, thickness=vfx_spec.get("thick", 24),
            outer_col=vfx_spec.get("outer", (35, 200, 255)),
            mid_col=vfx_spec.get("mid", (255, 224, 68)),
            core_col=(255, 255, 252), seed=frame_idx + 31,
        )
    elif vtype == "charlotte_slash":
        cx = int(vfx_spec.get("cx", hilt[0] + 22))
        cy = int(vfx_spec.get("cy", hilt[1] - 14))
        vfx_img = render_crescent_slash(
            w, h, cx, cy,
            radius_x=vfx_spec.get("rx", 142), radius_y=vfx_spec.get("ry", 125),
            start_deg=vfx_spec.get("a0", -140), end_deg=vfx_spec.get("a1", 45),
            thickness=vfx_spec.get("thick", 32),
            outer_col=(30, 190, 255), mid_col=(255, 228, 80), core_col=(255, 255, 252), seed=frame_idx + 41,
        )
    elif vtype == "hanzo_flame_pillar":
        vfx_img = render_flame_pillar(
            w, h, cx=int(vfx_spec.get("cx", pelvis_x + 125)), base_y=baseline_y + 4,
            height_px=vfx_spec.get("height", 370), width_px=vfx_spec.get("width", 105),
            phase=t, seed=frame_idx + 55,
        )
    elif vtype == "hanzo_smoke_shuriken":
        vfx_img = render_smoke_and_shuriken(
            w, h, cx=pelvis_x, cy=int(proj_pts.get("pelvis", (256, 300))[1]) - 35,
            phase=t, show_shuriken=vfx_spec.get("shuriken", False), seed=frame_idx + 67,
        )
    elif vtype == "charlotte_power_gradation":
        vfx_img = render_power_gradation_pillar(
            w, h, cx=int(pelvis_x + 128), base_y=baseline_y + 2,
            height_px=vfx_spec.get("height", 410), phase=t, seed=frame_idx + 73,
        )
    elif vtype == "charlotte_tri_slash":
        vfx_img = render_tri_slash_prism(
            w, h, cx=int(pelvis_x + 108), cy=int(baseline_y - 185),
            radius=vfx_spec.get("radius", 112), phase=t,
        )
    elif vtype == "charlotte_splash_fount":
        acc = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        for idx, (oy, ext, col_o) in enumerate([(-42, 110, (255, 180, 30)), (0, 145, (30, 230, 170)), (38, 100, (40, 185, 255))]):
            beam = render_thrust_lance(
                w, h, hilt[0] + 15, hilt[1] + oy * 0.45,
                tip[0] + ext, tip[1] + oy, thickness=18,
                outer_col=col_o, mid_col=(255, 240, 115), core_col=(255, 255, 255), seed=frame_idx * 7 + idx,
            )
            acc = additive_composite(acc, beam)
        vfx_img = acc
    elif vtype == "charlotte_crystal_rose":
        vfx_img = render_crystal_rose_super(
            w, h, cx=int(pelvis_x + 75), cy=int(baseline_y - 190), phase=t, seed=frame_idx + 91,
        )
    elif vtype == "clash_spark":
        def draw_spark(dr, rgba, wscale):
            sx, sy = int(tip[0]), int(tip[1])
            for k in range(8):
                a = k * (math.pi / 4) + t * 2.5
                rr = (32 + 34 * (k % 2)) * (0.7 + 0.5 * math.sin(t * math.pi))
                dr.line([(sx, sy), (sx + math.cos(a) * rr, sy + math.sin(a) * rr)], fill=rgba, width=max(2, int(5 * wscale)))
        vfx_img = draw_glow_layer(w, h, draw_spark, blur_radii=(10, 4, 1),
                                  outer_col=(80, 195, 255), mid_col=(255, 240, 130), core_col=(255, 255, 255))
    elif vtype == "victory_petals":
        vfx_img = render_crystal_rose_super(w, h, cx=pelvis_x, cy=baseline_y - 220, phase=t * 0.45, seed=frame_idx + 109)

    if vfx_img is not None:
        img = additive_composite(img, vfx_img)
    return img
