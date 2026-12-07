"""
KeY pipeline v4 - Hybrid Cairo Vector + NumPy/PIL Painterly WoW-Style PBR Texture Engine.

Produces 2048x2048 production PBR + Anime-Painterly texture suites (Albedo, Normal, Displacement,
Specular/Roughness, Emissive) plus 2048x2048 anatomical Face maps (Albedo/Normal/Displacement/Spec)
and 1024x1024 luminous 3D Eyeball Iris maps for:
  - char3_asuka     (ref/Asuka.jpg, ref/asuka-extra.jpg, ref/asuka-face.jpg)
  - char2_charlotte (ref/char2.png + texture_style_examples worn steel/gold/royal tabard)
  - char1_hanzo     (ref/char1.png + texture_style_examples weathered pine-teal armor, chainmail, gold)
"""
import os
import math
import cairo
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.ndimage import gaussian_filter, sobel

from anatomy_head_v4 import get_face_landmarks, clamp, lerp
from anatomy_body_v4 import head_world_to_uv, body_world_to_uv


# ---------------------------------------------------------------------------
# Vector (Cairo) <-> PIL / NumPy Conversion & WoW Painterly Surface Generators
# ---------------------------------------------------------------------------
def new_cairo(w, h, bg_rgba=(0, 0, 0, 0)):
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, w, h)
    ctx = cairo.Context(surf)
    ctx.set_antialias(cairo.ANTIALIAS_BEST)
    if bg_rgba[3] > 0:
        ctx.set_source_rgba(*bg_rgba)
        ctx.paint()
    return surf, ctx


def cairo_to_pil(surf):
    w, h = surf.get_width(), surf.get_height()
    buf = np.frombuffer(surf.get_data(), dtype=np.uint8).reshape((h, w, 4)).copy()
    # Cairo ARGB32 on little-endian is BGRA premultiplied
    b, g, r, a = buf[:, :, 0], buf[:, :, 1], buf[:, :, 2], buf[:, :, 3]
    # Unpremultiply safely
    af = np.maximum(a.astype(np.float32) / 255.0, 1e-5)
    rn = np.clip(r.astype(np.float32) / af, 0, 255).astype(np.uint8)
    gn = np.clip(g.astype(np.float32) / af, 0, 255).astype(np.uint8)
    bn = np.clip(b.astype(np.float32) / af, 0, 255).astype(np.uint8)
    rn[a == 0] = 0
    gn[a == 0] = 0
    bn[a == 0] = 0
    return Image.fromarray(np.stack([rn, gn, bn, a], axis=-1), "RGBA")


def value_noise_2d(h, w, grid=64, seed=42):
    rng = np.random.default_rng(seed)
    coarse = rng.uniform(0.0, 1.0, (grid, grid)).astype(np.float32)
    img = Image.fromarray((coarse * 255.0).astype(np.uint8), "L").resize((w, h), Image.BICUBIC)
    return np.asarray(img, dtype=np.float32) / 255.0


def painterly_brush_field(h, w, seed=101, aniso_x=1.0, aniso_y=3.0):
    """Generates subtle hand-painted Wacom brushstroke directional texture (WoW texture_style_examples!)."""
    n1 = value_noise_2d(h, w, grid=48, seed=seed)
    n2 = value_noise_2d(h, w, grid=128, seed=seed + 17)
    n3 = value_noise_2d(h, w, grid=256, seed=seed + 31)
    comb = 0.50 * n1 + 0.32 * n2 + 0.18 * n3
    # Anisotropic directional smear mimics flat bristle brushwork!
    smeared = gaussian_filter(comb, sigma=(aniso_y, aniso_x))
    return (smeared - smeared.mean()) / (smeared.std() + 1e-5)


def add_wow_edge_wear_and_ao(albedo_rgb, height_f, edge_boost=0.22, ao_strength=0.28, warm_edge=(1.06, 1.02, 0.94), cool_ao=(0.62, 0.56, 0.74)):
    """
    Signature WoW / texture_style_examples painterly pass:
      - Computes curvature (height - blurred_height) from the structural heightfield
      - Convex bevel rims receive subtle bright warm edge-pop highlights!
      - Concave seams / recesses receive rich cool-tinted baked AO shading!
    """
    blur_s = gaussian_filter(height_f, sigma=2.5)
    blur_l = gaussian_filter(height_f, sigma=9.0)
    curv_fine = height_f - blur_s
    curv_broad = height_f - blur_l

    edge_mask = np.clip((curv_fine * 4.5 + curv_broad * 1.8), 0.0, 1.0)
    cavity_mask = np.clip((-curv_fine * 4.0 - curv_broad * 2.2), 0.0, 1.0)

    out = albedo_rgb.astype(np.float32) / 255.0
    # Apply cool chromatic AO in seams/crevices
    ao_col = np.array(cool_ao, dtype=np.float32)[None, None, :]
    out = out * (1.0 - cavity_mask[:, :, None] * ao_strength * (1.0 - ao_col))
    # Apply subtle painterly bright edge gloss on bevel crests
    ew_col = np.array(warm_edge, dtype=np.float32)[None, None, :]
    out = out + edge_mask[:, :, None] * edge_boost * (0.35 + 0.65 * out) * ew_col
    return np.clip(out * 255.0, 0, 255).astype(np.uint8)


def add_micro_scratches(albedo_rgb, height_f, spec_arr, mask_region, count=95, seed=77, metal=True):
    """Adds crisp WoW-style fine battle scratches & tiny edge nicks into albedo, height & spec."""
    h, w = height_f.shape
    rng = np.random.default_rng(seed)
    surf, ctx = new_cairo(w, h)
    hsurf, hctx = new_cairo(w, h)

    ys, xs = np.where(mask_region > 0.5)
    if len(xs) < 100:
        return albedo_rgb, height_f, spec_arr

    idxs = rng.integers(0, len(xs), size=count)
    for idx in idxs:
        x0, y0 = float(xs[idx]), float(ys[idx])
        ang = rng.uniform(0.0, 2.0 * math.pi)
        length = rng.uniform(14.0, 58.0)
        bend = rng.uniform(-9.0, 9.0)
        xm = x0 + math.cos(ang) * length * 0.5 - math.sin(ang) * bend
        ym = y0 + math.sin(ang) * length * 0.5 + math.cos(ang) * bend
        x1 = x0 + math.cos(ang) * length
        y1 = y0 + math.sin(ang) * length
        lw = rng.uniform(0.9, 2.2)

        # Bright chipped highlight edge alongside dark scratch core
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_line_width(lw * 1.4)
        ctx.set_source_rgba(1.0, 0.98, 0.94, 0.42 if metal else 0.24)
        ctx.move_to(x0 + 1.0, y0 - 1.0)
        ctx.curve_to(xm + 1.0, ym - 1.0, xm + 1.0, ym - 1.0, x1 + 1.0, y1 - 1.0)
        ctx.stroke()

        ctx.set_line_width(lw * 0.85)
        ctx.set_source_rgba(0.10, 0.08, 0.14, 0.50 if metal else 0.32)
        ctx.move_to(x0, y0)
        ctx.curve_to(xm, ym, xm, ym, x1, y1)
        ctx.stroke()

        hctx.set_line_cap(cairo.LINE_CAP_ROUND)
        hctx.set_line_width(lw * 1.1)
        hctx.set_source_rgba(1.0, 1.0, 1.0, 0.70)
        hctx.move_to(x0, y0)
        hctx.curve_to(xm, ym, xm, ym, x1, y1)
        hctx.stroke()

    sc_pil = cairo_to_pil(surf)
    sc_arr = np.asarray(sc_pil, dtype=np.float32)
    a = (sc_arr[:, :, 3:4] / 255.0) * mask_region[:, :, None]
    out_rgb = np.clip(albedo_rgb.astype(np.float32) * (1.0 - a) + sc_arr[:, :, :3] * a, 0, 255).astype(np.uint8)

    hsc = np.asarray(cairo_to_pil(hsurf), dtype=np.float32)[:, :, 3] / 255.0 * mask_region
    out_h = np.clip(height_f - hsc * 0.16, 0.0, 1.0)
    out_sp = np.clip(spec_arr.astype(np.float32) + hsc * (48.0 if metal else -28.0), 0, 255).astype(np.uint8)
    return out_rgb, out_h, out_sp


def height_to_normal_and_disp(height_f, strength=3.2):
    """Multi-scale Scharr/Sobel height-to-tangent-normal + clean displacement image."""
    h_smooth = gaussian_filter(height_f, sigma=0.7)
    gx = sobel(h_smooth, axis=1) * 0.25 * strength
    gy = sobel(h_smooth, axis=0) * 0.25 * strength
    nz = np.ones_like(h_smooth)
    inv = 1.0 / np.sqrt(gx * gx + gy * gy + nz * nz + 1e-8)
    nx = (-gx * inv * 0.5 + 0.5) * 255.0
    ny = ( gy * inv * 0.5 + 0.5) * 255.0
    nz_ = (nz * inv * 0.5 + 0.5) * 255.0
    nrm = Image.fromarray(np.stack([nx, ny, nz_], axis=-1).clip(0, 255).astype(np.uint8), "RGB")
    disp = Image.fromarray((np.clip(height_f, 0.0, 1.0) * 255.0).astype(np.uint8), "L")
    return nrm, disp


# ---------------------------------------------------------------------------
# 1024x1024 Luminous Jewel 3D Eyeball Iris Texture (Exact asuka-face.jpg quality!)
# ---------------------------------------------------------------------------
def paint_3d_eye_iris_texture(out_path, iris_dark, iris_mid, iris_glow, iris_rim, pupil_r=0.22, scl_tint=(246, 244, 250)):
    """
    Generates a razor-sharp 1024x1024 3D eyeball texture mapped onto our curved eyeball globes:
      - Pearlescent sclera with soft cool upper eyelid shadow gradient
      - Crisp dark limbal ring + layered sapphire/emerald/amber radial iris fibers
      - Luminous lower crescent jewel bounce + deep pupil
      - Crisp multi-layered white specular catchlights (asuka-face.jpg!)
    """
    W = H = 1024
    cx, cy = W * 0.5, H * 0.5
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
    dx = (xs - cx) / (W * 0.5)
    dy = (ys - cy) / (H * 0.5)  # -1 = top, +1 = bottom
    r = np.sqrt(dx * dx + dy * dy)
    ang = np.arctan2(dy, dx)

    # Sclera base with soft natural radial warmth near edges + upper lid cast shadow
    img = np.zeros((H, W, 3), dtype=np.float32)
    img[:, :, 0] = scl_tint[0]
    img[:, :, 1] = scl_tint[1]
    img[:, :, 2] = scl_tint[2]
    # Cool upper-lid shadow gradient across top of sclera
    top_sh = np.clip((-dy - 0.18) / 0.55, 0.0, 1.0)
    img *= (1.0 - top_sh[:, :, None] * np.array([0.14, 0.12, 0.06])[None, None, :])
    # Soft outer sclera AO near socket walls
    edge_sh = np.clip((r - 0.62) / 0.36, 0.0, 1.0)
    img *= (1.0 - edge_sh[:, :, None] * np.array([0.16, 0.18, 0.14])[None, None, :])

    # Large radiant anime jewel iris matching ref/asuka-face.jpg!
    ir_x, ir_y = 0.64, 0.68
    ir_r = np.sqrt((dx / ir_x) ** 2 + (dy / ir_y) ** 2)
    in_iris = np.clip((1.03 - ir_r) / 0.05, 0.0, 1.0)

    # Rich radial crystalline iris fiber pattern
    fibers = (
        0.50
        + 0.22 * np.sin(ang * 38.0 + ir_r * 5.0)
        + 0.16 * np.cos(ang * 64.0 - ir_r * 8.0)
        + 0.12 * np.sin(ang * 112.0)
    )
    fibers = np.clip(fibers, 0.0, 1.0)

    # Vertical gradient inside iris: deep rich top -> vivid luminous mid -> radiant glowing bottom crescent!
    v_t = np.clip((dy / ir_y + 1.0) * 0.5, 0.0, 1.0)
    c_dark = np.array(iris_dark, dtype=np.float32)
    c_mid = np.array(iris_mid, dtype=np.float32)
    c_glow = np.array(iris_glow, dtype=np.float32)
    c_rim = np.array(iris_rim, dtype=np.float32)

    iris_col = np.where(
        v_t[:, :, None] < 0.52,
        c_dark * (1.0 - (v_t[:, :, None] / 0.52)) + c_mid * (v_t[:, :, None] / 0.52),
        c_mid * (1.0 - ((v_t[:, :, None] - 0.52) / 0.48)) + c_glow * ((v_t[:, :, None] - 0.52) / 0.48),
    )
    # Modulate with radial crystalline fibers (brighter towards lower half!)
    fiber_boost = (0.78 + 0.42 * fibers) * (0.82 + 0.35 * v_t)
    iris_col = np.clip(iris_col * fiber_boost[:, :, None], 0, 255)

    # Radiant lower inner crescent glow (iconic asuka-face.jpg cobalt jewel radiance!)
    cres = np.exp(-((ir_r - 0.62) / 0.22) ** 2) * np.clip((dy / ir_y - 0.08) / 0.55, 0.0, 1.0)
    iris_col = np.clip(iris_col + cres[:, :, None] * c_glow * 0.65, 0, 255)

    # Deep outer limbal ring framing the iris crisply!
    limbal = np.clip((ir_r - 0.78) / 0.20, 0.0, 1.0)
    iris_col = iris_col * (1.0 - limbal[:, :, None] * 0.85) + c_rim * (limbal[:, :, None] * 0.85)

    # Deep upper lash cast shadow inside top 30% of iris (gives gorgeous depth!)
    upper_iris_sh = np.clip((-dy / ir_y - 0.22) / 0.48, 0.0, 1.0)
    iris_col *= (1.0 - upper_iris_sh[:, :, None] * 0.48)

    # Deep midnight circular-oval pupil with crisp dark inner ring
    pr = np.sqrt((dx / (ir_x * pupil_r * 1.9)) ** 2 + (dy / (ir_y * pupil_r * 2.0)) ** 2)
    pupil_m = np.clip((1.05 - pr) / 0.14, 0.0, 1.0)
    pupil_col = np.array([10.0, 14.0, 28.0], dtype=np.float32)
    iris_col = iris_col * (1.0 - pupil_m[:, :, None]) + pupil_col * pupil_m[:, :, None]

    # Blend iris into sclera
    img = img * (1.0 - in_iris[:, :, None]) + iris_col * in_iris[:, :, None]

    # Paint crisp glossy specular catchlights via Cairo for razor-sharp edges!
    pil = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), "RGB").convert("RGBA")
    surf, ctx = new_cairo(W, H)
    # 1. Primary bright teardrop specular catchlight (upper-left studio key reflection!)
    ctx.save()
    ctx.translate(cx - W * 0.115, cy - H * 0.105)
    ctx.rotate(-0.32)
    ctx.scale(1.0, 0.78)
    ctx.arc(0, 0, W * 0.072, 0, 2 * math.pi)
    ctx.set_source_rgba(1.0, 1.0, 1.0, 0.96)
    ctx.fill()
    ctx.restore()

    # 2. Secondary crystalline bounce catchlight (lower-right inside iris!)
    ctx.save()
    ctx.translate(cx + W * 0.115, cy + H * 0.120)
    ctx.arc(0, 0, W * 0.032, 0, 2 * math.pi)
    ctx.set_source_rgba(0.90, 0.97, 1.0, 0.90)
    ctx.fill()
    ctx.restore()

    # 3. Tiny crisp upper-right spark pinpoint
    ctx.save()
    ctx.translate(cx + W * 0.135, cy - H * 0.125)
    ctx.arc(0, 0, W * 0.020, 0, 2 * math.pi)
    ctx.set_source_rgba(1.0, 1.0, 1.0, 0.85)
    ctx.fill()
    ctx.restore()

    # 4. Soft watery crescent sheen along lower eyelid contact
    ctx.save()
    ctx.set_line_width(14.0)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ctx.set_source_rgba(0.86, 0.95, 1.0, 0.35)
    ctx.arc(cx, cy + H * 0.02, W * 0.21, math.radians(32), math.radians(148))
    ctx.stroke()
    ctx.restore()

    pil = Image.alpha_composite(pil, cairo_to_pil(surf)).convert("RGB")
    pil.save(out_path, optimize=True)
    return out_path


# ---------------------------------------------------------------------------
# 2048x2048 Sculpted Anime Face Albedo + Normal + Displacement + Specular Painter!
# Sub-millimeter alignment with anatomy_head_v4.py via head_world_to_uv()!
# ---------------------------------------------------------------------------
def paint_anime_face_suite(out_dir, prefix, props, style="asuka"):
    """
    Generates 2048x2048 Face Albedo, Normal, Displacement, and Specular maps aligned 1:1
    to our 3D sculpted head mesh via head_world_to_uv()!
    NOTE: Eyes are separate 3D sculpted globes, so the face map paints rich anatomical skin,
    warm blush, double-eyelid fold shading, pink tear-duct accents, delicate nose/nostril
    contours, full glossy coral-peach anime lips (matching ref/asuka-face.jpg!), subtle
    bangs cast shadow, and matching facial micro-normal & displacement maps!
    """
    os.makedirs(out_dir, exist_ok=True)
    W = H = 2048
    s = props["s"]
    lm = get_face_landmarks(props, style)

    def world_to_px(x, y, z):
        u, v = head_world_to_uv(x, y, z, props)
        return u * W, (1.0 - v) * H

    hrx = props["head_rx"]
    hry_f = props["head_ry_f"]

    def surf_y(x):
        t = clamp(x / (hrx * 1.02 + 1e-6), -0.95, 0.95)
        return -hry_f * 0.96 * math.sqrt(max(0.05, 1.0 - t * t))

    if style == "asuka":
        skin_base = np.array([252.0, 214.0, 194.0], dtype=np.float32)  # Luminous warm peach-ivory (asuka-face.jpg!)
        blush_col = np.array([242.0, 142.0, 134.0], dtype=np.float32)
        contour_col = np.array([218.0, 146.0, 128.0], dtype=np.float32)
        lip_base = np.array([236.0, 136.0, 126.0], dtype=np.float32)
        lip_deep = np.array([164.0, 72.0, 74.0], dtype=np.float32)
        lid_col = np.array([175.0, 102.0, 96.0], dtype=np.float32)
    else:  # charlotte: luminous aristocratic porcelain-peach skin
        skin_base = np.array([250.0, 216.0, 200.0], dtype=np.float32)
        blush_col = np.array([236.0, 148.0, 144.0], dtype=np.float32)
        contour_col = np.array([212.0, 150.0, 138.0], dtype=np.float32)
        lip_base = np.array([224.0, 126.0, 122.0], dtype=np.float32)
        lip_deep = np.array([152.0, 68.0, 72.0], dtype=np.float32)
        lid_col = np.array([162.0, 102.0, 98.0], dtype=np.float32)

    # Start with luminous radiant skin + ultra-subtle painterly grain
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
    alb = np.ones((H, W, 3), dtype=np.float32) * skin_base[None, None, :]
    hmap = np.full((H, W), 0.50, dtype=np.float32)
    spec = np.full((H, W), 72.0, dtype=np.float32)  # soft matte-satin skin

    # Silky-smooth luminous anime skin gradient (bright T-zone: forehead/nose/chin, warm rose perimeter!)
    u_g = xs / W
    v_g = 1.0 - ys / H
    edge_warm = np.clip((np.abs(u_g - 0.5) - 0.20) / 0.28, 0.0, 1.0)
    alb = alb * (1.0 - edge_warm[:, :, None] * 0.20) + contour_col * (edge_warm[:, :, None] * 0.20)
    # Soft warm neck/chin underside shadow gradient
    chin_sh = np.clip((0.16 - v_g) / 0.14, 0.0, 1.0)
    alb = alb * (1.0 - chin_sh[:, :, None] * 0.18) + contour_col * (chin_sh[:, :, None] * 0.18)
    # Zero mottled noise on anime skin — ultra-silky airbrushed finish like ref/asuka-face.jpg!
    spec[:] = 26.0  # silky matte-velvet skin except nose tip & glossy lips!

    # Map key 3D facial landmarks directly to 2048px UV coordinates!
    eye_px = {}
    for side, sfx in ((1, "L"), (-1, "R")):
        ex = side * lm["eye_x"]
        ez = lm["eye_z"]
        eye_px[sfx] = world_to_px(ex, surf_y(ex), ez)
    nose_px = world_to_px(0.0, surf_y(0.0) - lm["nose_tip_proj"], lm["nose_tip_z"])
    mouth_px = world_to_px(0.0, surf_y(0.0) - 0.008 * s, lm["mouth_z"])
    chin_px = world_to_px(0.0, surf_y(0.0) - lm["chin_proj"], props["z_chin"] + 0.012 * s)
    # Pixel scale factors
    ex_r, ey_r = eye_px["R"]
    ex_l, ey_l = eye_px["L"]
    eye_span = abs(ex_l - ex_r)  # ~520 px between eye centers!

    # 1. Soft painterly rosy blush across upper cheeks + subtle touch across nose bridge (asuka-face.jpg!)
    for (bx, by, rx_b, ry_b, strength) in [
        (ex_r - eye_span * 0.14, ey_r + eye_span * 0.29, eye_span * 0.34, eye_span * 0.20, 0.34),
        (ex_l + eye_span * 0.14, ey_l + eye_span * 0.29, eye_span * 0.34, eye_span * 0.20, 0.34),
        (nose_px[0], nose_px[1] - eye_span * 0.04, eye_span * 0.16, eye_span * 0.12, 0.18),
        (chin_px[0], chin_px[1] - eye_span * 0.04, eye_span * 0.18, eye_span * 0.10, 0.16),
    ]:
        g = np.exp(-((xs - bx) / rx_b) ** 2 - ((ys - by) / ry_b) ** 2) * strength
        alb = alb * (1.0 - g[:, :, None]) + blush_col * g[:, :, None]

    # 2. Warm sculpted orbital socket shadow & double-eyelid shading + inner tear duct pink!
    for side, sfx in ((-1, "R"), (1, "L")):
        ecx, ecy = eye_px[sfx]
        erx_p = eye_span * 0.32
        ery_p = eye_span * 0.22
        # Soft warm socket shading above upper lid (youthful peach-rose depth, zero muddy bags!)
        g_up = np.exp(-((xs - ecx) / (erx_p * 1.25)) ** 2 - ((ys - (ecy - ery_p * 1.15)) / (ery_p * 0.68)) ** 2) * 0.24
        alb = alb * (1.0 - g_up[:, :, None]) + contour_col * g_up[:, :, None]
        # Youthful warm rosy lower-lid blush (subtle aegyo-sal warmth — NOT dark circles!)
        g_lo = np.exp(-((xs - ecx) / (erx_p * 1.05)) ** 2 - ((ys - (ecy + ery_p * 1.25)) / (ery_p * 0.45)) ** 2) * 0.16
        alb = alb * (1.0 - g_lo[:, :, None]) + blush_col * g_lo[:, :, None]
        # Delicate rosy-pink inner tear duct (caruncle) right at inner eye corner!
        icx = ecx - side * erx_p * 0.94
        icy = ecy + ery_p * 0.12
        g_td = np.exp(-((xs - icx) / (erx_p * 0.22)) ** 2 - ((ys - icy) / (ery_p * 0.22)) ** 2) * 0.55
        alb = alb * (1.0 - g_td[:, :, None]) + np.array([236.0, 146.0, 142.0]) * g_td[:, :, None]
        # Darken ONLY deep socket interior well inside rim (radius 0.72) so outer lid skin stays clean warm peach!
        g_in = np.clip(1.0 - (((xs - ecx) / (erx_p * 0.76)) ** 2 + ((ys - ecy) / (ery_p * 0.72)) ** 2), 0.0, 1.0) ** 0.7
        alb = alb * (1.0 - g_in[:, :, None] * 0.65) + np.array([78.0, 48.0, 56.0]) * (g_in[:, :, None] * 0.65)

    # 3. Delicate sculpted nose shading, nostrils, and bright pearl nose-tip highlight (asuka-face.jpg!)
    nx, ny = nose_px
    # Soft warm shadow underneath nose tip
    g_nu = np.exp(-((xs - nx) / (eye_span * 0.11)) ** 2 - ((ys - (ny + eye_span * 0.065)) / (eye_span * 0.045)) ** 2) * 0.38
    alb = alb * (1.0 - g_nu[:, :, None]) + contour_col * g_nu[:, :, None]
    # Soft alar side contour shading
    for side in (-1, 1):
        g_al = np.exp(-((xs - (nx + side * eye_span * 0.105)) / (eye_span * 0.050)) ** 2 - ((ys - (ny + eye_span * 0.025)) / (eye_span * 0.045)) ** 2) * 0.30
        alb = alb * (1.0 - g_al[:, :, None]) + contour_col * g_al[:, :, None]
        # Tiny refined nostril accents (subtle warm sienna dots, NOT black holes!)
        g_ns = np.exp(-((xs - (nx + side * eye_span * 0.062)) / (eye_span * 0.026)) ** 2 - ((ys - (ny + eye_span * 0.045)) / (eye_span * 0.016)) ** 2) * 0.58
        alb = alb * (1.0 - g_ns[:, :, None]) + np.array([156.0, 90.0, 82.0]) * g_ns[:, :, None]
        hmap -= g_ns * 0.14
    # Luminous pearl nose-tip highlight + slender nasal bridge gleam!
    g_nt = np.exp(-((xs - nx) / (eye_span * 0.055)) ** 2 - ((ys - (ny - eye_span * 0.015)) / (eye_span * 0.048)) ** 2)
    alb = np.clip(alb + g_nt[:, :, None] * np.array([18.0, 20.0, 24.0]), 0, 255)
    spec = np.clip(spec + g_nt * 120.0, 0, 255)
    hmap += g_nt * 0.08

    # 4. Rich full glossy sculpted anime lips (matching ref/asuka-face.jpg!)
    mx, my = mouth_px
    mw_p = eye_span * 0.34
    mh_p = eye_span * 0.132
    x_mn = (xs - mx) / mw_p
    cupid_y = my - mh_p * (0.46 + 0.20 * np.exp(-((np.abs(x_mn) - 0.28) / 0.22) ** 2) - 0.18 * np.exp(-(x_mn / 0.18) ** 2))
    g_ul = np.exp(-((ys - cupid_y) / (mh_p * 0.44)) ** 2) * np.exp(-(np.abs(x_mn) ** 2.3))
    g_ll = np.exp(-((ys - (my + mh_p * 0.62)) / (mh_p * 0.58)) ** 2) * np.exp(-((np.abs(x_mn) / 0.84) ** 2.2))
    # Rich juicy coral-rose lip color (clearly readable both close-up AND in small sprites!)
    alb = alb * (1.0 - g_ul[:, :, None] * 0.82) + (lip_base * 0.94) * (g_ul[:, :, None] * 0.82)
    alb = alb * (1.0 - g_ll[:, :, None] * 0.78) + (lip_base * 1.02) * (g_ll[:, :, None] * 0.78)
    # Glossy lower lip pearl specular highlight strictly on plump center of lower lip!
    g_lgloss = np.exp(-((xs - mx) / (mw_p * 0.34)) ** 2 - ((ys - (my + mh_p * 0.64)) / (mh_p * 0.22)) ** 2)
    alb = np.clip(alb + g_lgloss[:, :, None] * np.array([56.0, 52.0, 54.0]), 0, 255)
    spec = np.clip(spec + (g_ul + g_ll) * 115.0 + g_lgloss * 125.0, 0, 255)
    hmap += (g_ul * 0.08 + g_ll * 0.10)
    # Warm shadow dip right under lower lip (mentolabial crease!) + soft chin highlight
    g_sub = np.exp(-((xs - mx) / (mw_p * 0.72)) ** 2 - ((ys - (my + mh_p * 1.54)) / (mh_p * 0.38)) ** 2) * 0.52
    alb = alb * (1.0 - g_sub[:, :, None]) + contour_col * g_sub[:, :, None]
    hmap -= g_sub * 0.07
    g_chin = np.exp(-((xs - chin_px[0]) / (mw_p * 0.42)) ** 2 - ((ys - chin_px[1]) / (mh_p * 0.38)) ** 2)
    alb = np.clip(alb + g_chin[:, :, None] * np.array([20.0, 18.0, 20.0]), 0, 255)
    spec = np.clip(spec + g_chin * 55.0, 0, 255)

    # 5. Crisp Cairo vector facial linework: double-eyelid creases, delicate lower lashes, & confident lip line!
    surf, ctx = new_cairo(W, H)
    hsurf, hctx = new_cairo(W, H)

    for side, sfx in ((-1, "R"), (1, "L")):
        ecx, ecy = eye_px[sfx]
        erx_p = eye_span * 0.34
        ery_p = eye_span * 0.24
        # Upper double-eyelid fold line (asuka-face.jpg!)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_line_width(5.6)
        ctx.set_source_rgba(0.54, 0.27, 0.24, 0.72)
        ctx.move_to(ecx - side * erx_p * 0.86, ecy - ery_p * 1.04)
        ctx.curve_to(
            ecx - side * erx_p * 0.24, ecy - ery_p * 1.56,
            ecx + side * erx_p * 0.45, ecy - ery_p * 1.48,
            ecx + side * erx_p * 0.98, ecy - ery_p * 0.86,
        )
        ctx.stroke()

        # Soft delicate lower eyelid contour line + subtle outer lash tufts (NO harsh glasses look!)
        ctx.set_line_width(3.8)
        ctx.set_source_rgba(0.32, 0.16, 0.17, 0.62)
        ctx.move_to(ecx - side * erx_p * 0.72, ecy + ery_p * 0.82)
        ctx.curve_to(
            ecx, ecy + ery_p * 1.08,
            ecx + side * erx_p * 0.62, ecy + ery_p * 1.02,
            ecx + side * erx_p * 0.96, ecy + ery_p * 0.56,
        )
        ctx.stroke()
        # Subtle under-eye aegyo-sal shadow line
        ctx.set_line_width(3.0)
        ctx.set_source_rgba(0.68, 0.38, 0.36, 0.36)
        ctx.move_to(ecx - side * erx_p * 0.50, ecy + ery_p * 1.24)
        ctx.curve_to(ecx, ecy + ery_p * 1.42, ecx + side * erx_p * 0.45, ecy + ery_p * 1.36, ecx + side * erx_p * 0.72, ecy + ery_p * 1.12)
        ctx.stroke()

        hctx.set_line_cap(cairo.LINE_CAP_ROUND)
        hctx.set_line_width(7.0)
        hctx.set_source_rgba(1.0, 1.0, 1.0, 0.65)
        hctx.move_to(ecx - side * erx_p * 0.86, ecy - ery_p * 1.04)
        hctx.curve_to(
            ecx - side * erx_p * 0.24, ecy - ery_p * 1.56,
            ecx + side * erx_p * 0.45, ecy - ery_p * 1.48,
            ecx + side * erx_p * 0.98, ecy - ery_p * 0.86,
        )
        hctx.stroke()

    # Crisp confident smiling lip parting line (note: clean symmetric path!)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ctx.set_line_width(6.2)
    ctx.set_source_rgba(lip_deep[0] / 255.0, lip_deep[1] / 255.0, lip_deep[2] / 255.0, 0.92)
    ctx.move_to(mx - mw_p * 1.04, my - mh_p * 0.10)
    ctx.curve_to(mx - mw_p * 0.45, my + mh_p * 0.18, mx - mw_p * 0.14, my + mh_p * 0.18, mx, my + mh_p * 0.08)
    ctx.curve_to(mx + mw_p * 0.14, my + mh_p * 0.18, mx + mw_p * 0.45, my + mh_p * 0.18, mx + mw_p * 1.04, my - mh_p * 0.10)
    ctx.stroke()

    for side in (-1, 1):
        ctx.arc(mx + side * mw_p * 1.04, my - mh_p * 0.10, 4.8, 0, 2 * math.pi)
        ctx.set_source_rgba(0.42, 0.18, 0.20, 0.82)
        ctx.fill()

    hctx.set_line_width(8.0)
    hctx.set_source_rgba(1.0, 1.0, 1.0, 0.78)
    hctx.move_to(mx - mw_p * 1.02, my - mh_p * 0.10)
    hctx.curve_to(mx - mw_p * 0.40, my + mh_p * 0.16, mx + mw_p * 0.40, my + mh_p * 0.16, mx + mw_p * 1.02, my - mh_p * 0.10)
    hctx.stroke()

    # Composite Cairo linework over face albedo & heightmap
    vec_pil = cairo_to_pil(surf)
    vec_arr = np.asarray(vec_pil, dtype=np.float32)
    va = vec_arr[:, :, 3:4] / 255.0
    alb = alb * (1.0 - va) + vec_arr[:, :, :3] * va

    hvec = np.asarray(cairo_to_pil(hsurf), dtype=np.float32)[:, :, 3] / 255.0
    hmap = np.clip(hmap - hvec * 0.14, 0.0, 1.0)

    # Save 2048x2048 Face suite (Albedo, Normal, Displacement, Specular)
    alb_p = os.path.join(out_dir, f"{prefix}_face_albedo.png")
    nrm_p = os.path.join(out_dir, f"{prefix}_face_normal.png")
    dsp_p = os.path.join(out_dir, f"{prefix}_face_disp.png")
    spc_p = os.path.join(out_dir, f"{prefix}_face_spec.png")

    Image.fromarray(np.clip(alb, 0, 255).astype(np.uint8), "RGB").save(alb_p, optimize=True)
    nrm, disp = height_to_normal_and_disp(hmap, strength=2.6)
    nrm.save(nrm_p, optimize=True)
    disp.save(dsp_p, optimize=True)
    Image.fromarray(np.clip(spec, 0, 255).astype(np.uint8), "L").save(spc_p, optimize=True)

    return {"albedo": alb_p, "normal": nrm_p, "disp": dsp_p, "spec": spc_p}


# ---------------------------------------------------------------------------
# Anisotropic Painterly Anime Hair Texture Suite (Strand Albedo + Strand Normal!)
# ---------------------------------------------------------------------------
def paint_hair_strand_suite(out_dir, prefix, root_col, mid_col, tip_col, hi_col):
    """
    Generates 1024x1024 UV-aligned hair strand Albedo & Normal maps (V=0 root -> V=1 tip)
    producing rich painted anime hair strands (asuka-face.jpg copper-orange-gold!) with
    crisp individual lock striations and glossy angel-ring highlight bands!
    """
    os.makedirs(out_dir, exist_ok=True)
    W = H = 1024
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
    u = xs / W
    v = ys / H  # 0=root (top of UV), 1=tip (bottom)

    # Multi-frequency vertical strand fibers
    rng = np.random.default_rng(hash(prefix) & 0xFFFF)
    strand_1d = np.zeros(W, dtype=np.float32)
    for freq, amp in [(24, 0.35), (62, 0.30), (140, 0.22), (260, 0.13)]:
        phase = rng.uniform(0, 2 * math.pi)
        strand_1d += amp * np.sin(np.linspace(0, 2 * math.pi * freq, W) + phase)
    strand = np.tile(strand_1d[None, :], (H, 1))
    # Subtle lengthwise waviness
    strand = 0.5 + 0.5 * np.sin(strand * 3.1 + 0.6 * np.sin(v * 9.0))
    # Cross-section edge darkening so every 3D hair ribbon reads with crisp painted outline separation!
    edge_ao = 1.0 - 0.28 * ((2.0 * u - 1.0) ** 4)

    c0 = np.array(root_col, dtype=np.float32)
    c1 = np.array(mid_col, dtype=np.float32)
    c2 = np.array(tip_col, dtype=np.float32)
    ch = np.array(hi_col, dtype=np.float32)

    # Root -> mid -> sunlit tip color gradient
    base = np.where(
        v[:, :, None] < 0.45,
        c0 * (1.0 - v[:, :, None] / 0.45) + c1 * (v[:, :, None] / 0.45),
        c1 * (1.0 - (v[:, :, None] - 0.45) / 0.55) + c2 * ((v[:, :, None] - 0.45) / 0.55),
    )
    # Silky painterly strand contrast + subtle edge depth (clean illustrated hair like asuka-face.jpg!)
    edge_ao = 1.0 - 0.16 * ((2.0 * u - 1.0) ** 4)
    alb = base * (0.90 + 0.18 * strand[:, :, None]) * edge_ao[:, :, None]

    # Luminous anime crown highlight halo across upper hair (v ~ 0.16..0.30)
    zig = 0.035 * np.sin(u * 2.0 * math.pi * 8.0) + 0.018 * np.cos(u * 2.0 * math.pi * 19.0)
    halo1 = np.exp(-((v - (0.22 + zig)) / 0.055) ** 2) * (0.65 + 0.35 * strand)
    halo = np.clip(halo1, 0.0, 1.0)
    alb = alb * (1.0 - halo[:, :, None] * 0.52) + ch * (halo[:, :, None] * 0.74)

    # Save Albedo & subtle silky Strand Normal map
    alb_p = os.path.join(out_dir, f"{prefix}_hair_albedo.png")
    nrm_p = os.path.join(out_dir, f"{prefix}_hair_normal.png")
    Image.fromarray(np.clip(alb, 0, 255).astype(np.uint8), "RGB").save(alb_p, optimize=True)
    nrm, _ = height_to_normal_and_disp(strand * 0.35 + 0.15 * edge_ao, strength=1.4)
    nrm.save(nrm_p, optimize=True)
    return {"albedo": alb_p, "normal": nrm_p}


# ---------------------------------------------------------------------------
# ASUKA UNIT-02 PLUGSUIT + FACE + EYE + HAIR 2K TEXTURE SUITE
# ---------------------------------------------------------------------------
def paint_asuka_suite_v4(out_dir, props):
    """
    Generates complete production 2K PBR+Painterly texture set for Asuka faithful to
    ref/Asuka.jpg, ref/asuka-extra.jpg, ref/asuka-face.jpg, and texture_style_examples!
    """
    os.makedirs(out_dir, exist_ok=True)
    s = props["s"]
    W = H = 2048

    def P(x, z, back=False):
        u, v = body_world_to_uv(x, z, props, back=back)
        return u * W, (1.0 - v) * H

    # 1. Base crimson-scarlet Unit-02 lacquer plugsuit via Cairo vector canvas + heightfield!
    surf, ctx = new_cairo(W, H, (0.83, 0.075, 0.055, 1.0))
    hsurf, hctx = new_cairo(W, H, (0.50, 0.50, 0.50, 1.0))
    ssurf, sctx = new_cairo(W, H, (0.90, 0.90, 0.90, 1.0))  # high gloss lacquer!
    esurf, ectx = new_cairo(W, H, (0.0, 0.0, 0.0, 1.0))

    def poly(c_ctx, pts, fill=None, stroke=None, lw=4.0):
        c_ctx.new_path()
        c_ctx.move_to(*pts[0])
        for pt in pts[1:]:
            c_ctx.line_to(*pt)
        c_ctx.close_path()
        if fill:
            c_ctx.set_source_rgba(*fill)
            if stroke:
                c_ctx.fill_preserve()
            else:
                c_ctx.fill()
        if stroke:
            c_ctx.set_source_rgba(*stroke)
            c_ctx.set_line_width(lw)
            c_ctx.set_line_join(cairo.LINE_JOIN_ROUND)
            c_ctx.stroke()

    # Subtle sculpted torso crimson color richness (deeper scarlet along waist/sides, vibrant ruby across chest/thighs)
    for back in (False, True):
        # 2. Carbon-charcoal technical arm panels (upper arm -> mid forearm, ref/Asuka.jpg & asuka-extra.jpg!)
        for side in (-1, 1):
            sleeve = [
                P(side * 0.140 * s, 1.330 * s, back),
                P(side * 0.225 * s, 1.298 * s, back),
                P(side * 0.430 * s, 1.072 * s, back),
                P(side * 0.400 * s, 1.015 * s, back),
                P(side * 0.180 * s, 1.185 * s, back),
                P(side * 0.122 * s, 1.242 * s, back),
            ]
            poly(ctx, sleeve, fill=(0.085, 0.088, 0.115, 1.0), stroke=(0.03, 0.03, 0.04, 1.0), lw=4.0)
            poly(sctx, sleeve, fill=(0.62, 0.62, 0.62, 1.0))
            poly(hctx, sleeve, fill=(0.45, 0.45, 0.45, 1.0), stroke=(0.24, 0.24, 0.24, 1.0), lw=6.0)

            # Crimson deltoid shoulder cap over upper sleeve
            sh_cap = [
                P(side * 0.112 * s, 1.388 * s, back),
                P(side * 0.190 * s, 1.362 * s, back),
                P(side * 0.200 * s, 1.304 * s, back),
                P(side * 0.128 * s, 1.318 * s, back),
            ]
            poly(ctx, sh_cap, fill=(0.86, 0.085, 0.06, 1.0), stroke=(0.14, 0.02, 0.02, 1.0), lw=3.5)
            poly(sctx, sh_cap, fill=(0.94, 0.94, 0.94, 1.0))
            poly(hctx, sh_cap, fill=(0.56, 0.56, 0.56, 1.0), stroke=(0.28, 0.28, 0.28, 1.0), lw=5.0)

            # Crimson lower gauntlet / glove sleeve
            glv = [
                P(side * 0.342 * s, 1.148 * s, back),
                P(side * 0.600 * s, 1.050 * s, back),
                P(side * 0.600 * s, 0.870 * s, back),
                P(side * 0.312 * s, 1.072 * s, back),
            ]
            poly(ctx, glv, fill=(0.82, 0.072, 0.055, 1.0), stroke=(0.16, 0.02, 0.02, 1.0), lw=3.5)
            poly(sctx, glv, fill=(0.92, 0.92, 0.92, 1.0))
            poly(hctx, glv, fill=(0.54, 0.54, 0.54, 1.0), stroke=(0.30, 0.30, 0.30, 1.0), lw=5.0)

        # 3. High cobalt-indigo neck collar + red upper rim (ref/asuka-face.jpg!)
        collar = [
            P(-0.072 * s, 1.466 * s, back),
            P( 0.072 * s, 1.466 * s, back),
            P( 0.095 * s, 1.394 * s, back),
            P(-0.095 * s, 1.394 * s, back),
        ]
        poly(ctx, collar, fill=(0.08, 0.16, 0.44, 1.0), stroke=(0.03, 0.05, 0.16, 1.0), lw=4.0)
        poly(sctx, collar, fill=(0.86, 0.86, 0.86, 1.0))
        poly(hctx, collar, fill=(0.64, 0.64, 0.64, 1.0), stroke=(0.26, 0.26, 0.26, 1.0), lw=6.0)
        # Scarlet collar accent bands
        c_band = [
            P(-0.068 * s, 1.438 * s, back),
            P( 0.068 * s, 1.438 * s, back),
            P( 0.074 * s, 1.416 * s, back),
            P(-0.074 * s, 1.416 * s, back),
        ]
        poly(ctx, c_band, fill=(0.84, 0.08, 0.06, 1.0))

        # 4. Diagonal carbon-black armored thigh vents & glute stripes (front & back, exact ref/Asuka.jpg!)
        for side in (-1, 1):
            if not back:
                # Upper diagonal black outer-thigh vent stripe
                s1 = [
                    P(side * 0.172 * s, 0.865 * s, False),
                    P(side * 0.155 * s, 0.842 * s, False),
                    P(side * 0.102 * s, 0.728 * s, False),
                    P(side * 0.125 * s, 0.742 * s, False),
                ]
                s2 = [
                    P(side * 0.168 * s, 0.785 * s, False),
                    P(side * 0.152 * s, 0.762 * s, False),
                    P(side * 0.106 * s, 0.658 * s, False),
                    P(side * 0.126 * s, 0.672 * s, False),
                ]
                # Vertical technical seam down mid-thigh -> shin
                s_knee = [
                    P(side * 0.114 * s, 0.610 * s, False),
                    P(side * 0.128 * s, 0.610 * s, False),
                    P(side * 0.122 * s, 0.455 * s, False),
                    P(side * 0.110 * s, 0.455 * s, False),
                ]
                for spoly in (s1, s2):
                    poly(ctx, spoly, fill=(0.075, 0.078, 0.105, 1.0), stroke=(0.02, 0.02, 0.03, 1.0), lw=3.0)
                    poly(sctx, spoly, fill=(0.68, 0.68, 0.68, 1.0))
                    poly(hctx, spoly, fill=(0.40, 0.40, 0.40, 1.0), stroke=(0.22, 0.22, 0.22, 1.0), lw=5.0)
                poly(ctx, s_knee, fill=(0.24, 0.04, 0.04, 0.85), stroke=(0.06, 0.02, 0.02, 1.0), lw=2.0)
                poly(hctx, s_knee, fill=(0.44, 0.44, 0.44, 1.0), stroke=(0.26, 0.26, 0.26, 1.0), lw=4.0)
            else:
                # Back view matching ref/Asuka.jpg back: bold black diagonal hip/glute chevron straps + spine core!
                b1 = [
                    P(side * 0.042 * s, 0.925 * s, True),
                    P(side * 0.065 * s, 0.905 * s, True),
                    P(side * 0.172 * s, 0.775 * s, True),
                    P(side * 0.168 * s, 0.815 * s, True),
                ]
                b2 = [
                    P(side * 0.055 * s, 0.845 * s, True),
                    P(side * 0.078 * s, 0.825 * s, True),
                    P(side * 0.165 * s, 0.700 * s, True),
                    P(side * 0.160 * s, 0.735 * s, True),
                ]
                for bpoly in (b1, b2):
                    poly(ctx, bpoly, fill=(0.075, 0.078, 0.105, 1.0), stroke=(0.02, 0.02, 0.03, 1.0), lw=3.0)
                    poly(sctx, bpoly, fill=(0.68, 0.68, 0.68, 1.0))
                    poly(hctx, bpoly, fill=(0.40, 0.40, 0.40, 1.0), stroke=(0.22, 0.22, 0.22, 1.0), lw=5.0)

        # 5. Sleek charcoal plugsuit boot sole & heel cap (Z < 0.058*s)
        for side in (-1, 1):
            sole = [
                P(side * 0.040 * s, 0.052 * s, back),
                P(side * 0.145 * s, 0.052 * s, back),
                P(side * 0.145 * s, 0.000 * s, back),
                P(side * 0.040 * s, 0.000 * s, back),
            ]
            poly(ctx, sole, fill=(0.10, 0.09, 0.11, 1.0), stroke=(0.04, 0.03, 0.04, 1.0), lw=3.0)
            poly(sctx, sole, fill=(0.55, 0.55, 0.55, 1.0))

    # 6. FRONT CHEST SIGNATURE DETAILS (exact ref/Asuka.jpg & asuka-extra.jpg!)
    # 6a. Iconic bright emerald-green V-yoke collar plate with crisp dark metallic bezel
    v_yoke = [
        P(-0.118 * s, 1.364 * s, False),
        P(-0.024 * s, 1.334 * s, False),
        P( 0.000 * s, 1.320 * s, False),
        P( 0.024 * s, 1.334 * s, False),
        P( 0.118 * s, 1.364 * s, False),
        P( 0.112 * s, 1.336 * s, False),
        P( 0.000 * s, 1.296 * s, False),
        P(-0.112 * s, 1.336 * s, False),
    ]
    poly(ctx, v_yoke, fill=(0.06, 0.76, 0.18, 1.0), stroke=(0.06, 0.10, 0.08, 1.0), lw=5.5)
    poly(sctx, v_yoke, fill=(0.98, 0.98, 0.98, 1.0))
    poly(hctx, v_yoke, fill=(0.76, 0.76, 0.76, 1.0), stroke=(0.22, 0.22, 0.22, 1.0), lw=7.0)
    poly(ectx, v_yoke, fill=(0.04, 0.26, 0.08, 1.0))

    # 6b. Twin cobalt-blue chevron chest latches right below the collar (matching asuka-face.jpg!)
    for side in (-1, 1):
        latch = [
            P(side * 0.036 * s, 1.392 * s, False),
            P(side * 0.064 * s, 1.384 * s, False),
            P(side * 0.052 * s, 1.358 * s, False),
            P(side * 0.026 * s, 1.368 * s, False),
        ]
        poly(ctx, latch, fill=(0.10, 0.22, 0.56, 1.0), stroke=(0.04, 0.06, 0.16, 1.0), lw=3.0)
        poly(hctx, latch, fill=(0.74, 0.74, 0.74, 1.0), stroke=(0.24, 0.24, 0.24, 1.0), lw=4.0)

    # 6c. Vibrant contoured tangerine-orange breast cups (high-gloss molded plugsuit shells!)
    for side in (-1, 1):
        cx_b, cy_b = P(side * 0.064 * s, 1.250 * s, False)
        rx_b = abs(P(0.052 * s, 1.250 * s, False)[0] - P(0.0, 1.250 * s, False)[0])
        ry_b = abs(P(0.0, 1.298 * s, False)[1] - P(0.0, 1.250 * s, False)[1])
        ctx.save()
        ctx.translate(cx_b, cy_b)
        ctx.scale(rx_b, ry_b)
        pat = cairo.RadialGradient(-0.18 * side, -0.25, 0.10, 0.0, 0.0, 1.05)
        pat.add_color_stop_rgba(0.0, 1.00, 0.62, 0.10, 1.0)
        pat.add_color_stop_rgba(0.65, 0.96, 0.44, 0.06, 1.0)
        pat.add_color_stop_rgba(1.0, 0.78, 0.22, 0.03, 1.0)
        ctx.arc(0, 0, 1.0, 0, 2 * math.pi)
        ctx.set_source(pat)
        ctx.fill_preserve()
        ctx.set_source_rgba(0.18, 0.03, 0.02, 0.92)
        ctx.set_line_width(4.5 / rx_b)
        ctx.stroke()
        ctx.restore()

        hctx.save()
        hctx.translate(cx_b, cy_b)
        hctx.scale(rx_b, ry_b)
        hctx.arc(0, 0, 1.0, 0, 2 * math.pi)
        hctx.set_source_rgba(0.74, 0.74, 0.74, 1.0)
        hctx.fill_preserve()
        hctx.set_source_rgba(0.22, 0.22, 0.22, 1.0)
        hctx.set_line_width(6.0 / rx_b)
        hctx.stroke()
        hctx.restore()

        sctx.save()
        sctx.translate(cx_b, cy_b)
        sctx.scale(rx_b, ry_b)
        sctx.arc(0, 0, 1.0, 0, 2 * math.pi)
        sctx.set_source_rgba(0.99, 0.99, 0.99, 1.0)
        sctx.fill()
        sctx.restore()

    # 6d. Crisp '02' Unit-02 sternum stencil right between collar yoke and bust!
    p02 = P(0.0, 1.288 * s, False)
    ctx.save()
    ctx.select_font_face("DejaVu Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
    ctx.set_font_size(27.0)
    ext = ctx.text_extents("02")
    ctx.move_to(p02[0] - ext.width * 0.5 - ext.x_bearing, p02[1] - ext.height * 0.5 - ext.y_bearing)
    ctx.set_source_rgba(0.06, 0.06, 0.08, 0.95)
    ctx.show_text("02")
    ctx.restore()

    # 6e. Vertical sleek black center torso seam & sculpted side-rib technical piping
    p_s0 = P(0.0, 1.220 * s, False)
    p_s1 = P(0.0, 0.920 * s, False)
    ctx.set_line_width(5.5)
    ctx.set_source_rgba(0.08, 0.05, 0.07, 0.92)
    ctx.move_to(*p_s0)
    ctx.line_to(*p_s1)
    ctx.stroke()
    hctx.set_line_width(7.0)
    hctx.set_source_rgba(0.26, 0.26, 0.26, 1.0)
    hctx.move_to(*p_s0)
    hctx.line_to(*p_s1)
    hctx.stroke()

    # 6f. Dark metallic circular pressure valves on deltoids & lower ribs (ref/Asuka.jpg & asuka-extra.jpg!)
    for (vx, vz) in [(-0.148, 1.345), (0.148, 1.345), (-0.082, 1.182), (0.082, 1.182)]:
        px, py = P(vx * s, vz * s, False)
        ctx.arc(px, py, 14.0, 0, 2 * math.pi)
        ctx.set_source_rgba(0.14, 0.15, 0.19, 1.0)
        ctx.fill_preserve()
        ctx.set_source_rgba(0.03, 0.03, 0.05, 1.0)
        ctx.set_line_width(3.0)
        ctx.stroke()
        ctx.arc(px, py, 7.5, 0, 2 * math.pi)
        ctx.set_source_rgba(0.45, 0.48, 0.56, 1.0)
        ctx.fill()
        hctx.arc(px, py, 14.0, 0, 2 * math.pi)
        hctx.set_source_rgba(0.76, 0.76, 0.76, 1.0)
        hctx.fill()

    # 6g. Back charcoal spine tech-core panel (ref/Asuka.jpg back view!)
    back_core = [
        P(-0.056 * s, 1.345 * s, True),
        P( 0.056 * s, 1.345 * s, True),
        P( 0.044 * s, 1.175 * s, True),
        P( 0.022 * s, 1.070 * s, True),
        P(-0.022 * s, 1.070 * s, True),
        P(-0.044 * s, 1.175 * s, True),
    ]
    poly(ctx, back_core, fill=(0.08, 0.08, 0.11, 1.0), stroke=(0.03, 0.03, 0.04, 1.0), lw=4.0)
    poly(hctx, back_core, fill=(0.38, 0.38, 0.38, 1.0), stroke=(0.20, 0.20, 0.20, 1.0), lw=6.0)
    poly(sctx, back_core, fill=(0.65, 0.65, 0.65, 1.0))

    # Convert Cairo canvases to NumPy & apply subtle WoW-style painterly shading + edge gloss!
    alb_arr = np.asarray(cairo_to_pil(surf).convert("RGB"), dtype=np.float32)
    h_arr = np.asarray(cairo_to_pil(hsurf).convert("L"), dtype=np.float32) / 255.0
    sp_arr = np.asarray(cairo_to_pil(ssurf).convert("L"), dtype=np.uint8)
    em_pil = cairo_to_pil(esurf).convert("RGB")

    # Silky fine lacquer sheen (ultra-fine micro-grain — zero blotchy patches on smooth Unit-02 suit!)
    brush = painterly_brush_field(H, W, seed=202, aniso_x=1.0, aniso_y=2.5)
    alb_arr = np.clip(alb_arr * (1.0 + brush[:, :, None] * 0.012), 0, 255)
    alb_u8 = add_wow_edge_wear_and_ao(alb_arr, h_arr, edge_boost=0.22, ao_strength=0.36,
                                      warm_edge=(1.12, 0.96, 0.88), cool_ao=(0.42, 0.16, 0.32))

    body_alb_p = os.path.join(out_dir, "asuka_body_albedo.png")
    body_nrm_p = os.path.join(out_dir, "asuka_body_normal.png")
    body_dsp_p = os.path.join(out_dir, "asuka_body_disp.png")
    body_spc_p = os.path.join(out_dir, "asuka_body_spec.png")
    body_emi_p = os.path.join(out_dir, "asuka_body_emissive.png")

    Image.fromarray(alb_u8, "RGB").save(body_alb_p, optimize=True)
    nrm, disp = height_to_normal_and_disp(h_arr + brush * 0.008, strength=3.4)
    nrm.save(body_nrm_p, optimize=True)
    disp.save(body_dsp_p, optimize=True)
    Image.fromarray(sp_arr, "L").save(body_spc_p, optimize=True)
    em_pil.save(body_emi_p, optimize=True)

    # Paint Face 2K suite + 1K Sapphire Eye Iris + 1K Fiery Copper-Gold Hair suite!
    face_paths = paint_anime_face_suite(out_dir, "asuka", props, style="asuka")
    eye_path = paint_3d_eye_iris_texture(
        os.path.join(out_dir, "asuka_eye_iris.png"),
        iris_dark=(12, 34, 132),
        iris_mid=(24, 92, 236),
        iris_glow=(72, 186, 255),
        iris_rim=(10, 20, 66),
        pupil_r=0.22,
    )
    hair_paths = paint_hair_strand_suite(
        out_dir, "asuka",
        root_col=(182, 62, 10),
        mid_col=(236, 114, 14),
        tip_col=(246, 152, 24),
        hi_col=(255, 232, 92),
    )

    return {
        "body_albedo": body_alb_p, "body_normal": body_nrm_p, "body_disp": body_dsp_p,
        "body_spec": body_spc_p, "body_emissive": body_emi_p,
        "face": face_paths, "eye": eye_path, "hair": hair_paths,
    }


# ---------------------------------------------------------------------------
# CHARLOTTE 2K WOW-STYLE WORN STEEL, LEATHER, ROYAL TABARD, FACE & HAIR SUITE
# ---------------------------------------------------------------------------
def paint_charlotte_suite_v4(out_dir, props):
    """
    Paints Charlotte's 2K WoW-painterly worn steel greaves/cuirass, black fencing undersuit &
    gloves, richly gold-embroidered pleated royal-blue tabard, noblewoman anime face, sapphire-
    emerald eyes, and golden-blonde hair!
    """
    os.makedirs(out_dir, exist_ok=True)
    s = props["s"]
    W = H = 2048

    def P(x, z, back=False):
        u, v = body_world_to_uv(x, z, props, back=back)
        return u * W, (1.0 - v) * H

    # Base: sleek dark navy-charcoal fencing bodysuit & leather gloves
    surf, ctx = new_cairo(W, H, (0.095, 0.105, 0.145, 1.0))
    hsurf, hctx = new_cairo(W, H, (0.46, 0.46, 0.46, 1.0))
    ssurf, sctx = new_cairo(W, H, (0.48, 0.48, 0.48, 1.0))
    metal_mask = np.zeros((H, W), dtype=np.float32)

    def poly(c_ctx, pts, fill=None, stroke=None, lw=4.0):
        c_ctx.new_path()
        c_ctx.move_to(*pts[0])
        for pt in pts[1:]:
            c_ctx.line_to(*pt)
        c_ctx.close_path()
        if fill:
            c_ctx.set_source_rgba(*fill)
            if stroke:
                c_ctx.fill_preserve()
            else:
                c_ctx.fill()
        if stroke:
            c_ctx.set_source_rgba(*stroke)
            c_ctx.set_line_width(lw)
            c_ctx.set_line_join(cairo.LINE_JOIN_ROUND)
            c_ctx.stroke()

    for back in (False, True):
        # 1. Royal-blue high-neck collar + aristocratic chest undersuit (peeking cleanly above cuirass!)
        neck_u = [
            P(-0.085 * s, 1.466 * s, back),
            P( 0.085 * s, 1.466 * s, back),
            P( 0.120 * s, 1.365 * s, back),
            P(-0.120 * s, 1.365 * s, back),
        ]
        poly(ctx, neck_u, fill=(0.09, 0.21, 0.58, 1.0), stroke=(0.82, 0.66, 0.22, 1.0), lw=4.5)
        poly(hctx, neck_u, fill=(0.56, 0.56, 0.56, 1.0), stroke=(0.72, 0.72, 0.72, 1.0), lw=5.0)
        # Exposed delicate skin at neck above collar (z > 1.425*s)
        skin_nk = [
            P(-0.072 * s, 1.472 * s, back),
            P( 0.072 * s, 1.472 * s, back),
            P( 0.072 * s, 1.412 * s, back),
            P(-0.072 * s, 1.412 * s, back),
        ]
        poly(ctx, skin_nk, fill=(0.98, 0.85, 0.78, 1.0))
        poly(sctx, skin_nk, fill=(0.28, 0.28, 0.28, 1.0))

        # 2. Gleaming steel vambraces on forearms + black long fencing gloves on hands/elbows
        for side in (-1, 1):
            vamb = [
                P(side * 0.285 * s, 1.180 * s, back),
                P(side * 0.410 * s, 1.080 * s, back),
                P(side * 0.375 * s, 1.005 * s, back),
                P(side * 0.250 * s, 1.100 * s, back),
            ]
            poly(ctx, vamb, fill=(0.72, 0.77, 0.86, 1.0), stroke=(0.24, 0.28, 0.36, 1.0), lw=4.5)
            poly(hctx, vamb, fill=(0.72, 0.72, 0.72, 1.0), stroke=(0.30, 0.30, 0.30, 1.0), lw=6.0)
            poly(sctx, vamb, fill=(0.94, 0.94, 0.94, 1.0))

        # 3. Sculpted silver-steel knee cops & greaves (from z=0.52*s down to z=0.10*s)
        for side in (-1, 1):
            greave = [
                P(side * 0.032 * s, 0.525 * s, back),
                P(side * 0.148 * s, 0.525 * s, back),
                P(side * 0.142 * s, 0.105 * s, back),
                P(side * 0.038 * s, 0.105 * s, back),
            ]
            poly(ctx, greave, fill=(0.72, 0.78, 0.88, 1.0), stroke=(0.22, 0.26, 0.36, 1.0), lw=5.0)
            poly(hctx, greave, fill=(0.74, 0.74, 0.74, 1.0), stroke=(0.26, 0.26, 0.26, 1.0), lw=7.0)
            poly(sctx, greave, fill=(0.95, 0.95, 0.95, 1.0))
            # Center steel ridge down greave
            p0 = P(side * 0.088 * s, 0.510 * s, back)
            p1 = P(side * 0.088 * s, 0.120 * s, back)
            hctx.set_line_width(10.0)
            hctx.set_source_rgba(0.90, 0.90, 0.90, 1.0)
            hctx.move_to(*p0)
            hctx.line_to(*p1)
            hctx.stroke()

            # Sleek glossy black aristocratic stiletto boots (z < 0.11*s)
            boot = [
                P(side * 0.030 * s, 0.115 * s, back),
                P(side * 0.150 * s, 0.115 * s, back),
                P(side * 0.150 * s, 0.000 * s, back),
                P(side * 0.030 * s, 0.000 * s, back),
            ]
            poly(ctx, boot, fill=(0.07, 0.075, 0.105, 1.0), stroke=(0.03, 0.03, 0.04, 1.0), lw=3.0)
            poly(sctx, boot, fill=(0.78, 0.78, 0.78, 1.0))

    alb_arr = np.asarray(cairo_to_pil(surf).convert("RGB"), dtype=np.float32)
    h_arr = np.asarray(cairo_to_pil(hsurf).convert("L"), dtype=np.float32) / 255.0
    sp_arr = np.asarray(cairo_to_pil(ssurf).convert("L"), dtype=np.uint8)
    metal_mask = (h_arr > 0.65).astype(np.float32)

    brush = painterly_brush_field(H, W, seed=404, aniso_x=1.5, aniso_y=3.0)
    alb_arr = np.clip(alb_arr * (1.0 + brush[:, :, None] * 0.045), 0, 255)
    alb_u8 = add_wow_edge_wear_and_ao(alb_arr, h_arr, edge_boost=0.28, ao_strength=0.36,
                                      warm_edge=(1.08, 1.12, 1.20), cool_ao=(0.36, 0.40, 0.56))
    alb_u8, h_arr, sp_arr = add_micro_scratches(alb_u8, h_arr, sp_arr, metal_mask, count=110, seed=412, metal=True)

    b_alb = os.path.join(out_dir, "charlotte_body_albedo.png")
    b_nrm = os.path.join(out_dir, "charlotte_body_normal.png")
    b_dsp = os.path.join(out_dir, "charlotte_body_disp.png")
    b_spc = os.path.join(out_dir, "charlotte_body_spec.png")
    Image.fromarray(alb_u8, "RGB").save(b_alb, optimize=True)
    nrm, disp = height_to_normal_and_disp(h_arr + brush * 0.010, strength=3.6)
    nrm.save(b_nrm, optimize=True)
    disp.save(b_dsp, optimize=True)
    Image.fromarray(sp_arr, "L").save(b_spc, optimize=True)

    # 4. Dedicated 1024x1024 WoW-style Worn Steel Armor Texture (for Cuirass & Layered Pauldrons!)
    MA = 1024
    msurf, mctx = new_cairo(MA, MA, (0.76, 0.81, 0.90, 1.0))
    mhsurf, mhctx = new_cairo(MA, MA, (0.55, 0.55, 0.55, 1.0))
    # Subtle gunmetal lower band + riveted edge border (matching ref/char2.png pauldrons & cuirass!)
    mctx.set_source_rgba(0.32, 0.38, 0.50, 1.0)
    mctx.rectangle(0, MA * 0.82, MA, MA * 0.18)
    mctx.fill()
    # Gold aristocratic inlay trim along rim
    mctx.set_source_rgba(0.86, 0.68, 0.24, 1.0)
    mctx.rectangle(0, MA * 0.79, MA, MA * 0.032)
    mctx.fill()
    mhctx.set_source_rgba(0.82, 0.82, 0.82, 1.0)
    mhctx.rectangle(0, MA * 0.79, MA, MA * 0.035)
    mhctx.fill()
    # Rivet studs row
    for rx_i in range(12):
        rxp = (rx_i + 0.5) * (MA / 12.0)
        mctx.arc(rxp, MA * 0.89, 14.0, 0, 2 * math.pi)
        mctx.set_source_rgba(0.18, 0.22, 0.30, 1.0)
        mctx.fill()
        mctx.arc(rxp - 2.0, MA * 0.89 - 2.0, 8.5, 0, 2 * math.pi)
        mctx.set_source_rgba(0.86, 0.90, 0.98, 1.0)
        mctx.fill()
        mhctx.arc(rxp, MA * 0.89, 14.0, 0, 2 * math.pi)
        mhctx.set_source_rgba(0.92, 0.92, 0.92, 1.0)
        mhctx.fill()

    m_alb = np.asarray(cairo_to_pil(msurf).convert("RGB"), dtype=np.float32)
    m_h = np.asarray(cairo_to_pil(mhsurf).convert("L"), dtype=np.float32) / 255.0
    m_sp = np.full((MA, MA), 235, dtype=np.uint8)
    mb = painterly_brush_field(MA, MA, seed=450, aniso_x=3.0, aniso_y=1.2)
    m_alb = np.clip(m_alb * (1.0 + mb[:, :, None] * 0.065), 0, 255)
    m_u8 = add_wow_edge_wear_and_ao(m_alb, m_h, edge_boost=0.30, ao_strength=0.38,
                                    warm_edge=(1.10, 1.14, 1.24), cool_ao=(0.30, 0.35, 0.52))
    m_u8, m_h, m_sp = add_micro_scratches(m_u8, m_h, m_sp, np.ones((MA, MA), dtype=np.float32), count=140, seed=455, metal=True)
    arm_alb_p = os.path.join(out_dir, "charlotte_armor_albedo.png")
    arm_nrm_p = os.path.join(out_dir, "charlotte_armor_normal.png")
    arm_spc_p = os.path.join(out_dir, "charlotte_armor_spec.png")
    Image.fromarray(m_u8, "RGB").save(arm_alb_p, optimize=True)
    mnrm, _ = height_to_normal_and_disp(m_h + mb * 0.015, strength=3.8)
    mnrm.save(arm_nrm_p, optimize=True)
    Image.fromarray(m_sp, "L").save(arm_spc_p, optimize=True)

    # 5. Royal-Blue Gold-Trimmed Baroque Tabard Texture (1024x1024)
    TW = TH = 1024
    tsurf, tctx = new_cairo(TW, TH, (0.09, 0.22, 0.62, 1.0))
    thsurf, thctx = new_cairo(TW, TH, (0.50, 0.50, 0.50, 1.0))
    # Subtle woven damask vertical pleats
    for ix in range(1, 8):
        px = ix * TW / 8.0
        tctx.set_line_width(14.0)
        tctx.set_source_rgba(0.05, 0.12, 0.40, 0.38)
        tctx.move_to(px, 0)
        tctx.line_to(px, TH)
        tctx.stroke()
    # Ornate antique-gold border along left, right & bottom hems (ref/char2.png!)
    bw = 74.0
    tctx.set_source_rgba(0.90, 0.72, 0.20, 1.0)
    tctx.rectangle(0, 0, bw, TH)
    tctx.rectangle(TW - bw, 0, bw, TH)
    tctx.rectangle(0, TH - 96.0, TW, 96.0)
    tctx.fill()
    # Crisp dark embroidery inner stitch border
    tctx.set_source_rgba(0.32, 0.20, 0.05, 0.90)
    tctx.set_line_width(8.0)
    tctx.rectangle(bw + 6.0, 0, TW - 2 * bw - 12.0, TH - 102.0)
    tctx.stroke()
    # Height relief on gold trim
    thctx.set_source_rgba(0.76, 0.76, 0.76, 1.0)
    thctx.rectangle(0, 0, bw, TH)
    thctx.rectangle(TW - bw, 0, bw, TH)
    thctx.rectangle(0, TH - 96.0, TW, 96.0)
    thctx.fill()

    t_alb = np.asarray(cairo_to_pil(tsurf).convert("RGB"), dtype=np.float32)
    t_h = np.asarray(cairo_to_pil(thsurf).convert("L"), dtype=np.float32) / 255.0
    tb = painterly_brush_field(TH, TW, seed=480, aniso_x=1.2, aniso_y=4.5)
    t_alb = np.clip(t_alb * (1.0 + tb[:, :, None] * 0.055), 0, 255)
    t_u8 = add_wow_edge_wear_and_ao(t_alb, t_h, edge_boost=0.22, ao_strength=0.35)
    tab_alb_p = os.path.join(out_dir, "charlotte_tabard_albedo.png")
    tab_nrm_p = os.path.join(out_dir, "charlotte_tabard_normal.png")
    Image.fromarray(t_u8, "RGB").save(tab_alb_p, optimize=True)
    tnrm, _ = height_to_normal_and_disp(t_h + tb * 0.018, strength=3.0)
    tnrm.save(tab_nrm_p, optimize=True)

    # 6. Noblewoman Face 2K suite + Aristocratic Emerald-Blue Eye Iris + Golden-Blonde Hair!
    face_paths = paint_anime_face_suite(out_dir, "charlotte", props, style="charlotte")
    eye_path = paint_3d_eye_iris_texture(
        os.path.join(out_dir, "charlotte_eye_iris.png"),
        iris_dark=(16, 56, 108),
        iris_mid=(34, 134, 212),
        iris_glow=(108, 218, 248),
        iris_rim=(12, 26, 54),
        pupil_r=0.20,
    )
    hair_paths = paint_hair_strand_suite(
        out_dir, "charlotte",
        root_col=(186, 132, 30),
        mid_col=(236, 188, 56),
        tip_col=(248, 214, 96),
        hi_col=(255, 248, 178),
    )

    return {
        "body_albedo": b_alb, "body_normal": b_nrm, "body_disp": b_dsp, "body_spec": b_spc,
        "armor_albedo": arm_alb_p, "armor_normal": arm_nrm_p, "armor_spec": arm_spc_p,
        "tabard_albedo": tab_alb_p, "tabard_normal": tab_nrm_p,
        "face": face_paths, "eye": eye_path, "hair": hair_paths,
    }


# ---------------------------------------------------------------------------
# HANZO HATTORI 2K WOW-STYLE SHINOBI ARMOR, CHAINMAIL, BRONZE-GOLD & HOOD SUITE
# ---------------------------------------------------------------------------
def paint_hanzo_suite_v4(out_dir, props):
    """
    Paints Hanzo's 2K WoW-painterly pine-teal shinobi vest & hakama, woven bronze-tan chainmail
    sleeves (ref/char1.png!), weathered antique-gold trim & shin guards, crimson sash, hooded
    cowl + fierce amber-gold 3D eyes!
    """
    os.makedirs(out_dir, exist_ok=True)
    s = props["s"]
    W = H = 2048

    def P(x, z, back=False):
        u, v = body_world_to_uv(x, z, props, back=back)
        return u * W, (1.0 - v) * H

    # Base: deep weathered pine-teal shinobi cloth/armor (exact ref/char1.png color!)
    surf, ctx = new_cairo(W, H, (0.095, 0.255, 0.235, 1.0))
    hsurf, hctx = new_cairo(W, H, (0.50, 0.50, 0.50, 1.0))
    ssurf, sctx = new_cairo(W, H, (0.45, 0.45, 0.45, 1.0))

    def poly(c_ctx, pts, fill=None, stroke=None, lw=4.0):
        c_ctx.new_path()
        c_ctx.move_to(*pts[0])
        for pt in pts[1:]:
            c_ctx.line_to(*pt)
        c_ctx.close_path()
        if fill:
            c_ctx.set_source_rgba(*fill)
            if stroke:
                c_ctx.fill_preserve()
            else:
                c_ctx.fill()
        if stroke:
            c_ctx.set_source_rgba(*stroke)
            c_ctx.set_line_width(lw)
            c_ctx.set_line_join(cairo.LINE_JOIN_ROUND)
            c_ctx.stroke()

    for back in (False, True):
        # 1. Tactical segmented shinobi chest cuirass plates + gold piping (ref/char1.png!)
        vest = [
            P(-0.185 * s, 1.400 * s, back),
            P( 0.185 * s, 1.400 * s, back),
            P( 0.158 * s, 1.105 * s, back),
            P(-0.158 * s, 1.105 * s, back),
        ]
        poly(ctx, vest, fill=(0.075, 0.215, 0.205, 1.0), stroke=(0.82, 0.65, 0.22, 1.0), lw=7.0)
        poly(hctx, vest, fill=(0.64, 0.64, 0.64, 1.0), stroke=(0.28, 0.28, 0.28, 1.0), lw=8.0)
        poly(sctx, vest, fill=(0.68, 0.68, 0.68, 1.0))

        # Horizontal chest & center gold armor seams
        for (p0, p1) in [
            (P(-0.175 * s, 1.320 * s, back), P(0.175 * s, 1.320 * s, back)),
            (P( 0.000 * s, 1.320 * s, back), P(0.000 * s, 1.110 * s, back)),
            (P(-0.155 * s, 1.215 * s, back), P(0.155 * s, 1.215 * s, back)),
        ]:
            ctx.set_line_width(7.0)
            ctx.set_source_rgba(0.84, 0.66, 0.22, 1.0)
            ctx.move_to(*p0)
            ctx.line_to(*p1)
            ctx.stroke()
            hctx.set_line_width(9.0)
            hctx.set_source_rgba(0.76, 0.76, 0.76, 1.0)
            hctx.move_to(*p0)
            hctx.line_to(*p1)
            hctx.stroke()

        # 2. Crimson waist sash (obi) band around waist (z=1.02..1.11*s)
        obi = [
            P(-0.168 * s, 1.115 * s, back),
            P( 0.168 * s, 1.115 * s, back),
            P( 0.174 * s, 1.015 * s, back),
            P(-0.174 * s, 1.015 * s, back),
        ]
        poly(ctx, obi, fill=(0.74, 0.11, 0.10, 1.0), stroke=(0.86, 0.68, 0.22, 1.0), lw=6.0)
        poly(hctx, obi, fill=(0.68, 0.68, 0.68, 1.0), stroke=(0.28, 0.28, 0.28, 1.0), lw=7.0)
        poly(sctx, obi, fill=(0.40, 0.40, 0.40, 1.0))

        # 3. Exposed woven tan-bronze chainmail (kusari) on upper arms (EXACT ref/char1_bottom.png!)
        for side in (-1, 1):
            chain_arm = [
                P(side * 0.215 * s, 1.385 * s, back),
                P(side * 0.395 * s, 1.250 * s, back),
                P(side * 0.355 * s, 1.145 * s, back),
                P(side * 0.185 * s, 1.275 * s, back),
            ]
            poly(ctx, chain_arm, fill=(0.48, 0.35, 0.24, 1.0), stroke=(0.14, 0.10, 0.08, 1.0), lw=4.0)
            poly(hctx, chain_arm, fill=(0.44, 0.44, 0.44, 1.0))
            poly(sctx, chain_arm, fill=(0.72, 0.72, 0.72, 1.0))

            # Dark charcoal fingerless tactical ninja gloves on hands
            glv = [
                P(side * 0.460 * s, 1.125 * s, back),
                P(side * 0.610 * s, 1.040 * s, back),
                P(side * 0.610 * s, 0.850 * s, back),
                P(side * 0.420 * s, 1.045 * s, back),
            ]
            poly(ctx, glv, fill=(0.11, 0.12, 0.14, 1.0), stroke=(0.04, 0.04, 0.05, 1.0), lw=3.0)
            poly(sctx, glv, fill=(0.46, 0.46, 0.46, 1.0))

            # Dark strapped shinobi tabi boots (Z < 0.095*s)
            tabi = [
                P(side * 0.032 * s, 0.098 * s, back),
                P(side * 0.175 * s, 0.098 * s, back),
                P(side * 0.175 * s, 0.000 * s, back),
                P(side * 0.032 * s, 0.000 * s, back),
            ]
            poly(ctx, tabi, fill=(0.09, 0.10, 0.11, 1.0), stroke=(0.80, 0.62, 0.20, 1.0), lw=4.0)
            poly(sctx, tabi, fill=(0.42, 0.42, 0.42, 1.0))

    alb_arr = np.asarray(cairo_to_pil(surf).convert("RGB"), dtype=np.float32)
    h_arr = np.asarray(cairo_to_pil(hsurf).convert("L"), dtype=np.float32) / 255.0
    sp_arr = np.asarray(cairo_to_pil(ssurf).convert("L"), dtype=np.uint8)

    # Procedural hexagonal/diamond woven chainmail pattern stamped strictly onto chainmail sleeves!
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
    is_chain = ((alb_arr[:, :, 0] > 95) & (alb_arr[:, :, 0] < 155) & (alb_arr[:, :, 1] > 65) & (alb_arr[:, :, 1] < 115)).astype(np.float32)
    cm_mesh = np.sin(xs * 0.55 + ys * 0.55) * np.sin(xs * 0.55 - ys * 0.55)
    cm_rings = np.clip((cm_mesh + 0.35) * 1.4, 0.0, 1.0)
    alb_arr = alb_arr * (1.0 - is_chain[:, :, None] * 0.45 * (1.0 - cm_rings[:, :, None]))
    h_arr = np.clip(h_arr + is_chain * (cm_rings - 0.5) * 0.24, 0.0, 1.0)

    brush = painterly_brush_field(H, W, seed=505, aniso_x=1.6, aniso_y=3.2)
    alb_arr = np.clip(alb_arr * (1.0 + brush[:, :, None] * 0.055), 0, 255)
    alb_u8 = add_wow_edge_wear_and_ao(alb_arr, h_arr, edge_boost=0.24, ao_strength=0.38,
                                      warm_edge=(1.12, 1.06, 0.88), cool_ao=(0.24, 0.30, 0.38))
    armor_mask = (h_arr > 0.60).astype(np.float32)
    alb_u8, h_arr, sp_arr = add_micro_scratches(alb_u8, h_arr, sp_arr, armor_mask, count=120, seed=511, metal=True)

    b_alb = os.path.join(out_dir, "hanzo_body_albedo.png")
    b_nrm = os.path.join(out_dir, "hanzo_body_normal.png")
    b_dsp = os.path.join(out_dir, "hanzo_body_disp.png")
    b_spc = os.path.join(out_dir, "hanzo_body_spec.png")
    Image.fromarray(alb_u8, "RGB").save(b_alb, optimize=True)
    nrm, disp = height_to_normal_and_disp(h_arr + brush * 0.014, strength=3.8)
    nrm.save(b_nrm, optimize=True)
    disp.save(b_dsp, optimize=True)
    Image.fromarray(sp_arr, "L").save(b_spc, optimize=True)

    # 4. Weathered Antique-Gold Armor Plate Texture (for Gauntlets, Shin Guards, Hachigane!)
    GA = 1024
    gsurf, gctx = new_cairo(GA, GA, (0.82, 0.63, 0.19, 1.0))
    ghsurf, ghctx = new_cairo(GA, GA, (0.56, 0.56, 0.56, 1.0))
    # Dark hammered bevel border + recessed engraved horizontal lines
    gctx.set_source_rgba(0.32, 0.22, 0.08, 1.0)
    gctx.rectangle(0, 0, GA, 48)
    gctx.rectangle(0, GA - 56, GA, 56)
    gctx.fill()
    ghctx.set_source_rgba(0.28, 0.28, 0.28, 1.0)
    ghctx.rectangle(0, 44, GA, 14)
    ghctx.rectangle(0, GA - 62, GA, 14)
    ghctx.fill()
    g_alb = np.asarray(cairo_to_pil(gsurf).convert("RGB"), dtype=np.float32)
    g_h = np.asarray(cairo_to_pil(ghsurf).convert("L"), dtype=np.float32) / 255.0
    g_sp = np.full((GA, GA), 238, dtype=np.uint8)
    gb = painterly_brush_field(GA, GA, seed=530, aniso_x=2.6, aniso_y=1.2)
    g_alb = np.clip(g_alb * (1.0 + gb[:, :, None] * 0.07), 0, 255)
    g_u8 = add_wow_edge_wear_and_ao(g_alb, g_h, edge_boost=0.30, ao_strength=0.40,
                                    warm_edge=(1.22, 1.12, 0.86), cool_ao=(0.42, 0.30, 0.18))
    g_u8, g_h, g_sp = add_micro_scratches(g_u8, g_h, g_sp, np.ones((GA, GA), dtype=np.float32), count=145, seed=533, metal=True)
    gold_alb_p = os.path.join(out_dir, "hanzo_gold_albedo.png")
    gold_nrm_p = os.path.join(out_dir, "hanzo_gold_normal.png")
    gold_spc_p = os.path.join(out_dir, "hanzo_gold_spec.png")
    Image.fromarray(g_u8, "RGB").save(gold_alb_p, optimize=True)
    gnrm, _ = height_to_normal_and_disp(g_h + gb * 0.018, strength=3.8)
    gnrm.save(gold_nrm_p, optimize=True)
    Image.fromarray(g_sp, "L").save(gold_spc_p, optimize=True)

    # 5. Hanzo Hooded Cowl + Exposed Eye-Slit Skin Face Texture (2048x2048 aligned with head_world_to_uv!)
    FW = FH = 2048
    lm = get_face_landmarks(props, "hanzo")
    hrx = props["head_rx"]
    hry_f = props["head_ry_f"]

    def surf_y(x):
        t = clamp(x / (hrx * 1.02 + 1e-6), -0.95, 0.95)
        return -hry_f * 0.96 * math.sqrt(max(0.05, 1.0 - t * t))

    def fpx(x, z):
        u, v = head_world_to_uv(x, surf_y(x), z, props)
        return u * FW, (1.0 - v) * FH

    # Dark pine-slate wrapped shinobi cowl with cloth weave & folds
    fsurf, fctx = new_cairo(FW, FH, (0.085, 0.215, 0.205, 1.0))
    fhsurf, fhctx = new_cairo(FW, FH, (0.58, 0.58, 0.58, 1.0))
    # Horizontal cloth tension folds across lower face mask
    for k in range(8):
        z_f = props["z_chin"] + (k + 0.5) * 0.012 * s
        p0, p1 = fpx(-0.075 * s, z_f), fpx(0.075 * s, z_f)
        fctx.set_line_width(9.0)
        fctx.set_source_rgba(0.04, 0.11, 0.11, 0.55)
        fctx.move_to(*p0)
        fctx.line_to(*p1)
        fctx.stroke()
        fhctx.set_line_width(14.0)
        fhctx.set_source_rgba(0.32, 0.32, 0.32, 0.85)
        fhctx.move_to(*p0)
        fhctx.line_to(*p1)
        fhctx.stroke()

    # Crisp recessed eye-slit opening revealing fierce weathered tan shinobi skin around the 3D eyes!
    ez = lm["eye_z"]
    slit = [
        fpx(-0.056 * s, ez + 0.017 * s),
        fpx( 0.056 * s, ez + 0.017 * s),
        fpx( 0.052 * s, ez - 0.014 * s),
        fpx( 0.000 * s, ez - 0.010 * s),
        fpx(-0.052 * s, ez - 0.014 * s),
    ]
    poly(fctx, slit, fill=(0.91, 0.72, 0.58, 1.0), stroke=(0.03, 0.08, 0.08, 1.0), lw=9.0)
    poly(fhctx, slit, fill=(0.42, 0.42, 0.42, 1.0), stroke=(0.24, 0.24, 0.24, 1.0), lw=12.0)

    # Darken recessed socket interior so 3D amber-gold shinobi eyes gleam sharply!
    for side in (-1, 1):
        ecx, ecy = fpx(side * lm["eye_x"], ez)
        fctx.save()
        fctx.translate(ecx, ecy)
        fctx.scale(105.0, 56.0)
        fctx.arc(0, 0, 1.0, 0, 2 * math.pi)
        fctx.set_source_rgba(0.12, 0.08, 0.08, 0.92)
        fctx.fill()
        fctx.restore()

    f_alb = np.asarray(cairo_to_pil(fsurf).convert("RGB"), dtype=np.float32)
    f_h = np.asarray(cairo_to_pil(fhsurf).convert("L"), dtype=np.float32) / 255.0
    fb = painterly_brush_field(FH, FW, seed=560, aniso_x=2.0, aniso_y=1.5)
    f_alb = np.clip(f_alb * (1.0 + fb[:, :, None] * 0.05), 0, 255)
    f_u8 = add_wow_edge_wear_and_ao(f_alb, f_h, edge_boost=0.18, ao_strength=0.36)

    f_alb_p = os.path.join(out_dir, "hanzo_face_albedo.png")
    f_nrm_p = os.path.join(out_dir, "hanzo_face_normal.png")
    f_dsp_p = os.path.join(out_dir, "hanzo_face_disp.png")
    f_spc_p = os.path.join(out_dir, "hanzo_face_spec.png")
    Image.fromarray(f_u8, "RGB").save(f_alb_p, optimize=True)
    fnrm, fdsp = height_to_normal_and_disp(f_h + fb * 0.012, strength=3.2)
    fnrm.save(f_nrm_p, optimize=True)
    fdsp.save(f_dsp_p, optimize=True)
    Image.fromarray(np.full((FH, FW), 90, dtype=np.uint8), "L").save(f_spc_p, optimize=True)

    # Fierce amber-gold shinobi 3D eye iris!
    eye_path = paint_3d_eye_iris_texture(
        os.path.join(out_dir, "hanzo_eye_iris.png"),
        iris_dark=(110, 42, 8),
        iris_mid=(218, 118, 22),
        iris_glow=(255, 204, 68),
        iris_rim=(36, 14, 4),
        pupil_r=0.20,
    )

    return {
        "body_albedo": b_alb, "body_normal": b_nrm, "body_disp": b_dsp, "body_spec": b_spc,
        "gold_albedo": gold_alb_p, "gold_normal": gold_nrm_p, "gold_spec": gold_spc_p,
        "face": {"albedo": f_alb_p, "normal": f_nrm_p, "disp": f_dsp_p, "spec": f_spc_p},
        "eye": eye_path,
    }
