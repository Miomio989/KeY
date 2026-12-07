"""
KeY pipeline v3 - High-Resolution 2K PBR+Toon Body & 1K Anime Face Texture Painters.

Generates razor-sharp, reference-faithful UV textures for:
  - char3_asuka    (ref/Asuka.jpg: Unit-02 scarlet plugsuit, emerald yoke, orange bust cups, '02', black stripes, sapphire anime face)
  - char1_hanzo    (ref/char1.png: pine-teal shinobi armor, tan chainmail sleeves, bronze trim, fierce hooded shinobi face)
  - char2_charlotte(ref/char2.png: steel leg armor, dark undersuit, royal-blue gold-trimmed tabard, aristocratic blonde anime face)
"""
import os
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont


# ---------------------------------------------------------------------------
# Coordinate helpers matching mesh_anatomy.py UV layout!
# Body UV:
#   Front: u = 0.25 + (x / (0.62*s)) * 0.23,  v = 0.02 + (z / z_max) * 0.95
#   Back : u = 0.75 - (x / (0.62*s)) * 0.23,  v = 0.02 + (z / z_max) * 0.95
# PIL image: px = u * W, py = (1 - v) * H
# ---------------------------------------------------------------------------
def uv_to_px(u, v, W, H):
    return (u * W, (1.0 - v) * H)


def body_pt(x_m, z_m, s, z_max, W, H, back=False):
    xn = max(-1.0, min(1.0, x_m / (0.62 * s)))
    v = 0.02 + max(0.0, min(1.0, z_m / z_max)) * 0.95
    u = (0.75 - xn * 0.23) if back else (0.25 + xn * 0.23)
    return uv_to_px(u, v, W, H)


def height_to_normal(height_arr, strength=2.2):
    """Converts a 2D float height array (0..1) into an RGB tangent-space normal map."""
    gx = np.zeros_like(height_arr)
    gy = np.zeros_like(height_arr)
    gx[:, 1:-1] = (height_arr[:, 2:] - height_arr[:, :-2]) * 0.5 * strength
    gy[1:-1, :] = (height_arr[2:, :] - height_arr[:-2, :]) * 0.5 * strength
    nz = np.ones_like(height_arr)
    inv = 1.0 / np.sqrt(gx * gx + gy * gy + nz * nz + 1e-8)
    nx = (-gx * inv * 0.5 + 0.5) * 255.0
    ny = ( gy * inv * 0.5 + 0.5) * 255.0
    nz_ = (nz * inv * 0.5 + 0.5) * 255.0
    return Image.fromarray(np.stack([nx, ny, nz_], axis=-1).clip(0, 255).astype(np.uint8), "RGB")


# ---------------------------------------------------------------------------
# High-Craft Pixiv/Danbooru Anime Eye & Face Painter (1024x1024)
# Face UV layout in mesh_anatomy.py:
#   u = 0.5 + (atan2(x, -y+0.015s) / (pi*0.62)) * 0.45
#   v = 0.08 + ((z - (z_chin-0.012s)) / (z_top - (z_chin-0.012s))) * 0.86
# So:
#   Eye line:  v ~ 0.525 -> py ~ 0.475 * H (486)
#   Eye X:     u ~ 0.5 +/- 0.145 -> px ~ 364, 660
#   Nose tip:  v ~ 0.395 -> py ~ 0.605 * H (620)
#   Mouth:     v ~ 0.275 -> py ~ 0.725 * H (742)
# ---------------------------------------------------------------------------
def _draw_anime_eye(img, cx, cy, rx, ry, side_sign, iris_top, iris_mid, iris_bot,
                    lash_col=(28, 16, 22), brow_col=(150, 62, 20), fierce=0.0):
    """
    Paints a crisp, luminous anime eye with layered iris gradient, pupil, double specular
    catchlights, soft upper sclera shadow, winged lashes, and expressive brow!
    side_sign: -1 = viewer-left (char right), +1 = viewer-right (char left).
    """
    W, H = img.size
    lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    dr = ImageDraw.Draw(lay)

    # Sclera almond shape (slightly wider & taller for expressive anime proportions)
    sclera_pts = []
    for i in range(40):
        th = 2.0 * math.pi * i / 40
        c, s = math.cos(th), math.sin(th)
        # Slight upward outer wing & flatter lower lid
        y_off = -0.14 * ry * max(0.0, c * side_sign)
        if s > 0:
            # Lower lid slightly flatter
            py = cy + s * ry * 0.78 + y_off * 0.4
        else:
            # Upper lid rounded arch (slightly angled inward if fierce > 0)
            py = cy + s * ry * (1.0 - 0.18 * fierce * max(0.0, -c * side_sign)) + y_off
        px = cx + c * rx
        sclera_pts.append((px, py))

    # Crisp white sclera
    dr.polygon(sclera_pts, fill=(252, 250, 254, 255))

    # Build sclera alpha mask for clean iris clipping
    mask = Image.new("L", (W, H), 0)
    ImageDraw.Draw(mask).polygon(sclera_pts, fill=255)

    # Paint iris & sclera top-shadow inside clipped layer
    iris_lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    idr = ImageDraw.Draw(iris_lay)
    # Soft cool upper sclera shadow (subtle, cleanly blended)
    idr.rectangle([cx - rx - 6, cy - ry - 6, cx + rx + 6, cy - ry * 0.42], fill=(224, 228, 244, 150))

    # Iris ellipse (large, lustrous, slightly oval vertical)
    irx = rx * 0.60
    iry = ry * 0.88
    icx = cx - side_sign * rx * 0.04
    icy = cy + ry * 0.04
    # Outer dark iris rim
    idr.ellipse([icx - irx - 3, icy - iry - 3, icx + irx + 3, icy + iry + 3], fill=(18, 28, 62, 255))
    # Layered vertical iris gradient (deep dark top -> vivid mid -> glowing crescent bottom!)
    steps = 28
    for k in range(steps):
        t = k / (steps - 1)
        if t < 0.55:
            u = t / 0.55
            col = tuple(int(iris_top[c] * (1 - u) + iris_mid[c] * u) for c in range(3))
        else:
            u = (t - 0.55) / 0.45
            col = tuple(int(iris_mid[c] * (1 - u) + iris_bot[c] * u) for c in range(3))
        y0 = icy - iry + t * (2.0 * iry)
        y1 = y0 + (2.0 * iry / steps) + 1.5
        # chord width of ellipse at y
        dy = (0.5 * (y0 + y1) - icy) / (iry + 1e-6)
        if abs(dy) < 1.0:
            hw = irx * math.sqrt(max(0.0, 1.0 - dy * dy))
            idr.rectangle([icx - hw, y0, icx + hw, y1], fill=(*col, 255))

    # Glowing lower iris crescent (classic anime jewel shine!)
    idr.arc([icx - irx * 0.78, icy - iry * 0.55, icx + irx * 0.78, icy + iry * 0.86],
            start=18, end=162, fill=(*iris_bot, 235), width=max(5, int(ry * 0.20)))

    # Deep vertical-oval pupil
    prx, pry = irx * 0.36, iry * 0.40
    idr.ellipse([icx - prx, icy - pry, icx + prx, icy + pry], fill=(14, 18, 36, 255))

    # Upper rich jewel-tinted iris depth under upper lash (proper alpha_composite -> NEVER cloudy grey!)
    ishad = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(ishad).ellipse(
        [icx - irx * 0.96, icy - iry * 1.02, icx + irx * 0.96, icy - iry * 0.14],
        fill=(iris_top[0] // 2, iris_top[1] // 2, min(255, iris_top[2] + 10), 145),
    )
    iris_lay = Image.alpha_composite(iris_lay, ishad)
    idr = ImageDraw.Draw(iris_lay)

    # Crisp primary & secondary anime specular catchlights!
    hx1 = icx - irx * 0.36
    hy1 = icy - iry * 0.34
    idr.ellipse([hx1 - irx * 0.28, hy1 - iry * 0.22, hx1 + irx * 0.28, hy1 + iry * 0.22], fill=(255, 255, 255, 252))
    hx2 = icx + irx * 0.34
    hy2 = icy + iry * 0.32
    idr.ellipse([hx2 - irx * 0.14, hy2 - iry * 0.12, hx2 + irx * 0.14, hy2 + iry * 0.12], fill=(235, 250, 255, 235))
    # Tiny accent pinpoint
    idr.ellipse([icx + irx * 0.28 - 4, icy - iry * 0.44 - 4, icx + irx * 0.28 + 4, icy - iry * 0.44 + 4], fill=(255, 255, 255, 210))

    # Composite clipped iris onto eye layer
    lay.paste(iris_lay, (0, 0), mask)

    # Thick sculptural anime upper eyelash arch with winged outer flick
    upper_pts = sclera_pts[20:40] + [sclera_pts[0]]
    dr.line(upper_pts, fill=(*lash_col, 255), width=max(7, int(ry * 0.26)), joint="curve")
    # Outer winged lash tail
    outer_p = sclera_pts[0] if side_sign > 0 else sclera_pts[20]
    dr.polygon([
        (outer_p[0], outer_p[1] - ry * 0.14),
        (outer_p[0] + side_sign * rx * 0.24, outer_p[1] - ry * 0.26),
        (outer_p[0] + side_sign * rx * 0.08, outer_p[1] + ry * 0.06),
    ], fill=(*lash_col, 255))
    # Subtle thin lower lash accent (outer half only, keeps eyes clean & youthful!)
    lower_pts = sclera_pts[0:10] if side_sign > 0 else sclera_pts[10:21]
    dr.line(lower_pts, fill=(*lash_col, 175), width=max(2, int(ry * 0.07)), joint="curve")
    # Delicate double-eyelid fold line above upper lash
    crease_pts = [(p[0], p[1] - ry * 0.28) for p in upper_pts[3:-3]]
    dr.line(crease_pts, fill=(148, 92, 82, 160), width=max(2, int(ry * 0.06)), joint="curve")

    # Expressive angled anime eyebrow
    brow_y = cy - ry * 1.44
    b0 = (cx - side_sign * rx * 0.92, brow_y + ry * (0.28 * fierce + 0.08))
    b1 = (cx + side_sign * rx * 0.10, brow_y - ry * 0.12)
    b2 = (cx + side_sign * rx * 1.05, brow_y + ry * (0.12 - 0.10 * fierce))
    dr.line([b0, b1, b2], fill=(*brow_col, 245), width=max(6, int(ry * 0.18)), joint="curve")

    img.alpha_composite(lay)


def paint_asuka_textures(out_dir, props):
    """
    Paints Asuka's 2048x2048 Unit-02 Plugsuit Albedo, SpecMask, Normal, Emissive
    + 1024x1024 Anime Face texture faithful to ref/Asuka.jpg!
    """
    os.makedirs(out_dir, exist_ok=True)
    s = props["s"]
    z_max = props["z_neck_top"] + 0.01 * s
    W, H = 2048, 2048

    # Base glossy crimson-scarlet plugsuit
    alb = Image.new("RGBA", (W, H), (212, 22, 16, 255))
    spec = Image.new("L", (W, H), 235)     # Very glossy lacquer plugsuit!
    emis = Image.new("RGB", (W, H), (0, 0, 0))
    hmap = Image.new("L", (W, H), 128)     # Neutral height for seam normal baking

    da = ImageDraw.Draw(alb)
    ds = ImageDraw.Draw(spec)
    de = ImageDraw.Draw(emis)
    dh = ImageDraw.Draw(hmap)

    def P(x, z, back=False):
        return body_pt(x, z, s, z_max, W, H, back=back)

    # 1. Subtle anatomical painterly crimson gradient & shadow contouring
    # Slightly richer deeper crimson toward outer edges/calves, bright fiery red across torso/thighs
    grad = np.zeros((H, W, 3), dtype=np.float32)
    ys = np.linspace(0, 1, H)[:, None]
    # Vertical gentle brightness boost toward chest/thighs
    lum = 0.94 + 0.10 * np.exp(-((ys - 0.30) / 0.25) ** 2)
    arr = np.array(alb, dtype=np.float32)
    arr[:, :, :3] = np.clip(arr[:, :, :3] * lum[:, :, None], 0, 255)
    alb = Image.fromarray(arr.astype(np.uint8), "RGBA")
    da = ImageDraw.Draw(alb)

    # 2. Carbon-black sleek outer/inner arm sleeves (both front & back!)
    # Arms extend from |x| ~ 0.145*s down to wrist |x| ~ 0.45*s
    for back in (False, True):
        for side in (-1, 1):
            sleeve_poly = [
                P(side * 0.140 * s, 1.335 * s, back),
                P(side * 0.220 * s, 1.300 * s, back),
                P(side * 0.435 * s, 1.075 * s, back),
                P(side * 0.405 * s, 1.020 * s, back),
                P(side * 0.185 * s, 1.185 * s, back),
                P(side * 0.125 * s, 1.240 * s, back),
            ]
            da.polygon(sleeve_poly, fill=(24, 24, 30, 255))
            ds.polygon(sleeve_poly, fill=145)  # Satin carbon sheen
            dh.polygon(sleeve_poly, outline=82)
            # Crimson shoulder cap trim & forearm glove gauntlet cuff
            sh_cap = [
                P(side * 0.115 * s, 1.390 * s, back),
                P(side * 0.185 * s, 1.365 * s, back),
                P(side * 0.195 * s, 1.310 * s, back),
                P(side * 0.130 * s, 1.320 * s, back),
            ]
            da.polygon(sh_cap, fill=(218, 24, 18, 255))
            ds.polygon(sh_cap, fill=240)
            # Lower forearm crimson glove sleeve past elbow
            glv = [
                P(side * 0.340 * s, 1.145 * s, back),
                P(side * 0.600 * s, 1.050 * s, back),
                P(side * 0.600 * s, 0.880 * s, back),
                P(side * 0.310 * s, 1.075 * s, back),
            ]
            da.polygon(glv, fill=(208, 20, 16, 255))
            ds.polygon(glv, fill=230)

    # 3. High cobalt-blue & crimson neck collar (front & back!)
    for back in (False, True):
        # Skin above collar (neck top)
        neck_skin = [
            P(-0.10 * s, 1.49 * s, back), P(0.10 * s, 1.49 * s, back),
            P(0.10 * s, 1.432 * s, back), P(-0.10 * s, 1.432 * s, back),
        ]
        da.polygon(neck_skin, fill=(254, 225, 206, 255))
        ds.polygon(neck_skin, fill=40)
        # Crimson upper collar rim
        col_r = [
            P(-0.08 * s, 1.434 * s, back), P(0.08 * s, 1.434 * s, back),
            P(0.08 * s, 1.418 * s, back), P(-0.08 * s, 1.418 * s, back),
        ]
        da.polygon(col_r, fill=(216, 24, 18, 255))
        # Cobalt-blue neck ring
        col_b = [
            P(-0.085 * s, 1.418 * s, back), P(0.085 * s, 1.418 * s, back),
            P(0.095 * s, 1.394 * s, back), P(-0.095 * s, 1.394 * s, back),
        ]
        da.polygon(col_b, fill=(24, 62, 186, 255))
        ds.polygon(col_b, fill=210)
        dh.line([P(-0.085 * s, 1.418 * s, back), P(0.085 * s, 1.418 * s, back)], fill=70, width=5)

    # 4. Iconic EMERALD-GREEN V-collar clavicle yoke (FRONT, exact match to Asuka.jpg!)
    yoke_outer = [
        P(-0.118 * s, 1.365 * s), P(-0.032 * s, 1.335 * s), P(0.0, 1.318 * s),
        P(0.032 * s, 1.335 * s), P(0.118 * s, 1.365 * s),
        P(0.105 * s, 1.326 * s), P(0.030 * s, 1.298 * s), P(0.0, 1.284 * s),
        P(-0.030 * s, 1.298 * s), P(-0.105 * s, 1.326 * s),
    ]
    da.polygon(yoke_outer, fill=(18, 24, 24, 255))
    yoke_inner = [
        P(-0.108 * s, 1.358 * s), P(-0.032 * s, 1.329 * s), P(0.0, 1.313 * s),
        P(0.032 * s, 1.329 * s), P(0.108 * s, 1.358 * s),
        P(0.098 * s, 1.331 * s), P(0.029 * s, 1.304 * s), P(0.0, 1.292 * s),
        P(-0.029 * s, 1.304 * s), P(-0.098 * s, 1.331 * s),
    ]
    da.polygon(yoke_inner, fill=(24, 206, 56, 255))
    de.polygon(yoke_inner, fill=(8, 45, 12))  # Subtle luminous emerald glow!
    ds.polygon(yoke_inner, fill=220)
    dh.polygon(yoke_outer, outline=64)

    # 5. Sculpted WARM TANGERINE-ORANGE Bust Cups + crisp "02" Sternum Stencil!
    for side in (-1, 1):
        # Smooth contoured tangerine-orange bust cup matching Asuka.jpg
        cup_cx = side * 0.066 * s
        cup_cz = 1.228 * s
        p_tl = P(cup_cx - 0.048 * s, cup_cz + 0.044 * s)
        p_br = P(cup_cx + 0.048 * s, cup_cz - 0.042 * s)
        x0, y0 = min(p_tl[0], p_br[0]), min(p_tl[1], p_br[1])
        x1, y1 = max(p_tl[0], p_br[0]), max(p_tl[1], p_br[1])
        # Dark crisp outline trim
        da.ellipse([x0 - 3, y0 - 3, x1 + 3, y1 + 3], fill=(42, 16, 12, 255))
        # Rich warm orange base
        da.ellipse([x0, y0, x1, y1], fill=(252, 126, 16, 255))
        # Bright golden-amber sunlit upper highlight inside cup!
        da.ellipse([x0 + 10, y0 + 8, x1 - 12, y1 - 24], fill=(255, 168, 32, 255))
        ds.ellipse([x0, y0, x1, y1], fill=250)
        dh.ellipse([x0 - 3, y0 - 3, x1 + 3, y1 + 3], outline=75, width=4)

    # Crisp dark "02" stencil centered on sternum!
    c02 = P(0.0, 1.284 * s)
    try:
        font02 = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 28)
    except Exception:
        font02 = ImageFont.load_default()
    da.text((c02[0] - 18, c02[1] - 15), "02", fill=(20, 12, 14, 255), font=font02)

    # 6. Metallic dark circular rib & shoulder interface ports + abdomen center seam!
    for (px_m, pz_m, rad_px, bk) in [
        (-0.068 * s, 1.158 * s, 12, False),
        ( 0.068 * s, 1.158 * s, 12, False),
        (-0.132 * s, 1.352 * s, 10, False),
        ( 0.132 * s, 1.352 * s, 10, False),
        (-0.132 * s, 1.352 * s, 10, True),
        ( 0.132 * s, 1.352 * s, 10, True),
    ]:
        cx, cy = P(px_m, pz_m, bk)
        da.ellipse([cx - rad_px, cy - rad_px, cx + rad_px, cy + rad_px], fill=(26, 28, 36, 255), outline=(140, 146, 162, 255), width=2)
        da.line([(cx - rad_px + 3, cy - 3), (cx + rad_px - 3, cy + 3)], fill=(100, 105, 118, 255), width=2)
        ds.ellipse([cx - rad_px, cy - rad_px, cx + rad_px, cy + rad_px], fill=245)

    # Vertical sleek black center abdomen zipper seam (matching Asuka.jpg!)
    da.line([P(0.0, 1.115 * s), P(0.0, 0.885 * s)], fill=(20, 14, 18, 255), width=6)
    dh.line([P(0.0, 1.115 * s), P(0.0, 0.885 * s)], fill=72, width=6)

    # 7. Sculpted BLACK UPPER-BACK SPINAL PANEL (matching back view of Asuka.jpg!)
    spine_poly = [
        P(-0.065 * s, 1.365 * s, True), P(0.065 * s, 1.365 * s, True),
        P(0.048 * s, 1.160 * s, True), P(0.018 * s, 1.100 * s, True),
        P(-0.018 * s, 1.100 * s, True), P(-0.048 * s, 1.160 * s, True),
    ]
    da.polygon(spine_poly, fill=(22, 22, 28, 255))
    ds.polygon(spine_poly, fill=140)
    dh.polygon(spine_poly, outline=75)

    # 8. Iconic ANGLED BLACK THIGH & GLUTE RACING STRIPES (both front & back of Asuka.jpg!)
    for side in (-1, 1):
        # Front outer thigh diagonal double-accent stripe
        st_f1 = [
            P(side * 0.165 * s, 0.885 * s), P(side * 0.175 * s, 0.865 * s),
            P(side * 0.105 * s, 0.725 * s), P(side * 0.090 * s, 0.745 * s),
        ]
        da.polygon(st_f1, fill=(20, 20, 26, 255))
        ds.polygon(st_f1, fill=140)
        st_f2 = [
            P(side * 0.155 * s, 0.785 * s), P(side * 0.162 * s, 0.755 * s),
            P(side * 0.112 * s, 0.655 * s), P(side * 0.104 * s, 0.678 * s),
        ]
        da.polygon(st_f2, fill=(20, 20, 26, 255))
        # Crisp mechanical shin/knee seam lines
        da.line([P(side * 0.060 * s, 0.610 * s), P(side * 0.062 * s, 0.485 * s), P(side * 0.118 * s, 0.485 * s)], fill=(65, 10, 12, 255), width=4)
        da.line([P(side * 0.088 * s, 0.445 * s), P(side * 0.088 * s, 0.180 * s)], fill=(70, 12, 14, 255), width=3)
        dh.line([P(side * 0.088 * s, 0.445 * s), P(side * 0.088 * s, 0.180 * s)], fill=85, width=4)

        # Back glute-to-thigh dramatic twin diagonal stripes (exact back view of Asuka.jpg!)
        st_b1 = [
            P(side * 0.052 * s, 0.955 * s, True), P(side * 0.072 * s, 0.930 * s, True),
            P(side * 0.172 * s, 0.835 * s, True), P(side * 0.162 * s, 0.865 * s, True),
        ]
        st_b2 = [
            P(side * 0.032 * s, 0.892 * s, True), P(side * 0.052 * s, 0.862 * s, True),
            P(side * 0.168 * s, 0.742 * s, True), P(side * 0.156 * s, 0.778 * s, True),
        ]
        for poly in (st_b1, st_b2):
            da.polygon(poly, fill=(20, 20, 26, 255))
            ds.polygon(poly, fill=140)
            dh.polygon(poly, outline=80)

        # Dark charcoal ankle/boot sole & vamp accent
        for back in (False, True):
            boot_dark = [
                P(side * 0.045 * s, 0.060 * s, back), P(side * 0.135 * s, 0.060 * s, back),
                P(side * 0.135 * s, 0.000 * s, back), P(side * 0.045 * s, 0.000 * s, back),
            ]
            da.polygon(boot_dark, fill=(32, 22, 26, 255))
            # Crimson toe-cap highlight strip
            toe_r = [
                P(side * 0.064 * s, 0.056 * s, back), P(side * 0.112 * s, 0.056 * s, back),
                P(side * 0.108 * s, 0.018 * s, back), P(side * 0.068 * s, 0.018 * s, back),
            ]
            da.polygon(toe_r, fill=(196, 18, 16, 255))

    alb_path = os.path.join(out_dir, "asuka_body_albedo.png")
    spec_path = os.path.join(out_dir, "asuka_body_spec.png")
    norm_path = os.path.join(out_dir, "asuka_body_normal.png")
    emis_path = os.path.join(out_dir, "asuka_body_emissive.png")
    alb.convert("RGB").save(alb_path)
    spec.save(spec_path)
    height_to_normal(np.asarray(hmap, dtype=np.float32) / 255.0, strength=2.6).save(norm_path)
    emis.save(emis_path)

    # --- 1024x1024 Pixiv-style Asuka Anime Face ---
    FW, FH = 1024, 1024
    face = Image.new("RGBA", (FW, FH), (254, 225, 206, 255))
    fdr = ImageDraw.Draw(face)
    # Soft rosy anime cheek blush
    blush = Image.new("RGBA", (FW, FH), (0, 0, 0, 0))
    bdr = ImageDraw.Draw(blush)
    for bx in (356, 668):
        bdr.ellipse([bx - 68, 622 - 34, bx + 68, 622 + 34], fill=(250, 142, 142, 95))
    blush = blush.filter(ImageFilter.GaussianBlur(radius=28))
    face.alpha_composite(blush)

    # Large luminous sapphire-blue anime eyes positioned at exact Asuka.jpg golden ratio!
    _draw_anime_eye(face, 396, 536, 78, 68, -1,
                    iris_top=(12, 42, 134), iris_mid=(28, 124, 232), iris_bot=(132, 230, 255),
                    lash_col=(34, 16, 18), brow_col=(168, 68, 18), fierce=0.28)
    _draw_anime_eye(face, 628, 536, 78, 68, +1,
                    iris_top=(12, 42, 134), iris_mid=(28, 124, 232), iris_bot=(132, 230, 255),
                    lash_col=(34, 16, 18), brow_col=(168, 68, 18), fierce=0.28)

    # Delicate anime nose shadow dot + bridge highlight
    fdr = ImageDraw.Draw(face)
    fdr.polygon([(512, 650), (520, 662), (506, 664)], fill=(214, 160, 140, 185))
    fdr.ellipse([506, 636, 514, 650], fill=(255, 246, 240, 140))

    # Confident cute Asuka anime smirk!
    mpts = [(468, 748), (492, 756), (512, 758), (534, 755), (562, 742)]
    fdr.line(mpts, fill=(148, 62, 66, 240), width=5, joint="curve")
    # Soft glossy lower lip tint
    lip = Image.new("RGBA", (FW, FH), (0, 0, 0, 0))
    ImageDraw.Draw(lip).ellipse([488, 758, 538, 774], fill=(242, 146, 142, 125))
    lip = lip.filter(ImageFilter.GaussianBlur(radius=6))
    face.alpha_composite(lip)

    face_path = os.path.join(out_dir, "asuka_face_albedo.png")
    face.convert("RGB").save(face_path)
    return {
        "body_albedo": alb_path, "body_spec": spec_path,
        "body_normal": norm_path, "body_emissive": emis_path,
        "face_albedo": face_path,
    }


def paint_hanzo_textures(out_dir, props):
    """
    Paints Hanzo Hattori's 2048x2048 Shinobi Armor & Chainmail Atlas + 1024x1024 Hooded Shinobi Face
    strictly faithful to ref/char1.png (char1_ref_top.png & char1_ref_bottom.png)!
    """
    os.makedirs(out_dir, exist_ok=True)
    s = props["s"]
    z_max = props["z_neck_top"] + 0.01 * s
    W, H = 2048, 2048

    # Base deep pine-slate-teal shinobi gi/armour (#1F4447)
    alb = Image.new("RGBA", (W, H), (30, 68, 71, 255))
    spec = Image.new("L", (W, H), 85)
    hmap = Image.new("L", (W, H), 128)
    da = ImageDraw.Draw(alb)
    ds = ImageDraw.Draw(spec)
    dh = ImageDraw.Draw(hmap)

    def P(x, z, back=False):
        return body_pt(x, z, s, z_max, W, H, back=back)

    # Subtle fabric brushwork noise
    rng = np.random.default_rng(101)
    noise = (rng.normal(0, 5.5, (H, W, 1))).astype(np.float32)
    arr = np.array(alb, dtype=np.float32)
    arr[:, :, :3] = np.clip(arr[:, :, :3] + noise, 0, 255)
    alb = Image.fromarray(arr.astype(np.uint8), "RGBA")
    da = ImageDraw.Draw(alb)

    # 1. Woven metallic-tan CHAINMAIL ('kusari') sleeves on upper arms (matching char1_ref_bottom.png!)
    for back in (False, True):
        for side in (-1, 1):
            arm_poly = [
                P(side * 0.195 * s, 1.430 * s, back),
                P(side * 0.455 * s, 1.210 * s, back),
                P(side * 0.405 * s, 1.115 * s, back),
                P(side * 0.165 * s, 1.290 * s, back),
            ]
            da.polygon(arm_poly, fill=(142, 118, 86, 255))
            ds.polygon(arm_poly, fill=165)
            # Cross-hatched chainmail mesh lines!
            xs = [p[0] for p in arm_poly]; ys = [p[1] for p in arm_poly]
            x0, x1 = int(min(xs)), int(max(xs))
            y0, y1 = int(min(ys)), int(max(ys))
            cm_mask = Image.new("L", (W, H), 0)
            ImageDraw.Draw(cm_mask).polygon(arm_poly, fill=255)
            cm_lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            cdr = ImageDraw.Draw(cm_lay)
            for k in range(x0 - 200, x1 + 200, 12):
                cdr.line([(k, y0), (k + 160, y1)], fill=(68, 52, 36, 200), width=3)
                cdr.line([(k + 160, y0), (k, y1)], fill=(68, 52, 36, 200), width=3)
            alb.paste(cm_lay, (0, 0), cm_mask)
            # Dark-teal armored shinobi fingerless gloves on hands (beyond |x| > 0.45*s)
            hand_poly = [
                P(side * 0.460 * s, 1.180 * s, back),
                P(side * 0.620 * s, 1.050 * s, back),
                P(side * 0.620 * s, 0.850 * s, back),
                P(side * 0.430 * s, 1.040 * s, back),
            ]
            da.polygon(hand_poly, fill=(36, 46, 52, 255))
            ds.polygon(hand_poly, fill=120)

    # 2. Chestplate crisp bronze-gold shinobi trim & seam lines (front & back!)
    for back in (False, True):
        # Gold chest border trim
        da.line([P(-0.185 * s, 1.385 * s, back), P(0.185 * s, 1.385 * s, back)], fill=(214, 168, 54, 255), width=12)
        da.line([P(0.0, 1.385 * s, back), P(0.0, 1.060 * s, back)], fill=(214, 168, 54, 255), width=9)
        da.line([P(-0.155 * s, 1.095 * s, back), P(0.155 * s, 1.095 * s, back)], fill=(214, 168, 54, 255), width=12)
        ds.line([P(-0.185 * s, 1.385 * s, back), P(0.185 * s, 1.385 * s, back)], fill=235, width=12)
        # Wrapped shinobi waist obi (dark crimson + gold border!)
        obi = [
            P(-0.180 * s, 1.090 * s, back), P(0.180 * s, 1.090 * s, back),
            P(0.185 * s, 0.995 * s, back), P(-0.185 * s, 0.995 * s, back),
        ]
        da.polygon(obi, fill=(176, 26, 28, 255))
        da.line([P(-0.185 * s, 1.090 * s, back), P(0.185 * s, 1.090 * s, back)], fill=(226, 178, 58, 255), width=10)
        da.line([P(-0.185 * s, 0.995 * s, back), P(0.185 * s, 0.995 * s, back)], fill=(226, 178, 58, 255), width=10)
        # Trouser pleats & knee wrap bands
        for side in (-1, 1):
            da.line([P(side * 0.095 * s, 0.92 * s, back), P(side * 0.095 * s, 0.52 * s, back)], fill=(18, 42, 46, 255), width=8)
            dh.line([P(side * 0.095 * s, 0.92 * s, back), P(side * 0.095 * s, 0.52 * s, back)], fill=90, width=8)
            # Dark tabi boot base below greaves
            tabi = [
                P(side * 0.040 * s, 0.115 * s, back), P(side * 0.160 * s, 0.115 * s, back),
                P(side * 0.160 * s, 0.000 * s, back), P(side * 0.040 * s, 0.000 * s, back),
            ]
            da.polygon(tabi, fill=(26, 32, 38, 255))
            # Gold armored tabi strap & toe-plate
            da.line([P(side * 0.055 * s, 0.068 * s, back), P(side * 0.145 * s, 0.068 * s, back)], fill=(216, 168, 54, 255), width=9)

    alb_path = os.path.join(out_dir, "hanzo_body_albedo.png")
    spec_path = os.path.join(out_dir, "hanzo_body_spec.png")
    norm_path = os.path.join(out_dir, "hanzo_body_normal.png")
    alb.convert("RGB").save(alb_path)
    spec.save(spec_path)
    height_to_normal(np.asarray(hmap, dtype=np.float32) / 255.0, strength=2.4).save(norm_path)

    # --- 1024x1024 Hanzo Hooded Shinobi Face ---
    FW, FH = 1024, 1024
    face = Image.new("RGBA", (FW, FH), (28, 64, 67, 255))
    fdr = ImageDraw.Draw(face)
    # Subtle cloth drape folds across lower mask
    for fy in range(600, 960, 48):
        fdr.arc([200, fy - 40, 824, fy + 70], start=10, end=170, fill=(18, 44, 48, 170), width=7)
    # Recessed eye-slit opening exposing tanned warrior skin (narrow fierce slit!)
    slit_poly = [
        (296, 476), (512, 490), (728, 476),
        (716, 578), (512, 592), (308, 578),
    ]
    fdr.polygon(slit_poly, fill=(18, 36, 40, 255))  # dark shadow lip
    slit_inner = [
        (306, 486), (512, 498), (718, 486),
        (708, 570), (512, 582), (316, 570),
    ]
    fdr.polygon(slit_inner, fill=(228, 182, 148, 255))
    # Nose bridge shadow inside slit
    fdr.polygon([(498, 498), (526, 498), (520, 578), (504, 578)], fill=(192, 144, 114, 180))

    # Fierce piercing dark-amber shinobi eyes (narrower, intense gaze!)
    _draw_anime_eye(face, 404, 532, 68, 38, -1,
                    iris_top=(42, 16, 8), iris_mid=(146, 72, 22), iris_bot=(232, 164, 58),
                    lash_col=(18, 14, 16), brow_col=(28, 24, 24), fierce=0.90)
    _draw_anime_eye(face, 620, 532, 68, 38, +1,
                    iris_top=(42, 16, 8), iris_mid=(146, 72, 22), iris_bot=(232, 164, 58),
                    lash_col=(18, 14, 16), brow_col=(28, 24, 24), fierce=0.90)

    face_path = os.path.join(out_dir, "hanzo_face_albedo.png")
    face.convert("RGB").save(face_path)
    return {
        "body_albedo": alb_path, "body_spec": spec_path,
        "body_normal": norm_path, "face_albedo": face_path,
    }


def paint_charlotte_textures(out_dir, props):
    """
    Paints Charlotte's 2048x2048 Noble Knight Body/Armor Atlas + 1024x1024 Royal-Blue Gold-Trimmed Tabard
    + 1024x1024 Aristocratic Blonde Anime Face faithful to ref/char2.png!
    """
    os.makedirs(out_dir, exist_ok=True)
    s = props["s"]
    z_max = props["z_neck_top"] + 0.01 * s
    W, H = 2048, 2048

    # Base dark slate-navy knight undersuit (#222A3A)
    alb = Image.new("RGBA", (W, H), (34, 42, 58, 255))
    spec = Image.new("L", (W, H), 120)
    hmap = Image.new("L", (W, H), 128)
    da = ImageDraw.Draw(alb)
    ds = ImageDraw.Draw(spec)
    dh = ImageDraw.Draw(hmap)

    def P(x, z, back=False):
        return body_pt(x, z, s, z_max, W, H, back=back)

    for back in (False, True):
        # Fair porcelain neck skin above cravat!
        neck_skin = [
            P(-0.08 * s, 1.50 * s, back), P(0.08 * s, 1.50 * s, back),
            P(0.08 * s, 1.402 * s, back), P(-0.08 * s, 1.402 * s, back),
        ]
        da.polygon(neck_skin, fill=(253, 227, 212, 255))
        ds.polygon(neck_skin, fill=35)
        # Royal-blue noble cravat collar at throat (exact match to char2_ref_bottom.png!)
        cravat = [
            P(-0.068 * s, 1.418 * s, back), P(0.068 * s, 1.418 * s, back),
            P(0.074 * s, 1.352 * s, back), P(-0.074 * s, 1.352 * s, back),
        ]
        da.polygon(cravat, fill=(28, 74, 178, 255))
        ds.polygon(cravat, fill=75)

        # Gleaming cool silver-steel breastplate/torso core beneath sculpted 3D armor plates
        tor = [
            P(-0.155 * s, 1.365 * s, back), P(0.155 * s, 1.365 * s, back),
            P(0.125 * s, 1.045 * s, back), P(-0.125 * s, 1.045 * s, back),
        ]
        da.polygon(tor, fill=(186, 198, 220, 255))
        ds.polygon(tor, fill=240)
        # Crisp silver-steel seam line down center sternum
        da.line([P(0.0, 1.355 * s, back), P(0.0, 1.055 * s, back)], fill=(95, 112, 145, 255), width=6)

        # Sleek silver-steel articulated arm armor & dark charcoal fencing gloves!
        for side in (-1, 1):
            arm_steel = [
                P(side * 0.145 * s, 1.365 * s, back), P(side * 0.420 * s, 1.120 * s, back),
                P(side * 0.390 * s, 1.040 * s, back), P(side * 0.130 * s, 1.240 * s, back),
            ]
            da.polygon(arm_steel, fill=(178, 192, 216, 255))
            ds.polygon(arm_steel, fill=235)
            # Dark charcoal leather/steel fencing gloves (char2_ref_bottom.png!)
            glove = [
                P(side * 0.415 * s, 1.130 * s, back), P(side * 0.620 * s, 1.040 * s, back),
                P(side * 0.620 * s, 0.850 * s, back), P(side * 0.385 * s, 1.030 * s, back),
            ]
            da.polygon(glove, fill=(36, 40, 52, 255))
            ds.polygon(glove, fill=145)

            # Polished silver-steel leg armor (cuisses + greaves) down to high-heeled knight boots!
            leg_steel = [
                P(side * 0.020 * s, 0.780 * s, back), P(side * 0.175 * s, 0.780 * s, back),
                P(side * 0.145 * s, 0.120 * s, back), P(side * 0.035 * s, 0.120 * s, back),
            ]
            da.polygon(leg_steel, fill=(182, 196, 220, 255))
            ds.polygon(leg_steel, fill=242)
            # Dark blue-steel knee joint & armor plate seams
            da.line([P(side * 0.040 * s, 0.490 * s, back), P(side * 0.140 * s, 0.490 * s, back)], fill=(54, 68, 96, 255), width=8)
            da.line([P(side * 0.040 * s, 0.440 * s, back), P(side * 0.140 * s, 0.440 * s, back)], fill=(54, 68, 96, 255), width=6)
            da.line([P(side * 0.088 * s, 0.740 * s, back), P(side * 0.088 * s, 0.140 * s, back)], fill=(122, 138, 168, 255), width=4)
            dh.line([P(side * 0.040 * s, 0.490 * s, back), P(side * 0.140 * s, 0.490 * s, back)], fill=72, width=8)
            # Iconic dark-charcoal/navy high-heeled fencing boots with steel toe cap!
            boot = [
                P(side * 0.035 * s, 0.120 * s, back), P(side * 0.145 * s, 0.120 * s, back),
                P(side * 0.145 * s, 0.000 * s, back), P(side * 0.035 * s, 0.000 * s, back),
            ]
            da.polygon(boot, fill=(28, 34, 48, 255))
            ds.polygon(boot, fill=195)
            # Silver boot cuff band
            da.line([P(side * 0.040 * s, 0.118 * s, back), P(side * 0.140 * s, 0.118 * s, back)], fill=(214, 224, 240, 255), width=8)

    alb_path = os.path.join(out_dir, "charlotte_body_albedo.png")
    spec_path = os.path.join(out_dir, "charlotte_body_spec.png")
    norm_path = os.path.join(out_dir, "charlotte_body_normal.png")
    alb.convert("RGB").save(alb_path)
    spec.save(spec_path)
    height_to_normal(np.asarray(hmap, dtype=np.float32) / 255.0, strength=2.4).save(norm_path)

    # --- 1024x1024 Royal-Blue & Gold Embroidered Knight Tabard Texture ---
    TW, TH = 1024, 1024
    tab = Image.new("RGBA", (TW, TH), (28, 72, 168, 255))
    tdr = ImageDraw.Draw(tab)
    # Subtle vertical pleat highlights & shadow folds
    for x in range(0, TW, 128):
        tdr.rectangle([x, 0, x + 28, TH], fill=(20, 52, 134, 150))
        tdr.rectangle([x + 64, 0, x + 88, TH], fill=(46, 98, 202, 120))
    # Crisp bright metallic GOLD borders along BOTH side edges (U near 0 & 1) and bottom hem (V near 1 -> bottom of UV!)
    # Note: in add_cloth_panel, v=0 is top (waist), v=1 is bottom hem -> in PIL py = (1-v)*TH -> py near 0 is bottom hem!
    gold = (238, 194, 62, 255)
    gold_hi = (255, 232, 128, 255)
    gold_dark = (152, 112, 26, 255)
    bw = 74
    # Bottom hem border (py in [0..bw+20])
    tdr.rectangle([0, 0, TW, bw + 18], fill=gold_dark)
    tdr.rectangle([0, 8, TW, bw + 10], fill=gold)
    tdr.rectangle([0, 24, TW, 40], fill=gold_hi)
    # Left & right panel borders
    tdr.rectangle([0, 0, bw, TH], fill=gold)
    tdr.rectangle([TW - bw, 0, TW, TH], fill=gold)
    tdr.line([(bw, 0), (bw, TH)], fill=gold_dark, width=6)
    tdr.line([(TW - bw, 0), (TW - bw, TH)], fill=gold_dark, width=6)
    # Top waist gold trim
    tdr.rectangle([0, TH - 44, TW, TH], fill=gold)
    tab_path = os.path.join(out_dir, "charlotte_tabard_albedo.png")
    tab.convert("RGB").save(tab_path)

    # --- 1024x1024 Charlotte Aristocratic Anime Face (faithful to char2_ref_bottom.png!) ---
    FW, FH = 1024, 1024
    face = Image.new("RGBA", (FW, FH), (253, 227, 212, 255))
    blush = Image.new("RGBA", (FW, FH), (0, 0, 0, 0))
    bdr = ImageDraw.Draw(blush)
    for bx in (364, 660):
        bdr.ellipse([bx - 68, 614 - 28, bx + 66, 614 + 28], fill=(244, 150, 152, 72))
    blush = blush.filter(ImageFilter.GaussianBlur(radius=28))
    face.alpha_composite(blush)

    # Sharp, poised, aristocratic sapphire-blue eyes (slightly sleeker/maturer noblewoman proportions!)
    _draw_anime_eye(face, 402, 534, 72, 54, -1,
                    iris_top=(18, 40, 118), iris_mid=(42, 108, 206), iris_bot=(132, 206, 252),
                    lash_col=(28, 22, 28), brow_col=(168, 128, 42), fierce=0.45)
    _draw_anime_eye(face, 622, 534, 72, 54, +1,
                    iris_top=(18, 40, 118), iris_mid=(42, 108, 206), iris_bot=(132, 206, 252),
                    lash_col=(28, 22, 28), brow_col=(168, 128, 42), fierce=0.45)

    # Sculpted noble nose bridge & soft highlight
    fdr = ImageDraw.Draw(face)
    fdr.polygon([(512, 646), (520, 660), (505, 662)], fill=(214, 168, 148, 195))
    fdr.ellipse([505, 578, 515, 602], fill=(255, 246, 240, 145))

    # Dignified confident French noblewoman smile/poised lips
    mpts = [(472, 748), (494, 751), (512, 750), (530, 751), (554, 746)]
    fdr.line(mpts, fill=(154, 74, 78, 240), width=5, joint="curve")
    lip = Image.new("RGBA", (FW, FH), (0, 0, 0, 0))
    ImageDraw.Draw(lip).ellipse([488, 752, 538, 768], fill=(238, 134, 138, 135))
    lip = lip.filter(ImageFilter.GaussianBlur(radius=5))
    face.alpha_composite(lip)

    face_path = os.path.join(out_dir, "charlotte_face_albedo.png")
    face.convert("RGB").save(face_path)
    return {
        "body_albedo": alb_path, "body_spec": spec_path,
        "body_normal": norm_path, "tabard_albedo": tab_path,
        "face_albedo": face_path,
    }
