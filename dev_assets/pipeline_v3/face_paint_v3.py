"""
KeY pipeline v3 - painted anime face decals.
============================================
Faces are painted, not procedurally symbol-drawn: every element is built from tapered bezier-like
polylines and layered translucent washes at 4x supersampling, then reduced.  The geometry of the
face is unchanged; only the illustration covering it is replaced.

Charlotte : aristocratic, cool sapphire eyes, honey brows, baroque rose lips.
Hanzo     : narrow stern amber eyes inside the cowl slit, scar on the left cheekbone.
"""
import math

from PIL import Image, ImageDraw, ImageFilter

SKIN_LIGHT = (255, 233, 220)
SKIN_MID = (247, 208, 190)
SKIN_WARM = (238, 175, 158)
SKIN_SHADE = (196, 126, 128)
LASH = (44, 28, 38)
INK = (36, 22, 30)


def _px(box_x, box_z, W, H):
    def f(x, z):
        return ((x - box_x[0]) / (box_x[1] - box_x[0]) * W,
                (1.0 - (z - box_z[0]) / (box_z[1] - box_z[0])) * H)
    return f


def _ellipse(f, cx, cz, rx, rz, n=64):
    return [f(cx + rx * math.cos(2 * math.pi * i / n), cz + rz * math.sin(2 * math.pi * i / n)) for i in range(n)]


def _bezier(f, p0, p1, p2, p3, n=48):
    out = []
    for i in range(n + 1):
        t = i / n
        q = [((1 - t) ** 3 * p0[k] + 3 * (1 - t) ** 2 * t * p1[k] + 3 * (1 - t) * t * t * p2[k] + t ** 3 * p3[k]) for k in range(2)]
        out.append(f(q[0], q[1]))
    return out


def _taper_poly(f, pts, widths):
    """Turn a centre-line into a tapered ribbon polygon (press/velocity-like width variation)."""
    left, right = [], []
    for i, p in enumerate(pts):
        x, y = p
        if i == 0:
            dx, dy = pts[1][0] - p[0], pts[1][1] - p[1]
        elif i == len(pts) - 1:
            dx, dy = p[0] - pts[i - 1][0], p[1] - pts[i - 1][1]
        else:
            dx, dy = pts[i + 1][0] - pts[i - 1][0], pts[i + 1][1] - pts[i - 1][1]
        ln = math.hypot(dx, dy) or 1.0
        nx, ny = -dy / ln, dx / ln
        w = widths[min(i, len(widths) - 1)] * 0.5
        left.append((x + nx * w, y + ny * w))
        right.append((x - nx * w, y - ny * w))
    return left + right[::-1]


def _soft_layer(img, draw_fn, blur):
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw_fn(ImageDraw.Draw(layer))
    layer = layer.filter(ImageFilter.GaussianBlur(blur))
    img.alpha_composite(layer)


def _eye(img, f, cx, cz, side, S, iris_top, iris_bottom, iris_rim, lash_col, eye_w=0.0235, eye_h=0.0205):
    """Almond anime eye: warm sclera, luminous radial iris, dark pupil, layered highlights,
    upper lash mass with an outward flick, lower lid without a hard ring."""
    d = ImageDraw.Draw(img)
    # eye socket / lid shadow wash
    def socket(dr):
        dr.polygon(_ellipse(f, cx, cz + 0.0045, eye_w * 1.22, eye_h * 1.28), fill=(146, 78, 92, 92))
    _soft_layer(img, socket, 10 * S)
    d = ImageDraw.Draw(img)

    # sclera: slightly asymmetric almond, outer corner lower (aristocratic, cool expression)
    top = _bezier(f, (cx - side * eye_w, cz - 0.0015), (cx - side * eye_w * 0.30, cz + eye_h * 1.02),
                  (cx + side * eye_w * 0.52, cz + eye_h * 0.94), (cx + side * eye_w * 1.06, cz + eye_h * 0.02))
    bot = _bezier(f, (cx + side * eye_w * 1.06, cz + eye_h * 0.02), (cx + side * eye_w * 0.34, cz - eye_h * 0.94),
                  (cx - side * eye_w * 0.35, cz - eye_h * 0.86), (cx - side * eye_w, cz - 0.0015))
    d.polygon(top + bot, fill=(252, 247, 246, 255))
    # sclera upper shade
    def sclera_shade(dr):
        dr.polygon([(cx - side * eye_w, cz - 0.0015), (cx + side * eye_w * 1.0, cz + eye_h * 0.05),
                    (cx + side * eye_w * 0.2, cz + eye_h * 0.8), (cx - side * eye_w * 0.4, cz + eye_h * 0.7)],
                   fill=(178, 160, 178, 110))
    _soft_layer(img, sclera_shade, 3 * S)
    d = ImageDraw.Draw(img)

    # iris: radial gradient built as stacked clipped ellipses (3/4 profile -> slightly driven inward)
    icx = cx + side * eye_w * 0.10
    irx = eye_w * 0.62
    irz = min(eye_h * 0.94, 0.0200)
    base = _ellipse(f, icx, cz + eye_h * 0.06, irx, irz)
    d.polygon(base, fill=iris_rim)
    for i in range(12):
        t = i / 11.0
        col = tuple(int(iris_top[k] * (1 - t) + iris_bottom[k] * t) for k in range(3)) + (255,)
        d.polygon(_ellipse(f, icx, cz + eye_h * 0.06 - 0.0035 * t, irx * (0.98 - 0.24 * t), irz * (0.98 - 0.22 * t)), fill=col)
    # iris streaks (fine brushes)
    for k in range(9):
        a = -math.pi * 0.9 + k * math.pi * 0.22
        x0, z0 = icx + math.cos(a) * irx * 0.20, cz + eye_h * 0.06 + math.sin(a) * irz * 0.20
        x1, z1 = icx + math.cos(a) * irx * 0.88, cz + eye_h * 0.06 + math.sin(a) * irz * 0.88
        d.line([f(x0, z0), f(x1, z1)], fill=(255, 255, 255, 42) if k % 2 else (12, 16, 44, 48), width=max(1, int(S * 1.4)))
    # pupil + hot rim
    d.polygon(_ellipse(f, icx, cz + eye_h * 0.08, irx * 0.42, irz * 0.44), fill=(10, 12, 24, 255))
    _hit = (min(icx - irx, icx + irx) * 0 + f(icx - irx, cz + eye_h * 0.06 + irz)[0],
            f(icx - irx, cz + eye_h * 0.06 - irz)[1],
            f(icx + irx, cz + eye_h * 0.06 + irz)[0],
            f(icx + irx, cz + eye_h * 0.06 - irz)[1])
    d.arc(_hit, 250, 70, fill=(150, 214, 255, 210), width=max(1, int(1.6 * S)))
    # highlights: big wet catch-light upper-inner + cool reflected spot below
    d.polygon(_ellipse(f, icx - side * irx * 0.32, cz + eye_h * 0.06 + irz * 0.42, irx * 0.28, irz * 0.24), fill=(255, 255, 255, 250))
    d.polygon(_ellipse(f, icx + side * irx * 0.30, cz + eye_h * 0.06 - irz * 0.38, irx * 0.14, irz * 0.11), fill=(196, 236, 255, 200))
    d.polygon(_ellipse(f, icx, cz + eye_h * 0.06 - irz * 0.72, irx * 0.34, irz * 0.10), fill=(255, 255, 255, 80))

    # upper lash mass (thick at outer corner, tapering to inner) + flick
    lid_pts = _bezier(f, (cx - side * eye_w * 1.04, cz + eye_h * 0.10), (cx - side * eye_w * 0.38, cz + eye_h * 1.12),
                      (cx + side * eye_w * 0.48, cz + eye_h * 1.05), (cx + side * eye_w * 1.12, cz + eye_h * 0.05))
    widths = [max(1.0, (1.8 + 3.7 * math.sin(math.pi * (i / (len(lid_pts) - 1))) ** 0.6) * S) for i in range(len(lid_pts))]
    widths = [widths[i] * (1.0 + 0.35 * (i / (len(widths) - 1))) for i in range(len(widths))]
    d.polygon(_taper_poly(f, lid_pts, widths), fill=lash_col + (255,))
    flick_a = _bezier(f, (cx + side * eye_w * 0.82, cz + eye_h * 0.22), (cx + side * eye_w * 1.16, cz + eye_h * 0.42),
                      (cx + side * eye_w * 1.42, cz + eye_h * 0.62), (cx + side * eye_w * 1.62, cz + eye_h * 0.86))
    d.polygon(_taper_poly(f, flick_a, [3.2 * S, 2.8 * S, 2.2 * S, 1.0 * S, 0.5 * S]), fill=lash_col + (255,))
    flick_b = _bezier(f, (cx + side * eye_w * 0.62, cz + eye_h * 0.34), (cx + side * eye_w * 1.0, cz + eye_h * 0.52),
                      (cx + side * eye_w * 1.24, cz + eye_h * 0.80), (cx + side * eye_w * 1.36, cz + eye_h * 1.02))
    d.polygon(_taper_poly(f, flick_b, [2.0 * S, 1.7 * S, 1.2 * S, 0.6 * S]), fill=lash_col + (220,))

    # double fold line on the lid + soft lower lash tick
    crease = _bezier(f, (cx - side * eye_w * 0.85, cz + eye_h * 0.70), (cx - side * eye_w * 0.2, cz + eye_h * 1.45),
                     (cx + side * eye_w * 0.5, cz + eye_h * 1.40), (cx + side * eye_w * 1.05, cz + eye_h * 0.52))
    d.line(crease, fill=(150, 92, 96, 190), width=max(1, int(1.6 * S)), joint="curve")
    lower = _bezier(f, (cx - side * eye_w * 0.90, cz - eye_h * 0.42), (cx - side * eye_w * 0.1, cz - eye_h * 0.98),
                    (cx + side * eye_w * 0.6, cz - eye_h * 0.88), (cx + side * eye_w * 1.02, cz - eye_h * 0.18))
    d.line(lower, fill=(172, 104, 106, 150), width=max(1, int(1.5 * S)), joint="curve")
    # inner tearduct
    d.polygon(_ellipse(f, cx - side * eye_w * 0.94, cz - 0.0008, eye_w * 0.20, eye_h * 0.22), fill=(224, 160, 158, 210))


def _brow(d, f, cx, cz, side, S, color):
    for k, (dz, wid, alpha) in enumerate(((0.000, 5.2, 255), (0.0012, 3.2, 210), (-0.0012, 2.2, 160))):
        pts = _bezier(f, (cx - side * 0.0270, cz + 0.0130 + dz), (cx - side * 0.010, cz + 0.0252 + dz),
                      (cx + side * 0.011, cz + 0.0248 + dz), (cx + side * 0.0300, cz + 0.0178 + dz))
        widths = [wid * S * (0.35 + 0.95 * math.sin(math.pi * (i / (len(pts) - 1))) ** 0.7) for i in range(len(pts))]
        d.polygon(_taper_poly(f, pts, widths), fill=color + (alpha,))


def _lips(d, f, S, width=0.0260, cz=1.4510, color=(196, 88, 102), dark=(122, 42, 62)):
    upper = _bezier(f, (-width, cz + 0.0038), (-width * 0.55, cz + 0.0082), (-width * 0.12, cz + 0.0076), (0.0, cz + 0.0042))
    upper += _bezier(f, (0.0, cz + 0.0042), (width * 0.12, cz + 0.0076), (width * 0.55, cz + 0.0082), (width, cz + 0.0038))
    lower = _bezier(f, (width, cz + 0.0038), (width * 0.74, cz - 0.0088), (width * 0.24, cz - 0.0118), (0.0, cz - 0.0106))
    lower += _bezier(f, (0.0, cz - 0.0106), (-width * 0.24, cz - 0.0118), (-width * 0.74, cz - 0.0088), (-width, cz + 0.0038))
    d.polygon(upper + lower, fill=color + (255,))
    # upper lip darker rim + cupid's bow
    d.line(upper[:len(upper) // 2 + 1], fill=dark + (230,), width=max(1, int(1.5 * S)))
    d.line(upper[len(upper) // 2:], fill=dark + (230,), width=max(1, int(1.5 * S)))
    d.line(_bezier(f, (-width * 0.95, cz + 0.0038), (-width * 0.5, cz + 0.0012), (width * 0.5, cz + 0.0012), (width * 0.95, cz + 0.0038)),
           fill=dark + (200,), width=max(1, int(1.6 * S)))
    # gloss
    d.polygon(_ellipse(f, -width * 0.24, cz - 0.0038, width * 0.18, 0.0014), fill=(255, 220, 214, 150))
    d.polygon(_ellipse(f, width * 0.20, cz - 0.0046, width * 0.10, 0.0009), fill=(255, 230, 220, 120))
    d.polygon(_ellipse(f, 0.0, cz + 0.0012, width * 0.12, 0.0008), fill=(242, 160, 160, 130))


# ------------------------------------------------------------------------------------------------
def paint_face(kind, path, box_x, box_z, W=1024):
    dx, dz = box_x[1] - box_x[0], box_z[1] - box_z[0]
    H = int(round(W * dz / dx))
    S = 4
    img = Image.new("RGBA", (W * S, H * S), (0, 0, 0, 0))
    f = _px(box_x, box_z, W * S, H * S)
    if kind == "charlotte":
        _charlotte(img, f, S)
    else:
        _hanzo(img, f, S)
    img = img.resize((W, H), Image.LANCZOS)
    img.save(path)
    return path


def _charlotte(img, f, S):
    # ---- complexion: warm centre, cooler jaw, cheek wash -------------------
    _soft_layer(img, lambda dr: dr.ellipse([f(-0.062, 1.600)[0], f(-0.062, 1.600)[1], f(0.062, 1.440)[0], f(0.062, 1.440)[1]],
                                           fill=SKIN_LIGHT + (255,)), 22 * S)
    _soft_layer(img, lambda dr: (dr.polygon(_ellipse(f, 0, 1.470, 0.062, 0.035), fill=SKIN_MID + (180,)),
                                 dr.polygon(_ellipse(f, 0, 1.448, 0.050, 0.018), fill=SKIN_SHADE + (100,))), 16 * S)
    for side in (-1, 1):
        _soft_layer(img, lambda dr, side=side: dr.polygon(_ellipse(f, side * 0.045, 1.489, 0.020, 0.012),
                                                          fill=(255, 126, 138, 120)), 14 * S)
        # cheekbone highlight
        _soft_layer(img, lambda dr, side=side: dr.polygon(_ellipse(f, side * 0.046, 1.506, 0.019, 0.010),
                                                          fill=(255, 242, 226, 90)), 10 * S)
    d = ImageDraw.Draw(img)
    # chin/jaw light + forehead light
    _soft_layer(img, lambda dr: dr.polygon(_ellipse(f, 0, 1.458, 0.010, 0.006), fill=(255, 250, 240, 130)), 6 * S)

    cz = 1.5075
    for side in (-1, 1):
        # eye shadow crease above
        _soft_layer(img, lambda dr, side=side: dr.polygon(_ellipse(f, side * 0.0345, cz + 0.0165, 0.022, 0.009),
                                                          fill=(198, 142, 148, 74)), 8 * S)
        _eye(img, f, side * 0.0345, cz, side, S,
             iris_top=(66, 132, 214), iris_bottom=(24, 58, 138), iris_rim=(15, 30, 76),
             lash_col=LASH, eye_w=0.0248, eye_h=0.0212)
        _brow(ImageDraw.Draw(img), f, side * 0.0345, cz, side, S, (170, 122, 54))
        # lower lash line accent at the outer corner
        d = ImageDraw.Draw(img)
        d.line(_bezier(f, (side * 0.0345 + side * 0.0145, cz - 0.0110), (side * 0.0345 + side * 0.0215, cz - 0.0128),
                       (side * 0.0345 + side * 0.0265, cz - 0.0140), (side * 0.0345 + side * 0.0300, cz - 0.0152)),
               fill=(92, 54, 62, 160), width=max(1, int(1.3 * S)))

    # ---- nose: soft bridge shadow + tip light + nostril hints --------------
    d = ImageDraw.Draw(img)
    _soft_layer(img, lambda dr: dr.polygon([(0.006, 1.5000), (0.011, 1.4750), (0.004, 1.4705), (0.000, 1.4770)],
                                           fill=(180, 122, 118, 110)), 6 * S)
    _soft_layer(img, lambda dr: dr.polygon(_ellipse(f, 0.000, 1.4715, 0.0080, 0.0038), fill=(230, 160, 148, 120)), 4 * S)
    d.polygon(_ellipse(f, 0.0020, 1.4708, 0.0044, 0.0021), fill=(255, 238, 226, 200))
    for side in (-1, 1):
        d.polygon(_ellipse(f, side * 0.0060, 1.4662, 0.0025, 0.0011), fill=(160, 94, 96, 150))
    # ---- mouth ------------------------------------------------------------
    _soft_layer(img, lambda dr: dr.polygon(_ellipse(f, 0, 1.4390, 0.0140, 0.0045), fill=(176, 100, 106, 90)), 6 * S)
    d = ImageDraw.Draw(img)
    _lips(d, f, S, width=0.0260, cz=1.4510, color=(198, 88, 104), dark=(120, 40, 60))
    # tiny beauty mark (left of mouth) - baroque character detail
    d.polygon(_ellipse(f, -0.0225, 1.4430, 0.0016, 0.0016), fill=(96, 42, 44, 255))

    # ---- circlet filigree at the brow line --------------------------------
    d = ImageDraw.Draw(img)
    hairline = 1.5760
    d.line(_bezier(f, (-0.070, hairline - 0.004), (-0.035, hairline + 0.004), (0.035, hairline + 0.004), (0.070, hairline - 0.004)),
           fill=(212, 166, 86, 130), width=max(1, int(1.4 * S)))
    for dx in (-0.043, 0.0, 0.043):
        cx = dx
        cz = hairline + (0.0065 if dx == 0 else 0.0035)
        d.polygon(_ellipse(f, cx, cz, 0.0050, 0.0034), fill=(228, 182, 96, 170))
        d.polygon(_ellipse(f, cx, cz + 0.0006, 0.0022, 0.0014), fill=(255, 240, 190, 210))


def _hanzo(img, f, S):
    x0, x1 = -0.060, 0.060
    z0, z1 = 1.611, 1.650
    band = [f(x0, z0 + 0.006), f(x0 + 0.014, z1), f(-0.020, z1 + 0.0015), f(0.0, z1 - 0.0008),
            f(0.020, z1 + 0.0015), f(x1 - 0.014, z1), f(x1, z0 + 0.006), f(x1 - 0.012, z0 - 0.002),
            f(0.0, z0 + 0.0010), f(x0 + 0.012, z0 - 0.002)]
    _soft_layer(img, lambda dr: dr.polygon(band, fill=(236, 178, 142, 255)), 3 * S)
    d = ImageDraw.Draw(img)
    d.polygon(band, fill=SKIN_LIGHT + (255,))
    # skin shading: brow shadow across the slit, cheekbone warmth at the lower edge
    _soft_layer(img, lambda dr: dr.polygon([f(x0, z1 - 0.003), f(x1, z1 - 0.003), f(x1, z1 - 0.010), f(x0, z0)], fill=(146, 78, 74, 150)), 5 * S)
    _soft_layer(img, lambda dr: dr.polygon([f(x1, z1), f(x1 - 0.02, z0), f(x1 - 0.05, z1)], fill=(190, 118, 106, 110)), 6 * S)
    # cowl edges inked in so the decal seams disappear
    d = ImageDraw.Draw(img)
    d.line([f(x0 + 0.002, z0 + 0.004), f(x0 + 0.020, z1 - 0.002)], fill=(26, 26, 40, 200), width=max(1, int(1.7 * S)))
    d.line([f(x1 - 0.002, z0 + 0.004), f(x1 - 0.020, z1 - 0.002)], fill=(26, 26, 40, 200), width=max(1, int(1.7 * S)))
    d.line([f(x0 + 0.01, z0 + 0.0005), f(0.0, z0 + 0.0025), f(x1 - 0.01, z0 + 0.0005)], fill=(28, 26, 38, 180), width=max(1, int(1.4 * S)))

    for side in (-1, 1):
        cx, cz = side * 0.0290, 1.6320
        _eye(img, f, cx, cz, side, S,
             iris_top=(226, 124, 52), iris_bottom=(112, 34, 22), iris_rim=(58, 18, 14),
             lash_col=(28, 18, 22), eye_w=0.0205, eye_h=0.0145)
        # stern lower-lid tension + angled brow painted on the brow skin
        d = ImageDraw.Draw(img)
        brow = _bezier(f, (cx - side * 0.0240, cz + 0.0125), (cx - side * 0.008, cz + 0.0210),
                       (cx + side * 0.012, cz + 0.0170), (cx + side * 0.0250, cz + 0.0100))
        d.polygon(_taper_poly(f, brow, [3.2 * S, 4.0 * S, 3.0 * S, 1.2 * S]), fill=(38, 24, 24, 245))
        # under-eye war paint (shinobi red streak)
        _soft_layer(img, lambda dr, side=side: dr.polygon([(cx + side * 0.003, cz - 0.0115), (cx + side * 0.019, cz - 0.0130),
                                                           (cx + side * 0.023, cz - 0.0095), (cx + side * 0.004, cz - 0.0080)],
                                                          fill=(142, 26, 30, 160)), 2 * S)
    # scar on his left cheekbone
    d = ImageDraw.Draw(img)
    d.line([f(0.030, 1.6210), f(0.041, 1.6120), f(0.046, 1.6070)], fill=(158, 82, 76, 150), width=max(1, int(1.0 * S)))
    # nose bridge shadow below the slit
    _soft_layer(img, lambda dr: dr.polygon([(0.004, z0 - 0.002), (-0.006, z0 - 0.010), (0.010, z0 - 0.010)],
                                           fill=(120, 58, 56, 90)), 4 * S)
