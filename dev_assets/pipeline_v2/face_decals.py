"""KeY pipeline v2 - painted anime face decals (drawn at 2x and downsampled)."""
import math
from PIL import Image, ImageDraw, ImageFilter


def _px(box_x, box_z, W, H):
    def f(x, z):
        return ((x - box_x[0]) / (box_x[1] - box_x[0]) * W, (1.0 - (z - box_z[0]) / (box_z[1] - box_z[0])) * H)
    return f


def _poly_arc(f, cx, cz, rx, rz, a0, a1, n=28):
    return [f(cx + rx * math.cos(math.radians(a0 + (a1 - a0) * i / n)), cz + rz * math.sin(math.radians(a0 + (a1 - a0) * i / n))) for i in range(n + 1)]


def draw_face_decal(kind, path, box_x, box_z, W=1024):
    dx, dz = box_x[1] - box_x[0], box_z[1] - box_z[0]
    H = int(round(W * dz / dx))
    S = 2
    img = Image.new("RGBA", (W * S, H * S), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    f = _px(box_x, box_z, W * S, H * S)
    if kind == "charlotte":
        _charlotte(img, d, f, S)
    else:
        _hanzo(img, d, f, S)
    img = img.resize((W, H), Image.LANCZOS)
    img.save(path)
    return path


def _eye_charlotte(d, f, cx, cz, side, S):
    # sclera
    w, h = 0.020, 0.0235
    sclera = _poly_arc(f, cx, cz, w, h, 0, 360, 48)
    d.polygon(sclera, fill=(255, 250, 250, 255))
    # iris (vertical gradient blue -> teal) built from stacked ellipses
    ir_w, ir_h = 0.0150, 0.0215
    icz = cz - 0.0012
    for i in range(14):
        t = i / 13.0
        col = (int(34 + 70 * t), int(70 + 120 * t), int(170 + 70 * t), 255)
        d.polygon(_poly_arc(f, cx + side * 0.0008, icz - 0.0030 * t + 0.0030, ir_w * (1 - 0.06 * t), ir_h * (1 - 0.28 * t), 0, 360, 40), fill=col) if False else None
    base = _poly_arc(f, cx + side * 0.0006, icz, ir_w, ir_h, 0, 360, 48)
    d.polygon(base, fill=(36, 72, 178, 255))
    low = _poly_arc(f, cx + side * 0.0006, icz - 0.0045, ir_w * 0.88, ir_h * 0.62, 0, 360, 40)
    d.polygon(low, fill=(92, 178, 238, 255))
    low2 = _poly_arc(f, cx + side * 0.0006, icz - 0.0085, ir_w * 0.66, ir_h * 0.30, 0, 360, 40)
    d.polygon(low2, fill=(168, 236, 250, 255))
    pup = _poly_arc(f, cx + side * 0.0006, icz + 0.0008, ir_w * 0.36, ir_h * 0.46, 0, 360, 32)
    d.polygon(pup, fill=(14, 22, 66, 255))
    # highlights
    hl = _poly_arc(f, cx - side * 0.0042, icz + 0.0085, 0.0042, 0.0050, 0, 360, 24)
    d.polygon(hl, fill=(255, 255, 255, 255))
    hl2 = _poly_arc(f, cx + side * 0.0050, icz - 0.0060, 0.0020, 0.0024, 0, 360, 20)
    d.polygon(hl2, fill=(255, 255, 255, 235))
    # upper lid / lash line (thick, flaring outward)
    lid = _poly_arc(f, cx, cz + 0.0008, w * 1.04, h * 1.04, 8, 172, 40)
    for k, wd in enumerate((7, 5)):
        d.line(lid, fill=(52, 30, 36, 255), width=int(wd * S * 1.7), joint="curve")
    ox = cx + side * (w + 0.0030)
    flick = [f(cx + side * w * 0.80, cz + h * 0.62), f(ox, cz + 0.0045), f(ox + side * 0.0020, cz + 0.0072)]
    d.line(flick, fill=(52, 30, 36, 255), width=int(5 * S * 1.6), joint="curve")
    # lower lid hint
    low_l = _poly_arc(f, cx, cz, w * 0.96, h * 0.96, 215, 325, 24)
    d.line(low_l, fill=(150, 96, 100, 190), width=int(2.2 * S), joint="curve")
    # eyelid crease
    cr = _poly_arc(f, cx, cz + 0.0045, w * 0.95, h * 1.02, 30, 150, 28)
    d.line(cr, fill=(184, 112, 110, 150), width=int(2.0 * S), joint="curve")


def _charlotte(img, d, f, S):
    cz = 1.5075
    blush = Image.new("RGBA", img.size, (0, 0, 0, 0))
    bd = ImageDraw.Draw(blush)
    for side in (-1, 1):
        bd.polygon(_poly_arc(f, side * 0.050, cz - 0.026, 0.014, 0.0075, 0, 360, 36), fill=(255, 120, 130, 120))
    blush = blush.filter(ImageFilter.GaussianBlur(9 * S))
    img.alpha_composite(blush)
    d = ImageDraw.Draw(img)
    for side in (-1, 1):
        _eye_charlotte(d, f, side * 0.0345, cz, side, S)
        # eyebrow: thin tapering arc
        br = [f(side * (0.0345 - 0.020), cz + 0.0345), f(side * (0.0345 - 0.004), cz + 0.0400), f(side * (0.0345 + 0.014), cz + 0.0372), f(side * (0.0345 + 0.024), cz + 0.0318)]
        d.line(br, fill=(176, 126, 52, 255), width=int(4.5 * S), joint="curve")
    # nose (tiny shadow dot + highlight)
    d.polygon(_poly_arc(f, 0.0, 1.4745, 0.0032, 0.0020, 0, 360, 20), fill=(214, 140, 126, 200))
    # mouth: small soft smile
    m = [f(-0.0105, 1.4515), f(-0.004, 1.4468), f(0.004, 1.4468), f(0.0105, 1.4515)]
    d.line(m, fill=(170, 70, 84, 255), width=int(3.2 * S), joint="curve")
    d.polygon(_poly_arc(f, 0.0, 1.4456, 0.0042, 0.0016, 180, 360, 18), fill=(222, 112, 120, 150))


def _hanzo(img, d, f, S):
    skin = (236, 178, 142, 255)
    # eye band (exposed skin slit through the cowl)
    band = []
    x0, x1, z0, z1 = -0.058, 0.058, 1.617, 1.646
    pts = [f(x0, (z0 + z1) / 2)]
    pts += [f(x0 + 0.008, z1 + 0.003), f(-0.02, z1 + 0.0015), f(0.0, z1 - 0.0008), f(0.02, z1 + 0.0015), f(x1 - 0.008, z1 + 0.003)]
    pts += [f(x1, (z0 + z1) / 2), f(x1 - 0.008, z0 - 0.002), f(0.0, z0 + 0.0004), f(x0 + 0.008, z0 - 0.002)]
    d.polygon(pts, fill=skin)
    shade = Image.new("RGBA", img.size, (0, 0, 0, 0))
    sd = ImageDraw.Draw(shade)
    sd.polygon([f(x0, z1 + 0.004), f(x1, z1 + 0.004), f(x1, z1 - 0.007), f(x0, z1 - 0.007)], fill=(70, 30, 30, 130))
    shade = shade.filter(ImageFilter.GaussianBlur(5 * S))
    mask = Image.new("L", img.size, 0)
    ImageDraw.Draw(mask).polygon(pts, fill=255)
    shade.putalpha(Image.composite(shade.getchannel("A"), Image.new("L", img.size, 0), mask))
    img.alpha_composite(shade)
    d = ImageDraw.Draw(img)
    for side in (-1, 1):
        cx, cz = side * 0.0285, 1.6318
        # fierce narrow eye: white slit, red-brown iris, sharp lid
        eye = [f(cx - side * 0.0165, cz - 0.0012), f(cx - side * 0.006, cz + 0.0072), f(cx + side * 0.012, cz + 0.0055), f(cx + side * 0.0215, cz - 0.0030),
               f(cx + side * 0.008, cz - 0.0064), f(cx - side * 0.007, cz - 0.0052)]
        d.polygon(eye, fill=(250, 240, 232, 255))
        d.polygon(_poly_arc(f, cx + side * 0.0020, cz - 0.0002, 0.0068, 0.0060, 0, 360, 32), fill=(158, 34, 30, 255))
        d.polygon(_poly_arc(f, cx + side * 0.0020, cz - 0.0016, 0.0050, 0.0032, 0, 360, 24), fill=(222, 96, 54, 255))
        d.polygon(_poly_arc(f, cx + side * 0.0024, cz + 0.0004, 0.0028, 0.0030, 0, 360, 20), fill=(26, 10, 14, 255))
        d.polygon(_poly_arc(f, cx - side * 0.0012, cz + 0.0025, 0.0016, 0.0016, 0, 360, 16), fill=(255, 255, 255, 255))
        d.line([f(cx - side * 0.0170, cz - 0.0010), f(cx - side * 0.006, cz + 0.0076), f(cx + side * 0.012, cz + 0.0058), f(cx + side * 0.0235, cz - 0.0042)],
               fill=(26, 12, 14, 255), width=int(4.5 * S), joint="curve")
        # heavy angled brow (cowl edge reads as brow ridge)
        d.polygon([f(cx - side * 0.0215, cz + 0.0100), f(cx + side * 0.0250, cz + 0.0060), f(cx + side * 0.0250, cz + 0.0108), f(cx - side * 0.0215, cz + 0.0190)],
                  fill=(30, 22, 26, 255))
