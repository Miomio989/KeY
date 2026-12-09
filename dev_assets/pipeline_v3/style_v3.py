"""
KeY pipeline v3 - unified art direction.
========================================
One authoritative place for the look of the playable cast:

* painterly anime/cel EEVEE shaders (warm key, cool shadow, painted specular, silhouette rim,
  procedural brush break-up, cloth weave, hair banding, layered metal)
* the sprite light rig (same rig for every character and every frame -> uniform lighting)
* the HDR-ish post grade applied to every rendered frame (bloom, split-tone, painterly grain)
* character accent palettes

The shaders are emission-only on purpose: the game ships raster sprites, so the shading has to be
baked into the pixels.  Everything therefore goes through Shader-to-RGB, exactly like a painted
2D illustration rather than a PBR preview.
"""
import math

# ------------------------------------------------------------------------------------------------
# Character accents (kept in one table so both fighters share one light / one grade).

CHARACTERS = {
    "char1": dict(
        label="Hanzo",
        key="char1_hanzo",
        accent=(0.98, 0.24, 0.20),
        accent2=(1.00, 0.70, 0.24),
        rim=(0.52, 0.82, 1.00),
        spec=(1.00, 0.94, 0.84),
        portrait_bg=((16, 10, 18), (76, 18, 26), (12, 20, 24)),
        grade_shadow=(0.94, 0.96, 1.05),
        grade_high=(1.04, 1.00, 0.94),
    ),
    "char2": dict(
        label="Charlotte",
        key="char2_charlotte",
        accent=(0.42, 0.62, 1.00),
        accent2=(1.00, 0.78, 0.35),
        rim=(0.72, 0.86, 1.00),
        spec=(1.00, 0.96, 0.88),
        portrait_bg=((12, 14, 30), (34, 44, 96), (10, 14, 22)),
        grade_shadow=(0.95, 0.97, 1.06),
        grade_high=(1.04, 1.01, 0.96),
    ),
}


# ------------------------------------------------------------------------------------------------
# Shading recipes.  Values are visual, not physical: ramp positions are diffuse-luminance breakpoints.

RECIPES = {
    "skin":  dict(shadow=(0.60, 0.42, 0.48), mid=(0.94, 0.78, 0.73), hi=(1.10, 1.03, 0.96),
                  spec=0.22, spec_rough=0.42, rim=0.34, rim_col=(1.00, 0.80, 0.72), sheen=0.0),
    "hair":  dict(shadow=(0.34, 0.23, 0.34), mid=(0.80, 0.62, 0.46), hi=(1.16, 1.06, 0.86),
                  spec=0.95, spec_rough=0.26, rim=0.70, rim_col=(1.00, 0.86, 0.62), sheen=0.55),
    "gold":  dict(shadow=(0.29, 0.17, 0.10), mid=(0.92, 0.60, 0.20), hi=(1.22, 0.94, 0.52),
                  spec=1.35, spec_rough=0.17, rim=0.75, rim_col=(1.00, 0.80, 0.44), sheen=0.30),
    "steel": dict(shadow=(0.17, 0.21, 0.34), mid=(0.70, 0.79, 0.95), hi=(1.20, 1.16, 1.06),
                  spec=1.45, spec_rough=0.15, rim=0.90, rim_col=(0.74, 0.90, 1.00), sheen=0.18),
    "suit":  dict(shadow=(0.11, 0.22, 0.26), mid=(0.82, 0.83, 0.86), hi=(1.08, 1.04, 0.98),
                  spec=0.34, spec_rough=0.40, rim=0.52, rim_col=(0.55, 0.86, 1.00), sheen=0.20),
    "cloth": dict(shadow=(0.15, 0.17, 0.36), mid=(0.82, 0.81, 0.90), hi=(1.10, 1.02, 0.94),
                  spec=0.20, spec_rough=0.50, rim=0.44, rim_col=(0.68, 0.84, 1.00), sheen=0.16),
    "red":   dict(shadow=(0.31, 0.07, 0.14), mid=(0.92, 0.36, 0.33), hi=(1.16, 0.68, 0.48),
                  spec=0.62, spec_rough=0.28, rim=0.66, rim_col=(1.00, 0.62, 0.50), sheen=0.34),
}

DECAL_NAME_MAP = {
    "skin": ("skin", "face", "head", "hand"),
    "hair": ("hair", "blonde"),
    "gold": ("gold", "bronze", "trim", "brass"),
    "steel": ("steel", "katana", "rapier", "plate", "blade", "metal"),
    "suit": ("suit", "gi", "hood", "bodyarmor", "pauldron", "armor", "greave", "bracer", "vambrace", "dark"),
    "red": ("scarf", "sash", "red", "crimson"),
    "cloth": ("cloth", "tabard", "blue", "skirt", "collar", "cape"),
}


def recipe_for(name):
    low = name.lower()
    if "outline" in low:
        return "steel", dict(spec=0.0, rim=0.0)
    if "decal" in low:
        return "skin", dict(spec=0.05, rim=0.05)
    for key, words in DECAL_NAME_MAP.items():
        for w in words:
            if w in low:
                return key, {}
    return "cloth", {}


# ------------------------------------------------------------------------------------------------
# Blender shader builder

def _node(nt, typ, x=0.0, y=0.0, **kw):
    n = nt.nodes.new(typ)
    n.location = (x, y)
    for k, v in kw.items():
        setattr(n, k, v)
    return n


def _ramp(nt, x, y, stops, interp="EASE"):
    r = _node(nt, "ShaderNodeValToRGB", x, y)
    r.color_ramp.interpolation = interp
    els = r.color_ramp.elements
    while len(els) < len(stops):
        els.new(0.5)
    for e, (pos, col) in zip(els, stops):
        e.position = pos
        e.color = (col[0], col[1], col[2], 1.0)
    return r


def _math(nt, op, x, y, a=None, b=None, clamp=False):
    n = _node(nt, "ShaderNodeMath", x, y, operation=op, use_clamp=clamp)
    if a is not None:
        n.inputs[0].default_value = a
    if b is not None:
        n.inputs[1].default_value = b
    return n


def _mix(nt, x, y, fac=1.0, blend="MULTIPLY"):
    n = _node(nt, "ShaderNodeMixRGB", x, y, blend_type=blend)
    n.inputs["Fac"].default_value = fac
    return n


def _image(nt, path, colorspace="sRGB", x=-1400, y=-200):
    img = _node(nt, "ShaderNodeTexImage", x, y)
    try:
        from bpy import data
        img.image = data.images.load(path, check_existing=True)
        img.image.colorspace_settings.name = colorspace
    except Exception:
        pass
    img.interpolation = "Linear"
    return img


def make_painterly_material(name, albedo_path=None, normal_path=None, decal_path=None,
                            accent=None, use_vcol=True, overrides=None, material_role=None):
    """Painterly illustration shader.  *albedo_path* / *decal_path* optional textures."""
    import bpy

    accent = accent or CHARACTERS["char1"]
    key, ov = recipe_for(material_role or name)
    R = dict(RECIPES[key])
    R.update(ov)
    R.update(overrides or {})

    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    L = nt.links
    Y = -260

    # ---- albedo ---------------------------------------------------------------
    attr = _node(nt, "ShaderNodeAttribute", -1650, 260, attribute_name="Col", attribute_type="GEOMETRY")
    col = attr.outputs["Color"]
    spec_mask = attr.outputs["Alpha"]
    if albedo_path:
        tex = _image(nt, albedo_path, "sRGB", -1650, 480)
        tm = _mix(nt, -1430, 380, 1.0, "MULTIPLY")
        L.new(tex.outputs["Color"], tm.inputs["Color1"])
        L.new(col, tm.inputs["Color2"])
        col = tm.outputs["Color"]
    if decal_path:
        det = _image(nt, decal_path, "sRGB", -1650, -120)
        dm = _mix(nt, -1430, -120, 1.0, "MULTIPLY")
        L.new(det.outputs["Color"], dm.inputs["Color1"])
        L.new(col, dm.inputs["Color2"])
        col = dm.outputs["Color"]
        # painted decals must stay legible: light them only very softly
        R["spec"] *= 0.15
        R["rim"] *= 0.10

    # procedural brush break-up (rest-pose generated coords -> glued to the deforming surface)
    tc = _node(nt, "ShaderNodeTexCoord", -1650, -400)
    nz = _node(nt, "ShaderNodeTexNoise", -1450, -400)
    nz.inputs["Scale"].default_value = 34.0
    nz.inputs["Detail"].default_value = 6.0
    nz.inputs["Roughness"].default_value = 0.62
    L.new(tc.outputs["Generated"], nz.inputs["Vector"])
    nr = _node(nt, "ShaderNodeMapRange", -1250, -400)
    nr.inputs["From Min"].default_value = 0.2
    nr.inputs["From Max"].default_value = 0.8
    nr.inputs["To Min"].default_value = 0.94
    nr.inputs["To Max"].default_value = 1.06
    L.new(nz.outputs["Fac"], nr.inputs["Value"])
    var = _mix(nt, -1060, 200, 1.0, "MULTIPLY")
    L.new(col, var.inputs["Color1"])
    L.new(nr.outputs["Result"], var.inputs["Color2"])
    albedo = var.outputs["Color"]

    # subtle textile weave for cloth / tabard
    if key == "cloth":
        wv = _node(nt, "ShaderNodeTexWave", -1450, -640)
        wv.inputs["Scale"].default_value = 155.0
        wv.inputs["Distortion"].default_value = 2.6
        wv.inputs["Detail"].default_value = 2.0
        L.new(tc.outputs["Generated"], wv.inputs["Vector"])
        wr = _node(nt, "ShaderNodeMapRange", -1260, -640)
        wr.inputs["To Min"].default_value = 0.90
        wr.inputs["To Max"].default_value = 1.05
        L.new(wv.outputs["Fac"], wr.inputs["Value"])
        wm = _mix(nt, -880, 200, 1.0, "MULTIPLY")
        L.new(albedo, wm.inputs["Color1"])
        L.new(wr.outputs["Result"], wm.inputs["Color2"])
        albedo = wm.outputs["Color"]

    # normal map (keeps the painterly shading glued to armour rims and folds)
    normal_socket = None
    if normal_path:
        ntex = _image(nt, normal_path, "Non-Color", -1650, -880)
        nm = _node(nt, "ShaderNodeNormalMap", -1400, -880)
        nm.inputs["Strength"].default_value = 0.55
        L.new(ntex.outputs["Color"], nm.inputs["Color"])
        normal_socket = nm.outputs["Normal"]

    # ---- diffuse -> ramp ------------------------------------------------------
    diff = _node(nt, "ShaderNodeBsdfDiffuse", -850, 420)
    if normal_socket:
        L.new(normal_socket, diff.inputs["Normal"])
    diff.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    s2r = _node(nt, "ShaderNodeShaderToRGB", -640, 420)
    L.new(diff.outputs["BSDF"], s2r.inputs["Shader"])
    bw = _node(nt, "ShaderNodeRGBToBW", -460, 420)
    L.new(s2r.outputs["Color"], bw.inputs["Color"])
    # brush-modulated ramp factor: painterly edges, never a perfectly clean vector band
    ff = _math(nt, "MULTIPLY", -290, 420)
    ff.inputs[1].default_value = 1.0
    L.new(bw.outputs["Val"], ff.inputs[0])
    fnoise = _node(nt, "ShaderNodeTexNoise", -460, 620)
    fnoise.inputs["Scale"].default_value = 18.0
    fnoise.inputs["Detail"].default_value = 3.0
    L.new(tc.outputs["Generated"], fnoise.inputs["Vector"])
    fsub = _node(nt, "ShaderNodeMapRange", -300, 620)
    fsub.inputs["To Min"].default_value = -0.028
    fsub.inputs["To Max"].default_value = 0.028
    L.new(fnoise.outputs["Fac"], fsub.inputs["Value"])
    fadd = _math(nt, "ADD", -110, 470, clamp=True)
    L.new(bw.outputs["Val"], fadd.inputs[0])
    L.new(fsub.outputs["Result"], fadd.inputs[1])

    shadow, mid, hi = R["shadow"], R["mid"], R["hi"]
    dk = tuple(c * 0.52 for c in shadow)
    ramp = _ramp(nt, 80, 470, [
        (0.00, dk),
        (0.18, shadow),
        (0.34, tuple(0.55 * shadow[i] + 0.45 * mid[i] for i in range(3))),
        (0.55, mid),
        (0.80, (1.0, 1.0, 1.0)),
        (0.95, hi),
    ])
    L.new(fadd.outputs["Val"], ramp.inputs["Fac"])
    shade = _mix(nt, 330, 240, 1.0, "MULTIPLY")
    L.new(albedo, shade.inputs["Color1"])
    L.new(ramp.outputs["Color"], shade.inputs["Color2"])
    shaded = shade.outputs["Color"]

    # ---- anatomical ambient occlusion (soft, painterly) ----------------------
    try:
        ao = _node(nt, "ShaderNodeAmbientOcclusion", -640, -80)
        ao.inputs["Distance"].default_value = 0.16
        ao.samples = 8
        aor = _node(nt, "ShaderNodeMapRange", -440, -80)
        aor.inputs["From Min"].default_value = 0.0
        aor.inputs["From Max"].default_value = 1.0
        aor.inputs["To Min"].default_value = 0.64
        aor.inputs["To Max"].default_value = 1.0
        L.new(ao.outputs["AO"], aor.inputs["Value"])
        aom = _mix(nt, 620, 160, 1.0, "MULTIPLY")
        L.new(shaded, aom.inputs["Color1"])
        L.new(aor.outputs["Result"], aom.inputs["Color2"])
        shaded = aom.outputs["Color"]
    except Exception:
        pass

    # ---- painted specular ----------------------------------------------------
    spec = R["spec"]
    if spec > 0.001:
        gl = _node(nt, "ShaderNodeBsdfGlossy", -850, 40)
        gl.inputs["Roughness"].default_value = R["spec_rough"]
        L.new(albedo, gl.inputs["Color"])
        if normal_socket:
            L.new(normal_socket, gl.inputs["Normal"])
        gs = _node(nt, "ShaderNodeShaderToRGB", -640, 40)
        L.new(gl.outputs["BSDF"], gs.inputs["Shader"])
        gbw = _node(nt, "ShaderNodeRGBToBW", -460, 40)
        L.new(gs.outputs["Color"], gbw.inputs["Color"])
        sr = _ramp(nt, 80, 20, [(0.00, (0, 0, 0)), (0.72, (0, 0, 0)), (0.83, (0.65, 0.65, 0.65)), (1.30, (1, 1, 1))], "LINEAR")
        L.new(gbw.outputs["Val"], sr.inputs["Fac"])
        smask = _math(nt, "MULTIPLY", 330, -60)
        smask.inputs[1].default_value = spec
        L.new(sr.outputs["Color"], smask.inputs[0])
        L.new(spec_mask, smask.inputs[0]) if False else None
        scol = _mix(nt, 620, -40, 1.0, "MULTIPLY")
        scol.inputs["Color1"].default_value = (accent["spec"][0], accent["spec"][1], accent["spec"][2], 1.0)
        L.new(smask.outputs["Value"], scol.inputs["Color2"])
        sadd = _mix(nt, 820, 140, 1.0, "ADD")
        L.new(shaded, sadd.inputs["Color1"])
        L.new(scol.outputs["Color"], sadd.inputs["Color2"])
        shaded = sadd.outputs["Color"]

    # ---- silhouette rim ------------------------------------------------------
    rim = R["rim"]
    if rim > 0.001:
        lw = _node(nt, "ShaderNodeLayerWeight", -850, -300)
        lw.inputs["Blend"].default_value = 0.38
        rr = _ramp(nt, -640, -300, [(0.00, (0, 0, 0)), (0.58, (0, 0, 0)), (0.86, (0.55, 0.55, 0.55)), (1.0, (1, 1, 1))], "EASE")
        L.new(lw.outputs["Facing"], rr.inputs["Fac"])
        rmul = _math(nt, "MULTIPLY", -440, -330)
        rmul.inputs[1].default_value = rim
        L.new(rr.outputs["Color"], rmul.inputs[0])
        rcol = _mix(nt, -440, -120, 1.0, "MULTIPLY")
        rcol.inputs["Color1"].default_value = (R["rim_col"][0], R["rim_col"][1], R["rim_col"][2], 1.0)
        L.new(rmul.outputs["Value"], rcol.inputs["Color2"])
        radd = _mix(nt, 1030, 120, 1.0, "ADD")
        L.new(shaded, radd.inputs["Color1"])
        L.new(rcol.outputs["Color"], radd.inputs["Color2"])
        shaded = radd.outputs["Color"]

    # ---- accessory sheen (hair / metal) -------------------------------------
    if R.get("sheen", 0) > 0.001:
        sh = _node(nt, "ShaderNodeLayerWeight", -850, -560)
        sh.inputs["Blend"].default_value = 0.20
        shr = _ramp(nt, -640, -560, [(0.0, (0, 0, 0)), (0.55, (0, 0, 0.05)), (0.80, (1, 1, 1))], "EASE")
        L.new(sh.outputs["Facing"], shr.inputs["Fac"])
        sheen_col = _mix(nt, -440, -560, 1.0, "MULTIPLY")
        sheen_col.inputs["Color1"].default_value = (R["rim_col"][0], R["rim_col"][1], R["rim_col"][2], 1)
        L.new(shr.outputs["Color"], sheen_col.inputs["Color2"])
        smix = _mix(nt, 1200, 60, 0.16 * R["sheen"], "ADD")
        L.new(shaded, smix.inputs["Color1"])
        L.new(sheen_col.outputs["Color"], smix.inputs["Color2"])
        shaded = smix.outputs["Color"]

    em = _node(nt, "ShaderNodeEmission", 1420, 160)
    L.new(shaded, em.inputs["Color"])
    out = _node(nt, "ShaderNodeOutputMaterial", 1640, 160)
    L.new(em.outputs["Emission"], out.inputs["Surface"])
    try:
        mat.use_backface_culling = False
    except Exception:
        pass
    return mat


def make_ink_outline(name, color=(0.045, 0.028, 0.052)):
    """Warm-black ink line, used with the inverted-hull solidify pass."""
    import bpy
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    em = _node(nt, "ShaderNodeEmission", 0, 0)
    em.inputs["Color"].default_value = (color[0], color[1], color[2], 1.0)
    em.inputs["Strength"].default_value = 1.0
    out = _node(nt, "ShaderNodeOutputMaterial", 260, 0)
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    mat.use_backface_culling = True
    return mat


def flat_decal_material(name, tex_path):
    """Painted face decal - lit only by a faint toon shadow so the artwork stays pristine."""
    import bpy
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    L = nt.links
    tex = _image(nt, tex_path, "sRGB", -500, 0)
    em = _node(nt, "ShaderNodeEmission", 300, 0)
    L.new(tex.outputs["Color"], em.inputs["Color"])
    tr = _node(nt, "ShaderNodeBsdfTransparent", 100, -220)
    mx = _node(nt, "ShaderNodeMixShader", 520, 0)
    L.new(tex.outputs["Alpha"], mx.inputs["Fac"])
    L.new(tr.outputs["BSDF"], mx.inputs[1])
    L.new(em.outputs["Emission"], mx.inputs[2])
    out = _node(nt, "ShaderNodeOutputMaterial", 740, 0)
    L.new(mx.outputs["Shader"], out.inputs["Surface"])
    try:
        mat.surface_render_method = "BLENDED"
    except Exception:
        try:
            mat.blend_method = "BLEND"
        except Exception:
            pass
    return mat


# ------------------------------------------------------------------------------------------------
# Uniform sprite light rig

def build_lights_v3(which="char1", portrait=False):
    """Same rig for every frame of every character.  Warm key (upper front-left), cool fill,
    strong cyan rim from behind, warm bounce.  Only the key casts shadows."""
    import bpy
    from mathutils import Vector

    for o in [o for o in bpy.data.objects if o.type == "LIGHT"]:
        bpy.data.objects.remove(o, do_unlink=True)
    key_energy = 3.35 if portrait else 3.05
    rim_energy = 3.9 if portrait else 3.15

    def sun(name, src, energy, color, shadow=False, angle=9.0):
        ld = bpy.data.lights.new(name, "SUN")
        ld.energy = energy
        ld.color = color
        ld.angle = math.radians(angle)
        ld.use_shadow = shadow
        ob = bpy.data.objects.new(name, ld)
        bpy.context.scene.collection.objects.link(ob)
        ob.rotation_euler = (-Vector(src)).normalized().to_track_quat("-Z", "Y").to_euler()
        return ob

    sun("Key_Warm", (-0.62, -0.72, 0.92), key_energy, (1.0, 0.945, 0.855), True, 5.0)
    sun("Fill_Cool", (0.88, -0.62, 0.18), 0.72, (0.60, 0.73, 1.0), False, 14.0)
    sun("Rim_Accent", (0.30, 0.94, 0.52), rim_energy, (0.58, 0.84, 1.0), False, 6.0)
    sun("Bounce_Warm", (0.10, -0.55, -0.55), 0.30, (1.0, 0.56, 0.38), False, 20.0)


def configure_world_v3(scene, portrait=False):
    import bpy
    w = bpy.data.worlds.new("KeY_UnifiedWorld")
    w.use_nodes = True
    bg = w.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.17, 0.14, 0.235, 1.0) if not portrait else (0.10, 0.09, 0.15, 1.0)
    bg.inputs["Strength"].default_value = 0.42 if not portrait else 0.55
    scene.world = w
    return w


# ------------------------------------------------------------------------------------------------
# Composite grade (frames are rendered linear-ish with Standard view transform, then graded)

def _np():
    import numpy as np
    return np


def grade_sprite(img, which="char1", bloom=0.55, grain=0.016, contrast=1.06, saturation=1.075):
    """Painterly final grade: bloom from painted speculars, split-tone, micro-grain.
    Operates on straight RGBA and returns straight RGBA (clean transparent edges)."""
    np = _np()
    from PIL import Image, ImageFilter

    a = np.asarray(img.convert("RGBA"), dtype=np.float32) / 255.0
    rgb, alpha = a[..., :3], a[..., 3:4]
    acc = CHARACTERS.get(which, CHARACTERS["char1"])

    # Screen-space bloom from bright speculars, weighted by coverage.
    lum = rgb @ np.array([0.299, 0.587, 0.114], np.float32)
    bright = np.clip((lum - 0.72) / 0.28, 0.0, 1.0)[..., None] * alpha
    hi = np.clip(rgb * bright, 0, 1)
    hi_img = Image.fromarray((np.concatenate([hi, alpha], -1) * 255).astype(np.uint8), "RGBA")
    for radius, mul in ((9.0, 0.42), (3.0, 0.38)):
        blur = np.asarray(hi_img.filter(ImageFilter.GaussianBlur(radius)), np.float32) / 255.0
        rgb = rgb + blur[..., :3] * mul * bloom
    rgb = np.clip(rgb, 0, 1)

    # split-tone: cool the shadow mass, warm the light
    t = lum[..., None]
    sh = np.array(acc["grade_shadow"], np.float32).reshape(1, 1, 3)
    hl = np.array(acc["grade_high"], np.float32).reshape(1, 1, 3)
    rgb = rgb * (sh * (1.0 - t) + hl * t)

    # gentle S-curve + saturation
    rgb = np.clip(rgb, 0, 1)
    rgb = np.clip((rgb - 0.5) * contrast + 0.5, 0, 1)
    grey = rgb @ np.array([0.299, 0.587, 0.114], np.float32)[None, None, :]
    rgb = np.clip(grey + (rgb - grey) * saturation, 0, 1)

    # painted paper grain (very low frequency, only on covered pixels)
    rng = np.random.default_rng(7)
    h, w = rgb.shape[:2]
    n = rng.normal(0.0, 1.0, (h // 2 + 1, w // 2 + 1)).astype(np.float32)
    n = np.asarray(Image.fromarray(((n * 0.5 + 0.5) * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR), np.float32) / 255.0 - 0.5
    rgb = np.clip(rgb + n[..., None] * grain * alpha, 0, 1)

    # keep edges clean: unpremultiply-safe output
    out = np.concatenate([rgb * alpha, alpha], -1)  # premultiplied for safe filtering
    return out


def to_image(premult_rgba):
    from PIL import Image
    np = _np()
    a = np.clip(premult_rgba, 0, 1)
    alpha = a[..., 3:4]
    rgb = np.where(alpha > 1e-4, a[..., :3] / np.maximum(alpha, 1e-4), 0.0)
    return Image.fromarray(np.clip(np.concatenate([rgb, alpha], -1) * 255.0, 0, 255).astype(np.uint8), "RGBA")


def post_frame(img, which="char1"):
    prem = grade_sprite(img, which)
    return to_image(prem)
