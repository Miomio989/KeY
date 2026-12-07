"""
KeY pipeline v3 - AAA Japanese/Korean Cel-Painterly EEVEE Shader System.

Implements vibrant Pixiv/ArcSys/Korean-CG anime illustration shading via EEVEE Shader-to-RGB:
  - Chromatic warm-lit / cool-saturated shadow ramps (never muddy grey/black)
  - Material-specific stylized specular bands (glossy plugsuit lacquer, anisotropic steel/gold
    armor, horizontal anime hair angel-ring halo, soft peach skin)
  - Crisp 2K UV-mapped Albedo / SpecMask / Normal / Emissive inputs
  - Thin, dynamic-weight dark chromatic inverted-hull outline (subtle so shading leads)
"""
import bpy


def _n(nt, typ, x=0, y=0, **kw):
    n = nt.nodes.new(typ)
    n.location = (x, y)
    for k, v in kw.items():
        setattr(n, k, v)
    return n


def _ramp(nt, x, y, stops, interp="LINEAR"):
    r = _n(nt, "ShaderNodeValToRGB", x, y)
    r.color_ramp.interpolation = interp
    els = r.color_ramp.elements
    while len(els) < len(stops):
        els.new(0.5)
    for e, (pos, col) in zip(els, stops):
        e.position = pos
        e.color = col
    return r


def _load_img(path, colorspace="sRGB"):
    img = bpy.data.images.load(path, check_existing=True)
    img.colorspace_settings.name = colorspace
    try:
        img.pack()
    except Exception:
        pass
    return img


def make_anime_pbr_toon(
    name,
    albedo_path=None,
    base_color=(0.8, 0.2, 0.2, 1.0),
    spec_path=None,
    normal_path=None,
    emissive_path=None,
    shadow_tint=(0.48, 0.34, 0.56),
    deep_shadow_tint=(0.30, 0.18, 0.38),
    spec_strength=0.65,
    spec_roughness=0.18,
    spec_cut=0.76,
    rim_color=(0.32, 0.42, 0.62),
    rim_strength=0.35,
    metallic_band=False,
    is_skin=False,
    normal_strength=0.45,
):
    """High-craft cel-painterly anime shader accepting 2K textures or solid colors."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    L = nt.links

    # 1. Albedo source
    if albedo_path:
        t_alb = _n(nt, "ShaderNodeTexImage", -900, 320)
        t_alb.image = _load_img(albedo_path, "sRGB")
        alb_sock = t_alb.outputs["Color"]
    else:
        c_alb = _n(nt, "ShaderNodeRGB", -900, 320)
        c_alb.outputs["Color"].default_value = base_color
        alb_sock = c_alb.outputs["Color"]

    # Optional Normal map
    norm_sock = None
    if normal_path:
        t_nrm = _n(nt, "ShaderNodeTexImage", -900, -340)
        t_nrm.image = _load_img(normal_path, "Non-Color")
        nrm_m = _n(nt, "ShaderNodeNormalMap", -620, -340)
        nrm_m.inputs["Strength"].default_value = normal_strength
        L.new(t_nrm.outputs["Color"], nrm_m.inputs["Color"])
        norm_sock = nrm_m.outputs["Normal"]

    # 2. Diffuse Cel Shading (Shader-to-RGB)
    diff = _n(nt, "ShaderNodeBsdfDiffuse", -400, 320)
    diff.inputs["Color"].default_value = (1, 1, 1, 1)
    if norm_sock:
        L.new(norm_sock, diff.inputs["Normal"])
    s2r = _n(nt, "ShaderNodeShaderToRGB", -180, 320)
    bw = _n(nt, "ShaderNodeRGBToBW", 20, 320)
    L.new(diff.outputs["BSDF"], s2r.inputs["Shader"])
    L.new(s2r.outputs["Color"], bw.inputs["Color"])

    if is_skin:
        # Soft luminous anime skin ramp — minimal dark shadow, warm peach-rose transition
        stops = [
            (0.00, (*deep_shadow_tint, 1.0)),
            (0.16, (*shadow_tint, 1.0)),
            (0.32, (0.94, 0.90, 0.91, 1.0)),
            (0.58, (1.00, 1.00, 1.00, 1.0)),
            (0.92, (1.04, 1.02, 1.00, 1.0)),
        ]
    elif metallic_band:
        # Dramatic multi-band anime armor reflection ramp!
        stops = [
            (0.00, (*deep_shadow_tint, 1.0)),
            (0.14, (*shadow_tint, 1.0)),
            (0.24, (0.68, 0.72, 0.84, 1.0)),
            (0.34, (0.48, 0.54, 0.68, 1.0)),  # crisp metallic dark-band bounce!
            (0.46, (0.96, 0.98, 1.02, 1.0)),
            (0.76, (1.16, 1.15, 1.12, 1.0)),
            (0.92, (1.28, 1.26, 1.20, 1.0)),
        ]
    else:
        # Crisp 2.5-tone anime illustration shading (plugsuit / cloth)
        stops = [
            (0.00, (*deep_shadow_tint, 1.0)),
            (0.18, (*shadow_tint, 1.0)),
            (0.27, (0.86, 0.85, 0.90, 1.0)),
            (0.56, (1.02, 1.01, 1.00, 1.0)),
            (0.88, (1.10, 1.08, 1.04, 1.0)),
        ]
    ramp = _ramp(nt, 220, 320, stops, "EASE")
    L.new(bw.outputs["Val"], ramp.inputs["Fac"])

    shaded = _n(nt, "ShaderNodeMixRGB", 520, 320, blend_type="MULTIPLY")
    shaded.inputs["Fac"].default_value = 1.0
    L.new(alb_sock, shaded.inputs["Color1"])
    L.new(ramp.outputs["Color"], shaded.inputs["Color2"])
    cur_col = shaded.outputs["Color"]

    # 3. Stylized Painted Specular Highlight (crisp anime lacquer / metallic shine!)
    if spec_strength > 0.01:
        gl = _n(nt, "ShaderNodeBsdfGlossy", -400, 20)
        gl.inputs["Roughness"].default_value = spec_roughness
        if norm_sock:
            L.new(norm_sock, gl.inputs["Normal"])
        s2r_g = _n(nt, "ShaderNodeShaderToRGB", -180, 20)
        bw_g = _n(nt, "ShaderNodeRGBToBW", 20, 20)
        L.new(gl.outputs["BSDF"], s2r_g.inputs["Shader"])
        L.new(s2r_g.outputs["Color"], bw_g.inputs["Color"])
        # Dual crisp specular: soft secondary glow + razor white-tinted anime highlight
        sr = _ramp(nt, 220, 20, [
            (0.00, (0, 0, 0, 1)),
            (max(0.05, spec_cut - 0.14), (0, 0, 0, 1)),
            (spec_cut, (0.28, 0.28, 0.28, 1)),
            (min(0.99, spec_cut + 0.08), (1.0, 1.0, 1.0, 1)),
            (2.00, (1.0, 1.0, 1.0, 1)),
        ], "LINEAR")
        L.new(bw_g.outputs["Val"], sr.inputs["Fac"])

        # Tint specular slightly with albedo (for metallic/crimson lacquer) + bright crisp white core
        stint = _n(nt, "ShaderNodeMixRGB", 460, 80, blend_type="MIX")
        stint.inputs["Fac"].default_value = 0.65 if not metallic_band else 0.45
        L.new(alb_sock, stint.inputs["Color1"])
        stint.inputs["Color2"].default_value = (1.0, 0.98, 0.94, 1.0)

        sp_col = _n(nt, "ShaderNodeMixRGB", 660, 20, blend_type="MULTIPLY")
        sp_col.inputs["Fac"].default_value = 1.0
        L.new(sr.outputs["Color"], sp_col.inputs["Color1"])
        L.new(stint.outputs["Color"], sp_col.inputs["Color2"])

        if spec_path:
            t_sp = _n(nt, "ShaderNodeTexImage", -400, -140)
            t_sp.image = _load_img(spec_path, "Non-Color")
            sp_mask = _n(nt, "ShaderNodeMath", 460, -100, operation="MULTIPLY")
            sp_mask.inputs[1].default_value = spec_strength
            L.new(t_sp.outputs["Color"], sp_mask.inputs[0])
            sp_fac = sp_mask.outputs["Value"]
        else:
            v_sp = _n(nt, "ShaderNodeValue", 460, -100)
            v_sp.outputs[0].default_value = spec_strength
            sp_fac = v_sp.outputs[0]

        add_sp = _n(nt, "ShaderNodeMixRGB", 860, 240, blend_type="ADD")
        L.new(sp_fac, add_sp.inputs["Fac"])
        L.new(cur_col, add_sp.inputs["Color1"])
        L.new(sp_col.outputs["Color"], add_sp.inputs["Color2"])
        cur_col = add_sp.outputs["Color"]

    # 4. Crisp Grazing Rim Highlight (silhouette separation in fighting game backgrounds!)
    if rim_strength > 0.01:
        lw = _n(nt, "ShaderNodeLayerWeight", 220, -240)
        lw.inputs["Blend"].default_value = 0.42
        rr = _ramp(nt, 440, -240, [
            (0.00, (0, 0, 0, 1)),
            (0.62, (0, 0, 0, 1)),
            (0.76, (*rim_color, 1.0)),
            (1.00, (min(1.0, rim_color[0] * 1.35), min(1.0, rim_color[1] * 1.35), min(1.0, rim_color[2] * 1.35), 1.0)),
        ], "LINEAR")
        L.new(lw.outputs["Facing"], rr.inputs["Fac"])
        add_r = _n(nt, "ShaderNodeMixRGB", 1060, 240, blend_type="ADD")
        add_r.inputs["Fac"].default_value = rim_strength
        L.new(cur_col, add_r.inputs["Color1"])
        L.new(rr.outputs["Color"], add_r.inputs["Color2"])
        cur_col = add_r.outputs["Color"]

    # 5. Optional Emissive accent (e.g. Asuka's emerald chest yoke glow!)
    if emissive_path:
        t_em = _n(nt, "ShaderNodeTexImage", 660, -340)
        t_em.image = _load_img(emissive_path, "sRGB")
        add_em = _n(nt, "ShaderNodeMixRGB", 1220, 200, blend_type="ADD")
        add_em.inputs["Fac"].default_value = 0.85
        L.new(cur_col, add_em.inputs["Color1"])
        L.new(t_em.outputs["Color"], add_em.inputs["Color2"])
        cur_col = add_em.outputs["Color"]

    em = _n(nt, "ShaderNodeEmission", 1400, 200)
    L.new(cur_col, em.inputs["Color"])
    out = _n(nt, "ShaderNodeOutputMaterial", 1600, 200)
    L.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat


def make_anime_hair_shader(name, root_col, mid_col, tip_col, halo_col, shadow_tint=(0.45, 0.24, 0.34)):
    """
    Japanese/Korean anime hair shader with root-to-tip UV gradient, strand sheen ridges,
    and stylized anime angel-ring specular halo band!
    """
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    L = nt.links

    tc = _n(nt, "ShaderNodeTexCoord", -1100, 200)
    sep = _n(nt, "ShaderNodeSeparateXYZ", -900, 200)
    L.new(tc.outputs["UV"], sep.inputs["Vector"])

    # Root-to-tip color gradient along UV.y
    grad = _ramp(nt, -660, 280, [
        (0.00, (*root_col, 1.0)),
        (0.28, (*mid_col, 1.0)),
        (0.75, (*mid_col, 1.0)),
        (1.00, (*tip_col, 1.0)),
    ], "EASE")
    L.new(sep.outputs["Y"], grad.inputs["Fac"])

    # Fine vertical hair-strand variation along UV.x
    wv = _n(nt, "ShaderNodeTexWave", -900, -40)
    wv.wave_type = "BANDS"
    wv.bands_direction = "X"
    wv.inputs["Scale"].default_value = 9.0
    wv.inputs["Distortion"].default_value = 1.6
    L.new(tc.outputs["UV"], wv.inputs["Vector"])
    wmap = _n(nt, "ShaderNodeMapRange", -680, -40)
    wmap.inputs["To Min"].default_value = 0.88
    wmap.inputs["To Max"].default_value = 1.08
    L.new(wv.outputs["Fac"], wmap.inputs["Value"])

    base_mix = _n(nt, "ShaderNodeMixRGB", -400, 220, blend_type="MULTIPLY")
    base_mix.inputs["Fac"].default_value = 1.0
    L.new(grad.outputs["Color"], base_mix.inputs["Color1"])
    L.new(wmap.outputs["Result"], base_mix.inputs["Color2"])

    # Cel diffuse shade
    diff = _n(nt, "ShaderNodeBsdfDiffuse", -400, 440)
    s2r = _n(nt, "ShaderNodeShaderToRGB", -180, 440)
    bw = _n(nt, "ShaderNodeRGBToBW", 20, 440)
    L.new(diff.outputs["BSDF"], s2r.inputs["Shader"])
    L.new(s2r.outputs["Color"], bw.inputs["Color"])
    dramp = _ramp(nt, 220, 440, [
        (0.00, (shadow_tint[0] * 0.72, shadow_tint[1] * 0.72, shadow_tint[2] * 0.80, 1.0)),
        (0.22, (*shadow_tint, 1.0)),
        (0.38, (0.94, 0.92, 0.95, 1.0)),
        (0.75, (1.06, 1.04, 1.00, 1.0)),
    ], "EASE")
    L.new(bw.outputs["Val"], dramp.inputs["Fac"])

    shaded = _n(nt, "ShaderNodeMixRGB", 520, 280, blend_type="MULTIPLY")
    shaded.inputs["Fac"].default_value = 1.0
    L.new(base_mix.outputs["Color"], shaded.inputs["Color1"])
    L.new(dramp.outputs["Color"], shaded.inputs["Color2"])

    # Stylized anime Angel-Ring horizontal highlight band (UV.y around 0.20..0.34 modulated by lighting!)
    halo = _ramp(nt, -400, -180, [
        (0.00, (0, 0, 0, 1)),
        (0.15, (0, 0, 0, 1)),
        (0.22, (*halo_col, 1.0)),
        (0.29, (*halo_col, 1.0)),
        (0.36, (0, 0, 0, 1)),
        (1.00, (0, 0, 0, 1)),
    ], "EASE")
    L.new(sep.outputs["Y"], halo.inputs["Fac"])

    # Modulate halo by diffuse light so shadows don't glow unnaturally
    h_lit = _n(nt, "ShaderNodeMixRGB", 240, -140, blend_type="MULTIPLY")
    h_lit.inputs["Fac"].default_value = 1.0
    L.new(halo.outputs["Color"], h_lit.inputs["Color1"])
    L.new(bw.outputs["Val"], h_lit.inputs["Color2"])

    add_h = _n(nt, "ShaderNodeMixRGB", 780, 260, blend_type="ADD")
    add_h.inputs["Fac"].default_value = 0.72
    L.new(shaded.outputs["Color"], add_h.inputs["Color1"])
    L.new(h_lit.outputs["Color"], add_h.inputs["Color2"])

    # Soft warm hair rim
    lw = _n(nt, "ShaderNodeLayerWeight", 240, -340)
    lw.inputs["Blend"].default_value = 0.40
    rr = _ramp(nt, 460, -340, [
        (0.0, (0, 0, 0, 1)), (0.68, (0, 0, 0, 1)), (0.85, (halo_col[0] * 0.45, halo_col[1] * 0.45, halo_col[2] * 0.45, 1.0)),
    ])
    L.new(lw.outputs["Facing"], rr.inputs["Fac"])
    add_r = _n(nt, "ShaderNodeMixRGB", 980, 260, blend_type="ADD")
    add_r.inputs["Fac"].default_value = 0.55
    L.new(add_h.outputs["Color"], add_r.inputs["Color1"])
    L.new(rr.outputs["Color"], add_r.inputs["Color2"])

    em = _n(nt, "ShaderNodeEmission", 1180, 260)
    L.new(add_r.outputs["Color"], em.inputs["Color"])
    out = _n(nt, "ShaderNodeOutputMaterial", 1380, 260)
    L.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat


def make_outline_material(name, color=(0.06, 0.02, 0.04, 1.0)):
    """Ultra-thin artistic dark chromatic inverted-hull outline material."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    mat.use_backface_culling = True
    nt = mat.node_tree
    nt.nodes.clear()
    em = _n(nt, "ShaderNodeEmission", 0, 0)
    em.inputs["Color"].default_value = color
    out = _n(nt, "ShaderNodeOutputMaterial", 220, 0)
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat


def attach_thin_outline(obj, outline_mat, thickness=0.0022):
    """Adds a sleek, barely-visible artistic dark chromatic outline via inverted Solidify."""
    obj.data.materials.append(outline_mat)
    mat_idx = len(obj.data.materials) - 1
    sol = obj.modifiers.new("AnimeOutline", "SOLIDIFY")
    sol.thickness = thickness
    sol.offset = 1.0
    sol.use_flip_normals = True
    sol.material_offset = mat_idx
    sol.use_rim = False
    return sol
