"""
KeY pipeline v4 - AAA Cel-Painterly PBR-to-RGB Shader System & Uniform Fighting-Game Studio Lighting.

Features:
  - Hybrid PBR+Toon EEVEE Shader-to-RGB reading 2K Albedo, Normal, Displacement (Bump), Specular & Emissive
  - Dedicated Anime Face/Skin shader with warm rose-peach subsurface terminator & lip/nose specular mask
  - Dedicated 3D Eyeball Cornea shader (luminous jewel iris clarity at both close-up & small sprite scale!)
  - Dedicated Strand-Textured Anime Hair shader with fiery/golden crown sheen & grazing backlight
  - WoW-style multi-band metallic reflection ramp for Charlotte's steel & Hanzo's weathered bronze-gold
  - Ultra-thin dynamic-weight dark chromatic inverted-hull outlines (shading leads, never thick black!)
  - Uniform 4-point animation-proof studio lighting (Key, Cool Fill, Rim, Soft Floor Bounce)
"""
import math
import bpy
from mathutils import Vector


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


def _build_normal_bump(nt, L, normal_path=None, disp_path=None, normal_strength=0.65, bump_strength=0.18):
    norm_sock = None
    if normal_path:
        t_nrm = _n(nt, "ShaderNodeTexImage", -1050, -340)
        t_nrm.image = _load_img(normal_path, "Non-Color")
        nrm_m = _n(nt, "ShaderNodeNormalMap", -760, -340)
        nrm_m.inputs["Strength"].default_value = normal_strength
        L.new(t_nrm.outputs["Color"], nrm_m.inputs["Color"])
        norm_sock = nrm_m.outputs["Normal"]
    if disp_path and bump_strength > 0.005:
        t_dsp = _n(nt, "ShaderNodeTexImage", -1050, -580)
        t_dsp.image = _load_img(disp_path, "Non-Color")
        bmp = _n(nt, "ShaderNodeBump", -560, -440)
        bmp.inputs["Strength"].default_value = bump_strength
        bmp.inputs["Distance"].default_value = 0.006
        L.new(t_dsp.outputs["Color"], bmp.inputs["Height"])
        if norm_sock is not None:
            L.new(norm_sock, bmp.inputs["Normal"])
        norm_sock = bmp.outputs["Normal"]
    return norm_sock


def make_anime_pbr_toon_v4(
    name,
    albedo_path=None,
    base_color=(0.8, 0.2, 0.2, 1.0),
    spec_path=None,
    normal_path=None,
    disp_path=None,
    emissive_path=None,
    shadow_tint=(0.46, 0.34, 0.56),
    deep_shadow_tint=(0.28, 0.18, 0.38),
    spec_strength=0.62,
    spec_roughness=0.18,
    spec_cut=0.74,
    rim_color=(0.30, 0.40, 0.62),
    rim_strength=0.30,
    metallic_band=False,
    is_skin=False,
    normal_strength=0.65,
    bump_strength=0.16,
):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    L = nt.links

    if albedo_path:
        t_alb = _n(nt, "ShaderNodeTexImage", -1000, 320)
        t_alb.image = _load_img(albedo_path, "sRGB")
        alb_sock = t_alb.outputs["Color"]
    else:
        c_alb = _n(nt, "ShaderNodeRGB", -1000, 320)
        c_alb.outputs["Color"].default_value = base_color
        alb_sock = c_alb.outputs["Color"]

    norm_sock = _build_normal_bump(nt, L, normal_path, disp_path, normal_strength, bump_strength)

    # Diffuse cel-painterly lighting response via Shader-to-RGB
    diff = _n(nt, "ShaderNodeBsdfDiffuse", -400, 320)
    diff.inputs["Color"].default_value = (1, 1, 1, 1)
    if norm_sock:
        L.new(norm_sock, diff.inputs["Normal"])
    s2r = _n(nt, "ShaderNodeShaderToRGB", -180, 320)
    bw = _n(nt, "ShaderNodeRGBToBW", 20, 320)
    L.new(diff.outputs["BSDF"], s2r.inputs["Shader"])
    L.new(s2r.outputs["Color"], bw.inputs["Color"])

    if is_skin:
        # Luminous soft anime skin ramp with warm rose-peach subsurface scatter along terminator!
        stops = [
            (0.00, (*deep_shadow_tint, 1.0)),
            (0.18, (*shadow_tint, 1.0)),
            (0.32, (0.95, 0.85, 0.84, 1.0)),  # warm rose subsurface transition!
            (0.55, (1.00, 0.99, 0.98, 1.0)),
            (0.92, (1.03, 1.01, 0.99, 1.0)),
        ]
    elif metallic_band:
        # Multi-band WoW/anime forged steel & bronze-gold reflection ramp!
        stops = [
            (0.00, (*deep_shadow_tint, 1.0)),
            (0.15, (*shadow_tint, 1.0)),
            (0.26, (0.64, 0.68, 0.80, 1.0)),
            (0.36, (0.46, 0.52, 0.66, 1.0)),  # crisp anisotropic dark bounce!
            (0.50, (0.96, 0.97, 1.02, 1.0)),
            (0.76, (1.14, 1.13, 1.10, 1.0)),
            (0.94, (1.24, 1.22, 1.18, 1.0)),
        ]
    else:
        # Rich painterly 2.5-tone anime shading (plugsuit / tailored cloth)
        stops = [
            (0.00, (*deep_shadow_tint, 1.0)),
            (0.18, (*shadow_tint, 1.0)),
            (0.30, (0.86, 0.84, 0.89, 1.0)),
            (0.58, (1.02, 1.01, 1.00, 1.0)),
            (0.90, (1.09, 1.07, 1.03, 1.0)),
        ]
    ramp = _ramp(nt, 220, 320, stops, "EASE")
    L.new(bw.outputs["Val"], ramp.inputs["Fac"])

    shaded = _n(nt, "ShaderNodeMixRGB", 520, 320, blend_type="MULTIPLY")
    shaded.inputs["Fac"].default_value = 1.0
    L.new(alb_sock, shaded.inputs["Color1"])
    L.new(ramp.outputs["Color"], shaded.inputs["Color2"])
    cur_col = shaded.outputs["Color"]

    # Crisp stylized specular highlight (plugsuit lacquer, forged steel, glossy anime lips!)
    if spec_strength > 0.01:
        gl = _n(nt, "ShaderNodeBsdfGlossy", -400, 20)
        gl.inputs["Roughness"].default_value = spec_roughness
        if norm_sock:
            L.new(norm_sock, gl.inputs["Normal"])
        s2r_g = _n(nt, "ShaderNodeShaderToRGB", -180, 20)
        bw_g = _n(nt, "ShaderNodeRGBToBW", 20, 20)
        L.new(gl.outputs["BSDF"], s2r_g.inputs["Shader"])
        L.new(s2r_g.outputs["Color"], bw_g.inputs["Color"])

        sr = _ramp(nt, 220, 20, [
            (0.00, (0, 0, 0, 1)),
            (max(0.05, spec_cut - 0.16), (0, 0, 0, 1)),
            (spec_cut, (0.30, 0.30, 0.30, 1)),
            (min(0.99, spec_cut + 0.09), (1.0, 1.0, 1.0, 1)),
            (2.00, (1.0, 1.0, 1.0, 1)),
        ], "LINEAR")
        L.new(bw_g.outputs["Val"], sr.inputs["Fac"])

        stint = _n(nt, "ShaderNodeMixRGB", 460, 80, blend_type="MIX")
        stint.inputs["Fac"].default_value = 0.72 if not metallic_band else 0.48
        L.new(alb_sock, stint.inputs["Color1"])
        stint.inputs["Color2"].default_value = (1.0, 0.98, 0.94, 1.0)

        sp_col = _n(nt, "ShaderNodeMixRGB", 660, 20, blend_type="MULTIPLY")
        sp_col.inputs["Fac"].default_value = 1.0
        L.new(sr.outputs["Color"], sp_col.inputs["Color1"])
        L.new(stint.outputs["Color"], sp_col.inputs["Color2"])

        if spec_path:
            t_sp = _n(nt, "ShaderNodeTexImage", -400, -160)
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

    # Grazing Rim Highlight for fighting-game silhouette readability
    if rim_strength > 0.01:
        lw = _n(nt, "ShaderNodeLayerWeight", 220, -240)
        lw.inputs["Blend"].default_value = 0.40
        rr = _ramp(nt, 440, -240, [
            (0.00, (0, 0, 0, 1)),
            (0.64, (0, 0, 0, 1)),
            (0.78, (*rim_color, 1.0)),
            (1.00, (min(1.0, rim_color[0] * 1.3), min(1.0, rim_color[1] * 1.3), min(1.0, rim_color[2] * 1.3), 1.0)),
        ], "LINEAR")
        L.new(lw.outputs["Facing"], rr.inputs["Fac"])
        add_r = _n(nt, "ShaderNodeMixRGB", 1060, 240, blend_type="ADD")
        add_r.inputs["Fac"].default_value = rim_strength
        L.new(cur_col, add_r.inputs["Color1"])
        L.new(rr.outputs["Color"], add_r.inputs["Color2"])
        cur_col = add_r.outputs["Color"]

    if emissive_path:
        t_em = _n(nt, "ShaderNodeTexImage", 620, -340)
        t_em.image = _load_img(emissive_path, "sRGB")
        add_e = _n(nt, "ShaderNodeMixRGB", 1220, 240, blend_type="ADD")
        add_e.inputs["Fac"].default_value = 1.0
        L.new(cur_col, add_e.inputs["Color1"])
        L.new(t_em.outputs["Color"], add_e.inputs["Color2"])
        cur_col = add_e.outputs["Color"]

    em = _n(nt, "ShaderNodeEmission", 1400, 240)
    em.inputs["Strength"].default_value = 1.0
    out = _n(nt, "ShaderNodeOutputMaterial", 1600, 240)
    L.new(cur_col, em.inputs["Color"])
    L.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat


def make_anime_eye_shader_v4(name, eye_tex_path):
    """
    Luminous 3D Anime Eyeball Cornea Shader:
      - Keeps sapphire/emerald/amber jewel iris vivid & readable in EVERY lighting angle & scale
      - Subtle directional shade modulation (15%) + glossy corneal specular glint!
    """
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    L = nt.links

    t_eye = _n(nt, "ShaderNodeTexImage", -700, 240)
    t_eye.image = _load_img(eye_tex_path, "sRGB")

    # Gentle shading modulation so eyes have 3D curvature without ever turning murky!
    diff = _n(nt, "ShaderNodeBsdfDiffuse", -450, 0)
    diff.inputs["Color"].default_value = (1, 1, 1, 1)
    s2r = _n(nt, "ShaderNodeShaderToRGB", -250, 0)
    bw = _n(nt, "ShaderNodeRGBToBW", -80, 0)
    L.new(diff.outputs["BSDF"], s2r.inputs["Shader"])
    L.new(s2r.outputs["Color"], bw.inputs["Color"])

    ramp = _ramp(nt, 120, 0, [
        (0.00, (0.86, 0.87, 0.94, 1.0)),
        (0.35, (0.97, 0.98, 1.00, 1.0)),
        (0.85, (1.03, 1.03, 1.04, 1.0)),
    ], "EASE")
    L.new(bw.outputs["Val"], ramp.inputs["Fac"])

    shaded = _n(nt, "ShaderNodeMixRGB", 380, 200, blend_type="MULTIPLY")
    shaded.inputs["Fac"].default_value = 1.0
    L.new(t_eye.outputs["Color"], shaded.inputs["Color1"])
    L.new(ramp.outputs["Color"], shaded.inputs["Color2"])

    # Live cornea specular sheen
    gl = _n(nt, "ShaderNodeBsdfGlossy", -450, -240)
    gl.inputs["Roughness"].default_value = 0.08
    s2r_g = _n(nt, "ShaderNodeShaderToRGB", -250, -240)
    bw_g = _n(nt, "ShaderNodeRGBToBW", -80, -240)
    L.new(gl.outputs["BSDF"], s2r_g.inputs["Shader"])
    L.new(s2r_g.outputs["Color"], bw_g.inputs["Color"])
    sr = _ramp(nt, 120, -240, [
        (0.00, (0, 0, 0, 1)),
        (0.76, (0, 0, 0, 1)),
        (0.88, (0.45, 0.48, 0.55, 1.0)),
        (1.00, (0.65, 0.68, 0.75, 1.0)),
    ], "LINEAR")
    L.new(bw_g.outputs["Val"], sr.inputs["Fac"])

    add_sp = _n(nt, "ShaderNodeMixRGB", 580, 200, blend_type="ADD")
    add_sp.inputs["Fac"].default_value = 0.38
    L.new(shaded.outputs["Color"], add_sp.inputs["Color1"])
    L.new(sr.outputs["Color"], add_sp.inputs["Color2"])

    em = _n(nt, "ShaderNodeEmission", 780, 200)
    em.inputs["Strength"].default_value = 1.0
    out = _n(nt, "ShaderNodeOutputMaterial", 980, 200)
    L.new(add_sp.outputs["Color"], em.inputs["Color"])
    L.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat


def make_anime_hair_shader_v4(name, hair_albedo_path, hair_normal_path, shadow_tint=(0.56, 0.28, 0.24), rim_color=(0.85, 0.52, 0.20)):
    """Rich illustrated strand-textured anime hair shader matching ref/asuka-face.jpg & ref/char2.png!"""
    return make_anime_pbr_toon_v4(
        name,
        albedo_path=hair_albedo_path,
        normal_path=hair_normal_path,
        shadow_tint=shadow_tint,
        deep_shadow_tint=(shadow_tint[0] * 0.62, shadow_tint[1] * 0.56, shadow_tint[2] * 0.68),
        spec_strength=0.14,
        spec_roughness=0.38,
        spec_cut=0.78,
        rim_color=rim_color,
        rim_strength=0.28,
        normal_strength=0.35,
        bump_strength=0.0,
    )


def make_outline_material(name, color=(0.07, 0.04, 0.09, 1.0)):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    mat.use_backface_culling = True
    nt = mat.node_tree
    nt.nodes.clear()
    em = _n(nt, "ShaderNodeEmission", 0, 0)
    em.inputs["Color"].default_value = color
    em.inputs["Strength"].default_value = 1.0
    out = _n(nt, "ShaderNodeOutputMaterial", 220, 0)
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat


def attach_thin_outline(obj, outline_mat, thickness=0.0014, mask_vg_name=None):
    """Subtle chromatic inverted-hull outline (0.0010–0.0016m) with optional facial recess masking."""
    if outline_mat.name not in [m.name for m in obj.data.materials if m]:
        obj.data.materials.append(outline_mat)
    mat_idx = [m.name for m in obj.data.materials].index(outline_mat.name)
    sol = obj.modifiers.new("AnimeOutline", "SOLIDIFY")
    sol.thickness = thickness
    sol.offset = 1.0
    sol.use_flip_normals = True
    sol.material_offset = mat_idx
    sol.use_even_offset = True
    sol.use_quality_normals = True
    if mask_vg_name:
        sol.vertex_group = mask_vg_name
        sol.thickness_vertex_group = 0.0
    return sol


# ---------------------------------------------------------------------------
# Uniform Animation-Proof Fighting-Game Studio Lighting Rig
# ---------------------------------------------------------------------------
def setup_uniform_studio_scene(scene, w, h, samples=12, bg_color=(0.14, 0.15, 0.21, 1.0)):
    """
    Configures EEVEE & a uniform 4-point fighting-game lighting setup ensuring optimal,
    readable anime shading on EVERY frame of animation (standing, crouching, airborne, rolling).
    """
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = w
    scene.render.resolution_y = h
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = (bg_color is None)
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.eevee.taa_render_samples = samples
    scene.eevee.use_gtao = True
    scene.eevee.gtao_distance = 0.14
    scene.eevee.gtao_factor = 0.55
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"

    wld = bpy.data.worlds.get("KeYStudioWorld") or bpy.data.worlds.new("KeYStudioWorld")
    wld.use_nodes = True
    bg = wld.node_tree.nodes["Background"]
    if bg_color is None:
        bg.inputs["Color"].default_value = (0.30, 0.32, 0.40, 1.0)
        bg.inputs["Strength"].default_value = 0.45
    else:
        bg.inputs["Color"].default_value = bg_color
        bg.inputs["Strength"].default_value = 0.85
    scene.world = wld

    for o in [o for o in bpy.data.objects if o.type == "LIGHT"]:
        bpy.data.objects.remove(o)

    def add_sun(nm, src, en, col, shadow=False):
        ld = bpy.data.lights.new(nm, "SUN")
        ld.energy = en
        ld.color = col
        ld.angle = math.radians(4.5)
        ld.use_shadow = shadow
        ob = bpy.data.objects.new(nm, ld)
        scene.collection.objects.link(ob)
        ob.rotation_euler = (-Vector(src).normalized()).to_track_quat("-Z", "Y").to_euler()

    # Balanced 4-point uniform fighting-game lighting:
    # 1. Warm Key (upper-front-left): crisp sculptural volume & facial readability
    add_sun("Key",    (-0.52, -0.84,  0.78), 2.35, (1.00, 0.97, 0.93), shadow=True)
    # 2. Cool Fill (front-right): soft luminous shadow fill, prevents crushed darks
    add_sun("Fill",   ( 0.80, -0.62,  0.25), 0.95, (0.80, 0.87, 1.00), shadow=False)
    # 3. Crisp Back-Rim (upper-back): separates dark silhouettes cleanly on stages
    add_sun("Rim",    ( 0.24,  0.94,  0.56), 1.85, (0.88, 0.94, 1.00), shadow=False)
    # 4. Soft Floor Bounce (lower-front): keeps crouching/flipping faces well-shaded!
    add_sun("Bounce", (-0.10, -0.65, -0.75), 0.42, (0.94, 0.86, 0.84), shadow=False)
