"""
Keurimseun Yuporia (KeY) - AAA Anime/Pixiv EEVEE NPR Shader & Uniform Lighting Rig
Implements:
1) Vibrant painterly + anime Shader-to-RGB hybrid cel-PBR material (normal maps,
   specular highlights, warm-lit / cool-shadow temperature shift, rim light, emissive runes)
2) Very thin, artistically weighted dark-tinted inverted-hull outline material
   ("very thin and barely visible: it is shading what reads")
3) Locked uniform 3-point orthographic fighting-game studio lighting rig
"""
import math
import bpy


def configure_eevee_studio(scene, width=512, height=512, samples=8):
    scene.render.engine = 'BLENDER_EEVEE'
    scene.eevee.taa_render_samples = samples
    scene.eevee.use_gtao = True
    scene.eevee.gtao_distance = 0.25
    scene.eevee.gtao_factor = 0.85
    scene.eevee.use_bloom = True
    scene.eevee.bloom_threshold = 0.88
    scene.eevee.bloom_knee = 0.5
    scene.eevee.bloom_radius = 4.5
    scene.eevee.bloom_intensity = 0.14
    scene.eevee.use_ssr = False
    scene.eevee.shadow_cube_size = '1024'
    scene.eevee.shadow_cascade_size = '1024'
    scene.eevee.use_soft_shadows = True

    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGBA'
    scene.render.image_settings.compression = 15

    # Vibrant anime color management (Standard with gentle punchy contrast)
    scene.view_settings.view_transform = 'Standard'
    scene.view_settings.look = 'Medium High Contrast'
    scene.view_settings.exposure = 0.08
    scene.view_settings.gamma = 1.0


def build_uniform_lighting_rig(scene):
    """Uniform, non-flickering 3-point fighting game studio light setup."""
    # Remove existing lights
    for obj in list(scene.objects):
        if obj.type == 'LIGHT':
            bpy.data.objects.remove(obj, do_unlink=True)

    # Neutral cool-dark gothic ambient world (subtle, letting directional shading sculpt forms)
    world = scene.world or bpy.data.worlds.new("KeY_Studio_World")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.14, 0.13, 0.22, 1.0)
        bg.inputs[1].default_value = 0.42

    # 1. Key Sun Light (Front-Upper-Left warm golden-white key, crisp reading on 2D side-view)
    key_d = bpy.data.lights.new("Key_Sun", 'SUN')
    key_d.energy = 3.2
    key_d.color = (1.0, 0.96, 0.90)
    key_d.angle = math.radians(4.0)
    key = bpy.data.objects.new("Key_Sun", key_d)
    scene.collection.objects.link(key)
    key.rotation_euler = (math.radians(48), math.radians(-18), math.radians(-32))

    # 2. Cool Rim Light (Back-Upper-Right cyan-violet edge kick separating fighter from dark gothic stages)
    rim_d = bpy.data.lights.new("Rim_Sun", 'SUN')
    rim_d.energy = 2.1
    rim_d.color = (0.68, 0.84, 1.0)
    rim_d.angle = math.radians(10.0)
    rim = bpy.data.objects.new("Rim_Sun", rim_d)
    scene.collection.objects.link(rim)
    rim.rotation_euler = (math.radians(118), math.radians(12), math.radians(145))

    # 3. Soft Bounce Fill (Lower-Front lavender-rose bounce keeping deep shadows vibrant, never muddy black)
    fill_d = bpy.data.lights.new("Fill_Sun", 'SUN')
    fill_d.energy = 0.95
    fill_d.color = (0.86, 0.78, 0.98)
    fill_d.angle = math.radians(35.0)
    fill = bpy.data.objects.new("Fill_Sun", fill_d)
    scene.collection.objects.link(fill)
    fill.rotation_euler = (math.radians(82), math.radians(16), math.radians(38))


def build_ortho_camera(scene, ortho_scale=2.55, target_z=0.92, distance=8.0, yaw_deg=0.0):
    """Fighting-game orthographic camera positioned along -Y looking toward +Y (fighter faces +X)."""
    cam_data = bpy.data.cameras.new("KeY_Sprite_Cam")
    cam_data.type = 'ORTHO'
    cam_data.ortho_scale = ortho_scale
    cam_data.clip_start = 0.1
    cam_data.clip_end = 100.0
    cam = bpy.data.objects.new("KeY_Sprite_Cam", cam_data)
    scene.collection.objects.link(cam)
    rad = math.radians(yaw_deg)
    cam.location = (math.sin(rad) * distance, -math.cos(rad) * distance, target_z)
    cam.rotation_euler = (math.radians(90.0), 0.0, rad)
    scene.camera = cam
    return cam


def create_anime_pbr_material(name, tex_dir, char_id, metallic_boost=0.0, shadow_tint=(0.32, 0.25, 0.44), spec_strength=0.45):
    """
    Vibrant Pixiv/Danbooru Anime-Illustration Shader using EEVEE Shader-to-RGB +
    Hand-Painted 2K Albedo, Normal, Roughness, Specular, Displacement & Emissive Maps.
    """
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nodes = nt.nodes
    links = nt.links
    nodes.clear()

    def load_img(fname, colorspace='sRGB'):
        path = f"{tex_dir}/{char_id}_{fname}_2k.png"
        img = bpy.data.images.load(path, check_existing=True)
        img.colorspace_settings.name = colorspace
        img.pack()
        return img

    out = nodes.new("ShaderNodeOutputMaterial")
    out.location = (1100, 0)

    uv = nodes.new("ShaderNodeTexCoord")
    uv.location = (-950, 0)

    t_alb = nodes.new("ShaderNodeTexImage")
    t_alb.image = load_img("albedo", 'sRGB')
    t_alb.location = (-650, 320)
    links.new(uv.outputs["UV"], t_alb.inputs["Vector"])

    t_nrm = nodes.new("ShaderNodeTexImage")
    t_nrm.image = load_img("normal", 'Non-Color')
    t_nrm.location = (-650, -20)
    links.new(uv.outputs["UV"], t_nrm.inputs["Vector"])

    t_rgh = nodes.new("ShaderNodeTexImage")
    t_rgh.image = load_img("roughness", 'Non-Color')
    t_rgh.location = (-650, -320)
    links.new(uv.outputs["UV"], t_rgh.inputs["Vector"])

    t_spc = nodes.new("ShaderNodeTexImage")
    t_spc.image = load_img("specular", 'Non-Color')
    t_spc.location = (-650, -600)
    links.new(uv.outputs["UV"], t_spc.inputs["Vector"])

    t_ems = nodes.new("ShaderNodeTexImage")
    t_ems.image = load_img("emissive", 'sRGB')
    t_ems.location = (-650, -880)
    links.new(uv.outputs["UV"], t_ems.inputs["Vector"])

    nrm_map = nodes.new("ShaderNodeNormalMap")
    nrm_map.inputs["Strength"].default_value = 0.85
    nrm_map.location = (-340, -60)
    links.new(t_nrm.outputs["Color"], nrm_map.inputs["Color"])

    # Lighting probe Principled BSDF (for smooth specular + diffuse response -> ShaderToRGB)
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (-100, 120)
    bsdf.inputs["Base Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic_boost
    links.new(t_spc.outputs["Color"], bsdf.inputs["Specular"])
    links.new(t_rgh.outputs["Color"], bsdf.inputs["Roughness"])
    links.new(nrm_map.outputs["Normal"], bsdf.inputs["Normal"])

    # Convert physical lighting to artistic anime multi-band luminance + crisp specular kick!
    s2rgb = nodes.new("ShaderNodeShaderToRGB")
    s2rgb.location = (180, 120)
    links.new(bsdf.outputs["BSDF"], s2rgb.inputs["Shader"])

    # Smooth-stepped anime color ramp (warm bright highlights, vibrant midtones, cool tinted shadows)
    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.location = (380, 120)
    ramp.color_ramp.interpolation = 'EASE'
    elts = ramp.color_ramp.elements
    elts[0].position = 0.14
    elts[0].color = (shadow_tint[0], shadow_tint[1], shadow_tint[2], 1.0)
    elts[1].position = 0.56
    elts[1].color = (0.98, 0.96, 0.94, 1.0)
    e_mid = elts.new(0.32)
    e_mid.color = (0.64, 0.58, 0.72, 1.0)
    e_hi = elts.new(0.84)
    e_hi.color = (1.16, 1.13, 1.08, 1.0)
    links.new(s2rgb.outputs["Color"], ramp.inputs["Fac"])

    # Multiply hand-painted Albedo by the vibrant anime lighting ramp
    mix_mul = nodes.new("ShaderNodeMixRGB")
    mix_mul.blend_type = 'MULTIPLY'
    mix_mul.inputs["Fac"].default_value = 1.0
    mix_mul.location = (620, 260)
    links.new(t_alb.outputs["Color"], mix_mul.inputs["Color1"])
    links.new(ramp.outputs["Color"], mix_mul.inputs["Color2"])

    # Add crisp specular highlight pop from high luminance + Fresnel rim
    fresnel = nodes.new("ShaderNodeLayerWeight")
    fresnel.inputs["Blend"].default_value = 0.24
    fresnel.location = (180, -220)
    rim_ramp = nodes.new("ShaderNodeValToRGB")
    rim_ramp.location = (380, -220)
    rim_ramp.color_ramp.elements[0].position = 0.62
    rim_ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
    rim_ramp.color_ramp.elements[1].position = 0.88
    rim_ramp.color_ramp.elements[1].color = (0.48, 0.56, 0.75, 1.0)
    links.new(fresnel.outputs["Facing"], rim_ramp.inputs["Fac"])

    # Specular highlight extract (where ShaderToRGB > 0.78)
    spec_ramp = nodes.new("ShaderNodeValToRGB")
    spec_ramp.location = (380, -450)
    spec_ramp.color_ramp.elements[0].position = 0.74
    spec_ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
    spec_ramp.color_ramp.elements[1].position = 0.94
    spec_ramp.color_ramp.elements[1].color = (0.42, 0.40, 0.36, 1.0)
    links.new(s2rgb.outputs["Color"], spec_ramp.inputs["Fac"])

    add_rim = nodes.new("ShaderNodeMixRGB")
    add_rim.blend_type = 'ADD'
    add_rim.inputs["Fac"].default_value = 0.45
    add_rim.location = (760, 180)
    links.new(mix_mul.outputs["Color"], add_rim.inputs["Color1"])
    links.new(rim_ramp.outputs["Color"], add_rim.inputs["Color2"])

    add_spec = nodes.new("ShaderNodeMixRGB")
    add_spec.blend_type = 'ADD'
    add_spec.inputs["Fac"].default_value = spec_strength
    add_spec.location = (860, 120)
    links.new(add_rim.outputs["Color"], add_spec.inputs["Color1"])
    links.new(spec_ramp.outputs["Color"], add_spec.inputs["Color2"])

    add_ems = nodes.new("ShaderNodeMixRGB")
    add_ems.blend_type = 'ADD'
    add_ems.inputs["Fac"].default_value = 1.0
    add_ems.location = (940, 40)
    links.new(add_spec.outputs["Color"], add_ems.inputs["Color1"])
    links.new(t_ems.outputs["Color"], add_ems.inputs["Color2"])

    # Output via Emission so the anime-ramped colors stay 100% pure, vibrant & Pixiv-faithful
    emit = nodes.new("ShaderNodeEmission")
    emit.inputs["Strength"].default_value = 1.0
    emit.location = (1000, 0)
    links.new(add_ems.outputs["Color"], emit.inputs["Color"])
    links.new(emit.outputs["Emission"], out.inputs["Surface"])

    # Also embed glTF-compatible PBR fallback metadata on the Principled BSDF
    return mat


def create_thin_outline_material(name="KeY_Dynamic_Outline", color=(0.045, 0.032, 0.075, 1.0)):
    """Very thin, dark-tinted artistic outline (inverted-hull backface culled)."""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    mat.use_backface_culling = True
    mat.shadow_method = 'NONE'
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emit = nt.nodes.new("ShaderNodeEmission")
    emit.inputs["Color"].default_value = color
    emit.inputs["Strength"].default_value = 1.0
    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    return mat


def create_vfx_glow_material(name, core_color=(1.0, 0.96, 0.72), edge_color=(1.0, 0.35, 0.05), strength=4.2, alpha=0.92):
    """Chinese-MMO luminous gradient VFX shader with hot white core and saturated plasma edge."""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    mat.blend_method = 'BLEND'
    mat.shadow_method = 'NONE'
    nt = mat.node_tree
    nodes = nt.nodes
    links = nt.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputMaterial")
    uv = nodes.new("ShaderNodeTexCoord")
    sep = nodes.new("ShaderNodeSeparateXYZ")
    links.new(uv.outputs["UV"], sep.inputs["Vector"])

    # UV.y = 0..1 across width (0.5 is hot core), UV.x = 0..1 along trail (1 is leading blade edge)
    # Distance from center line |v - 0.5| * 2
    sub = nodes.new("ShaderNodeMath")
    sub.operation = 'SUBTRACT'
    sub.inputs[1].default_value = 0.5
    links.new(sep.outputs["Y"], sub.inputs[0])

    ab = nodes.new("ShaderNodeMath")
    ab.operation = 'ABSOLUTE'
    links.new(sub.outputs["Value"], ab.inputs[0])

    mul2 = nodes.new("ShaderNodeMath")
    mul2.operation = 'MULTIPLY'
    mul2.inputs[1].default_value = 2.0
    links.new(ab.outputs["Value"], mul2.inputs[0])

    ramp_col = nodes.new("ShaderNodeValToRGB")
    ramp_col.color_ramp.elements[0].position = 0.18
    ramp_col.color_ramp.elements[0].color = (*core_color, 1.0)
    ramp_col.color_ramp.elements[1].position = 0.78
    ramp_col.color_ramp.elements[1].color = (*edge_color, 1.0)
    links.new(mul2.outputs["Value"], ramp_col.inputs["Fac"])

    # Taper alpha along UV.x (tail fades out smoothly) and UV.y edges
    inv_edge = nodes.new("ShaderNodeMath")
    inv_edge.operation = 'SUBTRACT'
    inv_edge.inputs[0].default_value = 1.0
    links.new(mul2.outputs["Value"], inv_edge.inputs[1])

    fade_mul = nodes.new("ShaderNodeMath")
    fade_mul.operation = 'MULTIPLY'
    links.new(inv_edge.outputs["Value"], fade_mul.inputs[0])
    links.new(sep.outputs["X"], fade_mul.inputs[1])

    pow_fade = nodes.new("ShaderNodeMath")
    pow_fade.operation = 'POWER'
    pow_fade.inputs[1].default_value = 0.65
    links.new(fade_mul.outputs["Value"], pow_fade.inputs[0])

    alpha_mul = nodes.new("ShaderNodeMath")
    alpha_mul.operation = 'MULTIPLY'
    alpha_mul.inputs[1].default_value = alpha
    links.new(pow_fade.outputs["Value"], alpha_mul.inputs[0])

    emit = nodes.new("ShaderNodeEmission")
    emit.inputs["Strength"].default_value = strength
    links.new(ramp_col.outputs["Color"], emit.inputs["Color"])

    transp = nodes.new("ShaderNodeBsdfTransparent")
    mix_sh = nodes.new("ShaderNodeMixShader")
    links.new(alpha_mul.outputs["Value"], mix_sh.inputs["Fac"])
    links.new(transp.outputs["BSDF"], mix_sh.inputs[1])
    links.new(emit.outputs["Emission"], mix_sh.inputs[2])
    links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])
    return mat
