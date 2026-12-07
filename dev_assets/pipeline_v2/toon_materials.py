"""KeY pipeline v2 - anime cel/painterly EEVEE materials (Shader-to-RGB ramps, painted speculars, cool rim)."""
import bpy


def _node(nt, typ, x=0, y=0, **kw):
    n = nt.nodes.new(typ)
    n.location = (x, y)
    for k, v in kw.items():
        setattr(n, k, v)
    return n


def _ramp(nt, x, y, stops, interp="LINEAR"):
    r = _node(nt, "ShaderNodeValToRGB", x, y)
    r.color_ramp.interpolation = interp
    els = r.color_ramp.elements
    while len(els) < len(stops):
        els.new(0.5)
    for e, (pos, col) in zip(els, stops):
        e.position = pos
        e.color = col
    return r


def _cel_core(nt, albedo_socket, alpha_socket, spec_strength, shadow, metal=False, hair=False, x0=0):
    """Returns the output socket (RGB) of the shaded colour."""
    L = nt.links
    # --- diffuse ramp ---
    diff = _node(nt, "ShaderNodeBsdfDiffuse", x0, 300)
    s2r = _node(nt, "ShaderNodeShaderToRGB", x0 + 200, 300)
    bw = _node(nt, "ShaderNodeRGBToBW", x0 + 380, 300)
    L.new(diff.outputs["BSDF"], s2r.inputs["Shader"])
    L.new(s2r.outputs["Color"], bw.inputs["Color"])
    ramp = _ramp(nt, x0 + 560, 300, [
        (0.0, (shadow[0] * 0.75, shadow[1] * 0.75, shadow[2] * 0.85, 1)),
        (0.17, (shadow[0], shadow[1], shadow[2], 1)),
        (0.30, (0.78, 0.78, 0.84, 1)),
        (0.62, (1.0, 1.0, 1.0, 1)),
        (0.86, (1.06, 1.03, 0.98, 1)),
    ], "EASE")
    L.new(bw.outputs["Val"], ramp.inputs["Fac"])
    shade = _node(nt, "ShaderNodeMixRGB", x0 + 900, 300, blend_type="MULTIPLY")
    shade.inputs["Fac"].default_value = 1.0
    L.new(albedo_socket, shade.inputs["Color1"])
    L.new(ramp.outputs["Color"], shade.inputs["Color2"])
    # --- painted specular ---
    gl = _node(nt, "ShaderNodeBsdfGlossy", x0, 0)
    gl.inputs["Roughness"].default_value = 0.22 if not hair else 0.40
    s2r2 = _node(nt, "ShaderNodeShaderToRGB", x0 + 200, 0)
    bw2 = _node(nt, "ShaderNodeRGBToBW", x0 + 380, 0)
    L.new(gl.outputs["BSDF"], s2r2.inputs["Shader"])
    L.new(s2r2.outputs["Color"], bw2.inputs["Color"])
    sr = _ramp(nt, x0 + 560, 0, [(0.0, (0, 0, 0, 1)), (0.80, (0, 0, 0, 1)), (0.88, (1, 1, 1, 1)), (4.0, (1, 1, 1, 1))], "LINEAR")
    L.new(bw2.outputs["Val"], sr.inputs["Fac"])
    mask = _node(nt, "ShaderNodeMath", x0 + 740, -90, operation="MULTIPLY")
    mask.inputs[1].default_value = spec_strength
    L.new(alpha_socket, mask.inputs[0])
    tint = _node(nt, "ShaderNodeMixRGB", x0 + 740, 60, blend_type="MIX")
    tint.inputs["Fac"].default_value = 0.55 if metal else 0.15
    L.new(albedo_socket, tint.inputs["Color1"])
    tint.inputs["Color2"].default_value = (1.0, 0.98, 0.90, 1)
    sp1 = _node(nt, "ShaderNodeMixRGB", x0 + 920, 0, blend_type="MULTIPLY")
    sp1.inputs["Fac"].default_value = 1.0
    L.new(sr.outputs["Color"], sp1.inputs["Color1"])
    L.new(tint.outputs["Color"], sp1.inputs["Color2"])
    sp2 = _node(nt, "ShaderNodeMixRGB", x0 + 1100, 0, blend_type="MULTIPLY")
    sp2.inputs["Fac"].default_value = 1.0
    L.new(sp1.outputs["Color"], sp2.inputs["Color1"])
    L.new(mask.outputs["Value"], sp2.inputs["Color2"])
    add1 = _node(nt, "ShaderNodeMixRGB", x0 + 1280, 200, blend_type="ADD")
    add1.inputs["Fac"].default_value = 1.0
    L.new(shade.outputs["Color"], add1.inputs["Color1"])
    L.new(sp2.outputs["Color"], add1.inputs["Color2"])
    # --- rim ---
    fr = _node(nt, "ShaderNodeLayerWeight", x0 + 560, -250)
    fr.inputs["Blend"].default_value = 0.5
    rr = _ramp(nt, x0 + 760, -250, [(0.0, (0, 0, 0, 1)), (0.60, (0, 0, 0, 1)), (0.78, (0.20, 0.30, 0.46, 1)), (1.0, (0.28, 0.40, 0.60, 1))], "LINEAR")
    L.new(fr.outputs["Fresnel"], rr.inputs["Fac"])
    add2 = _node(nt, "ShaderNodeMixRGB", x0 + 1460, 200, blend_type="ADD")
    add2.inputs["Fac"].default_value = 1.0
    L.new(add1.outputs["Color"], add2.inputs["Color1"])
    L.new(rr.outputs["Color"], add2.inputs["Color2"])
    return add2.outputs["Color"]


def make_toon_material(name, use_vcol=True, spec_strength=0.5, shadow=(0.3, 0.3, 0.55), metal=False, weave=False, hair=False):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    L = nt.links
    attr = _node(nt, "ShaderNodeAttribute", -1000, 0, attribute_name="Col", attribute_type="GEOMETRY")
    # painterly brush variation (rest-pose generated coordinates -> stays glued to the deforming mesh)
    tc = _node(nt, "ShaderNodeTexCoord", -1000, -300)
    nz = _node(nt, "ShaderNodeTexNoise", -800, -300)
    nz.inputs["Scale"].default_value = 46.0
    nz.inputs["Detail"].default_value = 5.0
    nz.inputs["Roughness"].default_value = 0.6
    L.new(tc.outputs["Generated"], nz.inputs["Vector"])
    rm = _node(nt, "ShaderNodeMapRange", -620, -300)
    rm.inputs["From Min"].default_value = 0.25
    rm.inputs["From Max"].default_value = 0.75
    rm.inputs["To Min"].default_value = 0.90
    rm.inputs["To Max"].default_value = 1.10
    L.new(nz.outputs["Fac"], rm.inputs["Value"])
    var = _node(nt, "ShaderNodeMixRGB", -440, 0, blend_type="MULTIPLY")
    var.inputs["Fac"].default_value = 1.0
    L.new(attr.outputs["Color"], var.inputs["Color1"])
    L.new(rm.outputs["Result"], var.inputs["Color2"])
    albedo = var.outputs["Color"]
    if weave:
        wv = _node(nt, "ShaderNodeTexWave", -800, -560)
        wv.inputs["Scale"].default_value = 120.0
        wv.inputs["Distortion"].default_value = 2.0
        L.new(tc.outputs["Generated"], wv.inputs["Vector"])
        wr = _node(nt, "ShaderNodeMapRange", -620, -560)
        wr.inputs["To Min"].default_value = 0.93
        wr.inputs["To Max"].default_value = 1.05
        L.new(wv.outputs["Fac"], wr.inputs["Value"])
        wm = _node(nt, "ShaderNodeMixRGB", -260, 0, blend_type="MULTIPLY")
        wm.inputs["Fac"].default_value = 1.0
        L.new(var.outputs["Color"], wm.inputs["Color1"])
        L.new(wr.outputs["Result"], wm.inputs["Color2"])
        albedo = wm.outputs["Color"]
    out_col = _cel_core(nt, albedo, attr.outputs["Alpha"], spec_strength, shadow, metal=metal, hair=hair, x0=-100)
    em = _node(nt, "ShaderNodeEmission", 1500, 0)
    L.new(out_col, em.inputs["Color"])
    out = _node(nt, "ShaderNodeOutputMaterial", 1700, 0)
    L.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat


def make_decal_material(name, tex_path):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    L = nt.links
    tex = _node(nt, "ShaderNodeTexImage", -600, 0)
    tex.image = bpy.data.images.load(tex_path)
    tex.image.colorspace_settings.name = "sRGB"
    tex.interpolation = "Linear"
    tex.extension = "CLIP"
    zero = _node(nt, "ShaderNodeValue", -600, -300)
    zero.outputs[0].default_value = 0.0
    col = _cel_core(nt, tex.outputs["Color"], zero.outputs[0], 0.0, (0.55, 0.42, 0.62), x0=-300)
    em = _node(nt, "ShaderNodeEmission", 1500, 0)
    L.new(col, em.inputs["Color"])
    tr = _node(nt, "ShaderNodeBsdfTransparent", 1500, -200)
    mx = _node(nt, "ShaderNodeMixShader", 1700, 0)
    L.new(tex.outputs["Alpha"], mx.inputs["Fac"])
    L.new(tr.outputs["BSDF"], mx.inputs[1])
    L.new(em.outputs["Emission"], mx.inputs[2])
    out = _node(nt, "ShaderNodeOutputMaterial", 1900, 0)
    L.new(mx.outputs["Shader"], out.inputs["Surface"])
    try:
        mat.surface_render_method = "BLENDED"
    except Exception:
        try:
            mat.blend_method = "BLEND"
        except Exception:
            pass
    return mat


def make_outline_material(name, color=(0.04, 0.025, 0.06)):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    em = _node(nt, "ShaderNodeEmission", 0, 0)
    em.inputs["Color"].default_value = (color[0], color[1], color[2], 1)
    out = _node(nt, "ShaderNodeOutputMaterial", 200, 0)
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    mat.use_backface_culling = True
    return mat
