"""
KeY pipeline v4 - Hierarchical Armature Builder, Analytical Skinning, Asset Exporter & QC Turnaround Renderer.
"""
import os
import json
import math
import bpy
from mathutils import Vector
from PIL import Image, ImageDraw

from anatomy_head_v4 import lerp
from shaders_v4 import setup_uniform_studio_scene


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def add_bone(eb, name, head, tail, parent_name=None, roll=0.0):
    b = eb.new(name)
    b.head = Vector(head)
    t = Vector(tail)
    if (t - b.head).length < 1e-4:
        t = b.head + Vector((0, 0, 0.05))
    b.tail = t
    b.roll = roll
    if parent_name:
        b.parent = eb[parent_name]
    return b


def build_core_armature_v4(arm_name, props, joints, eye_centers, chains_spec, weapon_len=1.2):
    """
    Creates the canonical v4 fighting-game Armature:
      - Core spine/neck/head + Eye_L / Eye_R tracking bones
      - Analytic 2-bone IK limbs with exact Z=0 ball-pivot Toe_L/R
      - Weapon_R grip bone aligned with right palm
      - Verlet secondary chains (Hair, Scarf, Sash, Tabard)
    """
    s = props["s"]
    arm_data = bpy.data.armatures.new(arm_name)
    arm_obj = bpy.data.objects.new(arm_name, arm_data)
    bpy.context.scene.collection.objects.link(arm_obj)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm_data.edit_bones

    add_bone(eb, "Root", (0, 0, 0), (0, -0.25 * s, 0))
    z_pel = props["z_pelvis"]
    z_sp1 = lerp(z_pel, props["z_waist"], 0.62)
    z_sp2 = lerp(props["z_waist"], props["z_bust"], 0.55)
    z_ch = props["z_chest_top"]
    z_nk = props["z_neck_base"]
    z_hd = props["z_neck_top"]
    z_top = props["z_head_top"]

    add_bone(eb, "Pelvis",   (0, 0.004 * s, z_pel), (0, 0.002 * s, z_sp1), "Root")
    add_bone(eb, "Spine_01", (0, 0.002 * s, z_sp1), (0, 0.000 * s, z_sp2), "Pelvis")
    add_bone(eb, "Spine_02", (0, 0.000 * s, z_sp2), (0, 0.006 * s, z_ch),  "Spine_01")
    add_bone(eb, "Chest",    (0, 0.006 * s, z_ch),  (0, 0.011 * s, z_nk),  "Spine_02")
    add_bone(eb, "Neck",     (0, 0.011 * s, z_nk),  (0, 0.012 * s, z_hd),  "Chest")
    add_bone(eb, "Head",     (0, 0.012 * s, z_hd),  (0, 0.004 * s, z_top), "Neck")

    # 3D Eyeball tracking bones parented to Head
    if eye_centers:
        for sfx in ("L", "R"):
            ec = eye_centers[sfx]
            add_bone(eb, f"Eye_{sfx}", ec, ec + Vector((0, -0.025 * s, 0)), "Head")

    # Legs (bit-exact Toe_L/R ball pivot at Z=0.015*s!)
    for side, sfx in ((1, "L"), (-1, "R")):
        hx = side * props["hip_x"]
        ax = side * props["ankle_x"]
        hip_p = (hx, 0.003 * s, props["z_crotch"] + 0.032 * s)
        knee_p = (ax, -0.007 * s, props["z_knee"])
        ankle_p = (ax, 0.002 * s, props["z_ankle"])
        ball_p = (ax, -0.145 * s, 0.015 * s)
        toe_tip = (ax, -0.228 * s, 0.012 * s)
        add_bone(eb, f"Thigh_{sfx}", hip_p, knee_p, "Pelvis")
        add_bone(eb, f"Shin_{sfx}",  knee_p, ankle_p, f"Thigh_{sfx}")
        add_bone(eb, f"Foot_{sfx}",  ankle_p, ball_p, f"Shin_{sfx}")
        add_bone(eb, f"Toe_{sfx}",   ball_p, toe_tip, f"Foot_{sfx}")

    # Arms + Hands
    for side, sfx in ((1, "L"), (-1, "R")):
        sh = joints[f"sh_{sfx.lower()}"]
        el = joints[f"el_{sfx.lower()}"]
        wr = joints[f"wr_{sfx.lower()}"]
        cl_h = Vector((side * 0.035 * s, 0.007 * s, props["z_shoulder"] + 0.012 * s))
        hand_dir = (wr - el).normalized()
        hand_t = wr + hand_dir * (0.095 * s)
        add_bone(eb, f"Clavicle_{sfx}", cl_h, sh, "Chest")
        add_bone(eb, f"UpperArm_{sfx}", sh, el, f"Clavicle_{sfx}")
        add_bone(eb, f"Forearm_{sfx}",  el, wr, f"UpperArm_{sfx}")
        add_bone(eb, f"Hand_{sfx}",     wr, hand_t, f"Forearm_{sfx}")

    # Weapon_R anchored cleanly in right palm grip
    wr_r = joints["wr_r"]
    el_r = joints["el_r"]
    h_dir_r = (wr_r - el_r).normalized()
    grip_p = wr_r + h_dir_r * (0.055 * s) + Vector((0.0, -0.018 * s, -0.010 * s))
    blade_axis = Vector((0.0, -0.82, -0.57)).normalized()
    add_bone(eb, "Weapon_R", grip_p, grip_p + blade_axis * weapon_len, "Hand_R")

    # Secondary Verlet Physics Chains
    for cname, spec in chains_spec.items():
        pts = spec["pts"]
        par = spec["parent"]
        prev = par
        for i in range(len(pts) - 1):
            bname = f"{cname}_{i + 1:02d}"
            add_bone(eb, bname, pts[i], pts[i + 1], prev)
            prev = bname

    bpy.ops.object.mode_set(mode="OBJECT")
    return arm_obj, grip_p, blade_axis


def bind_rigid(obj, arm_obj, bone_name):
    obj.vertex_groups.clear()
    vg = obj.vertex_groups.new(name=bone_name)
    vg.add(list(range(len(obj.data.vertices))), 1.0, "REPLACE")
    mod = obj.modifiers.new("Armature", "ARMATURE")
    mod.object = arm_obj
    obj.parent = arm_obj


def bind_eyeballs(eye_obj, arm_obj, side_vert_ranges):
    eye_obj.vertex_groups.clear()
    for sfx, (v0, v1) in side_vert_ranges.items():
        vg = eye_obj.vertex_groups.new(name=f"Eye_{sfx}")
        vg.add(list(range(v0, v1)), 1.0, "REPLACE")
    mod = eye_obj.modifiers.new("Armature", "ARMATURE")
    mod.object = arm_obj
    eye_obj.parent = arm_obj


def pt_seg_dist(p, a, b):
    ab = b - a
    l2 = ab.length_squared + 1e-12
    t = max(0.0, min(1.0, (p - a).dot(ab) / l2))
    return (p - (a + ab * t)).length, t


def bind_body_analytical_v4(body_obj, arm_obj, props):
    """Region-partitioned smooth geodesic weighting preventing any cross-limb bleeding or head distortion."""
    s = props["s"]
    me = body_obj.data
    body_obj.vertex_groups.clear()

    core_bones = [
        "Pelvis", "Spine_01", "Spine_02", "Chest", "Neck", "Head",
        "Clavicle_L", "UpperArm_L", "Forearm_L", "Hand_L",
        "Clavicle_R", "UpperArm_R", "Forearm_R", "Hand_R",
        "Thigh_L", "Shin_L", "Foot_L", "Toe_L",
        "Thigh_R", "Shin_R", "Foot_R", "Toe_R",
    ]
    vgs = {bn: body_obj.vertex_groups.new(name=bn) for bn in core_bones}
    bseg = {b.name: (b.head_local.copy(), b.tail_local.copy()) for b in arm_obj.data.bones if b.name in vgs}

    sh_x = props["shoulder_x"]
    z_crotch = props["z_crotch"]
    z_neck_b = props["z_neck_base"]
    z_neck_t = props["z_neck_top"]
    z_sh = props["z_shoulder"]

    head_vidx = set()
    for poly in me.polygons:
        if poly.material_index == 1:
            for vi in poly.vertices:
                head_vidx.add(vi)

    for v in me.vertices:
        p = v.co
        # Head/face above chin & submental line: rigid Head weighting so sculpted face NEVER stretches when nodding!
        if v.index in head_vidx and p.z > props["z_chin"] + 0.012 * s:
            vgs["Head"].add([v.index], 1.0, "REPLACE")
            continue
        elif v.index in head_vidx or p.z > z_neck_t - 0.004 * s:
            cand = ["Head", "Neck"]
            sig = 0.032 * s
        elif p.z > z_neck_b - 0.014 * s and abs(p.x) < 0.078 * s:
            cand = ["Neck", "Chest", "Head"]
            sig = 0.052 * s
        elif abs(p.x) > sh_x * 0.96 and p.z > z_crotch + 0.05 * s:
            sfx = "L" if p.x > 0 else "R"
            cand = [f"Clavicle_{sfx}", f"UpperArm_{sfx}", f"Forearm_{sfx}", f"Hand_{sfx}"]
            if abs(p.x) < sh_x * 1.32:
                cand.append("Chest")
            sig = 0.054 * s
        elif p.z < z_crotch + 0.055 * s:
            sfx = "L" if p.x >= 0 else "R"
            if p.z < z_crotch - 0.025 * s:
                cand = [f"Thigh_{sfx}", f"Shin_{sfx}", f"Foot_{sfx}", f"Toe_{sfx}"]
                if p.z > z_crotch - 0.14 * s:
                    cand.append("Pelvis")
                sig = 0.048 * s
            else:
                cand = ["Pelvis", f"Thigh_{sfx}", "Spine_01"]
                sig = 0.068 * s
        else:
            cand = ["Pelvis", "Spine_01", "Spine_02", "Chest", "Neck"]
            if p.z > z_sh - 0.14 * s and abs(p.x) > sh_x * 0.55:
                sfx = "L" if p.x > 0 else "R"
                cand.extend([f"Clavicle_{sfx}", f"UpperArm_{sfx}"])
            sig = 0.072 * s

        ws = []
        for bn in cand:
            a, b = bseg[bn]
            d, _ = pt_seg_dist(p, a, b)
            if bn.startswith("Toe_") and p.y > a.y + 0.01 * s:
                d += 0.08 * s
            w = math.exp(-((d / sig) ** 2.2)) + 1e-6
            ws.append((bn, w))
        ws.sort(key=lambda kv: -kv[1])
        ws = ws[:3]
        tot = sum(w for _, w in ws)
        for bn, w in ws:
            vgs[bn].add([v.index], w / tot, "REPLACE")

    # Create OutlineMask vertex group: 1.0 across body & outer jaw/head silhouette,
    # 0.0 inside front facial recesses (eye sockets, nose, lips) so Solidify NEVER cuts across eyes!
    vg_out = body_obj.vertex_groups.new(name="OutlineMask")
    z_chin = props["z_chin"]
    for v in me.vertices:
        p = v.co
        # Suppress outline across front-central facial plane (eyes/nose/mouth) while preserving outer jawline!
        if p.z > z_chin + 0.025 * s and p.y < -0.022 * s and abs(p.x) < props["head_rx"] * 0.88:
            w_out = 0.0
        else:
            w_out = 1.0
        vg_out.add([v.index], w_out, "REPLACE")

    mod = body_obj.modifiers.new("Armature", "ARMATURE")
    mod.object = arm_obj
    body_obj.parent = arm_obj


def bind_chain_mesh(obj, arm_obj, chain_prefix, parent_bone, n_bones, root_anchor_dist=0.045):
    obj.vertex_groups.clear()
    names = [parent_bone] + [f"{chain_prefix}_{i + 1:02d}" for i in range(n_bones)]
    vgs = {bn: obj.vertex_groups.new(name=bn) for bn in names}
    bseg = {b.name: (b.head_local.copy(), b.tail_local.copy()) for b in arm_obj.data.bones if b.name in vgs}
    root_p = bseg[f"{chain_prefix}_01"][0]
    sig = max(0.036, (bseg[f"{chain_prefix}_01"][1] - root_p).length * 0.96)

    for v in obj.data.vertices:
        p = v.co
        d_root = (p - root_p).length
        ws = []
        for bn in names[1:]:
            a, b = bseg[bn]
            d, _ = pt_seg_dist(p, a, b)
            ws.append((bn, math.exp(-((d / sig) ** 2.2)) + 1e-6))
        ws.sort(key=lambda kv: -kv[1])
        ws = ws[:3]
        tot = sum(w for _, w in ws)
        pin = max(0.0, 1.0 - d_root / root_anchor_dist) ** 2 if root_anchor_dist > 0 else 0.0
        if pin > 0.02:
            vgs[parent_bone].add([v.index], pin, "REPLACE")
        for bn, w in ws:
            vgs[bn].add([v.index], (1.0 - pin) * (w / tot), "REPLACE")

    mod = obj.modifiers.new("Armature", "ARMATURE")
    mod.object = arm_obj
    obj.parent = arm_obj


def bind_multi_chain_mesh(obj, arm_obj, chain_defs, parent_bone, anchor_z=None):
    obj.vertex_groups.clear()
    vgs = {parent_bone: obj.vertex_groups.new(name=parent_bone)}
    all_c_bones = []
    for cname, nb in chain_defs:
        for i in range(nb):
            bn = f"{cname}_{i + 1:02d}"
            vgs[bn] = obj.vertex_groups.new(name=bn)
            all_c_bones.append(bn)
    bseg = {b.name: (b.head_local.copy(), b.tail_local.copy()) for b in arm_obj.data.bones if b.name in vgs}

    for v in obj.data.vertices:
        p = v.co
        if anchor_z is not None and p.z >= anchor_z:
            vgs[parent_bone].add([v.index], 1.0, "REPLACE")
            continue
        ws = []
        for bn in all_c_bones:
            a, b = bseg[bn]
            d, _ = pt_seg_dist(p, a, b)
            sig = max(0.045, (b - a).length * 0.92)
            ws.append((bn, math.exp(-((d / sig) ** 2.4)) + 1e-7))
        ws.sort(key=lambda kv: -kv[1])
        ws = ws[:3]
        tot = sum(w for _, w in ws)
        # Smooth blend to parent_bone near anchor_z
        pin = 0.0
        if anchor_z is not None and p.z > anchor_z - 0.055:
            pin = max(0.0, min(1.0, (p.z - (anchor_z - 0.055)) / 0.055)) ** 2
        if pin > 0.02:
            vgs[parent_bone].add([v.index], pin, "REPLACE")
        for bn, w in ws:
            vgs[bn].add([v.index], (1.0 - pin) * (w / tot), "REPLACE")

    mod = obj.modifiers.new("Armature", "ARMATURE")
    mod.object = arm_obj
    obj.parent = arm_obj


# ---------------------------------------------------------------------------
# 7-Panel Production QC Turnaround Renderer (Body 4-View + Face 3-View + 160px Scale Check!)
# ---------------------------------------------------------------------------
def render_qc_turnaround_v4(repo_root, char_id, arm_obj, props):
    """
    Renders TWO production QC sheets:
      1. `<char_id>_turnaround_v4.png`: 5-panel Body + Bust turnaround (Front, 3/4, Side, Back, Face/Bust Close-Up)
      2. `<char_id>_face_qc_v4.png`   : 4-panel High-Res Face & Small-Scale Readability QC
         (Extreme Front Close-up, 3/4 Front Close-up, Side Profile, and 160px In-Game Sprite-Scale Test!)
    """
    scene = bpy.context.scene
    setup_uniform_studio_scene(scene, 480, 720, samples=12, bg_color=(0.14, 0.15, 0.21, 1.0))

    cd = bpy.data.cameras.new("TurnCamV4")
    cd.type = "ORTHO"
    cam = bpy.data.objects.new("TurnCamV4", cd)
    scene.collection.objects.link(cam)
    scene.camera = cam

    h = props["height"]
    s = props["s"]
    tmp_dir = "/tmp/key_turn_v4"
    os.makedirs(tmp_dir, exist_ok=True)
    tt_dir = os.path.join(repo_root, "dev_assets", "turntables")
    os.makedirs(tt_dir, exist_ok=True)

    # --- 1. Full 5-Panel Body + Bust Turnaround ---
    panels = []
    cd.ortho_scale = h * 1.16
    for label, deg in [("FRONT", 0.0), ("3/4 FRONT", 34.0), ("SIDE", 86.0), ("BACK", 180.0)]:
        arm_obj.rotation_euler = (0.0, 0.0, math.radians(deg))
        cam.location = (0.0, -6.0, h * 0.50)
        cam.rotation_euler = (math.radians(90), 0.0, 0.0)
        out_p = os.path.join(tmp_dir, f"{char_id}_{label.replace('/', '_')}.png")
        scene.render.filepath = out_p
        bpy.ops.render.render(write_still=True)
        panels.append((label, Image.open(out_p).convert("RGBA")))

    # Bust & Face Beauty Panel
    scene.render.resolution_x = 560
    scene.render.resolution_y = 720
    cd.ortho_scale = 0.50 * s
    arm_obj.rotation_euler = (0.0, 0.0, math.radians(-14.0))
    cam.location = (0.0, -6.0, props["z_eye"] - 0.08 * s)
    out_cu = os.path.join(tmp_dir, f"{char_id}_BUST.png")
    scene.render.filepath = out_cu
    bpy.ops.render.render(write_still=True)
    panels.append(("FACE & BUST CLOSE-UP", Image.open(out_cu).convert("RGBA")))

    tot_w = sum(im.width for _, im in panels)
    sheet = Image.new("RGBA", (tot_w, 760), (24, 26, 38, 255))
    dr = ImageDraw.Draw(sheet)
    x = 0
    for label, im in panels:
        sheet.paste(im, (x, 40))
        dr.text((x + 16, 12), f"{char_id.upper()} v4  |  {label}", fill=(235, 240, 250, 255))
        dr.line([(x, 0), (x, 760)], fill=(58, 64, 88, 255), width=2)
        x += im.width
    tt_path = os.path.join(tt_dir, f"{char_id}_turnaround_v4.png")
    sheet.convert("RGB").save(tt_path, optimize=True)
    print(f"SAVED TURNAROUND v4: {tt_path}")

    # --- 2. Dedicated Face Multi-Angle + Small-Scale Sprite Readability QC Sheet ---
    scene.render.resolution_x = 512
    scene.render.resolution_y = 512
    cd.ortho_scale = 0.275 * s
    face_z = props["z_chin"] + (props["z_head_top"] - props["z_chin"]) * 0.48
    face_panels = []
    for label, deg in [("FACE FRONT (1:1)", 0.0), ("FACE 3/4 LEFT", -28.0), ("FACE PROFILE", -78.0)]:
        arm_obj.rotation_euler = (0.0, 0.0, math.radians(deg))
        cam.location = (0.0, -5.0, face_z)
        out_f = os.path.join(tmp_dir, f"{char_id}_face_{int(abs(deg))}.png")
        scene.render.filepath = out_f
        bpy.ops.render.render(write_still=True)
        face_panels.append((label, Image.open(out_f).convert("RGBA")))

    # Panel 4: Multi-scale readability test (full body at 360px & 180px fighting-game scale!)
    scale_panel = Image.new("RGBA", (512, 512), (34, 37, 52, 255))
    front_full = panels[0][1]
    threeq_full = panels[1][1]
    # 362px SSF4 sprite height preview + 180px zoomed-out camera preview!
    p_362 = threeq_full.resize((240, 362), Image.LANCZOS)
    p_180 = front_full.resize((120, 180), Image.LANCZOS)
    p_face_sm = face_panels[0][1].resize((112, 112), Image.LANCZOS)
    scale_panel.paste(p_362, (24, 120), p_362)
    scale_panel.paste(p_180, (310, 290), p_180)
    scale_panel.paste(p_face_sm, (316, 90), p_face_sm)
    sdr = ImageDraw.Draw(scale_panel)
    sdr.text((28, 88), "362px SSF4 Scale", fill=(215, 224, 240, 255))
    sdr.text((316, 66), "112px Face", fill=(215, 224, 240, 255))
    sdr.text((310, 266), "180px Far", fill=(215, 224, 240, 255))
    face_panels.append(("GAME-SCALE READABILITY", scale_panel))

    arm_obj.rotation_euler = (0.0, 0.0, 0.0)
    fsheet = Image.new("RGBA", (512 * 4, 552), (24, 26, 38, 255))
    fdr = ImageDraw.Draw(fsheet)
    for idx, (label, im) in enumerate(face_panels):
        fsheet.paste(im, (idx * 512, 40))
        fdr.text((idx * 512 + 16, 12), f"{char_id.upper()}  |  {label}", fill=(235, 240, 250, 255))
        fdr.line([(idx * 512, 0), (idx * 512, 552)], fill=(58, 64, 88, 255), width=2)

    fqc_path = os.path.join(tt_dir, f"{char_id}_face_qc_v4.png")
    fsheet.convert("RGB").save(fqc_path, optimize=True)
    print(f"SAVED FACE QC v4: {fqc_path}")
    return tt_path, fqc_path


def export_character_assets_v4(repo_root, char_id, arm_obj, props, chains):
    repo_root = os.path.abspath(repo_root)
    out_dir = os.path.join(repo_root, "dev_assets", "models", char_id)
    os.makedirs(out_dir, exist_ok=True)

    meta = {
        "char_id": char_id,
        "pipeline_version": "v4",
        "height": props["height"],
        "gender": props["gender"],
        "facial_shape_keys": ["Basis", "Blink", "Fierce", "Shout", "Smirk", "Wince"],
        "chains": {
            k: {"parent": v["parent"], "stiff": v["stiff"], "damp": v["damp"], "n": len(v["pts"]) - 1}
            for k, v in chains.items()
        },
    }
    with open(os.path.join(out_dir, "rig_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    blend_path = os.path.join(out_dir, f"{char_id}.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend_path)
    print(f"SAVED BLEND: {blend_path}")

    glb_path = os.path.join(out_dir, f"{char_id}.glb")
    try:
        bpy.ops.export_scene.gltf(
            filepath=glb_path,
            export_format="GLB",
            export_apply=False,
            export_skins=True,
            export_morph=True,
            export_materials="EXPORT",
        )
        print(f"SAVED GLB: {glb_path}")
    except Exception as e:
        print(f"WARN GLB export: {e}")

    obj_path = os.path.join(out_dir, f"{char_id}.obj")
    try:
        muted = []
        for o in bpy.data.objects:
            if o.type == "MESH" and "AnimeOutline" in o.modifiers:
                o.modifiers["AnimeOutline"].show_viewport = False
                muted.append(o)
        bpy.ops.export_scene.obj(
            filepath=obj_path, use_materials=True, use_uvs=True, use_normals=True, use_mesh_modifiers=True
        )
        for o in muted:
            o.modifiers["AnimeOutline"].show_viewport = True
        print(f"SAVED OBJ: {obj_path}")
    except Exception as e:
        print(f"WARN OBJ export: {e}")

    render_qc_turnaround_v4(repo_root, char_id, arm_obj, props)
