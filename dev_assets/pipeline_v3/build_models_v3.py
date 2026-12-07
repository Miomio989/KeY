#!/usr/bin/env python3
"""
KeY pipeline v3 - Master 3D Model, Armor, Hair, Weapon, Rig & Turnaround Builder.

Usage:
  xvfb-run -a blender --background --python build_models_v3.py -- <repo_root> asuka|hanzo|charlotte|all
"""
import os
import sys
import math
import bmesh
import bpy
import numpy as np
from mathutils import Vector, Matrix, Euler
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from mesh_anatomy import (
    female_proportions, male_proportions, build_anatomical_body,
    add_hair_ribbon, add_lofted_shell, add_cloth_panel, finalize_bmesh_object,
    bridge_rings, cap_ring_grid, lerp,
)
from texture_painter_v3 import (
    paint_asuka_textures, paint_hanzo_textures, paint_charlotte_textures,
)
from anime_shaders_v3 import (
    make_anime_pbr_toon, make_anime_hair_shader, make_outline_material, attach_thin_outline,
)


# ---------------------------------------------------------------------------
# Scene & Armature Utilities
# ---------------------------------------------------------------------------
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


def build_core_armature(arm_name, props, joints, chains_spec, weapon_len=1.2, weapon_grip_off=0.0):
    """
    Creates the canonical hierarchical fighting-game Armature (compatible with motion_v3 analytic IK
    and Verlet secondary physics chains).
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
    z_sp1 = lerp(z_pel, props["z_waist"], 0.65)
    z_sp2 = lerp(props["z_waist"], props["z_bust"], 0.55)
    z_ch = props["z_chest_top"]
    z_nk = props["z_neck_base"]
    z_hd = props["z_neck_top"]
    z_top = props["z_head_top"]

    add_bone(eb, "Pelvis",   (0, 0.004 * s, z_pel), (0, 0.002 * s, z_sp1), "Root")
    add_bone(eb, "Spine_01", (0, 0.002 * s, z_sp1), (0, 0.000 * s, z_sp2), "Pelvis")
    add_bone(eb, "Spine_02", (0, 0.000 * s, z_sp2), (0, 0.004 * s, z_ch),  "Spine_01")
    add_bone(eb, "Chest",    (0, 0.004 * s, z_ch),  (0, 0.006 * s, z_nk),  "Spine_02")
    add_bone(eb, "Neck",     (0, 0.006 * s, z_nk),  (0, 0.004 * s, z_hd),  "Chest")
    add_bone(eb, "Head",     (0, 0.004 * s, z_hd),  (0, 0.000 * s, z_top), "Neck")

    # Legs (exact ball-pivot Toe_L/R at Z = 0.014*s so foot IK anchors bit-exact on Z=0!)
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

    # Arms + Hands (aligned to built arm mesh joints)
    for side, sfx in ((1, "L"), (-1, "R")):
        sh = joints[f"sh_{sfx.lower()}"]
        el = joints[f"el_{sfx.lower()}"]
        wr = joints[f"wr_{sfx.lower()}"]
        cl_h = Vector((side * 0.035 * s, 0.005 * s, props["z_shoulder"] + 0.012 * s))
        hand_dir = (wr - el).normalized()
        hand_t = wr + hand_dir * (0.095 * s)
        add_bone(eb, f"Clavicle_{sfx}", cl_h, sh, "Chest")
        add_bone(eb, f"UpperArm_{sfx}", sh, el, f"Clavicle_{sfx}")
        add_bone(eb, f"Forearm_{sfx}",  el, wr, f"UpperArm_{sfx}")
        add_bone(eb, f"Hand_{sfx}",     wr, hand_t, f"Forearm_{sfx}")

    # Weapon_R bone anchored in right palm grip pointing forward-downward along default blade axis
    wr_r = joints["wr_r"]
    el_r = joints["el_r"]
    h_dir_r = (wr_r - el_r).normalized()
    grip_p = wr_r + h_dir_r * (0.055 * s) + Vector((0.0, -0.018 * s, -0.010 * s))
    # Default blade axis in armature space: forward (-Y) and slightly down (-Z)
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
    """Binds a rigid armor/weapon/accessory mesh 100% cleanly to a single bone."""
    obj.vertex_groups.clear()
    vg = obj.vertex_groups.new(name=bone_name)
    vg.add(list(range(len(obj.data.vertices))), 1.0, "REPLACE")
    mod = obj.modifiers.new("Armature", "ARMATURE")
    mod.object = arm_obj
    obj.parent = arm_obj


def pt_seg_dist(p, a, b):
    ab = b - a
    l2 = ab.length_squared + 1e-12
    t = max(0.0, min(1.0, (p - a).dot(ab) / l2))
    proj = a + ab * t
    return (p - proj).length, t


def bind_body_analytical(body_obj, arm_obj, props):
    """
    Smooth, region-partitioned analytical geodesic bone weighting for our anatomical body mesh!
    Guarantees:
      - Left/Right legs NEVER bleed weights across the inner thigh gap!
      - Arms NEVER bleed weights into the ribcage!
      - Feet pivot cleanly around Toe_L/R ball without sole shearing!
      - Smooth organic falloff at shoulders, hips, knees, elbows, waist, and neck!
    """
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
    z_sh = props["z_shoulder"]

    # Pre-identify head material polygons so head/face vertices stay crisply weighted to Head/Neck!
    head_vidx = set()
    for poly in me.polygons:
        if poly.material_index == 1:
            for vi in poly.vertices:
                head_vidx.add(vi)

    for v in me.vertices:
        p = v.co
        # Classify anatomical region to eliminate cross-limb bleeding!
        if v.index in head_vidx or p.z > props["z_neck_top"] + 0.005 * s:
            cand = ["Head", "Neck"]
            sig = 0.045 * s
        elif p.z > z_neck_b - 0.015 * s and abs(p.x) < 0.075 * s:
            cand = ["Neck", "Chest", "Head"]
            sig = 0.055 * s
        elif abs(p.x) > sh_x * 0.96 and p.z > z_crotch + 0.05 * s:
            # Arm / Hand region (strictly left or right!)
            sfx = "L" if p.x > 0 else "R"
            cand = [f"Clavicle_{sfx}", f"UpperArm_{sfx}", f"Forearm_{sfx}", f"Hand_{sfx}"]
            if abs(p.x) < sh_x * 1.32:
                cand.append("Chest")
            sig = 0.055 * s
        elif p.z < z_crotch + 0.055 * s:
            # Leg / Foot / Pelvis region (strictly left or right below crotch!)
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
            # Torso / Spine / Shoulder bridge
            cand = ["Pelvis", "Spine_01", "Spine_02", "Chest", "Neck"]
            if p.z > z_sh - 0.14 * s and abs(p.x) > sh_x * 0.55:
                sfx = "L" if p.x > 0 else "R"
                cand.extend([f"Clavicle_{sfx}", f"UpperArm_{sfx}"])
            sig = 0.075 * s

        # Compute crisp Gaussian inverse-distance weights
        ws = []
        for bn in cand:
            a, b = bseg[bn]
            d, _ = pt_seg_dist(p, a, b)
            # Slightly prefer Foot/Toe strictly by Y/Z near sole
            if bn.startswith("Toe_") and p.y > a.y + 0.01 * s:
                d += 0.08 * s
            if bn.startswith("Head") and v.index in head_vidx and p.z > props["z_chin"] + 0.015 * s:
                d *= 0.25
            w = math.exp(-((d / sig) ** 2.2)) + 1e-6
            ws.append((bn, w))
        # Keep top 3 weights, normalize
        ws.sort(key=lambda kv: -kv[1])
        ws = ws[:3]
        tot = sum(w for _, w in ws)
        for bn, w in ws:
            vgs[bn].add([v.index], w / tot, "REPLACE")

    mod = body_obj.modifiers.new("Armature", "ARMATURE")
    mod.object = arm_obj
    body_obj.parent = arm_obj


def bind_chain_mesh(obj, arm_obj, chain_prefix, parent_bone, n_bones, root_anchor_dist=0.045):
    """
    Smoothly weights a cloth/hair mesh along a Verlet bone chain (`<prefix>_01..N`),
    anchoring vertices near the root smoothly to `parent_bone` so cloth/hair never detaches!
    """
    obj.vertex_groups.clear()
    names = [parent_bone] + [f"{chain_prefix}_{i + 1:02d}" for i in range(n_bones)]
    vgs = {bn: obj.vertex_groups.new(name=bn) for bn in names}
    bseg = {b.name: (b.head_local.copy(), b.tail_local.copy()) for b in arm_obj.data.bones if b.name in vgs}
    root_p = bseg[f"{chain_prefix}_01"][0]
    sig = max(0.035, (bseg[f"{chain_prefix}_01"][1] - root_p).length * 0.95)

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
        # Smooth root pinning into parent_bone near attachment point
        pin = max(0.0, 1.0 - d_root / root_anchor_dist) ** 2 if root_anchor_dist > 0 else 0.0
        if pin > 0.02:
            vgs[parent_bone].add([v.index], pin, "REPLACE")
        for bn, w in ws:
            vgs[bn].add([v.index], (1.0 - pin) * (w / tot), "REPLACE")

    mod = obj.modifiers.new("Armature", "ARMATURE")
    mod.object = arm_obj
    obj.parent = arm_obj


def bind_multi_chain_mesh(obj, arm_obj, chain_defs, parent_bone, anchor_z=None):
    """Weights a multi-lock hair/tabard mesh across multiple named Verlet chains smoothly."""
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
            sig = max(0.045, (b - a).length * 0.90)
            ws.append((bn, math.exp(-((d / sig) ** 2.4)) + 1e-7))
        ws.sort(key=lambda kv: -kv[1])
        ws = ws[:3]
        tot = sum(w for _, w in ws)
        pin = 0.0
        if anchor_z is not None:
            pin = max(0.0, min(1.0, (p.z - (anchor_z - 0.055)) / 0.055)) ** 1.5
        if pin > 0.02:
            vgs[parent_bone].add([v.index], pin, "REPLACE")
        for bn, w in ws:
            vgs[bn].add([v.index], (1.0 - pin) * (w / tot), "REPLACE")

    mod = obj.modifiers.new("Armature", "ARMATURE")
    mod.object = arm_obj
    obj.parent = arm_obj


# ---------------------------------------------------------------------------
# WEAPON BUILDERS (High-Poly Beveled Craft!)
# ---------------------------------------------------------------------------
def build_asuka_longinus_spear(grip_p, blade_axis, mats):
    """
    Builds Asuka's iconic Crimson Spear of Longinus / Evangelion Lance (exact match to ref/Asuka.jpg!):
    - Long slender glossy crimson shaft (~2.25m total: 0.90m butt end + 1.35m front lance end)
    - Helical double-spiral ribbed collar section leading up to the spearhead
    - Asymmetric razor-sharp angular forked/barbed crimson spearhead with central diamond aperture!
    """
    bm = bmesh.new()
    uv = bm.loops.layers.uv.new("UVMap")
    ax = blade_axis.normalized()
    ref = Vector((1, 0, 0)) if abs(ax.x) < 0.8 else Vector((0, 0, 1))
    side = ax.cross(ref).normalized()
    up = side.cross(ax).normalized()
    R_mat = Matrix((side, up, ax)).transposed()  # local Z = along spear axis!

    def to_w(lx, ly, lz):
        return grip_p + R_mat @ Vector((lx, ly, lz))

    # 1. Main crimson cylindrical shaft from butt (-0.88m) to spearhead neck (+0.84m)
    shaft_slices = [
        (-0.90, 0.004), (-0.86, 0.013), (-0.75, 0.011), (0.00, 0.0125),
        (0.42, 0.0135), (0.68, 0.015), (0.84, 0.014),
    ]
    rings = []
    for lz, r in shaft_slices:
        ring = [bm.verts.new(to_w(math.cos(2 * math.pi * i / 12) * r, math.sin(2 * math.pi * i / 12) * r, lz)) for i in range(12)]
        if rings:
            bridge_rings(bm, rings[-1], ring)
        rings.append(ring)
    cap_ring_grid(bm, rings[0], to_w(0, 0, -0.92), invert=True)
    cap_ring_grid(bm, rings[-1], to_w(0, 0, 0.86), invert=False)

    # 2. Iconic helical spiral-wrapped ribs along the upper shaft (+0.36m .. +0.86m) (from Asuka.jpg!)
    for strand in (0, 1):
        phase = strand * math.pi
        sp_rings = []
        n_steps = 28
        for k in range(n_steps):
            t = k / (n_steps - 1)
            lz = lerp(0.38, 0.86, t)
            ang = phase + t * math.pi * 6.5
            rad_h = lerp(0.015, 0.024, t ** 1.3)
            cx = math.cos(ang) * rad_h
            cy = math.sin(ang) * rad_h
            rr = lerp(0.0045, 0.0075, t)
            r_ring = []
            for j in range(6):
                th = 2 * math.pi * j / 6
                r_ring.append(bm.verts.new(to_w(cx + math.cos(th) * rr, cy + math.sin(th) * rr, lz + math.sin(th) * rr * 0.4)))
            if sp_rings:
                bridge_rings(bm, sp_rings[-1], r_ring)
            sp_rings.append(r_ring)
        cap_ring_grid(bm, sp_rings[0], to_w(math.cos(phase) * 0.014, math.sin(phase) * 0.014, 0.37), invert=True)
        cap_ring_grid(bm, sp_rings[-1], to_w(math.cos(phase + 6.5 * math.pi) * 0.024, math.sin(phase + 6.5 * math.pi) * 0.024, 0.87), invert=False)

    # 3. Faceted Asymmetric Barbed Crimson Evangelion Lance Head (+0.82m .. +1.46m)!
    # Build two dramatic sculpted sweeping prongs + inner diamond core spike (directly matching Asuka.jpg!)
    def add_blade_fin(pts_xz, thick=0.011):
        """Extrudes a faceted diamond-beveled blade fin in the local (X, Z) plane."""
        n_p = len(pts_xz)
        # Perimeter vertices (razor sharp edges at ly = 0) + spine ridge vertices at ly = ±thick
        cx_c = sum(p[0] for p in pts_xz) / n_p
        cz_c = sum(p[1] for p in pts_xz) / n_p
        edge_v = [bm.verts.new(to_w(px, 0.0, pz)) for (px, pz) in pts_xz]
        top_c = bm.verts.new(to_w(cx_c, +thick, cz_c))
        bot_c = bm.verts.new(to_w(cx_c, -thick, cz_c))
        for i in range(n_p):
            j = (i + 1) % n_p
            try:
                f1 = bm.faces.new((edge_v[i], edge_v[j], top_c))
                f2 = bm.faces.new((edge_v[j], edge_v[i], bot_c))
                f1.material_index = 1
                f2.material_index = 1
            except ValueError:
                pass

    # Central crystalline core spike (with faceted profile)
    add_blade_fin([
        (0.000, 0.82), (0.036, 0.95), (0.016, 1.05), (0.032, 1.15),
        (0.000, 1.48), (-0.028, 1.15), (-0.016, 1.05), (-0.036, 0.95),
    ], thick=0.016)
    # Left long sweeping barbed outer flange (exact angular silhouette from Asuka.jpg!)
    add_blade_fin([
        (0.015, 0.84), (0.095, 0.90), (0.128, 1.04), (0.056, 0.96),
        (0.088, 1.14), (0.042, 1.44), (0.024, 1.18), (0.018, 0.95),
    ], thick=0.011)
    # Right asymmetric shorter angular hook-barb flange!
    add_blade_fin([
        (-0.015, 0.84), (-0.088, 0.88), (-0.115, 0.99), (-0.048, 0.95),
        (-0.072, 1.12), (-0.034, 1.36), (-0.020, 1.16), (-0.018, 0.94),
    ], thick=0.011)
    # Lower swept cross-guard barbs
    add_blade_fin([(0.012, 0.83), (0.092, 0.78), (0.056, 0.90), (0.015, 0.89)], thick=0.009)
    add_blade_fin([(-0.012, 0.83), (-0.082, 0.79), (-0.050, 0.90), (-0.015, 0.89)], thick=0.009)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    obj = finalize_bmesh_object(bm, "Asuka_Spear_Longinus", mats, subsurf_render=0)
    return obj


def build_hanzo_katana(grip_p, blade_axis, mats):
    """Builds Hanzo's razor-sharp Shinobi Ninjato / Katana (steel blade, gold tsuba, crimson-wrapped tsuka)."""
    bm = bmesh.new()
    uv = bm.loops.layers.uv.new("UVMap")
    ax = blade_axis.normalized()
    ref = Vector((1, 0, 0)) if abs(ax.x) < 0.8 else Vector((0, 0, 1))
    side = ax.cross(ref).normalized()
    up = side.cross(ax).normalized()
    R_mat = Matrix((side, up, ax)).transposed()

    def to_w(lx, ly, lz):
        return grip_p + R_mat @ Vector((lx, ly, lz))

    # 1. Wrapped Tsuka hilt (-0.18m .. +0.06m)
    hilt_rings = []
    for lz, rx, ry in [(-0.18, 0.013, 0.018), (-0.16, 0.012, 0.017), (0.05, 0.013, 0.018)]:
        r = [bm.verts.new(to_w(math.cos(2 * math.pi * i / 10) * rx, math.sin(2 * math.pi * i / 10) * ry, lz)) for i in range(10)]
        if hilt_rings:
            fs = bridge_rings(bm, hilt_rings[-1], r)
            for f in fs:
                f.material_index = 2
        hilt_rings.append(r)
    _, f0 = cap_ring_grid(bm, hilt_rings[0], to_w(0, 0, -0.19), invert=True)
    _, f1 = cap_ring_grid(bm, hilt_rings[-1], to_w(0, 0, 0.055), invert=False)
    for f in f0 + f1:
        f.material_index = 1

    # 2. Ornate rectangular bronze-gold Shinobi Tsuba guard (+0.055 .. +0.072)
    ts_rings = []
    for lz, rx, ry in [(0.055, 0.036, 0.044), (0.072, 0.036, 0.044)]:
        r = [bm.verts.new(to_w(math.cos(2 * math.pi * i / 12) * rx, math.sin(2 * math.pi * i / 12) * ry, lz)) for i in range(12)]
        if ts_rings:
            fs = bridge_rings(bm, ts_rings[-1], r)
            for f in fs:
                f.material_index = 1
        ts_rings.append(r)
    for r, zc, inv in ((ts_rings[0], 0.054, True), (ts_rings[-1], 0.073, False)):
        _, fc = cap_ring_grid(bm, r, to_w(0, 0, zc), invert=inv)
        for f in fc:
            f.material_index = 1

    # 3. Gently curved razor-sharp katana steel blade (+0.07 .. +0.96m)
    b_rings = []
    n_b = 14
    for k in range(n_b):
        t = k / (n_b - 1)
        lz = lerp(0.07, 0.95, t)
        curve_y = 0.024 * (t ** 2.1)  # subtle authentic katana sori curvature!
        w_b = lerp(0.022, 0.015, t ** 1.4)
        th_b = lerp(0.0055, 0.0028, t)
        # 4-vert diamond-wedge cross section (sharp cutting edge at -Y, thicker mune spine at +Y)
        ring = [
            bm.verts.new(to_w(0.0, curve_y - w_b, lz)),          # razor ha edge
            bm.verts.new(to_w(+th_b, curve_y + w_b * 0.25, lz)), # right shinogi ridge
            bm.verts.new(to_w(0.0, curve_y + w_b * 0.72, lz)),   # mune spine
            bm.verts.new(to_w(-th_b, curve_y + w_b * 0.25, lz)), # left shinogi ridge
        ]
        if b_rings:
            fs = bridge_rings(bm, b_rings[-1], ring)
            for f in fs:
                f.material_index = 0
        b_rings.append(ring)
    _, ftip = cap_ring_grid(bm, b_rings[-1], to_w(0.0, 0.028, 1.02), invert=False)
    for f in ftip:
        f.material_index = 0

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return finalize_bmesh_object(bm, "Hanzo_Katana", mats, subsurf_render=0)


def build_charlotte_rapier(grip_p, blade_axis, mats):
    """Builds Charlotte's French Cup-Hilt Rapier ('La Roche'): ornate silver/gold cup guard + needle diamond blade."""
    bm = bmesh.new()
    uv = bm.loops.layers.uv.new("UVMap")
    ax = blade_axis.normalized()
    ref = Vector((1, 0, 0)) if abs(ax.x) < 0.8 else Vector((0, 0, 1))
    side = ax.cross(ref).normalized()
    up = side.cross(ax).normalized()
    R_mat = Matrix((side, up, ax)).transposed()

    def to_w(lx, ly, lz):
        return grip_p + R_mat @ Vector((lx, ly, lz))

    # 1. Pommel + Wire-wrapped Grip (-0.15 .. +0.05)
    g_rings = []
    for lz, r in [(-0.165, 0.006), (-0.145, 0.020), (-0.115, 0.011), (0.045, 0.012)]:
        ring = [bm.verts.new(to_w(math.cos(2 * math.pi * i / 12) * r, math.sin(2 * math.pi * i / 12) * r, lz)) for i in range(12)]
        if g_rings:
            fs = bridge_rings(bm, g_rings[-1], ring)
            for f in fs:
                f.material_index = 1 if lz < -0.11 else 2
        g_rings.append(ring)
    cap_ring_grid(bm, g_rings[0], to_w(0, 0, -0.175), invert=True)

    # 2. Iconic French Swept Cup-Hilt Guard (+0.015 .. +0.125)
    cup_rings = []
    for lz, r in [(0.012, 0.068), (0.045, 0.064), (0.085, 0.048), (0.118, 0.022), (0.132, 0.012)]:
        ring = [bm.verts.new(to_w(math.cos(2 * math.pi * i / 18) * r, math.sin(2 * math.pi * i / 18) * r, lz)) for i in range(18)]
        if cup_rings:
            fs = bridge_rings(bm, cup_rings[-1], ring)
            for f in fs:
                f.material_index = 1
        cup_rings.append(ring)
    # Crossbar quillons
    for qdir in (-1, 1):
        qr = []
        for qx, r in [(0.02, 0.007), (0.115, 0.005), (0.132, 0.010)]:
            ring = [bm.verts.new(to_w(qdir * qx, math.cos(2 * math.pi * i / 8) * r, 0.085 + math.sin(2 * math.pi * i / 8) * r)) for i in range(8)]
            if qr:
                fs = bridge_rings(bm, qr[-1], ring)
                for f in fs:
                    f.material_index = 1
            qr.append(ring)
        cap_ring_grid(bm, qr[-1], to_w(qdir * 0.140, 0, 0.085), invert=(qdir < 0))

    # 3. Long, slender diamond-profile needle rapier blade (+0.12 .. +1.22m!)
    b_rings = []
    for k in range(12):
        t = k / 11.0
        lz = lerp(0.11, 1.22, t)
        rx = lerp(0.012, 0.0022, t ** 0.9)
        ry = lerp(0.007, 0.0018, t ** 0.9)
        ring = [
            bm.verts.new(to_w(+rx, 0.0, lz)),
            bm.verts.new(to_w(0.0, +ry, lz)),
            bm.verts.new(to_w(-rx, 0.0, lz)),
            bm.verts.new(to_w(0.0, -ry, lz)),
        ]
        if b_rings:
            fs = bridge_rings(bm, b_rings[-1], ring)
            for f in fs:
                f.material_index = 0
        b_rings.append(ring)
    _, ftip = cap_ring_grid(bm, b_rings[-1], to_w(0, 0, 1.26), invert=False)
    for f in ftip:
        f.material_index = 0

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return finalize_bmesh_object(bm, "Charlotte_Rapier", mats, subsurf_render=0)


# ---------------------------------------------------------------------------
# CHARACTER 3 (NEW): ASUKA LANGLEY (Unit-02 Crimson Lance Striker - ref/Asuka.jpg)
# ---------------------------------------------------------------------------
def build_asuka(repo_root):
    clear_scene()
    props = female_proportions(height=1.68, bust=1.06, hip_scale=1.04, heel_h=0.020)
    s = props["s"]
    out_dir = os.path.join(repo_root, "dev_assets", "models", "char3_asuka")
    tex_dir = os.path.join(out_dir, "textures")
    tex = paint_asuka_textures(tex_dir, props)

    # Shaders
    m_outline = make_outline_material("Asuka_Outline", (0.08, 0.015, 0.025, 1.0))
    m_body = make_anime_pbr_toon(
        "Asuka_Plugsuit", albedo_path=tex["body_albedo"], spec_path=tex["body_spec"],
        normal_path=tex["body_normal"], emissive_path=tex["body_emissive"],
        shadow_tint=(0.48, 0.14, 0.24), deep_shadow_tint=(0.28, 0.06, 0.14),
        spec_strength=0.82, spec_roughness=0.11, spec_cut=0.82,
        rim_color=(0.75, 0.25, 0.22), rim_strength=0.42, normal_strength=0.50,
    )
    m_face = make_anime_pbr_toon(
        "Asuka_Face", albedo_path=tex["face_albedo"],
        shadow_tint=(0.82, 0.64, 0.66), deep_shadow_tint=(0.68, 0.46, 0.52),
        spec_strength=0.05, rim_color=(0.55, 0.35, 0.32), rim_strength=0.18, is_skin=True,
    )
    m_hair = make_anime_hair_shader(
        "Asuka_Hair",
        root_col=(0.62, 0.18, 0.03), mid_col=(0.92, 0.36, 0.05), tip_col=(0.76, 0.22, 0.04),
        halo_col=(1.00, 0.74, 0.22), shadow_tint=(0.48, 0.16, 0.16),
    )
    m_cuff = make_anime_pbr_toon(
        "Asuka_Cuff_RedOrange", base_color=(0.88, 0.22, 0.06, 1.0),
        shadow_tint=(0.46, 0.12, 0.18), spec_strength=0.85, spec_roughness=0.16,
        rim_color=(0.90, 0.45, 0.20), rim_strength=0.45,
    )
    m_clip_red = make_anime_pbr_toon(
        "Asuka_Clip_Red", base_color=(0.84, 0.08, 0.07, 1.0),
        shadow_tint=(0.40, 0.06, 0.10), spec_strength=0.90, spec_roughness=0.14, metallic_band=True,
    )
    m_clip_dark = make_anime_pbr_toon(
        "Asuka_Clip_Dark", base_color=(0.14, 0.16, 0.20, 1.0),
        shadow_tint=(0.06, 0.08, 0.12), spec_strength=0.75, metallic_band=True,
    )
    m_spear_shaft = make_anime_pbr_toon(
        "Asuka_Longinus_Shaft", base_color=(0.76, 0.07, 0.07, 1.0),
        shadow_tint=(0.34, 0.04, 0.08), spec_strength=0.92, spec_roughness=0.14,
        rim_color=(1.0, 0.35, 0.25), rim_strength=0.55, metallic_band=True,
    )
    m_spear_blade = make_anime_pbr_toon(
        "Asuka_Longinus_Blade", base_color=(0.92, 0.10, 0.09, 1.0),
        shadow_tint=(0.42, 0.05, 0.10), spec_strength=1.05, spec_roughness=0.10, spec_cut=0.68,
        rim_color=(1.0, 0.65, 0.38), rim_strength=0.65, metallic_band=True,
    )

    # 1. Build Seamless Watertight Anatomical Body + Face
    body, joints = build_anatomical_body("Asuka_Body", props, is_hooded=False, heel_style="plugsuit", arm_drop_deg=50.0)
    body.data.materials.append(m_body)
    body.data.materials.append(m_face)
    attach_thin_outline(body, m_outline, thickness=0.0020)

    # 2. Define Verlet Secondary Hair Chains (twin high side ponytails + 3 cascading back hair locks!)
    z_hd = props["z_eye"] + 0.055 * s
    chains = {
        "HairPonyL": {
            "parent": "Head", "stiff": 0.16, "damp": 0.90,
            "pts": [
                ( 0.082 * s,  0.025 * s, z_hd + 0.045 * s),
                ( 0.132 * s,  0.048 * s, z_hd + 0.022 * s),
                ( 0.154 * s,  0.068 * s, z_hd - 0.055 * s),
                ( 0.158 * s,  0.080 * s, z_hd - 0.145 * s),
                ( 0.150 * s,  0.088 * s, z_hd - 0.240 * s),
                ( 0.138 * s,  0.094 * s, z_hd - 0.325 * s),
                ( 0.125 * s,  0.098 * s, z_hd - 0.400 * s),
            ],
        },
        "HairPonyR": {
            "parent": "Head", "stiff": 0.16, "damp": 0.90,
            "pts": [
                (-0.082 * s,  0.025 * s, z_hd + 0.045 * s),
                (-0.132 * s,  0.048 * s, z_hd + 0.022 * s),
                (-0.154 * s,  0.068 * s, z_hd - 0.055 * s),
                (-0.158 * s,  0.080 * s, z_hd - 0.145 * s),
                (-0.150 * s,  0.088 * s, z_hd - 0.240 * s),
                (-0.138 * s,  0.094 * s, z_hd - 0.325 * s),
                (-0.125 * s,  0.098 * s, z_hd - 0.400 * s),
            ],
        },
        "HairBackL": {
            "parent": "Head", "stiff": 0.20, "damp": 0.91,
            "pts": [
                ( 0.052 * s,  0.088 * s, z_hd - 0.010 * s),
                ( 0.066 * s,  0.104 * s, z_hd - 0.100 * s),
                ( 0.072 * s,  0.112 * s, z_hd - 0.195 * s),
                ( 0.070 * s,  0.116 * s, z_hd - 0.290 * s),
                ( 0.064 * s,  0.118 * s, z_hd - 0.375 * s),
            ],
        },
        "HairBackC": {
            "parent": "Head", "stiff": 0.20, "damp": 0.91,
            "pts": [
                ( 0.000 * s,  0.096 * s, z_hd - 0.005 * s),
                ( 0.000 * s,  0.112 * s, z_hd - 0.105 * s),
                ( 0.000 * s,  0.118 * s, z_hd - 0.210 * s),
                ( 0.000 * s,  0.122 * s, z_hd - 0.315 * s),
                ( 0.000 * s,  0.124 * s, z_hd - 0.415 * s),
            ],
        },
        "HairBackR": {
            "parent": "Head", "stiff": 0.20, "damp": 0.91,
            "pts": [
                (-0.052 * s,  0.088 * s, z_hd - 0.010 * s),
                (-0.066 * s,  0.104 * s, z_hd - 0.100 * s),
                (-0.072 * s,  0.112 * s, z_hd - 0.195 * s),
                (-0.070 * s,  0.116 * s, z_hd - 0.290 * s),
                (-0.064 * s,  0.118 * s, z_hd - 0.375 * s),
            ],
        },
    }

    # Build Armature
    arm_obj, grip_p, blade_axis = build_core_armature("char3_asuka_Armature", props, joints, chains, weapon_len=1.42)
    bind_body_analytical(body, arm_obj, props)

    # 3. Build Sculpted Layered Ginger-Orange Anime Hair (Crown + Bangs + Side Locks + Twin Ponytails + Back!)
    z_top = props["z_head_top"]
    z_eye = props["z_eye"]

    # 3a. Crown Hair Cap + Sculpted Forehead Bangs + Cheek-Framing Side Locks (rigid to Head!)
    bm_hb = bmesh.new()
    uv_hb = bm_hb.loops.layers.uv.new("UVMap")
    # Smooth volumetric crown cap hugging the upper/back cranium
    crown_slices = [
        ((0.0, 0.008 * s, z_top + 0.016 * s), 0.048 * s, 0.058 * s, None, 2.0),
        ((0.0, 0.008 * s, z_top - 0.012 * s), 0.082 * s, 0.098 * s, None, 2.0),
        ((0.0, 0.014 * s, z_top - 0.062 * s), 0.088 * s, 0.105 * s, None, 2.0),
        ((0.0, 0.032 * s, z_eye - 0.005 * s), 0.084 * s, 0.088 * s, None, 2.0),
        ((0.0, 0.048 * s, z_eye - 0.055 * s), 0.072 * s, 0.068 * s, None, 2.0),
    ]
    add_lofted_shell(bm_hb, uv_hb, crown_slices, n_seg=22, closed_ends=True, v_range=(0.02, 0.42))

    # Feathered Forehead Bangs (9 crisp tapered anime hair ribbons parting slightly over her bright blue eyes!)
    bang_specs = [
        # (x_root, x_tip, z_tip, y_bulge, w_base, thick) - parted cleanly at brows so eyes shine!
        (-0.068, -0.084, z_eye - 0.068, -0.092, 0.024, 0.013),
        (-0.048, -0.062, z_eye + 0.014, -0.099, 0.021, 0.012),
        (-0.026, -0.036, z_eye + 0.024, -0.102, 0.018, 0.011),
        (-0.008, -0.014, z_eye + 0.016, -0.104, 0.016, 0.010),
        ( 0.006,  0.002, z_eye + 0.020, -0.105, 0.015, 0.010),
        ( 0.022,  0.032, z_eye + 0.026, -0.102, 0.018, 0.011),
        ( 0.046,  0.060, z_eye + 0.014, -0.099, 0.021, 0.012),
        ( 0.068,  0.084, z_eye - 0.072, -0.092, 0.024, 0.013),
    ]
    for (xr, xt, zt, yb, wb, th) in bang_specs:
        pts = [
            (xr * 0.45 * s, -0.018 * s, z_top + 0.012 * s),
            (xr * 0.85 * s, yb * 0.72 * s, z_top - 0.020 * s),
            (lerp(xr, xt, 0.48) * s, yb * s, lerp(z_top - 0.040 * s, zt, 0.42)),
            (lerp(xr, xt, 0.82) * s, (yb + 0.006) * s, lerp(z_top - 0.040 * s, zt, 0.78)),
            (xt * s, (yb + 0.014) * s, zt),
        ]
        add_hair_ribbon(bm_hb, uv_hb, pts, [wb * 0.75 * s, wb * s, wb * 0.88 * s, wb * 0.48 * s, 0.003 * s],
                        [th * 0.8 * s, th * s, th * 0.9 * s, th * 0.55 * s, 0.002 * s])

    # Long cheek-framing temple locks sweeping down past collarbone (matching Asuka.jpg!)
    for side in (-1, 1):
        for off_idx, (xo, yo, zt, w0) in enumerate([
            (0.078, -0.044, z_eye - 0.215 * s, 0.022),
            (0.086, -0.012, z_eye - 0.255 * s, 0.024),
        ]):
            pts = [
                (side * 0.055 * s, yo * 0.3 * s, z_top - 0.012 * s),
                (side * (xo + 0.008) * s, yo * s, z_eye + 0.022 * s),
                (side * (xo + 0.014) * s, (yo - 0.004) * s, z_eye - 0.055 * s),
                (side * (xo + 0.006) * s, (yo + 0.004) * s, lerp(z_eye - 0.055 * s, zt, 0.55)),
                (side * (xo - 0.006) * s, (yo + 0.010) * s, zt),
            ]
            add_hair_ribbon(bm_hb, uv_hb, pts, [w0 * 0.8 * s, w0 * s, w0 * 0.9 * s, w0 * 0.55 * s, 0.003 * s],
                            [0.010 * s, 0.012 * s, 0.010 * s, 0.006 * s, 0.002 * s])

    hair_base = finalize_bmesh_object(bm_hb, "Asuka_Hair_Bangs", [m_hair], subsurf_render=1)
    attach_thin_outline(hair_base, m_outline, thickness=0.0018)
    bind_rigid(hair_base, arm_obj, "Head")

    # 3b. Twin Lush High Side Ponytails (multi-ribbon layered locks per ponytail, Verlet rigged!)
    for side, cname in ((1, "HairPonyL"), (-1, "HairPonyR")):
        bm_p = bmesh.new()
        uv_p = bm_p.loops.layers.uv.new("UVMap")
        cpts = chains[cname]["pts"]
        # 5 layered pointed locks fanning gracefully from each A10 clip!
        lock_offsets = [
            ( 0.000,  0.000, 1.00, 0.044, 0.022),  # lush central core volume
            ( 0.014, -0.010, 0.90, 0.034, 0.016),  # tight overlapping outer lock
            (-0.012, -0.012, 0.84, 0.032, 0.015),  # tight overlapping front lock
            ( 0.010,  0.014, 0.95, 0.036, 0.018),  # tight overlapping back lock
            ( 0.028,  0.004, 0.44, 0.022, 0.012),  # dynamic upper anime flare tuft (Asuka.jpg!)
            ( 0.024, -0.004, 0.62, 0.020, 0.011),  # mid-side layered flick
        ]
        for (ox, oy, lscale, wb, th) in lock_offsets:
            pts = []
            ws = []
            ths = []
            for k, p in enumerate(cpts):
                t = k / (len(cpts) - 1)
                if t > lscale + 0.12:
                    continue
                u = min(1.0, t / lscale)
                flare = math.sin(min(1.0, u * 1.4) * math.pi * 0.72)
                px = p[0] + side * ox * s * (0.22 + 0.72 * flare)
                py = p[1] + oy * s * (0.22 + 0.68 * flare)
                pz = lerp(cpts[0][2], p[2], lscale) + (0.028 * s if lscale < 0.6 else 0.0) * flare
                pts.append((px, py, pz))
                w_k = wb * s * (0.42 if k == 0 else (1.12 if k == 1 else max(0.08, 1.0 - 0.86 * (u ** 1.4))))
                ws.append(w_k)
                ths.append(th * s * (0.55 if k == 0 else max(0.15, 1.0 - 0.78 * u)))
            if len(pts) >= 3:
                add_hair_ribbon(bm_p, uv_p, pts, ws, ths)
        pony_obj = finalize_bmesh_object(bm_p, f"Asuka_{cname}", [m_hair], subsurf_render=1)
        attach_thin_outline(pony_obj, m_outline, thickness=0.0018)
        bind_chain_mesh(pony_obj, arm_obj, cname, "Head", len(cpts) - 1, root_anchor_dist=0.035 * s)

    # 3c. Cascading Layered Back Hair Mane (9 layered ribbons following HairBackL/C/R Verlet chains!)
    bm_bk = bmesh.new()
    uv_bk = bm_bk.loops.layers.uv.new("UVMap")
    for idx_b, x_frac in enumerate(np.linspace(-1.0, 1.0, 9)):
        # Pick closest chain guide and interpolate smoothly
        c_key = "HairBackL" if x_frac > 0.35 else ("HairBackR" if x_frac < -0.35 else "HairBackC")
        cpts = chains[c_key]["pts"]
        len_mul = 1.02 - 0.18 * (x_frac ** 2) + (0.05 if idx_b % 2 == 0 else -0.04)
        pts = []
        ws, ths = [], []
        for k, p in enumerate(cpts):
            t = k / (len(cpts) - 1)
            px = x_frac * (0.072 + 0.032 * t) * s
            py = p[1] - 0.022 * (x_frac ** 2) * s + (0.008 * s if idx_b % 2 == 0 else -0.004 * s) * t
            pz = lerp(z_top - 0.030 * s, cpts[-1][2], t * len_mul)
            pts.append((px, py, pz))
            ws.append((0.028 if k < 3 else 0.018 * (1.0 - 0.75 * t)) * s)
            ths.append((0.013 * (1.0 - 0.65 * t)) * s)
        add_hair_ribbon(bm_bk, uv_bk, pts, ws, ths)
    hair_back = finalize_bmesh_object(bm_bk, "Asuka_Hair_Back", [m_hair], subsurf_render=1)
    attach_thin_outline(hair_back, m_outline, thickness=0.0018)
    bind_multi_chain_mesh(hair_back, arm_obj, [("HairBackL", 4), ("HairBackC", 4), ("HairBackR", 4)], "Head", anchor_z=z_hd + 0.01 * s)

    # 4. Iconic 3D Modeled Plugsuit Accessories:
    # 4a. Twin Crimson/Gunmetal A10 Neural Interface Hairclips!
    bm_cl = bmesh.new()
    uv_cl = bm_cl.loops.layers.uv.new("UVMap")
    for side in (-1, 1):
        cx, cy, cz = side * 0.078 * s, 0.014 * s, z_top - 0.014 * s
        rot_c = (math.radians(-12), math.radians(side * 34), math.radians(side * -14))
        add_lofted_shell(bm_cl, uv_cl, [
            ((cx, cy, cz - 0.014 * s), 0.014 * s, 0.020 * s, rot_c, 4.0),
            ((cx + side * 0.010 * s, cy, cz + 0.012 * s), 0.018 * s, 0.024 * s, rot_c, 4.0),
            ((cx + side * 0.014 * s, cy, cz + 0.022 * s), 0.010 * s, 0.014 * s, rot_c, 4.0),
        ], n_seg=10, closed_ends=True, mat_idx=0)
        # Inner dark interface cap
        add_lofted_shell(bm_cl, uv_cl, [
            ((cx + side * 0.006 * s, cy - 0.008 * s, cz + 0.002 * s), 0.007 * s, 0.010 * s, rot_c, 3.0),
            ((cx + side * 0.012 * s, cy - 0.010 * s, cz + 0.012 * s), 0.007 * s, 0.010 * s, rot_c, 3.0),
        ], n_seg=8, closed_ends=True, mat_idx=1)
    clips_obj = finalize_bmesh_object(bm_cl, "Asuka_A10_Clips", [m_clip_red, m_clip_dark], subsurf_render=0)
    attach_thin_outline(clips_obj, m_outline, thickness=0.0016)
    bind_rigid(clips_obj, arm_obj, "Head")

    # 4b. Flared Crimson-Orange Circular Plugsuit Wrist Cuff Rings (exact match to Asuka.jpg!)
    for side, sfx in ((1, "L"), (-1, "R")):
        wr = joints[f"wr_{sfx.lower()}"]
        el = joints[f"el_{sfx.lower()}"]
        ax = (wr - el).normalized()
        q = Vector((0, 0, 1)).rotation_difference(ax).to_euler("XYZ")
        bm_w = bmesh.new()
        uv_w = bm_w.loops.layers.uv.new("UVMap")
        c0 = wr - ax * (0.028 * s)
        add_lofted_shell(bm_w, uv_w, [
            (c0 - ax * (0.008 * s), 0.032 * s, 0.028 * s, q, 2.2),
            (c0,                    0.048 * s, 0.044 * s, q, 2.4),
            (c0 + ax * (0.016 * s), 0.048 * s, 0.044 * s, q, 2.4),
            (c0 + ax * (0.022 * s), 0.032 * s, 0.028 * s, q, 2.2),
        ], n_seg=18, closed_ends=True, mat_idx=0)
        cuff_obj = finalize_bmesh_object(bm_w, f"Asuka_WristCuff_{sfx}", [m_cuff], subsurf_render=1)
        attach_thin_outline(cuff_obj, m_outline, thickness=0.0016)
        bind_rigid(cuff_obj, arm_obj, f"Forearm_{sfx}")

    # 5. Crimson Spear of Longinus (Weapon_R)
    spear = build_asuka_longinus_spear(grip_p, blade_axis, [m_spear_shaft, m_spear_blade])
    attach_thin_outline(spear, m_outline, thickness=0.0018)
    bind_rigid(spear, arm_obj, "Weapon_R")

    export_character_assets(repo_root, "char3_asuka", arm_obj, props, chains)
    return out_dir


# ---------------------------------------------------------------------------
# CHARACTER 1 (UPGRADED): HANZO HATTORI (faithful to ref/char1.png!)
# ---------------------------------------------------------------------------
def build_hanzo(repo_root):
    clear_scene()
    props = male_proportions(height=1.76)
    s = props["s"]
    out_dir = os.path.join(repo_root, "dev_assets", "models", "char1_hanzo")
    tex_dir = os.path.join(out_dir, "textures")
    tex = paint_hanzo_textures(tex_dir, props)

    m_outline = make_outline_material("Hanzo_Outline", (0.04, 0.05, 0.06, 1.0))
    m_body = make_anime_pbr_toon(
        "Hanzo_ShinobiGi", albedo_path=tex["body_albedo"], spec_path=tex["body_spec"],
        normal_path=tex["body_normal"],
        shadow_tint=(0.30, 0.38, 0.48), deep_shadow_tint=(0.14, 0.20, 0.28),
        spec_strength=0.45, spec_roughness=0.28, rim_color=(0.32, 0.56, 0.62), rim_strength=0.35,
    )
    m_face = make_anime_pbr_toon(
        "Hanzo_HoodFace", albedo_path=tex["face_albedo"],
        shadow_tint=(0.40, 0.44, 0.52), deep_shadow_tint=(0.22, 0.26, 0.34),
        spec_strength=0.12, rim_color=(0.30, 0.50, 0.56), rim_strength=0.25,
    )
    m_teal_armor = make_anime_pbr_toon(
        "Hanzo_TealPauldron", base_color=(0.12, 0.28, 0.29, 1.0),
        shadow_tint=(0.24, 0.32, 0.44), deep_shadow_tint=(0.10, 0.16, 0.24),
        spec_strength=0.88, spec_roughness=0.16, spec_cut=0.72,
        rim_color=(0.45, 0.72, 0.74), rim_strength=0.45, metallic_band=True,
    )
    m_gold = make_anime_pbr_toon(
        "Hanzo_BronzeGold", base_color=(0.76, 0.50, 0.10, 1.0),
        shadow_tint=(0.48, 0.32, 0.18), deep_shadow_tint=(0.28, 0.16, 0.10),
        spec_strength=0.95, spec_roughness=0.15, spec_cut=0.70,
        rim_color=(1.0, 0.85, 0.45), rim_strength=0.48, metallic_band=True,
    )
    m_scarf = make_anime_pbr_toon(
        "Hanzo_CrimsonScarf", base_color=(0.56, 0.03, 0.05, 1.0),
        shadow_tint=(0.28, 0.02, 0.08), deep_shadow_tint=(0.14, 0.01, 0.05),
        spec_strength=0.08, spec_roughness=0.65, rim_color=(0.55, 0.08, 0.10), rim_strength=0.24,
    )
    m_steel = make_anime_pbr_toon(
        "Hanzo_KatanaSteel", base_color=(0.82, 0.86, 0.92, 1.0),
        shadow_tint=(0.40, 0.46, 0.60), spec_strength=1.1, spec_roughness=0.09,
        rim_color=(0.85, 0.94, 1.0), rim_strength=0.60, metallic_band=True,
    )
    m_tsuka = make_anime_pbr_toon(
        "Hanzo_TsukaDark", base_color=(0.14, 0.10, 0.12, 1.0),
        shadow_tint=(0.06, 0.04, 0.08), spec_strength=0.25,
    )

    body, joints = build_anatomical_body("Hanzo_Body", props, is_hooded=True, heel_style="flat", arm_drop_deg=44.0)
    body.data.materials.append(m_body)
    body.data.materials.append(m_face)
    attach_thin_outline(body, m_outline, thickness=0.0022)

    # Secondary Physics Chains (broad fluttering split-tail crimson shinobi scarf + waist obi ribbons!)
    z_nk = props["z_neck_base"]
    chains = {
        "ScarfL": {
            "parent": "Chest", "stiff": 0.14, "damp": 0.89,
            "pts": [
                ( 0.055 * s, 0.110 * s, z_nk - 0.025 * s),
                ( 0.082 * s, 0.158 * s, z_nk - 0.145 * s),
                ( 0.096 * s, 0.195 * s, z_nk - 0.295 * s),
                ( 0.105 * s, 0.224 * s, z_nk - 0.455 * s),
                ( 0.112 * s, 0.246 * s, z_nk - 0.615 * s),
                ( 0.116 * s, 0.264 * s, z_nk - 0.765 * s),
            ],
        },
        "ScarfR": {
            "parent": "Chest", "stiff": 0.14, "damp": 0.89,
            "pts": [
                (-0.055 * s, 0.110 * s, z_nk - 0.025 * s),
                (-0.082 * s, 0.158 * s, z_nk - 0.145 * s),
                (-0.096 * s, 0.195 * s, z_nk - 0.295 * s),
                (-0.105 * s, 0.224 * s, z_nk - 0.455 * s),
                (-0.112 * s, 0.246 * s, z_nk - 0.615 * s),
                (-0.116 * s, 0.264 * s, z_nk - 0.765 * s),
            ],
        },
        "SashL": {
            "parent": "Pelvis", "stiff": 0.20, "damp": 0.90,
            "pts": [
                ( 0.085 * s, 0.118 * s, props["z_pelvis"] + 0.065 * s),
                ( 0.098 * s, 0.140 * s, props["z_pelvis"] - 0.055 * s),
                ( 0.106 * s, 0.152 * s, props["z_pelvis"] - 0.185 * s),
                ( 0.110 * s, 0.160 * s, props["z_pelvis"] - 0.305 * s),
            ],
        },
        "SashR": {
            "parent": "Pelvis", "stiff": 0.20, "damp": 0.90,
            "pts": [
                (-0.085 * s, 0.118 * s, props["z_pelvis"] + 0.065 * s),
                (-0.098 * s, 0.140 * s, props["z_pelvis"] - 0.055 * s),
                (-0.106 * s, 0.152 * s, props["z_pelvis"] - 0.185 * s),
                (-0.110 * s, 0.160 * s, props["z_pelvis"] - 0.305 * s),
            ],
        },
    }

    arm_obj, grip_p, blade_axis = build_core_armature("char1_hanzo_Armature", props, joints, chains, weapon_len=1.02)
    bind_body_analytical(body, arm_obj, props)

    # 1. Iconic Riveted Bronze-Gold Headband ('Hachi-gane') + Swept Curved Temple Horns (from char1_ref_bottom.png!)
    bm_hb = bmesh.new()
    uv_hb = bm_hb.loops.layers.uv.new("UVMap")
    z_brow = props["z_eye"] + 0.028 * s
    # Curved contoured forehead plate + wraparound metallic band
    add_lofted_shell(bm_hb, uv_hb, [
        ((0.0, -0.004 * s, z_brow - 0.012 * s), 0.088 * s, 0.106 * s, None, 2.2),
        ((0.0, -0.008 * s, z_brow + 0.004 * s), 0.091 * s, 0.109 * s, None, 2.2),
        ((0.0, -0.004 * s, z_brow + 0.018 * s), 0.086 * s, 0.103 * s, None, 2.2),
    ], n_seg=22, closed_ends=True, mat_idx=0)
    # Swept curved metallic temple blade-horns on both sides of Hanzo's hood (signature Samurai Shodown silhouette!)
    for side in (-1, 1):
        h_pts = [
            (side * 0.080 * s, -0.032 * s, z_brow + 0.004 * s),
            (side * 0.102 * s,  0.004 * s, z_brow + 0.016 * s),
            (side * 0.118 * s,  0.055 * s, z_brow + 0.022 * s),
            (side * 0.112 * s,  0.112 * s, z_brow + 0.012 * s),
        ]
        add_hair_ribbon(bm_hb, uv_hb, h_pts, [0.014 * s, 0.016 * s, 0.012 * s, 0.003 * s],
                        [0.007 * s, 0.008 * s, 0.006 * s, 0.002 * s])
    hband = finalize_bmesh_object(bm_hb, "Hanzo_Hachigane", [m_gold], subsurf_render=1)
    attach_thin_outline(hband, m_outline, thickness=0.0018)
    bind_rigid(hband, arm_obj, "Head")

    # 2. Sleek Layered Crimson Draped Shinobi Neck-Scarf Collar (Chest) + Twin Fluttering Scarf Tails (ScarfL/R)!
    bm_nc = bmesh.new()
    uv_nc = bm_nc.loops.layers.uv.new("UVMap")
    # Layered wrapped shinobi scarf folds hugging neck & collarbone!
    add_lofted_shell(bm_nc, uv_nc, [
        ((0.0, 0.008 * s, z_nk - 0.068 * s), 0.162 * s, 0.120 * s, None, 2.4),
        ((0.0, 0.004 * s, z_nk - 0.036 * s), 0.172 * s, 0.126 * s, None, 2.3),
        ((0.0, 0.008 * s, z_nk - 0.012 * s), 0.140 * s, 0.112 * s, None, 2.2),
        ((0.0, 0.002 * s, z_nk + 0.016 * s), 0.132 * s, 0.112 * s, None, 2.1),
        ((0.0, 0.004 * s, z_nk + 0.044 * s), 0.106 * s, 0.098 * s, None, 2.0),
        ((0.0, 0.004 * s, z_nk + 0.062 * s), 0.076 * s, 0.080 * s, None, 2.0),
    ], n_seg=24, closed_ends=True, mat_idx=0)
    neck_scarf = finalize_bmesh_object(bm_nc, "Hanzo_ScarfCollar", [m_scarf], subsurf_render=1)
    attach_thin_outline(neck_scarf, m_outline, thickness=0.0020)
    bind_rigid(neck_scarf, arm_obj, "Chest")

    for cname, w0, w1 in (("ScarfL", 0.072, 0.115), ("ScarfR", 0.072, 0.115)):
        bm_sc = bmesh.new()
        uv_sc = bm_sc.loops.layers.uv.new("UVMap")
        cpts = chains[cname]["pts"]
        ws = [lerp(w0, w1, i / (len(cpts) - 1)) * s for i in range(len(cpts))]
        add_cloth_panel(bm_sc, uv_sc, cpts, ws, thickness=0.008 * s, mat_idx=0, curl_rad=0.016 * s)
        sc_obj = finalize_bmesh_object(bm_sc, f"Hanzo_{cname}", [m_scarf], subsurf_render=1)
        attach_thin_outline(sc_obj, m_outline, thickness=0.0018)
        bind_chain_mesh(sc_obj, arm_obj, cname, "Chest", len(cpts) - 1, root_anchor_dist=0.055 * s)

    for cname in ("SashL", "SashR"):
        bm_sa = bmesh.new()
        uv_sa = bm_sa.loops.layers.uv.new("UVMap")
        cpts = chains[cname]["pts"]
        ws = [lerp(0.032, 0.044, i / (len(cpts) - 1)) * s for i in range(len(cpts))]
        add_cloth_panel(bm_sa, uv_sa, cpts, ws, thickness=0.006 * s, mat_idx=0, curl_rad=0.006 * s)
        sa_obj = finalize_bmesh_object(bm_sa, f"Hanzo_{cname}", [m_scarf], subsurf_render=1)
        attach_thin_outline(sa_obj, m_outline, thickness=0.0016)
        bind_chain_mesh(sa_obj, arm_obj, cname, "Pelvis", len(cpts) - 1, root_anchor_dist=0.04 * s)

    # 3. Sculpted Dark-Teal Dome Shoulder Pauldrons with Twin Brass Dome Rivets (char1_ref_bottom.png!)
    for side, sfx in ((1, "L"), (-1, "R")):
        sh = joints[f"sh_{sfx.lower()}"]
        el = joints[f"el_{sfx.lower()}"]
        ax = (el - sh).normalized()
        # Orient dome axis cleanly from top-inner shoulder down along upper arm!
        dome_ax = (ax * 0.72 + Vector((side * 0.25, 0.0, -0.65))).normalized()
        q = Vector((0, 0, -1)).rotation_difference(dome_ax).to_euler("XYZ")
        bm_p = bmesh.new()
        uv_p = bm_p.loops.layers.uv.new("UVMap")
        pc = sh + Vector((side * 0.008 * s, 0.0, 0.016 * s))
        # Curved samurai dome pauldron hugging the deltoid cleanly (char1_ref_bottom.png!)
        add_lofted_shell(bm_p, uv_p, [
            (pc - dome_ax * (0.058 * s), 0.036 * s, 0.044 * s, q, 2.0),
            (pc - dome_ax * (0.032 * s), 0.082 * s, 0.088 * s, q, 2.1),
            (pc + dome_ax * (0.022 * s), 0.098 * s, 0.102 * s, q, 2.2),
            (pc + dome_ax * (0.082 * s), 0.092 * s, 0.096 * s, q, 2.3),
            (pc + dome_ax * (0.118 * s), 0.080 * s, 0.084 * s, q, 2.3),
        ], n_seg=20, closed_ends=True, mat_idx=0)
        # Bronze-gold lower trim rim along the sleeve opening
        add_lofted_shell(bm_p, uv_p, [
            (pc + dome_ax * (0.108 * s), 0.086 * s, 0.090 * s, q, 2.3),
            (pc + dome_ax * (0.126 * s), 0.080 * s, 0.084 * s, q, 2.3),
        ], n_seg=20, closed_ends=True, mat_idx=1)
        # Twin signature brass dome rivets on front & outer pauldron (char1_ref_bottom.png!)
        for r_off in (dome_ax * (0.055 * s) + Vector((side * 0.035 * s, -0.076 * s, 0.0)),
                      dome_ax * (0.055 * s) + Vector((side * 0.080 * s,  0.018 * s, 0.0))):
            bmesh.ops.create_uvsphere(bm_p, u_segments=10, v_segments=8, radius=0.016 * s,
                                      matrix=Matrix.Translation(pc + r_off))
            for f in bm_p.faces[-80:]:
                if (f.calc_center_median() - (pc + r_off)).length < 0.022 * s:
                    f.material_index = 1
        p_obj = finalize_bmesh_object(bm_p, f"Hanzo_Pauldron_{sfx}", [m_teal_armor, m_gold], subsurf_render=1)
        attach_thin_outline(p_obj, m_outline, thickness=0.0020)
        bind_rigid(p_obj, arm_obj, f"UpperArm_{sfx}")

        # 4. Sleek Sculpted Bronze-Gold Forearm Bracers ('Kote') — fitted closely to forearm!
        wr = joints[f"wr_{sfx.lower()}"]
        ax_f = (wr - el).normalized()
        qf = Vector((0, 0, 1)).rotation_difference(ax_f).to_euler("XYZ")
        bm_br = bmesh.new()
        uv_br = bm_br.loops.layers.uv.new("UVMap")
        add_lofted_shell(bm_br, uv_br, [
            (el + ax_f * (0.045 * s), 0.056 * s, 0.054 * s, qf, 2.5),
            (el + ax_f * (0.125 * s), 0.052 * s, 0.048 * s, qf, 2.5),
            (wr - ax_f * (0.028 * s), 0.046 * s, 0.040 * s, qf, 2.5),
            (wr - ax_f * (0.004 * s), 0.050 * s, 0.044 * s, qf, 2.6),
        ], n_seg=16, closed_ends=True, mat_idx=0)
        br_obj = finalize_bmesh_object(bm_br, f"Hanzo_Bracer_{sfx}", [m_gold], subsurf_render=1)
        attach_thin_outline(br_obj, m_outline, thickness=0.0018)
        bind_rigid(br_obj, arm_obj, f"Forearm_{sfx}")

        # 5. Sculpted Bronze-Gold Shin Greaves ('Suneate') + Contoured Knee Guard (NO goofy round knee balls!)
        ax_x = side * props["ankle_x"]
        bm_gr = bmesh.new()
        uv_gr = bm_gr.loops.layers.uv.new("UVMap")
        add_lofted_shell(bm_gr, uv_gr, [
            ((ax_x,  0.002 * s, 0.115 * s), 0.046 * s, 0.052 * s, None, 2.4),
            ((ax_x,  0.008 * s, 0.225 * s), 0.056 * s, 0.062 * s, None, 2.4),
            ((ax_x,  0.010 * s, 0.345 * s), 0.066 * s, 0.076 * s, None, 2.4),
            ((ax_x, -0.002 * s, 0.448 * s), 0.062 * s, 0.066 * s, None, 2.4),
            ((ax_x, -0.016 * s, 0.505 * s), 0.054 * s, 0.054 * s, None, 2.6),  # crisp shield-shaped knee guard!
        ], n_seg=16, closed_ends=True, mat_idx=0)
        gr_obj = finalize_bmesh_object(bm_gr, f"Hanzo_Greave_{sfx}", [m_gold], subsurf_render=1)
        attach_thin_outline(gr_obj, m_outline, thickness=0.0018)
        bind_rigid(gr_obj, arm_obj, f"Shin_{sfx}")

    # 6. Back Scabbard ('Saya') strapped diagonally across Hanzo's back (signature Samurai Shodown silhouette!)
    bm_sy = bmesh.new()
    uv_sy = bm_sy.loops.layers.uv.new("UVMap")
    s_bot = Vector(( 0.155 * s, 0.145 * s, 0.960 * s))
    s_top = Vector((-0.145 * s, 0.135 * s, 1.565 * s))
    s_ax = (s_top - s_bot).normalized()
    qs = Vector((0, 0, 1)).rotation_difference(s_ax).to_euler("XYZ")
    add_lofted_shell(bm_sy, uv_sy, [
        (s_bot,                   0.015 * s, 0.024 * s, qs, 2.6),
        (lerp(s_bot, s_top, 0.8), 0.016 * s, 0.025 * s, qs, 2.6),
        (s_top,                   0.018 * s, 0.027 * s, qs, 2.6),
    ], n_seg=12, closed_ends=True, mat_idx=0)
    # Gold fittings along scabbard
    for ft in (0.04, 0.52, 0.96):
        cp = lerp(s_bot, s_top, ft)
        add_lofted_shell(bm_sy, uv_sy, [
            (cp - s_ax * 0.018 * s, 0.019 * s, 0.028 * s, qs, 2.6),
            (cp + s_ax * 0.018 * s, 0.019 * s, 0.028 * s, qs, 2.6),
        ], n_seg=12, closed_ends=True, mat_idx=1)
    saya = finalize_bmesh_object(bm_sy, "Hanzo_Scabbard", [m_tsuka, m_gold], subsurf_render=0)
    attach_thin_outline(saya, m_outline, thickness=0.0018)
    bind_rigid(saya, arm_obj, "Chest")

    # 7. Katana (Weapon_R)
    katana = build_hanzo_katana(grip_p, blade_axis, [m_steel, m_gold, m_tsuka])
    attach_thin_outline(katana, m_outline, thickness=0.0016)
    bind_rigid(katana, arm_obj, "Weapon_R")

    export_character_assets(repo_root, "char1_hanzo", arm_obj, props, chains)
    return out_dir


# ---------------------------------------------------------------------------
# CHARACTER 2 (UPGRADED): CHARLOTTE (faithful to ref/char2.png!)
# ---------------------------------------------------------------------------
def build_charlotte(repo_root):
    clear_scene()
    props = female_proportions(height=1.72, bust=1.00, hip_scale=1.00, heel_h=0.050)
    s = props["s"]
    out_dir = os.path.join(repo_root, "dev_assets", "models", "char2_charlotte")
    tex_dir = os.path.join(out_dir, "textures")
    tex = paint_charlotte_textures(tex_dir, props)

    m_outline = make_outline_material("Charlotte_Outline", (0.05, 0.06, 0.12, 1.0))
    m_body = make_anime_pbr_toon(
        "Charlotte_BodyArmor", albedo_path=tex["body_albedo"], spec_path=tex["body_spec"],
        normal_path=tex["body_normal"],
        shadow_tint=(0.36, 0.44, 0.64), deep_shadow_tint=(0.18, 0.24, 0.42),
        spec_strength=0.82, spec_roughness=0.16, rim_color=(0.65, 0.78, 1.0), rim_strength=0.45,
        metallic_band=True,
    )
    m_face = make_anime_pbr_toon(
        "Charlotte_Face", albedo_path=tex["face_albedo"],
        shadow_tint=(0.82, 0.68, 0.72), deep_shadow_tint=(0.66, 0.50, 0.58),
        spec_strength=0.05, rim_color=(0.62, 0.58, 0.72), rim_strength=0.20, is_skin=True,
    )
    m_steel = make_anime_pbr_toon(
        "Charlotte_PlateSteel", base_color=(0.64, 0.72, 0.86, 1.0),
        shadow_tint=(0.28, 0.36, 0.58), deep_shadow_tint=(0.14, 0.20, 0.38),
        spec_strength=1.02, spec_roughness=0.12, spec_cut=0.70,
        rim_color=(0.78, 0.88, 1.0), rim_strength=0.55, metallic_band=True,
    )
    m_steel_dark = make_anime_pbr_toon(
        "Charlotte_SteelTrim", base_color=(0.24, 0.29, 0.42, 1.0),
        shadow_tint=(0.12, 0.16, 0.28), spec_strength=0.75, metallic_band=True,
    )
    m_gold = make_anime_pbr_toon(
        "Charlotte_Gold", base_color=(0.94, 0.76, 0.24, 1.0),
        shadow_tint=(0.56, 0.38, 0.16), spec_strength=0.98, spec_roughness=0.14,
        rim_color=(1.0, 0.92, 0.58), rim_strength=0.50, metallic_band=True,
    )
    m_hair = make_anime_hair_shader(
        "Charlotte_BlondeHair",
        root_col=(0.78, 0.54, 0.10), mid_col=(0.96, 0.76, 0.22), tip_col=(0.86, 0.62, 0.14),
        halo_col=(1.00, 0.95, 0.68), shadow_tint=(0.52, 0.38, 0.24),
    )
    m_tabard = make_anime_pbr_toon(
        "Charlotte_BlueTabard", albedo_path=tex["tabard_albedo"],
        shadow_tint=(0.24, 0.34, 0.62), deep_shadow_tint=(0.12, 0.18, 0.42),
        spec_strength=0.30, spec_roughness=0.38, rim_color=(0.48, 0.68, 1.0), rim_strength=0.40,
    )

    body, joints = build_anatomical_body("Charlotte_Body", props, is_hooded=False, heel_style="high_heel", arm_drop_deg=48.0)
    body.data.materials.append(m_body)
    body.data.materials.append(m_face)
    attach_thin_outline(body, m_outline, thickness=0.0020)

    # Verlet Physics Chains: Layered Aristocratic Blonde Hair + 6 Overlapping Royal-Blue Split Tabard Panels!
    z_hd = props["z_eye"] + 0.045 * s
    z_w = props["z_waist"] - 0.045 * s
    z_hem = 0.405 * s  # Mid-calf noble knight tabard length matching char2_ref_top.png!

    def tab_pts(ang_deg, r_top, r_bot):
        a = math.radians(ang_deg)
        pts = []
        for i in range(6):
            t = i / 5.0
            r = lerp(r_top, r_bot, t ** 0.85)
            z = lerp(z_w, z_hem, t)
            pts.append((math.sin(a) * r, -math.cos(a) * r, z))
        return pts

    chains = {
        "HairL": {
            "parent": "Head", "stiff": 0.24, "damp": 0.91,
            "pts": [
                ( 0.062 * s, 0.024 * s, z_hd + 0.02 * s),
                ( 0.088 * s, 0.048 * s, z_hd - 0.08 * s),
                ( 0.095 * s, 0.062 * s, z_hd - 0.17 * s),
                ( 0.092 * s, 0.072 * s, z_hd - 0.25 * s),
            ],
        },
        "HairC": {
            "parent": "Head", "stiff": 0.24, "damp": 0.91,
            "pts": [
                ( 0.000 * s, 0.064 * s, z_hd + 0.02 * s),
                ( 0.000 * s, 0.096 * s, z_hd - 0.08 * s),
                ( 0.000 * s, 0.114 * s, z_hd - 0.18 * s),
                ( 0.000 * s, 0.118 * s, z_hd - 0.27 * s),
            ],
        },
        "HairR": {
            "parent": "Head", "stiff": 0.24, "damp": 0.91,
            "pts": [
                (-0.062 * s, 0.024 * s, z_hd + 0.02 * s),
                (-0.088 * s, 0.048 * s, z_hd - 0.08 * s),
                (-0.095 * s, 0.062 * s, z_hd - 0.17 * s),
                (-0.092 * s, 0.072 * s, z_hd - 0.25 * s),
            ],
        },
        # 6 smoothly overlapping tabard skirt panels with crisp center-front fighting split!
        "TabFL": {"parent": "Pelvis", "stiff": 0.22, "damp": 0.90, "pts": tab_pts(  32, 0.106 * s, 0.215 * s)},
        "TabFR": {"parent": "Pelvis", "stiff": 0.22, "damp": 0.90, "pts": tab_pts( -32, 0.106 * s, 0.215 * s)},
        "TabSL": {"parent": "Pelvis", "stiff": 0.22, "damp": 0.90, "pts": tab_pts(  92, 0.122 * s, 0.235 * s)},
        "TabSR": {"parent": "Pelvis", "stiff": 0.22, "damp": 0.90, "pts": tab_pts( -92, 0.122 * s, 0.235 * s)},
        "TabBL": {"parent": "Pelvis", "stiff": 0.20, "damp": 0.90, "pts": tab_pts( 148, 0.114 * s, 0.228 * s)},
        "TabBR": {"parent": "Pelvis", "stiff": 0.20, "damp": 0.90, "pts": tab_pts(-148, 0.114 * s, 0.228 * s)},
    }

    arm_obj, grip_p, blade_axis = build_core_armature("char2_charlotte_Armature", props, joints, chains, weapon_len=1.26)
    bind_body_analytical(body, arm_obj, props)

    # 1. Sculpted Aristocratic Layered Golden-Blonde Hair (faithful to char2_ref_bottom.png!)
    z_top = props["z_head_top"]
    z_eye = props["z_eye"]
    bm_hb = bmesh.new()
    uv_hb = bm_hb.loops.layers.uv.new("UVMap")
    # Swept voluminous aristocratic crown cap
    add_lofted_shell(bm_hb, uv_hb, [
        ((0.0, 0.008 * s, z_top + 0.022 * s), 0.056 * s, 0.064 * s, None, 2.0),
        ((0.0, 0.008 * s, z_top - 0.008 * s), 0.088 * s, 0.102 * s, None, 2.0),
        ((0.0, 0.015 * s, z_top - 0.058 * s), 0.092 * s, 0.106 * s, None, 2.0),
        ((0.0, 0.036 * s, z_eye - 0.012 * s), 0.084 * s, 0.086 * s, None, 2.0),
    ], n_seg=22, closed_ends=True, v_range=(0.02, 0.40))

    # Iconic center-parted dramatic sweeping framing bangs (matching char2_ref_bottom.png!)
    for side in (-1, 1):
        for (xr, xm, xt, zt, yb, wb) in [
            (0.008, 0.038, 0.068, z_eye - 0.085 * s, -0.104, 0.020),  # inner sweeping fringe lock
            (0.024, 0.064, 0.084, z_eye - 0.155 * s, -0.096, 0.024),  # mid cheek-framing noble wave
            (0.046, 0.084, 0.098, z_eye - 0.195 * s, -0.068, 0.025),  # outer jawline layered lock
            (0.062, 0.092, 0.104, z_eye - 0.215 * s, -0.028, 0.024),  # ear-side feathered lock
        ]:
            pts = [
                (side * xr * s, -0.022 * s, z_top + 0.016 * s),
                (side * xm * s, yb * 0.88 * s, z_top - 0.026 * s),
                (side * (xm + 0.014) * s, yb * s, z_eye + 0.005 * s),
                (side * xt * s, (yb + 0.018) * s, lerp(z_eye, zt, 0.65)),
                (side * (xt - 0.008) * s, (yb + 0.028) * s, zt),
            ]
            add_hair_ribbon(bm_hb, uv_hb, pts, [wb * 0.8 * s, wb * 1.05 * s, wb * 0.95 * s, wb * 0.60 * s, 0.003 * s],
                            [0.011 * s, 0.014 * s, 0.012 * s, 0.007 * s, 0.002 * s])
    # Subtle delicate central wisp
    add_hair_ribbon(bm_hb, uv_hb, [
        (0.0, -0.030 * s, z_top + 0.010 * s),
        (0.004 * s, -0.102 * s, z_eye + 0.045 * s),
        (-0.004 * s, -0.106 * s, z_eye + 0.012 * s),
    ], [0.011 * s, 0.012 * s, 0.002 * s], [0.008 * s, 0.008 * s, 0.002 * s])

    ch_hair_f = finalize_bmesh_object(bm_hb, "Charlotte_Hair_Front", [m_hair], subsurf_render=1)
    attach_thin_outline(ch_hair_f, m_outline, thickness=0.0018)
    bind_rigid(ch_hair_f, arm_obj, "Head")

    # Back & Side Shoulder-Length Feathered Blonde Mane (Verlet rigged to HairL/C/R!)
    bm_hbk = bmesh.new()
    uv_hbk = bm_hbk.loops.layers.uv.new("UVMap")
    for idx_b, xf in enumerate(np.linspace(-1.0, 1.0, 9)):
        ck = "HairL" if xf > 0.35 else ("HairR" if xf < -0.35 else "HairC")
        cpts = chains[ck]["pts"]
        pts, ws, ths = [], [], []
        for k, p in enumerate(cpts):
            t = k / (len(cpts) - 1)
            # Subtle graceful outward flip at the shoulder tips!
            flip = 0.016 * s * (t ** 2.2)
            px = xf * (0.082 + 0.025 * t) * s + (flip if xf > 0 else (-flip if xf < 0 else 0))
            py = p[1] - 0.026 * (xf ** 2) * s + flip
            pz = lerp(z_top - 0.025 * s, cpts[-1][2], t)
            pts.append((px, py, pz))
            ws.append((0.028 if k < 2 else 0.020 * (1.0 - 0.65 * t)) * s)
            ths.append(0.013 * (1.0 - 0.55 * t) * s)
        add_hair_ribbon(bm_hbk, uv_hbk, pts, ws, ths)
    ch_hair_b = finalize_bmesh_object(bm_hbk, "Charlotte_Hair_Back", [m_hair], subsurf_render=1)
    attach_thin_outline(ch_hair_b, m_outline, thickness=0.0018)
    bind_multi_chain_mesh(ch_hair_b, arm_obj, [("HairL", 3), ("HairC", 3), ("HairR", 3)], "Head", anchor_z=z_hd + 0.01 * s)

    # 2. Gleaming Sculpted Steel Plate Cuirass + Gorget + Waist Belt (Chest!)
    bm_cu = bmesh.new()
    uv_cu = bm_cu.loops.layers.uv.new("UVMap")
    add_lofted_shell(bm_cu, uv_cu, [
        ((0.0, -0.006 * s, 1.065 * s), 0.114 * s, 0.090 * s, None, 2.2),
        ((0.0, -0.005 * s, 1.155 * s), 0.128 * s, 0.098 * s, None, 2.3),
        ((0.0, -0.018 * s, 1.258 * s), 0.152 * s, 0.128 * s, None, 2.4),  # sculpted armored breastplate!
        ((0.0, -0.004 * s, 1.338 * s), 0.156 * s, 0.104 * s, None, 2.4),
        ((0.0,  0.004 * s, 1.385 * s), 0.105 * s, 0.076 * s, None, 2.2),  # noble steel gorget!
    ], n_seg=24, closed_ends=True, mat_idx=0)
    # Dark steel central ridge & gold belt ring at waist
    add_lofted_shell(bm_cu, uv_cu, [
        ((0.0, -0.004 * s, 1.032 * s), 0.124 * s, 0.096 * s, None, 2.2),
        ((0.0, -0.004 * s, 1.072 * s), 0.122 * s, 0.094 * s, None, 2.2),
    ], n_seg=24, closed_ends=True, mat_idx=2)
    cuirass = finalize_bmesh_object(bm_cu, "Charlotte_Cuirass", [m_steel, m_steel_dark, m_gold], subsurf_render=1)
    attach_thin_outline(cuirass, m_outline, thickness=0.0020)
    bind_rigid(cuirass, arm_obj, "Chest")

    # 3. Iconic Rounded Noble Silver-Steel Pauldrons with Twin Dark Rivets (char2_ref_bottom.png — proportional!)
    for side, sfx in ((1, "L"), (-1, "R")):
        sh = joints[f"sh_{sfx.lower()}"]
        el = joints[f"el_{sfx.lower()}"]
        ax = (el - sh).normalized()
        dome_ax = (ax * 0.74 + Vector((side * 0.22, 0.0, -0.64))).normalized()
        q = Vector((0, 0, -1)).rotation_difference(dome_ax).to_euler("XYZ")
        bm_p = bmesh.new()
        uv_p = bm_p.loops.layers.uv.new("UVMap")
        pc = sh + Vector((side * 0.012 * s, 0.0, 0.018 * s))
        add_lofted_shell(bm_p, uv_p, [
            (pc - dome_ax * (0.056 * s), 0.038 * s, 0.046 * s, q, 2.0),
            (pc - dome_ax * (0.026 * s), 0.082 * s, 0.088 * s, q, 2.1),
            (pc + dome_ax * (0.026 * s), 0.094 * s, 0.098 * s, q, 2.2),
            (pc + dome_ax * (0.080 * s), 0.086 * s, 0.090 * s, q, 2.3),
            (pc + dome_ax * (0.112 * s), 0.072 * s, 0.076 * s, q, 2.3),
        ], n_seg=20, closed_ends=True, mat_idx=0)
        # Rolled dark steel pauldron rim
        add_lofted_shell(bm_p, uv_p, [
            (pc + dome_ax * (0.104 * s), 0.078 * s, 0.082 * s, q, 2.3),
            (pc + dome_ax * (0.120 * s), 0.072 * s, 0.076 * s, q, 2.3),
        ], n_seg=20, closed_ends=True, mat_idx=1)
        # Twin signature dark beveled rivets on upper pauldron (char2_ref_bottom.png!)
        for r_off in (dome_ax * (0.025 * s) + Vector((side * 0.048 * s, -0.068 * s, 0.012 * s)),
                      dome_ax * (0.012 * s) + Vector((side * 0.070 * s, -0.036 * s, 0.024 * s))):
            bmesh.ops.create_uvsphere(bm_p, u_segments=8, v_segments=6, radius=0.012 * s,
                                      matrix=Matrix.Translation(pc + r_off))
            for f in bm_p.faces[-64:]:
                if (f.calc_center_median() - (pc + r_off)).length < 0.018 * s:
                    f.material_index = 1
        p_obj = finalize_bmesh_object(bm_p, f"Charlotte_Pauldron_{sfx}", [m_steel, m_steel_dark], subsurf_render=1)
        attach_thin_outline(p_obj, m_outline, thickness=0.0020)
        bind_rigid(p_obj, arm_obj, f"UpperArm_{sfx}")

        # Articulated Steel Forearm Vambrace & Elbow Couter
        wr = joints[f"wr_{sfx.lower()}"]
        ax_f = (wr - el).normalized()
        qf = Vector((0, 0, 1)).rotation_difference(ax_f).to_euler("XYZ")
        bm_v = bmesh.new()
        uv_v = bm_v.loops.layers.uv.new("UVMap")
        add_lofted_shell(bm_v, uv_v, [
            (el + ax_f * (0.025 * s), 0.044 * s, 0.044 * s, qf, 2.4),
            (el + ax_f * (0.115 * s), 0.040 * s, 0.038 * s, qf, 2.4),
            (wr - ax_f * (0.015 * s), 0.034 * s, 0.031 * s, qf, 2.5),
        ], n_seg=14, closed_ends=True, mat_idx=0)
        v_obj = finalize_bmesh_object(bm_v, f"Charlotte_Vambrace_{sfx}", [m_steel], subsurf_render=1)
        attach_thin_outline(v_obj, m_outline, thickness=0.0016)
        bind_rigid(v_obj, arm_obj, f"Forearm_{sfx}")

    # 4. Cohesive Royal-Blue Split-Front Gold-Trimmed Pleated Knight's Tabard (6 overlapping Verlet panels!)
    # Sculpted steel hip tasset belt ring so the waist transition is 100% seamless with ZERO gaps!
    bm_hip = bmesh.new()
    uv_hip = bm_hip.loops.layers.uv.new("UVMap")
    add_lofted_shell(bm_hip, uv_hip, [
        ((0.0, 0.002 * s, z_w + 0.024 * s), 0.114 * s, 0.092 * s, None, 2.2),
        ((0.0, 0.004 * s, z_w - 0.030 * s), 0.126 * s, 0.098 * s, None, 2.2),
        ((0.0, 0.004 * s, z_w - 0.080 * s), 0.136 * s, 0.106 * s, None, 2.2),
    ], n_seg=24, closed_ends=True, mat_idx=0)
    hip_sk = finalize_bmesh_object(bm_hip, "Charlotte_TabardWaist", [m_tabard], subsurf_render=1)
    attach_thin_outline(hip_sk, m_outline, thickness=0.0018)
    bind_rigid(hip_sk, arm_obj, "Pelvis")

    for cname, w0, w1 in [
        ("TabFL", 0.064, 0.122), ("TabFR", 0.064, 0.122),
        ("TabSL", 0.072, 0.132), ("TabSR", 0.072, 0.132),
        ("TabBL", 0.074, 0.136), ("TabBR", 0.074, 0.136),
    ]:
        bm_t = bmesh.new()
        uv_t = bm_t.loops.layers.uv.new("UVMap")
        cpts = chains[cname]["pts"]
        ws = [lerp(w0, w1, i / (len(cpts) - 1)) * s for i in range(len(cpts))]
        add_cloth_panel(bm_t, uv_t, cpts, ws, thickness=0.008 * s, mat_idx=0, curl_rad=0.018 * s)
        t_obj = finalize_bmesh_object(bm_t, f"Charlotte_{cname}", [m_tabard], subsurf_render=1)
        attach_thin_outline(t_obj, m_outline, thickness=0.0018)
        bind_chain_mesh(t_obj, arm_obj, cname, "Pelvis", len(cpts) - 1, root_anchor_dist=0.048 * s)

    # 5. French Cup-Hilt Rapier ('La Roche')
    rapier = build_charlotte_rapier(grip_p, blade_axis, [m_steel, m_gold, m_steel_dark])
    attach_thin_outline(rapier, m_outline, thickness=0.0016)
    bind_rigid(rapier, arm_obj, "Weapon_R")

    export_character_assets(repo_root, "char2_charlotte", arm_obj, props, chains)
    return out_dir


# ---------------------------------------------------------------------------
# Export (.blend, .glb, .obj) + 5-Angle Close-Up Beauty Turnaround Renderer
# ---------------------------------------------------------------------------
def setup_studio_render(scene, w, h, samples=12, bg_color=(0.14, 0.15, 0.21, 1.0)):
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = w
    scene.render.resolution_y = h
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = (bg_color is None)
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.eevee.taa_render_samples = samples
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"

    wld = bpy.data.worlds.new("StudioWorld")
    wld.use_nodes = True
    bg = wld.node_tree.nodes["Background"]
    if bg_color is None:
        bg.inputs["Color"].default_value = (0.28, 0.30, 0.38, 1.0)
        bg.inputs["Strength"].default_value = 0.42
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
        ld.angle = math.radians(3.0)
        ld.use_shadow = shadow
        ob = bpy.data.objects.new(nm, ld)
        scene.collection.objects.link(ob)
        ob.rotation_euler = (-Vector(src).normalized()).to_track_quat("-Z", "Y").to_euler()

    # Crisp 3-point fighting-game anime key/fill/rim lighting
    add_sun("Key",  (-0.55, -0.82, 0.85), 2.5, (1.00, 0.97, 0.92), shadow=True)
    add_sun("Fill", ( 0.82, -0.58, 0.22), 0.9, (0.76, 0.84, 1.00), shadow=False)
    add_sun("Rim",  ( 0.25,  0.95, 0.58), 1.9, (0.85, 0.92, 1.00), shadow=False)


def render_turnaround(repo_root, char_id, arm_obj, props):
    """Renders a 5-panel beauty turnaround (Front, 3/4, Side, Back, HD Face/Bust Close-up)."""
    scene = bpy.context.scene
    setup_studio_render(scene, 480, 720, samples=10, bg_color=(0.13, 0.14, 0.20, 1.0))

    cd = bpy.data.cameras.new("TurnCam")
    cd.type = "ORTHO"
    cam = bpy.data.objects.new("TurnCam", cd)
    scene.collection.objects.link(cam)
    scene.camera = cam

    h = props["height"]
    panels = []
    angles = [("FRONT", 0.0), ("3/4 FRONT", 36.0), ("SIDE", 86.0), ("BACK", 180.0)]
    tmp_dir = "/tmp/key_turn_tmp"
    os.makedirs(tmp_dir, exist_ok=True)

    # Full-body panels
    cd.ortho_scale = h * 1.18
    for label, deg in angles:
        arm_obj.rotation_euler = (0.0, 0.0, math.radians(deg))
        cam.location = (0.0, -6.0, h * 0.50)
        cam.rotation_euler = (math.radians(90), 0.0, 0.0)
        out_p = os.path.join(tmp_dir, f"{char_id}_{label.replace('/', '_')}.png")
        scene.render.filepath = out_p
        bpy.ops.render.render(write_still=True)
        panels.append((label, Image.open(out_p).convert("RGBA")))

    # Close-up Face & Upper-Body beauty panel (zoomed in on head + chest!)
    scene.render.resolution_x = 560
    scene.render.resolution_y = 720
    cd.ortho_scale = 0.52 * props["s"]
    arm_obj.rotation_euler = (0.0, 0.0, math.radians(-16.0))
    cam.location = (0.0, -6.0, props["z_eye"] - 0.06 * props["s"])
    out_cu = os.path.join(tmp_dir, f"{char_id}_CLOSEUP.png")
    scene.render.filepath = out_cu
    bpy.ops.render.render(write_still=True)
    panels.append(("FACE & BUST CLOSE-UP", Image.open(out_cu).convert("RGBA")))

    # Reset armature rotation cleanly!
    arm_obj.rotation_euler = (0.0, 0.0, 0.0)

    # Stitch crisp labeled turnaround sheet
    tot_w = sum(im.width for _, im in panels)
    sheet = Image.new("RGBA", (tot_w, 760), (26, 28, 40, 255))
    dr = ImageDraw.Draw(sheet)
    x = 0
    for label, im in panels:
        sheet.paste(im, (x, 40))
        dr.text((x + 16, 12), f"{char_id.upper()}  |  {label}", fill=(230, 236, 248, 255))
        dr.line([(x, 0), (x, 760)], fill=(58, 64, 88, 255), width=2)
        x += im.width

    tt_dir = os.path.join(repo_root, "dev_assets", "turntables")
    os.makedirs(tt_dir, exist_ok=True)
    tt_path = os.path.join(tt_dir, f"{char_id}_turnaround_v3.png")
    sheet.convert("RGB").save(tt_path, optimize=True)
    print(f"SAVED TURNAROUND: {tt_path}")


def export_character_assets(repo_root, char_id, arm_obj, props, chains):
    out_dir = os.path.join(repo_root, "dev_assets", "models", char_id)
    os.makedirs(out_dir, exist_ok=True)

    # Save metadata JSON for motion_v3 & shaders
    import json
    meta = {
        "char_id": char_id,
        "height": props["height"],
        "gender": props["gender"],
        "chains": {k: {"parent": v["parent"], "stiff": v["stiff"], "damp": v["damp"], "n": len(v["pts"]) - 1}
                   for k, v in chains.items()},
    }
    with open(os.path.join(out_dir, "rig_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    # Save .blend (packed textures, clean modifiers & rig)
    blend_path = os.path.join(out_dir, f"{char_id}.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend_path)
    print(f"SAVED BLEND: {blend_path}")

    # Export .glb (industry-standard 3D rigged asset)
    glb_path = os.path.join(out_dir, f"{char_id}.glb")
    try:
        bpy.ops.export_scene.gltf(
            filepath=glb_path,
            export_format="GLB",
            export_apply=False,
            export_skins=True,
            export_materials="EXPORT",
        )
        print(f"SAVED GLB: {glb_path}")
    except Exception as e:
        print(f"WARN GLB export: {e}")

    # Export .obj + .mtl (clean base mesh without outline shells for external sculpt/study)
    obj_path = os.path.join(out_dir, f"{char_id}.obj")
    try:
        # Temporarily mute outline modifiers so exported OBJ is clean single-surface mesh
        muted = []
        for o in bpy.data.objects:
            if o.type == "MESH" and "AnimeOutline" in o.modifiers:
                o.modifiers["AnimeOutline"].show_viewport = False
                muted.append(o)
        bpy.ops.export_scene.obj(filepath=obj_path, use_materials=True, use_uvs=True, use_normals=True, use_mesh_modifiers=True)
        for o in muted:
            o.modifiers["AnimeOutline"].show_viewport = True
        print(f"SAVED OBJ: {obj_path}")
    except Exception as e:
        print(f"WARN OBJ export: {e}")

    # Render 5-panel beauty turnaround
    render_turnaround(repo_root, char_id, arm_obj, props)


def main():
    argv = sys.argv
    args = argv[argv.index("--") + 1:] if "--" in argv else []
    repo_root = args[0] if len(args) > 0 else "/tmp/KeY"
    target = args[1] if len(args) > 1 else "all"

    if target in ("asuka", "char3", "all"):
        build_asuka(repo_root)
    if target in ("hanzo", "char1", "all"):
        build_hanzo(repo_root)
    if target in ("charlotte", "char2", "all"):
        build_charlotte(repo_root)


if __name__ == "__main__":
    main()
