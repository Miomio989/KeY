#!/usr/bin/env python3
"""
Keurimseun Yuporia (KeY) - Character 2 (Charlotte) High-Poly 3D Base Model Builder
Faithfully reproduces char2.png aristocratic rapier-knight silhouette in KeY Gothic-Baroque Anime aesthetics:
  - Seamless watertight athletic female anatomy (zero detached limbs, zero floating parts)
  - Expressive sapphire-eyed anime face + sculpted golden-blonde multi-ribbon flowing hair (rigged hair chains!)
  - Iconic oversized baroque silver-steel shoulder pauldrons & contoured silver corset breastplate
  - Royal sapphire-blue gold-trimmed pleated split surcoat (rigged 4-chain skirt panels!)
  - Elbow-length flared silver-steel fencer gauntlets
  - Sleek steel-indigo gothic tights & silver-trimmed thigh-high armored heeled knight boots
  - Ornate pierced basket-hilted gothic rapier with luminous azure runic blade rigged to Weapon_Hand_R
"""
import os
import sys
import math
import bpy
import bmesh
from mathutils import Vector, Matrix, Euler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_rig_mesh import (
    build_seamless_body_mesh, build_humanoid_armature, bind_mesh_smooth_weights,
    set_tile_uv_box, add_sculpted_tube, add_ellipsoid, add_curved_ribbon,
    add_dynamic_outline_modifier, add_subsurf, export_model_assets, render_turnaround_sheet,
)
from anime_shader_setup import (
    configure_eevee_studio, build_uniform_lighting_rig, build_ortho_camera,
    create_anime_pbr_material, create_thin_outline_material,
)

CHARLOTTE_PROPORTIONS = {
    "pelvis_z": 0.94, "waist_z": 1.09, "rib_z": 1.23, "chest_z": 1.35,
    "shoulder_z": 1.43, "neck_base_z": 1.48, "neck_mid_z": 1.53,
    "head_base_z": 1.57, "head_center_z": 1.68, "head_r": 0.114,
    # Elegant heroic female anime proportions (slender waist, athletic hips & long graceful legs)
    "hip_w": 0.158, "hip_d": 0.108, "waist_w": 0.114, "waist_d": 0.086,
    "rib_w": 0.145, "rib_d": 0.102, "chest_w": 0.165, "chest_d": 0.108,
    "shoulder_w": 0.195, "neck_r": 0.044,
    "bust_x": 0.068, "bust_y": -0.072, "bust_z": 1.32, "bust_rx": 0.066, "bust_ry": 0.048, "bust_rz": 0.062, "bust_tilt": 14.0,
    "shoulder_x": 0.195, "deltoid_r": 0.052, "bicep_r": 0.044, "elbow_r": 0.038,
    "forearm_r": 0.039, "wrist_r": 0.028, "upper_arm_len": 0.275, "forearm_len": 0.255, "arm_down_deg": 32.0,
    "hip_x": 0.098, "hip_z": 0.91, "knee_x": 0.096, "knee_z": 0.50, "ankle_x": 0.094, "ankle_z": 0.115,
    "thigh_top_r": 0.084, "thigh_mid_r": 0.068, "knee_r": 0.050, "calf_r": 0.054, "ankle_r": 0.034,
    "lower_body_tile": (3, 1), "tights_max_z": 0.94,
}


def make_mesh_obj(name, bm, mat, tile, uv_mode='CYLINDER', axis='Z', subsurf_lvl=1, outline_mat=None, outline_thick=0.0034):
    mesh = bpy.data.meshes.new(name + "_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    for poly in mesh.polygons:
        poly.use_smooth = True
    set_tile_uv_box(mesh, tile[0], tile[1], mode=uv_mode, axis=axis)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.data.materials.append(mat)
    if subsurf_lvl > 0:
        add_subsurf(obj, levels=subsurf_lvl)
    if outline_mat is not None:
        add_dynamic_outline_modifier(obj, outline_mat, thickness=outline_thick)
    return obj


def build_charlotte_hair(arm_obj, mat_hair, mat_metal, outline_mat):
    """Build lush layered sculpted golden-blonde anime hair with 18 tapered curved ribbon locks!"""
    p = CHARLOTTE_PROPORTIONS
    hc = Vector((0, -0.004, p["head_center_z"]))
    hr = p["head_r"]
    parts = []

    # 1. Fitted Cranial Crown Hair Volume (hugs upper/back head seamlessly, leaving anime face completely open!)
    bm_cap = bmesh.new()
    add_ellipsoid(bm_cap, hc + Vector((0, 0.018, hr * 0.22)), (hr * 1.08, hr * 1.12, hr * 1.02), u_segs=28, v_segs=20)
    # Sculpted parted volume puffs at left & right temples (classic Charlotte silhouette!)
    for s in (-1, 1):
        add_ellipsoid(bm_cap, hc + Vector((s * hr * 0.72, -hr * 0.16, hr * 0.45)), (hr * 0.56, hr * 0.65, hr * 0.58),
                      u_segs=20, v_segs=14, rot_euler=(0, s * 0.28, -s * 0.20))
    # Carve out front face region cleanly by nudging front-lower vertices back behind brow/cheeks
    for v in bm_cap.verts:
        if v.co.y < (hc.y - hr * 0.35) and v.co.z < (hc.z + hr * 0.48) and abs(v.co.x) < hr * 0.78:
            v.co.y = hc.y - hr * 0.25
    obj_cap = make_mesh_obj("Charlotte_Hair_Crown", bm_cap, mat_hair, tile=(1, 0), uv_mode='FRONT', subsurf_lvl=1, outline_mat=outline_mat, outline_thick=0.0028)
    bind_mesh_smooth_weights(obj_cap, arm_obj, rigid_bone="Head")
    parts.append(obj_cap)

    # 2. Sweeping Curtain Bangs & Cheek-Framing Locks (matching char2.png's noble parted golden bangs!)
    bm_bangs = bmesh.new()
    for s in (-1, 1):
        # Sweeping forehead parted bang
        bang_a = [
            (hc + Vector((s * 0.018, -hr * 0.82, hr * 0.84)), Vector((s, 0.2, 0)), 0.032),
            (hc + Vector((s * 0.072, -hr * 0.92, hr * 0.62)), Vector((s * 0.8, 0.5, 0)), 0.038),
            (hc + Vector((s * 0.110, -hr * 0.70, hr * 0.18)), Vector((s * 0.45, 0.88, 0)), 0.038),
            (hc + Vector((s * 0.125, -hr * 0.42, -hr * 0.35)), Vector((s * 0.3, 0.95, 0)), 0.030),
            (hc + Vector((s * 0.134, -hr * 0.22, -hr * 0.85)), Vector((s * 0.2, 0.98, 0)), 0.011),
        ]
        # Secondary lush side wave framing jaw & collarbone
        bang_b = [
            (hc + Vector((s * 0.075, -hr * 0.32, hr * 0.75)), Vector((s * 0.3, 0.95, 0)), 0.048),
            (hc + Vector((s * 0.128, -hr * 0.25, hr * 0.22)), Vector((s * 0.2, 0.98, 0)), 0.056),
            (hc + Vector((s * 0.142, -hr * 0.18, -hr * 0.42)), Vector((s * 0.15, 0.98, 0)), 0.052),
            (hc + Vector((s * 0.155, -hr * 0.05, -hr * 1.15)), Vector((s * 0.15, 0.98, 0)), 0.038),
            (hc + Vector((s * 0.145, 0.04, -hr * 1.65)),       Vector((s * 0.2, 0.98, 0)), 0.014),
        ]
        # Delicate central brow wisp
        wisp = [
            (hc + Vector((s * 0.014, -hr * 0.82, hr * 0.86)), Vector((1, 0, 0)), 0.018),
            (hc + Vector((s * 0.036, -hr * 0.94, hr * 0.62)), Vector((1, 0, 0)), 0.020),
            (hc + Vector((s * 0.050, -hr * 0.93, hr * 0.42)), Vector((1, 0, 0)), 0.007),
        ]
        add_curved_ribbon(bm_bangs, bang_a, thickness=0.014)
        add_curved_ribbon(bm_bangs, bang_b, thickness=0.016)
        add_curved_ribbon(bm_bangs, wisp, thickness=0.009)
    obj_bangs = make_mesh_obj("Charlotte_Hair_Bangs", bm_bangs, mat_hair, tile=(1, 0), uv_mode='FRONT', subsurf_lvl=1, outline_mat=outline_mat, outline_thick=0.0026)
    bind_mesh_smooth_weights(obj_bangs, arm_obj, allowed_bones={"Head", "Neck", "Hair_L_01", "Hair_R_01"}, sharpness=12.0, smooth_iters=2)
    parts.append(obj_bangs)

    # 3. Flowing Rear Golden Mane (rigged to Hair_Back_01..03 + Hair_L/R so it flutters dynamically in combat!)
    bm_back = bmesh.new()
    for idx, ang_deg in enumerate([-64, -42, -20, 0, 20, 42, 64]):
        ang = math.radians(ang_deg)
        sx = math.sin(ang)
        cy = math.cos(ang)
        r_top = hr * 0.96
        flare = 1.0 + 0.14 * abs(sx)
        lock = [
            (hc + Vector((sx * r_top, cy * r_top * 0.95, hr * 0.52)), Vector((cy, -sx, 0)), 0.044),
            (hc + Vector((sx * r_top * 1.12, cy * r_top * 1.14, 0.0)), Vector((cy, -sx, 0)), 0.054),
            (hc + Vector((sx * r_top * 1.24 * flare, cy * r_top * 1.32, -0.14)), Vector((cy, -sx, 0)), 0.056),
            (hc + Vector((sx * r_top * 1.30 * flare, cy * r_top * 1.48, -0.28)), Vector((cy, -sx, 0)), 0.044),
            (hc + Vector((sx * r_top * 1.24 * flare, cy * r_top * 1.62, -0.40)), Vector((cy, -sx, 0)), 0.014),
        ]
        add_curved_ribbon(bm_back, lock, thickness=0.015)
    obj_back = make_mesh_obj("Charlotte_Hair_Mane", bm_back, mat_hair, tile=(1, 0), uv_mode='FRONT', subsurf_lvl=1, outline_mat=outline_mat, outline_thick=0.0028)
    bind_mesh_smooth_weights(
        obj_back, arm_obj,
        allowed_bones={"Head", "Hair_Back_01", "Hair_Back_02", "Hair_Back_03", "Hair_L_01", "Hair_L_02", "Hair_R_01", "Hair_R_02"},
        sharpness=10.5, smooth_iters=3,
    )
    parts.append(obj_back)

    # 4. Delicate Golden Baroque Circlet / Hairband resting smoothly on her crown
    bm_cr = bmesh.new()
    cr_pts = []
    for k in range(13):
        a = math.radians(-85 + k * (170.0 / 12.0))
        cr_pts.append((hc + Vector((math.sin(a) * hr * 1.01, -math.cos(a) * hr * 0.86 + 0.02, hr * 0.84 + math.cos(a) * 0.015)), 0.006, 0.009))
    add_sculpted_tube(bm_cr, cr_pts, segs=10, cap_ends=True)
    obj_cr = make_mesh_obj("Charlotte_Circlet", bm_cr, mat_metal, tile=(2, 1), uv_mode='FRONT', subsurf_lvl=1, outline_mat=outline_mat, outline_thick=0.0020)
    bind_mesh_smooth_weights(obj_cr, arm_obj, rigid_bone="Head")
    parts.append(obj_cr)

    return parts


def build_charlotte_armor_and_gear(arm_obj, mat_cloth, mat_silver, mat_gold, outline_mat):
    p = CHARLOTTE_PROPORTIONS
    parts = []

    # 1. Iconic Oversized Swept Baroque Silver-Steel Pauldrons (unmistakable char2.png noble knight silhouette!)
    for side, s in [("L", 1), ("R", -1)]:
        sh = Vector((s * p["shoulder_x"], 0.004, p["shoulder_z"] + 0.005))
        bm = bmesh.new()
        # Grand sculpted domed baroque upper pauldron
        add_ellipsoid(
            bm,
            sh + Vector((s * 0.032, 0.0, 0.036)),
            (0.128, 0.125, 0.112),
            u_segs=28, v_segs=20,
            rot_euler=(0.0, s * math.radians(16.0), 0.0),
        )
        # Flared layered lower pauldrons cascading down upper arm
        add_sculpted_tube(bm, [
            (sh + Vector((s * 0.028, 0.0, 0.045)), 0.124, 0.122),
            (sh + Vector((s * 0.052, 0.0, -0.020)), 0.126, 0.120),
            (sh + Vector((s * 0.072, 0.0, -0.082)), 0.100, 0.098),
        ], segs=24, cap_ends=True)
        # Swept gothic upper shoulder wing flange
        add_ellipsoid(
            bm,
            sh + Vector((s * 0.008, 0.004, 0.128)),
            (0.068, 0.092, 0.026),
            u_segs=18, v_segs=12,
            rot_euler=(0.0, -s * math.radians(28.0), 0.0),
        )
        obj_p = make_mesh_obj(f"Charlotte_Pauldron_{side}", bm, mat_silver, tile=(3, 0), uv_mode='SIDE', subsurf_lvl=1, outline_mat=outline_mat, outline_thick=0.0038)
        bind_mesh_smooth_weights(obj_p, arm_obj, allowed_bones={f"Clavicle_{side}", f"UpperArm_{side}", "Chest"}, sharpness=10.0, smooth_iters=3)
        parts.append(obj_p)

    # 2. Contoured Silver-Steel Baroque Breastplate Cuirass + High Gorget Collar + Crimson Rose Brooch
    bm = bmesh.new()
    add_sculpted_tube(bm, [
        (Vector((0, 0.004, p["waist_z"] - 0.03)), p["waist_w"] + 0.024, p["waist_d"] + 0.028),
        (Vector((0, -0.004, p["rib_z"])),         p["rib_w"] + 0.026,   p["rib_d"] + 0.034),
        (Vector((0, -0.018, p["chest_z"] - 0.02)), p["chest_w"] + 0.028, p["chest_d"] + 0.048),
        (Vector((0, -0.002, p["shoulder_z"] + 0.015)), p["shoulder_w"] * 0.78, p["chest_d"] * 0.90),
        (Vector((0, 0.002, p["neck_base_z"] + 0.025)), 0.088, 0.084),  # High noble gorget collar!
    ], segs=28, cap_ends=True)
    # Sculpted feminine silver breastplate contour (envelops bust cleanly with zero poke-through!)
    for s in (-1, 1):
        add_ellipsoid(
            bm,
            Vector((s * 0.066, -0.086, p["bust_z"] + 0.004)),
            (0.080, 0.064, 0.078),
            u_segs=22, v_segs=16,
            rot_euler=(math.radians(12), 0, math.radians(-s * 12)),
        )
    obj_cuir = make_mesh_obj("Charlotte_Cuirass", bm, mat_silver, tile=(3, 0), uv_mode='FRONT', subsurf_lvl=1, outline_mat=outline_mat, outline_thick=0.0036)
    bind_mesh_smooth_weights(obj_cuir, arm_obj, allowed_bones={"Pelvis", "Spine_01", "Spine_02", "Chest", "Neck", "Clavicle_L", "Clavicle_R"}, sharpness=12.0, smooth_iters=3)
    parts.append(obj_cuir)

    # Gilded Baroque Waist Belt & Royal Brooch Emblem
    bm_belt = bmesh.new()
    add_sculpted_tube(bm_belt, [
        (Vector((0, 0.004, p["waist_z"] - 0.065)), p["hip_w"] * 0.88 + 0.024, p["hip_d"] * 0.88 + 0.028),
        (Vector((0, 0.002, p["waist_z"] - 0.010)), p["waist_w"] + 0.032,      p["waist_d"] + 0.034),
    ], segs=26, cap_ends=True)
    # Center belt buckle & throat gem medallion
    add_ellipsoid(bm_belt, Vector((0, -p["waist_d"] - 0.038, p["waist_z"] - 0.038)), (0.042, 0.022, 0.044), u_segs=18, v_segs=14)
    add_ellipsoid(bm_belt, Vector((0, -0.095, p["neck_base_z"] - 0.015)), (0.030, 0.018, 0.032), u_segs=16, v_segs=12)
    obj_belt = make_mesh_obj("Charlotte_Gold_Belt", bm_belt, mat_gold, tile=(2, 1), uv_mode='CYLINDER', subsurf_lvl=1, outline_mat=outline_mat, outline_thick=0.0028)
    bind_mesh_smooth_weights(obj_belt, arm_obj, allowed_bones={"Pelvis", "Spine_01", "Chest"}, sharpness=14.0, smooth_iters=2)
    parts.append(obj_belt)

    # 3. Royal Sapphire-Blue Gold-Trimmed Pleated Split Surcoat Skirt (iconic char2.png royal blue & gold tunic!)
    # 6 overlapping sculpted pleated panels split down front center so her legs move cleanly!
    bm_skirt = bmesh.new()
    # Seamless fitted upper royal-sapphire waist yoke beneath gold belt (zero waist gap!)
    add_sculpted_tube(bm_skirt, [
        (Vector((0, 0.004, p["waist_z"] - 0.02)), p["waist_w"] + 0.030, p["waist_d"] + 0.032),
        (Vector((0, 0.006, p["pelvis_z"] + 0.01)), p["hip_w"] + 0.032, p["hip_d"] + 0.036),
        (Vector((0, 0.006, p["pelvis_z"] - 0.09)), p["hip_w"] + 0.044, p["hip_d"] + 0.046),
    ], segs=26, cap_ends=True)
    panel_specs = [
        # (center_angle_deg from front=-Y, half_width_top, half_width_bot, flare_rad_bot, length)
        (28,   0.068, 0.118, 0.255, 0.56),   # Front-Left
        (-28,  0.068, 0.118, 0.255, 0.56),   # Front-Right
        (82,   0.072, 0.132, 0.275, 0.58),   # Side-Left
        (-82,  0.072, 0.132, 0.275, 0.58),   # Side-Right
        (145,  0.076, 0.145, 0.285, 0.60),   # Back-Left
        (-145, 0.076, 0.145, 0.285, 0.60),   # Back-Right
    ]
    z_top = p["waist_z"] - 0.045
    for ang_deg, hw0, hw1, r_bot, length in panel_specs:
        ang = math.radians(ang_deg)
        out_dir = Vector((math.sin(ang), -math.cos(ang), 0.0)).normalized()
        tan_dir = Vector((math.cos(ang), math.sin(ang), 0.0)).normalized()
        r_top = 0.135 if abs(math.cos(ang)) > 0.5 else 0.158
        pts = []
        for k in range(7):
            t = k / 6.0
            r = r_top + (r_bot - r_top) * (t ** 1.15)
            z = z_top - t * length
            hw = hw0 + (hw1 - hw0) * t
            pts.append((Vector((out_dir.x * r, out_dir.y * r, z)), tan_dir, hw))
        add_curved_ribbon(bm_skirt, pts, thickness=0.012)

    obj_skirt = make_mesh_obj("Charlotte_Royal_Surcoat", bm_skirt, mat_cloth, tile=(0, 1), uv_mode='CYLINDER', subsurf_lvl=1, outline_mat=outline_mat, outline_thick=0.0036)
    # Assign exact bottom-hem UVs per panel so golden baroque trim frames EVERY surcoat panel!
    mesh_sk = obj_skirt.data
    uv_layer = mesh_sk.uv_layers.active.data
    u0, u1, v0, v1 = 0.008, 0.242, 0.508, 0.742  # Tile (0, 1)
    for poly in mesh_sk.polygons:
        for li in poly.loop_indices:
            co = mesh_sk.vertices[mesh_sk.loops[li].vertex_index].co
            ang = math.atan2(co.x, -co.y)
            # Map each 60-degree panel sector 0..1 across U so gold side borders frame each split!
            sector_u = ((ang / (math.pi / 3.0)) % 1.0)
            tv = max(0.0, min(1.0, (co.z - (z_top - 0.60)) / 0.60))
            uv_layer[li].uv = (u0 + sector_u * (u1 - u0), v0 + tv * (v1 - v0))

    bind_mesh_smooth_weights(
        obj_skirt, arm_obj,
        allowed_bones={"Pelvis", "Skirt_L_01", "Skirt_L_02", "Skirt_R_01", "Skirt_R_02", "Skirt_BL_01", "Skirt_BL_02", "Skirt_BR_01", "Skirt_BR_02"},
        sharpness=11.0, smooth_iters=3,
    )
    parts.append(obj_skirt)

    # 4. Elbow-Length Flared Silver-Steel Fencer Gauntlets + Sleek Armored Thigh-High Heeled Knight Boots
    arm_ang = math.radians(p["arm_down_deg"])
    for side, s in [("L", 1), ("R", -1)]:
        # Above-elbow articulated steel fencer gauntlet (README fanservice + char2.png!)
        sh = Vector((s * p["shoulder_x"], 0.004, p["shoulder_z"] - 0.01))
        d_arm = Vector((s * math.cos(arm_ang), -0.03, -math.sin(arm_ang))).normalized()
        elbow = sh + d_arm * p["upper_arm_len"]
        d_fore = Vector((s * math.cos(arm_ang + 0.08), -0.09, -math.sin(arm_ang + 0.08))).normalized()
        wrist = elbow + d_fore * p["forearm_len"]

        bm_g = bmesh.new()
        add_sculpted_tube(bm_g, [
            (elbow - d_arm * 0.075, p["bicep_r"] + 0.018, p["bicep_r"] + 0.018),  # Flared above-elbow cuff!
            (elbow,                 p["elbow_r"] + 0.014, p["elbow_r"] + 0.014),
            (elbow + d_fore * (p["forearm_len"] * 0.50), p["forearm_r"] + 0.012, p["forearm_r"] + 0.012),
            (wrist,                 p["wrist_r"] + 0.010, p["wrist_r"] + 0.010),
            (wrist + d_fore * 0.065, p["wrist_r"] * 1.32, p["wrist_r"] * 0.68),
        ], segs=18, cap_ends=True)
        obj_g = make_mesh_obj(f"Charlotte_Gauntlet_{side}", bm_g, mat_silver, tile=(3, 0), uv_mode='CYLINDER', axis='X', subsurf_lvl=1, outline_mat=outline_mat, outline_thick=0.0028)
        bind_mesh_smooth_weights(obj_g, arm_obj, allowed_bones={f"UpperArm_{side}", f"Forearm_{side}", f"Hand_{side}"}, sharpness=14.0, smooth_iters=2)
        parts.append(obj_g)

        # Silver-Trimmed Thigh-High Armored Knight Boots with Sculpted Heels!
        hip = Vector((s * p["hip_x"], 0.006, p["hip_z"]))
        knee = Vector((s * p["knee_x"], -0.012, p["knee_z"]))
        ankle = Vector((s * p["ankle_x"], 0.012, p["ankle_z"]))
        bm_b = bmesh.new()
        add_sculpted_tube(bm_b, [
            (hip.lerp(knee, 0.58), p["thigh_mid_r"] + 0.014, p["thigh_mid_r"] + 0.014),  # Thigh-high boot cuff!
            (knee + Vector((0, -0.006, 0.02)), p["knee_r"] + 0.016, p["knee_r"] + 0.018),
            (knee.lerp(ankle, 0.36) + Vector((0, 0.012, 0)), p["calf_r"] + 0.014, p["calf_r"] + 0.016),
            (knee.lerp(ankle, 0.78), p["ankle_r"] + 0.012, p["ankle_r"] + 0.014),
            (ankle, p["ankle_r"] + 0.011, p["ankle_r"] + 0.013),
        ], segs=20, cap_ends=True)
        # Sculpted pointed gothic poleyn (knee guard)
        add_ellipsoid(bm_b, knee + Vector((0, -p["knee_r"] - 0.012, 0.020)), (0.048, 0.032, 0.062))
        # Armored pointed boot toe & sleek high heel grounded cleanly at Z = 0.002!
        add_sculpted_tube(bm_b, [
            (Vector((s * p["ankle_x"], 0.018, 0.065)), 0.038, 0.034),
            (Vector((s * p["ankle_x"], -0.068, 0.032)), 0.042, 0.025),
            (Vector((s * p["ankle_x"], -0.158, 0.020)), 0.024, 0.014),
        ], segs=16, cap_ends=True)
        # Sculpted stiletto/armored boot heel anchored to sole Z = 0.002
        add_sculpted_tube(bm_b, [
            (Vector((s * p["ankle_x"], 0.036, 0.072)), 0.022, 0.022),
            (Vector((s * p["ankle_x"], 0.044, 0.004)), 0.013, 0.015),
        ], segs=12, cap_ends=True)
        obj_boot = make_mesh_obj(f"Charlotte_Boot_{side}", bm_b, mat_silver, tile=(3, 0), uv_mode='CYLINDER', subsurf_lvl=1, outline_mat=outline_mat, outline_thick=0.0030)
        bind_mesh_smooth_weights(obj_boot, arm_obj, allowed_bones={f"Thigh_{side}", f"Shin_{side}", f"Foot_{side}", f"Toe_{side}"}, sharpness=14.0, smooth_iters=2)
        parts.append(obj_boot)

    # 5. Ornate Pierced Basket-Hilted Gothic Rapier (La Rose d'Epee — iconic char2.png weapon!)
    w_head = arm_obj.data.bones["Weapon_Hand_R"].head_local.copy()
    w_dir = (arm_obj.data.bones["Weapon_Hand_R"].tail_local - w_head).normalized()
    w_up = Vector((0, 0, 1))
    w_side = w_dir.cross(w_up).normalized()
    w_up = w_side.cross(w_dir).normalized()

    bm_rap = bmesh.new()
    # Grip + Pommel orb behind hand
    add_sculpted_tube(bm_rap, [
        (w_head - w_dir * 0.20, 0.013, 0.013),
        (w_head + w_dir * 0.01, 0.015, 0.015),
    ], segs=12, cap_ends=True)
    add_ellipsoid(bm_rap, w_head - w_dir * 0.22, (0.026, 0.026, 0.026), u_segs=14, v_segs=10)
    # Iconic large sculpted bell/cup basket hilt (signature char2.png silhouette!)
    add_sculpted_tube(bm_rap, [
        (w_head - w_dir * 0.095, 0.068, 0.068),
        (w_head - w_dir * 0.035, 0.088, 0.088),
        (w_head + w_dir * 0.045, 0.072, 0.072),
        (w_head + w_dir * 0.088, 0.024, 0.024),
    ], segs=22, cap_ends=True)
    # Swept crossbar quillons
    add_sculpted_tube(bm_rap, [
        (w_head + w_dir * 0.045 - w_up * 0.14, 0.010, 0.010),
        (w_head + w_dir * 0.045,               0.016, 0.016),
        (w_head + w_dir * 0.045 + w_up * 0.14, 0.010, 0.010),
    ], segs=10, cap_ends=True)
    # Long gleaming slender diamond-section dueling rapier blade (1.06m!)
    rings = []
    for k in range(16):
        t = k / 15.0
        dist = 0.082 + t * 1.04
        w = 0.020 * (1.0 - 0.85 * (t ** 1.3))
        th = 0.0085 * (1.0 - 0.78 * t)
        if k == 15:
            w, th = 0.0018, 0.0015
        c = w_head + w_dir * dist
        rings.append([
            bm_rap.verts.new(c + w_up * w),
            bm_rap.verts.new(c + w_side * th),
            bm_rap.verts.new(c - w_up * w),
            bm_rap.verts.new(c - w_side * th),
        ])
    for k in range(len(rings) - 1):
        r0, r1 = rings[k], rings[k + 1]
        for j in range(4):
            jn = (j + 1) % 4
            bm_rap.faces.new((r0[j], r0[jn], r1[jn], r1[j]))
    bm_rap.faces.new(rings[-1])

    obj_rap = make_mesh_obj("Charlotte_Rapier", bm_rap, mat_silver, tile=(0, 2), uv_mode='SIDE', subsurf_lvl=0, outline_mat=outline_mat, outline_thick=0.0020)
    bind_mesh_smooth_weights(obj_rap, arm_obj, rigid_bone="Weapon_Hand_R")
    parts.append(obj_rap)

    return parts


def build_char2_charlotte(render_preview=True):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    configure_eevee_studio(scene, width=512, height=512, samples=12)
    build_uniform_lighting_rig(scene)
    build_ortho_camera(scene, ortho_scale=2.45, target_z=0.92)

    tex_dir = "/tmp/key-repo/dev_assets/models/char2_charlotte/textures"
    mat_skin_cloth = create_anime_pbr_material("Mat_Charlotte_Cloth", tex_dir, "char2", metallic_boost=0.04, shadow_tint=(0.34, 0.28, 0.48), spec_strength=0.16)
    mat_hair = create_anime_pbr_material("Mat_Charlotte_Hair", tex_dir, "char2", metallic_boost=0.12, shadow_tint=(0.44, 0.30, 0.24), spec_strength=0.42)
    mat_silver = create_anime_pbr_material("Mat_Charlotte_Silver", tex_dir, "char2", metallic_boost=0.68, shadow_tint=(0.28, 0.34, 0.54), spec_strength=0.68)
    mat_gold = create_anime_pbr_material("Mat_Charlotte_Gold", tex_dir, "char2", metallic_boost=0.72, shadow_tint=(0.38, 0.26, 0.22), spec_strength=0.72)
    outline_mat = create_thin_outline_material("Mat_Charlotte_Outline", color=(0.055, 0.042, 0.095, 1.0))

    # Seamless continuous watertight athletic female body
    body_obj = build_seamless_body_mesh("Charlotte_Body", CHARLOTTE_PROPORTIONS)
    body_obj.data.materials.append(mat_skin_cloth)
    add_dynamic_outline_modifier(body_obj, outline_mat, thickness=0.0030)

    # 60+ bone IK Armature including dynamic hair & 4-chain pleated surcoat physics bones!
    p = CHARLOTTE_PROPORTIONS
    extra_chains = [
        ("Hair_Back", "Head", [(0.0, 0.12, 1.66), (0.0, 0.16, 1.50), (0.0, 0.19, 1.35), (0.0, 0.21, 1.22)]),
        ("Hair_L",    "Head", [(0.12, 0.04, 1.65), (0.14, 0.05, 1.49), (0.15, 0.06, 1.34)]),
        ("Hair_R",    "Head", [(-0.12, 0.04, 1.65), (-0.14, 0.05, 1.49), (-0.15, 0.06, 1.34)]),
        ("Skirt_L",   "Pelvis", [(0.15, -0.08, 1.02), (0.20, -0.10, 0.76), (0.25, -0.12, 0.48)]),
        ("Skirt_R",   "Pelvis", [(-0.15, -0.08, 1.02), (-0.20, -0.10, 0.76), (-0.25, -0.12, 0.48)]),
        ("Skirt_BL",  "Pelvis", [(0.12, 0.14, 1.02), (0.17, 0.20, 0.75), (0.21, 0.26, 0.46)]),
        ("Skirt_BR",  "Pelvis", [(-0.12, 0.14, 1.02), (-0.17, 0.20, 0.75), (-0.21, 0.26, 0.46)]),
    ]
    arm_obj = build_humanoid_armature("Charlotte", CHARLOTTE_PROPORTIONS, extra_chains=extra_chains)

    core_bones = {b.name for b in arm_obj.data.bones if b.use_deform and not b.name.startswith(("Hair_", "Skirt_", "Weapon"))}
    bind_mesh_smooth_weights(body_obj, arm_obj, allowed_bones=core_bones, sharpness=15.0, smooth_iters=4)

    build_charlotte_hair(arm_obj, mat_hair, mat_gold, outline_mat)
    build_charlotte_armor_and_gear(arm_obj, mat_skin_cloth, mat_silver, mat_gold, outline_mat)

    tot_verts = sum(len(o.data.vertices) for o in bpy.data.objects if o.type == 'MESH')
    tot_polys = sum(len(o.data.polygons) for o in bpy.data.objects if o.type == 'MESH')
    print(f"[char2_charlotte] Built seamless rigged model: verts={tot_verts}, base_polys={tot_polys}, bones={len(arm_obj.data.bones)}")

    out_dir = "/tmp/key-repo/dev_assets/models/char2_charlotte"
    export_model_assets(arm_obj, out_dir, "char2_charlotte")
    b1 = os.path.join(out_dir, "char2_charlotte.blend1")
    if os.path.exists(b1):
        os.remove(b1)

    if render_preview:
        render_turnaround_sheet(arm_obj, "/tmp/key-repo/dev_assets/turntables/char2_closeup_turnaround.png", title="Char 2: Charlotte (HD Base Model)")


if __name__ == "__main__":
    build_char2_charlotte(render_preview=True)
