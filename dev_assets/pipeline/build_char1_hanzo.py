#!/usr/bin/env python3
"""
Keurimseun Yuporia (KeY) - Character 1 (Hanzo Hattori) High-Poly 3D Base Model Builder (v2 Refined)
Faithfully reproduces char1.png heroic shinobi silhouette in AAA Oriental-Gothic Anime aesthetics:
  - Continuous watertight athletic shinobi body (zero detached limbs, zero chest poke-through)
  - 3D sculpted riveted metallic brow-guard (hachigane) + fluttering headband knot
  - Solid thick sculpted dark-teal rounded shinobi shoulder pauldrons with gilded bosses & rims
  - Contoured dark-teal lamellar cuirass + burnished gold obi sash + layered armored hip tassets
  - Unified sculpted draped crimson silk collar seamlessly merging into twin billowing 6-bone scarf tails
  - Muscular tanned arms with gold armored forearm bracers & dark wrapped tactical hands
  - Billowing dark-teal shinobi hakama tucked cleanly into burnished gold greaves (suneate) & armored waraji
  - Back-harnessed scabbard + razor curved katana/ninjato rigged cleanly to Weapon_Hand_R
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

HANZO_PROPORTIONS = {
    "pelvis_z": 0.92, "waist_z": 1.07, "rib_z": 1.22, "chest_z": 1.36,
    "shoulder_z": 1.44, "neck_base_z": 1.49, "neck_mid_z": 1.54,
    "head_base_z": 1.58, "head_center_z": 1.69, "head_r": 0.118,
    "hip_w": 0.168, "hip_d": 0.118, "waist_w": 0.148, "waist_d": 0.106,
    "rib_w": 0.184, "rib_d": 0.124, "chest_w": 0.222, "chest_d": 0.132,
    "shoulder_w": 0.250, "neck_r": 0.058,
    # Kept cleanly contoured inside cuirass (zero poke-through!)
    "bust_x": 0.082, "bust_y": -0.072, "bust_z": 1.35, "bust_rx": 0.082, "bust_ry": 0.042, "bust_rz": 0.064, "bust_tilt": 6.0,
    # Powerful heroic martial-artist arms matching char1.png silhouette
    "shoulder_x": 0.242, "deltoid_r": 0.078, "bicep_r": 0.068, "elbow_r": 0.056,
    "forearm_r": 0.058, "wrist_r": 0.040, "upper_arm_len": 0.285, "forearm_len": 0.260, "arm_down_deg": 32.0,
    "hip_x": 0.108, "hip_z": 0.89, "knee_x": 0.114, "knee_z": 0.49, "ankle_x": 0.116, "ankle_z": 0.095,
    "thigh_top_r": 0.095, "thigh_mid_r": 0.082, "knee_r": 0.062, "calf_r": 0.068, "ankle_r": 0.044,
    "lower_body_tile": (3, 1), "tights_max_z": 0.96,
}


def make_mesh_obj(name, bm, mat, tile, uv_mode='CYLINDER', axis='Z', subsurf_lvl=1, outline_mat=None, outline_thick=0.0036):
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


def build_hanzo_armor_and_gear(arm_obj, mat_main, mat_metal, outline_mat):
    p = HANZO_PROPORTIONS
    parts = []

    # 1. 3D Sculpted Metallic Hachigane Brow-Guard & Headband Knot (wraps snugly onto forehead!)
    bm = bmesh.new()
    hc_z = p["head_center_z"]
    hr = p["head_r"]
    hach_pts = []
    for k in range(13):
        ang = math.radians(-68 + k * (136.0 / 12.0))
        x = math.sin(ang) * (hr * 0.89)
        y = -math.cos(ang) * (hr * 0.91) - 0.002
        hach_pts.append((Vector((x, y, hc_z + hr * 0.44)), 0.009, 0.018))
    add_sculpted_tube(bm, hach_pts, segs=12, cap_ends=True)
    obj_hach = make_mesh_obj("Hanzo_Hachigane", bm, mat_metal, tile=(2, 1), uv_mode='FRONT', subsurf_lvl=1, outline_mat=outline_mat, outline_thick=0.0024)
    bind_mesh_smooth_weights(obj_hach, arm_obj, rigid_bone="Head")
    parts.append(obj_hach)

    # 2. Heroic Solid Rounded Shinobi Shoulder Pauldrons (anchored snugly onto deltoids, matching char1.png!)
    for side, s in [("L", 1), ("R", -1)]:
        sh = Vector((s * p["shoulder_x"], 0.004, p["shoulder_z"] - 0.005))
        # Main rounded dome pauldron cap (solid sculpted closed shell hugging shoulder cleanly!)
        bm = bmesh.new()
        add_ellipsoid(
            bm,
            sh + Vector((s * 0.015, 0.0, 0.022)),
            (0.118, 0.122, 0.105),
            u_segs=26, v_segs=18,
            rot_euler=(0.0, s * math.radians(18.0), 0.0),
        )
        # Flared lower lames hugging upper deltoid
        add_sculpted_tube(bm, [
            (sh + Vector((s * 0.012, 0.0, 0.032)), 0.112, 0.114),
            (sh + Vector((s * 0.038, 0.0, -0.022)), 0.118, 0.116),
            (sh + Vector((s * 0.058, 0.0, -0.068)), 0.102, 0.100),
        ], segs=22, cap_ends=True)
        obj_p = make_mesh_obj(f"Hanzo_Pauldron_{side}", bm, mat_metal, tile=(3, 0), uv_mode='SIDE', subsurf_lvl=1, outline_mat=outline_mat, outline_thick=0.0040)
        bind_mesh_smooth_weights(obj_p, arm_obj, allowed_bones={f"Clavicle_{side}", f"UpperArm_{side}", "Chest"}, sharpness=10.0, smooth_iters=3)
        parts.append(obj_p)

        # Signature raised gilded brass shoulder boss & rim ring (exact char1.png visual!)
        bm_b = bmesh.new()
        add_ellipsoid(bm_b, sh + Vector((s * 0.115, -0.020, 0.015)), (0.032, 0.044, 0.044), u_segs=18, v_segs=14)
        obj_boss = make_mesh_obj(f"Hanzo_PauldronBoss_{side}", bm_b, mat_metal, tile=(2, 1), uv_mode='SIDE', subsurf_lvl=1, outline_mat=outline_mat, outline_thick=0.0025)
        bind_mesh_smooth_weights(obj_boss, arm_obj, allowed_bones={f"Clavicle_{side}", f"UpperArm_{side}"}, sharpness=10.0, smooth_iters=2)
        parts.append(obj_boss)

    # 3. Contoured Dark-Teal Lamellar Chest Cuirass (generous thickness enveloping chest & back cleanly!)
    bm = bmesh.new()
    cuirass_pts = [
        (Vector((0, 0.006, p["pelvis_z"] + 0.02)), p["hip_w"] + 0.032,      p["hip_d"] + 0.036),
        (Vector((0, 0.002, p["waist_z"])),          p["waist_w"] + 0.032,    p["waist_d"] + 0.038),
        (Vector((0, -0.010, p["rib_z"])),           p["rib_w"] + 0.036,      p["rib_d"] + 0.046),
        (Vector((0, -0.018, p["chest_z"])),         p["chest_w"] + 0.034,    p["chest_d"] + 0.056),
        (Vector((0, -0.002, p["shoulder_z"] + 0.015)), p["shoulder_w"] * 0.80, p["chest_d"] * 0.94),
    ]
    add_sculpted_tube(bm, cuirass_pts, segs=28, cap_ends=True)
    obj_cuirass = make_mesh_obj("Hanzo_Cuirass", bm, mat_metal, tile=(3, 0), uv_mode='FRONT', subsurf_lvl=1, outline_mat=outline_mat)
    bind_mesh_smooth_weights(obj_cuirass, arm_obj, allowed_bones={"Pelvis", "Spine_01", "Spine_02", "Chest", "Clavicle_L", "Clavicle_R"}, sharpness=12.0, smooth_iters=3)
    parts.append(obj_cuirass)

    # Gold Center Chest Medallion + Raised Shoulder Harness Straps
    bm = bmesh.new()
    add_ellipsoid(bm, Vector((0, -p["chest_d"] - 0.068, p["chest_z"] - 0.01)), (0.046, 0.020, 0.046), u_segs=20, v_segs=14)
    # Waist Obi Belt (burnished gold)
    add_sculpted_tube(bm, [
        (Vector((0, 0.004, p["pelvis_z"] + 0.025)), p["hip_w"] + 0.044, p["hip_d"] + 0.048),
        (Vector((0, 0.002, p["waist_z"] + 0.015)),  p["waist_w"] + 0.044, p["waist_d"] + 0.048),
    ], segs=26, cap_ends=True)
    obj_obi = make_mesh_obj("Hanzo_Gold_Obi", bm, mat_metal, tile=(2, 1), uv_mode='CYLINDER', subsurf_lvl=1, outline_mat=outline_mat)
    bind_mesh_smooth_weights(obj_obi, arm_obj, allowed_bones={"Pelvis", "Spine_01", "Spine_02", "Chest"}, sharpness=14.0, smooth_iters=2)
    parts.append(obj_obi)

    # Armored Waist Flap / Kusazuri Tassets (covers pelvis cleanly between obi and hakama!)
    bm = bmesh.new()
    add_sculpted_tube(bm, [
        (Vector((0, 0.006, p["pelvis_z"] + 0.05)),  p["hip_w"] + 0.038, p["hip_d"] + 0.034),
        (Vector((0, 0.006, p["pelvis_z"] - 0.03)),  p["hip_w"] + 0.044, p["hip_d"] + 0.036),
        (Vector((0, 0.006, p["pelvis_z"] - 0.12)),  p["hip_w"] + 0.052, p["hip_d"] + 0.038),
    ], segs=24, cap_ends=True)
    obj_tasset = make_mesh_obj("Hanzo_Waist_Tassets", bm, mat_main, tile=(0, 1), uv_mode='CYLINDER', subsurf_lvl=1, outline_mat=outline_mat)
    bind_mesh_smooth_weights(obj_tasset, arm_obj, allowed_bones={"Pelvis", "Thigh_L", "Thigh_R"}, sharpness=11.0, smooth_iters=3)
    parts.append(obj_tasset)

    # 4. Unified Draped Crimson Silk Shinobi Scarf Collar + Twin Billowing Tails (zero sausage rings!)
    bm = bmesh.new()
    # Sculpted continuous flared cloth cowl wrapping smoothly from mid-neck down over upper chest/shoulders
    add_sculpted_tube(bm, [
        (Vector((0, -0.004, 1.592)), 0.098, 0.096),
        (Vector((0, -0.008, 1.540)), 0.148, 0.138),
        (Vector((0, -0.012, 1.482)), 0.195, 0.168),
        (Vector((0, -0.016, 1.425)), 0.186, 0.158),
        (Vector((0, -0.012, 1.385)), 0.138, 0.128),
    ], segs=28, cap_ends=True)
    obj_collar = make_mesh_obj("Hanzo_Scarf_Collar", bm, mat_main, tile=(1, 1), uv_mode='FRONT', subsurf_lvl=2, outline_mat=outline_mat, outline_thick=0.0034)
    bind_mesh_smooth_weights(obj_collar, arm_obj, allowed_bones={"Chest", "Neck", "Head", "Clavicle_L", "Clavicle_R"}, sharpness=12.0, smooth_iters=3)
    parts.append(obj_collar)

    # Billowing Twin Crimson Scarf Tails (rigged to Scarf_01..Scarf_06!)
    bm = bmesh.new()
    scarf_pts_a = [
        (Vector((0.02, 0.13, 1.46)), Vector((1, 0, 0)), 0.130),
        (Vector((0.05, 0.24, 1.33)), Vector((1, 0.1, 0)), 0.155),
        (Vector((0.08, 0.34, 1.14)), Vector((1, 0.15, 0)), 0.165),
        (Vector((0.10, 0.42, 0.92)), Vector((1, 0.12, 0)), 0.155),
        (Vector((0.11, 0.48, 0.70)), Vector((1, 0.08, 0)), 0.132),
        (Vector((0.12, 0.54, 0.50)), Vector((1, 0, 0)), 0.095),
        (Vector((0.13, 0.60, 0.34)), Vector((1, 0, 0)), 0.038),
    ]
    scarf_pts_b = [
        (Vector((-0.04, 0.14, 1.45)), Vector((1, -0.1, 0)), 0.105),
        (Vector((-0.08, 0.26, 1.29)), Vector((1, -0.15, 0)), 0.125),
        (Vector((-0.11, 0.37, 1.08)), Vector((1, -0.12, 0)), 0.130),
        (Vector((-0.13, 0.46, 0.86)), Vector((1, -0.10, 0)), 0.115),
        (Vector((-0.14, 0.54, 0.65)), Vector((1, -0.05, 0)), 0.080),
        (Vector((-0.15, 0.60, 0.48)), Vector((1, 0, 0)), 0.032),
    ]
    add_curved_ribbon(bm, scarf_pts_a, thickness=0.013)
    add_curved_ribbon(bm, scarf_pts_b, thickness=0.011)
    obj_scarf = make_mesh_obj("Hanzo_Scarf_Tails", bm, mat_main, tile=(1, 1), uv_mode='FRONT', subsurf_lvl=1, outline_mat=outline_mat, outline_thick=0.0035)
    bind_mesh_smooth_weights(
        obj_scarf, arm_obj,
        allowed_bones={"Chest", "Scarf_01", "Scarf_02", "Scarf_03", "Scarf_04", "Scarf_05", "Scarf_06"},
        sharpness=10.5, smooth_iters=3,
    )
    parts.append(obj_scarf)

    # 5. Baggy Dark-Teal Shinobi Hakama + Burnished Gold Shin Greaves + Forearm Bracers & Wrapped Gloves
    arm_ang = math.radians(p["arm_down_deg"])
    for side, s in [("L", 1), ("R", -1)]:
        # Hakama thigh drape
        hip = Vector((s * p["hip_x"], 0.006, p["hip_z"] + 0.02))
        knee = Vector((s * p["knee_x"], -0.010, p["knee_z"] - 0.02))
        bm = bmesh.new()
        add_sculpted_tube(bm, [
            (hip + Vector((0, 0, 0.04)), p["thigh_top_r"] + 0.036, p["thigh_top_r"] + 0.034),
            (hip.lerp(knee, 0.35), p["thigh_mid_r"] + 0.056, p["thigh_mid_r"] + 0.052),
            (hip.lerp(knee, 0.72), p["thigh_mid_r"] + 0.048, p["thigh_mid_r"] + 0.044),
            (knee, p["knee_r"] + 0.016, p["knee_r"] + 0.016),
        ], segs=22, cap_ends=True)
        obj_hak = make_mesh_obj(f"Hanzo_Hakama_{side}", bm, mat_main, tile=(0, 1), uv_mode='CYLINDER', subsurf_lvl=1, outline_mat=outline_mat)
        bind_mesh_smooth_weights(obj_hak, arm_obj, allowed_bones={"Pelvis", f"Thigh_{side}", f"Shin_{side}"}, sharpness=12.0, smooth_iters=3)
        parts.append(obj_hak)

        # Gold Shin Greaves (Suneate) + Knee Cop + Armored Waraji Boot
        ankle = Vector((s * p["ankle_x"], 0.010, p["ankle_z"]))
        bm = bmesh.new()
        add_sculpted_tube(bm, [
            (knee + Vector((0, -0.008, 0.038)), p["knee_r"] + 0.022, p["knee_r"] + 0.024),
            (knee.lerp(ankle, 0.34) + Vector((0, 0.008, 0)), p["calf_r"] + 0.018, p["calf_r"] + 0.022),
            (knee.lerp(ankle, 0.72), p["ankle_r"] + 0.018, p["ankle_r"] + 0.020),
            (ankle + Vector((0, 0, -0.02)), p["ankle_r"] + 0.014, p["ankle_r"] + 0.016),
        ], segs=20, cap_ends=True)
        add_ellipsoid(bm, knee + Vector((0, -p["knee_r"] - 0.010, 0.018)), (0.058, 0.036, 0.066))
        add_sculpted_tube(bm, [
            (Vector((s * p["ankle_x"], 0.020, 0.042)), 0.048, 0.036),
            (Vector((s * p["ankle_x"], -0.072, 0.036)), 0.050, 0.030),
            (Vector((s * p["ankle_x"], -0.148, 0.026)), 0.034, 0.020),
        ], segs=16, cap_ends=True)
        obj_greave = make_mesh_obj(f"Hanzo_Greave_{side}", bm, mat_metal, tile=(2, 1), uv_mode='CYLINDER', subsurf_lvl=1, outline_mat=outline_mat)
        bind_mesh_smooth_weights(obj_greave, arm_obj, allowed_bones={f"Thigh_{side}", f"Shin_{side}", f"Foot_{side}", f"Toe_{side}"}, sharpness=14.0, smooth_iters=2)
        parts.append(obj_greave)

        # Gold Armored Forearm Bracers + Dark Wrapped Wrist/Hand Guards
        sh = Vector((s * p["shoulder_x"], 0.004, p["shoulder_z"] - 0.01))
        d_arm = Vector((s * math.cos(arm_ang), -0.03, -math.sin(arm_ang))).normalized()
        elbow = sh + d_arm * p["upper_arm_len"]
        d_fore = Vector((s * math.cos(arm_ang + 0.08), -0.09, -math.sin(arm_ang + 0.08))).normalized()
        wrist = elbow + d_fore * p["forearm_len"]
        bm = bmesh.new()
        add_sculpted_tube(bm, [
            (elbow + d_fore * 0.015, p["elbow_r"] + 0.018, p["elbow_r"] + 0.018),
            (elbow + d_fore * (p["forearm_len"] * 0.48), p["forearm_r"] + 0.018, p["forearm_r"] + 0.018),
            (wrist - d_fore * 0.005, p["wrist_r"] + 0.014, p["wrist_r"] + 0.014),
        ], segs=18, cap_ends=True)
        obj_kote = make_mesh_obj(f"Hanzo_Bracer_{side}", bm, mat_metal, tile=(2, 1), uv_mode='CYLINDER', axis='X', subsurf_lvl=1, outline_mat=outline_mat)
        bind_mesh_smooth_weights(obj_kote, arm_obj, allowed_bones={f"Forearm_{side}", f"Hand_{side}"}, sharpness=16.0, smooth_iters=2)
        parts.append(obj_kote)

        # Dark wrapped tactical shinobi palm guard
        bm_g = bmesh.new()
        add_sculpted_tube(bm_g, [
            (wrist - d_fore * 0.01, p["wrist_r"] + 0.010, p["wrist_r"] + 0.008),
            (wrist + d_fore * 0.055, p["wrist_r"] * 1.32, p["wrist_r"] * 0.68),
            (wrist + d_fore * 0.105, p["wrist_r"] * 1.22, p["wrist_r"] * 0.52),
        ], segs=14, cap_ends=True)
        obj_glove = make_mesh_obj(f"Hanzo_Glove_{side}", bm_g, mat_main, tile=(3, 1), uv_mode='CYLINDER', axis='X', subsurf_lvl=1, outline_mat=outline_mat, outline_thick=0.0024)
        bind_mesh_smooth_weights(obj_glove, arm_obj, allowed_bones={f"Forearm_{side}", f"Hand_{side}"}, sharpness=18.0, smooth_iters=1)
        parts.append(obj_glove)

    # 6. Diagonal Back Lacquered Scabbard (Saya) anchored snugly to Back Cuirass
    bm = bmesh.new()
    saya_top = Vector((0.15, 0.165, 1.56))
    saya_bot = Vector((-0.20, 0.165, 0.86))
    add_sculpted_tube(bm, [
        (saya_top, 0.023, 0.015),
        (saya_top.lerp(saya_bot, 0.5), 0.022, 0.014),
        (saya_bot, 0.019, 0.012),
    ], segs=14, cap_ends=True)
    obj_saya = make_mesh_obj("Hanzo_Scabbard", bm, mat_metal, tile=(0, 2), uv_mode='CYLINDER', subsurf_lvl=0, outline_mat=outline_mat, outline_thick=0.0026)
    bind_mesh_smooth_weights(obj_saya, arm_obj, rigid_bone="Chest")
    parts.append(obj_saya)

    # 7. Curved Shadow Ninjato / Katana Blade (rigged cleanly to Weapon_Hand_R!)
    w_head = arm_obj.data.bones["Weapon_Hand_R"].head_local.copy()
    w_dir = (arm_obj.data.bones["Weapon_Hand_R"].tail_local - w_head).normalized()
    w_up = Vector((0, 0, 1))
    w_side = w_dir.cross(w_up).normalized()
    w_up = w_side.cross(w_dir).normalized()

    bm = bmesh.new()
    add_sculpted_tube(bm, [
        (w_head - w_dir * 0.25, 0.017, 0.013),
        (w_head - w_dir * 0.015, 0.019, 0.015),
    ], segs=12, cap_ends=True)
    add_sculpted_tube(bm, [
        (w_head - w_dir * 0.015, 0.048, 0.036),
        (w_head + w_dir * 0.006, 0.048, 0.036),
    ], segs=16, cap_ends=True)
    blade_rings = []
    for k in range(15):
        t = k / 14.0
        dist = 0.006 + t * 0.88
        curve = (t * t) * 0.052
        width = 0.026 * (1.0 - 0.32 * (t ** 3))
        if k == 14:
            width = 0.003
        center = w_head + w_dir * dist + w_up * curve
        pts = [
            bm.verts.new(center + w_up * width),
            bm.verts.new(center + w_side * 0.007),
            bm.verts.new(center - w_up * width * 0.72),
            bm.verts.new(center - w_side * 0.007),
        ]
        blade_rings.append(pts)
    for k in range(len(blade_rings) - 1):
        r0, r1 = blade_rings[k], blade_rings[k + 1]
        for j in range(4):
            jn = (j + 1) % 4
            bm.faces.new((r0[j], r0[jn], r1[jn], r1[j]))
    bm.faces.new(blade_rings[-1])
    obj_katana = make_mesh_obj("Hanzo_Katana", bm, mat_metal, tile=(0, 2), uv_mode='SIDE', subsurf_lvl=0, outline_mat=outline_mat, outline_thick=0.0020)
    bind_mesh_smooth_weights(obj_katana, arm_obj, rigid_bone="Weapon_Hand_R")
    parts.append(obj_katana)

    return parts


def build_char1_hanzo(render_preview=True):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    configure_eevee_studio(scene, width=512, height=512, samples=12)
    build_uniform_lighting_rig(scene)
    build_ortho_camera(scene, ortho_scale=2.45, target_z=0.92)

    tex_dir = "/tmp/key-repo/dev_assets/models/char1_hanzo/textures"
    mat_main = create_anime_pbr_material("Mat_Hanzo_Main", tex_dir, "char1", metallic_boost=0.04, shadow_tint=(0.26, 0.22, 0.40), spec_strength=0.14)
    mat_metal = create_anime_pbr_material("Mat_Hanzo_Metal", tex_dir, "char1", metallic_boost=0.56, shadow_tint=(0.22, 0.26, 0.40), spec_strength=0.62)
    outline_mat = create_thin_outline_material("Mat_Hanzo_Outline", color=(0.032, 0.028, 0.052, 1.0))

    body_obj = build_seamless_body_mesh("Hanzo_Body", HANZO_PROPORTIONS)
    body_obj.data.materials.append(mat_main)
    add_dynamic_outline_modifier(body_obj, outline_mat, thickness=0.0032)

    scarf_chain = [
        ("Scarf", "Chest", [
            (0.0, 0.13, 1.46), (0.0, 0.25, 1.31), (0.0, 0.35, 1.12),
            (0.0, 0.43, 0.90), (0.0, 0.50, 0.69), (0.0, 0.56, 0.50), (0.0, 0.62, 0.34),
        ])
    ]
    arm_obj = build_humanoid_armature("Hanzo", HANZO_PROPORTIONS, extra_chains=scarf_chain)

    core_bones = {b.name for b in arm_obj.data.bones if b.use_deform and not b.name.startswith("Scarf") and not b.name.startswith("Weapon")}
    bind_mesh_smooth_weights(body_obj, arm_obj, allowed_bones=core_bones, sharpness=15.0, smooth_iters=4)

    build_hanzo_armor_and_gear(arm_obj, mat_main, mat_metal, outline_mat)

    tot_verts = sum(len(o.data.vertices) for o in bpy.data.objects if o.type == 'MESH')
    tot_polys = sum(len(o.data.polygons) for o in bpy.data.objects if o.type == 'MESH')
    print(f"[char1_hanzo v2] verts={tot_verts}, base_polys={tot_polys}, bones={len(arm_obj.data.bones)}")

    out_dir = "/tmp/key-repo/dev_assets/models/char1_hanzo"
    export_model_assets(arm_obj, out_dir, "char1_hanzo")
    # Remove Blender backup file .blend1 so repo stays clean
    b1 = os.path.join(out_dir, "char1_hanzo.blend1")
    if os.path.exists(b1):
        os.remove(b1)

    if render_preview:
        render_turnaround_sheet(arm_obj, "/tmp/key-repo/dev_assets/turntables/char1_closeup_turnaround.png", title="Char 1: Hanzo Hattori (HD v2)")


if __name__ == "__main__":
    build_char1_hanzo(render_preview=True)
