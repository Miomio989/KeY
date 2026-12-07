#!/usr/bin/env python3
"""
KeY pipeline v4 - Asuka Langley (char3_asuka) Production 3D Base Model Builder.

Usage:
  xvfb-run -a blender --background --python build_asuka_v4.py -- <repo_root>
"""
import os
import sys
import math
import bmesh
import bpy
from mathutils import Vector, Matrix, Euler

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from anatomy_head_v4 import (
    lerp, build_3d_eyeballs, build_3d_eyelashes, build_3d_eyebrows,
    build_3d_ears, add_facial_shape_keys, bridge_rings, cap_ring_grid,
)
from anatomy_body_v4 import (
    female_proportions, build_anatomical_body_v4,
    add_hair_ribbon, add_lofted_shell, finalize_bmesh_object,
)
from textures_v4 import paint_asuka_suite_v4
from shaders_v4 import (
    make_anime_pbr_toon_v4, make_anime_eye_shader_v4, make_anime_hair_shader_v4,
    make_outline_material, attach_thin_outline,
)
from rig_export_v4 import (
    clear_scene, build_core_armature_v4, bind_rigid, bind_eyeballs,
    bind_body_analytical_v4, bind_chain_mesh, bind_multi_chain_mesh,
    export_character_assets_v4,
)


def build_asuka_hair_and_clips(props, m_hair, m_clip_red, m_clip_dark):
    """
    Constructs Asuka's iconic multi-layered fiery copper-orange hair faithful to
    ref/asuka-face.jpg and ref/Asuka.jpg:
      - Smooth sculpted scalp crown cap (zero bald gaps at any angle)
      - 13 asymmetrical sweeping diagonal anime bangs (leaving both sapphire eyes 100% clear!)
      - Graceful framing cheek & temple side-locks curving around her sculpted 3D ears
      - Sleek aerodynamic curved A10 neural interface wing-clips
      - Lush Verlet-ready twin ponytails (upper flare spikes + long cascading layered tails)
      - Voluminous multi-layered mid-back cascade with pointed anime tips
    """
    s = props["s"]
    z_top = props["z_head_top"]
    z_eye = props["z_eye"]
    z_chin = props["z_chin"]
    hrx = props["head_rx"]
    hry_f = props["head_ry_f"]
    hry_b = props["head_ry_b"]
    head_c = Vector((0.0, 0.005 * s, z_eye + 0.012 * s))

    # --- A. Static Scalp Cap + Diagonal Forehead Bangs + Cheek Side-Locks (bound to Head) ---
    bm_h = bmesh.new()
    uv_h = bm_h.loops.layers.uv.new("UVMap")

    # 1. Smooth volumetric cranial hair shell sitting ~4mm outside upper/back cranium
    cap_rings = []
    n_cap = 32
    cap_levels = [
        (0.995, 0.24, 0.25, 0.28, 0.008),
        (0.945, 0.62, 0.62, 0.70, 0.010),
        (0.865, 0.90, 0.88, 0.98, 0.010),
        (0.755, 1.05, 0.99, 1.10, 0.008),
        (0.625, 1.09, 0.94, 1.14, 0.014),
        (0.475, 1.04, 0.80, 1.12, 0.022),
    ]
    for (u, rxm, rfm, rbm, ysh) in cap_levels:
        z_lvl = lerp(z_chin, z_top + 0.010 * s, u)
        ring = []
        for i in range(n_cap):
            th = (2.0 * math.pi * i) / n_cap
            c, sn = math.cos(th), math.sin(th)
            # Keep forehead front (-Y) pulled smoothly above hairline below u=0.72!
            if sn < -0.15 and u < 0.78:
                z_pt = z_lvl + (-sn) * (0.78 - u) * 0.145 * s
            else:
                z_pt = z_lvl
            rx = hrx * rxm * 1.05
            ry = (hry_f * rfm if sn < 0 else hry_b * rbm) * 1.05
            x = c * rx
            y = sn * ry + ysh * s
            ring.append(bm_h.verts.new((x, y, z_pt)))
        if cap_rings:
            faces = bridge_rings(bm_h, cap_rings[-1], ring)
            for f in faces:
                for lp in f.loops:
                    v_co = lp.vert.co
                    ang = math.atan2(v_co.x, v_co.y + 1e-4)
                    uu = (ang / (2.0 * math.pi)) % 1.0
                    vv = max(0.02, min(0.85, (z_top + 0.012 * s - v_co.z) / (0.28 * s)))
                    lp[uv_h].uv = (uu, vv)
        cap_rings.append(ring)
    _, cf = cap_ring_grid(bm_h, cap_rings[0], (0.0, 0.010 * s, z_top + 0.015 * s), invert=True)
    for f in cf:
        for lp in f.loops:
            lp[uv_h].uv = (0.5, 0.02)

    # 2. Broad, silky diagonally swept anime bangs (precisely matching ref/asuka-face.jpg!)
    # Sweeping from upper-left of viewer (-X) diagonally toward lower-right (+X), leaving
    # BOTH large sapphire eyes completely open and expressive with 2 fine central wisps!
    bang_specs = [
        # (x_root, x_tip, z_tip, y_extra, width, thick)
        (-0.052, -0.076, z_eye - 0.018 * s, 0.009, 0.025, 0.009),  # broad outer viewer-left framing sweep
        (-0.036, -0.056, z_eye + 0.012 * s, 0.013, 0.026, 0.009),  # broad brow-grazing ribbon over right eye
        (-0.022, -0.034, z_eye + 0.016 * s, 0.015, 0.020, 0.008),  # inner brow sweep (reveals eyebrow!)
        (-0.012, -0.006, z_eye - 0.008 * s, 0.016, 0.012, 0.007),  # iconic sleek diagonal center wisp (asuka-face.jpg!)
        ( 0.000,  0.014, z_eye - 0.004 * s, 0.016, 0.014, 0.007),  # companion diagonal center lock sweeping slightly right
        ( 0.016,  0.036, z_eye + 0.014 * s, 0.014, 0.024, 0.008),  # broad silky sweep arching over left eye
        ( 0.038,  0.064, z_eye + 0.004 * s, 0.011, 0.026, 0.009),  # broad outer sweep toward left temple
        ( 0.056,  0.078, z_eye - 0.022 * s, 0.008, 0.022, 0.008),  # outer temple framing lock
    ]
    crown_origin = Vector((-0.012 * s, -0.010 * s, z_top + 0.010 * s))
    for (xr, xt, zt, yex, bw, bth) in bang_specs:
        pts = []
        ws, ths = [], []
        for k in range(8):
            t = k / 7.0
            x = lerp(xr * s * 0.72, xt * s, t ** 0.90)
            z = lerp(z_top + 0.006 * s, zt, t ** 1.15)
            r_x = min(0.95, abs(x) / (hrx * 1.09))
            y_base = -hry_f * 1.04 * math.sqrt(max(0.06, 1.0 - r_x * r_x))
            y = lerp(crown_origin.y, y_base - yex * s, math.sin(t * math.pi * 0.56) ** 0.70)
            if k >= 6:
                y += 0.003 * s * (k - 5)
            pts.append(Vector((x, y, z)))
            w_k = bw * s * (0.58 + 0.62 * math.sin(t * math.pi * 0.78)) * (1.0 - 0.86 * (t ** 2.4))
            ws.append(max(0.0018 * s, w_k))
            ths.append(max(0.0016 * s, bth * s * (1.0 - 0.72 * t)))
        add_hair_ribbon(bm_h, uv_h, pts, ws, ths, ref_center=head_c)

    # 3. Graceful cheek, jawline & behind-ear framing locks (full seamless side profile!)
    for side in (-1, 1):
        for (y_off, z_end, x_flare, w_sc) in [
            (-0.024, props["z_chest_top"] - 0.035 * s, 1.08, 1.10),
            (-0.006, props["z_chest_top"] - 0.078 * s, 1.14, 1.25),
            ( 0.022, props["z_chest_top"] - 0.065 * s, 1.12, 1.35),  # lush fill behind ear!
            ( 0.048, props["z_chest_top"] - 0.085 * s, 1.06, 1.40),  # rear nape curtain!
        ]:
            pts, ws, ths = [], [], []
            for k in range(8):
                t = k / 7.0
                # Hugs temple -> gracefully sweeps slightly outward around ear -> tapers delicately toward chest!
                x = side * (hrx * lerp(0.86, x_flare, math.sin(t * math.pi * 0.65)) - side * 0.004 * s * t)
                y = lerp(-0.018 * s, y_off * s - 0.014 * s * t, t)
                z = lerp(z_top - 0.028 * s, z_end, t ** 1.08)
                pts.append(Vector((x, y, z)))
                ws.append(max(0.0025 * s, 0.0155 * s * w_sc * (0.6 + 0.5 * math.sin(t * math.pi)) * (1.0 - 0.78 * t * t)))
                ths.append(max(0.0020 * s, 0.0090 * s * (1.0 - 0.70 * t)))
            add_hair_ribbon(bm_h, uv_h, pts, ws, ths, ref_center=head_c)

    hair_cap_obj = finalize_bmesh_object(bm_h, "Asuka_Hair_Cap", [m_hair], subsurf_render=1)

    # --- B. Dynamic Verlet Twin Ponytails (Left & Right) + Layered Back Hair Cascade ---
    # Anchor points right beneath the A10 clips!
    clip_L = Vector(( 0.068 * s, 0.026 * s, z_top - 0.016 * s))
    clip_R = Vector((-0.068 * s, 0.026 * s, z_top - 0.016 * s))

    tail_objs = {}
    for side, sfx, clip_p in ((1, "L", clip_L), (-1, "R", clip_R)):
        bm_t = bmesh.new()
        uv_t = bm_t.loops.layers.uv.new("UVMap")
        # 10 layered voluminous twintail locks (including signature feathery spiky upper tufts from Asuka.jpg!)
        strand_configs = [
            # (out_flare, drop_len, y_back, w_scale, upward_spike)
            (0.095, 0.42,  0.032, 1.25, 0.035),
            (0.118, 0.39,  0.010, 1.15, 0.042),
            (0.078, 0.45,  0.056, 1.30, 0.028),
            (0.105, 0.35, -0.016, 1.00, 0.038),
            (0.062, 0.43,  0.072, 1.20, 0.022),
            (0.132, 0.28,  0.024, 0.92, 0.052),  # upper outer anime feather flare!
            (0.138, 0.22, -0.004, 0.82, 0.058),  # spiky top side tuft (Asuka.jpg!)
            (0.088, 0.40,  0.042, 1.05, 0.030),
            (0.052, 0.37,  0.018, 0.95, 0.020),
            (0.122, 0.16,  0.036, 0.72, 0.064),  # crisp upper wing tuft!
        ]
        for (flare, drop, ybk, wsc, spk) in strand_configs:
            pts, ws, ths = [], [], []
            for k in range(9):
                t = k / 8.0
                # Burst gracefully upward-outward from A10 clip then cascade down smoothly!
                x = clip_p.x + side * (flare * s * (math.sin(t * math.pi * 0.62) ** 0.72) + 0.018 * s * (t ** 1.6))
                y = clip_p.y + lerp(0.0, ybk * s, t ** 0.8) + 0.018 * s * math.sin(t * math.pi)
                z = clip_p.z + spk * s * math.sin(min(1.0, t * 2.4) * math.pi) - drop * s * (t ** 1.38)
                pts.append(Vector((x, y, z)))
                ws.append(max(0.0022 * s, 0.021 * s * wsc * (0.45 + 0.80 * math.sin(t * math.pi * 0.75)) * (1.0 - 0.82 * t * t)))
                ths.append(max(0.0020 * s, 0.012 * s * wsc * (1.0 - 0.72 * t)))
            add_hair_ribbon(bm_t, uv_t, pts, ws, ths, ref_center=clip_p)
        tail_objs[sfx] = finalize_bmesh_object(bm_t, f"Asuka_Twintail_{sfx}", [m_hair], subsurf_render=1)

    # Full layered back hair cascade (matching ref/Asuka.jpg back view!)
    bm_bk = bmesh.new()
    uv_bk = bm_bk.loops.layers.uv.new("UVMap")
    for idx in range(13):
        u_f = -1.0 + 2.0 * (idx / 12.0)  # -1..+1 across back of head
        # Jagged anime silhouette lengths (longer in center, feathered steps toward sides!)
        drop = (0.40 - 0.09 * abs(u_f) + 0.028 * math.sin(idx * 2.1)) * s
        pts, ws, ths = [], [], []
        for k in range(9):
            t = k / 8.0
            x = u_f * (hrx * 1.05 + 0.052 * s * (t ** 0.9))
            # Cleans over back of neck & shoulder blades with ZERO torso clipping!
            y = hry_b * (1.00 - 0.14 * u_f * u_f) + 0.024 * s * math.sin(t * math.pi * 0.75) + 0.026 * s * t
            z = lerp(z_top - 0.024 * s, z_top - 0.024 * s - drop, t ** 1.08)
            pts.append(Vector((x, y, z)))
            ws.append(max(0.0028 * s, 0.024 * s * (0.75 + 0.45 * math.sin(t * math.pi * 0.7)) * (1.0 - 0.80 * t * t)))
            ths.append(max(0.0022 * s, 0.011 * s * (1.0 - 0.68 * t)))
        add_hair_ribbon(bm_bk, uv_bk, pts, ws, ths, ref_center=head_c)
    back_hair_obj = finalize_bmesh_object(bm_bk, "Asuka_Hair_Back", [m_hair], subsurf_render=1)

    # --- C. Iconic Crown-Hugging Aerodynamic A10 Neural Clips (ref/Asuka.jpg & asuka-face.jpg!) ---
    bm_cl = bmesh.new()
    uv_cl = bm_cl.loops.layers.uv.new("UVMap")
    for side, clip_p in ((1, clip_L), (-1, clip_R)):
        # Hugs snugly against upper side of crown (curved faceted triangular wing pod, NOT tall jellybeans!)
        base_p = Vector((side * 0.062 * s, 0.012 * s, z_top - 0.018 * s))
        rot_c = (math.radians(-18), math.radians(side * 48), math.radians(-side * 14))
        outer_slices = [
            (base_p + Vector((-side * 0.008 * s, -0.004 * s, -0.006 * s)), 0.009 * s, 0.018 * s, rot_c, 2.8),
            (base_p + Vector(( side * 0.008 * s,  0.002 * s,  0.008 * s)), 0.013 * s, 0.025 * s, rot_c, 3.0),
            (base_p + Vector(( side * 0.018 * s,  0.006 * s,  0.019 * s)), 0.011 * s, 0.022 * s, rot_c, 3.0),
            (base_p + Vector(( side * 0.024 * s,  0.008 * s,  0.026 * s)), 0.004 * s, 0.012 * s, rot_c, 2.4),
        ]
        add_lofted_shell(bm_cl, uv_cl, outer_slices, n_seg=16, mat_idx=0)
        inner_slices = [
            (base_p + Vector(( side * 0.004 * s, -0.006 * s,  0.005 * s)), 0.006 * s, 0.016 * s, rot_c, 3.0),
            (base_p + Vector(( side * 0.016 * s, -0.002 * s,  0.018 * s)), 0.005 * s, 0.014 * s, rot_c, 3.0),
        ]
        add_lofted_shell(bm_cl, uv_cl, inner_slices, n_seg=12, mat_idx=1)
    clips_obj = finalize_bmesh_object(bm_cl, "Asuka_A10_Clips", [m_clip_red, m_clip_dark], subsurf_render=1)

    return hair_cap_obj, tail_objs, back_hair_obj, clips_obj, clip_L, clip_R


def build_asuka_plugsuit_hardware(props, joints, m_cuff, m_collar_blue, m_metal_dark):
    """
    Adds crisp 3D sculptural hard-surface plugsuit components (zero flat stickers!):
      - Thick beveled crimson-orange wrist interface rings (Asuka.jpg & asuka-extra.jpg!)
      - Raised ribbed cobalt-blue neck collar ring & twin blue chest chevron fasteners (asuka-face.jpg!)
      - 4 beveled metallic circular pressure-valve pods (deltoids & lower ribs)
    """
    s = props["s"]
    objs = []

    # 1. Beveled 3D Wrist Interface Cuffs (bound to Forearm_L / Forearm_R)
    for side, sfx in ((1, "L"), (-1, "R")):
        el = joints[f"el_{sfx.lower()}"]
        wr = joints[f"wr_{sfx.lower()}"]
        axis = (wr - el).normalized()
        rot_e = Vector((0, 0, 1)).rotation_difference(axis).to_euler()
        bm = bmesh.new()
        uv = bm.loops.layers.uv.new("UVMap")
        c_pos = wr - axis * (0.022 * s)
        # Sculpted stepped interface ring flaring dramatically like Asuka.jpg!
        slices = [
            (c_pos - axis * (0.018 * s), 0.032 * s, 0.028 * s, rot_e, 2.3),
            (c_pos - axis * (0.011 * s), 0.044 * s, 0.038 * s, rot_e, 2.4),
            (c_pos + axis * (0.004 * s), 0.045 * s, 0.039 * s, rot_e, 2.4),
            (c_pos + axis * (0.012 * s), 0.031 * s, 0.027 * s, rot_e, 2.3),
        ]
        add_lofted_shell(bm, uv, slices, n_seg=24, mat_idx=0)
        objs.append((finalize_bmesh_object(bm, f"Asuka_WristCuff_{sfx}", [m_cuff], subsurf_render=1), f"Forearm_{sfx}"))

    # 2. Raised 3D Ribbed Cobalt Collar Rim (bound to Neck)
    bm_c = bmesh.new()
    uv_c = bm_c.loops.layers.uv.new("UVMap")
    ny = 0.012 * s
    collar_slices = [
        ((0.0, ny, 1.404 * s), 0.048 * s, 0.048 * s, None, 2.0),
        ((0.0, ny, 1.418 * s), 0.045 * s, 0.046 * s, None, 2.0),
        ((0.0, ny, 1.440 * s), 0.043 * s, 0.045 * s, None, 2.0),
        ((0.0, ny, 1.452 * s), 0.046 * s, 0.047 * s, None, 2.0),
        ((0.0, ny, 1.456 * s), 0.041 * s, 0.043 * s, None, 2.0),
    ]
    add_lofted_shell(bm_c, uv_c, collar_slices, n_seg=32, closed_ends=False, mat_idx=0)
    objs.append((finalize_bmesh_object(bm_c, "Asuka_CollarRim", [m_collar_blue], subsurf_render=1), "Neck"))

    # 3. 3D Circular Metallic Pressure Valves on under-bust ribs & deltoids (bound to Chest)
    bm_v = bmesh.new()
    uv_v = bm_v.loops.layers.uv.new("UVMap")
    valve_locs = [
        ( 0.082 * s, -0.095 * s, 1.182 * s, (math.radians(82), 0, math.radians(-26))),
        (-0.082 * s, -0.095 * s, 1.182 * s, (math.radians(82), 0, math.radians( 26))),
        ( 0.145 * s, -0.056 * s, 1.345 * s, (math.radians(70), 0, math.radians(-52))),
        (-0.145 * s, -0.056 * s, 1.345 * s, (math.radians(70), 0, math.radians( 52))),
    ]
    for (vx, vy, vz, vrot) in valve_locs:
        r_m = Euler(vrot, 'XYZ').to_matrix()
        n_dir = r_m @ Vector((0, 0, 1))
        p = Vector((vx, vy, vz))
        add_lofted_shell(bm_v, uv_v, [
            (p - n_dir * (0.004 * s), 0.014 * s, 0.014 * s, vrot, 2.0),
            (p + n_dir * (0.004 * s), 0.013 * s, 0.013 * s, vrot, 2.0),
            (p + n_dir * (0.006 * s), 0.009 * s, 0.009 * s, vrot, 2.0),
        ], n_seg=16, mat_idx=0)
    objs.append((finalize_bmesh_object(bm_v, "Asuka_PressureValves", [m_metal_dark], subsurf_render=1), "Chest"))

    return objs


def build_spear_of_longinus(grip_p, blade_axis, mats):
    """
    Constructs Asuka's iconic crimson metallic Spear of Longinus (ref/Asuka.jpg!):
      - Slender crimson lower polearm shaft
      - Sculpted double-helix twisted mid-shaft
      - Asymmetric jagged crimson twin-pronged metallic lance head with central crystalline rib!
    """
    bm = bmesh.new()
    uv = bm.loops.layers.uv.new("UVMap")
    ax = blade_axis.normalized()
    up = Vector((0, 0, 1))
    side = ax.cross(up)
    if side.length < 1e-4:
        side = Vector((1, 0, 0))
    side.normalize()
    # Right-handed orthonormal basis: side x ortho = ax => ortho = ax x side (det == +1, zero twist!)
    ortho = ax.cross(side).normalized()
    rot_base = Matrix((side, ortho, ax)).transposed().to_euler()

    # 1. Rear butt polearm shaft (-0.88m -> +0.40m)
    shaft_slices = [
        (grip_p - ax * 0.90, 0.007, 0.007, rot_base, 2.0),
        (grip_p - ax * 0.82, 0.013, 0.013, rot_base, 2.0),
        (grip_p + ax * 0.00, 0.014, 0.014, rot_base, 2.0),
        (grip_p + ax * 0.42, 0.015, 0.015, rot_base, 2.0),
    ]
    add_lofted_shell(bm, uv, shaft_slices, n_seg=14, mat_idx=0)

    # 2. Iconic Double-Helix Twisted Shaft Coils (+0.34m -> +0.86m)
    for strand in (0, 1):
        h_slices = []
        n_st = 22
        for k in range(n_st):
            t = k / (n_st - 1)
            dist = lerp(0.32, 0.88, t)
            ang = t * math.pi * 5.5 + strand * math.pi
            rad = lerp(0.015, 0.025, t)
            off = side * (math.cos(ang) * rad) + ortho * (math.sin(ang) * rad)
            r_c = lerp(0.0085, 0.011, t)
            h_slices.append((grip_p + ax * dist + off, r_c, r_c, rot_base, 2.2))
        add_lofted_shell(bm, uv, h_slices, n_seg=10, mat_idx=0)

    # 3. Asymmetric Jagged Twin-Pronged Spear Head (+0.86m -> +1.52m, matching ref/Asuka.jpg!)
    for prong_s, prong_len, flare in ((1.0, 0.64, 0.088), (-1.0, 0.56, 0.072)):
        p_slices = [
            (grip_p + ax * 0.85 + side * (prong_s * 0.020), 0.016, 0.010, rot_base, 2.6),
            (grip_p + ax * 0.98 + side * (prong_s * flare), 0.026, 0.011, rot_base, 2.8),
            (grip_p + ax * 1.14 + side * (prong_s * flare * 0.72), 0.020, 0.009, rot_base, 2.8),
            (grip_p + ax * (0.86 + prong_len * 0.78) + side * (prong_s * 0.024), 0.011, 0.006, rot_base, 2.8),
            (grip_p + ax * (0.86 + prong_len) + side * (prong_s * 0.006), 0.002, 0.002, rot_base, 2.0),
        ]
        add_lofted_shell(bm, uv, p_slices, n_seg=10, mat_idx=1)

    # Central crystalline dagger barb inside fork
    barb_slices = [
        (grip_p + ax * 0.86, 0.020, 0.012, rot_base, 2.6),
        (grip_p + ax * 1.04, 0.014, 0.008, rot_base, 2.8),
        (grip_p + ax * 1.24, 0.003, 0.002, rot_base, 2.0),
    ]
    add_lofted_shell(bm, uv, barb_slices, n_seg=8, mat_idx=1)

    return finalize_bmesh_object(bm, "Asuka_Spear_Longinus", mats, subsurf_render=0)


def build_asuka_v4(repo_root):
    clear_scene()
    props = female_proportions(height=1.68, bust=1.06, hip_scale=1.03, waist_scale=0.95, heel_h=0.024)
    s = props["s"]
    out_dir = os.path.join(repo_root, "dev_assets", "models", "char3_asuka")
    tex_dir = os.path.join(out_dir, "textures")
    tex = paint_asuka_suite_v4(tex_dir, props)

    # --- Production PBR+Toon Materials ---
    m_plugsuit = make_anime_pbr_toon_v4(
        "Asuka_Plugsuit",
        albedo_path=tex["body_albedo"],
        spec_path=tex["body_spec"],
        normal_path=tex["body_normal"],
        disp_path=tex["body_disp"],
        emissive_path=tex["body_emissive"],
        shadow_tint=(0.48, 0.16, 0.28),
        deep_shadow_tint=(0.24, 0.06, 0.14),
        spec_strength=0.82,
        spec_roughness=0.14,
        spec_cut=0.72,
        rim_color=(0.72, 0.22, 0.26),
        rim_strength=0.34,
        normal_strength=0.70,
        bump_strength=0.16,
    )
    m_face = make_anime_pbr_toon_v4(
        "Asuka_Face",
        albedo_path=tex["face"]["albedo"],
        spec_path=tex["face"]["spec"],
        normal_path=tex["face"]["normal"],
        disp_path=tex["face"]["disp"],
        shadow_tint=(0.84, 0.64, 0.62),
        deep_shadow_tint=(0.70, 0.46, 0.48),
        spec_strength=0.22,
        spec_roughness=0.18,
        spec_cut=0.76,
        rim_color=(0.68, 0.46, 0.48),
        rim_strength=0.12,
        is_skin=True,
        normal_strength=0.42,
        bump_strength=0.07,
    )
    m_eye = make_anime_eye_shader_v4("Asuka_Eyes_Mat", tex["eye"])
    m_lash = make_anime_pbr_toon_v4(
        "Asuka_Eyelashes_Mat",
        base_color=(0.07, 0.035, 0.045, 1.0),
        shadow_tint=(0.04, 0.02, 0.03),
        deep_shadow_tint=(0.02, 0.01, 0.02),
        spec_strength=0.05,
        rim_strength=0.0,
    )
    m_brow = make_anime_pbr_toon_v4(
        "Asuka_Eyebrows_Mat",
        base_color=(0.46, 0.19, 0.09, 1.0),
        shadow_tint=(0.30, 0.11, 0.06),
        deep_shadow_tint=(0.20, 0.07, 0.04),
        spec_strength=0.04,
        rim_strength=0.0,
    )
    m_hair = make_anime_hair_shader_v4(
        "Asuka_Hair_Mat",
        tex["hair"]["albedo"],
        tex["hair"]["normal"],
        shadow_tint=(0.56, 0.24, 0.18),
        rim_color=(0.95, 0.56, 0.16),
    )
    m_cuff = make_anime_pbr_toon_v4(
        "Asuka_OrangeCuff",
        base_color=(0.95, 0.32, 0.06, 1.0),
        shadow_tint=(0.52, 0.14, 0.08),
        deep_shadow_tint=(0.28, 0.06, 0.05),
        spec_strength=0.78,
        spec_roughness=0.14,
        rim_color=(0.95, 0.52, 0.20),
        rim_strength=0.32,
    )
    m_collar_blue = make_anime_pbr_toon_v4(
        "Asuka_CobaltCollar",
        base_color=(0.09, 0.18, 0.50, 1.0),
        shadow_tint=(0.05, 0.08, 0.26),
        deep_shadow_tint=(0.03, 0.04, 0.16),
        spec_strength=0.72,
        spec_roughness=0.16,
        rim_color=(0.35, 0.52, 0.95),
        rim_strength=0.28,
    )
    m_metal_dark = make_anime_pbr_toon_v4(
        "Asuka_DarkMetal",
        base_color=(0.14, 0.15, 0.19, 1.0),
        shadow_tint=(0.06, 0.07, 0.10),
        deep_shadow_tint=(0.03, 0.03, 0.05),
        spec_strength=0.80,
        spec_roughness=0.20,
        metallic_band=True,
    )
    m_clip_red = make_anime_pbr_toon_v4(
        "Asuka_A10_Red",
        base_color=(0.86, 0.10, 0.08, 1.0),
        shadow_tint=(0.42, 0.06, 0.10),
        deep_shadow_tint=(0.22, 0.03, 0.06),
        spec_strength=0.85,
        spec_roughness=0.14,
    )
    m_spear_dark = make_anime_pbr_toon_v4(
        "Asuka_Spear_Shaft",
        base_color=(0.66, 0.07, 0.09, 1.0),
        shadow_tint=(0.30, 0.04, 0.08),
        deep_shadow_tint=(0.14, 0.02, 0.05),
        spec_strength=0.82,
        spec_roughness=0.18,
        metallic_band=True,
        rim_color=(0.95, 0.30, 0.34),
        rim_strength=0.40,
    )
    m_spear_blade = make_anime_pbr_toon_v4(
        "Asuka_Spear_Blade",
        base_color=(0.86, 0.12, 0.14, 1.0),
        shadow_tint=(0.38, 0.05, 0.10),
        deep_shadow_tint=(0.18, 0.02, 0.06),
        spec_strength=0.92,
        spec_roughness=0.12,
        metallic_band=True,
        rim_color=(1.00, 0.45, 0.42),
        rim_strength=0.46,
    )
    m_outline = make_outline_material("Asuka_Outline", (0.14, 0.03, 0.05, 1.0))
    m_hair_outline = make_outline_material("Asuka_Hair_Outline", (0.28, 0.09, 0.04, 1.0))

    # --- 1. Unified Seamless 64-Ring Anatomical Body + Sculpted 3D Anime Head ---
    body_obj, joints, lm, eye_centers = build_anatomical_body_v4(
        "Asuka_Body", props, style="asuka", is_hooded=False, heel_style="plugsuit", arm_drop_deg=50.0
    )
    body_obj.data.materials.append(m_plugsuit)
    body_obj.data.materials.append(m_face)

    # --- 2. Separate 3D Sculpted Eyeballs, Eyelashes, Eyebrows & Ears! ---
    eye_obj, eye_vranges = build_3d_eyeballs("Asuka_Eyes", props, lm, eye_centers, m_eye)
    lash_obj = build_3d_eyelashes("Asuka_Eyelashes", props, lm, eye_centers, m_lash)
    brow_obj = build_3d_eyebrows("Asuka_Eyebrows", props, lm, m_brow, fierce=0.36)
    ear_obj = build_3d_ears("Asuka_Ears", props, lm, m_face)
    attach_thin_outline(ear_obj, m_outline, thickness=0.0008)

    # Synchronized Facial Animation Shape Keys!
    add_facial_shape_keys(body_obj, lash_obj, brow_obj, props, lm)

    # --- 3. Multi-Layered Copper-Orange Hair + Aerodynamic A10 Clips ---
    hair_cap, tail_objs, back_hair, clips_obj, clip_L, clip_R = build_asuka_hair_and_clips(
        props, m_hair, m_clip_red, m_metal_dark
    )
    for h_ob in (hair_cap, tail_objs["L"], tail_objs["R"], back_hair):
        attach_thin_outline(h_ob, m_hair_outline, thickness=0.0010)
    attach_thin_outline(clips_obj, m_outline, thickness=0.0012)

    # --- 4. 3D Plugsuit Hardware (Wrist Cuffs, Collar, Pressure Valves) ---
    hw_objs = build_asuka_plugsuit_hardware(props, joints, m_cuff, m_collar_blue, m_metal_dark)
    for hw_ob, _ in hw_objs:
        attach_thin_outline(hw_ob, m_outline, thickness=0.0012)

    # --- 5. Verlet Physics Hair Chains + Hierarchical Armature ---
    def make_chain(p0, dp, n):
        return [tuple(p0 + dp * (i / n)) for i in range(n + 1)]

    z_top = props["z_head_top"]
    chains = {
        "HairL": {
            "parent": "Head", "stiff": 0.18, "damp": 0.88,
            "pts": make_chain(clip_L + Vector((0.025 * s, 0.015 * s, 0.0)), Vector((0.085 * s, 0.035 * s, -0.40 * s)), 5),
        },
        "HairR": {
            "parent": "Head", "stiff": 0.18, "damp": 0.88,
            "pts": make_chain(clip_R + Vector((-0.025 * s, 0.015 * s, 0.0)), Vector((-0.085 * s, 0.035 * s, -0.40 * s)), 5),
        },
        "HairBack": {
            "parent": "Head", "stiff": 0.22, "damp": 0.90,
            "pts": make_chain(Vector((0.0, props["head_ry_b"] * 1.05, z_top - 0.06 * s)), Vector((0.0, 0.045 * s, -0.36 * s)), 4),
        },
    }
    arm_obj, grip_p, blade_axis = build_core_armature_v4(
        "char3_asuka_Armature", props, joints, eye_centers, chains, weapon_len=1.45
    )

    # --- 6. Spear of Longinus ---
    spear_obj = build_spear_of_longinus(grip_p, blade_axis, [m_spear_dark, m_spear_blade])
    attach_thin_outline(spear_obj, m_outline, thickness=0.0014)

    # --- 7. Bind Everything Cleanly to Armature ---
    bind_body_analytical_v4(body_obj, arm_obj, props)
    attach_thin_outline(body_obj, m_outline, thickness=0.0011, mask_vg_name="OutlineMask")
    bind_eyeballs(eye_obj, arm_obj, eye_vranges)
    bind_rigid(lash_obj, arm_obj, "Head")
    bind_rigid(brow_obj, arm_obj, "Head")
    bind_rigid(ear_obj, arm_obj, "Head")
    bind_rigid(hair_cap, arm_obj, "Head")
    bind_rigid(clips_obj, arm_obj, "Head")
    bind_chain_mesh(tail_objs["L"], arm_obj, "HairL", "Head", 5, root_anchor_dist=0.045 * s)
    bind_chain_mesh(tail_objs["R"], arm_obj, "HairR", "Head", 5, root_anchor_dist=0.045 * s)
    bind_chain_mesh(back_hair, arm_obj, "HairBack", "Head", 4, root_anchor_dist=0.065 * s)
    for hw_ob, bname in hw_objs:
        bind_rigid(hw_ob, arm_obj, bname)
    bind_rigid(spear_obj, arm_obj, "Weapon_R")

    # --- 8. Export (.blend, .glb, .obj, rig_meta.json) & Render 5-Angle + Face QC Sheets ---
    export_character_assets_v4(repo_root, "char3_asuka", arm_obj, props, chains)
    return out_dir


if __name__ == "__main__":
    argv = sys.argv
    args = argv[argv.index("--") + 1:] if "--" in argv else []
    repo = args[0] if args else os.path.abspath(os.path.join(HERE, "..", ".."))
    build_asuka_v4(repo)
