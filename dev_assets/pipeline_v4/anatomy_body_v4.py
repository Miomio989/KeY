"""
KeY pipeline v4 - High-Resolution Sculpted Quad-Topology Anatomical Body, Hair, Armor & Cloth Builder.

Upgrades over v3:
  - 64-segment seamless torso-to-neck-to-head quad topology (matches anatomy_head_v4.py 1:1!)
  - Refined anatomical proportions derived directly from ref/Asuka.jpg, ref/asuka-extra.jpg,
    ref/char1.png, and ref/char2.png:
      * Slender rear-set neck with sculpted clavicles & suprasternal notch
      * Sculpted anatomical female bust, sternum valley, toned waist/obliques/navel,
        voluptuous athletic hips, natural gluteal cleft & subgluteal fold, teardrop thighs,
        defined knees/calves, slender ankles, arched boots/heels strictly flat at Z=0
      * Heroic muscular male shinobi V-taper (broad deltoids/pecs/lats, tapered waist,
        powerful quads/calves, planted tabi boots)
  - Exact analytical face UV projector shared with textures_v4.py for sub-millimeter alignment
    between 3D sculpted eyelids/nose/lips/ears and 2K painted albedo/normal/displacement maps!
"""
import math
import bmesh
import bpy
from mathutils import Vector, Matrix, Euler

from anatomy_head_v4 import (
    lerp, clamp, smoothstep, gauss, superellipse_pt, bridge_rings, cap_ring_grid,
    build_sculpted_head_mesh,
)


# ---------------------------------------------------------------------------
# Anatomical Proportions (AAA 7.6-7.8 head fighting-game silhouettes)
# ---------------------------------------------------------------------------
def female_proportions(height=1.68, bust=1.0, hip_scale=1.06, waist_scale=0.95, heel_h=0.025):
    """
    Athletic anime hourglass female proportions matching ref/Asuka.jpg & ref/asuka-extra.jpg
    (and adaptable for Charlotte's regal knight stature).
    """
    s = height / 1.68
    return {
        "gender": "F",
        "height": height,
        "s": s,
        "heel_h": heel_h * s,
        "z_ankle": 0.088 * s + heel_h * s * 0.45,
        "z_calf": 0.308 * s,
        "z_knee": 0.468 * s,
        "z_thigh_mid": 0.678 * s,
        "z_crotch": 0.834 * s,
        "z_pelvis": 0.918 * s,
        "z_waist": 1.092 * s,
        "z_bust": 1.252 * s,
        "z_chest_top": 1.350 * s,
        "z_shoulder": 1.354 * s,
        "z_neck_base": 1.396 * s,
        "z_neck_top": 1.462 * s,
        "z_chin": 1.456 * s,
        "z_eye": 1.560 * s,
        "z_head_top": 1.676 * s,
        "hip_x": 0.094 * s * hip_scale,
        "ankle_x": 0.086 * s,
        "shoulder_x": 0.146 * s,
        "arm_len_u": 0.256 * s,
        "arm_len_f": 0.234 * s,
        "bust_amp": 0.052 * s * bust,
        "hip_scale": hip_scale,
        # Torso slices: (z, rx, ry_front, ry_back, y_off, n_exp)
        # Note subtle rear-set neck (y_off = +0.012*s) for crisp jawline silhouette!
        "torso_slices": [
            (0.840 * s, 0.158 * s * hip_scale, 0.096 * s, 0.116 * s * hip_scale,  0.004 * s, 2.25),
            (0.885 * s, 0.172 * s * hip_scale, 0.100 * s, 0.128 * s * hip_scale,  0.008 * s, 2.15),
            (0.935 * s, 0.168 * s * hip_scale, 0.096 * s, 0.122 * s * hip_scale,  0.006 * s, 2.10),
            (0.985 * s, 0.140 * s * hip_scale, 0.088 * s, 0.098 * s,             -0.002 * s, 2.05),
            (1.038 * s, 0.112 * s * waist_scale, 0.082 * s, 0.084 * s,           -0.007 * s, 2.00),
            (1.092 * s, 0.098 * s * waist_scale, 0.078 * s, 0.078 * s,           -0.009 * s, 2.00),  # slender sculpted waist
            (1.148 * s, 0.112 * s,             0.086 * s, 0.086 * s,             -0.005 * s, 2.05),
            (1.202 * s, 0.128 * s,             0.095 * s, 0.094 * s,             -0.001 * s, 2.10),  # under-bust ribcage
            (1.252 * s, 0.136 * s,             0.098 * s, 0.096 * s,              0.002 * s, 2.12),  # bust line
            (1.304 * s, 0.143 * s,             0.090 * s, 0.092 * s,              0.006 * s, 2.20),  # upper chest / pec slope
            (1.352 * s, 0.146 * s,             0.074 * s, 0.078 * s,              0.009 * s, 2.30),  # clavicles / shoulder top
            (1.386 * s, 0.094 * s,             0.056 * s, 0.060 * s,              0.011 * s, 2.10),  # trapezius blend
            (1.410 * s, 0.041 * s,             0.040 * s, 0.043 * s,              0.012 * s, 2.00),  # neck base (slender!)
            (1.438 * s, 0.0365 * s,            0.037 * s, 0.040 * s,              0.012 * s, 2.00),  # mid neck
            (1.462 * s, 0.0365 * s,            0.037 * s, 0.040 * s,              0.012 * s, 2.00),  # top neck -> joins submental rings!
        ],
        # Leg slices: (z, rx, ry_f, ry_b, x_center, y_center)
        "leg_slices": [
            (0.842 * s, 0.086 * s * hip_scale, 0.090 * s, 0.098 * s * hip_scale, 0.092 * s * hip_scale,  0.005 * s),
            (0.775 * s, 0.083 * s * hip_scale, 0.087 * s, 0.092 * s * hip_scale, 0.096 * s * hip_scale,  0.002 * s),
            (0.685 * s, 0.072 * s * hip_scale, 0.078 * s, 0.078 * s,             0.093 * s,             -0.002 * s),
            (0.585 * s, 0.059 * s,             0.064 * s, 0.062 * s,             0.090 * s,             -0.006 * s),
            (0.502 * s, 0.049 * s,             0.055 * s, 0.051 * s,             0.087 * s,             -0.008 * s),
            (0.464 * s, 0.046 * s,             0.051 * s, 0.049 * s,             0.086 * s,             -0.007 * s),
            (0.408 * s, 0.048 * s,             0.048 * s, 0.058 * s,             0.086 * s,              0.004 * s),
            (0.322 * s, 0.053 * s,             0.045 * s, 0.068 * s,             0.086 * s,              0.013 * s),
            (0.224 * s, 0.040 * s,             0.039 * s, 0.050 * s,             0.086 * s,              0.009 * s),
            (0.132 * s, 0.030 * s,             0.035 * s, 0.037 * s,             0.086 * s,              0.004 * s),
            (0.084 * s, 0.031 * s,             0.038 * s, 0.038 * s,             0.086 * s,              0.002 * s),
        ],
        "arm_profile": [
            (0.00, 0.044 * s, 0.046 * s),
            (0.08, 0.042 * s, 0.043 * s),
            (0.22, 0.038 * s, 0.039 * s),
            (0.40, 0.034 * s, 0.035 * s),
            (0.51, 0.032 * s, 0.033 * s),
            (0.64, 0.035 * s, 0.035 * s),
            (0.82, 0.027 * s, 0.025 * s),
            (0.95, 0.023 * s, 0.020 * s),
            (1.00, 0.022 * s, 0.019 * s),
        ],
        "head_rx": 0.0745 * s,
        "head_ry_f": 0.0895 * s,
        "head_ry_b": 0.0955 * s,
        "head_h": 0.220 * s,
    }


def male_proportions(height=1.78):
    """Heroic athletic shinobi male proportions (7.8 heads tall, crisp V-taper, muscular limbs)."""
    s = height / 1.78
    return {
        "gender": "M",
        "height": height,
        "s": s,
        "heel_h": 0.008 * s,
        "z_ankle": 0.088 * s,
        "z_calf": 0.318 * s,
        "z_knee": 0.488 * s,
        "z_thigh_mid": 0.700 * s,
        "z_crotch": 0.860 * s,
        "z_pelvis": 0.950 * s,
        "z_waist": 1.120 * s,
        "z_bust": 1.318 * s,
        "z_chest_top": 1.422 * s,
        "z_shoulder": 1.422 * s,
        "z_neck_base": 1.472 * s,
        "z_neck_top": 1.542 * s,
        "z_chin": 1.535 * s,
        "z_eye": 1.652 * s,
        "z_head_top": 1.778 * s,
        "hip_x": 0.104 * s,
        "ankle_x": 0.102 * s,
        "shoulder_x": 0.215 * s,
        "arm_len_u": 0.298 * s,
        "arm_len_f": 0.268 * s,
        "bust_amp": 0.028 * s,
        "hip_scale": 1.0,
        "torso_slices": [
            (0.868 * s, 0.170 * s, 0.108 * s, 0.118 * s,  0.002 * s, 2.30),
            (0.928 * s, 0.174 * s, 0.112 * s, 0.122 * s,  0.004 * s, 2.30),
            (1.005 * s, 0.156 * s, 0.106 * s, 0.108 * s, -0.002 * s, 2.25),
            (1.088 * s, 0.146 * s, 0.104 * s, 0.104 * s, -0.004 * s, 2.20),
            (1.168 * s, 0.166 * s, 0.114 * s, 0.116 * s, -0.002 * s, 2.35),
            (1.248 * s, 0.192 * s, 0.128 * s, 0.126 * s,  0.000 * s, 2.45),
            (1.320 * s, 0.214 * s, 0.136 * s, 0.130 * s,  0.002 * s, 2.55),
            (1.380 * s, 0.222 * s, 0.122 * s, 0.120 * s,  0.004 * s, 2.55),
            (1.428 * s, 0.200 * s, 0.096 * s, 0.100 * s,  0.008 * s, 2.40),
            (1.464 * s, 0.122 * s, 0.072 * s, 0.076 * s,  0.010 * s, 2.20),
            (1.490 * s, 0.060 * s, 0.058 * s, 0.062 * s,  0.012 * s, 2.00),
            (1.518 * s, 0.056 * s, 0.056 * s, 0.060 * s,  0.012 * s, 2.00),
            (1.542 * s, 0.057 * s, 0.057 * s, 0.061 * s,  0.012 * s, 2.00),
        ],
        "leg_slices": [
            (0.868 * s, 0.094 * s, 0.100 * s, 0.106 * s, 0.102 * s,  0.003 * s),
            (0.788 * s, 0.102 * s, 0.108 * s, 0.106 * s, 0.108 * s,  0.000 * s),
            (0.692 * s, 0.098 * s, 0.102 * s, 0.098 * s, 0.106 * s, -0.003 * s),
            (0.588 * s, 0.078 * s, 0.082 * s, 0.078 * s, 0.102 * s, -0.005 * s),
            (0.512 * s, 0.059 * s, 0.065 * s, 0.060 * s, 0.102 * s, -0.007 * s),
            (0.472 * s, 0.056 * s, 0.060 * s, 0.058 * s, 0.102 * s, -0.006 * s),
            (0.418 * s, 0.060 * s, 0.058 * s, 0.070 * s, 0.102 * s,  0.004 * s),
            (0.326 * s, 0.067 * s, 0.056 * s, 0.080 * s, 0.102 * s,  0.013 * s),
            (0.222 * s, 0.050 * s, 0.048 * s, 0.058 * s, 0.102 * s,  0.008 * s),
            (0.132 * s, 0.040 * s, 0.044 * s, 0.046 * s, 0.102 * s,  0.004 * s),
            (0.084 * s, 0.041 * s, 0.048 * s, 0.048 * s, 0.102 * s,  0.002 * s),
        ],
        "arm_profile": [
            (0.00, 0.068 * s, 0.070 * s),
            (0.10, 0.066 * s, 0.066 * s),
            (0.26, 0.062 * s, 0.064 * s),
            (0.42, 0.054 * s, 0.054 * s),
            (0.52, 0.050 * s, 0.050 * s),
            (0.66, 0.058 * s, 0.056 * s),
            (0.84, 0.044 * s, 0.040 * s),
            (0.95, 0.037 * s, 0.033 * s),
            (1.00, 0.036 * s, 0.031 * s),
        ],
        "head_rx": 0.082 * s,
        "head_ry_f": 0.097 * s,
        "head_ry_b": 0.104 * s,
        "head_h": 0.243 * s,
    }


# ---------------------------------------------------------------------------
# Shared Exact UV Projectors (guarantees 0.0mm alignment between 3D mesh & 2K textures!)
# ---------------------------------------------------------------------------
def head_world_to_uv(x, y, z, props):
    """Exact cylindrical-blended front-face UV projection used by BOTH mesh & texture painter."""
    s = props["s"]
    z_chin = props["z_chin"]
    z_top = props["z_head_top"]
    # Mild angular wrap around front (-Y) so cheeks & nose wings never distort!
    ang = math.atan2(x, max(0.022 * s, -y + 0.022 * s))
    u = 0.50 + (ang / (math.pi * 0.46)) * 0.45
    v = 0.08 + ((z - (z_chin - 0.008 * s)) / (z_top - (z_chin - 0.008 * s) + 1e-6)) * 0.86
    return clamp(u, 0.002, 0.998), clamp(v, 0.002, 0.998)


def body_world_to_uv(x, z, props, back=False):
    s = props["s"]
    z_max = props["z_neck_top"] + 0.01 * s
    xn = clamp(x / (0.62 * s), -1.0, 1.0)
    v = 0.02 + clamp(z / (z_max + 1e-6), 0.0, 1.0) * 0.95
    u = (0.75 - xn * 0.23) if back else (0.25 + xn * 0.23)
    return clamp(u, 0.002, 0.998), clamp(v, 0.002, 0.998)


# ---------------------------------------------------------------------------
# Sculpted Legs + Boots/Heels (Watertight, Ground-Locked at Z = 0.000)
# ---------------------------------------------------------------------------
def build_leg_mesh(bm, props, side=1, heel_style="flat", n_seg=28):
    s = props["s"]
    is_f = props["gender"] == "F"
    rings = []
    slices = props["leg_slices"]
    top_z, top_rx, top_rf, top_rb, top_xc, top_yc = slices[0]
    hip_cup = [
        (top_z + 0.088 * s, top_rx * 0.54, top_rf * 0.64, top_rb * 0.72, top_xc * 0.52, top_yc + 0.004 * s),
        (top_z + 0.046 * s, top_rx * 0.90, top_rf * 0.92, top_rb * 0.96, top_xc * 0.80, top_yc + 0.005 * s),
    ]
    all_slices = hip_cup + slices

    for (z, rx, rf, rb, xc, yc) in all_slices:
        ring = []
        for i in range(n_seg):
            theta = (2.0 * math.pi * i) / n_seg
            c = math.cos(theta)
            sn = math.sin(theta)
            lx, ly = superellipse_pt(theta, rx, rf, rb, n_exp=2.06)
            # Subtle quadriceps outer sweep on upper thigh (asuka-extra.jpg!)
            if is_f and 0.54 * s <= z <= 0.82 * s:
                outer = max(0.0, c * side)
                lx += side * 0.005 * s * (outer ** 1.4) * gauss(z, 0.73 * s, 0.095 * s)
                if sn < -0.25:
                    ly -= 0.004 * s * ((-sn) ** 1.5) * gauss(z, 0.68 * s, 0.09 * s)
            # Refined patella & medial vastus contour at knee
            if abs(z - props["z_knee"]) < 0.055 * s and sn < -0.3:
                ly -= 0.0042 * s * ((-sn) ** 2.0) * gauss(z, props["z_knee"] + 0.008 * s, 0.024 * s)
            # Sculpted gastrocnemius calf sweep
            if abs(z - props["z_calf"]) < 0.115 * s and sn > 0.2:
                ly += 0.0068 * s * (sn ** 1.55) * gauss(z, props["z_calf"] + 0.018 * s, 0.056 * s)
            v = bm.verts.new((side * (xc + lx * side), yc + ly, z))
            ring.append(v)
        if rings:
            bridge_rings(bm, rings[-1], ring)
        rings.append(ring)

    cap_ring_grid(bm, rings[0], (side * top_xc * 0.44, top_yc, top_z + 0.100 * s), invert=True)

    # Foot/boot transition flat on Z = 0.000
    ankle_ring = rings[-1]
    ax = side * props["ankle_x"]
    if heel_style == "high_heel":
        foot_rings = [
            (0.068 * s, 0.044 * s, -0.058 * s, 0.044 * s, 0.032 * s),
            (0.054 * s, 0.000 * s, -0.108 * s, 0.046 * s, 0.036 * s),
            (0.040 * s, 0.000 * s, -0.168 * s, 0.036 * s, 0.038 * s),
            (0.026 * s, 0.001 * s, -0.208 * s, -0.062 * s, 0.031 * s),
            (0.015 * s, 0.003 * s, -0.232 * s, -0.158 * s, 0.018 * s),
        ]
    elif heel_style == "plugsuit":
        foot_rings = [
            (0.064 * s, 0.020 * s, -0.058 * s, 0.044 * s, 0.032 * s),
            (0.050 * s, 0.000 * s, -0.112 * s, 0.046 * s, 0.037 * s),
            (0.037 * s, 0.000 * s, -0.170 * s, 0.018 * s, 0.038 * s),
            (0.023 * s, 0.001 * s, -0.206 * s, -0.088 * s, 0.030 * s),
            (0.013 * s, 0.003 * s, -0.226 * s, -0.162 * s, 0.017 * s),
        ]
    else:
        foot_rings = [
            (0.064 * s, 0.018 * s, -0.065 * s, 0.052 * s, 0.042 * s),
            (0.054 * s, 0.000 * s, -0.125 * s, 0.056 * s, 0.048 * s),
            (0.042 * s, 0.000 * s, -0.186 * s, 0.030 * s, 0.050 * s),
            (0.028 * s, 0.000 * s, -0.226 * s, -0.080 * s, 0.042 * s),
            (0.016 * s, 0.002 * s, -0.246 * s, -0.172 * s, 0.026 * s),
        ]

    prev = ankle_ring
    for step_idx, (zt, zb, yf, yb, rxf) in enumerate(foot_rings):
        ring = []
        yc = 0.5 * (yf + yb)
        ry = 0.5 * (yb - yf)
        for i in range(n_seg):
            theta = (2.0 * math.pi * i) / n_seg
            c = math.cos(theta)
            sn = math.sin(theta)
            if step_idx == 0:
                x = ax + c * rxf
                y = yc + sn * ry
                z = zt if sn < 0 else lerp(zt, zb, max(0.0, sn))
                if sn > 0.3:
                    z = max(zb, z - 0.012 * s)
            else:
                t_fwd = step_idx / (len(foot_rings) - 1)
                x = ax + c * rxf * (1.0 - 0.10 * max(0.0, -sn))
                if sn <= 0:
                    y = lerp(yc, yf, -sn)
                    z = lerp(zt, zb + 0.010 * s, ((-sn) ** 1.3) * t_fwd)
                else:
                    y = lerp(yc, yb, sn)
                    z = zb
                if step_idx >= 2:
                    z = lerp(zb, zt, 0.5 * (1.0 - sn) * (1.0 - 0.5 * t_fwd))
                    if sn > 0.15:
                        z = zb
            ring.append(bm.verts.new((x, y, max(0.0, z))))
        bridge_rings(bm, prev, ring)
        prev = ring

    cap_ring_grid(bm, prev, (ax, foot_rings[-1][2] - 0.008 * s, 0.008 * s), invert=False)

    # Aristocratic stiletto knight heel for Charlotte (strictly flush at Z = 0.000!)
    if heel_style == "high_heel":
        heel_rings = []
        for hz, hr in [(0.056 * s, 0.016 * s), (0.028 * s, 0.011 * s), (0.000 * s, 0.010 * s)]:
            hring = []
            for i in range(12):
                th = 2.0 * math.pi * i / 12
                hring.append(bm.verts.new((ax + math.cos(th) * hr, 0.036 * s + math.sin(th) * hr, hz)))
            if heel_rings:
                bridge_rings(bm, heel_rings[-1], hring)
            heel_rings.append(hring)
        cap_ring_grid(bm, heel_rings[0], (ax, 0.036 * s, 0.060 * s), invert=True)
        cap_ring_grid(bm, heel_rings[-1], (ax, 0.036 * s, 0.000 * s), invert=False)

    return rings


# ---------------------------------------------------------------------------
# Sculpted Arms + 5-Finger Articulated Hands
# ---------------------------------------------------------------------------
def build_arm_and_hand_mesh(bm, props, side=1, n_seg=20, arm_drop_deg=50.0):
    s = props["s"]
    sh = Vector((side * props["shoulder_x"], 0.006 * s, props["z_shoulder"]))
    ang = math.radians(arm_drop_deg)
    dir_u = Vector((side * math.cos(ang), 0.014, -math.sin(ang))).normalized()
    dir_f = Vector((side * math.cos(ang + 0.065), -0.058, -math.sin(ang + 0.065))).normalized()
    elbow = sh + dir_u * props["arm_len_u"]
    wrist = elbow + dir_f * props["arm_len_f"]

    def frame_at(axis):
        ax = axis.normalized()
        up = Vector((0, 0, 1))
        fwd = ax.cross(up)
        if fwd.length < 1e-4:
            fwd = Vector((0, -1, 0))
        fwd.normalize()
        if side < 0:
            fwd = -fwd
        up_o = fwd.cross(ax).normalized()
        if up_o.z < 0:
            up_o = -up_o
        return ax, fwd, up_o

    rings = []
    root_p = sh - dir_u * (0.048 * s) + Vector((0, 0, -0.012 * s))
    prof = [(-0.14, props["arm_profile"][0][1] * 0.72, props["arm_profile"][0][2] * 0.78)] + props["arm_profile"]
    for (t, r_y, r_z) in prof:
        if t <= 0.51:
            u = max(0.0, t / 0.51) if t >= 0 else t
            p = sh + dir_u * (props["arm_len_u"] * u) if t >= 0 else root_p
            ax = dir_u
        else:
            u = (t - 0.51) / 0.49
            p = elbow + dir_f * (props["arm_len_f"] * u)
            ax = dir_f if u > 0.15 else (dir_u + dir_f).normalized()
        _, fwd, up_o = frame_at(ax)
        ring = []
        for i in range(n_seg):
            th = (2.0 * math.pi * i) / n_seg
            deltoid = 1.0 + 0.16 * gauss(t, 0.04, 0.09) * max(0.0, math.sin(th))
            bicep = 1.0 + 0.08 * gauss(t, 0.28, 0.10) * max(0.0, -math.cos(th))
            pt = p + fwd * (math.cos(th) * r_y * bicep) + up_o * (math.sin(th) * r_z * deltoid)
            ring.append(bm.verts.new(pt))
        if rings:
            bridge_rings(bm, rings[-1], ring)
        rings.append(ring)

    cap_ring_grid(bm, rings[0], root_p - dir_u * (0.018 * s), invert=True)

    # Sculpted palm
    _, fwd, up_o = frame_at(dir_f)
    palm_len = (0.076 if props["gender"] == "F" else 0.092) * s
    palm_w = (0.035 if props["gender"] == "F" else 0.046) * s
    palm_t = (0.013 if props["gender"] == "F" else 0.018) * s
    prev = rings[-1]
    for (u, pw, pt) in [
        (0.18, palm_w * 0.80, palm_t * 1.15),
        (0.55, palm_w * 1.00, palm_t * 1.05),
        (0.92, palm_w * 0.96, palm_t * 0.90),
        (1.05, palm_w * 0.80, palm_t * 0.62),
    ]:
        p = wrist + dir_f * (palm_len * u)
        ring = [bm.verts.new(p + fwd * (math.cos(2 * math.pi * i / n_seg) * pw) + up_o * (math.sin(2 * math.pi * i / n_seg) * pt)) for i in range(n_seg)]
        bridge_rings(bm, prev, ring)
        prev = ring
    cap_ring_grid(bm, prev, wrist + dir_f * (palm_len * 1.10), invert=False)

    # 5 sculpted gracefully curled fingers
    finger_specs = [
        ("index",  -0.68, 0.068 * s, 0.0080 * s, 20.0),
        ("middle", -0.22, 0.075 * s, 0.0083 * s, 24.0),
        ("ring",    0.24, 0.070 * s, 0.0078 * s, 28.0),
        ("pinky",   0.66, 0.056 * s, 0.0068 * s, 32.0),
    ]
    if props["gender"] == "M":
        finger_specs = [(nm, fo, fl * 1.16, fr * 1.24, cr) for (nm, fo, fl, fr, cr) in finger_specs]

    inward = (-up_o).normalized()
    for (nm, fo, fl, fr, cr) in finger_specs:
        base = wrist + dir_f * (palm_len * 0.96) + fwd * (fo * palm_w * 0.92)
        f_rings = []
        cur_p = base - dir_f * (0.008 * s)
        cur_d = dir_f.copy()
        for k, (seg_t, rad_m) in enumerate([(0.0, 1.05), (0.36, 0.95), (0.70, 0.80), (1.0, 0.60)]):
            if k > 0:
                ang_c = math.radians(cr * (k / 3.0))
                cur_d = (dir_f * math.cos(ang_c) + inward * math.sin(ang_c)).normalized()
                cur_p = base + dir_f * (fl * seg_t * 0.85) + inward * (fl * seg_t * math.sin(ang_c) * 0.58)
            f_up = fwd.cross(cur_d).normalized()
            f_ring = [bm.verts.new(cur_p + fwd * (math.cos(2 * math.pi * j / 8) * fr * rad_m) + f_up * (math.sin(2 * math.pi * j / 8) * fr * rad_m)) for j in range(8)]
            if f_rings:
                bridge_rings(bm, f_rings[-1], f_ring)
            f_rings.append(f_ring)
        cap_ring_grid(bm, f_rings[0], base - dir_f * (0.012 * s), invert=True)
        cap_ring_grid(bm, f_rings[-1], cur_p + cur_d * (fr * 0.55), invert=False)

    # Opposable thumb
    t_len = (0.055 if props["gender"] == "F" else 0.066) * s
    t_rad = (0.0096 if props["gender"] == "F" else 0.0125) * s
    t_base = wrist + dir_f * (palm_len * 0.34) - fwd * (palm_w * 0.86) + inward * (0.006 * s)
    t_dir = (dir_f * 0.65 - fwd * 0.62 + inward * 0.42).normalized()
    t_side = t_dir.cross(up_o).normalized()
    t_up = t_side.cross(t_dir).normalized()
    t_rings = []
    for seg_t, rad_m in [(0.0, 1.15), (0.45, 0.95), (0.85, 0.78), (1.0, 0.60)]:
        p = t_base + t_dir * (t_len * seg_t)
        tr = [bm.verts.new(p + t_side * (math.cos(2 * math.pi * j / 8) * t_rad * rad_m) + t_up * (math.sin(2 * math.pi * j / 8) * t_rad * rad_m)) for j in range(8)]
        if t_rings:
            bridge_rings(bm, t_rings[-1], tr)
        t_rings.append(tr)
    cap_ring_grid(bm, t_rings[0], t_base - t_dir * (0.010 * s), invert=True)
    cap_ring_grid(bm, t_rings[-1], t_base + t_dir * (t_len + t_rad * 0.5), invert=False)

    return sh, elbow, wrist


# ---------------------------------------------------------------------------
# Unified Full-Body + High-Res Sculpted Head Assembly
# ---------------------------------------------------------------------------
def build_anatomical_body_v4(name, props, style="asuka", is_hooded=False, heel_style="flat", arm_drop_deg=50.0):
    """
    Constructs the unified 64-ring seamless quad-topology body + high-resolution 3D sculpted head.
    Material slots:
      - slot 0: Body (2048x2048 front/back atlas)
      - slot 1: Head / Face (2048x2048 dedicated facial albedo/normal/displacement/spec atlas!)
    Returns: (body_obj, joints, lm, eye_centers)
    """
    bm = bmesh.new()
    s = props["s"]
    n_torso = 64  # Matches high-res sculpted head ring 1:1!
    is_f = props["gender"] == "F"
    bust_amp = props["bust_amp"]
    z_bust = props["z_bust"]
    z_crotch = props["z_crotch"]

    torso_rings = []
    p0_ring = []
    for i in range(n_torso):
        th = (2.0 * math.pi * i) / n_torso
        x, y = superellipse_pt(th, 0.112 * s * props["hip_scale"], 0.080 * s, 0.092 * s, 2.2)
        p0_ring.append(bm.verts.new((x, y + 0.004 * s, z_crotch - 0.014 * s)))
    torso_rings.append(p0_ring)
    cap_ring_grid(bm, p0_ring, (0.0, 0.004 * s, z_crotch - 0.028 * s), invert=True)

    for (z, rx, rf, rb, yoff, nexp) in props["torso_slices"]:
        ring = []
        for i in range(n_torso):
            th = (2.0 * math.pi * i) / n_torso
            sn = math.sin(th)
            x, y = superellipse_pt(th, rx, rf, rb, n_exp=nexp)
            y += yoff
            z_pt = z

            # Front anatomical contours (-Y)
            if sn < -0.15:
                if is_f:
                    # Sculpted firm anatomical bust matching Asuka.jpg / asuka-extra.jpg!
                    bx = 0.064 * s
                    d_l = math.hypot((x - bx) / (0.059 * s), (z - z_bust) / (0.054 * s))
                    d_r = math.hypot((x + bx) / (0.059 * s), (z - z_bust) / (0.054 * s))
                    b_val = math.exp(-1.62 * d_l * d_l) + math.exp(-1.62 * d_r * d_r)
                    # Crisp subtle sternum valley & under-bust crease
                    sternum = -gauss(x, 0.0, 0.015 * s) * gauss(z, z_bust, 0.042 * s) * 0.007 * s
                    under_bust = -gauss(z, z_bust - 0.058 * s, 0.014 * s) * (
                        gauss(abs(x), bx, 0.042 * s)
                    ) * 0.006 * s
                    y -= (bust_amp * b_val * ((-sn) ** 0.65) + sternum + under_bust)
                    z_pt = z - 0.007 * s * b_val
                    # Delicate clavicle ridges & suprasternal notch!
                    clav_z = 1.356 * s + 0.012 * s * (abs(x) / (0.12 * s))
                    clav = gauss(z, clav_z, 0.010 * s) * smoothstep(0.012 * s, 0.035 * s, abs(x)) * smoothstep(0.13 * s, 0.09 * s, abs(x)) * 0.0038 * s
                    notch = -gauss(x, 0.0, 0.014 * s) * gauss(z, 1.366 * s, 0.012 * s) * 0.0032 * s
                    # Subtle athletic waist/navel contour (asuka-extra.jpg!)
                    navel = -gauss(x, 0.0, 0.009 * s) * gauss(z, 1.032 * s, 0.012 * s) * 0.0028 * s
                    y -= (clav + notch + navel) * ((-sn) ** 0.8)
                else:
                    # Heroic sculpted male pectoral plates + abdominal V-line
                    bx = 0.088 * s
                    p_l = math.exp(-((x - bx) / (0.082 * s)) ** 2 - ((z - z_bust) / (0.058 * s)) ** 2)
                    p_r = math.exp(-((x + bx) / (0.082 * s)) ** 2 - ((z - z_bust) / (0.058 * s)) ** 2)
                    sternum = -gauss(x, 0.0, 0.016 * s) * gauss(z, z_bust, 0.045 * s) * 0.006 * s
                    y -= (bust_amp * (p_l + p_r) * ((-sn) ** 0.6) + sternum)

            # Back anatomical contours (+Y): smooth athletic glutes + subtle gluteal cleft + spinal furrow!
            if sn > 0.20 and z < props["z_waist"]:
                gx = (0.064 if is_f else 0.072) * s * props["hip_scale"]
                gl_l = math.exp(-((x - gx) / (0.088 * s)) ** 2 - ((z - (props["z_pelvis"] - 0.014 * s)) / (0.092 * s)) ** 2)
                gl_r = math.exp(-((x + gx) / (0.088 * s)) ** 2 - ((z - (props["z_pelvis"] - 0.014 * s)) / (0.092 * s)) ** 2)
                gl_amp = (0.016 if is_f else 0.012) * s * props["hip_scale"]
                cleft = -gauss(x, 0.0, 0.015 * s) * gauss(z, props["z_pelvis"] - 0.016 * s, 0.065 * s) * (0.010 if is_f else 0.006) * s
                y += (gl_amp * (gl_l + gl_r) + cleft) * (sn ** 0.7)
            if sn > 0.55 and z > props["z_pelvis"] and z < props["z_neck_base"]:
                y -= 0.008 * s * gauss(x, 0.0, 0.024 * s)

            ring.append(bm.verts.new((x, y, z_pt)))
        bridge_rings(bm, torso_rings[-1], ring)
        torso_rings.append(ring)

    # Continue seamlessly from 64-vert neck_top_ring into our high-res sculpted 3D anime head!
    head_rings, head_verts, lm, eye_centers = build_sculpted_head_mesh(
        bm, props, torso_rings[-1], style=style, is_hooded=is_hooded
    )
    head_vert_set = set(head_verts)

    # Seamlessly rooted legs & arms/hands
    build_leg_mesh(bm, props, side=1, heel_style=heel_style)
    build_leg_mesh(bm, props, side=-1, heel_style=heel_style)
    sh_l, el_l, wr_l = build_arm_and_hand_mesh(bm, props, side=1, arm_drop_deg=arm_drop_deg)
    sh_r, el_r, wr_r = build_arm_and_hand_mesh(bm, props, side=-1, arm_drop_deg=arm_drop_deg)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    # Assign clean distortion-free UVs using the EXACT shared projector functions!
    uv_layer = bm.loops.layers.uv.new("UVMap")
    for f in bm.faces:
        c = f.calc_center_median()
        in_head = (sum(1 for v in f.verts if v in head_vert_set) >= 2) or (c.z > props["z_neck_top"] - 0.002 * s)
        f.material_index = 1 if in_head else 0
        is_back = (c.y > 0.006 * s) if not in_head else (c.y > 0.004 * s)
        for lp in f.loops:
            co = lp.vert.co
            if in_head:
                if not is_back:
                    lp[uv_layer].uv = head_world_to_uv(co.x, co.y, co.z, props)
                else:
                    # Clean back-of-head corner (uniform hair-cap / cowl texture)
                    lp[uv_layer].uv = (0.96, 0.96)
            else:
                lp[uv_layer].uv = body_world_to_uv(co.x, co.z, props, back=is_back)

    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True

    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    sub = obj.modifiers.new("Subsurf", "SUBSURF")
    sub.levels = 1
    sub.render_levels = 2

    joints = {
        "sh_l": sh_l, "el_l": el_l, "wr_l": wr_l,
        "sh_r": sh_r, "el_r": el_r, "wr_r": wr_r,
    }
    return obj, joints, lm, eye_centers


# ---------------------------------------------------------------------------
# Sculpted Multi-Ribbon Anime Hair Lock Builder (Crisp Layered Pointed Strands!)
# ---------------------------------------------------------------------------
def add_hair_ribbon(bm, uv_layer, points, widths, thicknesses, tilt_angles=None, uv_u_range=(0.05, 0.95), ref_center=None):
    """
    Adds a sculpted anime hair strand with beveled 6-vertex lens cross-section tapering cleanly
    to a razor-pointed anime tip. UVs map V: 0 (root) -> 1 (tip) for strand normal & angel-ring shine!
    """
    m = len(points)
    rings = []
    rc = Vector(ref_center) if ref_center is not None else Vector((0.0, 0.0, 0.0))
    for k in range(m):
        p = Vector(points[k])
        if k == 0:
            tang = (Vector(points[1]) - p).normalized()
        elif k == m - 1:
            tang = (p - Vector(points[k - 1])).normalized()
        else:
            tang = (Vector(points[k + 1]) - Vector(points[k - 1])).normalized()
        out_n = Vector((p.x - rc.x, p.y - rc.y, 0.14))
        if out_n.length < 1e-4:
            out_n = Vector((0, 1, 0))
        out_n.normalize()
        side = tang.cross(out_n)
        if side.length < 1e-4:
            side = Vector((1, 0, 0))
        side.normalize()
        out_n = side.cross(tang).normalized()
        if tilt_angles is not None and abs(tilt_angles[k]) > 1e-4:
            a = tilt_angles[k]
            c, sn = math.cos(a), math.sin(a)
            side, out_n = side * c + out_n * sn, -side * sn + out_n * c

        w = widths[k]
        th = thicknesses[k]
        ring = [
            bm.verts.new(p - side * w),
            bm.verts.new(p - side * (w * 0.45) + out_n * (th * 0.88)),
            bm.verts.new(p + out_n * th),
            bm.verts.new(p + side * (w * 0.45) + out_n * (th * 0.88)),
            bm.verts.new(p + side * w),
            bm.verts.new(p - out_n * (th * 0.55)),
        ]
        rings.append(ring)

    u0, u1 = uv_u_range
    for k in range(m - 1):
        v0 = k / max(1, m - 1)
        v1 = (k + 1) / max(1, m - 1)
        r0, r1 = rings[k], rings[k + 1]
        for i in range(6):
            j = (i + 1) % 6
            try:
                f = bm.faces.new((r0[i], r0[j], r1[j], r1[i]))
                ui = lerp(u0, u1, i / 6.0)
                uj = lerp(u0, u1, (i + 1) / 6.0)
                f.loops[0][uv_layer].uv = (ui, v0)
                f.loops[1][uv_layer].uv = (uj, v0)
                f.loops[2][uv_layer].uv = (uj, v1)
                f.loops[3][uv_layer].uv = (ui, v1)
            except ValueError:
                pass

    tip_p = Vector(points[-1]) + (Vector(points[-1]) - Vector(points[-2])).normalized() * (widths[-1] * 1.45 + 0.008)
    cap_ring_grid(bm, rings[0], Vector(points[0]), invert=True)
    _, tip_faces = cap_ring_grid(bm, rings[-1], tip_p, invert=False)
    for f in tip_faces:
        for lp in f.loops:
            lp[uv_layer].uv = (0.5 * (u0 + u1), 0.99)


# ---------------------------------------------------------------------------
# Hard-Surface Beveled Armor & Double-Sided Cloth Panel Helpers
# ---------------------------------------------------------------------------
def add_lofted_shell(bm, uv_layer, slices, n_seg=24, closed_ends=True, mat_idx=0, v_range=(0.0, 1.0)):
    rings = []
    m = len(slices)
    for sl in slices:
        c, rx, ry = Vector(sl[0]), sl[1], sl[2]
        rot = Euler(sl[3], 'XYZ').to_matrix() if len(sl) > 3 and sl[3] is not None else Matrix.Identity(3)
        nexp = sl[4] if len(sl) > 4 else 2.2
        ring = []
        for i in range(n_seg):
            th = (2.0 * math.pi * i) / n_seg
            lx, ly = superellipse_pt(th, rx, ry, ry, n_exp=nexp)
            ring.append(bm.verts.new(c + rot @ Vector((lx, ly, 0.0))))
        rings.append(ring)

    for k in range(m - 1):
        v0 = lerp(v_range[0], v_range[1], k / max(1, m - 1))
        v1 = lerp(v_range[0], v_range[1], (k + 1) / max(1, m - 1))
        r0, r1 = rings[k], rings[k + 1]
        for i in range(n_seg):
            j = (i + 1) % n_seg
            try:
                f = bm.faces.new((r0[i], r0[j], r1[j], r1[i]))
                f.material_index = mat_idx
                f.loops[0][uv_layer].uv = (i / n_seg, v0)
                f.loops[1][uv_layer].uv = ((i + 1) / n_seg, v0)
                f.loops[2][uv_layer].uv = ((i + 1) / n_seg, v1)
                f.loops[3][uv_layer].uv = (i / n_seg, v1)
            except ValueError:
                pass

    if closed_ends:
        _, f0 = cap_ring_grid(bm, rings[0], Vector(slices[0][0]), invert=True)
        _, f1 = cap_ring_grid(bm, rings[-1], Vector(slices[-1][0]), invert=False)
        for f in f0 + f1:
            f.material_index = mat_idx
    return rings


def add_cloth_panel(bm, uv_layer, centerline_pts, widths, thickness=0.0055, mat_idx=0, curl_rad=0.0, pleat_amp=0.0, pleat_freq=3):
    """Double-sided thickened cloth panel with optional graceful tailored pleats (tabard / scarf!)."""
    m = len(centerline_pts)
    n_u = 11 if pleat_amp > 0 else 7
    top_grid, bot_grid = [], []
    for k in range(m):
        p = Vector(centerline_pts[k])
        if k == 0:
            tang = (Vector(centerline_pts[1]) - p).normalized()
        elif k == m - 1:
            tang = (p - Vector(centerline_pts[k - 1])).normalized()
        else:
            tang = (Vector(centerline_pts[k + 1]) - Vector(centerline_pts[k - 1])).normalized()
        out = Vector((p.x, p.y, 0.0))
        if out.length < 1e-4:
            out = Vector((0, 1, 0))
        out.normalize()
        side = tang.cross(out)
        if side.length < 1e-4:
            side = Vector((1, 0, 0))
        side.normalize()
        out = side.cross(tang).normalized()
        w = widths[k]
        v_frac = k / max(1, m - 1)
        row_t, row_b = [], []
        for iu in range(n_u):
            s_u = -1.0 + 2.0 * (iu / (n_u - 1))
            arch = -curl_rad * (s_u * s_u)
            pleat = pleat_amp * math.cos(s_u * math.pi * pleat_freq) * (0.25 + 0.75 * v_frac) * (1.0 - s_u * s_u * 0.4)
            base_pt = p + side * (s_u * w) + out * (arch + pleat)
            row_t.append(bm.verts.new(base_pt + out * (thickness * 0.5)))
            row_b.append(bm.verts.new(base_pt - out * (thickness * 0.5)))
        top_grid.append(row_t)
        bot_grid.append(row_b)

    for k in range(m - 1):
        v0 = k / max(1, m - 1)
        v1 = (k + 1) / max(1, m - 1)
        for iu in range(n_u - 1):
            u0 = iu / (n_u - 1)
            u1 = (iu + 1) / (n_u - 1)
            ft = bm.faces.new((top_grid[k][iu], top_grid[k][iu + 1], top_grid[k + 1][iu + 1], top_grid[k + 1][iu]))
            ft.material_index = mat_idx
            ft.loops[0][uv_layer].uv = (u0, v0)
            ft.loops[1][uv_layer].uv = (u1, v0)
            ft.loops[2][uv_layer].uv = (u1, v1)
            ft.loops[3][uv_layer].uv = (u0, v1)
            fb = bm.faces.new((bot_grid[k][iu + 1], bot_grid[k][iu], bot_grid[k + 1][iu], bot_grid[k + 1][iu + 1]))
            fb.material_index = mat_idx
            fb.loops[0][uv_layer].uv = (u1, v0)
            fb.loops[1][uv_layer].uv = (u0, v0)
            fb.loops[2][uv_layer].uv = (u0, v1)
            fb.loops[3][uv_layer].uv = (u1, v1)
        for iu_e, rev in ((0, True), (n_u - 1, False)):
            u_e = 0.0 if iu_e == 0 else 1.0
            verts = (top_grid[k][iu_e], top_grid[k + 1][iu_e], bot_grid[k + 1][iu_e], bot_grid[k][iu_e])
            if rev:
                verts = tuple(reversed(verts))
            fe = bm.faces.new(verts)
            fe.material_index = mat_idx
            for lp in fe.loops:
                lp[uv_layer].uv = (u_e, v0)
    for iu in range(n_u - 1):
        u0, u1 = iu / (n_u - 1), (iu + 1) / (n_u - 1)
        fbot = bm.faces.new((top_grid[-1][iu], top_grid[-1][iu + 1], bot_grid[-1][iu + 1], bot_grid[-1][iu]))
        fbot.material_index = mat_idx
        for lp in fbot.loops:
            lp[uv_layer].uv = (0.5 * (u0 + u1), 0.99)
        ftop = bm.faces.new((bot_grid[0][iu], bot_grid[0][iu + 1], top_grid[0][iu + 1], top_grid[0][iu]))
        ftop.material_index = mat_idx
        for lp in ftop.loops:
            lp[uv_layer].uv = (0.5 * (u0 + u1), 0.01)


def finalize_bmesh_object(bm, name, mat_list=None, subsurf_render=1):
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    if mat_list:
        for m in mat_list:
            me.materials.append(m)
    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    if subsurf_render > 0:
        sub = obj.modifiers.new("Subsurf", "SUBSURF")
        sub.levels = 1
        sub.render_levels = subsurf_render
    return obj
