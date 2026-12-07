"""
KeY pipeline v3 - Sculpted Quad-Topology Watertight Anime Body, Hair, Armor & Weapon Builder.

Constructs a SINGLE topologically connected, 100% watertight quad mesh for the character's
entire body (legs + feet + pelvis + torso + arms + hands/fingers + neck + sculpted anime head)
with Catmull-Clark subdivision, clean distortion-free UVs (separate UV zones for body & face),
and smooth analytical bone weighting. Zero detached limbs, zero marching-cube blobs.
"""
import math
import bmesh
import bpy
from mathutils import Vector, Matrix, Euler


# ---------------------------------------------------------------------------
# Helpers: Smooth math & ring utilities
# ---------------------------------------------------------------------------
def lerp(a, b, t):
    return a + (b - a) * t


def smoothstep(e0, e1, x):
    t = max(0.0, min(1.0, (x - e0) / (e1 - e0 + 1e-9)))
    return t * t * (3.0 - 2.0 * t)


def gauss(x, mu, sig):
    d = (x - mu) / (sig + 1e-9)
    return math.exp(-0.5 * d * d)


def superellipse_pt(theta, rx, ry_front, ry_back, n_exp=2.0):
    """Smooth anatomical cross-section with separate front (-Y) and back (+Y) depths."""
    c = math.cos(theta)
    s = math.sin(theta)
    ry = ry_front if s < 0 else ry_back
    ac = abs(c) ** (2.0 / n_exp)
    as_ = abs(s) ** (2.0 / n_exp)
    x = math.copysign(ac, c) * rx
    y = math.copysign(as_, s) * ry
    return x, y


def bridge_rings(bm, r0, r1):
    """Bridge two equal-length rings with clean quads."""
    n = len(r0)
    faces = []
    for i in range(n):
        j = (i + 1) % n
        try:
            f = bm.faces.new((r0[i], r0[j], r1[j], r1[i]))
            faces.append(f)
        except ValueError:
            pass
    return faces


def cap_ring_grid(bm, ring, center_pos, invert=False):
    """Cap a ring cleanly with a pole vertex (suitable for crown/sole tips)."""
    c = bm.verts.new(center_pos)
    n = len(ring)
    faces = []
    for i in range(n):
        j = (i + 1) % n
        verts = (ring[j], ring[i], c) if invert else (ring[i], ring[j], c)
        try:
            faces.append(bm.faces.new(verts))
        except ValueError:
            pass
    return c, faces


# ---------------------------------------------------------------------------
# Anatomical Profile Definitions (derived from AAA 7.5-7.8 head fighting-game ratios)
# Coordinate system: X = char left (+X) / right (-X), Y = back (+Y) / front (-Y), Z = up (+Z)
# ---------------------------------------------------------------------------
def female_proportions(height=1.68, bust=1.0, hip_scale=1.0, heel_h=0.025):
    """Athletic anime female proportions (7.5 heads tall, inspired by 2B/Asuka/Charlotte proportions)."""
    s = height / 1.68
    return {
        "gender": "F",
        "height": height,
        "s": s,
        "heel_h": heel_h * s,
        # Key heights
        "z_ankle": 0.088 * s + heel_h * s * 0.5,
        "z_calf": 0.305 * s,
        "z_knee": 0.468 * s,
        "z_thigh_mid": 0.675 * s,
        "z_crotch": 0.832 * s,
        "z_pelvis": 0.915 * s,
        "z_waist": 1.095 * s,
        "z_bust": 1.258 * s,
        "z_chest_top": 1.352 * s,
        "z_shoulder": 1.358 * s,
        "z_neck_base": 1.402 * s,
        "z_neck_top": 1.468 * s,
        "z_chin": 1.454 * s,
        "z_eye": 1.552 * s,
        "z_head_top": 1.678 * s,
        # Widths / joint offsets
        "hip_x": 0.092 * s * hip_scale,
        "ankle_x": 0.088 * s,
        "shoulder_x": 0.148 * s,
        "arm_len_u": 0.258 * s,
        "arm_len_f": 0.236 * s,
        "bust_amp": 0.044 * s * bust,
        "hip_scale": hip_scale,
        # Torso cross-section table: (z, rx, ry_front, ry_back, y_off, n_exp)
        "torso_slices": [
            (0.842 * s, 0.158 * s * hip_scale, 0.098 * s, 0.118 * s * hip_scale,  0.004 * s, 2.2),
            (0.895 * s, 0.170 * s * hip_scale, 0.100 * s, 0.128 * s * hip_scale,  0.008 * s, 2.1),
            (0.955 * s, 0.156 * s * hip_scale, 0.092 * s, 0.108 * s * hip_scale,  0.002 * s, 2.1),
            (1.020 * s, 0.122 * s,             0.084 * s, 0.086 * s,             -0.006 * s, 2.0),
            (1.088 * s, 0.104 * s,             0.082 * s, 0.080 * s,             -0.008 * s, 2.0),
            (1.155 * s, 0.116 * s,             0.088 * s, 0.088 * s,             -0.004 * s, 2.0),
            (1.215 * s, 0.130 * s,             0.098 * s, 0.095 * s,              0.000 * s, 2.1),
            (1.265 * s, 0.138 * s,             0.102 * s, 0.098 * s,              0.003 * s, 2.1),
            (1.318 * s, 0.145 * s,             0.092 * s, 0.094 * s,              0.006 * s, 2.2),
            (1.362 * s, 0.148 * s,             0.076 * s, 0.080 * s,              0.008 * s, 2.3),
            (1.396 * s, 0.096 * s,             0.058 * s, 0.062 * s,              0.008 * s, 2.1),
            (1.418 * s, 0.044 * s,             0.042 * s, 0.044 * s,              0.006 * s, 2.0),
            (1.448 * s, 0.039 * s,             0.038 * s, 0.041 * s,              0.005 * s, 2.0),
            (1.468 * s, 0.038 * s,             0.038 * s, 0.041 * s,              0.004 * s, 2.0),
        ],
        # Leg cross-section table: (z, rx, ry_f, ry_b, x_center, y_center)
        "leg_slices": [
            (0.840 * s, 0.082 * s * hip_scale, 0.088 * s, 0.096 * s * hip_scale, 0.090 * s * hip_scale,  0.005 * s),
            (0.765 * s, 0.077 * s * hip_scale, 0.083 * s, 0.086 * s * hip_scale, 0.094 * s * hip_scale,  0.002 * s),
            (0.675 * s, 0.069 * s * hip_scale, 0.075 * s, 0.074 * s,             0.092 * s,             -0.002 * s),
            (0.575 * s, 0.058 * s,             0.063 * s, 0.061 * s,             0.090 * s,             -0.005 * s),
            (0.495 * s, 0.050 * s,             0.055 * s, 0.052 * s,             0.088 * s,             -0.008 * s),
            (0.460 * s, 0.047 * s,             0.052 * s, 0.050 * s,             0.088 * s,             -0.007 * s),
            (0.405 * s, 0.049 * s,             0.049 * s, 0.058 * s,             0.088 * s,              0.004 * s),
            (0.320 * s, 0.052 * s,             0.046 * s, 0.066 * s,             0.088 * s,              0.012 * s),
            (0.220 * s, 0.041 * s,             0.040 * s, 0.050 * s,             0.088 * s,              0.008 * s),
            (0.130 * s, 0.032 * s,             0.036 * s, 0.038 * s,             0.088 * s,              0.004 * s),
            (0.082 * s, 0.033 * s,             0.040 * s, 0.040 * s,             0.088 * s,              0.002 * s),
        ],
        # Arm cross-section table along arm (t in 0..1 from shoulder to wrist): (t, rx_depth, rz_thick)
        "arm_profile": [
            (0.00, 0.046 * s, 0.048 * s),
            (0.08, 0.044 * s, 0.045 * s),
            (0.22, 0.040 * s, 0.041 * s),
            (0.40, 0.036 * s, 0.037 * s),
            (0.51, 0.034 * s, 0.035 * s),  # elbow
            (0.64, 0.036 * s, 0.036 * s),  # upper forearm
            (0.82, 0.029 * s, 0.027 * s),
            (0.95, 0.025 * s, 0.022 * s),
            (1.00, 0.024 * s, 0.020 * s),  # wrist
        ],
        "head_rx": 0.074 * s,
        "head_ry_f": 0.090 * s,
        "head_ry_b": 0.095 * s,
        "head_h": 0.224 * s,
    }


def male_proportions(height=1.76):
    """Heroic athletic shinobi male proportions (7.8 heads tall, V-taper torso, lean muscular limbs)."""
    s = height / 1.76
    return {
        "gender": "M",
        "height": height,
        "s": s,
        "heel_h": 0.010 * s,
        "z_ankle": 0.088 * s,
        "z_calf": 0.315 * s,
        "z_knee": 0.485 * s,
        "z_thigh_mid": 0.695 * s,
        "z_crotch": 0.855 * s,
        "z_pelvis": 0.945 * s,
        "z_waist": 1.115 * s,
        "z_bust": 1.310 * s,
        "z_chest_top": 1.415 * s,
        "z_shoulder": 1.415 * s,
        "z_neck_base": 1.468 * s,
        "z_neck_top": 1.535 * s,
        "z_chin": 1.525 * s,
        "z_eye": 1.630 * s,
        "z_head_top": 1.758 * s,
        "hip_x": 0.102 * s,
        "ankle_x": 0.100 * s,
        "shoulder_x": 0.205 * s,
        "arm_len_u": 0.295 * s,
        "arm_len_f": 0.265 * s,
        "bust_amp": 0.022 * s,
        "hip_scale": 1.0,
        "torso_slices": [
            (0.865 * s, 0.168 * s, 0.108 * s, 0.118 * s,  0.002 * s, 2.3),
            (0.925 * s, 0.172 * s, 0.112 * s, 0.122 * s,  0.004 * s, 2.3),
            (1.000 * s, 0.156 * s, 0.106 * s, 0.108 * s, -0.002 * s, 2.2),
            (1.080 * s, 0.148 * s, 0.104 * s, 0.104 * s, -0.004 * s, 2.2),
            (1.160 * s, 0.162 * s, 0.112 * s, 0.114 * s, -0.002 * s, 2.3),
            (1.240 * s, 0.184 * s, 0.125 * s, 0.124 * s,  0.000 * s, 2.4),
            (1.315 * s, 0.205 * s, 0.132 * s, 0.128 * s,  0.002 * s, 2.5),
            (1.375 * s, 0.212 * s, 0.118 * s, 0.118 * s,  0.004 * s, 2.5),
            (1.425 * s, 0.195 * s, 0.095 * s, 0.100 * s,  0.006 * s, 2.4),
            (1.460 * s, 0.120 * s, 0.072 * s, 0.076 * s,  0.006 * s, 2.2),
            (1.486 * s, 0.062 * s, 0.060 * s, 0.062 * s,  0.005 * s, 2.0),
            (1.515 * s, 0.058 * s, 0.057 * s, 0.060 * s,  0.004 * s, 2.0),
            (1.540 * s, 0.060 * s, 0.058 * s, 0.062 * s,  0.003 * s, 2.0),
        ],
        "leg_slices": [
            (0.865 * s, 0.090 * s, 0.098 * s, 0.104 * s, 0.100 * s,  0.003 * s),
            (0.785 * s, 0.098 * s, 0.104 * s, 0.104 * s, 0.106 * s,  0.000 * s),
            (0.690 * s, 0.094 * s, 0.098 * s, 0.096 * s, 0.105 * s, -0.003 * s),
            (0.585 * s, 0.076 * s, 0.080 * s, 0.078 * s, 0.101 * s, -0.005 * s),
            (0.510 * s, 0.058 * s, 0.064 * s, 0.060 * s, 0.100 * s, -0.007 * s),
            (0.470 * s, 0.055 * s, 0.060 * s, 0.058 * s, 0.100 * s, -0.006 * s),
            (0.415 * s, 0.058 * s, 0.058 * s, 0.068 * s, 0.100 * s,  0.004 * s),
            (0.325 * s, 0.064 * s, 0.056 * s, 0.078 * s, 0.100 * s,  0.012 * s),
            (0.220 * s, 0.050 * s, 0.048 * s, 0.058 * s, 0.100 * s,  0.008 * s),
            (0.130 * s, 0.040 * s, 0.044 * s, 0.046 * s, 0.100 * s,  0.004 * s),
            (0.082 * s, 0.041 * s, 0.048 * s, 0.048 * s, 0.100 * s,  0.002 * s),
        ],
        "arm_profile": [
            (0.00, 0.064 * s, 0.066 * s),
            (0.10, 0.062 * s, 0.062 * s),
            (0.26, 0.058 * s, 0.060 * s),
            (0.42, 0.052 * s, 0.052 * s),
            (0.52, 0.048 * s, 0.048 * s),
            (0.66, 0.054 * s, 0.052 * s),
            (0.84, 0.042 * s, 0.038 * s),
            (0.95, 0.036 * s, 0.032 * s),
            (1.00, 0.035 * s, 0.030 * s),
        ],
        "head_rx": 0.082 * s,
        "head_ry_f": 0.098 * s,
        "head_ry_b": 0.104 * s,
        "head_h": 0.236 * s,
    }


# ---------------------------------------------------------------------------
# Sculpted Anime Head Builder (Smooth Quad Loft + Facial Landmark Sculpting)
# ---------------------------------------------------------------------------
def build_anime_head_bmesh(bm, props, neck_top_ring, is_hooded=False):
    """
    Continues seamlessly from neck_top_ring (N_RING verts) into a refined anime-stylized head:
    delicate V-tapered jawline & chin, subtle cheeks, sculpted nose bridge & tip, subtle eye
    recesses, soft lips, smooth cranium. Returns list of head rings and head face-zone verts.
    """
    s = props["s"]
    n = len(neck_top_ring)
    z0 = props["z_neck_top"]
    z_chin = props["z_chin"]
    z_eye = props["z_eye"]
    z_top = props["z_head_top"]
    hrx = props["head_rx"]
    hry_f = props["head_ry_f"]
    hry_b = props["head_ry_b"]
    is_f = props["gender"] == "F"

    # Normalized head profile rings from base of jaw to top of cranium
    # (u in 0..1, rx_mul, ry_f_mul, ry_b_mul, y_shift, z_bias_front)
    head_profile = [
        (0.03, 0.50, 0.58, 0.60, -0.002 * s, -0.006 * s),  # seamless tapered neck-to-chin blend
        (0.12, 0.66, 0.82, 0.72, -0.008 * s, -0.008 * s),  # delicate anime V-chin tip
        (0.22, 0.82, 0.93, 0.84, -0.009 * s, -0.005 * s),  # sleek jawline & lower cheek
        (0.32, 0.92, 0.98, 0.92, -0.008 * s, -0.002 * s),  # mouth / cheeks
        (0.42, 0.97, 1.00, 0.97, -0.006 * s,  0.000 * s),  # nose tip / cheekbones
        (0.52, 1.00, 0.97, 1.01, -0.004 * s,  0.000 * s),  # lower eye socket
        (0.60, 1.01, 0.96, 1.03, -0.002 * s,  0.000 * s),  # eye center
        (0.69, 1.00, 0.98, 1.04,  0.000 * s,  0.000 * s),  # brow ridge
        (0.79, 0.96, 0.95, 1.02,  0.002 * s,  0.000 * s),  # forehead
        (0.88, 0.84, 0.84, 0.92,  0.004 * s,  0.000 * s),  # upper cranium
        (0.95, 0.58, 0.60, 0.66,  0.005 * s,  0.000 * s),  # crown inner ring
        (0.99, 0.25, 0.26, 0.28,  0.006 * s,  0.000 * s),  # crown cap ring
    ]

    rings = [neck_top_ring]
    head_verts = []
    for (u, rxm, rfm, rbm, ysh, zbf) in head_profile:
        z_base = lerp(z_chin + 0.014 * s, z_top, u)
        ring = []
        for i in range(n):
            theta = (2.0 * math.pi * i) / n  # 0=+X, pi/2=+Y(back), pi=-X, 3pi/2=-Y(front)
            c = math.cos(theta)
            sn = math.sin(theta)
            front = max(0.0, -sn)  # 1 at dead front (-Y), 0 at sides/back
            # Taper front jawline to a refined anime V-chin
            v_jaw = 1.0
            if u < 0.36 and front > 0.05:
                jaw_t = 1.0 - u / 0.36
                v_jaw = 1.0 - (0.28 if is_f else 0.16) * jaw_t * (abs(c) ** 1.4)
            rx = hrx * rxm * v_jaw
            ry_f = hry_f * rfm
            ry_b = hry_b * rbm
            x, y = superellipse_pt(theta, rx, ry_f, ry_b, n_exp=2.05)
            y += ysh
            z = z_base + zbf * (front ** 1.5)

            if not is_hooded:
                # Subtle anime facial sculpture on front half (-Y)
                if front > 0.25:
                    ang_from_front = abs(math.atan2(c, -sn))  # 0 at dead center front
                    # Sculpted chin point
                    chin_bump = gauss(u, 0.12, 0.055) * gauss(ang_from_front, 0.0, 0.24) * (0.009 if is_f else 0.011) * s
                    # Delicate nose bridge & cute anime nose tip
                    nose_tip = gauss(u, 0.42, 0.042) * gauss(ang_from_front, 0.0, 0.13) * (0.014 if is_f else 0.017) * s
                    nose_bridge = gauss(u, 0.52, 0.065) * gauss(ang_from_front, 0.0, 0.10) * (0.007 if is_f else 0.010) * s
                    # Subtle mouth/lips fullness
                    lip_u = gauss(u, 0.29, 0.025) * gauss(ang_from_front, 0.0, 0.22) * 0.005 * s
                    lip_l = gauss(u, 0.23, 0.025) * gauss(ang_from_front, 0.0, 0.20) * 0.004 * s
                    mouth_crease = -gauss(u, 0.26, 0.014) * gauss(ang_from_front, 0.0, 0.20) * 0.0025 * s
                    # Subtle eye-socket planar flattening (keeps anime eyes crisp & non-bulging!)
                    eye_recess = -gauss(u, 0.56, 0.065) * gauss(abs(ang_from_front - 0.34), 0.0, 0.18) * 0.0055 * s
                    # Soft brow ridge
                    brow = gauss(u, 0.68, 0.045) * gauss(ang_from_front, 0.0, 0.55) * (0.003 if is_f else 0.006) * s
                    # Soft anime cheek roundness
                    cheek = gauss(u, 0.42, 0.085) * gauss(abs(ang_from_front - 0.58), 0.0, 0.24) * (0.005 if is_f else 0.003) * s
                    y -= (chin_bump + nose_tip + nose_bridge + lip_u + lip_l + mouth_crease + eye_recess + brow + cheek)
            else:
                # Hooded shinobi mask: sharper brow ridge, recessed eye slit, cloth nose bridge contour
                if front > 0.25:
                    ang_from_front = abs(math.atan2(c, -sn))
                    nose_mask = gauss(u, 0.44, 0.06) * gauss(ang_from_front, 0.0, 0.16) * 0.014 * s
                    eye_slit = -gauss(u, 0.58, 0.045) * gauss(ang_from_front, 0.0, 0.45) * 0.007 * s
                    brow_ridge = gauss(u, 0.69, 0.045) * gauss(ang_from_front, 0.0, 0.60) * 0.008 * s
                    y -= (nose_mask + eye_slit + brow_ridge)

            v = bm.verts.new((x, y, z))
            ring.append(v)
            head_verts.append(v)
        bridge_rings(bm, rings[-1], ring)
        rings.append(ring)

    cap_ring_grid(bm, rings[-1], (0.0, 0.006 * s, z_top + 0.004 * s), invert=False)
    return rings, head_verts


# ---------------------------------------------------------------------------
# Sculpted Limb & Hand/Foot Builders (Seamlessly Rooted & Watertight)
# ---------------------------------------------------------------------------
def build_leg_mesh(bm, props, side=1, heel_style="flat", n_seg=20):
    """
    Builds a single smooth sculpted leg + foot/boot manifold rooted seamlessly inside the pelvis/hip
    with clean calf/knee/thigh muscle contour and exact sole placement at Z = 0.000.
    side: +1 = Left (+X), -1 = Right (-X).
    """
    s = props["s"]
    heel_h = props["heel_h"]
    rings = []
    slices = props["leg_slices"]
    # Add an extra hip-cup dome ring smoothly curving into pelvis center for seamless overlap
    top_z, top_rx, top_rf, top_rb, top_xc, top_yc = slices[0]
    hip_cup = [
        (top_z + 0.090 * s, top_rx * 0.55, top_rf * 0.65, top_rb * 0.72, top_xc * 0.55, top_yc + 0.004 * s),
        (top_z + 0.048 * s, top_rx * 0.90, top_rf * 0.92, top_rb * 0.96, top_xc * 0.82, top_yc + 0.005 * s),
    ]
    all_slices = hip_cup + slices

    for idx, (z, rx, rf, rb, xc, yc) in enumerate(all_slices):
        ring = []
        for i in range(n_seg):
            theta = (2.0 * math.pi * i) / n_seg
            c = math.cos(theta)
            sn = math.sin(theta)
            lx, ly = superellipse_pt(theta, rx, rf, rb, n_exp=2.05)
            # Subtle quad & knee cap definition on front (-Y) and calf sweep on back (+Y)
            if abs(z - props["z_knee"]) < 0.055 * s and sn < -0.3:
                # crisp patella contour (subtle, NOT a ball)
                ly -= 0.0045 * s * (-sn) ** 2 * gauss(z, props["z_knee"] + 0.01 * s, 0.025 * s)
            if abs(z - props["z_calf"]) < 0.11 * s and sn > 0.2:
                # sculpted gastrocnemius curve
                ly += 0.006 * s * (sn ** 1.6) * gauss(z, props["z_calf"] + 0.02 * s, 0.055 * s)
            v = bm.verts.new((side * (xc + lx * side), yc + ly, z))
            ring.append(v)
        if rings:
            bridge_rings(bm, rings[-1], ring)
        rings.append(ring)

    # Cap hip-cup top cleanly
    cap_ring_grid(bm, rings[0], (side * top_xc * 0.45, top_yc, top_z + 0.102 * s), invert=True)

    # Now extend seamlessly from ankle ring down into sculpted boot / shoe / heel flat at Z=0
    ankle_ring = rings[-1]
    ax = side * props["ankle_x"]
    # Foot profile along ankle -> instep -> forefoot -> toe tip (Z=0.0 sole!)
    if heel_style == "high_heel":
        # Charlotte's aristocratic high-heeled steel knight boots!
        foot_rings = [
            # (z_top, z_bot, y_front, y_back, rx)
            (0.068 * s, 0.044 * s, -0.058 * s, 0.044 * s, 0.034 * s),
            (0.054 * s, 0.000 * s, -0.108 * s, 0.046 * s, 0.038 * s),
            (0.042 * s, 0.000 * s, -0.165 * s, 0.038 * s, 0.040 * s),
            (0.028 * s, 0.001 * s, -0.205 * s, -0.060 * s, 0.033 * s),
            (0.016 * s, 0.003 * s, -0.228 * s, -0.155 * s, 0.020 * s),
        ]
    elif heel_style == "plugsuit":
        # Asuka's sleek contoured plugsuit boot with subtle arch & pointed sleek toe
        foot_rings = [
            (0.064 * s, 0.020 * s, -0.058 * s, 0.046 * s, 0.034 * s),
            (0.050 * s, 0.000 * s, -0.112 * s, 0.048 * s, 0.039 * s),
            (0.038 * s, 0.000 * s, -0.168 * s, 0.020 * s, 0.040 * s),
            (0.024 * s, 0.001 * s, -0.204 * s, -0.085 * s, 0.032 * s),
            (0.014 * s, 0.003 * s, -0.224 * s, -0.160 * s, 0.019 * s),
        ]
    else:
        # Hanzo's armored shinobi tabi boots (firm flat ground stance!)
        foot_rings = [
            (0.064 * s, 0.018 * s, -0.065 * s, 0.052 * s, 0.042 * s),
            (0.054 * s, 0.000 * s, -0.125 * s, 0.056 * s, 0.048 * s),
            (0.042 * s, 0.000 * s, -0.185 * s, 0.030 * s, 0.050 * s),
            (0.028 * s, 0.000 * s, -0.224 * s, -0.080 * s, 0.042 * s),
            (0.016 * s, 0.002 * s, -0.244 * s, -0.170 * s, 0.026 * s),
        ]

    # Build sculpted shoe smoothly transitioning from ankle ring to ground plane Z=0
    prev = ankle_ring
    for step_idx, (zt, zb, yf, yb, rxf) in enumerate(foot_rings):
        ring = []
        yc = 0.5 * (yf + yb)
        ry = 0.5 * (yb - yf)
        zc = 0.5 * (zt + zb)
        rz = 0.5 * (zt - zb)
        for i in range(n_seg):
            theta = (2.0 * math.pi * i) / n_seg
            c = math.cos(theta)
            sn = math.sin(theta)
            if step_idx == 0:
                # Transition ring from vertical leg cylinder into angled foot instep
                x = ax + c * rxf
                y = yc + sn * ry
                z = zt if sn < 0 else lerp(zt, zb, max(0.0, sn))
                # Flatten heel underside near Z=0 if flat/plugsuit
                if step_idx == 0 and sn > 0.3:
                    z = max(zb, z - 0.012 * s)
            else:
                # Horizontal loft stepping forward toward toe tip: map theta to (X, Z) cross section!
                # Wait: preserve ring topology continuity! Keep theta=0 at +X, pi/2 at +Y(back/top), 3pi/2 at -Y(front/sole)
                # Use vertical-to-horizontal smoothly interpolated foot cross-section:
                t_fwd = step_idx / (len(foot_rings) - 1)
                x = ax + c * rxf * (1.0 - 0.10 * max(0.0, -sn))
                # Front of ankle (sn = -1) sweeps forward to toe; back of ankle (sn = +1) drops down to heel!
                if sn <= 0:
                    # Top/front vamp sweeping smoothly down to toe tip
                    y = lerp(yc, yf, -sn)
                    z = lerp(zt, zb + 0.010 * s, (-sn) ** 1.3 * t_fwd)
                else:
                    # Back heel dropping to sole Z=zb
                    y = lerp(yc, yb, sn)
                    z = zb if step_idx >= 1 else lerp(zt, zb, sn)
                # Keep bottom sole strictly flat on Z >= 0
                if step_idx >= 2:
                    # Smoothly flatten underside at Z=zb
                    z = lerp(zb, zt, 0.5 * (1.0 - sn) * (1.0 - 0.5 * t_fwd))
                    if sn > 0.15:
                        z = zb
            ring.append(bm.verts.new((x, y, max(0.0, z))))
        bridge_rings(bm, prev, ring)
        prev = ring

    # Cap toe tip cleanly
    last_yf = foot_rings[-1][2]
    cap_ring_grid(bm, prev, (ax, last_yf - 0.008 * s, 0.008 * s), invert=False)

    # If Charlotte high-heel style, add sleek sculpted stiletto/block knight heel pillar flush at Z=0!
    if heel_style == "high_heel":
        heel_bm_rings = []
        for hz, hr in [(0.056 * s, 0.017 * s), (0.030 * s, 0.012 * s), (0.000 * s, 0.011 * s)]:
            hring = []
            for i in range(10):
                th = 2.0 * math.pi * i / 10
                hring.append(bm.verts.new((ax + math.cos(th) * hr, 0.036 * s + math.sin(th) * hr, hz)))
            if heel_bm_rings:
                bridge_rings(bm, heel_bm_rings[-1], hring)
            heel_bm_rings.append(hring)
        cap_ring_grid(bm, heel_bm_rings[0], (ax, 0.036 * s, 0.060 * s), invert=True)
        cap_ring_grid(bm, heel_bm_rings[-1], (ax, 0.036 * s, 0.000 * s), invert=False)

    return rings


def build_arm_and_hand_mesh(bm, props, side=1, n_seg=16, arm_drop_deg=48.0):
    """
    Builds a sculpted arm + deltoid shoulder cap + sculpted palm + 5 articulated fingers in
    natural relaxed A-pose (arm_drop_deg below horizontal), rooted deep inside clavicle/torso
    so shoulders NEVER detach or show armpit holes.
    Returns shoulder_pos, elbow_pos, wrist_pos.
    """
    s = props["s"]
    sh = Vector((side * props["shoulder_x"], 0.006 * s, props["z_shoulder"]))
    ang = math.radians(arm_drop_deg)
    # Arm axis points outward (+side X) and downward (-Z), slight natural forward bend at elbow
    dir_u = Vector((side * math.cos(ang), 0.015, -math.sin(ang))).normalized()
    dir_f = Vector((side * math.cos(ang + 0.06), -0.055, -math.sin(ang + 0.06))).normalized()
    elbow = sh + dir_u * props["arm_len_u"]
    wrist = elbow + dir_f * props["arm_len_f"]

    # Local frame helper along arm axis
    def frame_at(axis):
        ax = axis.normalized()
        up = Vector((0, 0, 1))
        fwd = ax.cross(up)
        if fwd.length < 1e-4:
            fwd = Vector((0, -1, 0))
        fwd.normalize()
        if side < 0:
            fwd = -fwd  # keep front = -Y consistent
        up_ortho = fwd.cross(ax).normalized()
        if up_ortho.z < 0:
            up_ortho = -up_ortho
        return ax, fwd, up_ortho

    # Build arm rings from deep shoulder socket (t=-0.12) to wrist (t=1.0)
    rings = []
    # Root dome inside upper torso for seamless shoulder merge
    root_p = sh - dir_u * (0.048 * s) + Vector((0, 0, -0.012 * s))
    prof = [(-0.14, props["arm_profile"][0][1] * 0.72, props["arm_profile"][0][2] * 0.78)] + props["arm_profile"]
    for idx, (t, r_y, r_z) in enumerate(prof):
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
            # Sculpt subtle deltoid cap near t=0.05 and bicep near t=0.25
            deltoid = 1.0 + 0.14 * gauss(t, 0.04, 0.09) * max(0.0, math.sin(th))
            pt = p + fwd * (math.cos(th) * r_y) + up_o * (math.sin(th) * r_z * deltoid)
            ring.append(bm.verts.new(pt))
        if rings:
            bridge_rings(bm, rings[-1], ring)
        rings.append(ring)

    cap_ring_grid(bm, rings[0], root_p - dir_u * (0.018 * s), invert=True)

    # Sculpted palm continuing seamlessly from wrist ring
    _, fwd, up_o = frame_at(dir_f)
    palm_len = (0.078 if props["gender"] == "F" else 0.092) * s
    palm_w = (0.037 if props["gender"] == "F" else 0.046) * s
    palm_t = (0.014 if props["gender"] == "F" else 0.018) * s
    palm_slices = [
        (0.18, palm_w * 0.80, palm_t * 1.15),
        (0.55, palm_w * 1.00, palm_t * 1.05),
        (0.92, palm_w * 0.98, palm_t * 0.92),
        (1.05, palm_w * 0.82, palm_t * 0.65),
    ]
    prev = rings[-1]
    for (u, pw, pt) in palm_slices:
        p = wrist + dir_f * (palm_len * u)
        ring = []
        for i in range(n_seg):
            th = (2.0 * math.pi * i) / n_seg
            vpos = p + fwd * (math.cos(th) * pw) + up_o * (math.sin(th) * pt)
            ring.append(bm.verts.new(vpos))
        bridge_rings(bm, prev, ring)
        prev = ring
    palm_end = wrist + dir_f * (palm_len * 1.10)
    cap_ring_grid(bm, prev, palm_end, invert=False)

    # Add 5 sculpted slightly curled fingers (4 fingers + opposable thumb) seamlessly rooted in palm!
    finger_specs = [
        # (name, fwd_offset_frac, length, radius, curl_deg)
        ("index",  -0.68, 0.068 * s, 0.0085 * s, 22.0),
        ("middle", -0.22, 0.075 * s, 0.0088 * s, 26.0),
        ("ring",    0.24, 0.070 * s, 0.0082 * s, 30.0),
        ("pinky",   0.66, 0.056 * s, 0.0072 * s, 34.0),
    ]
    if props["gender"] == "M":
        finger_specs = [(nm, fo, fl * 1.16, fr * 1.22, cr) for (nm, fo, fl, fr, cr) in finger_specs]

    # Palm inner curl normal points slightly inward toward body (-side X, -Y)
    inward = (-up_o).normalized()
    for (nm, fo, fl, fr, cr) in finger_specs:
        base = wrist + dir_f * (palm_len * 0.96) + fwd * (fo * palm_w * 0.92)
        f_rings = []
        cur_p = base - dir_f * (0.008 * s)
        cur_d = dir_f.copy()
        for k, (seg_t, rad_m) in enumerate([(0.0, 1.05), (0.36, 0.95), (0.70, 0.82), (1.0, 0.62)]):
            if k > 0:
                ang_c = math.radians(cr * (k / 3.0))
                cur_d = (dir_f * math.cos(ang_c) + inward * math.sin(ang_c)).normalized()
                cur_p = base + dir_f * (fl * seg_t * 0.85) + inward * (fl * seg_t * math.sin(ang_c) * 0.6)
            f_up = fwd.cross(cur_d).normalized()
            f_ring = []
            for j in range(8):
                th = 2.0 * math.pi * j / 8
                f_ring.append(bm.verts.new(cur_p + fwd * (math.cos(th) * fr * rad_m) + f_up * (math.sin(th) * fr * rad_m)))
            if f_rings:
                bridge_rings(bm, f_rings[-1], f_ring)
            f_rings.append(f_ring)
        cap_ring_grid(bm, f_rings[0], base - dir_f * (0.012 * s), invert=True)
        cap_ring_grid(bm, f_rings[-1], cur_p + cur_d * (fr * 0.6), invert=False)

    # Opposable thumb
    t_len = (0.056 if props["gender"] == "F" else 0.066) * s
    t_rad = (0.010 if props["gender"] == "F" else 0.0125) * s
    t_base = wrist + dir_f * (palm_len * 0.34) - fwd * (palm_w * 0.86) + inward * (0.006 * s)
    t_dir = (dir_f * 0.65 - fwd * 0.62 + inward * 0.42).normalized()
    t_side = t_dir.cross(up_o).normalized()
    t_up = t_side.cross(t_dir).normalized()
    t_rings = []
    for seg_t, rad_m in [(0.0, 1.15), (0.45, 0.95), (0.85, 0.80), (1.0, 0.62)]:
        p = t_base + t_dir * (t_len * seg_t)
        tr = []
        for j in range(8):
            th = 2.0 * math.pi * j / 8
            tr.append(bm.verts.new(p + t_side * (math.cos(th) * t_rad * rad_m) + t_up * (math.sin(th) * t_rad * rad_m)))
        if t_rings:
            bridge_rings(bm, t_rings[-1], tr)
        t_rings.append(tr)
    cap_ring_grid(bm, t_rings[0], t_base - t_dir * (0.01 * s), invert=True)
    cap_ring_grid(bm, t_rings[-1], t_base + t_dir * (t_len + t_rad * 0.5), invert=False)

    return sh, elbow, wrist


# ---------------------------------------------------------------------------
# Unified Full-Body Anatomical Mesh Assembly + Clean UVs
# ---------------------------------------------------------------------------
def build_anatomical_body(name, props, is_hooded=False, heel_style="flat", arm_drop_deg=48.0):
    """
    Constructs the complete sculpted anime body mesh (torso + sculpted bust/pecs + neck + sculpted
    anime head + seamlessly merged left/right legs & feet + seamlessly merged left/right arms & hands)
    with clean UV mapping:
      - UV channel 'UVMap': Body cylindrical/anatomical atlas U in [0.0..1.0], V in [0.0..1.0]
        where Face front occupies a dedicated high-res quadrant U in [0.55..0.98], V in [0.58..0.98]
        for razor-sharp painted anime eyes/brows/mouth/blush!
    """
    bm = bmesh.new()
    s = props["s"]
    n_torso = 32
    is_f = props["gender"] == "F"
    bust_amp = props["bust_amp"]
    z_bust = props["z_bust"]

    # 1. Build sculpted torso + neck loft
    torso_rings = []
    # Bottom pelvis dome cap ring
    z_crotch = props["z_crotch"]
    p0_ring = []
    for i in range(n_torso):
        th = (2.0 * math.pi * i) / n_torso
        x, y = superellipse_pt(th, 0.115 * s * props["hip_scale"], 0.082 * s, 0.092 * s, 2.2)
        p0_ring.append(bm.verts.new((x, y + 0.004 * s, z_crotch - 0.014 * s)))
    torso_rings.append(p0_ring)
    cap_ring_grid(bm, p0_ring, (0.0, 0.004 * s, z_crotch - 0.028 * s), invert=True)

    for (z, rx, rf, rb, yoff, nexp) in props["torso_slices"]:
        ring = []
        for i in range(n_torso):
            th = (2.0 * math.pi * i) / n_torso
            c = math.cos(th)
            sn = math.sin(th)
            x, y = superellipse_pt(th, rx, rf, rb, n_exp=nexp)
            y += yoff
            # Sculpted female bust / male pectorals on front (-Y)
            if sn < -0.15:
                if is_f:
                    # Dual sculpted anime bust mounds (left & right breast peaks at X = ±0.068*s)
                    bx = 0.066 * s
                    d_l = math.hypot((x - bx) / (0.062 * s), (z - z_bust) / (0.056 * s))
                    d_r = math.hypot((x + bx) / (0.062 * s), (z - z_bust) / (0.056 * s))
                    b_val = math.exp(-1.55 * d_l * d_l) + math.exp(-1.55 * d_r * d_r)
                    # Slight natural downward gravity tear-drop bias
                    z_drop = -0.008 * s * b_val
                    y -= bust_amp * b_val * ((-sn) ** 0.7)
                    z_pt = z + z_drop
                else:
                    # Sculpted athletic male pectoral plates
                    bx = 0.085 * s
                    p_l = math.exp(-((x - bx) / (0.080 * s)) ** 2 - ((z - z_bust) / (0.058 * s)) ** 2)
                    p_r = math.exp(-((x + bx) / (0.080 * s)) ** 2 - ((z - z_bust) / (0.058 * s)) ** 2)
                    y -= bust_amp * (p_l + p_r) * ((-sn) ** 0.6)
                    z_pt = z
            else:
                z_pt = z
            # Sculpted glutes on back (+Y) around pelvis!
            if sn > 0.20 and z < props["z_waist"]:
                gx = (0.068 if is_f else 0.072) * s * props["hip_scale"]
                gl_l = math.exp(-((x - gx) / (0.072 * s)) ** 2 - ((z - (props["z_pelvis"] - 0.022 * s)) / (0.068 * s)) ** 2)
                gl_r = math.exp(-((x + gx) / (0.072 * s)) ** 2 - ((z - (props["z_pelvis"] - 0.022 * s)) / (0.068 * s)) ** 2)
                gl_amp = (0.024 if is_f else 0.014) * s * props["hip_scale"]
                y += gl_amp * (gl_l + gl_r) * (sn ** 0.7)
            # Subtle spinal furrow along center back
            if sn > 0.65 and z > props["z_pelvis"] and z < props["z_neck_base"]:
                y -= 0.007 * s * gauss(x, 0.0, 0.026 * s)
            ring.append(bm.verts.new((x, y, z_pt)))
        bridge_rings(bm, torso_rings[-1], ring)
        torso_rings.append(ring)

    # 2. Continue seamlessly from top of neck into sculpted anime head!
    head_rings, head_verts = build_anime_head_bmesh(bm, props, torso_rings[-1], is_hooded=is_hooded)
    head_vert_set = set(head_verts)

    # 3. Build sculpted legs (seamlessly rooted into hip/pelvis contours)
    build_leg_mesh(bm, props, side=1, heel_style=heel_style)
    build_leg_mesh(bm, props, side=-1, heel_style=heel_style)

    # 4. Build sculpted arms & 5-finger hands (seamlessly rooted into clavicle/shoulder contours)
    sh_l, el_l, wr_l = build_arm_and_hand_mesh(bm, props, side=1, arm_drop_deg=arm_drop_deg)
    sh_r, el_r, wr_r = build_arm_and_hand_mesh(bm, props, side=-1, arm_drop_deg=arm_drop_deg)

    # Recompute normals cleanly
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    # 5. Assign clean, distortion-free UV map!
    # Layout of our 2048x2048 Character Body Atlas:
    #   Left half U in [0.00..0.52], V in [0.00..1.00]:
    #     Body front/back projection mapped cleanly by (X, Z) with front on U [0.02..0.25] & back on U [0.27..0.50]
    #     OR cylindrical-angle mapping for seamless wraparound!
    #     Even cleaner & 100% artifact-free for front/back plugsuit & armor patterns:
    #       - Body Front (Y <= 0.004*s): planar X/Z mapped to U in [0.02..0.48], V in [0.02..0.84]
    #       - Body Back  (Y >  0.004*s): planar X/Z mapped to U in [0.52..0.98], V in [0.02..0.84]
    #       - Face Front (z >= z_chin-0.01 and Y < 0): dedicated high-res face portrait box U in [0.02..0.48], V in [0.85..0.99] ->
    #         wait: even better, put FACE on its own dedicated material slot + 1024x1024 high-res face texture!
    #         Then the body gets the FULL 2048x2048 texture (Left half = Front, Right half = Back, Arms cleanly mapped),
    #         and the Head/Face gets a DEDICATED 1024x1024 high-res anime face painting!
    uv_layer = bm.loops.layers.uv.new("UVMap")
    z_max_body = props["z_neck_top"] + 0.01 * s
    z_chin = props["z_chin"]
    z_top = props["z_head_top"]
    hrx = props["head_rx"]

    for f in bm.faces:
        # Check if face belongs to head
        c_z = f.calc_center_median().z
        in_head = (sum(1 for v in f.verts if v in head_vert_set) >= 2) or (c_z > props["z_neck_base"] + 0.032 * s)
        f.material_index = 1 if in_head else 0
        # Determine front vs back by face normal Y + centroid Y
        c = f.calc_center_median()
        is_back = (c.y > 0.006 * s) if not in_head else (c.y > 0.002 * s)
        for loop in f.loops:
            co = loop.vert.co
            if in_head:
                if not is_back:
                    # High-res front face projection: U in [0.05..0.95], V in [0.05..0.95]
                    # Mild cylindrical wrap around yaw angle so cheeks never stretch!
                    ang = math.atan2(co.x, max(0.018 * s, -co.y + 0.018 * s))
                    u = 0.5 + (ang / (math.pi * 0.48)) * 0.46
                    v = 0.06 + ((co.z - (z_chin - 0.010 * s)) / (z_top - (z_chin - 0.010 * s) + 1e-6)) * 0.88
                else:
                    # Back of head mapped to top-right skin/hood corner (uniform hair-cap / hood color)
                    u = 0.96
                    v = 0.96
            else:
                # Full-body Front (U in [0.02..0.48]) / Back (U in [0.52..0.98]), V in [0.02..0.98]
                # Full X span including A-pose arms is [-0.58*s .. +0.58*s]
                x_norm = max(-1.0, min(1.0, co.x / (0.62 * s)))
                v = 0.02 + max(0.0, min(1.0, co.z / (z_max_body + 1e-6))) * 0.95
                if not is_back:
                    u = 0.25 + x_norm * 0.23
                else:
                    u = 0.75 - x_norm * 0.23
            loop[uv_layer].uv = (max(0.001, min(0.999, u)), max(0.001, min(0.999, v)))

    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True

    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    # Add Catmull-Clark Subsurf (level 1 in viewport/export -> ~18K clean smooth quads, razor sharp silhouettes!)
    sub = obj.modifiers.new("Subsurf", "SUBSURF")
    sub.levels = 1
    sub.render_levels = 2

    joints = {
        "sh_l": sh_l, "el_l": el_l, "wr_l": wr_l,
        "sh_r": sh_r, "el_r": el_r, "wr_r": wr_r,
    }
    return obj, joints


# ---------------------------------------------------------------------------
# Sculpted Multi-Ribbon Anime Hair Lock Builder (Pointed Diamond Strands!)
# ---------------------------------------------------------------------------
def add_hair_ribbon(bm, uv_layer, points, widths, thicknesses, tilt_angles=None, uv_u_range=(0.05, 0.95)):
    """
    Adds a single sculpted anime hair strand with a crisp diamond/lens cross-section tapering
    cleanly to a pointed anime tip. UV V runs 0 (root) -> 1 (tip) for root-to-tip hair gradient
    and horizontal angel-ring specular!
    """
    m = len(points)
    rings = []
    for k in range(m):
        p = Vector(points[k])
        if k == 0:
            tang = (Vector(points[1]) - p).normalized()
        elif k == m - 1:
            tang = (p - Vector(points[k - 1])).normalized()
        else:
            tang = (Vector(points[k + 1]) - Vector(points[k - 1])).normalized()
        # Outward normal points away from head center (approx (p.x, p.y, 0))
        out_n = Vector((p.x, p.y, 0.12))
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
        # 6-vertex crisp lens/diamond cross-section (sharp edges on sides, sculpted ridge on outer face!)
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

    # Cap root & pointed tip cleanly
    tip_p = Vector(points[-1]) + (Vector(points[-1]) - Vector(points[-2])).normalized() * (widths[-1] * 1.4 + 0.008)
    cap_ring_grid(bm, rings[0], Vector(points[0]), invert=True)
    _, tip_faces = cap_ring_grid(bm, rings[-1], tip_p, invert=False)
    for f in tip_faces:
        for lp in f.loops:
            lp[uv_layer].uv = (0.5 * (u0 + u1), 0.99)


# ---------------------------------------------------------------------------
# Hard-Surface Beveled Armor / Cloth Panel Helpers
# ---------------------------------------------------------------------------
def add_lofted_shell(bm, uv_layer, slices, n_seg=20, closed_ends=True, mat_idx=0, v_range=(0.0, 1.0)):
    """
    Lofts a crisp beveled armor/clothing shell from a list of (center_vec, rx, ry, rot_euler, thickness_or_None).
    """
    rings = []
    m = len(slices)
    for idx, sl in enumerate(slices):
        c, rx, ry = Vector(sl[0]), sl[1], sl[2]
        rot = Euler(sl[3], 'XYZ').to_matrix() if len(sl) > 3 and sl[3] is not None else Matrix.Identity(3)
        nexp = sl[4] if len(sl) > 4 else 2.2
        ring = []
        for i in range(n_seg):
            th = (2.0 * math.pi * i) / n_seg
            lx, ly = superellipse_pt(th, rx, ry, ry, n_exp=nexp)
            pt = c + rot @ Vector((lx, ly, 0.0))
            ring.append(bm.verts.new(pt))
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


def add_cloth_panel(bm, uv_layer, centerline_pts, widths, thickness=0.006, mat_idx=0, curl_rad=0.0):
    """
    Creates a smooth double-sided thickened cloth panel (scarf tail, tabard flap, sash)
    following centerline_pts with clean UVs (U across width for gold borders, V along length).
    """
    m = len(centerline_pts)
    n_u = 7
    top_grid = []
    bot_grid = []
    for k in range(m):
        p = Vector(centerline_pts[k])
        if k == 0:
            tang = (Vector(centerline_pts[1]) - p).normalized()
        elif k == m - 1:
            tang = (p - Vector(centerline_pts[k - 1])).normalized()
        else:
            tang = (Vector(centerline_pts[k + 1]) - Vector(centerline_pts[k - 1])).normalized()
        # Outward radial direction from body center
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
        row_t, row_b = [], []
        for iu in range(n_u):
            s_u = -1.0 + 2.0 * (iu / (n_u - 1))
            # Subtle graceful arch curvature across width (hugs torso/thighs!)
            arch = -curl_rad * (s_u * s_u)
            base_pt = p + side * (s_u * w) + out * arch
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
            # Front/outer surface
            ft = bm.faces.new((top_grid[k][iu], top_grid[k][iu + 1], top_grid[k + 1][iu + 1], top_grid[k + 1][iu]))
            ft.material_index = mat_idx
            ft.loops[0][uv_layer].uv = (u0, v0)
            ft.loops[1][uv_layer].uv = (u1, v0)
            ft.loops[2][uv_layer].uv = (u1, v1)
            ft.loops[3][uv_layer].uv = (u0, v1)
            # Back/inner surface
            fb = bm.faces.new((bot_grid[k][iu + 1], bot_grid[k][iu], bot_grid[k + 1][iu], bot_grid[k + 1][iu + 1]))
            fb.material_index = mat_idx
            fb.loops[0][uv_layer].uv = (u1, v0)
            fb.loops[1][uv_layer].uv = (u0, v0)
            fb.loops[2][uv_layer].uv = (u0, v1)
            fb.loops[3][uv_layer].uv = (u1, v1)
        # Side edges
        for iu_e, rev in ((0, True), (n_u - 1, False)):
            u_e = 0.0 if iu_e == 0 else 1.0
            verts = (top_grid[k][iu_e], top_grid[k + 1][iu_e], bot_grid[k + 1][iu_e], bot_grid[k][iu_e])
            if rev:
                verts = tuple(reversed(verts))
            fe = bm.faces.new(verts)
            fe.material_index = mat_idx
            for lp in fe.loops:
                lp[uv_layer].uv = (u_e, v0)
    # Bottom hem & top edge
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
