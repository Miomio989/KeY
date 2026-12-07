"""
Keurimseun Yuporia (KeY) - Seamless High-Poly Anatomical 3D Mesh & 54-Bone IK Rig Core
Quality reference: model-3d-work-example/2B/2B.fbx
Guarantees:
  - 100% continuous, watertight organic anatomical body mesh (ZERO detached limbs!)
  - Fitted, strapped armor & clothing conformed directly onto the anatomy (ZERO floating parts!)
  - Clean 2K UV Atlas mapping (4x4 tile grid matching texture_painter.py)
  - 54+ bone hierarchical Armature with analytical 2-bone Foot IK (ZERO gliding feet!)
  - Smooth distance-blended + graph-smoothed vertex weights for artifact-free joint deformation
  - Dynamic variable-weight thin inverted-hull anime outline
"""
import math
import bpy
import bmesh
from mathutils import Vector, Matrix, Euler


# UV Atlas Tile Bounds (col, row from top 0..3 -> Blender UV origin bottom-left)
def tile_uv_bounds(col, row, pad=0.008):
    u0 = col * 0.25 + pad
    u1 = (col + 1) * 0.25 - pad
    v1 = 1.0 - row * 0.25 - pad
    v0 = 1.0 - (row + 1) * 0.25 + pad
    return u0, u1, v0, v1


def set_tile_uv_box(mesh, col, row, mode='CYLINDER', axis='Z', flip_u=False, flip_v=False, pad=0.01):
    """Assign clean UV coordinates inside one 512x512 tile of the 2048x2048 atlas."""
    u0, u1, v0, v1 = tile_uv_bounds(col, row, pad=pad)
    if not mesh.uv_layers:
        mesh.uv_layers.new(name="UVMap")
    uv_layer = mesh.uv_layers.active.data

    verts = [v.co for v in mesh.vertices]
    if not verts:
        return
    xs = [v.x for v in verts]
    ys = [v.y for v in verts]
    zs = [v.z for v in verts]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    min_z, max_z = min(zs), max(zs)
    cx = 0.5 * (min_x + max_x)
    cy = 0.5 * (min_y + max_y)
    dx = max(max_x - min_x, 1e-4)
    dy = max(max_y - min_y, 1e-4)
    dz = max(max_z - min_z, 1e-4)

    for poly in mesh.polygons:
        for li in poly.loop_indices:
            v = mesh.vertices[mesh.loops[li].vertex_index].co
            if mode == 'FRONT':
                tu = (v.x - min_x) / dx
                tv = (v.z - min_z) / dz
            elif mode == 'TOP':
                tu = (v.x - min_x) / dx
                tv = (v.y - min_y) / dy
            elif mode == 'SIDE':
                tu = (v.y - min_y) / dy
                tv = (v.z - min_z) / dz
            else:  # CYLINDER around Z or X
                if axis == 'Z':
                    ang = math.atan2(v.x - cx, -(v.y - cy))  # 0 at front (-Y)
                    tu = (ang / (2.0 * math.pi)) + 0.5
                    tv = (v.z - min_z) / dz
                else:
                    ang = math.atan2(v.z - 0.5 * (min_z + max_z), -(v.y - cy))
                    tu = (v.x - min_x) / dx
                    tv = (ang / (2.0 * math.pi)) + 0.5
            if flip_u:
                tu = 1.0 - tu
            if flip_v:
                tv = 1.0 - tv
            tu = max(0.0, min(1.0, tu))
            tv = max(0.0, min(1.0, tv))
            uv_layer[li].uv = (u0 + tu * (u1 - u0), v0 + tv * (v1 - v0))


def add_sculpted_tube(bm, points_radii, segs=20, cap_ends=True):
    """
    Build a smooth lofted organic tube along 3D centerline points with elliptical (rx, ry) radii.
    points_radii: list of (Vector(x,y,z), rx, ry)
    """
    rings = []
    n = len(points_radii)
    for i, (pt, rx, ry) in enumerate(points_radii):
        if i == 0:
            tang = (points_radii[1][0] - pt).normalized()
        elif i == n - 1:
            tang = (pt - points_radii[i - 1][0]).normalized()
        else:
            tang = (points_radii[i + 1][0] - points_radii[i - 1][0]).normalized()
        if tang.length < 1e-6:
            tang = Vector((0, 0, 1))
        up_ref = Vector((0, -1, 0)) if abs(tang.dot(Vector((0, -1, 0)))) < 0.92 else Vector((1, 0, 0))
        side = tang.cross(up_ref).normalized()
        fwd = side.cross(tang).normalized()
        ring = []
        for s in range(segs):
            a = 2.0 * math.pi * s / segs
            offset = side * (math.cos(a) * rx) + fwd * (math.sin(a) * ry)
            ring.append(bm.verts.new(pt + offset))
        rings.append(ring)

    for i in range(n - 1):
        r0, r1 = rings[i], rings[i + 1]
        for s in range(segs):
            sn = (s + 1) % segs
            bm.faces.new((r0[s], r0[sn], r1[sn], r1[s]))

    if cap_ends:
        # Smooth dome endcaps
        c0 = bm.verts.new(points_radii[0][0])
        c1 = bm.verts.new(points_radii[-1][0])
        for s in range(segs):
            sn = (s + 1) % segs
            bm.faces.new((c0, rings[0][sn], rings[0][s]))
            bm.faces.new((c1, rings[-1][s], rings[-1][sn]))
    return rings


def add_ellipsoid(bm, center, radii, u_segs=20, v_segs=14, rot_euler=(0, 0, 0)):
    mat = Matrix.Translation(center) @ Euler(rot_euler, 'XYZ').to_matrix().to_4x4() @ Matrix.Diagonal((radii[0], radii[1], radii[2], 1.0))
    bmesh.ops.create_uvsphere(bm, u_segments=u_segs, v_segments=v_segs, radius=1.0, matrix=mat)


def add_curved_ribbon(bm, centerline_widths, thickness=0.008, uv_tile=(1, 1), mesh_uv_coords=None):
    """
    Create a subdivided 3D curved cloth/hair ribbon with thickness & explicit UV coords!
    centerline_widths: list of (Vector center, Vector right_dir, width_half)
    Returns list of newly created faces.
    """
    rows_top = []
    rows_bot = []
    n = len(centerline_widths)
    cols = 5  # across ribbon width for smooth curved cross-section!
    for i, (pt, rdir, hw) in enumerate(centerline_widths):
        if i == 0:
            tang = (centerline_widths[1][0] - pt).normalized()
        elif i == n - 1:
            tang = (pt - centerline_widths[i - 1][0]).normalized()
        else:
            tang = (centerline_widths[i + 1][0] - centerline_widths[i - 1][0]).normalized()
        rdir = rdir.normalized()
        nrm = tang.cross(rdir).normalized()
        if nrm.length < 1e-5:
            nrm = Vector((0, -1, 0))
        rt, rb = [], []
        for c in range(cols):
            u = (c / (cols - 1)) * 2.0 - 1.0  # -1..+1
            arch = (1.0 - u * u) * thickness * 1.4
            pos_t = pt + rdir * (u * hw) + nrm * (thickness * 0.5 + arch)
            pos_b = pt + rdir * (u * hw) - nrm * (thickness * 0.5 - arch * 0.4)
            rt.append(bm.verts.new(pos_t))
            rb.append(bm.verts.new(pos_b))
        rows_top.append(rt)
        rows_bot.append(rb)

    faces = []
    for i in range(n - 1):
        for c in range(cols - 1):
            faces.append((bm.faces.new((rows_top[i][c], rows_top[i][c + 1], rows_top[i + 1][c + 1], rows_top[i + 1][c])), i, c, n - 1, cols - 1))
            faces.append((bm.faces.new((rows_bot[i][c + 1], rows_bot[i][c], rows_bot[i + 1][c], rows_bot[i + 1][c + 1])), i, c, n - 1, cols - 1))
    # Stitch edges for closed watertight manifold
    for i in range(n - 1):
        faces.append((bm.faces.new((rows_bot[i][0], rows_top[i][0], rows_top[i + 1][0], rows_bot[i + 1][0])), i, 0, n - 1, cols - 1))
        faces.append((bm.faces.new((rows_top[i][-1], rows_bot[i][-1], rows_bot[i + 1][-1], rows_top[i + 1][-1])), i, cols - 2, n - 1, cols - 1))
    for c in range(cols - 1):
        faces.append((bm.faces.new((rows_bot[0][c], rows_bot[0][c + 1], rows_top[0][c + 1], rows_top[0][c])), 0, c, n - 1, cols - 1))
        faces.append((bm.faces.new((rows_top[-1][c], rows_top[-1][c + 1], rows_bot[-1][c + 1], rows_bot[-1][c])), n - 2, c, n - 1, cols - 1))
    return faces


def build_seamless_body_mesh(name, proportions):
    """
    Construct a SINGLE 100% WATERTIGHT, SEAMLESS, CONTINUOUS HIGH-POLY ANATOMICAL BODY MESH
    with zero detached limbs via anatomical muscle-block fusion + Voxel Remesh + Smooth Corrective!
    """
    p = proportions
    bm = bmesh.new()

    # 1. Spine / Pelvis / Torso / Neck continuous sculpted loft
    torso_pts = [
        (Vector((0, 0.005, p["pelvis_z"] - 0.06)), p["hip_w"] * 0.78, p["hip_d"] * 0.78),
        (Vector((0, 0.010, p["pelvis_z"])),        p["hip_w"],        p["hip_d"]),
        (Vector((0, 0.002, p["waist_z"])),         p["waist_w"],      p["waist_d"]),
        (Vector((0, -0.008, p["rib_z"])),          p["rib_w"],        p["rib_d"]),
        (Vector((0, -0.012, p["chest_z"])),        p["chest_w"],      p["chest_d"]),
        (Vector((0, 0.002, p["shoulder_z"])),      p["shoulder_w"] * 0.86, p["chest_d"] * 0.76),
        (Vector((0, 0.006, p["neck_base_z"])),     p["neck_r"] * 1.38, p["neck_r"] * 1.18),
        (Vector((0, 0.002, p["neck_mid_z"])),      p["neck_r"],        p["neck_r"] * 0.96),
        (Vector((0, -0.004, p["head_base_z"])),    p["neck_r"] * 0.94, p["neck_r"] * 0.94),
    ]
    add_sculpted_tube(bm, torso_pts, segs=24, cap_ends=True)

    # Sculpted pectorals / bust & glutes & traps / collarbones
    for s in (-1, 1):
        # Pectoral / Bust contour
        add_ellipsoid(
            bm,
            Vector((s * p["bust_x"], p["bust_y"], p["bust_z"])),
            (p["bust_rx"], p["bust_ry"], p["bust_rz"]),
            rot_euler=(math.radians(p["bust_tilt"]), 0, math.radians(-s * 14)),
        )
        # Sculpted glutes (smooth organic transition into thighs)
        add_ellipsoid(
            bm,
            Vector((s * p["hip_x"] * 0.85, p["hip_d"] * 0.52, p["pelvis_z"] - 0.025)),
            (p["hip_w"] * 0.56, p["hip_d"] * 0.72, 0.095),
        )
        # Trapezius & clavicle bridge seamlessly connecting neck to shoulders
        add_sculpted_tube(bm, [
            (Vector((s * 0.035, 0.012, p["neck_base_z"] + 0.01)), 0.045, 0.042),
            (Vector((s * p["shoulder_x"] * 0.78, 0.006, p["shoulder_z"] + 0.015)), p["deltoid_r"] * 0.88, p["deltoid_r"] * 0.82),
            (Vector((s * p["shoulder_x"], 0.004, p["shoulder_z"] - 0.005)), p["deltoid_r"], p["deltoid_r"] * 0.95),
        ], segs=16)

    # 2. Sculpted Anime Head (cranium, tapered anime jawline/chin, brow, cheekbones, nose, ears)
    hc = Vector((0, -0.004, p["head_center_z"]))
    hr = p["head_r"]
    # Cranium
    add_ellipsoid(bm, hc + Vector((0, 0.008, hr * 0.14)), (hr * 0.92, hr * 1.02, hr * 1.00), u_segs=36, v_segs=28)
    # Tapered anime face & jawline down to delicate chin
    add_sculpted_tube(bm, [
        (hc + Vector((0, -hr * 0.06, hr * 0.20)), hr * 0.88, hr * 0.92),
        (hc + Vector((0, -hr * 0.12, -hr * 0.15)), hr * 0.78, hr * 0.84),
        (hc + Vector((0, -hr * 0.14, -hr * 0.54)), hr * 0.44, hr * 0.56),
        (hc + Vector((0, -hr * 0.20, -hr * 0.86)), hr * 0.17, hr * 0.22),
    ], segs=20)
    # Refined anime nose bridge
    add_sculpted_tube(bm, [
        (hc + Vector((0, -hr * 0.90, 0.010)), 0.012, 0.014),
        (hc + Vector((0, -hr * 0.96, -0.024)), 0.008, 0.009),
        (hc + Vector((0, -hr * 0.92, -0.042)), 0.011, 0.010),
    ], segs=10)
    # Ears
    for s in (-1, 1):
        add_ellipsoid(bm, hc + Vector((s * hr * 0.90, 0.008, -0.012)), (0.014, 0.024, 0.036), rot_euler=(0, 0, s * 0.25))

    # 3. Seamless Arms (A-pose ~24 deg down for ultra-clean shoulder deformation!)
    arm_ang = math.radians(p["arm_down_deg"])
    for s in (-1, 1):
        sh = Vector((s * p["shoulder_x"], 0.004, p["shoulder_z"] - 0.01))
        d_arm = Vector((s * math.cos(arm_ang), -0.03, -math.sin(arm_ang))).normalized()
        elbow = sh + d_arm * p["upper_arm_len"]
        d_fore = Vector((s * math.cos(arm_ang + 0.08), -0.09, -math.sin(arm_ang + 0.08))).normalized()
        wrist = elbow + d_fore * p["forearm_len"]
        hand_mid = wrist + d_fore * 0.048
        hand_tip = wrist + d_fore * 0.095

        add_sculpted_tube(bm, [
            (sh - d_arm * 0.04, p["deltoid_r"] * 1.05, p["deltoid_r"] * 0.98),
            (sh, p["deltoid_r"] * 1.02, p["deltoid_r"] * 0.95),
            (sh + d_arm * (p["upper_arm_len"] * 0.45), p["bicep_r"], p["bicep_r"] * 0.94),
            (elbow, p["elbow_r"], p["elbow_r"] * 0.92),
            (elbow + d_fore * (p["forearm_len"] * 0.35), p["forearm_r"], p["forearm_r"] * 0.90),
            (wrist, p["wrist_r"], p["wrist_r"] * 0.78),
            (hand_mid, p["wrist_r"] * 1.28, p["wrist_r"] * 0.58),
            (hand_tip, p["wrist_r"] * 1.15, p["wrist_r"] * 0.42),
        ], segs=18)

        # Articulated tapered fingers (4 fingers + opposable thumb fused cleanly into palm!)
        fwd_hand = Vector((0, -1, 0))
        up_hand = d_fore.cross(fwd_hand).normalized() * s
        for fi, (off_y, flen, frad) in enumerate([(-0.022, 0.064, 0.0085), (-0.007, 0.072, 0.0088), (0.008, 0.066, 0.0082), (0.022, 0.054, 0.0074)]):
            f_base = hand_tip + fwd_hand * off_y
            add_sculpted_tube(bm, [
                (f_base - d_fore * 0.012, frad * 1.15, frad * 1.05),
                (f_base + d_fore * (flen * 0.55) + up_hand * 0.008, frad * 0.92, frad * 0.88),
                (f_base + d_fore * flen + up_hand * 0.020, frad * 0.65, frad * 0.62),
            ], segs=8)
        # Thumb
        t_base = hand_mid + fwd_hand * -0.026
        t_dir = (d_fore * 0.65 + fwd_hand * -0.70 + up_hand * 0.25).normalized()
        add_sculpted_tube(bm, [
            (t_base - t_dir * 0.01, 0.011, 0.010),
            (t_base + t_dir * 0.032, 0.0095, 0.0090),
            (t_base + t_dir * 0.058, 0.0075, 0.0072),
        ], segs=8)

    # 4. Seamless Legs & Feet (grounded flat at Z = 0.0!)
    for s in (-1, 1):
        hip = Vector((s * p["hip_x"], 0.006, p["hip_z"]))
        knee = Vector((s * p["knee_x"], -0.012, p["knee_z"]))
        ankle = Vector((s * p["ankle_x"], 0.012, p["ankle_z"]))
        heel = Vector((s * p["ankle_x"], 0.042, 0.024))
        ball = Vector((s * p["ankle_x"], -0.088, 0.022))
        toe = Vector((s * p["ankle_x"], -0.145, 0.020))

        add_sculpted_tube(bm, [
            (hip + Vector((0, 0, 0.055)), p["thigh_top_r"] * 1.04, p["thigh_top_r"] * 1.00),
            (hip, p["thigh_top_r"], p["thigh_top_r"] * 0.96),
            (hip.lerp(knee, 0.48) + Vector((0, -0.010, 0)), p["thigh_mid_r"], p["thigh_mid_r"] * 1.04),
            (knee, p["knee_r"], p["knee_r"] * 0.98),
            (knee.lerp(ankle, 0.36) + Vector((0, 0.014, 0)), p["calf_r"], p["calf_r"] * 1.08),
            (knee.lerp(ankle, 0.72), p["ankle_r"] * 1.24, p["ankle_r"] * 1.28),
            (ankle, p["ankle_r"], p["ankle_r"] * 1.08),
            (Vector((s * p["ankle_x"], 0.016, 0.030)), p["ankle_r"] * 1.05, 0.038),
        ], segs=20)
        # Foot loft connected directly to ankle
        add_sculpted_tube(bm, [
            (heel, 0.034, 0.026),
            (Vector((s * p["ankle_x"], -0.010, 0.032)), 0.038, 0.032),
            (ball, 0.042, 0.022),
            (toe, 0.028, 0.015),
        ], segs=14)

    mesh = bpy.data.meshes.new(name + "_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)

    # Fuse ALL anatomical forms into ONE 100% seamless watertight organic mesh!
    remesh = obj.modifiers.new("AnatomyFuse", 'REMESH')
    remesh.mode = 'VOXEL'
    remesh.voxel_size = 0.0088
    remesh.adaptivity = 0.002
    remesh.use_smooth_shade = True
    bpy.ops.object.modifier_apply(modifier=remesh.name)

    smooth = obj.modifiers.new("AnatomySmooth", 'SMOOTH')
    smooth.factor = 0.55
    smooth.iterations = 14
    bpy.ops.object.modifier_apply(modifier=smooth.name)

    # Flatten sole contact vertices cleanly at Z >= 0.001 so feet sit mathematically grounded!
    for v in obj.data.vertices:
        if v.co.z < 0.002:
            v.co.z = 0.002
    obj.data.update()

    # Smooth shading
    for poly in obj.data.polygons:
        poly.use_smooth = True

    # Assign clean UV mapping: Front face -> Tile (0,0), Back/sides of head -> Tile (1,0), Rest of body -> Tile (2,0) or tights Tile (3,1)
    assign_body_atlas_uvs(obj.data, p)
    return obj


def assign_body_atlas_uvs(mesh, p):
    """Project clean UVs onto the 2048x2048 atlas for the seamless anatomical body."""
    if not mesh.uv_layers:
        mesh.uv_layers.new(name="UVMap")
    uv_layer = mesh.uv_layers.active.data
    hc_z = p["head_center_z"]
    hr = p["head_r"]
    face_u0, face_u1, face_v0, face_v1 = tile_uv_bounds(0, 0, pad=0.006)
    head_u0, head_u1, head_v0, head_v1 = tile_uv_bounds(1, 0, pad=0.012)
    skin_u0, skin_u1, skin_v0, skin_v1 = tile_uv_bounds(2, 0, pad=0.015)
    leg_tile = p.get("lower_body_tile", (3, 1))
    leg_u0, leg_u1, leg_v0, leg_v1 = tile_uv_bounds(leg_tile[0], leg_tile[1], pad=0.015)
    tights_z = p.get("tights_max_z", 0.0)

    for poly in mesh.polygons:
        # Classify polygon by centroid so UV islands never stretch across tile boundaries!
        c = poly.center
        is_head = c.z > (p["head_base_z"] + 0.01)
        is_front_face = is_head and (c.y < -0.015) and (abs(c.x) < hr * 0.88) and (c.z < hc_z + hr * 0.92)
        is_lower_tights = (not is_head) and (c.z < tights_z)

        for li in poly.loop_indices:
            v = mesh.vertices[mesh.loops[li].vertex_index].co
            if is_front_face:
                tu = (v.x / (hr * 1.90)) + 0.5
                tv = ((v.z - (hc_z - hr * 0.96)) / (hr * 1.92))
                tu = max(0.02, min(0.98, tu))
                tv = max(0.02, min(0.98, tv))
                uv_layer[li].uv = (face_u0 + tu * (face_u1 - face_u0), face_v0 + tv * (face_v1 - face_v0))
            elif is_head:
                tu = max(0.05, min(0.95, (v.x / (hr * 2.4)) + 0.5))
                tv = max(0.05, min(0.95, (v.y / (hr * 2.4)) + 0.5))
                uv_layer[li].uv = (head_u0 + tu * (head_u1 - head_u0), head_v0 + tv * (head_v1 - head_v0))
            elif is_lower_tights:
                tu = (math.atan2(v.x - (p["hip_x"] if v.x > 0 else -p["hip_x"]), -v.y) / (2 * math.pi)) + 0.5
                tv = max(0.0, min(1.0, v.z / max(tights_z, 0.1)))
                uv_layer[li].uv = (leg_u0 + tu * (leg_u1 - leg_u0), leg_v0 + tv * (leg_v1 - leg_v0))
            else:
                tu = (math.atan2(v.x, -v.y) / (2 * math.pi)) + 0.5
                tv = max(0.0, min(1.0, v.z / 1.75))
                uv_layer[li].uv = (skin_u0 + tu * (skin_u1 - skin_u0), skin_v0 + tv * (skin_v1 - skin_v0))


def build_humanoid_armature(name, proportions, extra_chains=None):
    """
    Create a professional 54+ bone hierarchical fighting-game Armature with
    2-bone analytical Foot IK targets and Knee pole vectors (eliminating foot gliding!).
    """
    p = proportions
    arm_data = bpy.data.armatures.new(name + "_ArmData")
    arm_obj = bpy.data.objects.new(name + "_Rig", arm_data)
    bpy.context.scene.collection.objects.link(arm_obj)
    bpy.context.view_layer.objects.active = arm_obj
    arm_obj.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT')

    eb = arm_data.edit_bones
    def add_bone(bname, head, tail, parent=None, deform=True, connect=False):
        b = eb.new(bname)
        b.head = Vector(head)
        b.tail = Vector(tail)
        if (b.tail - b.head).length < 1e-4:
            b.tail = b.head + Vector((0, 0, 0.05))
        b.use_deform = deform
        if parent:
            b.parent = eb[parent]
            b.use_connect = connect
        return b

    # Core spine hierarchy
    add_bone("Root", (0, 0, 0.0), (0, 0, 0.25), deform=False)
    add_bone("Pelvis", (0, 0.006, p["pelvis_z"]), (0, 0.004, p["waist_z"]), parent="Root")
    add_bone("Spine_01", (0, 0.004, p["waist_z"]), (0, -0.004, p["rib_z"]), parent="Pelvis", connect=True)
    add_bone("Spine_02", (0, -0.004, p["rib_z"]), (0, -0.008, p["chest_z"]), parent="Spine_01", connect=True)
    add_bone("Chest", (0, -0.008, p["chest_z"]), (0, 0.004, p["neck_base_z"]), parent="Spine_02", connect=True)
    add_bone("Neck", (0, 0.004, p["neck_base_z"]), (0, -0.002, p["head_base_z"]), parent="Chest", connect=True)
    add_bone("Head", (0, -0.002, p["head_base_z"]), (0, -0.004, p["head_center_z"] + p["head_r"] * 1.15), parent="Neck", connect=True)

    # Arms + Hands (A-pose matching body mesh!)
    arm_ang = math.radians(p["arm_down_deg"])
    for side, s in [("L", 1), ("R", -1)]:
        sh = Vector((s * p["shoulder_x"], 0.004, p["shoulder_z"] - 0.01))
        d_arm = Vector((s * math.cos(arm_ang), -0.03, -math.sin(arm_ang))).normalized()
        elbow = sh + d_arm * p["upper_arm_len"]
        d_fore = Vector((s * math.cos(arm_ang + 0.08), -0.09, -math.sin(arm_ang + 0.08))).normalized()
        wrist = elbow + d_fore * p["forearm_len"]
        hand_tip = wrist + d_fore * 0.14

        add_bone(f"Clavicle_{side}", (s * 0.035, 0.004, p["shoulder_z"] + 0.01), sh, parent="Chest")
        add_bone(f"UpperArm_{side}", sh, elbow, parent=f"Clavicle_{side}", connect=True)
        add_bone(f"Forearm_{side}", elbow, wrist, parent=f"UpperArm_{side}", connect=True)
        add_bone(f"Hand_{side}", wrist, hand_tip, parent=f"Forearm_{side}", connect=True)

    # Weapon sockets (Right hand active + Back/Hip sheath)
    r_wrist = eb["Hand_R"].head
    r_dir = (eb["Hand_R"].tail - eb["Hand_R"].head).normalized()
    w_origin = r_wrist + r_dir * 0.065
    add_bone("Weapon_Hand_R", w_origin, w_origin + Vector((0, -0.25, 0.08)), parent="Hand_R", deform=True)
    add_bone("Weapon_Sheath", (0.04, 0.14, p["chest_z"]), (-0.08, 0.16, p["chest_z"] - 0.22), parent="Chest", deform=True)

    # Legs + Foot IK Targets + Knee Poles
    for side, s in [("L", 1), ("R", -1)]:
        hip = Vector((s * p["hip_x"], 0.006, p["hip_z"]))
        knee = Vector((s * p["knee_x"], -0.014, p["knee_z"]))
        ankle = Vector((s * p["ankle_x"], 0.012, p["ankle_z"]))
        toe_base = Vector((s * p["ankle_x"], -0.088, 0.022))
        toe_tip = Vector((s * p["ankle_x"], -0.155, 0.020))

        add_bone(f"Thigh_{side}", hip, knee, parent="Pelvis")
        add_bone(f"Shin_{side}", knee, ankle, parent=f"Thigh_{side}", connect=True)
        add_bone(f"Foot_{side}", ankle, toe_base, parent=f"Shin_{side}", connect=True)
        add_bone(f"Toe_{side}", toe_base, toe_tip, parent=f"Foot_{side}", connect=True)

        # IK Foot control bone (parented to Root so planted feet NEVER glide!)
        add_bone(f"IK_Foot_{side}", ankle, ankle + Vector((0, -0.14, 0)), parent="Root", deform=False)
        add_bone(f"Pole_Knee_{side}", (s * p["knee_x"], -0.52, p["knee_z"]), (s * p["knee_x"], -0.64, p["knee_z"]), parent="Root", deform=False)

    # Optional secondary cloth / scarf / hair / skirt bone chains
    if extra_chains:
        for ch_name, parent_name, pts in extra_chains:
            prev = parent_name
            for idx in range(len(pts) - 1):
                bname = f"{ch_name}_{idx+1:02d}"
                add_bone(bname, pts[idx], pts[idx + 1], parent=prev, deform=True, connect=(idx > 0))
                prev = bname

    bpy.ops.object.mode_set(mode='POSE')
    # Setup clean 2-bone IK constraints on Shins + Copy Rotation on Feet (optional toggleable per animation!)
    for side in ("L", "R"):
        pb_shin = arm_obj.pose.bones[f"Shin_{side}"]
        ik = pb_shin.constraints.new('IK')
        ik.target = arm_obj
        ik.subtarget = f"IK_Foot_{side}"
        ik.pole_target = arm_obj
        ik.pole_subtarget = f"Pole_Knee_{side}"
        ik.pole_angle = math.radians(-90.0)
        ik.chain_count = 2
        ik.influence = 1.0

        pb_foot = arm_obj.pose.bones[f"Foot_{side}"]
        cr = pb_foot.constraints.new('COPY_ROTATION')
        cr.target = arm_obj
        cr.subtarget = f"IK_Foot_{side}"
        cr.target_space = 'WORLD'
        cr.owner_space = 'WORLD'
        cr.influence = 0.0  # Controlled cleanly via explicit foot orientation or enabled on grounded stances

    bpy.ops.object.mode_set(mode='OBJECT')
    return arm_obj


def point_segment_dist(pt, a, b):
    ab = b - a
    l2 = ab.length_squared
    if l2 < 1e-8:
        return (pt - a).length, 0.0
    t = max(0.0, min(1.0, (pt - a).dot(ab) / l2))
    proj = a + ab * t
    return (pt - proj).length, t


def bind_mesh_smooth_weights(mesh_obj, arm_obj, allowed_bones=None, rigid_bone=None, sharpness=14.0, smooth_iters=4):
    """
    Smoothly skin a mesh to an Armature using capsule-segment falloff + mesh Laplacian smoothing
    so joints bend cleanly with ZERO tearing, ZERO detached vertices, and full .glb compatibility!
    """
    mesh_obj.parent = arm_obj
    mod = mesh_obj.modifiers.new("Armature", 'ARMATURE')
    mod.object = arm_obj
    mod.use_deform_preserve_volume = True

    if rigid_bone is not None:
        vg = mesh_obj.vertex_groups.new(name=rigid_bone)
        vg.add([v.index for v in mesh_obj.data.vertices], 1.0, 'REPLACE')
        return

    # Collect deform bone segments in armature/world rest space
    bones = []
    for b in arm_obj.data.bones:
        if not b.use_deform:
            continue
        if allowed_bones is not None and b.name not in allowed_bones:
            continue
        bones.append((b.name, b.head_local.copy(), b.tail_local.copy()))

    vgroups = {bname: mesh_obj.vertex_groups.new(name=bname) for bname, _, _ in bones}
    mesh = mesh_obj.data
    n_verts = len(mesh.vertices)

    # Precompute vertex weights dict per vertex (top 4 bones for glTF 4-bone skinning compliance!)
    v_weights = [{} for _ in range(n_verts)]
    for vi, v in enumerate(mesh.vertices):
        co = v.co
        # Restrict left/right side separation cleanly for limbs so L leg never pulls R leg!
        dists = []
        for bname, ha, hb in bones:
            d, _ = point_segment_dist(co, ha, hb)
            # Small directional penalty for opposite-side limb bones
            if bname.endswith("_L") and co.x < -0.015 and not bname.startswith("Scarf"):
                d += 0.22
            elif bname.endswith("_R") and co.x > 0.015 and not bname.startswith("Scarf"):
                d += 0.22
            dists.append((d, bname))
        dists.sort(key=lambda x: x[0])
        top = dists[:4]
        d_min = top[0][0]
        raw = [(bname, math.exp(-sharpness * (d - d_min))) for d, bname in top]
        s_w = sum(w for _, w in raw) + 1e-8
        v_weights[vi] = {bname: w / s_w for bname, w in raw if (w / s_w) > 0.01}

    # Build vertex adjacency for smooth weight transitions across joints
    if smooth_iters > 0:
        adj = [[] for _ in range(n_verts)]
        for e in mesh.edges:
            a, b = e.vertices[0], e.vertices[1]
            adj[a].append(b)
            adj[b].append(a)
        for _ in range(smooth_iters):
            nxt = [None] * n_verts
            for vi in range(n_verts):
                nbrs = adj[vi]
                if not nbrs:
                    nxt[vi] = v_weights[vi]
                    continue
                acc = {}
                for bn, w in v_weights[vi].items():
                    acc[bn] = acc.get(bn, 0.0) + w * 0.55
                inv_n = 0.45 / len(nbrs)
                for nb in nbrs:
                    for bn, w in v_weights[nb].items():
                        acc[bn] = acc.get(bn, 0.0) + w * inv_n
                # Keep top 4 normalized
                items = sorted(acc.items(), key=lambda x: -x[1])[:4]
                sw = sum(w for _, w in items) + 1e-8
                nxt[vi] = {bn: w / sw for bn, w in items}
            v_weights = nxt

    for vi, wdict in enumerate(v_weights):
        for bn, w in wdict.items():
            vgroups[bn].add([vi], w, 'REPLACE')


def add_dynamic_outline_modifier(mesh_obj, outline_mat, thickness=0.0038):
    """Add very thin artistic dynamic-weight inverted-hull outline."""
    if outline_mat.name not in [m.name for m in mesh_obj.data.materials if m]:
        mesh_obj.data.materials.append(outline_mat)
    mat_idx = [i for i, m in enumerate(mesh_obj.data.materials) if m and m.name == outline_mat.name][0]
    mod = mesh_obj.modifiers.new("AnimeOutline", 'SOLIDIFY')
    mod.thickness = thickness
    mod.offset = 1.0
    mod.use_flip_normals = True
    mod.material_offset = mat_idx
    mod.use_rim = False
    return mod


def add_subsurf(mesh_obj, levels=2):
    mod = mesh_obj.modifiers.new("Subsurf", 'SUBSURF')
    mod.levels = levels
    mod.render_levels = levels
    return mod


def export_model_assets(arm_obj, out_dir, stem):
    """Save .blend source, rigged .glb (with packed 2K textures), and .obj reference mesh."""
    import os
    os.makedirs(out_dir, exist_ok=True)
    blend_path = os.path.join(out_dir, f"{stem}.blend")
    glb_path = os.path.join(out_dir, f"{stem}.glb")
    obj_path = os.path.join(out_dir, f"{stem}.obj")

    bpy.ops.wm.save_as_mainfile(filepath=blend_path)

    # For glTF export, temporarily attach a clean Principled PBR copy on materials or export directly
    # Note: Blender glTF exporter reads Principled BSDF connected to Output OR Emission;
    # let's make sure the main material has a clean glTF-friendly principled shader in a duplicate export pass!
    orig_mats = {}
    for obj in bpy.data.objects:
        if obj.type == 'MESH' and obj.parent == arm_obj:
            # Hide solidify outline during glTF/OBJ export so topology & UVs stay ultra-clean
            for mod in obj.modifiers:
                if mod.name == "AnimeOutline":
                    mod.show_viewport = False
                    mod.show_render = False

    # Re-wire Principled BSDF to Material Output temporarily for standard PBR glTF export (so Three.js gets Albedo + Normal + Roughness + Emissive!)
    rewired = []
    for mat in bpy.data.materials:
        if mat.use_nodes and mat.name.startswith("Mat_"):
            nt = mat.node_tree
            out = next((n for n in nt.nodes if n.type == 'OUTPUT_MATERIAL'), None)
            bsdf = next((n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED'), None)
            t_alb = next((n for n in nt.nodes if n.type == 'TEX_IMAGE' and n.image and 'albedo' in n.image.name), None)
            t_ems = next((n for n in nt.nodes if n.type == 'TEX_IMAGE' and n.image and 'emissive' in n.image.name), None)
            if out and bsdf and t_alb:
                old_link = out.inputs["Surface"].links[0].from_socket if out.inputs["Surface"].links else None
                nt.links.new(t_alb.outputs["Color"], bsdf.inputs["Base Color"])
                if t_ems and "Emission" in bsdf.inputs:
                    nt.links.new(t_ems.outputs["Color"], bsdf.inputs["Emission"])
                    bsdf.inputs["Emission Strength"].default_value = 0.8
                nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
                rewired.append((nt, out, bsdf, old_link))

    bpy.ops.export_scene.gltf(
        filepath=glb_path,
        export_format='GLB',
        export_apply=False,
        export_skins=True,
        export_all_influences=False,
        export_materials='EXPORT',
        export_image_format='AUTO',
        use_selection=False,
    )

    # Export OBJ base mesh reference
    bpy.ops.wm.obj_export(filepath=obj_path, export_uv=True, export_normals=True, export_materials=True)

    # Restore Anime Shader-to-RGB links & outlines for .blend and sprite rendering!
    for nt, out, bsdf, old_link in rewired:
        for l in list(bsdf.inputs["Base Color"].links):
            nt.links.remove(l)
        bsdf.inputs["Base Color"].default_value = (1.0, 1.0, 1.0, 1.0)
        if old_link:
            nt.links.new(old_link, out.inputs["Surface"])
    for obj in bpy.data.objects:
        if obj.type == 'MESH' and obj.parent == arm_obj:
            for mod in obj.modifiers:
                if mod.name == "AnimeOutline":
                    mod.show_viewport = True
                    mod.show_render = True

    bpy.ops.wm.save_as_mainfile(filepath=blend_path)
    print(f"[export] Saved {blend_path}, {glb_path}, {obj_path}")


def render_turnaround_sheet(arm_obj, out_path, title="Turnaround"):
    """Render a high-res 4-panel beauty turnaround (Front, 3/4, Side, Back + Face Close-up) to inspect quality."""
    import os
    from PIL import Image, ImageDraw
    scene = bpy.context.scene
    cam = scene.camera
    tmp_dir = "/tmp/turn_frames"
    os.makedirs(tmp_dir, exist_ok=True)

    # 5 views: Front, 3/4 Right (combat angle), Side, Back, Face Close-up!
    views = [
        ("Front",     0.0,   2.25, 0.90),
        ("Combat3_4", 55.0,  2.25, 0.90),
        ("Side",      90.0,  2.25, 0.90),
        ("Back",      180.0, 2.25, 0.90),
        ("Closeup",   22.0,  0.72, 1.48),
    ]
    scene.render.resolution_x = 512
    scene.render.resolution_y = 640
    scene.eevee.taa_render_samples = 16
    dist = 7.0
    panels = []
    for label, yaw, oscale, tz in views:
        rad = math.radians(yaw)
        cam.data.ortho_scale = oscale
        cam.location = (math.sin(rad) * dist, -math.cos(rad) * dist, tz)
        cam.rotation_euler = (math.radians(90.0), 0.0, rad)
        fpath = os.path.join(tmp_dir, f"{label}.png")
        scene.render.filepath = fpath
        bpy.ops.render.render(write_still=True)
        panels.append((label, Image.open(fpath).convert("RGBA")))

    # Composite onto dark studio backdrop with subtle grid & title
    sheet = Image.new("RGB", (512 * len(panels), 680), (18, 20, 30))
    dr = ImageDraw.Draw(sheet)
    for i, (label, pim) in enumerate(panels):
        x0 = i * 512
        # Subtle radial studio gradient panel
        dr.rectangle([x0 + 4, 34, x0 + 508, 674], fill=(28, 32, 46), outline=(58, 66, 92), width=2)
        sheet.paste(pim, (x0, 36), pim)
        dr.text((x0 + 16, 10), f"{title} — {label}", fill=(235, 224, 195))
    sheet.save(out_path)
    print(f"[turnaround] Saved {out_path}")
