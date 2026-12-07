#!/usr/bin/env python3
"""
KeY pipeline v2 - builds a character (char1 Hanzo / char2 Charlotte) as a seamless SDF body + fitted armour,
skins it to a 60-bone rig with the body-group-SDF weight transfer, paints vertex albedo, makes face decals,
sets up the anime toon materials and exports .blend/.glb/.obj.

Run (bpy pip module):  PYTHONPATH=/tmp/pylibs python3 build_models_v2.py <repo_root> char1|char2
"""
import os
import sys
import math
import time
import numpy as np
import bpy
from mathutils import Vector, Matrix

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sdf_lib import Grid, mesh_from_sdf, softmax_weights, capsule, box, smin, smax, union, rot_from_axis, taubin
import chardefs as CD
from face_decals import draw_face_decal
from toon_materials import make_toon_material, make_outline_material, make_decal_material

H_GRID = 0.0072


def log(*a):
    print("[build]", *a, flush=True)


def bone_frame(head, tail):
    y = np.asarray(tail, np.float64) - np.asarray(head, np.float64)
    y = y / np.linalg.norm(y)
    x = np.array([1.0, 0.0, 0.0])
    x = x - y * (x @ y)
    if np.linalg.norm(x) < 1e-3:
        x = np.array([0.0, -1.0, 0.0])
    x /= np.linalg.norm(x)
    z = np.cross(x, y)
    return np.stack([x, y, z], 1)


# ------------------------------------------------------------------------------------------------
def build_armature(spec, chains):
    arm_data = bpy.data.armatures.new(spec["name"] + "_Rig")
    arm = bpy.data.objects.new(spec["name"] + "_Rig", arm_data)
    bpy.context.scene.collection.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    arm.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm_data.edit_bones
    allb = dict(spec["bones"])
    # weapon + sheath bones
    J = spec["J"]
    for s, tag in ((1, "L"), (-1, "R")):
        pass
    W_R, HT_R = CD.mir(J["W"]), CD.mir(J["HT"])
    hd = (HT_R - W_R) / np.linalg.norm(HT_R - W_R)
    Mh = bone_frame(W_R, HT_R)
    wdir = 0.30 * Mh[:, 1] - 0.95 * Mh[:, 2]
    wdir = wdir / np.linalg.norm(wdir)
    g = W_R + hd * 0.05
    spec["weapon"].update(dict(grip=g.astype(np.float32), dir=wdir.astype(np.float32), hand_dir=hd))
    allb["Weapon_R"] = (g.astype(np.float32), (g + wdir * 0.3).astype(np.float32), "Hand_R")
    # chain bones
    chain_bones = {}
    for cname, c in chains.items():
        pts = c["pts"]
        prev = c["parent"]
        names = []
        for i in range(len(pts) - 1):
            bn = f"{cname}_{i + 1:02d}"
            allb[bn] = (pts[i], pts[i + 1], prev)
            prev = bn
            names.append(bn)
        chain_bones[cname] = names
    order = list(allb.keys())
    for bn in order:
        h, t, p = allb[bn]
        b = eb.new(bn)
        b.head = Vector(h.tolist() if hasattr(h, "tolist") else h)
        b.tail = Vector(t.tolist() if hasattr(t, "tolist") else t)
        F = bone_frame(h, t)
        M = Matrix.Identity(4)
        for r in range(3):
            for c_ in range(3):
                M[r][c_] = float(F[r, c_])
        M.translation = b.head
        b.matrix = M
        b.use_connect = False
        b.use_deform = bn != "Root"
    for bn in order:
        p = allb[bn][2]
        if p:
            eb[bn].parent = eb[p]
    bpy.ops.object.mode_set(mode="OBJECT")
    arm_data.display_type = "STICK"
    return arm, allb, chain_bones


# ------------------------------------------------------------------------------------------------
def point_seg_t(P, a, b):
    ab = b - a
    t = np.clip(((P - a) @ ab) / (float(ab @ ab) + 1e-9), 0, 1)
    return t, np.linalg.norm(P - (a + t[:, None] * ab), axis=1)


def chain_weights(pts_world, chain_pts, names):
    """Hat-function weights along a chain polyline."""
    n = len(chain_pts) - 1
    best_d = np.full(len(pts_world), 1e9)
    s = np.zeros(len(pts_world))
    for i in range(n):
        t, d = point_seg_t(pts_world, np.asarray(chain_pts[i]), np.asarray(chain_pts[i + 1]))
        m = d < best_d
        best_d[m] = d[m]
        s[m] = i + t[m]
    W = np.zeros((len(pts_world), n), np.float32)
    for j in range(n):
        W[:, j] = np.clip(1.0 - np.abs(s - (j + 0.5)) / 1.0, 0, 1)
    W[s < 0.5, 0] = 1.0
    W[s > n - 0.5, n - 1] = 1.0
    W /= W.sum(1, keepdims=True) + 1e-9
    return W


def body_weights(spec, pts, sigma=0.012, topk=3):
    """Weights on body bones from SDF distances to each bone's primitive group."""
    names = list(spec["groups"].keys())
    dists = []
    for n in names:
        fl = spec["groups"][n]
        dd = np.min(np.stack([f(pts) for f in fl], 0), 0)
        dists.append(dd)
    D = np.stack(dists, 0)
    W = softmax_weights(D, sigma)
    # keep top-k
    idx = np.argsort(-W, 0)[topk:]
    for k in range(idx.shape[0]):
        W[idx[k], np.arange(W.shape[1])] = 0
    W /= W.sum(0, keepdims=True)
    return names, W, D


def zone_colours(spec, names, D, sigma=0.004):
    pal = spec["palette"]
    zones = sorted(set(spec["zones"].values()))
    Zd = np.stack([np.min(np.stack([D[i] for i, n in enumerate(names) if spec["zones"][n] == z], 0), 0) for z in zones], 0)
    Wz = softmax_weights(Zd, sigma)
    col = np.zeros((D.shape[1], 3), np.float32)
    for i, z in enumerate(zones):
        col += Wz[i][:, None] * np.array(pal[z], np.float32)[None]
    return col


def make_object(name, verts, faces, cols, mats, arm, vweights, bone_names, smooth=True, outline=None, outline_thick=0.0042, mat_idx=None):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts.tolist(), [], faces.tolist())
    mesh.update()
    try:
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    except Exception:
        pass
    if cols is not None:
        attr = mesh.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
        c4 = np.concatenate([cols[:, :3], cols[:, 3:4] if cols.shape[1] > 3 else np.zeros((len(cols), 1), np.float32)], 1)
        attr.data.foreach_set("color", c4.astype(np.float32).ravel())
    for m in mats:
        mesh.materials.append(m)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.parent = arm
    # vertex groups
    if vweights is not None:
        for bi, bn in enumerate(bone_names):
            col = vweights[bi]
            nz = np.nonzero(col > 0.004)[0]
            if len(nz) == 0:
                continue
            vg = obj.vertex_groups.new(name=bn)
            for v in nz:
                vg.add([int(v)], float(col[v]), "REPLACE")
    mod = obj.modifiers.new("Armature", "ARMATURE")
    mod.object = arm
    if outline is not None:
        sol = obj.modifiers.new("Outline", "SOLIDIFY")
        sol.thickness = outline_thick
        sol.offset = 1.0
        sol.use_flip_normals = True
        sol.use_rim = False
        sol.material_offset = 1
    return obj


def rigid_weights(n, names, bone):
    W = np.zeros((len(names), n), np.float32)
    W[names.index(bone)] = 1.0
    return W


def vertex_normals(verts, faces):
    tri = verts[faces]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    vn = np.zeros_like(verts)
    for k in range(3):
        np.add.at(vn, faces[:, k], fn)
    return vn / (np.linalg.norm(vn, axis=1, keepdims=True) + 1e-9)


# ------------------------------------------------------------------------------------------------
def part_colours(spec, part, v, vn):
    pal = spec["palette"]
    base = np.array(pal[part["zone"]], np.float32)
    col = np.tile(base, (len(v), 1))
    spec_mask = np.full(len(v), 0.6 if part["mat"] == "armor" else 0.25, np.float32)
    trim = part.get("trim")
    kind = spec["kind"]
    if trim == "gold_edges":                       # Hanzo cuirass: gold at upper/lower rim, centre seam
        t = np.clip((np.abs(v[:, 2] - 1.24) - 0.115) / 0.02, 0, 1)
        col = col * (1 - t[:, None]) + np.array(pal["gold"]) * t[:, None]
        seam = np.clip(1 - np.abs(v[:, 0]) / 0.012, 0, 1) * (v[:, 1] < 0)
        col = col * (1 - seam[:, None]) + np.array(pal["gold"]) * seam[:, None]
    elif trim == "pauldron":
        side = np.sign(v[:, 0])
        t = np.clip((v[:, 2] - (1.35 - 0.02)) / -0.03, 0, 1)
        t = np.clip(1.0 - (v[:, 2] - 1.285) / 0.04, 0, 1)
        col = col * (1 - t[:, None]) + np.array(pal["gold"]) * t[:, None]
    elif trim == "steel_edges":
        top = np.clip((vn[:, 2] - 0.2) / 0.5, 0, 1)
        col = col * (1 - 0.35 * top[:, None]) + np.array(pal["steelhi"]) * 0.35 * top[:, None]
        if part["name"].endswith("Breastplate"):
            gl = np.clip(1 - np.abs(v[:, 0]) / 0.010, 0, 1) * (v[:, 1] < 0)
            col = col * (1 - gl[:, None]) + np.array(pal["gold"]) * gl[:, None]
        if "Pauldron" in part["name"]:
            t = np.clip(1.0 - (v[:, 2] - 1.245) / 0.03, 0, 1)
            col = col * (1 - t[:, None]) + np.array(pal["gold"]) * t[:, None]
    elif trim == "toecap":
        t = np.clip((-v[:, 1] - 0.15) / 0.03, 0, 1)
        col = col * (1 - t[:, None]) + np.array(pal["orange"]) * t[:, None]
    elif trim == "front_only":
        spec_mask[:] = 1.0
    elif trim == "boot":
        top = np.clip((v[:, 2] - 0.44) / 0.02, 0, 1)
        col = col * (1 - top[:, None]) + np.array(pal["steel"]) * top[:, None]
        spec_mask = 0.55 + 0.4 * top
    elif trim == "scabbard":
        col = np.array(pal["black"], np.float32)[None].repeat(len(v), 0)
        s = (v[:, 2] - 1.18) / 0.32
        ring = (np.abs(((s * 9) % 1.0) - 0.5) < 0.08).astype(np.float32)
        col = col * (1 - ring[:, None]) + np.array(pal["gold"]) * ring[:, None]
        spec_mask[:] = 0.7
    if part["zone"] == "gold" or part["zone"] == "steel":
        spec_mask = np.maximum(spec_mask, 0.85)
    return col, spec_mask


def main():
    root = sys.argv[1]
    which = sys.argv[2]
    t0 = time.time()
    spec = CD.hanzo_spec() if which == "char1" else CD.charlotte_spec()
    name = spec["name"]
    out_dir = os.path.join(root, "dev_assets", "models", name)
    os.makedirs(os.path.join(out_dir, "textures"), exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    chains = spec["chains"]
    arm, allb, chain_bones = build_armature(spec, chains)
    bone_names = list(allb.keys())
    log("armature bones:", len(bone_names))

    pal = spec["palette"]
    mat_body = make_toon_material(name + "_Mat_Body", use_vcol=True, spec_strength=0.20, shadow=(0.30, 0.30, 0.55))
    mat_armor = make_toon_material(name + "_Mat_Armor", use_vcol=True, spec_strength=1.0, shadow=(0.34, 0.30, 0.50), metal=True)
    mat_cloth = make_toon_material(name + "_Mat_Cloth", use_vcol=True, spec_strength=0.35, shadow=(0.30, 0.22, 0.50), weave=True)
    mat_hair = make_toon_material(name + "_Mat_Hair", use_vcol=True, spec_strength=0.9, shadow=(0.42, 0.30, 0.46), hair=True)
    mat_out = make_outline_material(name + "_Mat_Outline", color=(0.035, 0.02, 0.05))
    matmap = {"body": mat_body, "armor": mat_armor, "cloth": mat_cloth, "hair": mat_hair}

    # ---------------- body ----------------
    grid = Grid((-0.55, -0.34, -0.01), (0.55, 0.34, 1.78 if spec["kind"] == "charlotte" else 1.80), H_GRID)
    log("grid", grid.shape)
    sdfs = []
    for bn, fl in spec["groups"].items():
        for f in fl:
            sdfs.append(f(grid.P))
    vol = union(sdfs, 0.018)
    del sdfs
    verts, faces = mesh_from_sdf(vol, grid, smooth_iters=4)
    del vol
    log("body verts/faces", len(verts), len(faces), f"{time.time() - t0:.1f}s")
    names, W, D = body_weights(spec, verts, sigma=0.013)
    cols = zone_colours(spec, names, D)
    vn = vertex_normals(verts, faces)
    # eye-slit / skin strip for Hanzo handled by decal; specular mask low on body
    sm = np.full(len(verts), 0.30, np.float32)
    # simple painterly suit variation: darker inner thighs/underarm handled by shader ambient occlusion; add subtle gradient
    cols4 = np.concatenate([cols, sm[:, None]], 1)
    # remap weights to full bone order
    Wfull = np.zeros((len(bone_names), len(verts)), np.float32)
    for i, n in enumerate(names):
        Wfull[bone_names.index(n)] = W[i]
    body_obj = make_object(name + "_Body", verts, faces, cols4, [mat_body, mat_out], arm, Wfull, bone_names)

    # ---------------- face decal ----------------
    head_d = D[names.index("Head")]
    if spec["kind"] == "charlotte":
        box_x, box_z = (-0.080, 0.080), (1.405, 1.600)
        sel = (np.abs(verts[:, 0]) < 0.0795) & (verts[:, 2] > 1.406) & (verts[:, 2] < 1.599) & (vn[:, 1] < -0.30) & (head_d < 0.006) & (verts[:, 1] < -0.02)
    else:
        box_x, box_z = (-0.080, 0.080), (1.585, 1.680)
        sel = (np.abs(verts[:, 0]) < 0.0795) & (verts[:, 2] > 1.586) & (verts[:, 2] < 1.679) & (vn[:, 1] < -0.30) & (head_d < 0.006) & (verts[:, 1] < -0.02)
    fm = sel[faces].all(1)
    fsub = faces[fm]
    used = np.unique(fsub)
    remap = -np.ones(len(verts), int)
    remap[used] = np.arange(len(used))
    dv = verts[used] + vn[used] * 0.0016
    df = remap[fsub]
    uv = np.stack([(dv[:, 0] - box_x[0]) / (box_x[1] - box_x[0]), (dv[:, 2] - box_z[0]) / (box_z[1] - box_z[0])], 1)
    tex_path = os.path.join(out_dir, "textures", "face_decal.png")
    draw_face_decal(spec["kind"], tex_path, box_x, box_z)
    mat_decal = make_decal_material(name + "_Mat_FaceDecal", tex_path)
    mesh = bpy.data.meshes.new(name + "_FaceDecal")
    mesh.from_pydata(dv.tolist(), [], df.tolist())
    mesh.update()
    mesh.materials.append(mat_decal)
    uvl = mesh.uv_layers.new(name="UVMap")
    loop_uv = np.array([uv[l.vertex_index] for l in mesh.loops], np.float32)
    uvl.data.foreach_set("uv", loop_uv.ravel())
    dobj = bpy.data.objects.new(name + "_FaceDecal", mesh)
    bpy.context.scene.collection.objects.link(dobj)
    dobj.parent = arm
    for bi, bn in enumerate(bone_names):
        col = Wfull[bi][used]
        for k in np.nonzero(col > 0.004)[0]:
            if bi == 0 and False:
                pass
        nz = np.nonzero(col > 0.004)[0]
        if len(nz):
            vg = dobj.vertex_groups.new(name=bn)
            for v in nz:
                vg.add([int(v)], float(col[v]), "REPLACE")
    m_ = dobj.modifiers.new("Armature", "ARMATURE")
    m_.object = arm
    log("decal verts", len(dv))

    # ---------------- armour / clothing parts ----------------
    for part in spec["parts"]:
        lo, hi = np.array(part["lo"], np.float32), np.array(part["hi"], np.float32)
        g = Grid(lo, hi, part["h"])
        vol = part["sdf"](g.P)
        if vol.min() > 0 or vol.max() < 0:
            log("EMPTY part", part["name"])
            continue
        try:
            v, f = mesh_from_sdf(vol, g, smooth_iters=3)
        except Exception as e:
            log("mesh fail", part["name"], e)
            continue
        vn_ = vertex_normals(v, f)
        col, spm = part_colours(spec, part, v, vn_)
        c4 = np.concatenate([col, spm[:, None]], 1)
        if part["wmode"] == "rigid":
            Wp = rigid_weights(len(v), bone_names, part["bone"])
        else:
            nm, Wb, _ = body_weights(spec, v, sigma=part["sigma"])
            Wp = np.zeros((len(bone_names), len(v)), np.float32)
            for i, n in enumerate(nm):
                Wp[bone_names.index(n)] = Wb[i]
        mat = matmap[part["mat"]]
        make_object(part["name"], v, f, c4, [mat, mat_out], arm, Wp, bone_names)
        log("part", part["name"], len(v))

    # ---------------- chain meshes (cloth ribbons / hair locks / tabard panels) ----------------
    for cname, c in chains.items():
        pts = [np.asarray(p, np.float32) for p in c["pts"]]
        n = len(pts) - 1
        lo = np.min(pts, 0) - 0.10
        hi = np.max(pts, 0) + 0.10
        g = Grid(lo, hi, 0.0035)
        parts = []
        for i in range(n):
            a, b = pts[i], pts[i + 1]
            u0, u1 = i / n, (i + 1) / n
            w0 = c["width"] * (1 + (c["taper"] - 1) * u0)
            w1 = c["width"] * (1 + (c["taper"] - 1) * u1)
            if c.get("tube"):
                parts.append(capsule(g.P, a, b, w0 * 0.55, w1 * 0.55 + 1e-4))
            else:
                ax = (b - a) / np.linalg.norm(b - a)
                R = rot_from_axis(ax, (0, 1, 0) if c.get("panel") else (1, 0, 0))
                mid = (a + b) / 2
                half_len = np.linalg.norm(b - a) / 2 + 0.004
                wm = (w0 + w1) / 4
                parts.append(box(g.P, mid, (wm, half_len, c["thick"] / 2), rnd=c["thick"] * 0.45, R=R))
        vol = union(parts, 0.006)
        v, f = mesh_from_sdf(vol, g, smooth_iters=2)
        Wc = chain_weights(v, pts, chain_bones[cname])
        Wfull = np.zeros((len(bone_names), len(v)), np.float32)
        for j, bn in enumerate(chain_bones[cname]):
            Wfull[bone_names.index(bn)] = Wc[:, j]
        col = np.tile(np.array(pal[c["colour"]], np.float32), (len(v), 1))
        spm = np.full(len(v), 0.35, np.float32)
        if cname.startswith("Tab"):
            top_z = pts[0][2]
            bot_z = pts[-1][2]
            hem = np.clip(1 - (v[:, 2] - bot_z) / 0.06, 0, 1) * 1.0
            inner = np.clip(1 - np.abs(v[:, 0] - c["side"] * 0.012) / 0.010, 0, 1)
            gold = np.clip(hem + inner * 0.95, 0, 1)
            col = col * (1 - gold[:, None]) + np.array(pal["gold"]) * gold[:, None]
            spm = 0.3 + 0.6 * gold
            dark = np.clip((v[:, 2] - 0.8) / 0.15, 0, 1) * 0.0
        elif cname.startswith("Scarf") or cname.startswith("Sash"):
            s_ = np.clip((pts[0][2] - v[:, 2]) / (pts[0][2] - pts[-1][2]), 0, 1)
            edge = np.clip(1 - np.abs(v[:, 0] - np.mean([p[0] for p in pts])) / 0.03, 0, 1)
            tipg = np.clip((s_ - 0.88) / 0.04, 0, 1) if cname.startswith("Sash") else 0 * s_
            col = col * (1 - 0.35 * s_[:, None]) + np.array(pal["gold"]) * tipg[:, None]
        mat = mat_hair if c.get("colour") == "hair" else mat_cloth
        make_object(f"{name}_{cname}", v, f, np.concatenate([col, spm[:, None]], 1), [mat, mat_out], arm, Wfull, bone_names)
        log("chain", cname, len(v))

    # ---------------- weapon ----------------
    build_weapon(spec, arm, bone_names, mat_armor, mat_out, pal)

    # ---------------- save / export ----------------
    for o in bpy.data.objects:
        o.select_set(False)
    blend_path = os.path.join(out_dir, name + ".blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend_path)
    log("saved", blend_path, f"{time.time() - t0:.1f}s")
    try:
        bpy.ops.export_scene.gltf(filepath=os.path.join(out_dir, name + ".glb"), export_format="GLB", export_apply=False)
        log("glb ok")
    except Exception as e:
        log("glb export skipped:", str(e)[:100])
    try:
        bpy.ops.wm.obj_export(filepath=os.path.join(out_dir, name + ".obj"), export_selected_objects=False, apply_modifiers=False)
        log("obj ok")
    except Exception as e:
        log("obj export skipped:", str(e)[:100])


def build_weapon(spec, arm, bone_names, mat_armor, mat_out, pal):
    wp = spec["weapon"]
    g, d = wp["grip"], wp["dir"]
    Mh = bone_frame(CD.mir(spec["J"]["W"]), CD.mir(spec["J"]["HT"]))
    flat = Mh[:, 2]                              # blade broad-face direction reference
    R = rot_from_axis(d, flat)
    lo = g - 0.25 + np.minimum(d * 1.2, 0) - 0.05
    hi = g + 0.25 + np.maximum(d * 1.2, 0) + 0.05
    grid = Grid(lo, hi, 0.0035)
    P = grid.P
    s = (P - g) @ d
    if spec["kind"] == "katana":
        handle = capsule(P, g - d * 0.115, g + d * 0.095, 0.0175, 0.0165)
        tsuba = capsule(P, g + d * 0.095, g + d * 0.104, 0.040, 0.040)
        blade = box(P, g + d * (0.104 + 0.36), (0.0034, 0.36, 0.0125), rnd=0.0022, R=R)
        # tapered spine
        blade = np.maximum(blade, -0.0)
        pommel = capsule(P, g - d * 0.125, g - d * 0.112, 0.020, 0.018)
        parts = {"handle": handle, "tsuba": tsuba, "blade": blade, "pommel": pommel}
        sdf = union([handle, tsuba, blade, pommel], 0.002)
    else:
        grip = capsule(P, g - d * 0.06, g + d * 0.085, 0.011, 0.011)
        pommel = ellipsoid_sdf(P, g - d * 0.075, 0.020)
        c_center = g + d * 0.105
        bowl = np.abs(np.sqrt(((P - c_center) ** 2).sum(-1)) - 0.052) - 0.0045
        bowl = smax(bowl, s - 0.108, 0.002)               # open toward the hand
        bowl = smax(bowl, -(s - 0.060), 0.002)
        guard = capsule(P, g + d * 0.108, g + d * 0.112, 0.060, 0.060) - 0.0
        guard = smax(guard, -np.abs(s - 0.110) + 0.003, 0.001)
        blade = capsule(P, g + d * 0.108, g + d * 1.060, 0.0050, 0.0020)
        bow = capsule(P, g + d * 0.02, g + d * 0.10, 0.0045, 0.0045)
        sdf = union([grip, pommel, bowl, blade, bow], 0.002)
    v, f = mesh_from_sdf(sdf, grid, smooth_iters=1)
    vn = vertex_normals(v, f)
    s_v = (v - g) @ d
    col = np.zeros((len(v), 3), np.float32)
    spm = np.full(len(v), 1.0, np.float32)
    steel = np.array([0.82, 0.88, 0.98], np.float32)
    if spec["kind"] == "katana":
        for i in range(len(v)):
            pass
        sv = s_v
        blade_m = sv > 0.105
        col[:] = np.array(pal["purple"], np.float32)
        wrap = (np.abs(((sv * 40) % 1.0) - 0.5) < 0.18)
        col[~blade_m & wrap] = np.array(pal["black"], np.float32)
        col[(sv > 0.094) & (sv < 0.106)] = np.array(pal["gold"], np.float32)
        col[sv < -0.108] = np.array(pal["gold"], np.float32)
        # blade: bright edge gradient (hamon-like line)
        lat = ((v - g) @ flat)
        edge = np.clip((lat + 0.012) / 0.024, 0, 1)
        bc = steel[None] * (0.85 + 0.15 * edge[:, None]) + np.array([0.12, 0.02, 0.0], np.float32) * (1 - edge[:, None]) * 0
        col[blade_m] = bc[blade_m]
    else:
        col[:] = np.array(pal["steel"], np.float32)
        col[(s_v > 0.04) & (s_v < 0.118)] = np.array(pal["gold"], np.float32)
        col[s_v < 0.04] = np.array(pal["gold"], np.float32) * 0.8 + np.array(pal["black"]) * 0.2
        blade_m = s_v > 0.12
        col[blade_m] = steel[None]
    Wp = rigid_weights(len(v), bone_names, "Weapon_R")
    make_object(spec["name"] + "_Weapon", v, f, np.concatenate([col, spm[:, None]], 1), [mat_armor, mat_out], arm, Wp, bone_names,
                outline_thick=0.0028)


def ellipsoid_sdf(P, c, r):
    return np.sqrt(((P - c) ** 2).sum(-1)) - r


if __name__ == "__main__":
    main()
