#!/usr/bin/env python3
"""
KeY pipeline v2 - motion solve + spritesheet renderer.

  PYTHONPATH=/tmp/pylibs python3 render_sprites_v2.py <repo_root> char1|char2 --check
  PYTHONPATH=/tmp/pylibs python3 render_sprites_v2.py <repo_root> char1 --contact "fighting_stance:0,6;light_slash_standing:3,5" --out /tmp/c.png
  PYTHONPATH=/tmp/pylibs python3 render_sprites_v2.py <repo_root> char1 --sheets sheet_01_locomotion,sheet_02_aerial_evade
  PYTHONPATH=/tmp/pylibs python3 render_sprites_v2.py <repo_root> char1 --portrait
  PYTHONPATH=/tmp/pylibs python3 render_sprites_v2.py <repo_root> char1 --merge
"""
import os
import sys
import json
import math
import time
import argparse
import numpy as np
import bpy
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "pipeline"))
from render_common import configure_scene, build_lights, build_camera, get_armature, CELL, ORTHO_SCALE, FACING_YAW
from motion_v2 import Rig, Track, rz
import anims_v2 as AN
import chardefs as CD
from vfx_compositor import apply_vfx_for_frame

BASELINE_Y = 466
PX_PER_M = CELL / ORTHO_SCALE
MAX_COLS = 8


def setup(root, which):
    spec = CD.hanzo_spec() if which == "char1" else CD.charlotte_spec()
    name = spec["name"]
    bpy.ops.wm.open_mainfile(filepath=os.path.join(root, "dev_assets", "models", name, name + ".blend"))
    scene = bpy.context.scene
    configure_scene(scene, CELL, CELL, samples=int(os.environ.get("KEY_SAMPLES", "5")))
    build_lights()
    cam = build_camera(scene)
    arm = get_armature()
    rig = Rig(arm)
    rig.view_dir = rz(-math.radians(FACING_YAW)) @ np.array([0.0, 1.0, 0.0])
    rig.chain_params = {c: dict(stiff=v["stiff"], damp=v["damp"]) for c, v in spec["chains"].items()}
    anims = AN.hanzo_anims() if which == "char1" else AN.charlotte_anims()
    return spec, scene, cam, arm, rig, anims


def autostep(poses):
    """a grounded foot that relocates is turned into a proper step (lifted arc) -> never slides along the floor."""
    n = len(poses)
    for key in ("fl", "fr"):
        pos = np.array([[p[key][0] + p["rp"][0], p[key][1] + p["rp"][1], p[key][2] + p["rp"][2]] for p in poses])
        grounded = pos[:, 2] < 0.004
        speed = np.r_[0.0, np.linalg.norm(np.diff(pos[:, :2], axis=0), axis=1)]
        i = 1
        while i < n:
            if grounded[i] and grounded[i - 1] and speed[i] > 0.0015:
                s, j = i - 1, i
                while j + 1 < n and grounded[j + 1] and speed[j + 1] > 0.0015:
                    j += 1
                dist = np.linalg.norm(pos[j, :2] - pos[s, :2])
                H = min(0.14, 0.04 + 0.3 * dist)
                for k in range(s, j + 1):
                    w = (k - s) / max(1, j - s)
                    poses[k][key] = poses[k][key] + np.array([0.0, 0.0, H * math.sin(math.pi * w)])
                i = j + 1
            else:
                i += 1


def compute_motion(rig, a, base):
    n, loop = a["n"], a["loop"]
    fn = a["make"](base)
    is_track = isinstance(fn, Track)

    def pose(f):
        if is_track:
            return fn(f / n if loop else f / max(1, n - 1))
        return fn(f, n)
    rig.prev_roll = None
    rig.clamps = 0
    poses = [pose(f) for f in range(n)]
    if is_track:
        autostep(poses)
    if loop:
        seq = poses + poses
        rec = n
    else:
        seq = [poses[0]] * 10 + poses
        rec = 10
    prim = [rig.solve_primary(p) for p in seq]
    blade = (0.82 if rig.arm.name.startswith('char1') else 1.06) if any(k in a['name'] for k in ('roll', 'knockdown')) else 0.0
    for M in prim:
        rig.ground_fix(M, blade)
    dt = a["dur"] / 1000.0
    chain = rig.simulate(prim, [dt] * len(prim), record_from=0)
    frames = []
    for k in range(rec, len(seq)):
        M = dict(prim[k])
        M.update(chain[k])
        frames.append((M, poses[k - rec]))
    return frames


def yaw_world(M_pos, yaw_deg):
    return rz(math.radians(yaw_deg)) @ M_pos


def proj_pts(M, kind, yaw_deg):
    def P(v):
        w = yaw_world(np.asarray(v), yaw_deg)
        return (CELL / 2 + w[0] * PX_PER_M, BASELINE_Y - w[2] * PX_PER_M)
    hilt = M["Weapon_R"][:3, 3]
    d = M["Weapon_R"][:3, 1]
    L = 0.82 if kind == "katana" else 1.06
    return {"pelvis": P(M["Pelvis"][:3, 3]), "hand_r": P(M["Hand_R"][:3, 3]), "weapon_hilt": P(hilt), "weapon_tip": P(hilt + d * L)}


def ball_heights(M, rig):
    return [M[f"Toe_{s}"][2, 3] - rig.rh[f"Toe_{s}"][2] for s in "LR"]


def check(root, which):
    spec, scene, cam, arm, rig, anims = setup(root, which)
    base = rig.rest_pose()
    bad = 0
    for sheet, lst in anims.items():
        for e in lst:
            a = AN.normalise(e)
            frames = compute_motion(rig, a, base)
            worst, clamps = 0.0, 0
            lowest = 9
            for s in "LR":
                prev = None
                for i, (M, _) in enumerate(frames):
                    bz = M[f"Toe_{s}"][2, 3] - rig.rh[f"Toe_{s}"][2]
                    pos = M[f"Toe_{s}"][:3, 3]
                    lowest = min(lowest, bz)
                    if prev is not None and prev[0] < 0.004 and bz < 0.004 and not a["name"].startswith(("walking", "running")):
                        d = np.linalg.norm((pos - prev[1])[[0, 1]])
                        worst = max(worst, d)
                    prev = (bz, pos)
            print(f"{a['name']:28s} n={a['n']:2d} max planted-foot slip={worst * 1000:6.1f} mm  lowest ball z={lowest * 1000:6.1f} mm")
            if worst > 0.002 or lowest < -0.01:
                bad += 1
    print("animations needing attention:", bad)


def render_frame(scene, arm, rig, M, yaw_deg, tmp):
    arm.rotation_euler = (0, 0, math.radians(yaw_deg))
    rig.apply(dict(M), arm)
    scene.render.filepath = tmp
    bpy.ops.render.render(write_still=True)
    return Image.open(tmp).convert("RGBA")


def shadow_height(M, rig):
    hs = ball_heights(M, rig)
    return max(0.0, min(hs)) * PX_PER_M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("char")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--contact", default="")
    ap.add_argument("--out", default="/tmp/contact.png")
    ap.add_argument("--sheets", default="")
    ap.add_argument("--portrait", action="store_true")
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:])
    root, which = args.root, args.char
    out_dir = os.path.join(root, "assets", "characters", "char1_hanzo" if which == "char1" else "char2_charlotte")
    os.makedirs(out_dir, exist_ok=True)
    if args.merge:
        return merge(root, which, out_dir)
    if args.check:
        return check(root, which)
    spec, scene, cam, arm, rig, anims = setup(root, which)
    kind = spec["weapon"]["kind"]
    base = rig.rest_pose()
    if args.portrait:
        return portrait(spec, scene, cam, arm, rig, anims, base, out_dir, which)
    amap = {}
    for sheet, lst in anims.items():
        for e in lst:
            amap[AN.normalise(e)["name"]] = (sheet, AN.normalise(e))
    if args.contact:
        tiles = []
        for part in args.contact.split(";"):
            nm, fr = part.split(":")
            sheet, a = amap[nm]
            frames = compute_motion(rig, a, base)
            for fi in [int(x) for x in fr.split(",")]:
                M, pose = frames[min(fi, len(frames) - 1)]
                img = render_frame(scene, arm, rig, M, FACING_YAW, "/tmp/_c.png")
                v = a["vfx"](fi, a["n"], pose) if a["vfx"] else None
                img = apply_vfx_for_frame(img, v or {"type": None, "airborne_height": shadow_height(M, rig)}, proj_pts(M, kind, FACING_YAW),
                                          baseline_y=BASELINE_Y, frame_idx=fi, total_frames=a["n"])
                bg = Image.new("RGBA", img.size, (58, 62, 78, 255))
                bg.alpha_composite(img)
                ImageDraw.Draw(bg).text((8, 8), f"{nm}:{fi}", fill=(255, 255, 255, 255))
                ImageDraw.Draw(bg).line([(0, BASELINE_Y), (CELL, BASELINE_Y)], fill=(255, 80, 80, 255))
                tiles.append(bg)
        cols = min(6, len(tiles))
        rows = (len(tiles) + cols - 1) // cols
        sheet_img = Image.new("RGBA", (cols * CELL, rows * CELL))
        for i, t in enumerate(tiles):
            sheet_img.paste(t, ((i % cols) * CELL, (i // cols) * CELL))
        sheet_img = sheet_img.resize((sheet_img.width * 2 // 3, sheet_img.height * 2 // 3))
        sheet_img.convert("RGB").save(args.out)
        print("contact saved", args.out)
        return
    wanted = [s for s in args.sheets.split(",") if s] or list(anims.keys())
    for sheet in wanted:
        render_sheet(scene, arm, rig, base, kind, which, sheet, [AN.normalise(e) for e in anims[sheet]], out_dir)


def render_sheet(scene, arm, rig, base, kind, which, sheet, alist, out_dir):
    t0 = time.time()
    rows = []
    for a in alist:
        off = 0
        while off < a["n"]:
            ch = min(MAX_COLS, a["n"] - off)
            rows.append((a, off, ch))
            off += ch
    cols_used = max(r[2] for r in rows)
    atlas = Image.new("RGBA", (cols_used * CELL, len(rows) * CELL), (0, 0, 0, 0))
    meta = {}
    motions = {}
    nfr = 0
    for ri, (a, off, ch) in enumerate(rows):
        if a["name"] not in motions:
            motions[a["name"]] = compute_motion(rig, a, base)
            meta[a["name"]] = {"sheet": sheet + ".png", "frame_count": a["n"], "frame_duration_ms": a["dur"], "loop": a["loop"],
                               "cell_size": [CELL, CELL], "ground_pivot": [CELL // 2, BASELINE_Y], "frames": []}
        frames = motions[a["name"]]
        for ci in range(ch):
            fi = off + ci
            M, pose = frames[fi]
            img = render_frame(scene, arm, rig, M, FACING_YAW, f"/tmp/_f_{which}_{sheet}.png")
            v = a["vfx"](fi, a["n"], pose) if a["vfx"] else None
            if v is None:
                v = {"type": None}
            v = dict(v)
            v.setdefault("airborne_height", shadow_height(M, rig))
            img = apply_vfx_for_frame(img, v, proj_pts(M, kind, FACING_YAW), baseline_y=BASELINE_Y, frame_idx=fi, total_frames=a["n"])
            atlas.paste(img, (ci * CELL, ri * CELL))
            meta[a["name"]]["frames"].append({"index": fi, "x": ci * CELL, "y": ri * CELL, "w": CELL, "h": CELL,
                                              "pivot_x": CELL // 2, "pivot_y": BASELINE_Y, "vfx": v.get("type")})
            nfr += 1
        print(f"  [{sheet}] {a['name']} {off + ch}/{a['n']}  ({time.time() - t0:.0f}s)", flush=True)
    atlas.save(os.path.join(out_dir, sheet + ".png"), optimize=True)
    with open(os.path.join(out_dir, f".meta_{sheet}.json"), "w") as f:
        json.dump({"sheet": sheet + ".png", "width": atlas.width, "height": atlas.height, "frames": nfr, "animations": meta}, f, indent=1)
    print(f"[{which}/{sheet}] {nfr} frames -> {atlas.size} in {time.time() - t0:.0f}s", flush=True)


def portrait(spec, scene, cam, arm, rig, anims, base, out_dir, which):
    configure_scene(scene, CELL, CELL, samples=12)
    a = AN.normalise(anims["sheet_01_locomotion"][0])
    frames = compute_motion(rig, a, base)
    M, _ = frames[0]
    arm.rotation_euler = (0, 0, math.radians(28))
    rig.apply(dict(M), arm)
    cam.data.ortho_scale = 0.66
    cam.location.z = 1.50 if which == "char1" else 1.44
    cam.location.x = 0.0
    scene.render.filepath = "/tmp/_portrait.png"
    bpy.ops.render.render(write_still=True)
    fg = Image.open("/tmp/_portrait.png").convert("RGBA")
    c0, c1 = ((24, 14, 24), (96, 24, 30)) if which == "char1" else ((16, 22, 46), (44, 70, 134))
    bg = Image.new("RGBA", (CELL, CELL), (0, 0, 0, 255))
    dr = ImageDraw.Draw(bg)
    for y in range(CELL):
        t = y / (CELL - 1)
        dr.line([(0, y), (CELL, y)], fill=tuple(int(c0[i] * (1 - t) + c1[i] * t) for i in range(3)) + (255,))
    comp = Image.alpha_composite(bg, fg)
    d2 = ImageDraw.Draw(comp)
    d2.rectangle([4, 4, CELL - 5, CELL - 5], outline=(228, 188, 96, 255), width=6)
    d2.rectangle([14, 14, CELL - 15, CELL - 15], outline=(112, 84, 38, 255), width=2)
    comp.save(os.path.join(out_dir, "portrait_hd.png"))
    print("portrait saved")


def merge(root, which, out_dir):
    spec = CD.hanzo_spec() if which == "char1" else CD.charlotte_spec()
    sheets, animations, total = [], {}, 0
    for fn in sorted(os.listdir(out_dir)):
        if fn.startswith(".meta_") and fn.endswith(".json"):
            m = json.load(open(os.path.join(out_dir, fn)))
            sheets.append({"file": m["sheet"], "width": m["width"], "height": m["height"], "frames": m["frames"]})
            animations.update(m["animations"])
            total += m["frames"]
    name = spec["name"]
    manifest = {
        "character_id": name,
        "display_name": "Hanzo Hattori (Shinobi Shadow-Blade)" if which == "char1" else "Charlotte (Rapier Duelist)",
        "reference_source": "ref/refs-main.zip -> char1.png" if which == "char1" else "ref/refs-main.zip -> char2.png",
        "pipeline_version": "v2 (SDF seamless model + analytic IK + verlet cloth)",
        "target_screen_resolution": [1366, 768], "cell_resolution": [CELL, CELL], "standing_height_px": 345 if which == "char1" else 342,
        "ground_baseline_y": BASELINE_Y, "pixels_per_meter": round(PX_PER_M, 2), "facing": "right (3/4 view, 16 deg toward camera)",
        "total_animations": len(animations), "total_frames": total, "portrait": "portrait_hd.png",
        "model_source": f"dev_assets/models/{name}/{name}.blend", "model_glb": f"dev_assets/models/{name}/{name}.glb",
        "sheets": sheets, "animations": animations,
    }
    json.dump(manifest, open(os.path.join(out_dir, "manifest.json"), "w"), indent=1)
    for fn in os.listdir(out_dir):
        if fn.startswith(".meta_"):
            os.remove(os.path.join(out_dir, fn))
    print("manifest written:", len(animations), "animations,", total, "frames")


if __name__ == "__main__":
    main()
