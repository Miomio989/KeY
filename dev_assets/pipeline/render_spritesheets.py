#!/usr/bin/env python3
"""
Keurimseun Yuporia (KeY) - High-Resolution 3D-to-2D Spritesheet Renderer & Atlas Packer
Renders high-poly rigged Blender models at exact 1366x768 SSF4 target scale (512x512 RGBA cells,
standing fighter ~362px tall, grounded strictly on baseline y=466, max sheet width 4096px for
low-end Intel 4 Series / PS3 / Vita compatibility).

Usage:
  blender --background <model.blend> --python render_spritesheets.py -- \
    --char char1 --sheets sheet_01_locomotion,sheet_02_aerial_evade
  blender --background <model.blend> --python render_spritesheets.py -- \
    --char char1 --portrait
  blender --background <model.blend> --python render_spritesheets.py -- \
    --char char1 --test-strip
"""
import os
import sys
import json
import math
import time
import argparse
import bpy
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from anime_shader_setup import configure_eevee_studio, build_uniform_lighting_rig, build_ortho_camera
from animations_lib import apply_hanzo_pose, apply_charlotte_pose, CHAR1_SHEETS, CHAR2_SHEETS, reset_pose, set_rot, set_pelvis_root_space, set_foot_ik_world, set_ik_enabled
from vfx_compositor import apply_vfx_for_frame

CELL_W = 512
CELL_H = 512
MAX_COLS = 8  # 8 * 512 = 4096 px max texture width (hardware safe on Intel 4 Series / old GPUs!)
ORTHO_SCALE = 2.55  # 1.78m fighter -> ~357px tall inside 512px cell (exact SSF4 1366x768 scale!)
CAM_TARGET_Z = 1.045  # Places ground Z=0 cleanly at pixel y = 466!
BASELINE_Y = 466


def get_armature():
    for obj in bpy.data.objects:
        if obj.type == 'ARMATURE':
            return obj
    raise RuntimeError("No Armature object found in .blend file!")


def project_bone_screen_pts(scene, cam, arm_obj):
    """Project key 3D bone positions (Pelvis, Weapon Hilt, Weapon Tip, Hand R) into 512x512 screen pixels."""
    bpy.context.view_layer.update()
    mw = arm_obj.matrix_world
    pts = {}

    def proj(wpos):
        co = world_to_camera_view(scene, cam, wpos)
        px = co.x * CELL_W
        py = (1.0 - co.y) * CELL_H
        return (px, py)

    if "Pelvis" in arm_obj.pose.bones:
        pts["pelvis"] = proj(mw @ arm_obj.pose.bones["Pelvis"].head)
    if "Hand_R" in arm_obj.pose.bones:
        pts["hand_r"] = proj(mw @ arm_obj.pose.bones["Hand_R"].head)
    if "Weapon_Hand_R" in arm_obj.pose.bones:
        pb = arm_obj.pose.bones["Weapon_Hand_R"]
        hilt = mw @ pb.head
        wdir = ((mw @ pb.tail) - hilt).normalized()
        tip = hilt + wdir * 0.92
        pts["weapon_hilt"] = proj(hilt)
        pts["weapon_tip"] = proj(tip)
    return pts


def render_single_frame(scene, cam, arm_obj, char_id, anim_name, f_idx, total_f, tmp_png):
    pose_fn = apply_hanzo_pose if char_id == "char1" else apply_charlotte_pose
    vfx_spec = pose_fn(arm_obj, anim_name, f_idx, total_f)
    proj_pts = project_bone_screen_pts(scene, cam, arm_obj)

    scene.render.filepath = tmp_png
    bpy.ops.render.render(write_still=True)

    raw = Image.open(tmp_png).convert("RGBA")
    final = apply_vfx_for_frame(raw, vfx_spec, proj_pts, baseline_y=BASELINE_Y, frame_idx=f_idx, total_frames=total_f)
    return final, vfx_spec


def render_portrait(scene, arm_obj, char_id, out_path):
    """Render a dramatic 512x512 HD Character Select / Dialogue Portrait directly from the 3D model."""
    configure_eevee_studio(scene, width=512, height=512, samples=16)
    build_uniform_lighting_rig(scene)
    cam = build_ortho_camera(scene, ortho_scale=0.62, target_z=1.55, distance=6.0, yaw_deg=0.0)
    reset_pose(arm_obj)
    set_ik_enabled(arm_obj, False)
    if char_id == "char1":
        set_rot(arm_obj, "Root", rz=24.0)
        set_rot(arm_obj, "Head", rx=4.0, rz=-16.0)
        set_rot(arm_obj, "UpperArm_L", rx=38.0, rz=42.0)
        set_rot(arm_obj, "Forearm_L", rx=72.0)
        set_rot(arm_obj, "UpperArm_R", rx=25.0, rz=-35.0)
        cam.location.z = 1.56
        bg_c0, bg_c1 = (24, 14, 24), (82, 22, 28)
    else:
        set_rot(arm_obj, "Root", rz=22.0)
        set_rot(arm_obj, "Head", rx=2.0, rz=-14.0)
        set_rot(arm_obj, "UpperArm_R", rx=58.0, rz=-12.0)
        set_rot(arm_obj, "Forearm_R", rx=68.0)
        set_rot(arm_obj, "Weapon_Hand_R", rx=28.0)
        cam.location.z = 1.56
        bg_c0, bg_c1 = (16, 22, 46), (38, 62, 124)

    bpy.context.view_layer.update()
    tmp_p = f"/tmp/portrait_{char_id}.png"
    scene.render.filepath = tmp_p
    bpy.ops.render.render(write_still=True)
    fg = Image.open(tmp_p).convert("RGBA")

    # Stylized gothic-baroque portrait backdrop + gilded border frame (matching char1/char2 portraits!)
    bg = Image.new("RGBA", (512, 512), (0, 0, 0, 255))
    dr = ImageDraw.Draw(bg)
    for y in range(512):
        t = y / 511.0
        col = tuple(int(bg_c0[c] * (1 - t) + bg_c1[c] * t) for c in range(3)) + (255,)
        dr.line([(0, y), (512, y)], fill=col)
    comp = Image.alpha_composite(bg, fg)
    dr2 = ImageDraw.Draw(comp)
    # Ornate gothic double-line gold border
    dr2.rectangle([4, 4, 507, 507], outline=(228, 188, 96, 255), width=6)
    dr2.rectangle([14, 14, 497, 497], outline=(112, 84, 38, 255), width=2)
    comp.save(out_path)
    print(f"[portrait] Saved {out_path}")


def render_sheet(scene, cam, arm_obj, char_id, sheet_name, anim_list, out_dir):
    """Render all frames for a themed sheet, pack into clean RGBA PNG atlas (max 4096px wide), return metadata."""
    tmp_dir = f"/tmp/frames_{char_id}_{sheet_name}"
    os.makedirs(tmp_dir, exist_ok=True)
    t0 = time.time()

    # Calculate grid rows needed (each animation starts cleanly on a new row; wraps if > MAX_COLS!)
    rows_layout = []  # list of (anim_name, duration_ms, start_frame, count)
    for anim_name, count, dur_ms in anim_list:
        offset = 0
        while offset < count:
            chunk = min(MAX_COLS, count - offset)
            rows_layout.append((anim_name, dur_ms, offset, chunk, count))
            offset += chunk

    max_cols_used = max(r[3] for r in rows_layout)
    total_rows = len(rows_layout)
    sheet_w = max_cols_used * CELL_W
    sheet_h = total_rows * CELL_H
    atlas = Image.new("RGBA", (sheet_w, sheet_h), (0, 0, 0, 0))

    anims_meta = {}
    rendered_frames = 0
    for row_idx, (anim_name, dur_ms, start_f, chunk, total_f) in enumerate(rows_layout):
        if anim_name not in anims_meta:
            anims_meta[anim_name] = {
                "sheet": f"{sheet_name}.png",
                "frame_count": total_f,
                "frame_duration_ms": dur_ms,
                "cell_size": [CELL_W, CELL_H],
                "ground_pivot": [CELL_W // 2, BASELINE_Y],
                "frames": [],
            }
        for col_idx in range(chunk):
            f_idx = start_f + col_idx
            tmp_png = os.path.join(tmp_dir, f"{anim_name}_{f_idx:02d}.png")
            frame_img, vfx_spec = render_single_frame(scene, cam, arm_obj, char_id, anim_name, f_idx, total_f, tmp_png)
            px = col_idx * CELL_W
            py = row_idx * CELL_H
            atlas.paste(frame_img, (px, py))
            anims_meta[anim_name]["frames"].append({
                "index": f_idx,
                "x": px, "y": py, "w": CELL_W, "h": CELL_H,
                "pivot_x": CELL_W // 2, "pivot_y": BASELINE_Y,
                "vfx": vfx_spec.get("type") if vfx_spec else None,
            })
            rendered_frames += 1

    out_png = os.path.join(out_dir, f"{sheet_name}.png")
    atlas.save(out_png, optimize=True)
    meta_part = os.path.join(out_dir, f".meta_{sheet_name}.json")
    with open(meta_part, "w") as f:
        json.dump({
            "sheet": f"{sheet_name}.png",
            "width": sheet_w, "height": sheet_h,
            "cell_w": CELL_W, "cell_h": CELL_H,
            "frames_rendered": rendered_frames,
            "animations": anims_meta,
        }, f, indent=2)
    print(f"[{char_id}/{sheet_name}] Rendered {rendered_frames} frames -> {out_png} ({sheet_w}x{sheet_h}) in {time.time()-t0:.1f}s")


def render_test_strip(scene, cam, arm_obj, char_id, out_path):
    """Fast 6-pose diagnostic visual strip with ground baseline overlay so we inspect alignment first!"""
    if char_id == "char1":
        tests = [
            ("fighting_stance", 2, 8),
            ("walking_forwards", 2, 8),
            ("running", 3, 8),
            ("medium_slash_standing", 4, 10),
            ("special_bakuen_ryuu", 6, 10),
            ("super_weapon_flipping", 8, 12),
        ]
    else:
        tests = [
            ("fighting_stance", 2, 8),
            ("walking_forwards", 2, 8),
            ("light_thrust_standing", 4, 8),
            ("hard_slash_standing", 5, 10),
            ("special_power_gradation", 6, 10),
            ("super_crystal_rose", 7, 12),
        ]
    strip = Image.new("RGBA", (CELL_W * len(tests), CELL_H + 34), (24, 28, 42, 255))
    dr = ImageDraw.Draw(strip)
    for idx, (aname, fi, tot) in enumerate(tests):
        tmp = f"/tmp/diag_{char_id}_{idx}.png"
        frame, _ = render_single_frame(scene, cam, arm_obj, char_id, aname, fi, tot, tmp)
        x0 = idx * CELL_W
        # Draw subtle dark backdrop + red ground baseline indicator for foot-grounding check!
        dr.rectangle([x0 + 2, 30, x0 + CELL_W - 2, CELL_H + 30], fill=(32, 36, 52, 255), outline=(70, 78, 104, 255), width=2)
        dr.line([(x0 + 10, 30 + BASELINE_Y), (x0 + CELL_W - 10, 30 + BASELINE_Y)], fill=(255, 70, 90, 180), width=2)
        strip.alpha_composite(frame, (x0, 30))
        dr.text((x0 + 12, 8), f"{char_id}: {aname} (f{fi}/{tot})", fill=(240, 232, 200, 255))
    strip.convert("RGB").save(out_path, quality=92)
    print(f"[test-strip] Saved {out_path}")


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--char", required=True, choices=["char1", "char2"])
    ap.add_argument("--sheets", default="")
    ap.add_argument("--portrait", action="store_true")
    ap.add_argument("--test-strip", action="store_true")
    ap.add_argument("--samples", type=int, default=6)
    args = ap.parse_args(argv)

    scene = bpy.context.scene
    configure_eevee_studio(scene, width=CELL_W, height=CELL_H, samples=args.samples)
    build_uniform_lighting_rig(scene)
    cam = build_ortho_camera(scene, ortho_scale=ORTHO_SCALE, target_z=CAM_TARGET_Z, distance=8.0, yaw_deg=0.0)
    arm_obj = get_armature()

    folder = "char1_hanzo" if args.char == "char1" else "char2_charlotte"
    out_dir = f"/tmp/key-repo/assets/characters/{folder}"
    os.makedirs(out_dir, exist_ok=True)

    if args.test_strip:
        render_test_strip(scene, cam, arm_obj, args.char, f"/tmp/diag_strip_{args.char}.jpg")
        return

    if args.portrait:
        render_portrait(scene, arm_obj, args.char, os.path.join(out_dir, "portrait_hd.png"))
        return

    plan = CHAR1_SHEETS if args.char == "char1" else CHAR2_SHEETS
    requested = [s.strip() for s in args.sheets.split(",") if s.strip()] if args.sheets else list(plan.keys())
    for sname in requested:
        render_sheet(scene, cam, arm_obj, args.char, sname, plan[sname], out_dir)


if __name__ == "__main__":
    main()
