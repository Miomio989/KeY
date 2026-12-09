#!/usr/bin/env python3
"""
KeY pipeline v3 - apply the unified painterly shader set to the base 3D characters, repaint the
face decals and re-export the development models (.blend / .glb / .obj).

    python3 dev_assets/pipeline_v3/apply_style_v3.py <repo_root> [char1|char2|all]
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "pipeline_v2"))

import bpy  # noqa: E402
import style_v3 as ST  # noqa: E402
from face_paint_v3 import paint_face  # noqa: E402

ROOT = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else ".")
WHICH = sys.argv[2] if len(sys.argv) > 2 else "all"

CHAR_META = {
    "char1": dict(name="char1_hanzo", kind="hanzo", face_box=((-0.080, 0.080), (1.585, 1.680)),
                  body_tex="hanzo_body_albedo.png", body_nrm="hanzo_body_normal.png",
                  face_tex="hanzo_face_albedo.png"),
    "char2": dict(name="char2_charlotte", kind="charlotte", face_box=((-0.080, 0.080), (1.405, 1.600)),
                  body_tex="charlotte_body_albedo.png", body_nrm="charlotte_body_normal.png",
                  face_tex="charlotte_face_albedo.png"),
}


def log(*a):
    print("[style]", *a, flush=True)


def resolve_images(model_dir):
    tex_dir = os.path.join(model_dir, "textures")
    found = {}
    for fn in sorted(os.listdir(tex_dir)) if os.path.isdir(tex_dir) else []:
        found[fn.lower()] = os.path.join(tex_dir, fn)
    return found


def apply_character(which):
    meta = CHAR_META[which]
    model_dir = os.path.join(ROOT, "dev_assets", "models", meta["name"])
    blend = os.path.join(model_dir, meta["name"] + ".blend")
    if not os.path.exists(blend):
        log("missing", blend)
        return
    bpy.ops.wm.open_mainfile(filepath=blend)
    accent = ST.CHARACTERS[which]
    tex = resolve_images(model_dir)

    # ---------------- repaint the face decal ----------------
    decal_path = os.path.join(model_dir, "textures", "face_decal.png")
    paint_face(meta["kind"], decal_path, meta["face_box"][0], meta["face_box"][1], W=1024)
    log("repainted", decal_path)

    # ---------------- rebuild every material slot ----------------
    by_name = {}
    for mat in list(bpy.data.materials):
        old = mat.name
        low = old.lower()
        new_name = old + "_v3"
        if "outline" in low:
            new = ST.make_ink_outline(new_name, color=(0.040, 0.026, 0.050))
            role = "outline"
        elif "decal" in low:
            new = ST.flat_decal_material(new_name, decal_path)
            role = "decal"
        else:
            albedo = normal = None
            key = "body" if ("body" in low or "gi" in low or "hood" in low) else None
            if key == "body":
                p = tex.get(meta["body_tex"].lower())
                albedo = p if p and os.path.exists(p) else None
                p = tex.get(meta["body_nrm"].lower())
                normal = p if p and os.path.exists(p) else None
            face_tex = tex.get(meta["face_tex"].lower())
            if ("face" in low or "hood" in low) and face_tex and not albedo:
                albedo = face_tex
            new = ST.make_painterly_material(new_name, albedo_path=albedo, normal_path=normal,
                                             accent=accent, material_role=old, decal_path=None)
            role = "shaded"
        by_name[old] = new
        log(f"  {old:34s} -> {role}")
    for ob in bpy.data.objects:
        if ob.type != "MESH":
            continue
        for slot in ob.material_slots:
            if slot.material and slot.material.name in by_name:
                slot.material = by_name[slot.material.name]

    # ---------------- consistent ink line weight ----------------
    for ob in bpy.data.objects:
        if ob.type != "MESH":
            continue
        for m in ob.modifiers:
            if m.type == "SOLIDIFY":
                # keep the inverted-hull ink line thin and "barely visible" as per the design memo
                m.thickness = min(getattr(m, "thickness", 0.004), 0.0036)
                m.offset = 1.0

    # scene defaults (viewport/materials preview)
    scene = bpy.context.scene
    scene.render.film_transparent = True
    scene.view_settings.view_transform = "Standard"
    try:
        scene.render.engine = "BLENDER_EEVEE"
    except Exception:
        pass
    scene.render.image_settings.color_mode = "RGBA"

    bpy.ops.wm.save_as_mainfile(filepath=blend)
    log("saved", blend)
    out_glb = os.path.join(model_dir, meta["name"] + ".glb")
    try:
        bpy.ops.export_scene.gltf(filepath=out_glb, export_format="GLB", export_apply=False,
                                  export_materials="EXPORT")
        log("exported", out_glb)
    except Exception as e:
        log("glb export skipped:", e)
    return len(by_name)


def main():
    targets = ["char1", "char2"] if WHICH == "all" else [WHICH]
    for t in targets:
        log("====", t, "====")
        apply_character(t)


if __name__ == "__main__":
    main()
