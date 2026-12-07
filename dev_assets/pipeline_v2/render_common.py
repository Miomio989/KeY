"""KeY pipeline v2 - shared render set-up: EEVEE settings, 3-point studio rig, ortho sprite camera, turnaround."""
import math
import bpy
from mathutils import Vector, Euler

CELL = 512
ORTHO_SCALE = 2.55          # 512px / 2.55m = 200.8 px/m  (SSF4-like scale)
CAM_Z = 1.0458              # puts ground (z=0) on pixel row 466
FACING_YAW = 74.0           # deg: character faces screen-right, 16deg toward camera (3/4 sprite view)


def configure_scene(scene, w=CELL, h=CELL, samples=8):
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = w
    scene.render.resolution_y = h
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    try:
        scene.eevee.taa_render_samples = samples
    except Exception:
        pass
    scene.view_settings.view_transform = "Standard"
    try:
        scene.view_settings.look = "None"
    except Exception:
        pass
    scene.render.filter_size = 0.9
    w_ = bpy.data.worlds.new("KeYWorld")
    w_.use_nodes = True
    bg = w_.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.30, 0.31, 0.40, 1.0)
    bg.inputs["Strength"].default_value = 0.38
    scene.world = w_


def _sun(name, src, energy, color):
    ld = bpy.data.lights.new(name, "SUN")
    ld.energy = energy
    ld.color = color
    ld.angle = math.radians(2.0)
    ld.use_shadow = (name == 'Key')
    ob = bpy.data.objects.new(name, ld)
    bpy.context.scene.collection.objects.link(ob)
    d = -Vector(src).normalized()                       # light travel direction
    ob.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    return ob


def build_lights():
    for o in [o for o in bpy.data.objects if o.type == "LIGHT"]:
        bpy.data.objects.remove(o)
    _sun("Key", (-0.55, -0.75, 0.90), 2.3, (1.0, 0.96, 0.90))
    _sun("Fill", (0.85, -0.55, 0.15), 0.8, (0.70, 0.78, 1.0))
    _sun("Rim", (0.25, 0.95, 0.55), 1.8, (0.80, 0.90, 1.0))


def build_camera(scene, scale=ORTHO_SCALE, z=CAM_Z, x=0.0):
    for o in [o for o in bpy.data.objects if o.type == "CAMERA"]:
        bpy.data.objects.remove(o)
    cd = bpy.data.cameras.new("KeY_Cam")
    cd.type = "ORTHO"
    cd.ortho_scale = scale
    cd.clip_start = 0.1
    cd.clip_end = 40
    cam = bpy.data.objects.new("KeY_Cam", cd)
    bpy.context.scene.collection.objects.link(cam)
    cam.location = (x, -8.0, z)
    cam.rotation_euler = (math.radians(90), 0, 0)
    scene.camera = cam
    return cam


def get_armature():
    for o in bpy.data.objects:
        if o.type == "ARMATURE":
            return o
    raise RuntimeError("no armature")
