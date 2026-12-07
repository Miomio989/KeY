"""Render a rest-pose turnaround of a built model. Usage: python3 preview_rest.py <blend> <out.png> [yaw list]"""
import os, sys, math
import bpy
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from render_common import *

blend, out = sys.argv[1], sys.argv[2]
bpy.ops.wm.open_mainfile(filepath=blend)
scene = bpy.context.scene
configure_scene(scene, 512, 768, samples=6)
build_lights()
cam = build_camera(scene, scale=2.0, z=0.93)
arm = get_armature()
tiles = []
views = [(0, 2.0, 0.93), (60, 2.0, 0.93), (150, 2.0, 0.93), (25, 0.55, 1.50)]
for i, (yaw, sc, z) in enumerate(views):
    arm.rotation_euler = (0, 0, math.radians(yaw))
    cam.data.ortho_scale = sc
    cam.location.z = z
    scene.render.filepath = f"/tmp/prev_{i}.png"
    bpy.ops.render.render(write_still=True)
    tiles.append(Image.open(f"/tmp/prev_{i}.png").convert("RGBA"))
W = sum(t.width for t in tiles)
sheet = Image.new("RGBA", (W, 768), (52, 56, 72, 255))
x = 0
for t in tiles:
    sheet.alpha_composite(t, (x, 0)); x += t.width
sheet.convert("RGB").save(out)
print("saved", out)
