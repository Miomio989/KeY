"""
Keurimseun Yuporia (KeY) - Physically Accurate IK-Foot-Locked Fighting Game Animation Library
Implements all 25 reference animation states for Character 1 (Hanzo) & Character 2 (Charlotte)
matching char1.png & char2.png silhouettes closely, with:
  - Analytical 2-bone Foot IK (ZERO gliding feet on grounded stances, strides, lunges & attacks!)
  - Distinct martial choreography & character personality (predatory shinobi vs aristocratic fencer)
  - Dynamic secondary motion on Hanzo's twin crimson scarf & Charlotte's blonde hair + royal surcoat
"""
import math
import bpy
from mathutils import Vector, Euler, Quaternion


def deg(x):
    return math.radians(x)


def reset_pose(arm_obj):
    arm_obj.rotation_euler = (0.0, 0.0, 0.0)
    arm_obj.location = (0.0, 0.0, 0.0)
    for pb in arm_obj.pose.bones:
        pb.location = (0.0, 0.0, 0.0)
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = Quaternion((1.0, 0.0, 0.0, 0.0))
        pb.scale = (1.0, 1.0, 1.0)


def set_rot(arm_obj, bname, rx=0.0, ry=0.0, rz=0.0):
    """
    Apply intuitive Character-Space Euler rotation (rx=pitch fwd, ry=side roll, rz=yaw around World +Z)
    by conjugating with the bone rest matrix: R_local = R_rest^-1 @ R_char @ R_rest.
    """
    if bname == "Root":
        # Rotate Root cleanly in World Z/X/Y via bone rest conjugation
        pb = arm_obj.pose.bones["Root"]
        R_rest = arm_obj.data.bones["Root"].matrix_local.to_3x3()
        R_char = Euler((deg(rx), deg(ry), deg(rz)), "XYZ").to_matrix()
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = (R_rest.inverted() @ R_char @ R_rest).to_quaternion()
        return
    if bname not in arm_obj.pose.bones:
        return
    pb = arm_obj.pose.bones[bname]
    R_rest = arm_obj.data.bones[bname].matrix_local.to_3x3()
    # Character-space convention:
    # +rx = pitch forward/raise arm forward (-Y is front, so pitching torso/arms forward is -X in right-hand Z-up!)
    # Wait: let us check right-hand rule around +X (Char Left):
    # Thumb along +X (Left): fingers curl from +Y (Back) -> +Z (Up) -> -Y (Front) -> -Z (Down)!
    # So +rx rotates TOP (+Z) toward FRONT (-Y) (forward lean!) AND rotates BOTTOM (-Z) toward BACK (+Y)!
    # For hanging arms pointing downward (-Z), raising arm FORWARD (-Y) rotates -Z toward -Y, which is -X in RHR!
    # We handle arm pitch intuitively right here so +rx ALWAYS means "forward / upward raise"!
    if bname.startswith(("UpperArm_", "Forearm_", "Hand_", "Weapon_")):
        R_char = Euler((deg(-rx), deg(ry), deg(rz)), "XYZ").to_matrix()
    else:
        R_char = Euler((deg(rx), deg(ry), deg(rz)), "XYZ").to_matrix()
    pb.rotation_mode = "QUATERNION"
    pb.rotation_quaternion = (R_rest.inverted() @ R_char @ R_rest).to_quaternion()


def set_loc(arm_obj, bname, x=0.0, y=0.0, z=0.0):
    if bname in arm_obj.pose.bones:
        arm_obj.pose.bones[bname].location = (x, y, z)


def set_ik_enabled(arm_obj, enabled=True):
    for side in ("L", "R"):
        pb = arm_obj.pose.bones.get(f"Shin_{side}")
        if pb:
            for c in pb.constraints:
                if c.type == 'IK':
                    c.influence = 1.0 if enabled else 0.0


def set_foot_ik_world(arm_obj, side, dx_fwd=0.0, dy_side=0.0, dz_lift=0.0, foot_pitch=0.0):
    """
    Position IK_Foot_L/R cleanly relative to rest foot!
    Remember: Rest model faces -Y, +X is character Left.
    In local fighting pose, we rotate Root Z = +76 deg so character faces +X (screen right!).
    Because IK_Foot is parented to Root, local -Y = FORWARD (toward opponent), +X = character's LEFT, +Z = UP!
    """
    pb = arm_obj.pose.bones.get(f"IK_Foot_{side}")
    if not pb:
        return
    # Bone's rest axes: let's set location in armature/root space by converting through bone rest matrix!
    bone = arm_obj.data.bones[f"IK_Foot_{side}"]
    # Offset in Root-local coords: forward = -Y, side = +X, up = +Z
    delta_root = Vector((dy_side, -dx_fwd, dz_lift))
    delta_local = bone.matrix_local.to_3x3().inverted() @ delta_root
    pb.location = delta_local
    # Knee pole tracks forward cleanly so knee never pops backward!
    pole = arm_obj.pose.bones.get(f"Pole_Knee_{side}")
    if pole:
        pbone = arm_obj.data.bones[f"Pole_Knee_{side}"]
        p_delta = Vector((dy_side * 1.15, -dx_fwd - 0.12, dz_lift * 0.6))
        pole.location = pbone.matrix_local.to_3x3().inverted() @ p_delta
    if abs(foot_pitch) > 0.1:
        set_rot(arm_obj, f"Foot_{side}", rx=foot_pitch)


def set_pelvis_root_space(arm_obj, dx_fwd=0.0, dy_side=0.0, dz=0.0, rx=0.0, ry=0.0, rz=0.0):
    pb = arm_obj.pose.bones["Pelvis"]
    bone = arm_obj.data.bones["Pelvis"]
    delta_root = Vector((dy_side, -dx_fwd, dz))
    pb.location = bone.matrix_local.to_3x3().inverted() @ delta_root
    set_rot(arm_obj, "Pelvis", rx=rx, ry=ry, rz=rz)


def set_scarf_wave(arm_obj, phase=0.0, lift=0.0, wind=0.0, whip=0.0):
    """Dynamic secondary cloth motion for Hanzo's crimson twin scarf tails."""
    for i in range(1, 7):
        bn = f"Scarf_{i:02d}"
        if bn in arm_obj.pose.bones:
            wave = math.sin(phase * 2.0 * math.pi - i * 0.75) * (10.0 + wind * 6.0)
            rx = -(min(lift, 1.35) * 14.0 / max(1.0, i * 0.65)) + wave * 0.65 + whip * (i * 2.5)
            rz = math.cos(phase * 2.0 * math.pi - i * 0.6) * (6.0 + wind * 4.0)
            set_rot(arm_obj, bn, rx=rx, ry=0.0, rz=rz)


def set_charlotte_secondary(arm_obj, phase=0.0, hair_lift=0.0, skirt_flare=0.0, lean_fwd=0.0):
    """Dynamic secondary motion for Charlotte's golden mane & pleated royal sapphire surcoat."""
    for i in range(1, 4):
        w = math.sin(phase * 2.0 * math.pi - i * 0.8) * 8.0
        set_rot(arm_obj, f"Hair_Back_{i:02d}", rx=hair_lift * 16.0 + w)
    for side, s in [("L", 1), ("R", -1)]:
        for i in range(1, 3):
            w = math.sin(phase * 2.0 * math.pi - i * 0.9) * 6.0
            set_rot(arm_obj, f"Hair_{side}_{i:02d}", rx=hair_lift * 10.0 + w, rz=s * (5.0 + hair_lift * 8.0))
        # Skirt panels flare naturally with stance width & leg motion so knees NEVER clip through surcoat!
        set_rot(arm_obj, f"Skirt_{side}_01", rx=-10.0 - skirt_flare * 14.0 - lean_fwd * 8.0, rz=s * (12.0 + skirt_flare * 14.0))
        set_rot(arm_obj, f"Skirt_{side}_02", rx=-6.0 - skirt_flare * 8.0, rz=s * (6.0 + skirt_flare * 6.0))
        set_rot(arm_obj, f"Skirt_B{side}_01", rx=14.0 + skirt_flare * 16.0, rz=s * (8.0 + skirt_flare * 10.0))
        set_rot(arm_obj, f"Skirt_B{side}_02", rx=8.0 + skirt_flare * 8.0)


def set_weapon_drawn(arm_obj, char_id, drawn=True, reverse_grip=False):
    """Toggle weapon grip orientation smoothly (or hide into scabbard on unarmed/selection poses)."""
    wobj = bpy.data.objects.get("Hanzo_Katana" if char_id == "char1" else "Charlotte_Rapier")
    if wobj:
        wobj.hide_render = not drawn
    if reverse_grip:
        set_rot(arm_obj, "Weapon_Hand_R", rx=175.0, ry=10.0, rz=0.0)


def apply_hanzo_pose(arm_obj, anim_name, f_idx, total_f):
    """
    Pose Hanzo Hattori for frame f_idx / total_f matching char1.png choreography!
    Returns vfx_spec dict for vfx_compositor.py.
    """
    reset_pose(arm_obj)
    set_ik_enabled(arm_obj, True)
    set_weapon_drawn(arm_obj, "char1", True, False)
    t = f_idx / max(1, total_f - 1) if total_f > 1 else 0.0
    cyc = f_idx / max(1, total_f)  # seamless loop phase [0..1)
    s2p = math.sin(cyc * 2.0 * math.pi)
    c2p = math.cos(cyc * 2.0 * math.pi)

    # Standard fighting-game 3/4 combat facing (+X screen right): Root Z = +78 deg!
    set_rot(arm_obj, "Root", rz=78.0)
    vfx = {"type": None, "airborne_height": 0.0}

    def shinobi_guard_arms(guard_lift=0.0, sword_back=True):
        # Iconic char1.png low coiled shinobi guard: Left arm extended forward (-Y via rz=-68), Right arm coiled back!
        set_rot(arm_obj, "UpperArm_L", rx=22.0 + guard_lift, ry=30.0, rz=-68.0)
        set_rot(arm_obj, "Forearm_L",  rx=35.0, ry=35.0, rz=-25.0)
        if sword_back:
            set_rot(arm_obj, "UpperArm_R", rx=10.0, ry=-35.0, rz=48.0)
            set_rot(arm_obj, "Forearm_R",  rx=20.0, ry=-40.0, rz=32.0)
            set_rot(arm_obj, "Weapon_Hand_R", rx=-35.0, ry=-20.0, rz=25.0)
        else:
            set_rot(arm_obj, "UpperArm_R", rx=18.0, ry=-30.0, rz=72.0)
            set_rot(arm_obj, "Forearm_R",  rx=22.0, ry=-25.0, rz=20.0)

    if anim_name == "selection":
        # Matches char1.png Selection: upright noble shinobi drawing & flourishing katana overhead!
        set_rot(arm_obj, "Root", rz=32.0)  # 3/4 front hero view!
        set_pelvis_root_space(arm_obj, dz=-0.02)
        set_foot_ik_world(arm_obj, "L", dx_fwd=0.04, dy_side=0.04)
        set_foot_ik_world(arm_obj, "R", dx_fwd=-0.04, dy_side=-0.04)
        flourish = math.sin(t * math.pi)
        set_rot(arm_obj, "Spine_01", rx=4.0, rz=-8.0 * flourish)
        set_rot(arm_obj, "Head", rx=3.0, rz=-18.0)
        set_rot(arm_obj, "UpperArm_L", rx=22.0, ry=-15.0, rz=35.0)
        set_rot(arm_obj, "Forearm_L", rx=58.0, rz=28.0)
        set_rot(arm_obj, "UpperArm_R", rx=-15.0 + 135.0 * flourish, ry=25.0, rz=-20.0 - 35.0 * flourish)
        set_rot(arm_obj, "Forearm_R", rx=32.0 + 38.0 * flourish, rz=-12.0)
        set_rot(arm_obj, "Weapon_Hand_R", rx=-35.0 + 85.0 * t, ry=15.0)
        set_scarf_wave(arm_obj, phase=t, lift=0.2 + 0.3 * flourish, wind=0.5)

    elif anim_name == "fighting_stance":
        # Exact char1.png Fighting Stance: deep athletic shinobi crouch, wide planted feet, rhythmic bob!
        bob = -0.22 - 0.032 * s2p
        set_pelvis_root_space(arm_obj, dz=bob, rx=16.0 + 3.0 * s2p, rz=-14.0)
        set_foot_ik_world(arm_obj, "L", dx_fwd=0.28, dy_side=0.06)   # Front foot planted flat Z=0!
        set_foot_ik_world(arm_obj, "R", dx_fwd=-0.30, dy_side=-0.06) # Back foot planted flat Z=0!
        set_rot(arm_obj, "Spine_01", rx=14.0 + 2.0 * s2p, rz=8.0)
        set_rot(arm_obj, "Chest", rx=8.0, rz=8.0)
        set_rot(arm_obj, "Head", rx=-18.0, rz=-4.0)
        shinobi_guard_arms(guard_lift=5.0 * c2p, sword_back=True)
        set_weapon_drawn(arm_obj, "char1", False)  # Sheathed on back in idle just like char1.png!
        set_scarf_wave(arm_obj, phase=cyc, lift=0.45 + 0.15 * s2p, wind=0.8)

    elif anim_name == "turning_around":
        yaw = 78.0 + 180.0 * t
        set_rot(arm_obj, "Root", rz=yaw)
        set_pelvis_root_space(arm_obj, dz=-0.20 - 0.10 * math.sin(t * math.pi), rx=15.0)
        set_foot_ik_world(arm_obj, "L", dx_fwd=0.18 * math.cos(t * math.pi), dy_side=0.05)
        set_foot_ik_world(arm_obj, "R", dx_fwd=-0.18 * math.cos(t * math.pi), dy_side=-0.05)
        set_rot(arm_obj, "Spine_01", rx=12.0)
        set_rot(arm_obj, "Head", rx=-10.0)
        shinobi_guard_arms(guard_lift=15.0 * math.sin(t * math.pi), sword_back=True)
        set_weapon_drawn(arm_obj, "char1", False)
        set_scarf_wave(arm_obj, phase=t, lift=0.8, wind=1.4, whip=1.2)

    elif anim_name in ("walking_forwards", "walking_backwards"):
        # Physically accurate IK foot-locked shinobi stalking walk (ZERO gliding!)
        direction = 1.0 if anim_name == "walking_forwards" else -1.0
        pL = cyc
        pR = (cyc + 0.5) % 1.0
        def step_coords(ph):
            if ph < 0.5:
                # Planted stance phase: smooth linear ground travel from +stride to -stride at EXACT Z=0!
                u = ph / 0.5
                return (0.28 - 0.56 * u) * direction, 0.0, 0.0
            else:
                # Swing clearance phase: lifted foot arcs cleanly forward!
                u = (ph - 0.5) / 0.5
                lift = math.sin(u * math.pi) * 0.15
                return (-0.28 + 0.56 * u) * direction, lift, -18.0 * math.sin(u * math.pi)
        fxL, fzL, fpL = step_coords(pL)
        fxR, fzR, fpR = step_coords(pR)
        bob = -0.18 - 0.035 * abs(math.sin(cyc * 2.0 * math.pi))
        set_pelvis_root_space(arm_obj, dz=bob, rx=16.0 if direction > 0 else 10.0, rz=-10.0 + 8.0 * s2p)
        set_foot_ik_world(arm_obj, "L", dx_fwd=fxL, dy_side=0.06, dz_lift=fzL, foot_pitch=fpL)
        set_foot_ik_world(arm_obj, "R", dx_fwd=fxR, dy_side=-0.06, dz_lift=fzR, foot_pitch=fpR)
        set_rot(arm_obj, "Spine_01", rx=14.0, rz=-6.0 * s2p)
        set_rot(arm_obj, "Head", rx=-16.0)
        shinobi_guard_arms(guard_lift=10.0 * s2p, sword_back=True)
        set_weapon_drawn(arm_obj, "char1", False)
        set_scarf_wave(arm_obj, phase=cyc, lift=0.75 if direction > 0 else 0.3, wind=1.3)

    elif anim_name == "running":
        # Aggressive horizontal-scarf shinobi sprint (exact char1.png Running silhouette!)
        pL, pR = cyc, (cyc + 0.5) % 1.0
        def run_foot(ph):
            ang = ph * 2.0 * math.pi
            return 0.42 * math.cos(ang), max(0.0, math.sin(ang)) * 0.28
        fxL, fzL = run_foot(pL)
        fxR, fzR = run_foot(pR)
        set_pelvis_root_space(arm_obj, dz=-0.22 + 0.07 * abs(s2p), rx=38.0, rz=-10.0)
        set_foot_ik_world(arm_obj, "L", dx_fwd=fxL, dy_side=0.05, dz_lift=fzL)
        set_foot_ik_world(arm_obj, "R", dx_fwd=fxR, dy_side=-0.05, dz_lift=fzR)
        set_rot(arm_obj, "Spine_01", rx=22.0)
        set_rot(arm_obj, "Head", rx=-36.0)
        set_rot(arm_obj, "UpperArm_L", rx=-35.0 + 55.0 * c2p, rz=22.0)
        set_rot(arm_obj, "Forearm_L", rx=68.0)
        set_rot(arm_obj, "UpperArm_R", rx=-35.0 - 55.0 * c2p, rz=-22.0)
        set_rot(arm_obj, "Forearm_R", rx=68.0)
        set_weapon_drawn(arm_obj, "char1", False)
        set_scarf_wave(arm_obj, phase=cyc, lift=2.6, wind=2.2)

    elif anim_name == "crouching_ducking":
        depth = math.sin(min(1.0, t * 1.4) * (math.pi * 0.5)) if t < 0.7 else 1.0 - (t - 0.7) * 1.5
        set_pelvis_root_space(arm_obj, dz=-0.22 - 0.34 * depth, rx=22.0 + 26.0 * depth, rz=-12.0)
        set_foot_ik_world(arm_obj, "L", dx_fwd=0.26, dy_side=0.08)
        set_foot_ik_world(arm_obj, "R", dx_fwd=-0.24, dy_side=-0.08)
        set_rot(arm_obj, "Spine_01", rx=18.0 + 14.0 * depth)
        set_rot(arm_obj, "Head", rx=-28.0 - 10.0 * depth)
        shinobi_guard_arms(guard_lift=-18.0 * depth, sword_back=True)
        set_weapon_drawn(arm_obj, "char1", False)
        set_scarf_wave(arm_obj, phase=t, lift=0.35 + 0.4 * depth, wind=0.8)

    elif anim_name == "jump_neutral":
        arc = math.sin(t * math.pi)
        vfx["airborne_height"] = arc * 0.85
        set_pelvis_root_space(arm_obj, dz=-0.18 + 0.52 * arc, rx=12.0 * (1.0 - arc))
        set_foot_ik_world(arm_obj, "L", dx_fwd=0.20, dy_side=0.06, dz_lift=0.45 * arc)
        set_foot_ik_world(arm_obj, "R", dx_fwd=-0.14, dy_side=-0.06, dz_lift=0.32 * arc)
        set_rot(arm_obj, "Spine_01", rx=12.0)
        set_rot(arm_obj, "Head", rx=-10.0)
        shinobi_guard_arms(guard_lift=30.0 * arc, sword_back=True)
        set_weapon_drawn(arm_obj, "char1", False)
        set_scarf_wave(arm_obj, phase=t, lift=3.2 * (0.3 + arc) if t > 0.4 else -0.5, wind=1.8)

    elif anim_name in ("jump_forwards", "jump_backwards"):
        # Iconic char1.png tucked aerial somersault flip!
        set_ik_enabled(arm_obj, False)
        arc = math.sin(t * math.pi)
        vfx["airborne_height"] = arc * 0.95
        sign = 1.0 if anim_name == "jump_forwards" else -1.0
        spin = 360.0 * t * sign
        set_pelvis_root_space(arm_obj, dz=-0.10 + 0.56 * arc, rx=spin)
        # Tight acrobatic tuck
        tuck = math.sin(t * math.pi)
        set_rot(arm_obj, "Spine_01", rx=28.0 * tuck)
        set_rot(arm_obj, "Thigh_L", rx=-95.0 * tuck)
        set_rot(arm_obj, "Shin_L", rx=105.0 * tuck)
        set_rot(arm_obj, "Thigh_R", rx=-80.0 * tuck)
        set_rot(arm_obj, "Shin_R", rx=95.0 * tuck)
        set_rot(arm_obj, "UpperArm_L", rx=45.0 * tuck, rz=25.0)
        set_rot(arm_obj, "Forearm_L", rx=85.0 * tuck)
        set_rot(arm_obj, "UpperArm_R", rx=45.0 * tuck, rz=-25.0)
        set_rot(arm_obj, "Forearm_R", rx=85.0 * tuck)
        set_weapon_drawn(arm_obj, "char1", False)
        set_scarf_wave(arm_obj, phase=t, lift=2.8, wind=2.4, whip=1.8 * sign)

    elif anim_name in ("forward_roll", "backdash_roll"):
        set_ik_enabled(arm_obj, False)
        sign = 1.0 if anim_name == "forward_roll" else -1.0
        roll_phase = min(1.0, t / 0.72)
        spin = 360.0 * roll_phase * sign if t < 0.72 else 0.0
        z_drop = -0.45 * math.sin(roll_phase * math.pi) if t < 0.72 else -0.22
        set_pelvis_root_space(arm_obj, dz=z_drop, rx=spin)
        tuck = math.sin(roll_phase * math.pi) if t < 0.72 else 0.25
        set_rot(arm_obj, "Spine_01", rx=35.0 * tuck)
        set_rot(arm_obj, "Thigh_L", rx=-100.0 * tuck)
        set_rot(arm_obj, "Shin_L", rx=110.0 * tuck)
        set_rot(arm_obj, "Thigh_R", rx=-88.0 * tuck)
        set_rot(arm_obj, "Shin_R", rx=102.0 * tuck)
        set_rot(arm_obj, "UpperArm_L", rx=55.0 * tuck, rz=25.0)
        set_rot(arm_obj, "UpperArm_R", rx=55.0 * tuck, rz=-25.0)
        set_weapon_drawn(arm_obj, "char1", False)
        set_scarf_wave(arm_obj, phase=t, lift=2.2, wind=2.0, whip=1.5 * sign)

    elif anim_name == "light_slash_standing":
        # Quick horizontal flash draw katana cut + blazing golden razor streak!
        swing = max(0.0, min(1.0, (t - 0.18) / 0.42))
        lunge = math.sin(min(1.0, t * 1.25) * math.pi)
        set_pelvis_root_space(arm_obj, dx_fwd=0.14 * lunge, dz=-0.24 - 0.06 * lunge, rx=18.0, rz=-28.0 + 78.0 * swing)
        set_foot_ik_world(arm_obj, "L", dx_fwd=0.36, dy_side=0.06)
        set_foot_ik_world(arm_obj, "R", dx_fwd=-0.32, dy_side=-0.06)
        set_rot(arm_obj, "Spine_01", rx=14.0, rz=-24.0 + 62.0 * swing)
        set_rot(arm_obj, "Head", rx=-18.0, rz=15.0 - 35.0 * swing)
        set_rot(arm_obj, "UpperArm_R", rx=82.0, ry=15.0, rz=-75.0 + 135.0 * swing)
        set_rot(arm_obj, "Forearm_R", rx=18.0, rz=-12.0)
        set_rot(arm_obj, "Weapon_Hand_R", rx=5.0, ry=-12.0, rz=-20.0 + 45.0 * swing)
        set_rot(arm_obj, "UpperArm_L", rx=30.0, rz=45.0)
        set_rot(arm_obj, "Forearm_L", rx=65.0)
        set_scarf_wave(arm_obj, phase=t, lift=1.5 * lunge + 0.5, wind=1.6, whip=1.2)
        if 0.22 <= t <= 0.68:
            vfx = {"type": "hanzo_slash", "rx": 148, "ry": 44, "a0": -38, "a1": 28, "thick": 28,
                   "cx": 295, "cy": 275, "airborne_height": 0.0}

    elif anim_name == "light_slash_crouching":
        swing = max(0.0, min(1.0, (t - 0.18) / 0.45))
        set_pelvis_root_space(arm_obj, dx_fwd=0.12 * swing, dz=-0.52, rx=34.0, rz=-20.0 + 65.0 * swing)
        set_foot_ik_world(arm_obj, "L", dx_fwd=0.34, dy_side=0.08)
        set_foot_ik_world(arm_obj, "R", dx_fwd=-0.28, dy_side=-0.08)
        set_rot(arm_obj, "Spine_01", rx=22.0, rz=-18.0 + 52.0 * swing)
        set_rot(arm_obj, "Head", rx=-36.0)
        set_rot(arm_obj, "UpperArm_R", rx=72.0, rz=-75.0 + 140.0 * swing)
        set_rot(arm_obj, "Forearm_R", rx=14.0)
        set_rot(arm_obj, "UpperArm_L", rx=24.0, rz=42.0)
        set_scarf_wave(arm_obj, phase=t, lift=1.2, wind=1.5)
        if 0.22 <= t <= 0.72:
            vfx = {"type": "hanzo_slash", "rx": 145, "ry": 36, "a0": -28, "a1": 25, "thick": 26,
                   "cx": 305, "cy": 388, "airborne_height": 0.0}

    elif anim_name == "light_slash_jumping":
        arc = math.sin(t * math.pi)
        swing = max(0.0, min(1.0, (t - 0.18) / 0.48))
        vfx["airborne_height"] = 0.75 * arc + 0.15
        set_pelvis_root_space(arm_obj, dz=0.22 + 0.24 * arc, rx=16.0, rz=-25.0 + 75.0 * swing)
        set_foot_ik_world(arm_obj, "L", dx_fwd=0.22, dy_side=0.06, dz_lift=0.52)
        set_foot_ik_world(arm_obj, "R", dx_fwd=-0.16, dy_side=-0.06, dz_lift=0.38)
        set_rot(arm_obj, "Spine_01", rx=14.0, rz=-20.0 + 55.0 * swing)
        set_rot(arm_obj, "UpperArm_R", rx=125.0 - 110.0 * swing, rz=-35.0 + 60.0 * swing)
        set_rot(arm_obj, "Forearm_R", rx=20.0)
        set_rot(arm_obj, "UpperArm_L", rx=35.0, rz=42.0)
        set_scarf_wave(arm_obj, phase=t, lift=2.5, wind=2.0)
        if 0.22 <= t <= 0.75:
            vfx = {"type": "hanzo_slash", "rx": 136, "ry": 115, "a0": -85, "a1": 70, "thick": 32,
                   "cx": 295, "cy": 235, "airborne_height": vfx["airborne_height"]}

    elif anim_name == "medium_slash_standing":
        # Wide sweeping full-body crescent katana slash (matches char1.png Medium Slash!)
        swing = max(0.0, min(1.0, (t - 0.20) / 0.45))
        lunge = math.sin(min(1.0, t * 1.15) * math.pi)
        set_pelvis_root_space(arm_obj, dx_fwd=0.18 * lunge, dz=-0.26 - 0.08 * lunge, rx=20.0, rz=-48.0 + 115.0 * swing)
        set_foot_ik_world(arm_obj, "L", dx_fwd=0.40, dy_side=0.07)
        set_foot_ik_world(arm_obj, "R", dx_fwd=-0.34, dy_side=-0.07)
        set_rot(arm_obj, "Spine_01", rx=16.0, rz=-32.0 + 82.0 * swing)
        set_rot(arm_obj, "Chest", rx=10.0, rz=-18.0 + 48.0 * swing)
        set_rot(arm_obj, "Head", rx=-22.0, rz=24.0 - 52.0 * swing)
        set_rot(arm_obj, "UpperArm_R", rx=25.0, ry=-55.0 + 110.0 * swing, rz=72.0 - 45.0 * swing)
        set_rot(arm_obj, "Forearm_R", rx=18.0)
        set_rot(arm_obj, "Weapon_Hand_R", rx=-55.0 + 40.0 * swing, ry=-15.0, rz=10.0)
        set_rot(arm_obj, "UpperArm_L", rx=42.0, rz=55.0)
        set_rot(arm_obj, "Forearm_L", rx=72.0)
        set_scarf_wave(arm_obj, phase=t, lift=1.8, wind=2.0, whip=1.8)
        if 0.25 <= t <= 0.72:
            vfx = {"type": "hanzo_slash", "rx": 156, "ry": 132, "a0": -118, "a1": 62, "thick": 38,
                   "cx": 288, "cy": 265, "airborne_height": 0.0}

    elif anim_name == "hard_slash_standing":
        # Massive overhead two-handed spinning cleaving Hard Slash + glowing crimson-gold shockwave!
        windup = min(1.0, t / 0.28)
        cleave = max(0.0, min(1.0, (t - 0.28) / 0.36))
        set_pelvis_root_space(arm_obj, dx_fwd=-0.08 * windup + 0.32 * cleave, dz=-0.22 - 0.16 * cleave, rx=12.0 + 26.0 * cleave, rz=-35.0 + 95.0 * cleave)
        set_foot_ik_world(arm_obj, "L", dx_fwd=0.44 * max(0.55, cleave), dy_side=0.08)
        set_foot_ik_world(arm_obj, "R", dx_fwd=-0.36, dy_side=-0.08)
        set_rot(arm_obj, "Spine_01", rx=-12.0 * windup + 34.0 * cleave, rz=-25.0 + 70.0 * cleave)
        set_rot(arm_obj, "Head", rx=-15.0)
        set_rot(arm_obj, "UpperArm_R", rx=165.0 * windup - 168.0 * cleave, ry=10.0, rz=-20.0 + 55.0 * cleave)
        set_rot(arm_obj, "Forearm_R", rx=25.0 * (1.0 - cleave * 0.6))
        set_rot(arm_obj, "UpperArm_L", rx=152.0 * windup - 140.0 * cleave, rz=24.0)
        set_rot(arm_obj, "Forearm_L", rx=38.0)
        set_rot(arm_obj, "Weapon_Hand_R", rx=-20.0 + 62.0 * cleave)
        set_scarf_wave(arm_obj, phase=t, lift=2.5, wind=2.4, whip=2.2)
        if 0.30 <= t <= 0.78:
            vfx = {"type": "hanzo_slash", "rx": 172, "ry": 158, "a0": -135, "a1": 72, "thick": 48,
                   "cx": 278, "cy": 258, "outer": (245, 32, 18), "mid": (255, 178, 30), "airborne_height": 0.0}

    elif anim_name == "kicks_standing_crouching":
        # Explosive shinobi high kick (first half) -> sweeping low kick (second half)
        set_weapon_drawn(arm_obj, "char1", False)
        if t < 0.55:
            u = t / 0.55
            k = math.sin(u * math.pi)
            set_pelvis_root_space(arm_obj, dz=-0.16, rx=-14.0 * k, rz=-25.0 + 45.0 * k)
            set_foot_ik_world(arm_obj, "R", dx_fwd=-0.08, dy_side=-0.04)  # Support foot LOCKED to Z=0!
            set_foot_ik_world(arm_obj, "L", dx_fwd=0.22 + 0.54 * k, dy_side=0.06, dz_lift=0.78 * k)
            set_rot(arm_obj, "Spine_01", rx=-10.0 * k)
            shinobi_guard_arms(guard_lift=20.0 * k, sword_back=True)
            if 0.25 <= u <= 0.75:
                vfx = {"type": "hanzo_slash", "rx": 115, "ry": 85, "a0": -65, "a1": 35, "thick": 24,
                       "cx": 288, "cy": 255, "outer": (255, 95, 25), "mid": (255, 220, 90)}
        else:
            u = (t - 0.55) / 0.45
            k = math.sin(u * math.pi)
            set_pelvis_root_space(arm_obj, dz=-0.52, rx=28.0, rz=25.0 * k)
            set_foot_ik_world(arm_obj, "R", dx_fwd=-0.14, dy_side=-0.06)
            set_foot_ik_world(arm_obj, "L", dx_fwd=0.22 + 0.56 * k, dy_side=0.08, dz_lift=0.14 * k)
            set_rot(arm_obj, "Spine_01", rx=18.0)
            shinobi_guard_arms(guard_lift=-15.0, sword_back=True)
        set_scarf_wave(arm_obj, phase=t, lift=1.6, wind=1.8)

    elif anim_name == "grab_throw":
        set_weapon_drawn(arm_obj, "char1", False)
        u = math.sin(t * math.pi)
        set_pelvis_root_space(arm_obj, dx_fwd=0.18 * u, dz=-0.24 - 0.10 * u, rx=22.0 + 18.0 * u, rz=-25.0 + 85.0 * t)
        set_foot_ik_world(arm_obj, "L", dx_fwd=0.34, dy_side=0.07)
        set_foot_ik_world(arm_obj, "R", dx_fwd=-0.30, dy_side=-0.07)
        set_rot(arm_obj, "Spine_01", rx=18.0, rz=45.0 * u)
        set_rot(arm_obj, "UpperArm_L", rx=85.0 * u + 25.0, rz=22.0)
        set_rot(arm_obj, "Forearm_L", rx=38.0)
        set_rot(arm_obj, "UpperArm_R", rx=85.0 * u + 25.0, rz=-22.0)
        set_rot(arm_obj, "Forearm_R", rx=38.0)
        set_scarf_wave(arm_obj, phase=t, lift=1.8, wind=1.6)

    elif anim_name == "block_clash":
        recoil = math.sin(t * math.pi)
        set_pelvis_root_space(arm_obj, dx_fwd=-0.10 * recoil, dz=-0.25, rx=14.0 - 10.0 * recoil, rz=-18.0)
        set_foot_ik_world(arm_obj, "L", dx_fwd=0.30, dy_side=0.07)
        set_foot_ik_world(arm_obj, "R", dx_fwd=-0.32, dy_side=-0.07)
        set_rot(arm_obj, "Spine_01", rx=8.0 - 12.0 * recoil)
        set_rot(arm_obj, "Head", rx=-10.0)
        # Vertical katana cross-guard parry!
        set_rot(arm_obj, "UpperArm_R", rx=82.0, rz=12.0)
        set_rot(arm_obj, "Forearm_R", rx=72.0, rz=24.0)
        set_rot(arm_obj, "Weapon_Hand_R", rx=58.0, ry=25.0)
        set_rot(arm_obj, "UpperArm_L", rx=76.0, rz=-12.0)
        set_rot(arm_obj, "Forearm_L", rx=78.0, rz=-20.0)
        set_scarf_wave(arm_obj, phase=t, lift=1.2 * recoil + 0.4, wind=1.5)
        if 0.2 <= t <= 0.72:
            vfx = {"type": "clash_spark", "phase": t, "airborne_height": 0.0}

    elif anim_name == "special_bakuen_ryuu":
        # Iconic Hanzo Baku'en Ryuu: ninja hand-seal -> ground strike -> towering crimson-gold Flame Dragon Pillar!
        set_weapon_drawn(arm_obj, "char1", False)
        cast = max(0.0, min(1.0, (t - 0.25) / 0.30))
        set_pelvis_root_space(arm_obj, dx_fwd=-0.26 + 0.08 * cast, dz=-0.24 - 0.14 * cast, rx=18.0 + 18.0 * cast, rz=-10.0 + 22.0 * cast)
        set_foot_ik_world(arm_obj, "L", dx_fwd=0.06, dy_side=0.07)
        set_foot_ik_world(arm_obj, "R", dx_fwd=-0.52, dy_side=-0.07)
        set_rot(arm_obj, "Spine_01", rx=14.0 + 16.0 * cast)
        set_rot(arm_obj, "Head", rx=-16.0)
        # Ninja Kuji-in seal -> thrust palms forward!
        set_rot(arm_obj, "UpperArm_L", rx=62.0 + 30.0 * cast, rz=12.0 * (1.0 - cast))
        set_rot(arm_obj, "Forearm_L", rx=78.0 * (1.0 - cast) + 12.0)
        set_rot(arm_obj, "UpperArm_R", rx=62.0 + 30.0 * cast, rz=-12.0 * (1.0 - cast))
        set_rot(arm_obj, "Forearm_R", rx=78.0 * (1.0 - cast) + 12.0)
        set_scarf_wave(arm_obj, phase=t, lift=2.6 * cast + 0.6, wind=2.6)
        if t >= 0.26:
            p_fl = (t - 0.26) / 0.74
            vfx = {"type": "hanzo_flame_pillar", "phase": p_fl, "cx": 385,
                   "height": int(140 + 290 * math.sin(min(1.0, p_fl * 1.15) * math.pi)),
                   "width": int(78 + 42 * math.sin(p_fl * math.pi)), "airborne_height": 0.0}

    elif anim_name == "special_shizune_shuriken":
        # Shizune smoke-seal teleport + triple kunai/shuriken throw!
        set_weapon_drawn(arm_obj, "char1", False)
        throw = max(0.0, min(1.0, (t - 0.42) / 0.35))
        set_pelvis_root_space(arm_obj, dz=-0.20, rx=16.0, rz=-25.0 + 70.0 * throw)
        set_foot_ik_world(arm_obj, "L", dx_fwd=0.30, dy_side=0.06)
        set_foot_ik_world(arm_obj, "R", dx_fwd=-0.28, dy_side=-0.06)
        set_rot(arm_obj, "Spine_01", rx=12.0, rz=-18.0 + 48.0 * throw)
        set_rot(arm_obj, "UpperArm_R", rx=58.0 + 48.0 * throw, rz=-55.0 + 110.0 * throw)
        set_rot(arm_obj, "Forearm_R", rx=65.0 * (1.0 - throw) + 10.0)
        set_rot(arm_obj, "UpperArm_L", rx=58.0, rz=24.0)
        set_rot(arm_obj, "Forearm_L", rx=78.0)
        set_scarf_wave(arm_obj, phase=t, lift=2.0, wind=2.2)
        vfx = {"type": "hanzo_smoke_shuriken", "phase": t, "shuriken": (t >= 0.44), "airborne_height": 0.0}

    elif anim_name == "super_weapon_flipping":
        # Ultimate Shinobi Inferno: spinning double katana flash + colossal blazing flame nova!
        spin_p = min(1.0, t / 0.55)
        boom_p = max(0.0, (t - 0.45) / 0.55)
        set_pelvis_root_space(arm_obj, dx_fwd=-0.24 + 0.16 * math.sin(t * math.pi), dz=-0.24 - 0.10 * math.sin(spin_p * math.pi),
                              rx=18.0, rz=-45.0 + 360.0 * spin_p)
        set_foot_ik_world(arm_obj, "L", dx_fwd=0.40, dy_side=0.08)
        set_foot_ik_world(arm_obj, "R", dx_fwd=-0.34, dy_side=-0.08)
        set_rot(arm_obj, "Spine_01", rx=20.0)
        set_rot(arm_obj, "UpperArm_R", rx=115.0 - 95.0 * spin_p, rz=-45.0 + 115.0 * spin_p)
        set_rot(arm_obj, "Forearm_R", rx=15.0)
        set_rot(arm_obj, "UpperArm_L", rx=85.0, rz=45.0)
        set_scarf_wave(arm_obj, phase=t * 2.0, lift=3.0, wind=3.0, whip=2.5)
        if t < 0.52:
            vfx = {"type": "hanzo_slash", "rx": 182, "ry": 152, "a0": -160 + t * 240, "a1": 85 + t * 180,
                   "thick": 52, "cx": 270, "cy": 262, "outer": (255, 25, 10), "mid": (255, 195, 35)}
        else:
            vfx = {"type": "hanzo_flame_pillar", "phase": boom_p, "cx": 378,
                   "height": int(260 + 190 * math.sin(boom_p * math.pi)), "width": 145}

    elif anim_name == "hitstun_knockdown_ko":
        set_weapon_drawn(arm_obj, "char1", False)
        if t < 0.35:
            # Hitstun stagger recoil
            u = t / 0.35
            r = math.sin(u * math.pi)
            set_pelvis_root_space(arm_obj, dx_fwd=-0.16 * r, dz=-0.20, rx=-22.0 * r, rz=-15.0)
            set_foot_ik_world(arm_obj, "L", dx_fwd=0.24, dy_side=0.06)
            set_foot_ik_world(arm_obj, "R", dx_fwd=-0.28, dy_side=-0.06)
            set_rot(arm_obj, "Spine_01", rx=-26.0 * r)
            set_rot(arm_obj, "Head", rx=-32.0 * r)
            set_rot(arm_obj, "UpperArm_L", rx=45.0 * r, rz=65.0)
            set_rot(arm_obj, "UpperArm_R", rx=45.0 * r, rz=-65.0)
        else:
            # Knocked flying -> flat ground collapse -> kip-up!
            set_ik_enabled(arm_obj, False)
            u = (t - 0.35) / 0.65
            fall = min(1.0, u / 0.55)
            back_ang = -86.0 * fall if u < 0.78 else -86.0 * (1.0 - (u - 0.78) / 0.22)
            z_h = -0.68 * fall if u < 0.78 else -0.68 * (1.0 - (u - 0.78) / 0.22) - 0.16
            set_pelvis_root_space(arm_obj, dx_fwd=-0.18 * fall, dz=z_h, rx=back_ang)
            set_rot(arm_obj, "Thigh_L", rx=-25.0 * fall)
            set_rot(arm_obj, "Shin_L", rx=32.0 * fall)
            set_rot(arm_obj, "UpperArm_L", rx=-40.0 * fall, rz=55.0)
            set_rot(arm_obj, "UpperArm_R", rx=-40.0 * fall, rz=-55.0)
        set_scarf_wave(arm_obj, phase=t, lift=1.5, wind=1.6)

    elif anim_name == "victory_taunt":
        # Heroic upright shinobi victory pose: arms raised -> crossed clan seal + flame aura!
        set_rot(arm_obj, "Root", rz=28.0)
        u = min(1.0, t / 0.55)
        set_pelvis_root_space(arm_obj, dz=-0.04, rx=0.0)
        set_foot_ik_world(arm_obj, "L", dx_fwd=0.05, dy_side=0.06)
        set_foot_ik_world(arm_obj, "R", dx_fwd=-0.05, dy_side=-0.06)
        set_rot(arm_obj, "Spine_01", rx=-4.0 * u)
        set_rot(arm_obj, "Head", rx=4.0, rz=-16.0)
        set_rot(arm_obj, "UpperArm_L", rx=125.0 * math.sin(u * math.pi * 0.5), rz=35.0 - 45.0 * max(0.0, t - 0.55))
        set_rot(arm_obj, "Forearm_L", rx=58.0 + 45.0 * max(0.0, t - 0.55))
        set_rot(arm_obj, "UpperArm_R", rx=125.0 * math.sin(u * math.pi * 0.5), rz=-35.0 + 45.0 * max(0.0, t - 0.55))
        set_rot(arm_obj, "Forearm_R", rx=58.0 + 45.0 * max(0.0, t - 0.55))
        set_weapon_drawn(arm_obj, "char1", False)
        set_scarf_wave(arm_obj, phase=t, lift=1.8, wind=2.2)
        if t >= 0.45:
            vfx = {"type": "hanzo_flame_pillar", "phase": (t - 0.45) / 0.55, "cx": 256, "height": 290, "width": 120}

    return vfx


def apply_charlotte_pose(arm_obj, anim_name, f_idx, total_f):
    """
    Pose Charlotte for frame f_idx / total_f matching char2.png aristocratic fencing choreography!
    Returns vfx_spec dict for vfx_compositor.py.
    """
    reset_pose(arm_obj)
    set_ik_enabled(arm_obj, True)
    set_weapon_drawn(arm_obj, "char2", True, False)
    t = f_idx / max(1, total_f - 1) if total_f > 1 else 0.0
    cyc = f_idx / max(1, total_f)
    s2p = math.sin(cyc * 2.0 * math.pi)
    c2p = math.cos(cyc * 2.0 * math.pi)

    # Classic fighting-game 3/4 side fencing angle (+X screen right): Root Z = +76 deg!
    set_rot(arm_obj, "Root", rz=76.0)
    vfx = {"type": None, "airborne_height": 0.0}

    def fencing_en_garde_arms(bob_deg=0.0, rapier_elev=16.0):
        # Iconic char2.png Charlotte signature silhouette:
        # Left arm lifted HIGH & ARCHED behind head (ry=-122 + forearm curve);
        # Right arm extended forward (rz=+72, ry=-26) holding gleaming basket-hilted rapier toward opponent!
        set_rot(arm_obj, "UpperArm_L", rx=-12.0, ry=-122.0 - bob_deg, rz=26.0)
        set_rot(arm_obj, "Forearm_L",  rx=18.0, ry=-58.0, rz=15.0)
        set_rot(arm_obj, "UpperArm_R", rx=8.0, ry=42.0 + bob_deg * 0.4, rz=72.0)
        set_rot(arm_obj, "Forearm_R",  rx=6.0, ry=18.0, rz=12.0)
        set_rot(arm_obj, "Weapon_Hand_R", rx=12.0, ry=18.0, rz=-62.0)

    if anim_name == "selection":
        # Exact char2.png Selection: upright regal stance + elegant rapier salute over her head!
        set_rot(arm_obj, "Root", rz=28.0)
        set_pelvis_root_space(arm_obj, dz=-0.01)
        set_foot_ik_world(arm_obj, "L", dx_fwd=0.05, dy_side=0.03)
        set_foot_ik_world(arm_obj, "R", dx_fwd=-0.05, dy_side=-0.03)
        salute = math.sin(t * math.pi)
        set_rot(arm_obj, "Head", rx=2.0, rz=-15.0)
        set_rot(arm_obj, "UpperArm_L", rx=12.0, rz=18.0)
        set_rot(arm_obj, "Forearm_L", rx=35.0, rz=20.0)
        set_rot(arm_obj, "UpperArm_R", rx=15.0 + 135.0 * salute, rz=-12.0 - 25.0 * salute)
        set_rot(arm_obj, "Forearm_R", rx=24.0 + 48.0 * salute)
        set_rot(arm_obj, "Weapon_Hand_R", rx=-30.0 + 95.0 * salute)
        set_charlotte_secondary(arm_obj, phase=t, hair_lift=0.25 * salute, skirt_flare=0.15)

    elif anim_name == "fighting_stance":
        # Iconic char2.png Fighting Stance: poised fencing en garde, subtle aristocratic breathing!
        bob = -0.14 - 0.025 * s2p
        set_pelvis_root_space(arm_obj, dz=bob, rx=6.0, rz=-22.0)
        set_foot_ik_world(arm_obj, "L", dx_fwd=-0.24, dy_side=-0.04)  # Rear foot planted Z=0!
        set_foot_ik_world(arm_obj, "R", dx_fwd=0.26, dy_side=0.04)    # Lead right foot planted Z=0!
        set_rot(arm_obj, "Spine_01", rx=4.0, rz=10.0)
        set_rot(arm_obj, "Chest", rx=2.0, rz=12.0)
        set_rot(arm_obj, "Head", rx=-4.0, rz=-8.0)
        fencing_en_garde_arms(bob_deg=6.0 * c2p, rapier_elev=18.0 + 5.0 * s2p)
        set_charlotte_secondary(arm_obj, phase=cyc, hair_lift=0.25 + 0.12 * s2p, skirt_flare=0.55)

    elif anim_name == "turning_around":
        set_rot(arm_obj, "Root", rz=76.0 + 180.0 * t)
        set_pelvis_root_space(arm_obj, dz=-0.16 - 0.08 * math.sin(t * math.pi))
        set_foot_ik_world(arm_obj, "L", dx_fwd=-0.16 * math.cos(t * math.pi), dy_side=-0.04)
        set_foot_ik_world(arm_obj, "R", dx_fwd=0.16 * math.cos(t * math.pi), dy_side=0.04)
        fencing_en_garde_arms(bob_deg=12.0 * math.sin(t * math.pi), rapier_elev=32.0)
        set_charlotte_secondary(arm_obj, phase=t, hair_lift=0.85, skirt_flare=0.85)

    elif anim_name in ("walking_forwards", "walking_backwards"):
        # Authentic IK foot-locked European fencing advance & retreat (ZERO gliding feet!)
        d = 1.0 if anim_name == "walking_forwards" else -1.0
        pR = cyc
        pL = (cyc + 0.5) % 1.0
        def fence_step(ph, base_x):
            if ph < 0.5:
                u = ph / 0.5
                return base_x + (0.18 - 0.36 * u) * d, 0.0
            else:
                u = (ph - 0.5) / 0.5
                return base_x + (-0.18 + 0.36 * u) * d, math.sin(u * math.pi) * 0.13
        fxR, fzR = fence_step(pR, 0.22)
        fxL, fzL = fence_step(pL, -0.22)
        bob = -0.14 - 0.028 * abs(s2p)
        set_pelvis_root_space(arm_obj, dz=bob, rx=6.0, rz=-20.0 + 6.0 * s2p)
        set_foot_ik_world(arm_obj, "R", dx_fwd=fxR, dy_side=0.04, dz_lift=fzR)
        set_foot_ik_world(arm_obj, "L", dx_fwd=fxL, dy_side=-0.04, dz_lift=fzL)
        set_rot(arm_obj, "Spine_01", rx=4.0, rz=10.0)
        set_rot(arm_obj, "Head", rx=-4.0, rz=-6.0)
        fencing_en_garde_arms(bob_deg=8.0 * s2p, rapier_elev=20.0)
        set_charlotte_secondary(arm_obj, phase=cyc, hair_lift=0.45, skirt_flare=0.72)

    elif anim_name == "running":
        pL, pR = cyc, (cyc + 0.5) % 1.0
        fxL, fzL = 0.38 * math.cos(pL * 2 * math.pi), max(0.0, math.sin(pL * 2 * math.pi)) * 0.24
        fxR, fzR = 0.38 * math.cos(pR * 2 * math.pi), max(0.0, math.sin(pR * 2 * math.pi)) * 0.24
        set_pelvis_root_space(arm_obj, dz=-0.16 + 0.06 * abs(s2p), rx=26.0, rz=-14.0)
        set_foot_ik_world(arm_obj, "L", dx_fwd=fxL, dy_side=0.05, dz_lift=fzL)
        set_foot_ik_world(arm_obj, "R", dx_fwd=fxR, dy_side=-0.05, dz_lift=fzR)
        set_rot(arm_obj, "Spine_01", rx=14.0)
        set_rot(arm_obj, "Head", rx=-26.0)
        set_rot(arm_obj, "UpperArm_L", rx=-20.0 + 40.0 * c2p, rz=45.0)
        set_rot(arm_obj, "Forearm_L", rx=45.0)
        set_rot(arm_obj, "UpperArm_R", rx=25.0, rz=-35.0)
        set_rot(arm_obj, "Forearm_R", rx=22.0)
        set_rot(arm_obj, "Weapon_Hand_R", rx=-22.0)
        set_charlotte_secondary(arm_obj, phase=cyc, hair_lift=1.8, skirt_flare=1.2, lean_fwd=1.0)

    elif anim_name == "crouching_ducking":
        depth = math.sin(min(1.0, t * 1.35) * math.pi * 0.5) if t < 0.72 else 1.0 - (t - 0.72) * 1.4
        set_pelvis_root_space(arm_obj, dz=-0.16 - 0.34 * depth, rx=16.0 + 18.0 * depth, rz=-18.0)
        set_foot_ik_world(arm_obj, "R", dx_fwd=0.28, dy_side=0.05)
        set_foot_ik_world(arm_obj, "L", dx_fwd=-0.24, dy_side=-0.05)
        set_rot(arm_obj, "Spine_01", rx=12.0 + 10.0 * depth)
        set_rot(arm_obj, "Head", rx=-22.0 * depth)
        fencing_en_garde_arms(bob_deg=-15.0 * depth, rapier_elev=4.0)
        set_charlotte_secondary(arm_obj, phase=t, hair_lift=0.35, skirt_flare=1.35 * depth)

    elif anim_name in ("jump_neutral", "jump_forwards", "jump_backwards"):
        arc = math.sin(t * math.pi)
        vfx["airborne_height"] = arc * 0.90
        lean = 16.0 if anim_name == "jump_forwards" else (-14.0 if anim_name == "jump_backwards" else 4.0)
        set_pelvis_root_space(arm_obj, dz=-0.10 + 0.52 * arc, rx=lean * arc, rz=-18.0)
        set_foot_ik_world(arm_obj, "R", dx_fwd=0.22, dy_side=0.05, dz_lift=0.46 * arc)
        set_foot_ik_world(arm_obj, "L", dx_fwd=-0.18, dy_side=-0.05, dz_lift=0.28 * arc)
        set_rot(arm_obj, "Spine_01", rx=6.0)
        fencing_en_garde_arms(bob_deg=24.0 * arc, rapier_elev=-12.0 + 28.0 * arc)
        set_charlotte_secondary(arm_obj, phase=t, hair_lift=2.0 * arc + 0.3, skirt_flare=1.25 * arc + 0.4)

    elif anim_name == "ground_roll":
        set_ik_enabled(arm_obj, False)
        rp = min(1.0, t / 0.72)
        spin = 360.0 * rp if t < 0.72 else 0.0
        set_pelvis_root_space(arm_obj, dz=-0.42 * math.sin(rp * math.pi) if t < 0.72 else -0.15, rx=spin)
        tuck = math.sin(rp * math.pi) if t < 0.72 else 0.2
        set_rot(arm_obj, "Spine_01", rx=32.0 * tuck)
        set_rot(arm_obj, "Thigh_L", rx=-92.0 * tuck)
        set_rot(arm_obj, "Shin_L", rx=104.0 * tuck)
        set_rot(arm_obj, "Thigh_R", rx=-84.0 * tuck)
        set_rot(arm_obj, "Shin_R", rx=98.0 * tuck)
        set_rot(arm_obj, "UpperArm_R", rx=50.0, rz=-25.0)
        set_rot(arm_obj, "UpperArm_L", rx=50.0, rz=25.0)
        set_charlotte_secondary(arm_obj, phase=t, hair_lift=2.2, skirt_flare=1.2)

    elif anim_name == "light_thrust_standing":
        # Classic char2.png crisp linear fencing lunge thrust + golden lance beam!
        lunge = math.sin(min(1.0, max(0.0, (t - 0.14) / 0.62)) * math.pi)
        set_pelvis_root_space(arm_obj, dx_fwd=0.24 * lunge, dz=-0.16 - 0.14 * lunge, rx=14.0 * lunge, rz=-24.0 + 38.0 * lunge)
        set_foot_ik_world(arm_obj, "R", dx_fwd=0.30 + 0.26 * lunge, dy_side=0.04)
        set_foot_ik_world(arm_obj, "L", dx_fwd=-0.30, dy_side=-0.04)
        set_rot(arm_obj, "Spine_01", rx=10.0 * lunge, rz=18.0 * lunge)
        set_rot(arm_obj, "Head", rx=-8.0 * lunge, rz=-12.0 * lunge)
        # Right arm snaps arrow-straight horizontal forward (-Y via rz=+86, ry=-32); Left arm sweeps elegantly back!
        set_rot(arm_obj, "UpperArm_R", rx=2.0, ry=58.0, rz=84.0)
        set_rot(arm_obj, "Forearm_R", rx=2.0, ry=6.0 * (1.0 - lunge), rz=4.0)
        set_rot(arm_obj, "Weapon_Hand_R", rx=4.0, ry=28.0, rz=-82.0)
        set_rot(arm_obj, "UpperArm_L", rx=-18.0, ry=-58.0 + 42.0 * lunge, rz=78.0)
        set_rot(arm_obj, "Forearm_L", rx=10.0, ry=-25.0 * (1.0 - lunge), rz=12.0)
        set_charlotte_secondary(arm_obj, phase=t, hair_lift=1.4 * lunge + 0.3, skirt_flare=1.35 * lunge + 0.5)
        if 0.24 <= t <= 0.72:
            vfx = {"type": "charlotte_thrust", "ext_x": 108, "ext_y": 0, "thick": 24,
                   "outer": (255, 190, 30), "mid": (255, 240, 120)}

    elif anim_name == "light_thrust_crouching":
        lunge = math.sin(min(1.0, max(0.0, (t - 0.14) / 0.65)) * math.pi)
        set_pelvis_root_space(arm_obj, dx_fwd=0.20 * lunge, dz=-0.48, rx=26.0, rz=-18.0 + 32.0 * lunge)
        set_foot_ik_world(arm_obj, "R", dx_fwd=0.38, dy_side=0.05)
        set_foot_ik_world(arm_obj, "L", dx_fwd=-0.28, dy_side=-0.05)
        set_rot(arm_obj, "Spine_01", rx=14.0)
        set_rot(arm_obj, "Head", rx=-20.0)
        set_rot(arm_obj, "UpperArm_R", rx=80.0, rz=8.0 * lunge)
        set_rot(arm_obj, "Forearm_R", rx=18.0 * (1.0 - lunge))
        set_rot(arm_obj, "Weapon_Hand_R", rx=4.0)
        set_rot(arm_obj, "UpperArm_L", rx=-32.0, rz=90.0)
        set_charlotte_secondary(arm_obj, phase=t, hair_lift=1.0, skirt_flare=1.45)
        if 0.22 <= t <= 0.74:
            vfx = {"type": "charlotte_thrust", "ext_x": 105, "ext_y": 4, "thick": 22,
                   "outer": (255, 195, 35), "mid": (255, 244, 130)}

    elif anim_name == "light_thrust_jumping":
        arc = math.sin(t * math.pi)
        lunge = math.sin(min(1.0, max(0.0, (t - 0.14) / 0.65)) * math.pi)
        vfx["airborne_height"] = 0.72 * arc + 0.15
        set_pelvis_root_space(arm_obj, dz=0.20 + 0.24 * arc, rx=18.0 * lunge, rz=-20.0 + 30.0 * lunge)
        set_foot_ik_world(arm_obj, "R", dx_fwd=0.20, dy_side=0.05, dz_lift=0.45)
        set_foot_ik_world(arm_obj, "L", dx_fwd=-0.18, dy_side=-0.05, dz_lift=0.28)
        set_rot(arm_obj, "UpperArm_R", rx=52.0, rz=8.0 * lunge)
        set_rot(arm_obj, "Forearm_R", rx=10.0 * (1.0 - lunge))
        set_rot(arm_obj, "Weapon_Hand_R", rx=-22.0)
        set_rot(arm_obj, "UpperArm_L", rx=-24.0, rz=125.0)
        set_charlotte_secondary(arm_obj, phase=t, hair_lift=1.8, skirt_flare=1.35)
        if 0.22 <= t <= 0.74:
            vfx = {"type": "charlotte_thrust", "ext_x": 98, "ext_y": 54, "thick": 24,
                   "outer": (255, 200, 35), "mid": (255, 245, 140), "airborne_height": vfx["airborne_height"]}

    elif anim_name == "medium_slash_standing":
        # Extended heroic fencing full lunge + glowing golden-azure lance beam!
        lunge = math.sin(min(1.0, max(0.0, (t - 0.16) / 0.56)) * math.pi)
        set_pelvis_root_space(arm_obj, dx_fwd=0.34 * lunge, dz=-0.16 - 0.24 * lunge, rx=22.0 * lunge, rz=-28.0 + 48.0 * lunge)
        set_foot_ik_world(arm_obj, "R", dx_fwd=0.32 + 0.36 * lunge, dy_side=0.05)
        set_foot_ik_world(arm_obj, "L", dx_fwd=-0.34, dy_side=-0.05)
        set_rot(arm_obj, "Spine_01", rx=14.0 * lunge, rz=24.0 * lunge)
        set_rot(arm_obj, "Head", rx=-12.0 * lunge, rz=-16.0 * lunge)
        set_rot(arm_obj, "UpperArm_R", rx=2.0, ry=58.0, rz=86.0)
        set_rot(arm_obj, "Forearm_R", rx=2.0, ry=4.0, rz=2.0)
        set_rot(arm_obj, "Weapon_Hand_R", rx=4.0, ry=28.0, rz=-84.0)
        set_rot(arm_obj, "UpperArm_L", rx=-22.0, ry=-38.0 + 24.0 * lunge, rz=82.0)
        set_charlotte_secondary(arm_obj, phase=t, hair_lift=1.8 * lunge + 0.3, skirt_flare=1.55 * lunge + 0.5)
        if 0.24 <= t <= 0.74:
            vfx = {"type": "charlotte_thrust", "ext_x": 140, "ext_y": -4, "thick": 30,
                   "outer": (45, 200, 255), "mid": (255, 224, 65)}

    elif anim_name == "hard_slash_standing":
        # Sweeping aristocratic overhead-to-low V-slash (matching char2.png Hard Slash!)
        windup = min(1.0, t / 0.26)
        cleave = max(0.0, min(1.0, (t - 0.26) / 0.42))
        set_pelvis_root_space(arm_obj, dx_fwd=0.26 * cleave, dz=-0.16 - 0.18 * cleave, rx=18.0 * cleave, rz=-34.0 + 88.0 * cleave)
        set_foot_ik_world(arm_obj, "R", dx_fwd=0.44, dy_side=0.06)
        set_foot_ik_world(arm_obj, "L", dx_fwd=-0.32, dy_side=-0.06)
        set_rot(arm_obj, "Spine_01", rx=-10.0 * windup + 22.0 * cleave, rz=-22.0 + 62.0 * cleave)
        set_rot(arm_obj, "UpperArm_R", rx=12.0, ry=-105.0 * windup + 135.0 * cleave, rz=78.0)
        set_rot(arm_obj, "Forearm_R", rx=8.0, ry=-12.0, rz=8.0)
        set_rot(arm_obj, "Weapon_Hand_R", rx=-15.0, ry=-25.0, rz=-72.0)
        set_rot(arm_obj, "UpperArm_L", rx=-10.0, ry=-118.0, rz=28.0)
        set_charlotte_secondary(arm_obj, phase=t, hair_lift=2.2, skirt_flare=1.5)
        if 0.28 <= t <= 0.76:
            vfx = {"type": "charlotte_slash", "rx": 165, "ry": 148, "a0": -125, "a1": 65, "thick": 42, "cx": 292, "cy": 265}

    elif anim_name == "kicks_standing_crouching":
        if t < 0.55:
            u = t / 0.55
            k = math.sin(u * math.pi)
            set_pelvis_root_space(arm_obj, dz=-0.12, rx=-12.0 * k, rz=-18.0 + 35.0 * k)
            set_foot_ik_world(arm_obj, "L", dx_fwd=-0.08, dy_side=-0.04)
            set_foot_ik_world(arm_obj, "R", dx_fwd=0.22 + 0.56 * k, dy_side=0.05, dz_lift=0.76 * k)
            fencing_en_garde_arms(bob_deg=15.0 * k, rapier_elev=28.0)
        else:
            u = (t - 0.55) / 0.45
            k = math.sin(u * math.pi)
            set_pelvis_root_space(arm_obj, dz=-0.46, rx=22.0)
            set_foot_ik_world(arm_obj, "L", dx_fwd=-0.14, dy_side=-0.05)
            set_foot_ik_world(arm_obj, "R", dx_fwd=0.22 + 0.54 * k, dy_side=0.05, dz_lift=0.14 * k)
            fencing_en_garde_arms(bob_deg=-10.0, rapier_elev=10.0)
        set_charlotte_secondary(arm_obj, phase=t, hair_lift=1.5, skirt_flare=1.7)

    elif anim_name == "grab_throw":
        u = math.sin(t * math.pi)
        set_pelvis_root_space(arm_obj, dx_fwd=0.16 * u, dz=-0.16 - 0.08 * u, rx=14.0 * u, rz=-20.0 + 70.0 * t)
        set_foot_ik_world(arm_obj, "R", dx_fwd=0.34, dy_side=0.05)
        set_foot_ik_world(arm_obj, "L", dx_fwd=-0.26, dy_side=-0.05)
        set_rot(arm_obj, "UpperArm_L", rx=82.0 * u + 22.0, rz=24.0)
        set_rot(arm_obj, "Forearm_L", rx=32.0)
        set_rot(arm_obj, "UpperArm_R", rx=72.0, rz=-28.0 + 48.0 * u)
        set_charlotte_secondary(arm_obj, phase=t, hair_lift=1.4, skirt_flare=1.1)

    elif anim_name == "block_clash":
        recoil = math.sin(t * math.pi)
        set_pelvis_root_space(arm_obj, dx_fwd=-0.10 * recoil, dz=-0.18, rx=-10.0 * recoil, rz=-22.0)
        set_foot_ik_world(arm_obj, "R", dx_fwd=0.26, dy_side=0.05)
        set_foot_ik_world(arm_obj, "L", dx_fwd=-0.28, dy_side=-0.05)
        set_rot(arm_obj, "UpperArm_R", rx=86.0, rz=14.0)
        set_rot(arm_obj, "Forearm_R", rx=58.0, rz=18.0)
        set_rot(arm_obj, "Weapon_Hand_R", rx=62.0)
        set_rot(arm_obj, "UpperArm_L", rx=-22.0, rz=115.0)
        set_charlotte_secondary(arm_obj, phase=t, hair_lift=1.1, skirt_flare=0.8)
        if 0.2 <= t <= 0.72:
            vfx = {"type": "clash_spark", "phase": t}

    elif anim_name == "special_power_gradation":
        # Iconic char2.png Power Gradation: low crouch -> soaring upward vertical rapier slash + emerald-cyan energy pillar!
        rise = max(0.0, min(1.0, (t - 0.20) / 0.48))
        arc = math.sin(rise * math.pi)
        vfx["airborne_height"] = 0.65 * arc
        set_pelvis_root_space(arm_obj, dx_fwd=0.14 * rise, dz=-0.34 * (1.0 - rise) + 0.36 * arc, rx=16.0 * (1.0 - rise) - 10.0 * arc, rz=-24.0 + 52.0 * rise)
        set_foot_ik_world(arm_obj, "R", dx_fwd=0.28, dy_side=0.05, dz_lift=0.38 * arc)
        set_foot_ik_world(arm_obj, "L", dx_fwd=-0.24, dy_side=-0.05, dz_lift=0.22 * arc)
        set_rot(arm_obj, "Spine_01", rx=14.0 * (1.0 - rise) - 12.0 * arc)
        set_rot(arm_obj, "UpperArm_R", rx=10.0, ry=18.0 + 95.0 * rise, rz=76.0)
        set_rot(arm_obj, "Forearm_R", rx=6.0, ry=-16.0, rz=8.0)
        set_rot(arm_obj, "Weapon_Hand_R", rx=-22.0, ry=-32.0, rz=-76.0)
        set_rot(arm_obj, "UpperArm_L", rx=-12.0, ry=-116.0, rz=30.0)
        set_charlotte_secondary(arm_obj, phase=t, hair_lift=2.4 * arc + 0.5, skirt_flare=1.5)
        if t >= 0.22:
            p_pg = (t - 0.22) / 0.78
            vfx = {"type": "charlotte_power_gradation", "phase": p_pg,
                   "height": int(160 + 275 * math.sin(min(1.0, p_pg * 1.15) * math.pi)),
                   "airborne_height": vfx["airborne_height"]}

    elif anim_name == "special_tri_slash":
        # Iconic Tri-Slash: rapid 3-stroke rapier flourish inscribing glowing cyan-gold prism triangle!
        stroke = (t * 3.0) % 1.0
        ang_s = math.sin(stroke * math.pi)
        set_pelvis_root_space(arm_obj, dx_fwd=0.16, dz=-0.20, rx=12.0, rz=-28.0 + 62.0 * ang_s)
        set_foot_ik_world(arm_obj, "R", dx_fwd=0.36, dy_side=0.05)
        set_foot_ik_world(arm_obj, "L", dx_fwd=-0.30, dy_side=-0.05)
        set_rot(arm_obj, "UpperArm_R", rx=65.0 + 65.0 * math.cos(t * 6.0 * math.pi), rz=-35.0 + 75.0 * ang_s)
        set_rot(arm_obj, "Forearm_R", rx=16.0)
        set_rot(arm_obj, "UpperArm_L", rx=-28.0, rz=122.0)
        set_charlotte_secondary(arm_obj, phase=t * 2.0, hair_lift=1.8, skirt_flare=1.2)
        if t >= 0.15:
            vfx = {"type": "charlotte_tri_slash", "phase": t, "radius": int(85 + 38 * math.sin(t * math.pi))}

    elif anim_name == "special_splash_fount":
        # Iconic Splash Fount: blistering rapid-fire multi-thrust barrage firing triple golden-emerald spears!
        jab = 0.5 + 0.5 * math.sin(t * 8.0 * math.pi)
        set_pelvis_root_space(arm_obj, dx_fwd=0.22 + 0.08 * jab, dz=-0.24, rx=16.0, rz=-22.0 + 28.0 * jab)
        set_foot_ik_world(arm_obj, "R", dx_fwd=0.42, dy_side=0.05)
        set_foot_ik_world(arm_obj, "L", dx_fwd=-0.32, dy_side=-0.05)
        set_rot(arm_obj, "UpperArm_R", rx=84.0 + 10.0 * math.sin(t * 10.0 * math.pi), rz=8.0 * jab)
        set_rot(arm_obj, "Forearm_R", rx=26.0 * (1.0 - jab))
        set_rot(arm_obj, "Weapon_Hand_R", rx=2.0)
        set_rot(arm_obj, "UpperArm_L", rx=-45.0, rz=90.0)
        set_charlotte_secondary(arm_obj, phase=t * 2.0, hair_lift=1.8, skirt_flare=1.35)
        if 0.15 <= t <= 0.88:
            vfx = {"type": "charlotte_splash_fount", "phase": t}

    elif anim_name == "super_crystal_rose":
        # Ultimate Crystal Rose: radiant spinning starburst rapier dance + blooming crimson rose petal vortex!
        spin_p = min(1.0, t / 0.58)
        set_pelvis_root_space(arm_obj, dx_fwd=0.22 * math.sin(t * math.pi), dz=-0.18 - 0.10 * math.sin(spin_p * math.pi),
                              rx=12.0, rz=-30.0 + 360.0 * spin_p)
        set_foot_ik_world(arm_obj, "R", dx_fwd=0.38, dy_side=0.06)
        set_foot_ik_world(arm_obj, "L", dx_fwd=-0.30, dy_side=-0.06)
        set_rot(arm_obj, "UpperArm_R", rx=8.0, ry=-48.0 - 45.0 * math.sin(t * 4.0 * math.pi), rz=82.0)
        set_rot(arm_obj, "Forearm_R", rx=6.0, ry=-10.0, rz=6.0)
        set_rot(arm_obj, "Weapon_Hand_R", rx=-12.0, ry=-25.0, rz=-78.0)
        set_rot(arm_obj, "UpperArm_L", rx=-12.0, ry=-115.0, rz=32.0)
        set_charlotte_secondary(arm_obj, phase=t * 2.5, hair_lift=2.6, skirt_flare=1.7)
        if t >= 0.15:
            vfx = {"type": "charlotte_crystal_rose", "phase": (t - 0.15) / 0.85}

    elif anim_name == "hitstun_knockdown_ko":
        if t < 0.35:
            u = t / 0.35
            r = math.sin(u * math.pi)
            set_pelvis_root_space(arm_obj, dx_fwd=-0.16 * r, dz=-0.16, rx=-20.0 * r, rz=-15.0)
            set_foot_ik_world(arm_obj, "R", dx_fwd=0.22, dy_side=0.05)
            set_foot_ik_world(arm_obj, "L", dx_fwd=-0.26, dy_side=-0.05)
            set_rot(arm_obj, "Spine_01", rx=-24.0 * r)
            set_rot(arm_obj, "Head", rx=-28.0 * r)
            set_rot(arm_obj, "UpperArm_L", rx=42.0 * r, rz=70.0)
            set_rot(arm_obj, "UpperArm_R", rx=42.0 * r, rz=-55.0)
        else:
            set_ik_enabled(arm_obj, False)
            u = (t - 0.35) / 0.65
            fall = min(1.0, u / 0.55)
            back_ang = -84.0 * fall if u < 0.78 else -84.0 * (1.0 - (u - 0.78) / 0.22)
            z_h = -0.66 * fall if u < 0.78 else -0.66 * (1.0 - (u - 0.78) / 0.22) - 0.14
            set_pelvis_root_space(arm_obj, dx_fwd=-0.18 * fall, dz=z_h, rx=back_ang)
            set_rot(arm_obj, "Thigh_L", rx=-22.0 * fall)
            set_rot(arm_obj, "Shin_L", rx=30.0 * fall)
            set_rot(arm_obj, "UpperArm_L", rx=-35.0 * fall, rz=60.0)
            set_rot(arm_obj, "UpperArm_R", rx=-35.0 * fall, rz=-50.0)
        set_charlotte_secondary(arm_obj, phase=t, hair_lift=1.8, skirt_flare=1.3)

    elif anim_name == "victory_taunt":
        # Aristocratic rapier kiss / skyward salute with drifting crimson rose petals!
        set_rot(arm_obj, "Root", rz=28.0)
        u = min(1.0, t / 0.55)
        set_pelvis_root_space(arm_obj, dz=-0.02)
        set_foot_ik_world(arm_obj, "L", dx_fwd=0.05, dy_side=0.04)
        set_foot_ik_world(arm_obj, "R", dx_fwd=-0.05, dy_side=-0.04)
        set_rot(arm_obj, "Head", rx=-4.0, rz=-14.0)
        set_rot(arm_obj, "UpperArm_L", rx=24.0 + 38.0 * u, rz=24.0)
        set_rot(arm_obj, "Forearm_L", rx=62.0)
        set_rot(arm_obj, "UpperArm_R", rx=45.0 + 110.0 * u, rz=-18.0)
        set_rot(arm_obj, "Forearm_R", rx=28.0 * (1.0 - u) + 12.0)
        set_rot(arm_obj, "Weapon_Hand_R", rx=15.0 + 25.0 * u)
        set_charlotte_secondary(arm_obj, phase=t, hair_lift=0.75, skirt_flare=0.4)
        if t >= 0.35:
            vfx = {"type": "victory_petals", "phase": (t - 0.35) / 0.65}

    return vfx


# Complete Organized 6-Sheet Production Plan for BOTH Characters!
CHAR1_SHEETS = {
    "sheet_01_locomotion": [
        ("selection",         8,  100),
        ("fighting_stance",   8,  90),
        ("turning_around",    6,  65),
        ("walking_forwards",  8,  75),
        ("walking_backwards", 8,  80),
        ("running",           8,  60),
        ("crouching_ducking", 6,  70),
    ],
    "sheet_02_aerial_evade": [
        ("jump_neutral",      8,  70),
        ("jump_forwards",     8,  65),
        ("jump_backwards",    8,  65),
        ("forward_roll",      8,  60),
        ("backdash_roll",     8,  60),
    ],
    "sheet_03_light_med_attacks": [
        ("light_slash_standing",  8,  55),
        ("light_slash_crouching", 8,  55),
        ("light_slash_jumping",   8,  60),
        ("medium_slash_standing", 10, 60),
    ],
    "sheet_04_heavy_kicks_grab": [
        ("hard_slash_standing",      10, 65),
        ("kicks_standing_crouching", 8,  60),
        ("grab_throw",               8,  70),
        ("block_clash",              6,  65),
    ],
    "sheet_05_specials_super_vfx": [
        ("special_bakuen_ryuu",      10, 65),
        ("special_shizune_shuriken", 10, 65),
        ("super_weapon_flipping",    12, 60),
    ],
    "sheet_06_damage_victory": [
        ("hitstun_knockdown_ko", 10, 75),
        ("victory_taunt",        10, 85),
    ],
}

CHAR2_SHEETS = {
    "sheet_01_locomotion": [
        ("selection",         8,  100),
        ("fighting_stance",   8,  90),
        ("turning_around",    6,  65),
        ("walking_forwards",  8,  75),
        ("walking_backwards", 8,  80),
        ("running",           8,  60),
        ("crouching_ducking", 6,  70),
    ],
    "sheet_02_aerial_evade": [
        ("jump_neutral",      8,  70),
        ("jump_forwards",     8,  65),
        ("jump_backwards",    8,  65),
        ("ground_roll",       8,  60),
    ],
    "sheet_03_light_med_attacks": [
        ("light_thrust_standing",  8,  55),
        ("light_thrust_crouching", 8,  55),
        ("light_thrust_jumping",   8,  60),
        ("medium_slash_standing",  10, 60),
    ],
    "sheet_04_heavy_kicks_grab": [
        ("hard_slash_standing",      10, 65),
        ("kicks_standing_crouching", 8,  60),
        ("grab_throw",               8,  70),
        ("block_clash",              6,  65),
    ],
    "sheet_05_specials_super_vfx": [
        ("special_power_gradation", 10, 65),
        ("special_tri_slash",       10, 60),
        ("special_splash_fount",    10, 55),
        ("super_crystal_rose",      12, 60),
    ],
    "sheet_06_damage_victory": [
        ("hitstun_knockdown_ko", 10, 75),
        ("victory_taunt",        10, 85),
    ],
}
