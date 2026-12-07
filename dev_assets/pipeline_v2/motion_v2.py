"""
KeY pipeline v2 - motion system.

* Pose spec is expressed in CHARACTER space (f = forward, l = left, u = up, metres / degrees), never as raw bone eulers.
* Analytic 2-bone IK for both legs and both arms.  Feet are anchored by their BALL position (toe pivot) so a planted
  foot (identical keys) stays bit-exact on the ground: no gliding.  Heel lift / toe-off rotate about the ball.
* Knee/elbow hinge axes are aligned with the IK bend plane and forearms/shins use parallel transport -> no candy-wrapper twist.
* Weapon hand: blade direction is the target; roll about the blade axis is chosen per frame (with continuity) to minimise
  wrist strain (bend + twist) so the wrist stays anatomical.
* Cloth / hair / scarves: verlet chains with soft shape retention, gravity, damping and capsule collision against the
  posed body (thighs, shins, torso, shoulders), pre-rolled so loops are periodic and one-shots start settled.
* Keyframes interpolated with monotone PCHIP (no overshoot, held keys are perfectly flat).
"""
import math
import re
import numpy as np
from scipy.interpolate import PchipInterpolator

D2R = math.pi / 180.0


def rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def Rchar(p, r, y):
    """pitch (+ = lean forward), roll (+ = lean to char-left), yaw (+ = turn to char-left); degrees."""
    return rz(y * D2R) @ ry(r * D2R) @ rx(p * D2R)


def axis_angle(ax, ang):
    ax = ax / (np.linalg.norm(ax) + 1e-12)
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * (K @ K)


def arc(a, b):
    a = a / (np.linalg.norm(a) + 1e-12)
    b = b / (np.linalg.norm(b) + 1e-12)
    v = np.cross(a, b)
    c = float(a @ b)
    if c < -0.99999:
        p = np.cross(a, (1, 0, 0))
        if np.linalg.norm(p) < 1e-3:
            p = np.cross(a, (0, 1, 0))
        return axis_angle(p, math.pi)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + (K @ K) / (1 + c)


def signed_angle(a, b, ax):
    a = a / (np.linalg.norm(a) + 1e-12)
    b = b / (np.linalg.norm(b) + 1e-12)
    return math.atan2(float(np.cross(a, b) @ ax), float(a @ b))


def cs(v):
    """character (f,l,u) -> armature (x=l, y=-f, z=u)"""
    v = np.asarray(v, float)
    return np.array([v[1], -v[0], v[2]])


def uncs(v):
    return np.array([-v[1], v[0], v[2]])


def mat4(R, t):
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = t
    return M


def smooth(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


# ------------------------------------------------------------------------------------------------
CHAN = [("rp", 3), ("rr", 3), ("pv", 3), ("pr", 3), ("sp", 3), ("hd", 3), ("fl", 3), ("fr", 3), ("fal", 3), ("far", 3),
        ("hl", 3), ("hr", 3), ("bd", 3), ("hld", 3), ("el", 3), ("er", 3)]


def flat(p):
    return np.concatenate([np.asarray(p[k], float).reshape(-1) for k, _ in CHAN])


def unflat(v):
    out, i = {}, 0
    for k, n in CHAN:
        out[k] = np.array(v[i:i + n])
        i += n
    return out


class Track:
    def __init__(self, keys, base, loop=False):
        keys = sorted(keys, key=lambda k: k[0])
        ts = [k[0] for k in keys]
        vs = [flat({**base, **k[1]}) for k in keys]
        if loop:
            ts.append(ts[0] + 1.0)
            vs.append(vs[0])
        # PCHIP is monotone: held keys stay flat, no overshoot
        self.itp = PchipInterpolator(ts, np.array(vs), axis=0, extrapolate=True)
        self.t0, self.t1 = ts[0], ts[-1]

    def __call__(self, t):
        t = min(max(t, self.t0), self.t1)
        return unflat(self.itp(t))


# ------------------------------------------------------------------------------------------------
class Rig:
    MAIN_PREFIX = ("Scarf", "Sash", "Hair", "Tab")

    def __init__(self, arm):
        self.arm = arm
        db = arm.data.bones
        self.rest = {b.name: np.array(b.matrix_local, float) for b in db}
        self.parent = {b.name: (b.parent.name if b.parent else None) for b in db}
        self.length = {b.name: float(b.length) for b in db}
        self.rh = {n: self.rest[n][:3, 3].copy() for n in self.rest}
        self.R0 = {n: self.rest[n][:3, :3].copy() for n in self.rest}
        # hierarchy order
        order, seen = [], set()

        def visit(n):
            if n in seen:
                return
            if self.parent[n]:
                visit(self.parent[n])
            seen.add(n)
            order.append(n)
        for n in self.rest:
            visit(n)
        self.order = order
        self.chains = {}
        for n in order:
            m = re.match(r"^(.*)_(\d\d)$", n)
            if m and m.group(1).startswith(self.MAIN_PREFIX):
                self.chains.setdefault(m.group(1), []).append(n)
        self.chain_set = {b for v in self.chains.values() for b in v}
        self.chain_params = {}
        # lengths of main limbs
        L = self.length
        self.a_leg, self.b_leg = L["Thigh_L"], L["Shin_L"]
        self.a_arm, self.b_arm = L["UpperArm_L"], L["Forearm_L"]
        self.ankle_off = {s: self.rh[f"Foot_{s}"] - self.rh[f"Toe_{s}"] for s in "LR"}   # ankle - ball (rest)
        self.prev_roll = None
        self.view_dir = np.array([0.0, 1.0, 0.0])
        self.blade_loc = np.array([0.0, 0.30, -0.95])
        self.blade_loc /= np.linalg.norm(self.blade_loc)

    def rest_pose(self):
        """char-space rest values (base pose)"""
        wl, wr = self.rh["Hand_L"], self.rh["Hand_R"]
        bw = self.R0["Weapon_R"][:, 1]
        return dict(rp=np.zeros(3), rr=np.zeros(3), pv=np.zeros(3), pr=np.zeros(3), sp=np.zeros(3), hd=np.zeros(3),
                    fl=np.zeros(3), fr=np.zeros(3), fal=np.zeros(3), far=np.zeros(3), hl=uncs(wl), hr=uncs(wr),
                    bd=uncs(bw), hld=np.zeros(3), el=np.zeros(3), er=np.zeros(3))

    # ---------------------------------------------------------------------------------------------
    def two_bone(self, H, T, a, b, pole):
        d = T - H
        dist = np.linalg.norm(d)
        mx = (a + b) * 0.998
        if dist > mx:
            T = H + d / dist * mx
            dist = mx
        dist = max(dist, abs(a - b) + 1e-3)
        u = (T - H) / np.linalg.norm(T - H)
        cosA = np.clip((a * a + dist * dist - b * b) / (2 * a * dist), -1, 1)
        A = math.acos(cosA)
        pv = pole - u * (pole @ u)
        if np.linalg.norm(pv) < 1e-5:
            pv = np.cross(u, (1, 0, 0))
        bv = pv / np.linalg.norm(pv)
        E = H + u * (a * cosA) + bv * (a * math.sin(A))
        return E, u, bv, T

    def limb_frames(self, R0u, E, H, T, u, bv, sign):
        """upper & lower bone rotation matrices for an IK limb (hinge aligned to bend plane, shin by parallel transport)"""
        Y1 = (E - H) / np.linalg.norm(E - H)
        R1 = arc(R0u[:, 1], Y1) @ R0u
        hinge = sign * np.cross(u, bv)
        hp = hinge - Y1 * (hinge @ Y1)
        if np.linalg.norm(hp) > 1e-6:
            ang = signed_angle(R1[:, 0], hp, Y1)
            R1 = axis_angle(Y1, ang) @ R1
        Y2 = (T - E) / np.linalg.norm(T - E)
        R2 = arc(Y1, Y2) @ R1
        return R1, R2

    # ---------------------------------------------------------------------------------------------
    def solve_primary(self, P, first=False):
        rh, R0 = self.rh, self.R0
        M, Rrel, Hd = {}, {}, {}
        Rroot = Rchar(*P["rr"])
        pivot = rh["Pelvis"]
        Rrel["Pelvis"] = Rchar(*P["pr"])
        Hd["Pelvis"] = rh["Pelvis"] + cs(P["pv"])

        def fk(b, par, Rb):
            Rrel[b] = Rb
            Hd[b] = Hd[par] + Rrel[par] @ (rh[b] - rh[par])
        sp, hd = np.asarray(P["sp"], float), np.asarray(P["hd"], float)
        fk("Spine_01", "Pelvis", Rrel["Pelvis"] @ Rchar(*(0.3 * sp)))
        fk("Spine_02", "Spine_01", Rrel["Spine_01"] @ Rchar(*(0.3 * sp)))
        fk("Chest", "Spine_02", Rrel["Chest"] if False else Rrel["Spine_02"] @ Rchar(*(0.4 * sp)))
        fk("Neck", "Chest", Rrel["Chest"] @ Rchar(*(0.35 * hd)))
        fk("Head", "Neck", Rrel["Neck"] @ Rchar(*(0.65 * hd)))
        # --- hand targets (arm space) ---
        W_t = {"L": cs(P["hl"]), "R": cs(P["hr"])}
        # clavicle lift from arm elevation
        for s, sign in (("L", 1), ("R", -1)):
            sh_est = Hd["Chest"] + Rrel["Chest"] @ (rh[f"UpperArm_{s}"] - rh["Chest"])
            dvec = W_t[s] - sh_est
            dvec = dvec / (np.linalg.norm(dvec) + 1e-9)
            ang = math.degrees(math.acos(np.clip(-dvec[2], -1, 1)))
            lift = min(max((ang - 55.0) * 0.28, 0.0), 24.0)
            Rcl = Rrel["Chest"] @ ry(-sign * lift * D2R)
            fk(f"Clavicle_{s}", "Chest", Rcl)
        # --- legs ---
        sides = (("L", 1, "fl", "fal"), ("R", -1, "fr", "far"))
        for s, sign, fk_, fa_k in sides:
            hip = Hd["Pelvis"] + Rrel["Pelvis"] @ (rh[f"Thigh_{s}"] - rh["Pelvis"])
            ang = np.asarray(P[fa_k], float)
            ball = rh[f"Toe_{s}"] + cs(P[fk_])
            Rf = Rchar(ang[0], ang[1], ang[2])
            ankle = ball + Rf @ self.ankle_off[s]
            pole = Rchar(0, 0, ang[2] * 0.6) @ Rrel["Pelvis"] @ np.array([sign * 0.22, -1.0, 0.0])
            E, u, bv, Tc = self.two_bone(hip, ankle, self.a_leg, self.b_leg, pole)
            R1, R2 = self.limb_frames(R0[f"Thigh_{s}"], E, hip, Tc, u, bv, -1.0)
            M[f"Thigh_{s}"] = mat4(R1, hip)
            M[f"Shin_{s}"] = mat4(R2, E)
            # foot may not reach: place at solved ankle
            M[f"Foot_{s}"] = mat4(Rf @ R0[f"Foot_{s}"], Tc)
            w = 1.0 - min(max((ball[2] - rh[f"Toe_{s}"][2]) / 0.05, 0.0), 1.0)
            pt = ang[0] * (1 - w)
            M[f"Toe_{s}"] = mat4(Rchar(pt, ang[1], ang[2]) @ R0[f"Toe_{s}"], ball)
        # --- arms ---
        bd = np.asarray(P["bd"], float)
        bd = bd / (np.linalg.norm(bd) + 1e-9)
        for s, sign in (("L", 1), ("R", -1)):
            S = Hd[f"Clavicle_{s}"] + Rrel[f"Clavicle_{s}"] @ (rh[f"UpperArm_{s}"] - rh[f"Clavicle_{s}"])
            el = np.asarray(P["el" if s == "L" else "er"], float)
            if np.linalg.norm(el) > 1e-6:
                pole = Rrel["Chest"] @ cs(el)
            else:
                pole = Rrel["Chest"] @ cs(np.array([-0.30, sign * 0.65, -0.65]) * np.array([1, 1, 1]))
            E, u, bv, Tc = self.two_bone(S, W_t[s], self.a_arm, self.b_arm, pole)
            R1, R2 = self.limb_frames(R0[f"UpperArm_{s}"], E, S, Tc, u, bv, 1.0)
            M[f"UpperArm_{s}"] = mat4(R1, S)
            M[f"Forearm_{s}"] = mat4(R2, E)
            yfa = R2[:, 1]
            if s == "R":
                R0h = arc(self.blade_loc, cs(bd))
                db = cs(bd)
                best = None
                cands = np.arange(0, 360, 10) * D2R
                for rho in cands:
                    Rh = axis_angle(db, rho) @ R0h
                    Rrel_h = R2.T @ Rh
                    cost = math.acos(np.clip((np.trace(Rrel_h) - 1) / 2, -1, 1))
                    wv = Rh[:, 2] - db * (Rh[:, 2] @ db)
                    wv = wv / (np.linalg.norm(wv) + 1e-9)
                    cost += 0.30 * abs(float(wv @ self.view_dir))   # keep the blade flat readable to the camera
                    if self.prev_roll is not None:
                        dd = abs((rho - self.prev_roll + math.pi) % (2 * math.pi) - math.pi)
                        if dd > 50 * D2R:
                            continue
                        cost += 0.15 * dd
                    if best is None or cost < best[0]:
                        best = (cost, rho)
                if best is None:
                    best = (0, 0.0)
                self.prev_roll = best[1]
                Rh = axis_angle(db, best[1]) @ R0h
            else:
                hdv = np.asarray(P["hld"], float)
                yh = cs(hdv) if np.linalg.norm(hdv) > 1e-6 else yfa
                yh = yh / np.linalg.norm(yh)
                thumb = Rrel["Chest"] @ cs((1.0, 0.0, 0.0))
                thumb = thumb - yh * (thumb @ yh)
                if np.linalg.norm(thumb) < 1e-4:
                    thumb = np.array([0, -1.0, 0])
                thumb /= np.linalg.norm(thumb)
                Z = -thumb
                X = np.cross(yh, Z)
                Rh = np.stack([X, yh, Z], 1)
            M[f"Hand_{s}"] = mat4(Rh, Tc)
        # --- torso & head matrices ---
        for b in ("Pelvis", "Spine_01", "Spine_02", "Chest", "Neck", "Head", "Clavicle_L", "Clavicle_R"):
            M[b] = mat4(Rrel[b] @ R0[b], Hd[b])
        # weapon follows right hand rigidly
        M["Weapon_R"] = M["Hand_R"] @ np.linalg.inv(self.rest["Hand_R"]) @ self.rest["Weapon_R"]
        M["Root"] = np.eye(4) @ self.rest["Root"]
        # --- global root transform (about pelvis pivot) ---
        G = mat4(Rroot, pivot - Rroot @ pivot + cs(P["rp"]))
        for b in list(M.keys()):
            M[b] = G @ M[b]
        M["Root"] = self.rest["Root"].copy()
        return M

    # ---------------------------------------------------------------------------------------------
    GROUND_PTS = (("Pelvis", 0.10), ("Spine_02", 0.11), ("Chest", 0.11), ("Head", 0.10), ("Hand_L", 0.05), ("Hand_R", 0.05),
                  ("Thigh_L", 0.09), ("Thigh_R", 0.09), ("Shin_L", 0.06), ("Shin_R", 0.06), ("UpperArm_L", 0.07), ("UpperArm_R", 0.07),
                  ("Forearm_L", 0.05), ("Forearm_R", 0.05))

    def ground_fix(self, M, blade=0.0):
        """never let the body sink below the floor (rolls / knock-down): lift root just enough."""
        dz = 0.0
        for b, r in self.GROUND_PTS:
            dz = max(dz, r - M[b][2, 3])
        for s in "LR":
            dz = max(dz, (self.rh[f"Toe_{s}"][2]) - M[f"Toe_{s}"][2, 3])
            dz = max(dz, 0.04 - M[f"Foot_{s}"][2, 3])
        if blade > 0:
            tip = M["Weapon_R"][:3, 3] + M["Weapon_R"][:3, 1] * blade
            dz = max(dz, 0.012 - tip[2])
        if dz > 5e-4:
            for b in M:
                if b != "Root":
                    M[b] = M[b].copy()
                    M[b][2, 3] += dz
        return dz

    def colliders(self, M):
        torso_r = 0.15 if "Hanzo" in self.arm.name or self.arm.name.startswith("char1") else 0.118
        c = []
        c.append((M["Pelvis"][:3, 3], M["Spine_02"][:3, 3], torso_r * 0.98))
        c.append((M["Spine_02"][:3, 3], M["Neck"][:3, 3], torso_r * 0.95))
        c.append((M["UpperArm_L"][:3, 3], M["UpperArm_R"][:3, 3], 0.085 if torso_r > 0.14 else 0.075))
        c.append((M["Neck"][:3, 3], M["Head"][:3, 3] + M["Head"][:3, 1] * 0.10, 0.095))
        tr = 0.092 if torso_r > 0.14 else 0.074
        for s in "LR":
            c.append((M[f"Thigh_{s}"][:3, 3], M[f"Shin_{s}"][:3, 3], tr))
            c.append((M[f"Shin_{s}"][:3, 3], M[f"Foot_{s}"][:3, 3], tr * 0.68))
            c.append((M[f"UpperArm_{s}"][:3, 3], M[f"Forearm_{s}"][:3, 3], 0.055))
        return c

    def simulate(self, prim, dts, record_from=0, substeps=4, margin=0.011):
        """prim: list of primary matrix dicts. Returns per-frame chain matrices dict list for frames >= record_from."""
        n = len(prim)
        out = [dict() for _ in range(n)]
        for cname, bones in self.chains.items():
            par = self.parent[bones[0]]
            pts = [self.rh[bones[0]]] + [self.rh[b] + self.R0[b][:, 1] * self.length[b] for b in bones]
            pts = np.array(pts)
            seglen = np.linalg.norm(np.diff(pts, axis=0), axis=1)
            prm = self.chain_params[cname]
            stiff, damp = prm["stiff"], prm["damp"]
            Tprev = prim[0][par] @ np.linalg.inv(self.rest[par])
            ph = np.concatenate([pts, np.ones((len(pts), 1))], 1).T
            x = (Tprev @ ph)[:3].T.copy()
            xp = x.copy()
            colprev = self.colliders(prim[0])
            for k in range(n):
                Tcur = prim[k][par] @ np.linalg.inv(self.rest[par])
                colcur = self.colliders(prim[k])
                dt = dts[k] / substeps
                for s in range(substeps):
                    f = (s + 1) / substeps
                    T = Tprev * (1 - f) + Tcur * f
                    tgt = (T @ ph)[:3].T
                    cols = [(a0 * (1 - f) + a1 * f, b0 * (1 - f) + b1 * f, r0) for (a0, b0, r0), (a1, b1, r1) in zip(colprev, colcur)]
                    vel = (x - xp) * damp
                    xp = x.copy()
                    x = x + vel + np.array([0, 0, -9.8]) * dt * dt * 0.8
                    x = x + (tgt - x) * stiff
                    x[0] = tgt[0]
                    for it in range(5):
                        for i in range(1, len(x)):
                            d = x[i] - x[i - 1]
                            l = np.linalg.norm(d) + 1e-9
                            corr = d * (seglen[i - 1] - l) / l
                            if i == 1:
                                x[i] += corr
                            else:
                                x[i] += corr * 0.6
                                x[i - 1] -= corr * 0.4
                        x[0] = tgt[0]
                        for (a, b, r) in cols:
                            ab = b - a
                            t = np.clip(((x - a) @ ab) / (ab @ ab + 1e-9), 0, 1)
                            cp = a + t[:, None] * ab
                            dv = x - cp
                            dl = np.linalg.norm(dv, axis=1)
                            Rr = r + margin
                            m = dl < Rr
                            if m.any():
                                x[m] = cp[m] + dv[m] / (dl[m, None] + 1e-9) * Rr
                        x[:, 2] = np.maximum(x[:, 2], 0.012)      # cloth / hair never sink into the floor
                Tprev = Tcur
                colprev = colcur
                # build bone matrices from particles with parallel transport
                Xp = (Tcur[:3, :3] @ self.R0[bones[0]])[:, 0]
                for i, b in enumerate(bones):
                    Y = x[i + 1] - x[i]
                    Y = Y / (np.linalg.norm(Y) + 1e-9)
                    Xv = Xp - Y * (Xp @ Y)
                    if np.linalg.norm(Xv) < 1e-4:
                        Xv = np.cross(Y, (0, 1, 0))
                    Xv /= np.linalg.norm(Xv)
                    Z = np.cross(Xv, Y)
                    out[k][b] = mat4(np.stack([Xv, Y, Z], 1), x[i])
                    Xp = Xv
        return out[record_from:]

    # ---------------------------------------------------------------------------------------------
    def apply(self, M, arm_obj):
        """write pose-bone matrix_basis from desired armature-space matrices (no depsgraph updates needed)."""
        from mathutils import Matrix
        pose = {}
        for b in self.order:
            p = self.parent[b]
            if b not in M:
                M[b] = (pose[p] @ np.linalg.inv(self.rest[p]) @ self.rest[b]) if p else self.rest[b].copy()
            if p:
                base = pose[p] @ np.linalg.inv(self.rest[p]) @ self.rest[b]
            else:
                base = self.rest[b]
            basis = np.linalg.inv(base) @ M[b]
            pose[b] = M[b]
            arm_obj.pose.bones[b].matrix_basis = Matrix(basis.tolist())
        return pose
