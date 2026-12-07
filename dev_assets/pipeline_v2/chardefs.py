"""
KeY pipeline v2 - character definitions (data only; no bpy).

Armature space: +X = character left, -Y = forward, +Z = up.  Rest pose is a relaxed A-pose.
Every body bone owns a group of SDF primitives; the whole body is their smooth union.  Armour is built as
dilated shells of the same limb primitives -> always hugs the body (no floating parts).
"""
import numpy as np
from sdf_lib import (capsule, ellipsoid, box, smin, smax, union, slab, rot_from_axis)

V = lambda *a: np.array(a, np.float32)


def mir(p):
    return V(-p[0], p[1], p[2])


def lerp(a, b, t):
    return a + (b - a) * t


# ---------------------------------------------------------------------------------------------
# generic builders
# ---------------------------------------------------------------------------------------------
def tcap(a, b, ra, rb=None):
    a, b = V(*a), V(*b)
    return lambda P: capsule(P, a, b, ra, rb)


def tell(c, r, axis=None, hint=(0, 0, 1)):
    c, r = V(*c), V(*r)
    R = rot_from_axis(axis, hint) if axis is not None else None
    return lambda P: ellipsoid(P, c, r, R)


def shell(base, thick, origin=None, axis=None, s0=0.0, s1=1.0, bands=(), edge=0.004):
    """Dilated copy of `base` SDF restricted to s in [s0,s1] along axis (absolute metres from origin).
    bands = ((centre, halfwidth, extra_thickness), ...) add raised rings."""
    ax = None if axis is None else V(*axis) / np.linalg.norm(axis)
    org = None if origin is None else V(*origin)

    def f(P):
        d = base(P)
        if ax is None:
            return d - thick
        s = (P - org) @ ax
        t = np.full(s.shape, thick, np.float32)
        for c, hw, ex in bands:
            t = t + ex * np.exp(-((s - c) / hw) ** 2)
        d = d - t
        return smax(d, smax(s0 - s, s - s1, edge), edge)
    return f


def U(fns, k=0.02):
    return lambda P: union([f(P) for f in fns], k)


# ---------------------------------------------------------------------------------------------
# HANZO
# ---------------------------------------------------------------------------------------------
def hanzo_spec():
    J = dict(
        pelvis=V(0, 0.012, 0.905), spine1=V(0, 0.005, 1.00), spine2=V(0, 0, 1.11), chest=V(0, -0.006, 1.23),
        neck=V(0, -0.004, 1.385), head=V(0, 0.0, 1.455), head_top=V(0, 0.0, 1.742),
        clav=V(0.035, -0.012, 1.365), S=V(0.215, 0.0, 1.355), E=V(0.300, -0.012, 1.100), W=V(0.365, -0.055, 0.875),
        HT=V(0.395, -0.075, 0.730),
        H=V(0.090, 0.008, 0.865), K=V(0.100, -0.018, 0.480), A=V(0.100, 0.012, 0.095), B=V(0.100, -0.120, 0.028),
        T=V(0.100, -0.190, 0.022),
    )
    return _body_spec("char1_hanzo", J, kind="hanzo")


# ---------------------------------------------------------------------------------------------
# CHARLOTTE
# ---------------------------------------------------------------------------------------------
def charlotte_spec():
    J = dict(
        pelvis=V(0, 0.010, 0.895), spine1=V(0, 0.004, 0.99), spine2=V(0, 0, 1.085), chest=V(0, -0.006, 1.185),
        neck=V(0, -0.002, 1.335), head=V(0, 0.002, 1.405), head_top=V(0, 0.002, 1.675),
        clav=V(0.028, -0.01, 1.315), S=V(0.172, 0.0, 1.305), E=V(0.240, -0.010, 1.060), W=V(0.295, -0.050, 0.835),
        HT=V(0.320, -0.066, 0.690),
        H=V(0.082, 0.008, 0.860), K=V(0.088, -0.014, 0.490), A=V(0.088, 0.012, 0.125), B=V(0.088, -0.125, 0.030),
        T=V(0.088, -0.185, 0.022),
    )
    return _body_spec("char2_charlotte", J, kind="charlotte")


def _body_spec(name, J, kind):
    H_ = kind == "hanzo"
    sx = lambda p, s: p if s > 0 else mir(p)
    bones = {}      # bone -> (head, tail, parent)
    bones["Root"] = (V(0, 0, 0), V(0, 0, 0.15), None)
    bones["Pelvis"] = (J["pelvis"], J["spine1"], "Root")
    bones["Spine_01"] = (J["spine1"], J["spine2"], "Pelvis")
    bones["Spine_02"] = (J["spine2"], J["chest"], "Spine_01")
    bones["Chest"] = (J["chest"], J["neck"], "Spine_02")
    bones["Neck"] = (J["neck"], J["head"], "Chest")
    bones["Head"] = (J["head"], J["head_top"], "Neck")
    for s, tag in ((1, "L"), (-1, "R")):
        bones[f"Clavicle_{tag}"] = (sx(J["clav"], s), sx(J["S"], s), "Chest")
        bones[f"UpperArm_{tag}"] = (sx(J["S"], s), sx(J["E"], s), f"Clavicle_{tag}")
        bones[f"Forearm_{tag}"] = (sx(J["E"], s), sx(J["W"], s), f"UpperArm_{tag}")
        bones[f"Hand_{tag}"] = (sx(J["W"], s), sx(J["HT"], s), f"Forearm_{tag}")
        bones[f"Thigh_{tag}"] = (sx(J["H"], s), sx(J["K"], s), "Pelvis")
        bones[f"Shin_{tag}"] = (sx(J["K"], s), sx(J["A"], s), f"Thigh_{tag}")
        bones[f"Foot_{tag}"] = (sx(J["A"], s), sx(J["B"], s), f"Shin_{tag}")
        bones[f"Toe_{tag}"] = (sx(J["B"], s), sx(J["T"], s), f"Foot_{tag}")

    # ---- body primitive groups (per bone) ----
    G = {}
    if H_:
        G["Pelvis"] = [tell((0, 0.014, 0.935), (0.168, 0.118, 0.105)), tell((0, -0.005, 0.845), (0.105, 0.09, 0.075)),
                       tell((0.075, 0.062, 0.905), (0.085, 0.08, 0.09)), tell((-0.075, 0.062, 0.905), (0.085, 0.08, 0.09))]
        G["Spine_01"] = [tcap((0, 0.005, 1.0), (0, 0.003, 1.12), 0.138, 0.146)]
        G["Spine_02"] = [tell((0, 0.004, 1.17), (0.165, 0.118, 0.085))]
        G["Chest"] = [tell((0, 0.004, 1.29), (0.192, 0.128, 0.140)), tell((0.075, -0.045, 1.30), (0.095, 0.07, 0.075)),
                      tell((-0.075, -0.045, 1.30), (0.095, 0.07, 0.075)),
                      tcap((0.03, 0.02, 1.385), (0.17, 0.01, 1.372), 0.052, 0.05),
                      tcap((-0.03, 0.02, 1.385), (-0.17, 0.01, 1.372), 0.052, 0.05)]
        G["Neck"] = [tcap(J["neck"] + V(0, 0, -0.01), J["head"] + V(0, 0, 0.02), 0.058, 0.052)]
        G["Head"] = [tell((0, -0.004, 1.602), (0.108, 0.126, 0.138)), tell((0, -0.056, 1.543), (0.082, 0.078, 0.088)),
                     tell((0, 0.058, 1.620), (0.100, 0.095, 0.108))]
    else:
        G["Pelvis"] = [tell((0, 0.012, 0.915), (0.148, 0.106, 0.098)), tell((0, -0.005, 0.835), (0.095, 0.085, 0.07)),
                       tell((0.068, 0.058, 0.885), (0.078, 0.075, 0.085)), tell((-0.068, 0.058, 0.885), (0.078, 0.075, 0.085))]
        G["Spine_01"] = [tcap((0, 0.004, 0.99), (0, 0.002, 1.095), 0.100, 0.105)]
        G["Spine_02"] = [tell((0, 0.002, 1.14), (0.125, 0.092, 0.075))]
        G["Chest"] = [tell((0, 0.004, 1.235), (0.145, 0.098, 0.115)),
                      tell((0.055, -0.060, 1.215), (0.062, 0.058, 0.060)), tell((-0.055, -0.060, 1.215), (0.062, 0.058, 0.060)),
                      tcap((0.02, 0.016, 1.325), (0.125, 0.008, 1.312), 0.036, 0.034),
                      tcap((-0.02, 0.016, 1.325), (-0.125, 0.008, 1.312), 0.036, 0.034)]
        G["Neck"] = [tcap(J["neck"] + V(0, 0, -0.01), J["head"] + V(0, 0, 0.02), 0.040, 0.036)]
        G["Head"] = [tell((0, -0.002, 1.545), (0.092, 0.104, 0.118)), tell((0, -0.040, 1.470), (0.058, 0.060, 0.062)),
                     tell((0, 0.020, 1.560), (0.088, 0.092, 0.108))]
    k_ = 0.02
    for s, tag in ((1, "L"), (-1, "R")):
        S_, E_, W_, HT_ = (sx(J[n], s) for n in ("S", "E", "W", "HT"))
        H__, K_, A_, B_, T_ = (sx(J[n], s) for n in ("H", "K", "A", "B", "T"))
        cl, c0 = sx(J["clav"], s), None
        if H_:
            G[f"Clavicle_{tag}"] = [tcap(cl, S_, 0.050, 0.060)]
            G[f"UpperArm_{tag}"] = [tcap(S_, E_, 0.064, 0.050), tell(lerp(S_, E_, 0.25) + V(0, 0, 0), (0.07, 0.07, 0.08)),
                                    tell(lerp(S_, E_, 0.5) + V(0, -0.01, 0), (0.058, 0.058, 0.09))]
            G[f"Forearm_{tag}"] = [tcap(E_, W_, 0.050, 0.036), tell(lerp(E_, W_, 0.3), (0.052, 0.056, 0.085), axis=W_ - E_)]
            hd = (HT_ - W_) / np.linalg.norm(HT_ - W_)
            G[f"Hand_{tag}"] = [tell(W_ + hd * 0.055, (0.036, 0.062, 0.030), axis=hd, hint=(1, 0, 0)),
                                tcap(W_ + hd * 0.02 + V(0, -0.03, 0), W_ + hd * 0.075 + V(0, -0.045, 0), 0.016, 0.012)]
            G[f"Thigh_{tag}"] = [tcap(H__, K_, 0.098, 0.070), tell(lerp(H__, K_, 0.35), (0.108, 0.105, 0.14), axis=K_ - H__)]
            G[f"Shin_{tag}"] = [tcap(K_, A_, 0.066, 0.046), tell(lerp(K_, A_, 0.30) + V(0, 0.018, 0), (0.07, 0.072, 0.12), axis=A_ - K_)]
            G[f"Foot_{tag}"] = [tcap(A_, B_, 0.050, 0.040), tell(A_ + V(0, 0.02, -0.02), (0.046, 0.06, 0.05))]
            G[f"Toe_{tag}"] = [tcap(B_, T_, 0.040, 0.030)]
        else:
            G[f"Clavicle_{tag}"] = [tcap(cl, S_, 0.036, 0.042)]
            G[f"UpperArm_{tag}"] = [tcap(S_, E_, 0.044, 0.036), tell(lerp(S_, E_, 0.2), (0.050, 0.050, 0.060))]
            G[f"Forearm_{tag}"] = [tcap(E_, W_, 0.036, 0.026), tell(lerp(E_, W_, 0.3), (0.040, 0.042, 0.065), axis=W_ - E_)]
            hd = (HT_ - W_) / np.linalg.norm(HT_ - W_)
            G[f"Hand_{tag}"] = [tell(W_ + hd * 0.050, (0.028, 0.055, 0.020), axis=hd, hint=(1, 0, 0)),
                                tcap(W_ + hd * 0.02 + V(0, -0.025, 0), W_ + hd * 0.065 + V(0, -0.04, 0), 0.012, 0.009)]
            G[f"Thigh_{tag}"] = [tcap(H__, K_, 0.082, 0.056), tell(lerp(H__, K_, 0.3), (0.088, 0.088, 0.12), axis=K_ - H__)]
            G[f"Shin_{tag}"] = [tcap(K_, A_, 0.054, 0.034), tell(lerp(K_, A_, 0.30) + V(0, 0.012, 0), (0.054, 0.058, 0.095), axis=A_ - K_)]
            G[f"Foot_{tag}"] = [tcap(A_, B_, 0.036, 0.030), tell(A_ + V(0, 0.018, -0.015), (0.034, 0.04, 0.04)),
                                tcap(V(A_[0], A_[1] + 0.035, A_[2] - 0.03), V(A_[0], A_[1] + 0.045, 0.004), 0.014, 0.008)]
            G[f"Toe_{tag}"] = [tcap(B_, T_, 0.030, 0.022)]

    # zones for body vertex colours
    Z = {b: "suit" for b in G}
    for b in G:
        if b.startswith("Hand_"):
            Z[b] = "glove"
        if b == "Head":
            Z[b] = "hood" if H_ else "skin"
        if b == "Neck":
            Z[b] = "suit" if H_ else "skin"
        if (not H_) and (b.startswith("Clavicle_") or b == "Chest"):
            Z[b] = "suit"

    spec = dict(name=name, kind=kind, J=J, bones=bones, groups=G, zones=Z)
    spec["parts"] = _parts(spec, J, G, H_)
    spec["chains"] = _chains(J, H_)
    spec["palette"] = _palette(H_)
    spec["weapon"] = _weapon(J, H_)
    return spec


def _palette(H_):
    if H_:
        return dict(suit=(0.050, 0.130, 0.122), glove=(0.035, 0.065, 0.07), hood=(0.040, 0.090, 0.095),
                    skin=(0.93, 0.70, 0.56), gold=(0.86, 0.52, 0.08), darkarmor=(0.07, 0.15, 0.15),
                    red=(0.62, 0.02, 0.05), orange=(0.95, 0.38, 0.08), steel=(0.78, 0.82, 0.90), purple=(0.30, 0.10, 0.50),
                    cloth_dark=(0.06, 0.10, 0.11), black=(0.02, 0.025, 0.03))
    return dict(suit=(0.035, 0.040, 0.075), glove=(0.04, 0.05, 0.09), hood=(0.04, 0.04, 0.08), skin=(0.99, 0.80, 0.70),
                gold=(0.90, 0.62, 0.12), steel=(0.34, 0.41, 0.62), steelhi=(0.60, 0.68, 0.88), blue=(0.07, 0.17, 0.62),
                hair=(0.88, 0.60, 0.14), black=(0.02, 0.025, 0.05), darkarmor=(0.30, 0.36, 0.55), red=(0.7, 0.05, 0.1),
                cloth_dark=(0.05, 0.07, 0.16), orange=(0.9, 0.5, 0.1), purple=(0.3, 0.1, 0.5))


def _chains(J, H_):
    """Secondary-motion chains: name -> dict(parent, pts[list of rest joint positions], stiff, damp, radius, kind)."""
    ch = {}
    if H_:
        for s, tag in ((1, "A"), (-1, "B")):
            p0 = V(0.07 * s, 0.135, 1.37)
            d = V(0.05 * s, 0.30, -0.95)
            d = d / np.linalg.norm(d)
            ch[f"Scarf_{tag}"] = dict(parent="Chest", pts=[p0 + d * 0.105 * i for i in range(8)], stiff=0.045, damp=0.965,
                                      width=0.060, thick=0.015, colour="red", taper=0.55)
        for s, tag in ((1, "A"), (-1, "B")):
            p0 = V(0.045 * s, 0.140, 0.99)
            d = V(0.10 * s, 0.30, -0.95)
            d = d / np.linalg.norm(d)
            ch[f"Sash_{tag}"] = dict(parent="Pelvis", pts=[p0 + d * 0.085 * i for i in range(5)], stiff=0.06, damp=0.955,
                                     width=0.040, thick=0.013, colour="red", taper=0.8)
    else:
        for s, tag in ((1, "L"), (-1, "R")):
            p0 = V(0.082 * s, 0.040, 1.52)
            ch[f"Hair_{tag}"] = dict(parent="Head", pts=[p0 + V(0.012 * s, 0.045, -0.085) * i * 0.55 for i in range(4)],
                                     stiff=0.05, damp=0.96, width=0.032, thick=0.020, colour="hair", taper=0.6, tube=True)
        ch["Hair_B"] = dict(parent="Head", pts=[V(0, 0.092, 1.55) + V(0, 0.030, -0.075) * i * 0.6 for i in range(4)],
                            stiff=0.045, damp=0.96, width=0.06, thick=0.03, colour="hair", taper=0.55, tube=True)
        # tabard panels (front / back, left / right halves)
        for fb, y0, ysign in (("F", -0.112, -1), ("B", 0.118, 1)):
            for s, tag in ((1, "L"), (-1, "R")):
                x0 = 0.058 * s
                top = V(x0, y0, 0.93)
                pts = []
                for i in range(5):
                    z = 0.93 - i * 0.135
                    pts.append(V(x0 + 0.020 * s * (i / 4.0), y0 + ysign * (0.012 * i), z))
                ch[f"Tab{fb}{tag}"] = dict(parent="Pelvis", pts=pts, stiff=0.035, damp=0.94, width=0.118, thick=0.012,
                                           colour="blue", taper=1.12, panel=True, side=s)
    return ch


def _weapon(J, H_):
    """Weapon defined in rest-pose coordinates relative to right hand (Hand_R rest frame)."""
    return dict(kind="katana" if H_ else "rapier")


def _parts(spec, J, G, H_):
    """Rigid / fitted armour & clothing parts: list of dict(name, sdf, bbox, h, colour/zone fn name, weights)."""
    P = []
    s_list = ((1, "L"), (-1, "R"))
    sx = lambda p, s: p if s > 0 else mir(p)

    def add(name, fn, lo, hi, h=0.0045, mat="armor", zone="gold", wmode="body", bone=None, sigma=0.010, trim=None, k=None):
        P.append(dict(name=name, sdf=fn, lo=lo, hi=hi, h=h, mat=mat, zone=zone, wmode=wmode, bone=bone, sigma=sigma, trim=trim))

    if H_:
        chest = U(G["Chest"] + G["Spine_02"], 0.03)
        abdo = U(G["Spine_01"] + G["Spine_02"], 0.03)
        add("Hanzo_Cuirass", shell(U(G["Chest"] + G["Spine_02"] + G["Spine_01"], 0.03), 0.013, J["spine1"], (0, 0, 1), 0.09, 0.395,
                                   bands=((0.20, 0.012, 0.004), (0.37, 0.012, 0.004)), edge=0.006),
            (-0.26, -0.2, 1.05), (0.26, 0.2, 1.45), zone="darkarmor", trim="gold_edges")
        add("Hanzo_Obi", shell(U(G["Pelvis"] + G["Spine_01"], 0.03), 0.020, V(0, 0, 0.94), (0, 0, 1), 0.0, 0.075,
                               bands=((0.037, 0.014, 0.006),), edge=0.005),
            (-0.24, -0.2, 0.9), (0.24, 0.2, 1.05), zone="gold")
        add("Hanzo_Collar", shell(U(G["Neck"] + G["Chest"][3:5] + [tcap((0, 0, 1.40), (0, 0, 1.50), 0.06)], 0.03), 0.021, V(0, 0, 1.30), (0, 0, 1), 0.075, 0.235,
                                  bands=((0.14, 0.03, 0.008),), edge=0.010),
            (-0.28, -0.2, 1.33), (0.28, 0.2, 1.62), h=0.005, mat="cloth", zone="red", wmode="body")
        add("Hanzo_Hachigane", (lambda base: (lambda P: smax(smax(base(P), P[..., 1] + 0.015, 0.006), np.abs(P[..., 0]) - 0.072, 0.006)))(shell(G["Head"][0], 0.009, V(0, 0, 1.60), (0, 0, 1), 0.052, 0.088, edge=0.004)),
            (-0.15, -0.2, 1.62), (0.15, 0.1, 1.76), h=0.0035, zone="gold", wmode="rigid", bone="Head", trim="front_only")
        for s, tag in s_list:
            S_, E_, W_, HT_, H__, K_, A_, B_, T_ = (sx(J[n], s) for n in ("S", "E", "W", "HT", "H", "K", "A", "B", "T"))
            axf = (W_ - E_) / np.linalg.norm(W_ - E_)
            add(f"Hanzo_Bracer_{tag}", shell(U(G[f"Forearm_{tag}"], 0.02), 0.014, E_, axf, 0.045, 0.255,
                                             bands=((0.06, 0.010, 0.006), (0.235, 0.010, 0.006), (0.15, 0.012, 0.004)), edge=0.005),
                (min(E_[0], W_[0]) - 0.09, -0.15, 0.78), (max(E_[0], W_[0]) + 0.09, 0.1, 1.15), h=0.004, zone="gold", wmode="body", sigma=0.006)
            # pauldron: layered lames
            c0 = S_ + V(0.045 * s, 0.0, 0.025)
            lames = []
            for i, (dz, rr) in enumerate(((0.0, 1.0), (-0.032, 0.93), (-0.062, 0.84))):
                lames.append(tell(c0 + V(0.010 * s * i, 0.0, dz), (0.098 * rr, 0.108 * rr, 0.052), axis=(0.45 * s, 0, 0.9), hint=(0, 1, 0)))
            add(f"Hanzo_Pauldron_{tag}", U(lames, 0.004), tuple(c0 - V(0.16, 0.16, 0.14)), tuple(c0 + V(0.16, 0.16, 0.10)), h=0.0045,
                zone="darkarmor", wmode="rigid", bone=f"Clavicle_{tag}", trim="pauldron")
            ax = (A_ - K_) / np.linalg.norm(A_ - K_)
            add(f"Hanzo_Greave_{tag}", shell(U(G[f"Shin_{tag}"], 0.02), 0.010, K_, ax, 0.035, 0.40,
                                             bands=((0.045, 0.014, 0.007), (0.38, 0.012, 0.006), (0.20, 0.016, 0.004)), edge=0.005),
                (K_[0] - 0.12, -0.17, 0.0), (K_[0] + 0.12, 0.12, 0.54), h=0.0045, zone="gold", wmode="body", sigma=0.006)
            add(f"Hanzo_Kneecap_{tag}", tell(K_ + V(0, -0.052, 0.0), (0.060, 0.045, 0.062)), tuple(K_ - V(0.1, 0.14, 0.1)), tuple(K_ + V(0.1, 0.05, 0.1)),
                h=0.004, zone="gold", wmode="rigid", bone=f"Shin_{tag}")
            fvec = (B_ - A_)
            add(f"Hanzo_Boot_{tag}", shell(U(G[f"Foot_{tag}"] + G[f"Toe_{tag}"], 0.02), 0.009, A_ + V(0, 0.07, 0), (0, -1, 0), 0.0, 0.30,
                                           bands=((0.09, 0.012, 0.004),), edge=0.005),
                (A_[0] - 0.1, -0.26, 0.0), (A_[0] + 0.1, 0.14, 0.18), h=0.0045, zone="gold", wmode="body", sigma=0.006, trim="toecap")
            add(f"Hanzo_Glove_Plate_{tag}", shell(U(G[f"Hand_{tag}"], 0.01), 0.008, W_, (HT_ - W_) / np.linalg.norm(HT_ - W_), 0.01, 0.12, edge=0.004),
                (W_[0] - 0.1, -0.2, 0.55), (W_[0] + 0.1, 0.1, 0.95), h=0.0035, zone="darkarmor", wmode="rigid", bone=f"Hand_{tag}")
        # sheathed back sword
        sh0, sh1 = V(0.06, 0.150, 1.18), V(-0.09, 0.162, 1.50)
        add("Hanzo_Scabbard", U([tcap(sh0, sh1, 0.020, 0.018), tcap(sh1, sh1 + (sh1 - sh0) * 0.12, 0.018, 0.016)], 0.01),
            (-0.18, 0.1, 1.1), (0.15, 0.22, 1.62), h=0.004, zone="black", wmode="rigid", bone="Chest", trim="scabbard")
    else:
        add("Char2_Breastplate", shell(U(G["Chest"] + G["Spine_02"], 0.03), 0.014, J["spine1"], (0, 0, 1), 0.12, 0.34,
                                       bands=((0.215, 0.012, 0.004),), edge=0.007),
            (-0.22, -0.2, 1.05), (0.22, 0.2, 1.4), zone="steel", trim="steel_edges")
        add("Char2_Waist_Belt", shell(U(G["Spine_01"] + G["Pelvis"], 0.03), 0.014, V(0, 0, 0.935), (0, 0, 1), 0.0, 0.050,
                                      bands=((0.025, 0.010, 0.005),), edge=0.004),
            (-0.2, -0.2, 0.9), (0.2, 0.2, 1.0), h=0.004, zone="gold")
        add("Char2_Gorget", shell(U(G["Neck"], 0.03), 0.014, J["neck"], (0, 0, 1), -0.012, 0.045, edge=0.004),
            (-0.1, -0.1, 1.3), (0.1, 0.1, 1.44), h=0.003, zone="steel")
        for s, tag in s_list:
            S_, E_, W_, HT_, H__, K_, A_, B_, T_ = (sx(J[n], s) for n in ("S", "E", "W", "HT", "H", "K", "A", "B", "T"))
            axf = (W_ - E_) / np.linalg.norm(W_ - E_)
            add(f"Char2_Vambrace_{tag}", shell(U(G[f"Forearm_{tag}"], 0.02), 0.011, E_, axf, 0.05, 0.255,
                                               bands=((0.06, 0.010, 0.005), (0.24, 0.010, 0.005)), edge=0.005),
                (min(E_[0], W_[0]) - 0.08, -0.15, 0.78), (max(E_[0], W_[0]) + 0.08, 0.1, 1.1), h=0.004, zone="steel", sigma=0.006)
            add(f"Char2_Elbow_{tag}", tell(E_ + V(0.0, 0.025, 0.0), (0.045, 0.045, 0.05)), tuple(E_ - V(0.1, 0.1, 0.1)), tuple(E_ + V(0.1, 0.1, 0.1)),
                h=0.0035, zone="steel", wmode="rigid", bone=f"Forearm_{tag}")
            c0 = S_ + V(0.030 * s, 0.0, 0.020)
            lames = [tell(c0 + V(0.006 * s * i, 0.0, dz), (0.082 * rr, 0.092 * rr, 0.045), axis=(0.5 * s, 0, 0.85), hint=(0, 1, 0))
                     for i, (dz, rr) in enumerate(((0.0, 1.0), (-0.028, 0.92), (-0.054, 0.82)))]
            add(f"Char2_Pauldron_{tag}", U(lames, 0.004), tuple(c0 - V(0.14, 0.14, 0.12)), tuple(c0 + V(0.14, 0.14, 0.09)), h=0.0042,
                zone="steel", wmode="rigid", bone=f"Clavicle_{tag}", trim="steel_edges")
            ax = (A_ - K_) / np.linalg.norm(A_ - K_)
            add(f"Char2_Knee_{tag}", tell(K_ + V(0, -0.040, 0.0), (0.050, 0.040, 0.058)), tuple(K_ - V(0.1, 0.12, 0.1)), tuple(K_ + V(0.1, 0.04, 0.1)),
                h=0.0035, zone="steel", wmode="rigid", bone=f"Shin_{tag}")
            add(f"Char2_Boot_{tag}", shell(U(G[f"Shin_{tag}"] + G[f"Foot_{tag}"] + G[f"Toe_{tag}"], 0.02), 0.0075, K_ + V(0, 0, -0.12), (0, 0, -1), 0.0, 0.40,
                                           bands=((0.37, 0.012, 0.005),), edge=0.006),
                (K_[0] - 0.1, -0.24, 0.0), (K_[0] + 0.1, 0.13, 0.42), h=0.0038, zone="black", sigma=0.006, trim="boot")
            add(f"Char2_Gauntlet_{tag}", shell(U(G[f"Hand_{tag}"], 0.01), 0.010, W_, (HT_ - W_) / np.linalg.norm(HT_ - W_), 0.0, 0.14, edge=0.004),
                (W_[0] - 0.1, -0.2, 0.55), (W_[0] + 0.1, 0.1, 0.9), h=0.0035, zone="steel", wmode="rigid", bone=f"Hand_{tag}")
        add("Char2_Scabbard", U([tcap(V(0.115, 0.045, 0.93), V(0.17, 0.20, 0.70), 0.018, 0.014)], 0.01),
            (0.05, 0.0, 0.62), (0.25, 0.3, 1.0), h=0.004, zone="black", wmode="rigid", bone="Pelvis")
        # hair cap (rigid on head): solid cap with face opening + bangs line; bob length at back
        def hair_cap(Pp):
            outer = U([tell((0, 0.004, 1.556), (0.103, 0.112, 0.124)), tell((0, 0.040, 1.515), (0.099, 0.102, 0.122))], 0.02)(Pp)
            d = smax(outer, 1.468 - Pp[..., 2], 0.008)
            opening = box(Pp, (0.0, -0.17, 1.40), (0.073, 0.15, 0.178), rnd=0.01)   # clears face below the bangs (z<1.578)
            return smax(d, -opening, 0.006)
        add("Char2_Hair_Cap", hair_cap, (-0.16, -0.2, 1.38), (0.16, 0.2, 1.72), h=0.0035, mat="hair", zone="hair", wmode="rigid", bone="Head")
    return P
