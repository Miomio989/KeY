"""
KeY pipeline v2 - SDF modelling library (pure numpy / scipy / scikit-image, no bpy).

Seamless organic character bodies are built as a smooth-union of tapered capsules and ellipsoids
(signed distance fields) and polygonised with marching cubes.  The result is a single watertight
surface: limbs can never detach, joints blend like real anatomy, and armour shells are produced as
dilated copies of the very same limb primitives (so plates always hug the body, nothing floats).
"""
import numpy as np
from scipy import sparse
from skimage import measure


class Grid:
    def __init__(self, lo, hi, h):
        self.lo = np.array(lo, np.float32)
        self.hi = np.array(hi, np.float32)
        self.h = float(h)
        n = (np.ceil((self.hi - self.lo) / self.h).astype(int) + 1)
        xs = [self.lo[i] + np.arange(n[i], dtype=np.float32) * self.h for i in range(3)]
        X, Y, Z = np.meshgrid(*xs, indexing="ij")
        self.P = np.stack([X, Y, Z], -1)
        self.shape = tuple(int(v) for v in n)


def _nrm(v):
    return np.sqrt((v * v).sum(-1))


def capsule(P, a, b, ra, rb=None):
    """Tapered capsule (round cone, approximate SDF)."""
    rb = ra if rb is None else rb
    a = np.asarray(a, np.float32)
    b = np.asarray(b, np.float32)
    ab = b - a
    L2 = float(ab @ ab) + 1e-9
    t = np.clip(((P - a) @ ab) / L2, 0.0, 1.0)
    c = a + t[..., None] * ab
    return _nrm(P - c) - (ra + (rb - ra) * t)


def ellipsoid(P, c, r, R=None):
    c = np.asarray(c, np.float32)
    r = np.asarray(r, np.float32)
    q = P - c
    if R is not None:
        q = q @ np.asarray(R, np.float32)
    k0 = _nrm(q / r)
    k1 = _nrm(q / (r * r))
    return k0 * (k0 - 1.0) / np.maximum(k1, 1e-6)


def rot_from_axis(axis_y, hint=(0, 0, 1)):
    """Rotation matrix whose local Y axis = axis_y (columns are the local axes in world space)."""
    y = np.asarray(axis_y, np.float32)
    y = y / (np.linalg.norm(y) + 1e-9)
    h = np.asarray(hint, np.float32)
    x = np.cross(h, y)
    if np.linalg.norm(x) < 1e-4:
        x = np.cross((1, 0, 0), y)
    x = x / np.linalg.norm(x)
    z = np.cross(x, y)
    return np.stack([x, y, z], 1)


def box(P, c, half, rnd=0.0, R=None):
    q = P - np.asarray(c, np.float32)
    if R is not None:
        q = q @ np.asarray(R, np.float32)
    d = np.abs(q) - (np.asarray(half, np.float32) - rnd)
    return _nrm(np.maximum(d, 0.0)) + np.minimum(np.max(d, -1), 0.0) - rnd


def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b * (1 - h) + a * h - k * h * (1 - h)


def smax(a, b, k):
    return -smin(-a, -b, k)


def union(parts, k=0.02):
    out = parts[0]
    for p in parts[1:]:
        out = smin(out, p, k)
    return out


def slab(P, origin, axis, s0, s1, k=0.004):
    """Positive outside the slab s0<=s<=s1 measured along unit axis from origin (soft edges)."""
    ax = np.asarray(axis, np.float32)
    ax = ax / np.linalg.norm(ax)
    s = (P - np.asarray(origin, np.float32)) @ ax
    return smax(s0 - s, s - s1, k)


def mesh_from_sdf(vol, grid, smooth_iters=3):
    """Marching cubes -> (verts, faces) in world coordinates, outward-facing, lightly Taubin-smoothed."""
    verts, faces, _, _ = measure.marching_cubes(vol, level=0.0, spacing=(grid.h,) * 3, allow_degenerate=False)
    verts = verts.astype(np.float32) + grid.lo
    # make sure winding is outward
    cen = verts.mean(0)
    tri = verts[faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    fc = tri.mean(1) - cen
    if (n * fc).sum() < 0:
        faces = faces[:, ::-1].copy()
    if smooth_iters:
        verts = taubin(verts, faces, smooth_iters)
    return verts, faces.astype(np.int32)


def taubin(verts, faces, iters=3, lam=0.5, mu=-0.53):
    n = len(verts)
    i = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2], faces[:, 1], faces[:, 2], faces[:, 0]])
    j = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0], faces[:, 0], faces[:, 1], faces[:, 2]])
    A = sparse.coo_matrix((np.ones(len(i), np.float32), (i, j)), shape=(n, n)).tocsr()
    A.data[:] = 1.0
    deg = np.asarray(A.sum(1)).ravel()
    deg[deg == 0] = 1.0
    Dinv = sparse.diags(1.0 / deg)
    W = Dinv @ A
    v = verts.copy()
    for _ in range(iters):
        v = v + lam * (W @ v - v)
        v = v + mu * (W @ v - v)
    return v.astype(np.float32)


def sample(fn_list, pts):
    """Evaluate SDF callables (taking P array) at arbitrary points (N,3)."""
    return np.stack([f(pts) for f in fn_list], 0)


def softmax_weights(dists, sigma=0.006):
    """dists: (G, N) signed distances per group -> (G, N) normalised weights favouring nearest group."""
    d = dists - dists.min(0, keepdims=True)
    w = np.exp(-d / sigma)
    return w / w.sum(0, keepdims=True)


def decimate_grid_mesh(verts, faces):
    return verts, faces
