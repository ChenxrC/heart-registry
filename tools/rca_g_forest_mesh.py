"""A single closed surface for a rooted, moving coronary tree, in CTA XYZ mm.

Radii are illustrative. The surface is extracted once, in the reference pose.
Its topology and vertex identities remain fixed. A weighted displacement skin
provides attachment targets for an overlapping-cluster ARAP solve. This is a
geometric prior, not a patient-specific material law or a lumen measurement.
"""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist
from skimage.measure import marching_cubes

ANCHOR = 0.05
ITERATIONS = 5
ROOT_TOL_MM = 0.01


def _length(a):
    return np.linalg.norm(a, axis=-1)


def _rot(cov):
    # Row-vector convention: argmin_R sum ||x R - y||^2, cov = x^T y.
    u, _, vt = np.linalg.svd(cov)
    u[..., :, -1] *= np.where(np.linalg.det(u @ vt) < 0, -1.0, 1.0)[..., None]
    return u @ vt


def _tree(reference, motion, roots, radii):
    names = set(reference)
    if (
        "M" not in names
        or set(motion) != names
        or set(roots) != names - {"M"}
        or set(radii) != names
    ):
        raise ValueError("Expected one main trunk M and direct branches with radii")
    ids = ["M"] + [i for i in reference if i != "M"]
    ref = {k: np.asarray(reference[k], float) for k in ids}
    mov = {k: np.asarray(motion[k], float) for k in ids}
    n = mov["M"].shape[0] if mov["M"].ndim == 3 else 0
    if not n:
        raise ValueError("No time samples")
    gap = 0.0
    for k in ids:
        x, y, r = ref[k], mov[k], float(radii[k])
        if (
            x.ndim != 2
            or x.shape[1] != 3
            or len(x) < 2
            or y.shape != (n, *x.shape)
            or not np.isfinite(x).all()
            or not np.isfinite(y).all()
            or not np.isfinite(r)
            or r <= 0
            or np.min(_length(np.diff(x, axis=0))) < 1e-6
            or np.min(_length(np.diff(y, axis=1))) < 1e-6
        ):
            raise ValueError(f"Invalid samples or radius for {k}")
        if k != "M":
            j = roots[k]
            if not isinstance(j, (int, np.integer)) or not 0 <= j < len(ref["M"]):
                raise ValueError("Invalid attachment index")
            gap = max(
                gap,
                float(_length(x[0] - ref["M"][j])),
                float(_length(y[:, 0] - mov["M"][:, j]).max()),
            )
    if gap > ROOT_TOL_MM:
        raise ValueError(f"Detached branch at its attachment ({gap:.4g} mm)")
    return ids, ref, mov, gap


def _surface(ref, radii, pitch):
    # Evaluate an exact capsule field only near segments, without a dense
    # coordinate grid. Outside this band only the sign is used.
    xyz = np.concatenate(list(ref.values()))
    pad = max(radii.values()) + 3 * pitch
    origin = xyz.min(0) - pad
    size = np.ceil((xyz.max(0) + pad - origin) / pitch).astype(int) + 1
    if np.prod(size.astype(float)) > 48e6:
        raise ValueError("Surface grid exceeds local memory budget")
    dist = np.full(tuple(size), 2 * pitch, dtype=np.float32)
    for k, line in ref.items():
        r = radii[k]
        p = line - origin
        for a, b in zip(p[:-1], p[1:], strict=True):
            low = np.maximum(
                0, np.floor((np.minimum(a, b) - r) / pitch).astype(int) - 1
            )
            high = np.minimum(
                size, np.ceil((np.maximum(a, b) + r) / pitch).astype(int) + 2
            )
            sl = tuple(slice(i, j) for i, j in zip(low, high))
            u = b - a
            ranges = [np.arange(lo, hi) * pitch - c for lo, hi, c in zip(low, high, a)]
            # Subdivide very long source segments upstream to keep blocks small.
            if np.prod(high - low) > 4e6:
                raise ValueError("Undersampled line, resample the centerline first")
            dx, dy, dz = (
                ranges[0][:, None, None],
                ranges[1][None, :, None],
                ranges[2][None, None, :],
            )
            t = np.clip((dx * u[0] + dy * u[1] + dz * u[2]) / (u @ u), 0, 1)
            sdf = (
                np.sqrt(
                    (dx - t * u[0]) ** 2 + (dy - t * u[1]) ** 2 + (dz - t * u[2]) ** 2
                )
                - r
            )
            np.minimum(dist[sl], sdf, out=dist[sl])
    x, f, _, _ = marching_cubes(dist, 0.0, spacing=(pitch,) * 3, allow_degenerate=False)
    x = x.astype(float) + origin
    f = f.astype(np.int32)
    if _volume(x, f) < 0:
        f = f[:, ::-1].copy()
    return x, f


def _volume(x, f):
    a, b, c = (x[i] for i in f.T)
    return float(np.einsum("ij,ij->", a - x.mean(0), np.cross(b - a, c - a)) / 6.0)


def _edges(x, f):
    f = f.astype(np.int64, copy=False)
    edges = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    # Encoded edges avoid a slow row-wise unique on many triangle pairs.
    n = len(x)
    lo, hi = edges.min(1), edges.max(1)
    unique, idx, count = np.unique(
        lo.astype(np.int64) * n + hi, return_inverse=True, return_counts=True
    )
    pairs = np.column_stack([unique // n, unique % n])
    if (
        np.any(lo == hi)
        or np.any(count != 2)
        or np.any(np.bincount(idx, weights=np.sign(edges[:, 0] - edges[:, 1])))
    ):
        raise ValueError("Open or inconsistently wound surface")
    adj = sparse.csr_matrix((np.ones(len(pairs)), pairs.T), shape=(n, n))
    if (
        sparse.csgraph.connected_components(adj, directed=False, return_labels=False)
        != 1
    ):
        raise ValueError("Vessel surface is disconnected")
    if n - len(pairs) + len(f) != 2:
        raise ValueError("Unexpected handles in the reference vessel tree")
    return pairs


def _smooth(x, edges):
    # Relax near-collapsed marching-cubes edges with alternating shrink/expand steps.
    a = sparse.csr_matrix((np.ones(len(edges)), edges.T), shape=(len(x), len(x)))
    a = a + a.T
    a = sparse.diags(1.0 / np.asarray(a.sum(1)).ravel()) @ a
    for _ in range(3):
        x = x + 0.52 * (a @ x - x)
        x = x - 0.5 * (a @ x - x)
    return x


def _weights(x, c, ids, r):
    # Compact partition of unity. Radius-normalized distances assign a colour,
    # while weights decay smoothly across the branch ostium.
    tree = cKDTree(c)
    d, j = tree.query(x, k=min(16, len(c)))
    labels = ids[j[np.arange(len(x)), np.argmin(d / r[j], axis=1)]]
    sigma = max(0.65, min(1.25, float(np.median(r)) * 1.45))
    weight = (
        np.exp(-0.5 * (d / sigma) ** 2)
        * np.maximum(0, 1 - (d / (d[:, [-1]] + 0.01)) ** 2) ** 2
    )
    if np.min(weight.sum(1)) < 1e-16:
        raise ValueError("Reference centerline sampling too sparse")
    weight /= weight.sum(1, keepdims=True)
    w = sparse.csr_matrix(
        (weight.ravel(), j.ravel(), np.arange(len(x) + 1) * d.shape[1]),
        shape=(len(x), len(c)),
    )
    return w, labels.astype(np.int32)


class _ARAP:
    """Local-global solver using positive edge weights and overlapping clusters.

    D is the oriented edge matrix weighted by the ratio of median to local
    edge length (clipped to 0.4–3). This penalizes fractional changes even
    on the shorter edges at bifurcations. H averages endpoint cluster weights. For
    reference X, skin targets G, vertices Y and rotations R, minimize
       sum_e,k H_ek ||(DY)_e - (DX)_e R_k||^2 + ANCHOR ||Y-G||^2.
    Rotations are fitted by weighted Procrustes. Each global update uses the
    same sparse factorization. H is applied without materializing E x K.
    """

    def __init__(self, x, edges, centers, weights):
        self.x = x
        self.c = centers
        self.w = weights
        n = len(edges)
        self.d = sparse.csr_matrix(
            (np.tile([-1.0, 1.0], n), edges.ravel(), 2 * np.arange(n + 1)),
            shape=(n, len(x)),
        )
        self.h = abs(self.d) * 0.5
        lengths = _length(self.d @ x)
        self.d = sparse.diags(np.clip(np.median(lengths) / lengths, 0.4, 3.0)) @ self.d
        self.dx = self.d @ x
        self.constant = float(np.sum(self.dx**2))
        self.factor = splu((self.d.T @ self.d + ANCHOR * sparse.eye(len(x))).tocsc())

    def local(self, y, g):
        dy = self.d @ y
        xy = (self.dx[:, :, None] * dy[:, None, :]).reshape(len(dy), 9)
        cov = (self.w.T @ (self.h.T @ xy)).reshape(-1, 3, 3)
        rot = _rot(cov)
        edge_rot = (self.h @ (self.w @ rot.reshape(-1, 9))).reshape(-1, 3, 3)
        goal = np.einsum("ij,ijk->ik", self.dx, edge_rot)
        energy = (
            self.constant
            + np.sum(dy * dy)
            - 2 * np.sum(goal * dy)
            + ANCHOR * np.sum((y - g) ** 2)
        )
        return goal, max(float(energy), 0.0)

    def solve(self, active):
        # A common rotation plus weighted residuals reproduces any rigid pose exactly.
        a = self.c - self.c.mean(0)
        rot = _rot(a.T @ (active - active.mean(0)))
        g = self.x @ rot + self.w @ (active - self.c @ rot)
        y = g
        goal, initial = self.local(y, g)
        for _ in range(ITERATIONS):
            y = self.factor.solve(self.d.T @ goal + ANCHOR * g)
            goal, energy = self.local(y, g)
        if energy > initial + 1e-6 * max(1.0, initial):
            raise ValueError("ARAP energy increased")
        return (
            g,
            y,
            dict(
                energy_before_mm2=initial,
                energy_after_mm2=energy,
                anchor_rms_mm=float(np.sqrt(np.mean(_length(y - g) ** 2))),
                anchor_max_mm=float(_length(y - g).max()),
            ),
        )


def _normals(x, f):
    a, b, c = (x[i] for i in f.T)
    return np.cross(b - a, c - a)


def _intersections(x, f, tol=1e-7):
    """Conservative triangle overlap test for faces without shared vertices.

    Circumscribed balls and axis-aligned boxes bound each triangle. Check the
    survivors on both normals, all edge cross-products and in-plane separating
    axes for coplanar triangles. Contacts within the tolerance count as hits.
    """
    tri = x[f]
    center = tri.mean(1)
    max_r = _length(tri - center[:, None]).max()
    tree = cKDTree(center)
    distance = 2 * (max_r + tol)
    # Do not allocate a quadratic candidate array for a collapsed mesh.
    if tree.count_neighbors(tree, distance) > 8_000_000:
        raise ValueError("Surface collision check exceeds candidate budget")
    i, j = tree.query_pairs(distance, output_type="ndarray").T
    lo, hi = (a.T for a in (tri.min(1) - tol, tri.max(1)))
    for a, b in zip(lo, hi):
        valid = (a[i] <= b[j]) & (a[j] <= b[i])
        i, j = i[valid], j[valid]
    distant = ~(f[i, :, None] == f[j, None, :]).any((1, 2))
    i, j = i[distant], j[distant]
    if not len(i):
        return 0
    a, b = tri[i], tri[j]
    ea, eb = (np.roll(p, -1, 1) - p for p in [a, b])
    na, nb = (np.cross(e[:, 0], e[:, 1]) for e in [ea, eb])
    axes = np.concatenate(
        [
            na[:, None],
            nb[:, None],
            np.cross(ea[:, :, None], eb[:, None]).reshape(len(a), 9, 3),
            np.cross(ea, na[:, None]),
            np.cross(eb, nb[:, None]),
        ],
        axis=1,
    )
    pa, pb = (np.einsum("ijk,ilk->ijl", p - a[:, 0:1], axes) for p in [a, b])
    gap = np.maximum(pa.min(1) - pb.max(1), pb.min(1) - pa.max(1))
    return int(np.sum(np.all(gap <= tol * _length(axes), axis=1)))


class _Audit:
    def __init__(self, x, f, edges):
        self.x, self.f, self.e = x, f, edges
        self.normals = _normals(x, f)
        self.areas = 0.5 * _length(self.normals)
        self.lengths = _length(x[edges[:, 0]] - x[edges[:, 1]])
        self.volume = _volume(x, f)
        if min(self.areas) <= 1e-12 or min(self.lengths) <= 1e-8 or self.volume <= 0:
            raise ValueError("Degenerate or inward reference surface")

    def check(self, y, *, collisions=True):
        n = _normals(y, self.f)
        area = 0.5 * _length(n)
        stretch = _length(y[self.e[:, 0]] - y[self.e[:, 1]]) / self.lengths
        a = self.x - self.x.mean(0)
        rot = _rot(a.T @ (y - y.mean(0)))
        # Conservative orientation warning after alignment by one rigid transform.
        flips = np.sum(np.einsum("ij,ij->i", self.normals @ rot, n) <= 0)
        record = dict(
            volume_ratio=float(_volume(y, self.f) / self.volume),
            strain_p95_pct=float(100 * np.percentile(np.abs(stretch - 1), 95)),
            strain_max_pct=float(100 * np.max(np.abs(stretch - 1))),
            area_min_ratio=float(np.min(area / self.areas)),
            area_max_ratio=float(np.max(area / self.areas)),
            reversed_faces=int(flips),
            degenerate_faces=int(np.sum(area < 1e-10)),
        )
        if collisions:
            record["intersection_pairs"] = _intersections(y, self.f)
        return record

    def topology(self):
        return dict(
            vertices=len(self.x),
            faces=len(self.f),
            edges=len(self.e),
            connected=True,
            intersection_pairs=_intersections(self.x, self.f),
            watertight=True,
            euler=2,
            volume_mm3=self.volume,
            area_mm2=float(np.sum(self.areas)),
            min_face_area_mm2=float(np.min(self.areas)),
        )


def _summary(frames):
    summary = dict(
        max_reversed_faces=max(r["reversed_faces"] for r in frames),
        max_degenerate_faces=max(r["degenerate_faces"] for r in frames),
        max_strain_p95_pct=max(r["strain_p95_pct"] for r in frames),
        max_strain_pct=max(r["strain_max_pct"] for r in frames),
        volume_ratio_min=min(r["volume_ratio"] for r in frames),
        volume_ratio_max=max(r["volume_ratio"] for r in frames),
        area_min_ratio=min(r["area_min_ratio"] for r in frames),
        area_max_ratio=max(r["area_max_ratio"] for r in frames),
    )
    if "intersection_pairs" in frames[0]:
        summary["max_intersection_pairs"] = max(r["intersection_pairs"] for r in frames)
    return summary


def quality(reference_vertices, faces, vertices):
    """Check reference topology and repeat sample-wise geometric measurements."""
    x = np.asarray(reference_vertices, float)
    f = np.asarray(faces)
    y = np.asarray(vertices)
    if (
        x.ndim != 2
        or x.shape[1] != 3
        or y.ndim != 3
        or y.shape[1:] != x.shape
        or not len(y)
        or f.ndim != 2
        or f.shape[1] != 3
        or not len(f)
        or f.dtype.kind not in "iu"
        or np.max(f) >= len(x)
        or np.min(f) < 0
        or not np.isfinite(y).all()
        or not np.isfinite(x).all()
    ):
        raise ValueError("Invalid triangle mesh")
    audit = _Audit(x, f, _edges(x, f))
    frames = [audit.check(a.astype(float)) for a in y]
    return dict(reference=audit.topology(), frames=frames, summary=_summary(frames))


def _clearance(ids, ref, roots, sample_r):
    # Geodesic distance along the tree excludes neighboring tube pieces at a fork.
    trunk = np.r_[0.0, np.cumsum(_length(np.diff(ref["M"], axis=0)))]
    attach = []
    branch = []
    labels = []
    for i, k in enumerate(ids):
        d = np.r_[0.0, np.cumsum(_length(np.diff(ref[k], axis=0)))]
        attach.append(trunk if k == "M" else np.full(len(d), trunk[roots[k]]))
        branch.append(np.zeros_like(d) if k == "M" else d)
        labels.append(np.full(len(d), i))
    a, b, segment = map(np.concatenate, (attach, branch, labels))
    j, k = np.triu_indices(len(a), 1)
    dist = np.where(
        segment[j] == segment[k],
        np.abs(a[j] - a[k]) + np.abs(b[j] - b[k]),
        np.abs(a[j] - a[k]) + b[j] + b[k],
    )
    radius = sample_r[j] + sample_r[k]
    mask = dist > 3 * radius
    if not mask.any():
        return lambda _: None
    cutoff = radius[mask]

    def measure(c):
        return float(np.min(pdist(c)[mask] - cutoff))

    return measure


def build(reference, motion, roots, radii):
    """Return reference, vertices[T,V,3], faces[F,3], per-vertex labels, ids, qc.

    The branch keys in reference define the label order, after trunk M. XYZ
    coordinates are in millimetres. No input arrays or persistent state are changed.
    """
    ids, ref, mov, gap = _tree(reference, motion, roots, radii)
    radii = {k: float(radii[k]) for k in ids}
    area = sum(
        2 * np.pi * radii[k] * _length(np.diff(ref[k], axis=0)).sum()
        + 4 * np.pi * radii[k] ** 2
        for k in ids
    )
    pitch = round(
        max(np.sqrt(1.64 * area / 25000.0), min(0.36, min(radii.values()) * 0.52)), 3
    )
    for attempt in range(5):
        if pitch <= 0 or pitch > 0.67 * min(radii.values()):
            raise ValueError("Tube too thin for the display mesh budget")
        x, f = _surface(ref, radii, pitch)
        if len(x) <= 30000:
            try:
                edges = _edges(x, f)
                break
            except ValueError:
                # Small grid-alignment changes can remove a one-cell tunnel at a
                # narrow junction. Always reject unresolved holes or handles.
                if attempt == 4:
                    raise
                pitch *= 0.986
                continue
        pitch *= 1.06 * np.sqrt(len(x) / 29000.0)
    else:
        raise ValueError("Surface resolution exceeds budget")
    x = _smooth(x, edges).astype(np.float32).astype(float)
    audit = _Audit(x, f, edges)
    centers = np.concatenate([ref[k] for k in ids])
    tracks = np.concatenate([mov[k] for k in ids], axis=1)
    sample_id = np.concatenate([np.full(len(ref[k]), j) for j, k in enumerate(ids)])
    sample_r = np.array([radii[k] for k in ids])[sample_id]
    clearance = _clearance(ids, ref, roots, sample_r)
    weights, labels = _weights(x, centers, sample_id, sample_r)
    if len(set(labels)) != len(ids):
        raise ValueError("One or more branches disappear in the surface")
    arap = _ARAP(x, edges, centers, weights)
    frames = []
    vertices = np.empty((len(tracks), len(x), 3), dtype=np.float32)
    for i, row in enumerate(tracks):
        raw, active, cost = arap.solve(row)
        vertices[i] = active
        frames.append(
            dict(
                step=i + 1,
                before=audit.check(raw, collisions=False),
                after=audit.check(vertices[i].astype(float)),
                clearance_mm=clearance(row),
                **cost,
            )
        )
    gaps = [r["clearance_mm"] for r in frames if r["clearance_mm"] is not None]
    qc = dict(
        reference=dict(
            **audit.topology(), pitch_mm=float(pitch), clearance_mm=clearance(centers)
        ),
        frames=frames,
        root_gap_max_mm=gap,
        iterations=ITERATIONS,
        anchor_weight=ANCHOR,
        before=_summary([r["before"] for r in frames]),
        after=_summary([r["after"] for r in frames]),
        clearance_min_mm=min(gaps, default=None),
        anchor_max_mm=max(r["anchor_max_mm"] for r in frames),
        energy_before_mm2=sum(r["energy_before_mm2"] for r in frames),
        energy_after_mm2=sum(r["energy_after_mm2"] for r in frames),
        limitations=[
            "Radii are illustrative. ARAP energy is a geometric cost, not material strain energy.",
            "Reversals compare normals after global rigid alignment; large local rotations can trigger a warning.",
            "Clearance samples centre distances minus display radii for pairs separated along the tree by more than three summed radii. This is not an exhaustive self-intersection test.",
            "Intersection pairs count contacts between triangles without shared vertices at 1e-7 mm tolerance in the reference and final poses. Adjacent triangles are excluded.",
            "Only supplied samples are checked. No guarantee between samples.",
        ],
    )
    return dict(
        reference=x.astype(np.float32),
        vertices=vertices,
        faces=f,
        labels=labels,
        ids=ids,
        qc=qc,
    )
