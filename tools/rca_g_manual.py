"""In-memory XA fork review, independent of CTA curves and fitted poses.

parse returns private native detector coordinates. Only report returns shareable
scalar diagnostics. S2 and S3 use the same projection convention as proj.project.
"""

import numpy as np

if __package__:
    from . import rca_e_projection as proj
else:
    import rca_e_projection as proj


SCHEMA = "rca-g-fork-review-v1"
# A fixed zero-centred ridge prior, in units of one frame's normal constraint.
RIDGE = 1.0 / 36.0


def _check(valid):
    if not valid:
        raise ValueError("Malformed or mismatched G fork review")


def _fields(record, *keys):
    _check(isinstance(record, dict) and set(record) == set(keys))


def _pair(value):
    _check(isinstance(value, list) and len(value) == 2)
    _check(all(type(x) is int and 0 < x < 2**53 for x in value))
    return tuple(value)


def _point(value):
    if value is None:
        return
    _check(isinstance(value, list) and len(value) == 2)
    # UI clamps both axes before rounding to a tenth of a preview pixel.
    _check(
        all(
            type(x) in (int, float) and 0 <= x <= 239 and round(x, 1) == x
            for x in value
        )
    )


def parse(payload, expected_pairs):
    """Validate a JSON-decoded export against the ordered S2/S3 review list.

    Return ({(f2, f3): {"A" or "B": 2x2 native XY array}}, scalar counts).
    Only explicit same-fork decisions contribute. Directions are never landmarks.
    """
    _fields(payload, "schema", "views", "grid", "frame_base", "pairs")
    _check(payload["schema"] == SCHEMA and _pair(payload["views"]) == (2, 3))
    _check(_pair(payload["grid"]) == (240, 240))
    _check(type(payload["frame_base"]) is int and payload["frame_base"] == 1)
    expected = []
    for key in expected_pairs:
        _check(isinstance(key, (tuple, list)))
        expected.append(_pair(list(key)))
    # A reused frame could leak a training landmark into a held frame pair.
    _check(
        expected and all(len({k[v] for k in expected}) == len(expected) for v in (0, 1))
    )
    pairs = payload["pairs"]
    _check(isinstance(pairs, list) and len(pairs) == len(expected))
    confirmed = {}
    counts = dict(pairs=len(pairs), same=0, different=0, unclear=0, pending=0, blank=0)
    for pair, frames in zip(pairs, expected, strict=True):
        _fields(pair, "frames", "branches")
        _check(_pair(pair["frames"]) == frames)
        branches = pair["branches"]
        _check(isinstance(branches, list) and len(branches) == 2)
        keep = {}
        for name, branch in zip(("A", "B"), branches, strict=True):
            _fields(branch, "id", "roots", "directions", "decision")
            _check(branch["id"] == name)
            roots, directions = branch["roots"], branch["directions"]
            choice = branch["decision"]
            _check(choice in (None, "same", "different", "unclear"))
            _check(
                all(isinstance(t, list) and len(t) == 2 for t in (roots, directions))
            )
            for root, direction in zip(roots, directions, strict=True):
                _point(root)
                _point(direction)
                _check(direction is None or (root is not None and direction != root))
            if choice in ("same", "different"):
                _check(all(roots))
            counts[choice or ("pending" if any(roots) else "blank")] += 1
            if choice == "same":
                xy = proj.native(roots)
                _check(not any(np.array_equal(xy, other) for other in keep.values()))
                keep[name] = xy
        if keep:
            confirmed[frames] = keep
    return confirmed, dict(counts, confirmed_frames=len(confirmed))


def _camera(cam):
    """Return source, centre ray and derivatives w.r.t. native x and y pixels."""
    angles = np.asarray(cam["angles"], float)
    pitch = np.asarray(cam["pitch"], float)
    sid, sod = float(cam["sid"]), float(cam["sod"])
    if (
        angles.shape != (2,)
        or pitch.shape != (2,)
        or not np.isfinite([*angles, *pitch, sid, sod]).all()
        or (pitch <= 0).any()
        or not 0 < sod < sid
    ):
        raise ValueError("Invalid XA geometry")
    a, b = np.deg2rad(angles)
    sa, ca, sb, cb = np.sin(a), np.cos(a), np.sin(b), np.cos(b)
    n = np.array([sa, -ca * cb, ca * sb])
    uv = np.array([[ca, sa * cb, -sa * sb], [0, -sb, -cb]])
    return -sod * n, n, uv * (pitch[::-1] / sid)[:, None]


def _residual(cameras, points, shift):
    """Two exact signed point-line distances and unit S3 line normals."""
    (s2, n2, d2), (s3, n3, d3) = cameras
    a = n2 + (points[:, 0] - 255.5) @ d2
    b = n3 + (points[:, 1] - shift - 255.5) @ d3
    base = s3 - s2
    r = np.cross(a, b) @ base
    g2 = np.cross(b, base) @ d2.T
    g3 = np.cross(base, a) @ d3.T
    norms = np.column_stack([np.linalg.norm(g, axis=1) for g in (g2, g3)])
    if not np.isfinite(norms).all() or (norms < 1e-10).any():
        raise ValueError("Coincident XA sources or singular epipolar lines")
    return r[:, None] / norms, g3 / norms[:, 1, None]


def _fit(training):
    """Minimize S3 line-normal errors with equal frame weight and a zero prior."""
    matrix = np.zeros((2, 2))
    rhs = np.zeros(2)
    for distances, normals in training:
        matrix += normals.T @ normals / len(normals)
        rhs += normals.T @ distances[:, 1] / len(normals)
    values = np.linalg.eigvalsh(matrix)
    return np.linalg.solve(matrix + RIDGE * np.eye(2), rhs), max(
        0.0, values[0] / values[1]
    )


def _summary(distances):
    # Directional means weight each frame equally, including frames with two roots.
    means = np.array([np.abs(d).mean(axis=0) for d in distances])
    per_root = np.abs(np.vstack(distances)).mean(axis=1)
    return dict(
        mean_px=round(float(means.mean()), 4),
        s2_mean_px=round(float(means[:, 0].mean()), 4),
        s3_mean_px=round(float(means[:, 1].mean()), 4),
        root_p95_px=round(float(np.percentile(per_root, 95)), 4),
    )


def report(payload, expected_pairs, cams):
    """No CTA inputs. Leave all roots from one complete XA frame pair out at once."""
    confirmed, counts = parse(payload, expected_pairs)
    out = dict(status="unavailable", counts=counts, raw=None, held=None, delta_px=None)
    if not confirmed:
        return dict(out, reason="no_confirmed_roots")
    if len(cams) != 2:
        raise ValueError("Expected cameras in S2, S3 order")
    cameras = [_camera(c) for c in cams]
    points = [np.stack(list(roots.values())) for roots in confirmed.values()]
    constraints = [_residual(cameras, p, np.zeros(2)) for p in points]
    raw = [d for d, _ in constraints]
    out["raw"] = _summary(raw)
    if len(points) < 2:
        return dict(out, status="raw_only", reason="insufficient_confirmed_frames")
    held, norms, ratios = [], [], []
    for i, pair in enumerate(points):
        shift, ratio = _fit(constraints[:i] + constraints[i + 1 :])
        norms.append(float(np.linalg.norm(shift)))
        ratios.append(ratio)
        held.append(_residual(cameras, pair, shift)[0])
    delta = np.array([np.abs(h).mean() - np.abs(r).mean() for h, r in zip(held, raw)])
    return dict(
        out,
        status="exploratory",
        held=_summary(held),
        ridge=RIDGE,
        delta_px=round(float(delta.mean()), 4),
        improved_frames=int((delta < -0.0001).sum()),
        worse_frames=int((delta > 0.0001).sum()),
        shift_norm_mean_px=round(float(np.mean(norms)), 4),
        shift_norm_max_px=round(max(norms), 4),
        min_normal_eigenvalue_ratio=round(float(min(ratios)), 8),
    )
