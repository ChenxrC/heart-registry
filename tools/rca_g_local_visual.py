"""In-memory, single-view holdout overlays on de-identified G XA previews.

The optional pink connectors indicate geometric proximity to the observed
centreline. They are display cues only and never establish correspondence.
"""

import cv2
import numpy as np
from PIL import Image

if __package__:
    from . import rca_e_projection as proj
else:
    import rca_e_projection as proj


XA = (116, 241, 120)
BEFORE = (255, 172, 73)
AFTER = (32, 232, 255)
ARM = (212, 173, 255)
GAP = (255, 139, 168)
WHITE = (255, 255, 255)
INK = (13, 24, 34)


def _preview(line):
    points = np.asarray(line, dtype=float)
    if (
        points.ndim != 2
        or points.shape[1] != 2
        or len(points) < 2
        or not np.isfinite(points).all()
    ):
        raise ValueError("Expected a finite XY polyline")
    # Detector -> 720 compositor -> 240 preview, preserving pixel centres.
    return (proj.canvas(points) + 0.5) / 3 - 0.5


def _arc(p):
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]


def _sample(p, arc, positions):
    return np.column_stack([np.interp(positions, arc, a) for a in p.T])


def _dashes(line):
    """Keep a fixed dash length across changing vertex densities and bends."""
    arc = _arc(line)
    for start in np.arange(0, arc[-1], 9):
        end = min(start + 5, arc[-1])
        middle = arc[(arc > start) & (arc < end)]
        yield _sample(line, arc, np.r_[start, middle, end])


def _gaps(observed, after, roots):
    """Up to three separated residuals, measured in the 240 display grid."""
    arc = _arc(after)
    positions = np.arange(5, arc[-1] - 4, 2.0)
    if not len(positions):
        return []
    points = _sample(after, arc, positions)
    nearest = np.zeros_like(points)
    best = np.full(len(points), np.inf)
    margin = np.zeros_like(best)
    for line in observed:
        # Project on segments of this line alone. Never span a crop gap.
        s = _arc(line)
        keep = np.diff(s) > 1e-6
        if not keep.any():
            continue
        start = line[:-1][keep]
        vector = np.diff(line, axis=0)[keep]
        length = np.diff(s)[keep]
        along = np.einsum("ijk,jk->ij", points[:, None] - start, vector)
        t = np.clip(along / length**2, 0, 1)
        foot = start + t[..., None] * vector
        dist = np.linalg.norm(foot - points[:, None], axis=2)
        row = np.arange(len(points))
        col = dist.argmin(axis=1)
        use = dist[row, col] < best
        best[use] = dist[row, col][use]
        nearest[use] = foot[row, col][use]
        station = s[:-1][keep][col] + t[row, col] * length[col]
        margin[use] = np.minimum(station, s[-1] - station)[use]

    # These limits only reduce clutter. They are not acceptance thresholds.
    valid = (best >= 3.5) & (best <= 26) & (margin >= 3)
    valid &= np.all((points >= 4) & (points <= 235), axis=1)
    valid &= np.all((nearest >= 4) & (nearest <= 235), axis=1)
    gaps = []
    centers = []
    # For nearly equal gaps favour the middle of the field of view.
    centrality = np.linalg.norm(points - 119.5, axis=1)
    for i in np.lexsort((centrality, -best.round(1))):
        if not valid[i]:
            continue
        mid = (points[i] + nearest[i]) / 2
        if np.linalg.norm(roots - mid, axis=1).min() < 8 + best[i] / 2:
            continue
        if any(np.linalg.norm(mid - other) < 42 for other in centers):
            continue
        gaps.append(np.array([points[i], nearest[i]]))
        centers.append(mid)
        if len(gaps) == 3:
            break
    return gaps


def _pixels(p):
    return np.rint(p * 3 + 1).astype(np.int32)


def _stroke(rgb, lines, color, width):
    paths = [_pixels(p) for p in lines]
    if paths:
        cv2.polylines(rgb, paths, False, color, width, cv2.LINE_AA)


def _manual(rgb, roots):
    # Keep the lettering out of the lines and previously allocated label boxes.
    occupied = np.ptp(rgb, axis=2) > 12
    visible = np.all((roots >= -1e-6) & (roots <= 239 + 1e-6), axis=1)
    for center in _pixels(roots[visible]):
        for stroke, width in ((INK, 6), (WHITE, 2)):
            cv2.circle(rgb, tuple(center), 15, stroke, width, cv2.LINE_AA)
        x, y = center
        occupied[max(0, y - 21) : y + 22, max(0, x - 21) : x + 22] = True

    for name, (x, y), show in zip("AB", _pixels(roots), visible, strict=True):
        if not show:
            continue
        options = [
            (x + dx, y + dy)
            for dx in (31, -31)
            for dy in (-31, 31)
            if 17 <= x + dx < 703 and 19 <= y + dy < 701
        ]

        def box(q):
            u, v = q
            return occupied[v - 19 : v + 20, u - 17 : u + 18]

        label = min(options, key=lambda p: box(p).sum())
        box(label)[:] = True
        origin = label[0] - 10, label[1] + 11
        for stroke, width in ((INK, 8), (WHITE, 3)):
            cv2.putText(
                rgb,
                name,
                origin,
                cv2.FONT_HERSHEY_SIMPLEX,
                1.05,
                stroke,
                width,
                cv2.LINE_AA,
            )


def render(raw, observed, before, after, roots, arms=None):
    """Return a 240 px RGB image. All input geometry is native detector XY.

    Green is observed XA, orange dashes are baseline, solid cyan is deformed
    trunk, light violet indicates deformed arms and white A/B are manual roots.
    """
    if not isinstance(raw, Image.Image) or raw.size != (240, 240) or raw.mode != "L":
        raise ValueError("Expected a 240 x 240 grayscale XA preview")
    observed = [_preview(p) for p in observed]
    before, after, roots = map(_preview, (before, after, roots))
    arms = [] if arms is None else [_preview(p) for p in arms]
    if len(roots) != 2 or len(arms) > 2:
        raise ValueError("Expected A and B roots and up to two projected branches")
    rgb = np.array(raw.convert("RGB").resize((720, 720), Image.Resampling.NEAREST))
    _stroke(rgb, _gaps(observed, after, roots), GAP, 2)
    _stroke(rgb, arms, ARM, 2)
    _stroke(rgb, observed, XA, 5)
    _stroke(rgb, _dashes(before), BEFORE, 3)
    _stroke(rgb, [after], AFTER, 2)
    _manual(rgb, roots)
    return Image.fromarray(cv2.resize(rgb, (240, 240), interpolation=cv2.INTER_AREA))
