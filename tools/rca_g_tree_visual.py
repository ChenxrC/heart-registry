"""Local CTA and XA review panels. No file I/O or persisted point data.

CTA uses physical ZYX mm and a 30 mm field. XA uses native detector XY.
Cyan identifies CTA side branches, white the local CTA trunk. XA review
roots stay green (A) and yellow (B) regardless of which candidate is in focus.
"""

import math

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

if __package__:
    from . import rca_e_projection as proj
else:
    import rca_e_projection as proj


SIDE = (39, 232, 255)
FAINT = (150, 203, 239)
TRUNK = (255, 255, 255)
MANUAL = ((71, 255, 146), (255, 220, 49))
INK = (7, 25, 33)
SIZE = 240
SCALE = 8.0  # CTA pixels per mm
CENTER = np.array([89.5, 119.5])


def _path(line, dims):
    points = np.asarray(line, dtype=float)
    if points.ndim != 2 or points.shape[1] != dims or len(points) < 2:
        raise ValueError("Expected a polyline")
    if not np.isfinite(points).all():
        raise ValueError("Invalid polyline coordinates")
    return points


def _arc_sample(points, distances, root=None):
    delta = np.diff(points, axis=0)
    length = np.linalg.norm(delta, axis=1)
    ok = length > 1e-7
    if not ok.any():
        raise ValueError("Degenerate CTA path")
    points = points[np.r_[True, ok]]
    arc = np.r_[0.0, np.cumsum(length[ok])]
    if root is not None:
        # Locate even a root between two widely spaced trunk samples.
        tangent = delta[ok] / length[ok, None]
        along = np.clip(((root - points[:-1]) * tangent).sum(1), 0, length[ok])
        nearest = points[:-1] + tangent * along[:, None]
        i = np.linalg.norm(nearest - root, axis=1).argmin()
        arc -= arc[i] + along[i]
    s = distances[(distances >= arc[0]) & (distances <= arc[-1])]
    s = np.unique(np.r_[max(distances[0], arc[0]), s, min(distances[-1], arc[-1])])
    return np.column_stack([np.interp(s, arc, coord) for coord in points.T]), s


def _axes(main, s, arm):
    # Regress a local tangent in physical space. The component of the side
    # arm perpendicular to it determines the viewing azimuth.
    near = np.abs(s) <= 4
    y = s[near] @ (main[near] - main[near].mean(0))
    if np.linalg.norm(y) < 1e-7:
        raise ValueError("No local trunk direction")
    y /= np.linalg.norm(y)
    lateral = arm - (arm @ y)[:, None] * y
    # Fit an in-plane direction to the proximal branch. For a straight,
    # collinear segment no azimuth is preferred, so use a stable fallback.
    if np.linalg.norm(lateral) > 1e-6:
        x = np.linalg.svd(lateral, full_matrices=False)[2][0]
        if lateral.sum(0) @ x < 0:
            x = -x
    else:
        x = np.eye(3)[np.argmin(np.abs(y))]
    x = x - (x @ y) * y
    x /= np.linalg.norm(x)
    return np.stack([x, y, np.cross(x, y)])


def _point(p):
    return tuple(np.rint(p).astype(int).tolist())


def _ring(rgb, p, radius, color):
    for stroke, width in ((INK, 3), (color, 1)):
        cv2.circle(rgb, _point(p * 16), radius * 16, stroke, width, cv2.LINE_AA, 4)


def _text(rgb, name, origin, color):
    for stroke, width in ((INK, 3), (color, 1)):
        cv2.putText(
            rgb,
            name,
            origin,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.37,
            stroke,
            width,
            cv2.LINE_AA,
        )


def make_ct(vol, pitch, trunk, line):
    """Return an oblique 57% CTA slab MIP, trunk down and branch toward right.

    Only real sampled HU contribute to the MIP. Sparse trace marks are limited
    to the sampled slab and leave the centre of the bifurcation unobstructed.
    """
    vol, pitch = np.asarray(vol), np.asarray(pitch, float)
    trunk, line = _path(trunk, 3), _path(line, 3)
    if (
        vol.ndim != 3
        or min(vol.shape) < 2
        or pitch.shape != (3,)
        or not np.isfinite(pitch).all()
        or np.any(pitch <= 0)
    ):
        raise ValueError("Invalid CTA geometry")
    root = line[0]
    if np.any(root < 0) or np.any(root > (np.array(vol.shape) - 1) * pitch):
        raise ValueError("CTA root outside the volume")
    main, s = _arc_sample(trunk, np.arange(-12, 12.01, 0.125), root)
    arm, t = _arc_sample(line, np.arange(0, 12.01, 0.125))
    axes = _axes(main - root, s, arm[t <= 9] - root)
    main, arm = (main - root) @ axes.T, (arm - root) @ axes.T
    # Keep the slab thin to reduce superposition while accommodating curvature.
    depth = np.r_[main[np.abs(s) <= 8, 2], arm[t <= 9, 2]]
    half = np.clip(np.max(np.abs(depth)) + 1.5, 2.5, 5.0)
    grid = np.indices((SIZE, SIZE))[::-1].transpose(1, 2, 0)
    base = ((grid - CENTER) / SCALE @ axes[:2] + root) / pitch
    mip = np.full((SIZE, SIZE), -1024.0, np.float32)
    for z in np.linspace(-half, half, 2 * math.ceil(half / 0.25) + 1):
        plane = (base + z * (axes[2] / pitch)).transpose(2, 0, 1)
        hu = ndi.map_coordinates(vol, plane, output=np.float32, order=1, cval=-1024)
        np.maximum(mip, hu, out=mip)
    gray = np.clip((mip + 80) * (255 / 660), 0, 255).astype(np.uint8)
    rgb = np.repeat(gray[..., None], 3, axis=2)
    marks = rgb.copy()
    for path, arc, color in ((main, s, TRUNK), (arm, t, SIDE)):
        d = np.abs(arc)
        mask = (d >= 2.5) & (d <= 11) & (abs(path[:, 2]) <= half) & (d % 1.5 <= 0.5)
        dots = [_point(p[:2] * SCALE + CENTER) for p in path[mask]]
        for xy in dots:
            cv2.circle(marks, xy, 1, INK, -1, cv2.LINE_AA)
        for xy in dots:
            cv2.circle(marks, xy, 0, color, -1, cv2.LINE_8)
    rgb = cv2.addWeighted(rgb, 0.25, marks, 0.75, 0)
    _ring(rgb, CENTER, 15, SIDE)
    for stroke, width in ((INK, 3), (TRUNK, 1)):
        cv2.line(rgb, (12, 226), (12 + int(5 * SCALE), 226), stroke, width, cv2.LINE_AA)
    _text(rgb, "5 mm", (15, 220), TRUNK)
    return Image.fromarray(rgb)


def _preview(points):
    # canvas() targets the 720 px compositor. Convert back at pixel centres.
    return (proj.canvas(points) + 0.5) / 3 - 0.5


def _label(rgb, name, anchor, color, occupied):
    half = 4 * len(name)
    candidates = [
        (anchor[0] + dx, anchor[1] + dy)
        for dx in (half + 6, -half - 6)
        for dy in (-10, 10)
        if half + 2 <= anchor[0] + dx <= 237 - half and 7 <= anchor[1] + dy <= 232
    ]
    q = max(candidates, key=lambda p: min(math.dist(p, other) for other in occupied))
    occupied.append(q)
    _text(rgb, name, (round(q[0]) - half, round(q[1]) + 4), color)


def _last_visible(path):
    # A coarse projected segment can cross the field with both endpoints out.
    for start, end in zip(path[-2::-1], path[:0:-1], strict=True):
        inside, _, tip = cv2.clipLine((0, 0, SIZE, SIZE), _point(start), _point(end))
        if inside:
            return tip
    return None


def make_xa(raw, tracks, roots, directions, focus, *, labels=None, trunk=None):
    """Draw native XY candidate tracks and manual A/B on the 240 px XA image.

    tracks contains side branches only, root first. focus is a zero-based
    candidate index or None. Each direction is a second absolute point or None.
    """
    if not isinstance(raw, Image.Image) or raw.size != (SIZE, SIZE):
        raise ValueError("Expected a 240 x 240 XA thumbnail")
    tracks = [_preview(_path(p, 2)) for p in tracks]
    if labels is not None and len(labels) != len(tracks):
        raise ValueError("Need one name per visible branch")
    if focus is not None and (
        isinstance(focus, bool)
        or not isinstance(focus, (int, np.integer))
        or not 0 <= focus < len(tracks)
    ):
        raise ValueError("Invalid branch focus")
    roots = np.asarray(roots, float)
    if roots.shape != (2, 2) or not np.isfinite(roots).all():
        raise ValueError("Expected manual A and B roots")
    roots = _preview(roots)
    if directions is None:
        directions = (None, None)
    if len(directions) != 2:
        raise ValueError("Expected one optional direction per root")

    rgb = np.array(raw.convert("RGB"))
    if trunk is not None:
        main = np.rint(_preview(_path(trunk, 2)) * 16).astype(np.int32)
        for stroke, width in ((INK, 2), (TRUNK, 1)):
            cv2.polylines(rgb, [main], False, stroke, width, cv2.LINE_AA, shift=4)
    occupied = list(roots) + [p[k] for p in tracks for k in (0, -1)]
    # Give the focus track priority at crossings. Never clamp a projected
    # root into the visible rectangle if the original projection was outside.
    for i in sorted(range(len(tracks)), key=lambda j: j == focus):
        path = tracks[i]
        bright = focus is None or focus == i
        color = SIDE if bright else FAINT
        layer = rgb.copy()
        for stroke, width in ((INK, 2), (color, 1)):
            cv2.polylines(
                layer,
                [np.rint(path * 16).astype(np.int32)],
                False,
                stroke,
                width,
                cv2.LINE_AA,
                shift=4,
            )
        if np.all((path[0] >= -1e-6) & (path[0] <= SIZE - 1 + 1e-6)):
            _ring(layer, path[0], 3, color)
        tip = _last_visible(path)
        if tip is not None:
            _label(
                layer,
                labels[i] if labels is not None else f"C{i + 1}",
                tip,
                color,
                occupied,
            )
        opacity = 0.88 if bright else 0.5
        rgb = cv2.addWeighted(rgb, 1 - opacity, layer, opacity, 0)

    for name, p, direction, color in zip("AB", roots, directions, MANUAL, strict=True):
        if direction is not None:
            q = np.asarray(direction, float)
            if q.shape != (2,) or not np.isfinite(q).all():
                raise ValueError("Invalid XA direction")
            d = _preview(q) - p
            if np.linalg.norm(d) > 1e-6:
                d /= np.linalg.norm(d)
                start, end = _point(p + 5 * d), _point(p + 14 * d)
                occupied.append(end)
                for stroke, width in ((INK, 2), (color, 1)):
                    cv2.arrowedLine(
                        rgb, start, end, stroke, width, cv2.LINE_AA, tipLength=0.4
                    )
        if np.all((p >= -1e-6) & (p <= SIZE - 1 + 1e-6)):
            _ring(rgb, p, 5, color)
            _label(rgb, name, p, color, occupied)
    return Image.fromarray(rgb)
