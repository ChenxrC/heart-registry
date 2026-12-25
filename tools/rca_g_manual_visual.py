"""Draw only confirmed G review marks on local 240 px XA previews."""

import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

if __package__:
    from . import rca_g_manual as manual
else:
    import rca_g_manual as manual


RGB = {"A": (71, 255, 146), "B": (255, 220, 49)}
INK = (7, 25, 33)


def _preview(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected a regular G review thumbnail")
    with path.open("rb") as stream:
        with Image.open(stream, formats=["PNG"]) as image:
            if image.size != (240, 240) or image.mode not in ("L", "RGB") or image.info:
                raise ValueError("Expected an untagged 240 x 240 PNG review thumbnail")
            image.verify()
        stream.seek(0)
        with Image.open(stream, formats=["PNG"]) as image:
            image.load()
            if image.info:  # PNG can contain text after the pixel data.
                raise ValueError("Unexpected review image metadata")
            return np.array(image.convert("RGB"))


def _mark(rgb, name, root, direction, occupied):
    # Preview XY are pixel centres. Preserve subpixel placement of the thin ring.
    x, y = root
    center = round(16 * x), round(16 * y)
    color = RGB[name]
    if direction is not None:
        dx, dy = direction[0] - x, direction[1] - y
        length = math.hypot(dx, dy)

        def along(r):
            return round(x + r * dx / length), round(y + r * dy / length)

        # This is a direction cue, not a trace of the branch or a second landmark.
        start, end = along(5), along(14)
        occupied.append(end)
        for stroke, width in ((INK, 2), (color, 1)):
            cv2.arrowedLine(rgb, start, end, stroke, width, cv2.LINE_AA, tipLength=0.4)

    # Pick a label quadrant that clears the image edge and the other marks.
    candidates = [
        (x + dx, y + dy)
        for dx in (10, -10)
        for dy in (-9, 9)
        if 6 <= x + dx <= 233 and 7 <= y + dy <= 232
    ]
    label = max(candidates, key=lambda p: min(math.dist(p, q) for q in occupied))
    occupied.append(label)
    origin = round(label[0]) - 4, round(label[1]) + 4
    for stroke, width in ((INK, 3), (color, 1)):
        cv2.circle(rgb, center, 4 * 16, stroke, width, cv2.LINE_AA, shift=4)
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


def render(payload, expected_pairs, preview_folder, out):
    """Write manual_{0..3}_s{2,3}.png in a separate folder and return counts.

    Pair indices match the ordered pair_{index}_s{view}.png review thumbnails.
    Roots and directions count individual marks across the two views.
    """
    _, counts = manual.parse(payload, expected_pairs)
    if counts["pairs"] != 4:
        raise ValueError("Expected four reviewed frame pairs")
    preview_folder, out = Path(preview_folder), Path(out)
    if preview_folder.resolve() == out.resolve():
        raise ValueError("Use a separate output folder for review overlays")

    # Validate the entire batch before writing anything. The parser's native
    # coordinates are intentionally unused: the review was on the preview grid.
    pending = {}
    roots = directions = 0
    for index, pair in enumerate(payload["pairs"]):
        confirmed = [b for b in pair["branches"] if b["decision"] == "same"]
        for i, view in enumerate(payload["views"]):
            suffix = f"{index}_s{view}.png"
            dest = out / f"manual_{suffix}"
            if dest.exists() or dest.is_symlink():
                raise FileExistsError("Review overlay already exists")
            rgb = _preview(preview_folder / f"pair_{suffix}")
            occupied = [b["roots"][i] for b in confirmed]
            for branch in confirmed:
                direction = branch["directions"][i]
                _mark(rgb, branch["id"], branch["roots"][i], direction, occupied)
                roots += 1
                directions += direction is not None
            pending[dest] = Image.fromarray(rgb)

    out.mkdir(parents=True, exist_ok=True)
    for dest, image in pending.items():
        with dest.open("xb") as stream:
            image.save(stream, format="PNG")
    return dict(counts, images=len(pending), roots=roots, directions=directions)
