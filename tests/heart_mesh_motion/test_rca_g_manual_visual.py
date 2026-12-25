"""Synthetic G review thumbnails only."""

from copy import deepcopy

import numpy as np
import pytest
from PIL import Image, PngImagePlugin

from tools.rca_g_manual_visual import render


@pytest.fixture
def review(tmp_path):
    src, out = tmp_path / "previews", tmp_path / "review"
    src.mkdir()
    expected = [(i + 1, i + 5) for i in range(4)]
    pairs = []
    for i, frames in enumerate(expected):
        for view in (2, 3):
            Image.new("L", (240, 240), 80 + i + view).save(
                src / f"pair_{i}_s{view}.png"
            )
        branches = [
            dict(
                id="A",
                roots=[[40, 70], [55.2, 80.1]],
                directions=[[90, 70], None],
                decision="same",
            ),
            dict(
                id="B",
                roots=[[170, 180], [160, 130]],
                directions=[None, None],
                decision="same",
            ),
        ]
        pairs.append(dict(frames=list(frames), branches=branches))
    for branch, decision in zip(pairs[1]["branches"], ("unclear", "different")):
        branch["decision"] = decision
    pairs[2]["branches"][0]["decision"] = None
    pairs[3]["branches"][1]["roots"] = [[0, 0], [239, 239]]
    payload = dict(
        schema="rca-g-fork-review-v1",
        grid=[240, 240],
        frame_base=1,
        views=[2, 3],
        pairs=pairs,
    )
    return payload, expected, src, out


def test_only_confirmed_on_original_preview_grid(review):
    payload, expected, src, out = review
    original = deepcopy(payload)
    files = {p: p.read_bytes() for p in src.iterdir()}
    result = render(payload, expected, src, out)
    assert result == dict(
        pairs=4,
        same=5,
        unclear=1,
        different=1,
        pending=1,
        blank=0,
        confirmed_frames=3,
        images=8,
        roots=10,
        directions=2,
    )
    assert payload == original
    assert files == {p: p.read_bytes() for p in src.iterdir()}
    assert len(list(out.iterdir())) == 8
    for index in range(4):
        for view in (2, 3):
            with Image.open(out / f"manual_{index}_s{view}.png") as image:
                assert image.format == "PNG" and image.mode == "RGB"
                assert image.size == (240, 240) and not image.info
                rgb = np.array(image)
            base = 80 + index + view
            if index == 1:
                assert (rgb == base).all()
            if index == 2:
                assert (rgb[:100] == base).all()
            if index == 3:
                corner = rgb[:22, :22] if view == 2 else rgb[-22:, -22:]
                assert (corner[:, :, 0] > 190).any()
            if index == 0 and view == 2:
                assert (rgb[70, 40] == base).all()  # unobscured root
                assert rgb[70, 36, 1] > 180  # green A ring
                assert rgb[180, 166, 0] > 180 and rgb[180, 166, 1] > 160
                assert rgb[70, 50, 1] > 180  # short side direction
                assert (rgb[70, 65:91] == base).all()


@pytest.mark.parametrize(
    "error", ["order", "count", "missing", "size", "tags", "truncated", "jpeg"]
)
def test_rejects_before_writing_any_output(review, error):
    payload, expected, src, out = review
    last = src / "pair_3_s3.png"
    if error == "order":
        expected.reverse()
    elif error == "count":
        expected.pop()
        payload["pairs"].pop()
    elif error == "missing":
        last.unlink()
    elif error == "size":
        Image.new("L", (240, 241)).save(last)
    elif error == "tags":
        metadata = PngImagePlugin.PngInfo()
        metadata.add_text("note", "synthetic")
        Image.new("L", (240, 240)).save(last, pnginfo=metadata)
    elif error == "truncated":
        last.write_bytes(last.read_bytes()[:-12])
    else:
        Image.new("L", (240, 240)).save(last, format="JPEG")
    with pytest.raises((ValueError, OSError)):
        render(*review)
    assert not out.exists()


def test_originals_and_existing_outputs_protected(review):
    payload, expected, src, out = review
    with pytest.raises(ValueError):
        render(payload, expected, src, src)
    out.mkdir()
    existing = out / "manual_3_s3.png"
    existing.write_bytes(b"reserved")
    with pytest.raises(FileExistsError):
        render(*review)
    assert list(out.iterdir()) == [existing]
    assert existing.read_bytes() == b"reserved"
