"""Only synthetic source fingerprints and annotation records."""

import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
import pytest


@pytest.mark.parametrize("mismatch", [True, False])
def test_review_only_mode(monkeypatch, tmp_path, mismatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "tools"))
    import run_rca_g as entry

    template = Image.new("L", (240, 240), 37)
    digest = hashlib.sha256(template.tobytes()).hexdigest()
    shots = {}
    cameras = []
    for i in (2, 3):
        shots[str(i)] = {"hw": [512, 512], "anchor": 7}
        template.save(tmp_path / f"G_S{i}_F7.png")
        cameras.append(
            dict(
                angles=[i * 24, 2],
                pitch=[0.2, 0.2],
                sod=740,
                sid=950,
                template_digest=digest,
            )
        )
    if mismatch:
        cameras[-1]["template_digest"] = "not-a-match"
    source = {"cross": {"rows": {"reference": [{"frames": [12, 19]}]}}}
    (tmp_path / "summary.json").write_text(json.dumps(source))
    blank = [None, None]
    payload = dict(
        schema="rca-g-fork-review-v1",
        views=[2, 3],
        grid=[240, 240],
        frame_base=1,
        pairs=[
            dict(
                frames=[12, 19],
                branches=[
                    dict(
                        id="A",
                        roots=[[120, 123], [80, 125]],
                        directions=blank,
                        decision="same",
                    ),
                    dict(id="B", roots=blank, directions=blank, decision=None),
                ],
            )
        ],
    )
    p = tmp_path / "manual.json"
    p.write_text(json.dumps(payload))
    s = dict(
        pose_run=True,
        extended=True,
        cams={},
        preview_source=tmp_path,
        out=tmp_path,
        inp=io.BytesIO(),
        stream=io.BytesIO(json.dumps(cameras).encode()),
        meta=dict(xa=shots),
        bone_args=SimpleNamespace(review=p),
    )
    if mismatch:
        with pytest.raises(ValueError, match="geometry"):
            entry.step(s, "review_geometry 2 3")
        return
    entry.step(s, "review_geometry 2 3")
    assert json.loads(s["inp"].getvalue()) == dict(cmd="review_geometry", ids=[2, 3])
    assert "frames" not in s and "vol" not in s
    entry.step(s, "landmarks")
    report = json.loads((tmp_path / "manual_report.json").read_bytes())
    assert report["status"] == "raw_only" and report["counts"]["same"] == 1
    assert "roots" not in json.dumps(report)
