"""Package a local-only, unannotated review of the three disputed RCA correspondences."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

from ctdr_pipeline.heart_mesh_motion.inputs import (
    assert_unchanged,
    read_bytes_snapshot,
    reserve_output,
    write_json,
)

from . import _rca_inputs as local
from .rca_surface import BRANCH

SOURCE = local.stage("rca_attachment")
WEB = local.WEB / "rca_bifurcation"
DIGEST = local.pin("attachment_js") if local.PROFILE else "unconfigured"


def generate(dest):
    local.require_profile()
    sources = {}

    def read(file, digest=None):
        payload, sources[file] = read_bytes_snapshot(file, expected_sha256=digest)
        return payload

    frozen = json.loads(read(SOURCE / "attachment.js", DIGEST)[len("window.ATTACHMENT=") : -1])
    tasks = []
    for key, t in [("A", 22), ("B", 22), ("A", 23)]:
        if key not in frozen["runs"]["raw"]["frames"][str(t)]["branches"]:
            raise ValueError("Missing branch")
        # Approximate search centres from legacy hints, never saved as manual points.
        tasks.append(dict(branch=key, frames=[t, t - 4], hints=[list(v[0]) for v in BRANCH[key][t]]))
    data = dict(source_sha256=DIGEST, starts=[18, 14], tasks=tasks, shots=frozen["shots"])
    html = read(WEB / "index.html").decode("utf8")
    html = html.replace("/*DATA*/", json.dumps(data, separators=(",", ":"), allow_nan=False))
    html = html.replace("/*STYLE*/", read(WEB / "style.css").decode("utf8"))
    html = html.replace("/*APP*/", read(WEB / "app.js").decode("utf8"))
    read(Path(__file__))
    assert_unchanged(sources)
    folder = reserve_output([SOURCE, WEB], dest)
    payload = html.encode("utf8")
    (folder / "index.html").write_bytes(payload)
    write_json(
        folder / "checkpoint.json",
        dict(html_sha256=sha256(payload).hexdigest(), inputs={str(k): v for k, v in sources.items()}),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    generate(parser.parse_args().folder)
