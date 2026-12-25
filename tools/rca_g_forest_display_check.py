"""Decode the offline mesh and verify every playback position after quantization."""

import argparse
import base64
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

if __package__:
    from . import rca_g_forest_mesh as mesh, rca_g_forest_view as view
    from .rca_g_decomp_run import json_out
else:
    import rca_g_forest_mesh as mesh
    import rca_g_forest_view as view
    from rca_g_decomp_run import json_out


def validate(out):
    geo = view.load_geometry(out.parent / "rca_route_01")
    payload = view._read(out / "cine.html")[1]["mesh"]

    def decode(key, dtype):
        return np.frombuffer(
            base64.b64decode(payload[key], validate=True), dtype
        ).reshape(-1, 3)

    base = decode("reference", "<f4")
    delta = decode("delta", "<i2").reshape(36, len(base), 3).astype(float)
    faces = decode("faces", "<u4")
    position = np.arange(281) / 8
    step = position.astype(int)
    following = np.minimum(35, step + 1)
    part = (position - step)[:, None, None]
    vertices = (
        base + payload["unit"] * ((1.0 - part) * delta[step] + part * delta[following])
    ).astype("<f4")
    result = mesh.quality(geo.physical_delta(base), faces, geo.physical_delta(vertices))
    report = dict(
        count=len(position),
        actual_steps=len(delta),
        interpolations=len(position) - len(delta),
        reference=result["reference"],
        summary=result["summary"],
        worst_step=float(
            1.0 + position[np.argmax([r["strain_max_pct"] for r in result["frames"]])]
        ),
        note="从离线页重新解码并按每步 8 份线性插值。检查离散显示位置，不覆盖任意连续时间。仅计无共顶点的三角面相交。",
    )
    json_out(out / "display.json", report)
    print("Display QC", report["count"], report["summary"])
    if any(
        report["summary"][k]
        for k in (
            "max_reversed_faces",
            "max_degenerate_faces",
            "max_intersection_pairs",
        )
    ):
        raise ValueError("Playback mesh geometric warning")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "out",
        type=Path,
        nargs="?",
        default=Path(__file__).resolve().parents[2] / "artifacts/rca_g_forest_01",
    )
    with threadpool_limits(limits=1):
        validate(parser.parse_args().out.resolve())
