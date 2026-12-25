"""Register the verified G 57% CTA to the existing orbit, in memory only."""

import argparse
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits


def load(args):
    import rca_g_anatomy as source
    import rca_g_4d_source as phases
    import rca_g_4d_modes as modes
    import rca_g_cine_geometry as geometry

    verified = source.load_reference(args)
    ct = verified["ct"]
    pitch = verified["pitch"]
    del verified
    print("Verified full cardiac grid", ct.shape, pitch, flush=True)
    mask = phases.predict(ct, pitch)
    print("Heart segmentation present", np.unique(mask).tolist(), flush=True)
    state = dict(ct={57: ct}, masks={57: mask}, pitch=pitch, artifacts=args.artifacts)
    g = geometry.load_geometry(args.artifacts / "rca_route_01")
    rca, _, qc = modes.align(state, g)
    origin = rca.mean(axis=0)
    np.testing.assert_allclose((rca - origin)[:, ::-1], g.xyz_mm, atol=1e-6)
    return dict(
        ct=ct, pitch=pitch, mask=mask, origin=origin, grid=qc, root=args.artifacts
    )


def config():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--artifacts",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "artifacts",
    )
    p.add_argument("--host", required=True)
    p.add_argument("--user", required=True)
    p.add_argument("--remote-root", default="/__matching_g_study__")
    return p.parse_args(namespace=argparse.Namespace(extended=True))


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    with threadpool_limits(limits=1):
        state = load(config())
        import rca_g_orbit_drr as renderer

        renderer.build(state)
