"""Read-only, local in-memory experiments on the selected three-phase study.
Only the final evaluation command can request the held acquisition.
"""

import argparse
import getpass
import json
import inspect
import importlib
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING
import numpy as np
from PIL import Image
import paramiko
import rca_h_screen as screen
import run_rca_g as client

if TYPE_CHECKING:
    from rca_g_source import pixels, send, write_bytes
    from rca_cycle_headers import _ct_rows
    from experiments.heart_mesh_dynamic.probes.shade_rca_frames import thumbnail

SHAPE = (224, 352, 352)
ROOT = Path(__file__).resolve().parents[2] / "artifacts"
OUT = ROOT / "rca_h_fit_01"


def _stream_h(ct_info, hh, eligible):
    import sys
    import base64
    from io import BytesIO
    from PIL import Image
    import numpy as np
    from pathlib import Path

    if (
        not ct_info["axial"]
        or not ct_info["privacy_ok"]
        or not ct_info["single_frame"]
        or ct_info["size"] != [512, 512]
        or ct_info["levels_per_phase"] != 256
        or not np.allclose(ct_info["spacing_mm"], [0.4688, 0.4688], atol=0.0001)
        or abs(ct_info["step_mm"] - 0.625) > 0.001
    ):
        raise ValueError("grid")
    batches = {p: [] for p in [70, 78, 86]}
    for h in hh:
        (row,) = _ct_rows(h)
        batches[row[3]].append((row[1][-1], h))
    xas = {s["series"]: (s, h) for s, h in eligible}
    if len({str(xas[i][1].SOPInstanceUID) for i in (1, 2, 3)}) != 3:
        raise ValueError("Aliased XA sources")

    def cine(i):
        s, h = xas[i]
        if s["frames"] != {1: 26, 2: 36, 3: 25}[i] or (int(h.Rows), int(h.Columns)) != (
            512,
            512,
        ):
            raise ValueError("cine changed")
        d = pixels(Path(h.filename), h)
        a = d.pixel_array
        if a.shape != (s["frames"], 512, 512):
            raise ValueError("cine type")
        blocks = []
        for frame in a:
            png, _ = thumbnail(frame, str(d.PhotometricInterpretation))
            with Image.open(BytesIO(base64.b64decode(png))) as im:
                if im.mode != "L" or im.size != (240, 240):
                    raise ValueError("XA crop")
                blocks.append(im.tobytes())
        send(
            dict(
                view=i,
                cam=dict(
                    angles=s["angles_deg"],
                    sid=float(h.DistanceSourceToDetector),
                    sod=float(h.DistanceSourceToPatient),
                    pitch=list(map(float, h.ImagerPixelSpacing)),
                ),
            )
        )
        write_bytes(blocks)

    def slab(batch):
        for _, h in sorted(batch, key=lambda row: row[0])[16:240]:
            ds = pixels(Path(h.filename), h)
            if (
                ds.PhotometricInterpretation != "MONOCHROME2"
                or float(ds.RescaleSlope) <= 0
                or str(ds.get("RescaleType", "HU")).upper() != "HU"
            ):
                raise ValueError("Invalid units")
            a = ds.pixel_array[80:432, 80:432].astype("f") * float(
                ds.RescaleSlope
            ) + float(ds.RescaleIntercept)
            if a.shape != (352, 352):
                raise ValueError("CT size")
            yield np.rint(np.clip(a, -1024, 3071)).astype("<i2").tobytes()

    send(dict(spacing=[ct_info["step_mm"], *ct_info["spacing_mm"]]))
    for i in [1, 2]:
        cine(i)
    for p in [78, 70, 86]:
        send(dict(phase=p))
        write_bytes(slab(batches[p]))
    if sys.stdin.buffer.readline(32) == b"evaluate\n":
        cine(3)


def program(args):
    src = screen.program(args)
    a = src.index(b"    triple = best_three", src.index(b"def _h_screen("))
    b = src.index(b"\ntry:\n    run_cli(", a)
    src = (
        src[:a]
        + b"    return _stream_h(ct_info, hh, eligible)\n\n"
        + inspect.getsource(_stream_h).encode()
        + src[b:]
    )
    compile(src, "<h-memory>", "exec")
    return src


def load_xa(stream, k):
    meta = client.line(stream)
    if meta.get("view") != k:
        raise ValueError("XA read order")
    shape = ({1: 26, 2: 36, 3: 25}[k], 240, 240)
    stack = client.receive(stream, int(np.prod(shape)), "u1", shape)
    info = next(
        a
        for a in json.loads((ROOT / "rca_h_screen_01/summary.json").read_bytes())["xa"]
        if a["series"] == k
    )
    with Image.open(ROOT / "rca_h_screen_01" / info["preview"]) as p:
        if not np.array_equal(np.asarray(p), stack[info["preview_frame"] - 1]):
            raise ValueError("Preview mismatch")
    return stack, meta["cam"]


def read_training(inp, stream, src):
    inp.write(src)
    inp.flush()
    info = client.line(stream)
    if "spacing" not in info:
        raise ValueError("No unique eligible source")
    workspace = SimpleNamespace(
        images={},
        cams={},
        volumes={},
        spacing=np.array(info["spacing"]),
        out=OUT,
        root=ROOT,
        locked=False,
        submitted=False,
    )
    for k in (1, 2):
        workspace.images[k], workspace.cams[k] = load_xa(stream, k)
    print("Matched two original previews", flush=True)
    for ph in (78, 70, 86):
        if client.line(stream)["phase"] != ph:
            raise ValueError("Wrong order")
        workspace.volumes[ph] = client.receive(
            stream, int(np.prod(SHAPE)), "<i2", SHAPE
        )
        print("Phase", ph, "loaded in memory", flush=True)
    return workspace


def run(args):
    code = program(args)
    out = ROOT / args.output
    if (
        out.is_symlink()
        or out.resolve().parent != ROOT.resolve()
        or not out.name.startswith("rca_h_fit_")
    ):
        raise ValueError("Unsafe directory")
    out.mkdir(exist_ok=False)
    with paramiko.SSHClient() as ssh:
        ssh.load_system_host_keys(str(Path.home() / ".ssh/known_hosts"))
        ssh.set_missing_host_key_policy(paramiko.RejectPolicy())
        ssh.connect(
            args.host,
            username=args.user,
            password=getpass.getpass("SSH password: "),
            allow_agent=False,
            look_for_keys=False,
            timeout=15,
            auth_timeout=15,
        )
        ssh.get_transport().set_keepalive(30)
        inp, stream, _ = ssh.exec_command(
            "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B -u -c 'import sys;exec(sys.stdin.buffer.read("
            + str(len(code))
            + "))'",
            timeout=1800,
        )
        w = read_training(inp, stream, code)
        w.out = out
        import rca_g_organ_inference as model

        def command(line):
            op, *args = line.split()
            if w.locked and op not in ("score", "report", "check"):
                raise ValueError("Training already locked")
            if op == "segment":
                w.labels = model.infer_subprocess(w.volumes[78], w.spacing)
                print("labels", np.bincount(w.labels.ravel()).tolist())
                return
            if op == "score":
                if not w.locked:
                    raise ValueError("Freeze before opening the holdout")
                if not w.submitted:
                    inp.write(b"evaluate\n")
                    inp.flush()
                    w.held, w.cam3 = load_xa(stream, 3)
                    w.submitted = True
            import rca_h_experiment

            importlib.reload(rca_h_experiment).command(w, op, args)

        line = "segment"
        while line not in ("finish", "exit"):
            try:
                if line:
                    command(line)
            except Exception as error:
                import traceback

                print(
                    type(error).__name__,
                    str(error)[:220],
                    [
                        (f.name, f.lineno)
                        for f in traceback.extract_tb(error.__traceback__)[-6:]
                    ],
                )
            try:
                line = input("H ready > ").strip()
            except (EOFError, KeyboardInterrupt):
                break
        inp.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", required=True)
    p.add_argument("--user", required=True)
    p.add_argument(
        "--output", default="rca_h_fit_01", help="Fresh rca_h_fit_* directory name"
    )
    a = p.parse_args()
    a.remote_root = "/__matching_g_study__"
    a.extended = False
    a.artifacts = ROOT
    run(a)
