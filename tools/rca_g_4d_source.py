"""Read G nominal 45/57/69% on the verified shared grid. No CT or mask files."""

import argparse
import importlib
import sys
import os
from pathlib import Path
import subprocess
import traceback
import time

import numpy as np
import rca_g_organ_inference as organ


def frames(args):
    import run_rca_g as source
    import rca_g_anatomy as anatomy

    args.extended = True
    code = source.program(args, replay=True)
    guard = b'        elif extended and cmd == "ct" and not ids:'
    extra = b"""        elif extended and cmd in ("phase57","phase45","phase69") and not ids:
            def slices():
                for (file,h),(_,ref) in zip(ct[int(cmd[-2:])],ct[57]):
                    if not np.allclose(h.ImagePositionPatient,ref.ImagePositionPatient,atol=1e-3,rtol=0):
                        raise ValueError("Phase grids differ")
                    if not np.allclose(h.PixelSpacing,ref.PixelSpacing,atol=1e-5,rtol=0):
                        raise ValueError("Phase spacing")
                    ds=pixels(file,h)
                    if ds.PhotometricInterpretation!='MONOCHROME2' or float(ds.RescaleSlope)<=0 or str(ds.get('RescaleType','HU')).upper()!='HU':
                        raise ValueError("Unknown HU encoding")
                    raw=ds.pixel_array.astype("f")*float(ds.RescaleSlope)+float(ds.RescaleIntercept)
                    if raw.shape!=(512,512):raise ValueError("Wrong phase")
                    yield np.rint(np.clip(raw,-1024,2048)).astype('<i2').tobytes()
            write_bytes(slices())
"""
    if code.count(guard) != 1:
        raise RuntimeError("Source changed")
    code = anatomy.resolve_mount(code.replace(guard, extra + guard))
    data = {}
    with anatomy.open_replay(args, code) as s:
        for ph in (57, 45, 69):
            source.request(s, f"phase{ph}")
            data[ph] = source.receive(s["stream"], 224 * 512**2, "<i2", (224, 512, 512))
            print("Verified", ph, data[ph].shape, flush=True)
        pitch = np.asarray(s["meta"]["pitch"], float)
    return data, pitch


def predict(ct, spacing):
    python = Path(__file__).resolve().parents[2] / ".venv-totalseg/Scripts/python.exe"
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    env.update(OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1")
    with subprocess.Popen(
        [str(python), "-B", "-X", "utf8", str(Path(__file__).resolve()), "--infer"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        env=env,
    ) as p:
        p.stdin.write(organ._HEADER.pack(*ct.shape, *spacing))
        for a in ct:
            p.stdin.write(a.tobytes())
        p.stdin.close()
        out = p.stdout.read()
        if p.wait() or len(out) != ct.size:
            raise RuntimeError("Invalid mask response")
        return np.frombuffer(out, np.uint8).reshape(ct.shape)


def worker():
    from contextlib import redirect_stdout

    sys.addaudithook(organ._offline)
    stream = sys.stdin.buffer
    shape = organ._HEADER.unpack(stream.read(organ._HEADER.size))
    vol = np.empty(shape[:3], dtype="<i2")
    if stream.readinto(vol) != vol.nbytes:
        raise ValueError("Incomplete phase")
    with redirect_stdout(sys.stderr):
        mask = organ.infer(vol, shape[3:])
    sys.stdout.buffer.write(mask.data)


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    p = argparse.ArgumentParser()
    p.add_argument("artifacts", type=Path)
    p.add_argument("host")
    p.add_argument("user")
    p.add_argument("remote_root", nargs="?", default="/__matching_g_study__")
    p.add_argument("--interactive", action="store_true")
    args = p.parse_args()
    data, pitch = frames(args)
    state = dict(ct=data, pitch=pitch, masks={}, artifacts=args.artifacts.resolve())

    def run(op):
        if op == "segment":
            for ph in (57, 45, 69):
                if ph in state["masks"]:
                    continue
                start = time.monotonic()
                mask = predict(data[ph], pitch)
                if set(np.unique(mask)) != set(range(8)):
                    raise RuntimeError("Missing label")
                state["masks"][ph] = mask
                print(
                    "Segmented",
                    ph,
                    "seconds",
                    round(time.monotonic() - start, 1),
                    "mL",
                    (np.bincount(mask.ravel())[1:] * np.prod(pitch) / 1e3).round(2),
                    flush=True,
                )
        else:
            import rca_g_4d_modes

            importlib.reload(rca_g_4d_modes).run(state, op)

    if not args.interactive:
        run("segment")
        run("build")
        return
    op = "segment"
    while op != "finish":
        try:
            run(op)
        except Exception:
            traceback.print_exc()
        try:
            op = input("G4D> ").strip()
        except EOFError:
            break


if __name__ == "__main__":
    if sys.argv[1:] == ["--infer"]:
        worker()
    else:
        main()
