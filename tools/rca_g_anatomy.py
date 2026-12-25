"""Build the G anatomy scene in a local memory-only study session."""

import argparse
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
import getpass
import importlib
from pathlib import Path
import sys
import traceback

import numpy as np
import paramiko

import run_rca_g as client
from rca_g_organ_inference import infer_subprocess


def load_reference(args):
    """Use the verified G source. Return only the deidentified 57% cardiac reconstruction."""
    code = client.program(args, replay=True)
    guard = b'        elif extended and cmd == "ct" and not ids:'
    if code.count(guard) != 1:
        raise ValueError("Review G server protocol")
    extra = b"""        elif extended and cmd == "reference_57" and not ids:
            def slices57():
                for file, headers in ct[57]:
                    ds = pixels(file, headers)
                    if (ds.PhotometricInterpretation != "MONOCHROME2" or
                        float(ds.RescaleSlope)<=0 or str(ds.get("RescaleType","HU")).upper() != "HU"):
                        raise ValueError("Unexpected encoding")
                    a=ds.pixel_array.astype("f")*float(ds.RescaleSlope)+float(ds.RescaleIntercept)
                    if a.shape!=(512,512):
                        raise ValueError("Unexpected size")
                    yield np.rint(np.clip(a,-1024,2048)).astype("<i2").tobytes()
            write_bytes(slices57())
"""
    code = code.replace(guard, extra + guard)
    code = resolve_mount(code)
    with open_replay(args, code) as s:
        print(
            "S2 and S3 both match the existing G study. Loading 57% only.", flush=True
        )
        client.request(s, "reference_57")
        ct = client.receive(s["stream"], 224 * 512**2, "<i2", (224, 512, 512))
        meta = s["meta"]
    return reference_crop(args, ct, meta)


def resolve_mount(code):
    # A mount can differ from the example config. Match the established
    # inventory on the server, never send back names or a patient mapping.
    guard = b"    ct, cine, pitch, hints = locate(root, allowed, replay)"
    if code.count(guard) != 1:
        raise ValueError("Unexpected server selection code")
    code = code.replace(
        guard,
        b"""    if not Path(root).is_dir():
        from collections import deque
        shares=[Path('/data'),Path('/mnt'),Path('/media'),Path('/srv'),Path.home()]
        queue=deque((q,0) for q in shares)
        matched=None
        seen=set()
        while queue and len(seen)<4500:
            q,depth=queue.popleft()
            if q in seen:continue
            seen.add(q)
            try:
                children=[p for p in q.iterdir() if not p.name.startswith('.') and not p.is_symlink() and p.is_dir()]
            except OSError:
                continue
            hit=len(allowed.intersection(case_key(p) for p in children))
            if hit==len(allowed):
                matched=q
                break
            if depth<4 and not hit and len(children)<240:
                queue.extend((p,depth+1) for p in children if not case_key(p) and p.name not in ('envs','lib','node_modules','anaconda3','miniconda3','bin','src','venv'))
        if matched is None:raise ValueError("Inventory missing")
        root=matched
"""
        + guard,
    )
    compile(code, "<g57>", "exec")
    return code


@contextmanager
def open_replay(args, code):
    with paramiko.SSHClient() as ssh:
        ssh.load_system_host_keys(str(Path.home() / ".ssh" / "known_hosts"))
        ssh.set_missing_host_key_policy(paramiko.RejectPolicy())
        ssh.connect(
            args.host,
            username=args.user,
            password=getpass.getpass("SSH password: "),
            allow_agent=False,
            look_for_keys=False,
            timeout=12,
            auth_timeout=15,
        )
        ssh.get_transport().set_keepalive(30)
        print("Checking reference phase and replay fingerprints.", flush=True)
        inp, stream, err = ssh.exec_command(
            "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B -u -c 'import sys;exec(sys.stdin.buffer.read("
            + str(len(code))
            + "))'",
            timeout=600,
        )
        inp.write(code)
        inp.flush()
        meta = client.line(stream)
        if meta["levels"] != 224 or meta["phases"] != [45, 57, 69]:
            raise ValueError("Wrong G study")
        s = dict(
            inp=inp,
            stream=stream,
            meta=meta,
            cams={},
            extended=True,
            pose_run=True,
            preview_source=args.artifacts / "rca_g_01",
        )
        client.step(s, "review_geometry 2 3")
        try:
            yield s
        finally:
            client.request(s, "finish")


def reference_crop(args, ct, meta):
    pitch = np.array(meta["pitch"], float)
    depth, side, _ = meta["crop"]
    offset = np.array(
        [
            round((len(ct) - depth) / 2),
            round(256 - side / 2 - 8 / pitch[1]),
            round(256 - side / 2 - 13 / pitch[2]),
        ]
    )
    sl = tuple(slice(int(i), int(i + n)) for i, n in zip(offset, meta["crop"]))
    volume = ct[sl].copy()
    y, x = np.ogrid[:side, :side]
    volume[
        :, (y - (side - 1) / 2) ** 2 + (x - (side - 1) / 2) ** 2 > (side / 2) ** 2
    ] = -1024
    return dict(
        ct=ct,
        vol=volume,
        pitch=pitch,
        offset=offset,
        artifacts=args.artifacts.resolve(),
        out=args.artifacts.resolve() / "rca_route_01",
    )


def session():
    p = argparse.ArgumentParser()
    p.add_argument("artifacts", type=Path)
    p.add_argument("host")
    p.add_argument("user")
    p.add_argument("remote_root")
    args = p.parse_args()
    args.extended = True
    state = load_reference(args)
    print(
        "CT verified", state["ct"].shape, state["vol"].shape, state["pitch"], flush=True
    )
    with ThreadPoolExecutor(max_workers=1) as pool:
        state["job"] = pool.submit(infer_subprocess, state["ct"], state["pitch"])
        while True:
            try:
                op = input("G57> ").strip()
                if op == "finish":
                    break
                if op == "status":
                    job = state["job"]
                    print(
                        "segmentation",
                        np.bincount(job.result().ravel()).tolist()
                        if job.done()
                        else "running",
                    )
                elif op == "retry":
                    if not state["job"].done():
                        continue
                    state["job"] = pool.submit(
                        infer_subprocess, state["ct"], state["pitch"]
                    )
                elif op:
                    import rca_g_model

                    importlib.reload(rca_g_model).run(state, op)
            except EOFError:
                break
            except Exception:
                traceback.print_exc()


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    session()
