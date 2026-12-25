"""G relative geometry controls. Only summary dictionaries and small images leave RAM."""

import importlib
from concurrent.futures import ThreadPoolExecutor


def start(s):
    import rca_g_pose_bone as bone

    if "bone_job" in s and not s["bone_job"].done():
        print("Background check running", flush=True)
        return
    if not all(k in s["cams"] for k in (2, 3)):
        raise ValueError("Load two cameras first")
    sub = {k: s[k] for k in ("meta", "inp", "cams", "bone_args")}
    pool = ThreadPoolExecutor(max_workers=1)
    s["bone_job"] = pool.submit(importlib.reload(bone).evaluate, sub)
    pool.shutdown(wait=False)
    print("Started independent background check", flush=True)


def run(s, cmd, ids):
    if cmd == "bones":
        start(s)
    else:
        import rca_g_position as g

        importlib.reload(g).run(s, cmd, ids)
