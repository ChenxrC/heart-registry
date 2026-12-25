"""CT to XA projection diagnostic. Never serialize the fitted camera or CT."""
import numpy as np
import pydicom

if __package__:
    from .shade_rca_ct_grid import ct_bone_cloud, CTGridError
    from .shade_rca_cine_server import _load
    from ctdr_pipeline.heart_mesh_motion.xa_ct_project import ct_view
    from ctdr_pipeline.heart_mesh_motion.xa_pose import pose_check
    from ctdr_pipeline.heart_mesh_motion.xa_ct_joint import joint_ct, ct_repeat_check
    from ctdr_pipeline.heart_mesh_motion.xa_repeat_pose import repeat_pose, _repeat_rms
    from ctdr_pipeline.heart_mesh_motion.xa_ct_project import _ct_render


def _predicted_cine(data):
    view = data[0]
    shift = view["basis"] @ view["seeds"][0]
    raw = _ct_render(view["samples"],view["focal"],shift)
    img = np.repeat(np.repeat(1.-raw/max(float(raw.max()),1.e-6),4,axis=0),4,axis=1)
    return np.broadcast_to(img,(8,512,512))


def _ct_camera(path):
    ds = pydicom.dcmread(path, stop_before_pixels=True)
    a,b = np.radians([float(ds.PositionerPrimaryAngle),float(ds.PositionerSecondaryAngle)])
    sa,ca,sb,cb = np.sin(a),np.cos(a),np.sin(b),np.cos(b)
    n = np.array([sa,-ca*cb,ca*sb])
    sid = float(ds.DistanceSourceToDetector)
    return dict(source=(-float(ds.DistanceSourceToPatient)*n).tolist(), n=n.tolist(),
                u=[ca,sa*cb,-sa*sb], v=[0.,-sb,-cb], sid=sid, series=int(ds.SeriesNumber),
                f=(sid/np.array(ds.ImagerPixelSpacing,float)[::-1]).tolist())


def ct_experiment(files, paths, group):
    try:
        xyz, w, center = ct_bone_cloud(files)
    except CTGridError as e:
        return dict(status=str(e))
    runs = group["runs"]
    order = list(map(str, group["order"]))
    views, candidates, shared = [], [], []
    for s in order:
        run = runs[s]
        cine, _, _ = _load(paths[s], run)
        derived = _ct_camera(paths[s])
        if any(not np.allclose(derived[k], run["camera"][k], rtol=1.e-6) for k in derived):
            raise ValueError("Native camera mismatch")
        summary, camera = ct_view(xyz, w, center, run["camera"], cine, joint_data=shared)
        views.append(dict(series=int(s), **summary))
        candidates.append(camera)
        del cine
    joint, constrained = joint_ct(shared, views)
    repeats = []
    anchored = aligned = None
    if group["label"] == "A":
        anchor = order[-1]
        controls = [anchor]+[s for s in runs if s not in order]
        data = {s:_load(paths[s],runs[s])[:2] for s in controls}
        def check(s, scale, shift):
            temp = []
            quality, model = ct_view(xyz, w, center, _ct_camera(paths[s]), data[s][0], joint_data=temp)
            row = dict(series=int(s), quality=quality, drr_rms_px=None,
                       **ct_repeat_check(candidates[-1],model,scale,shift))
            def compare(_, predicted_scale, predicted_shift):
                row["drr_rms_px"] = _repeat_rms([(1.+predicted_scale-scale,predicted_shift-shift)])
            repeat_pose({anchor:_predicted_cine(shared[-1:]),s:_predicted_cine(temp)},
                        {anchor:data[anchor][1],s:data[s][1]},check_map=compare)
            repeats.append(row)
        repeat_pose({s:data[s][0] for s in controls}, {s:data[s][1] for s in controls},
                    check_map=check)
        if views[-1]["passed"] and sum(r["quality"]["passed"] for r in repeats) >= 2:
            anchored, aligned = joint_ct(shared, views, anchor=2)
    del shared
    # Frozen test. Neither view fitting nor the decision above uses these points.
    landmarks = [runs[s]["points"] for s in order]
    original = pose_check([runs[s]["camera"] for s in order], landmarks, np.zeros((3,2)))
    try:
        trial = pose_check(candidates, landmarks, np.zeros((3,2)))
    except ValueError:
        trial = None
    try:
        joint["trial"] = pose_check(constrained, landmarks, np.zeros((3,2)))
    except ValueError:
        joint["trial"] = None
    if anchored:
        try:
            anchored["trial"] = pose_check(aligned, landmarks, np.zeros((3,2)))
        except ValueError:
            anchored["trial"] = None
    return dict(status="completed", views=views, original=original, trial=trial, joint=joint, repeats=repeats,
                anchored=anchored, background_pass=all(v["passed"] for v in views))
