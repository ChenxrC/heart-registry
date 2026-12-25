"""Independent synthetic checks. No stored XA images or annotations."""
import json
import numpy as np
import pytest

from ctdr_pipeline.heart_mesh_motion.xa_bone_review_fit import bone_shift_basis, fit_bone_review
from ctdr_pipeline.heart_mesh_motion.xa_curve_fit import (
    _curve_camera, _curve_project, _curve_samples, fit_curve,
)
from ctdr_pipeline.heart_mesh_motion.xa_reviewed_curves import (
    _joint, _joint_loss, evaluate_curves,
)


def _camera(a,b):
    a,b = np.radians([a,b])
    n = np.array([np.sin(a),-np.cos(a)*np.cos(b),np.cos(a)*np.sin(b)])
    u = np.array([np.cos(a),np.sin(a)*np.cos(b),-np.sin(a)*np.sin(b)])
    return dict(n=n,u=u,v=[0.,-np.sin(b),-np.cos(b)],f=[4100.,4200.],sid=1120.,source=-810*n)


def _project(cams, pts):
    return np.stack([_curve_project(_curve_camera(c),pts)[0] for c in cams],axis=1)


@pytest.fixture
def sample():
    cams = [_camera(38,0),_camera(-33,0),_camera(18,22)]
    world = np.column_stack((np.zeros((101,2)),np.linspace(-20.,20.,101)))
    lines = _project(cams,world).transpose(1,0,2)
    arm = _project(cams,np.array([[0.,0.,3.],[5.,1.,6.]])).transpose(1,0,2)
    # Each arrow represents a different segment of the same projected ray.
    arm[:,1] = arm[:,0] + (arm[:,1]-arm[:,0])*np.array([[.7],[2.2],[1.4]])
    delta = (bone_shift_basis(cams) @ [7.,-5.,9.]).reshape(3,2)
    landmarks = _project(cams,np.random.default_rng(64).uniform(-27.,27.,(6,3)))
    return cams,lines,arm,delta,landmarks


def test_original_matches_baseline_and_arrow_lengths_do_not_define_tips(sample):
    cams,lines,arm,_,_ = sample
    result = evaluate_curves(cams,lines,[arm])
    assert result["status"] == "nominal_only" and result["bone_only"] is result["joint"] is None
    baseline = fit_curve(cams,lines,pin_ends=True)["stats"]["views"][2]
    assert result["nominal"]["after"] == baseline["after"]
    arm_data = result["nominal"]["branches"][0]
    assert arm_data["status"] == "exploratory"
    assert arm_data["root_error_px"] < 1.e-4 and arm_data["root_to_trunk_px"] < 1.e-6
    assert arm_data["direction_deg"] < 1.e-4


def test_bone_solution_retriangulates_then_joint_preserves_test_endpoints(sample):
    cams,lines,arm,delta,landmarks = sample
    augmented = lines+delta[:,None,:]
    result = evaluate_curves(cams,augmented,[arm+delta[:,None,:]],delta,landmarks+delta)
    assert result["status"] == "experimental_joint" and not result["camera_updated"]
    nominal, bone, joint = [result[k] for k in ("nominal","bone_only","joint")]
    for key in ("p1_px","p2_px"):
        assert nominal["after"][key] > 1.
        assert bone["after"][key] < 1.e-6
        assert joint["after"][key] == bone["after"][key]
    assert joint["before"] == bone["after"]
    assert joint["converged"] and joint["max_axis_update_px"] <= 1.5
    assert joint["objective_after"] <= joint["objective_before"]+1.e-8
    assert joint["branches"][0]["direction_deg"] < .01
    # Only ordered branch diagnostics can be lists: no raw geometry or matrices.
    def scalar_report(obj):
        for key,value in obj.items():
            if key=="branches":
                for row in value:
                    scalar_report(row)
            elif isinstance(value,dict):
                scalar_report(value)
            else:
                assert type(value) in (float,bool,int,str,type(None))
    scalar_report(result)
    json.dumps(result,allow_nan=False)


def test_test_vessels_cannot_influence_the_shift_or_train_direction(sample):
    cams,lines,arm,delta,landmarks = sample
    shifted = lines+delta[:,None,:]
    shifted[0] += [1.1,-.4]
    branches = arm+delta[:,None,:]
    r1 = evaluate_curves(cams,shifted,[branches],delta,landmarks+delta)
    branches[2,1] = 2*branches[2,0]-branches[2,1]
    shifted[2] += [13.,8.]
    r2 = evaluate_curves(cams,shifted,[branches],delta,landmarks+delta)
    assert r1["joint"]["after"] != r2["joint"]["after"]
    for key in ("objective_after","objective_before","max_axis_update_px","bone_after_px"):
        assert r1["joint"][key] == r2["joint"][key]
    for method in ("nominal","bone_only","joint"):
        b1,b2 = [r[method]["branches"][0] for r in (r1,r2)]
        assert b1["root_error_px"] == b2["root_error_px"]
        assert b1["direction_deg"]+b2["direction_deg"] == pytest.approx(180.)


def test_short_reversed_and_parallel_arrows_are_not_invented(sample):
    cams,lines,arm,_,_ = sample
    parallel = _project(cams,np.array([[0.,0.,0.],[5.,0.,0.]])).transpose(1,0,2)
    short = arm.copy()
    short[0,1] = short[0,0]
    flipped = arm.copy()
    flipped[0,1] = 2*flipped[0,0]-flipped[0,1]
    stats = evaluate_curves(cams,lines,[short,flipped,parallel])["nominal"]["branches"]
    assert [s["status"] for s in stats]==["short_direction","inconsistent_directions","near_parallel_planes"]
    assert all(s["direction_deg"] is None for s in stats)


def test_analytic_joint_gradient_and_reduced_motion(sample):
    cams,lines,_,_,marks = sample
    cameras = [_curve_camera(c) for c in cams]
    xyz = np.column_stack((np.zeros((7,2)),np.linspace(-20.,20.,7)))
    arc = [_curve_samples(line,7) for line in lines[:2]]
    targets = [_curve_samples(line,13) for line in lines[:2]]
    rng = np.random.default_rng(42)
    initial = xyz+rng.normal(size=xyz.shape)
    bones = rng.uniform(-26.,26.,(6,3))
    shift = rng.uniform(-.4,.4,(2,2))
    args = (initial,cameras,targets,arc,marks)
    loss, *grads = _joint_loss(xyz,shift,bones,*args)
    for x, grad in zip((xyz,shift,bones),grads):
        fd = np.empty_like(x)
        for idx in np.ndindex(x.shape):
            orig = x[idx]
            x[idx] = orig+1.e-5
            plus = _joint_loss(xyz,shift,bones,*args)[0]
            x[idx] = orig-1.e-5
            minus = _joint_loss(xyz,shift,bones,*args)[0]
            x[idx] = orig
            fd[idx] = (plus-minus)/2.e-5
        np.testing.assert_allclose(grad,fd,atol=1.e-5)
    basis = bone_shift_basis(cams)
    moved = lines[:2]+np.array([[[3.,1.]],[[.5,-2.]]])
    curve,update,info = _joint(cameras,moved,marks,xyz,xyz,basis)
    assert 0.<abs(update).max()<=1.5
    np.testing.assert_allclose(basis @ basis.T @ update.ravel(),update.ravel(),atol=1.e-8)
    np.testing.assert_array_equal(update[2],np.zeros(2))
    np.testing.assert_array_equal(curve[[0,-1]],xyz[[0,-1]])


def test_malformed_static_inputs_are_rejected(sample):
    cams,lines,arm,delta,marks = sample
    for d,m in ((delta,None),(delta+1.,marks),(delta[:2],marks),(delta,marks[:1]),(delta,marks*np.nan)):
        with pytest.raises(ValueError):
            evaluate_curves(cams,lines,[arm],d,m)
    with pytest.raises(ValueError):
        evaluate_curves(cams,lines,[arm[:2]])


def test_static_screen_to_joint_fit(sample):
    cams,lines,arm,delta,marks = sample
    corrected_marks = marks+delta
    stats, candidate = fit_bone_review(cams,corrected_marks,reference=2)
    assert stats["status"]=="candidate"
    result = evaluate_curves(cams,lines+delta[:,None,:],[arm+delta[:,None,:]],
                             candidate,corrected_marks)
    assert result["joint"]["after"]["mean_px"] < .05
    assert result["joint"]["branches"][0]["direction_deg"] < .05
    # Missing evidence still permits independent evaluation at nominal geometry.
    stats, rejected = fit_bone_review(cams,corrected_marks[:3],reference=2)
    assert rejected is None
    assert evaluate_curves(cams,lines,[arm],rejected,corrected_marks[:3])["joint"] is None
