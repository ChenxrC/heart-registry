"""Short extension hypotheses attached to a fixed two-view reconstruction.

Topology scores describe projected anatomy only. Corresponding endpoints
beyond the two reviewed landmarks are unknown. No hypothesis is promoted to
a patient-specific 3D branch.
"""
from itertools import product
import numpy as np
from .xa_curve_fit import fit_curve, _curve_samples, _curve_camera, _curve_project


def _eligible(legs, role):
    if role=="side":
        return [x for x in legs if .12 <= x["frac"] <= .88 and 1 <= x["radius"] <= 4.5
                and x["length"] >= 18]
    return [x for x in legs if x["terminal"]==role and x["length"] >= 18]


def _priority(x):
    return (min(x["radius"],6.) * x["score"] * min(x["length"]/40,1.),x["length"])


def select_pair(groups, role):
    a,b = [_eligible(legs,role) for legs in groups]
    if not a or not b:
        return None
    if role!="side":
        return [max(z,key=_priority) for z in (a,b)]
    choices = []
    for i,j in product(a,b):
        diff = abs(i["frac"]-j["frac"])
        lr = abs(np.log(i["radius"]/j["radius"]))
        if diff <= .15 and lr < np.log(2.1):
            choices.append((diff+.035*lr-.01*min(i["score"],j["score"]),[i,j]))
    return min(choices,key=lambda row:row[0])[1] if choices else None


def _probe(leg, native):
    line = _curve_samples(native(leg["line"]), 128)
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(line,axis=0),axis=1))]
    # An equal short 2D arc is a direction probe, not a homologous tip.
    return np.stack([np.interp(np.linspace(0.,min(24.,arc[-1]),25),arc,v) for v in line.T],axis=1)


def _root(cams, trunk, pair, role):
    if role in ("P1","P2"):
        return trunk[0 if role=="P1" else -1]
    arc = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(trunk,axis=0),axis=1))]
    curve = np.column_stack([np.interp(np.linspace(0,arc[-1],401),arc,col) for col in trunk.T])
    error = [np.linalg.norm(_curve_project(_curve_camera(c),curve)[0]-p[0],axis=1)
             for c,p in zip(cams,pair)]
    return curve[np.argmin(np.sum(np.square(error),axis=0))]


def _direction(a, b):
    v,w = a[-1]-a[0], b[-1]-b[0]
    if min(np.linalg.norm(v),np.linalg.norm(w)) < 2.:
        return None
    return float(np.degrees(np.arccos(np.clip(v@w/(np.linalg.norm(v)*np.linalg.norm(w)),-1.,1.))))


def estimate_extension(batch, trunk, role, native):
    cams = [v["camera"] for v in batch]
    pair = select_pair([v["legs"] for v in batch[:2]], role)
    if pair is None:
        return dict(status="unpaired")
    probes = [_probe(x,native) for x in pair]
    root = _root(cams[:2],trunk,probes,role)
    tests = _eligible(batch[2]["legs"],role)
    if role=="side":
        frac = np.mean([x["frac"] for x in pair])
        tests = sorted([x for x in tests if abs(frac-x["frac"])<=.15],key=lambda x:abs(x["frac"]-frac))
    else:
        tests = sorted(tests,key=_priority,reverse=True)
    if not tests:
        return dict(status="no_holdout")
    # The third branch is chosen by topology alone, never by its agreement
    # with the 3-D prediction. Only the first two curves enter the solver.
    branches = [*probes,_probe(tests[0],native)]
    try:
        result = fit_curve(cams,branches,count=11,root_xyz=root)
    except ValueError:
        return dict(status="invalid_geometry")
    stats = result["stats"]
    before,after = result["projected_before"],result["projected_after"]
    return dict(status="exploratory", count=len(tests),observed=branches, projected=after,
                stats=dict(before_deg=_direction(before[2],branches[2]),
                           after_deg=_direction(after[2],branches[2]),
                           root_error_px=stats["views"][2]["after"]["p1_px"],
                           before_px=stats["views"][2]["before"]["mean_px"],
                           after_px=stats["views"][2]["after"]["mean_px"],
                           converged=stats["converged"],bound_hit=stats["bound_hit"]))
