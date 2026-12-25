"""Manual XA review protocol. No patient identifiers, no automatic confirmation."""
from collections import Counter
import numpy as np

SCHEMA = "rca-static-review-v1"
SLOTS = {"branches":2, "bone":6, "pair":4}
DECISIONS = ("pending","same","different","unclear")


def _check(ok):
    if not ok:
        raise ValueError("Invalid review structure or observations")


def _row(raw, kind):
    _check(isinstance(raw,dict) and set(raw)=={"decision","points"})
    decision,q = raw["decision"],raw["points"]
    _check(decision in DECISIONS)
    def coords(v):
        if v is None:
            _check(decision!="same")
            return
        _check(type(v) is list and len(v)==2 and
               all(type(x) in (float,int) and 0<=x<=1 for x in v))
    _check(type(q) is list and len(q)==(2 if kind=="pair" else 3))
    if kind=="branches":
        for part in q:
            _check(type(part) is list and len(part)==2)
            for v in part:
                coords(v)
            if decision=="same":
                _check(np.linalg.norm(np.subtract(*part))*240>=5.)
    else:
        for v in q:
            coords(v)


def _rows(rows, kind):
    _check(type(rows) is list and len(rows)==SLOTS[kind])
    for row in rows:
        _row(row,kind)
    yes = [r["points"] for r in rows if r["decision"]=="same"]
    # Prevent duplicate static points being counted as additional observations.
    if kind!="branches":
        for i,points in enumerate(yes):
            for previous in yes[:i]:
                _check(np.min(np.linalg.norm(np.subtract(points,previous),axis=1))*240>=4.)
    return yes


def parse_review(data, views):
    """Check the complete protocol, then reorder observations to stereo, stereo, audit."""
    _check(isinstance(data,dict) and set(data)=={"schema","groups"} and data["schema"]==SCHEMA)
    _check(type(data["groups"]) is dict and set(data["groups"])==set(views)=={"A","B"})
    clean = {}
    for lab, batch in views.items():
        record = data["groups"][lab]
        _check(type(record) is dict and set(record)=={"views","branches","bone","pair"})
        order = [x["series"] for x in batch]
        expected = [dict(series=x["series"],frame=x["frame"]) for x in sorted(batch,key=lambda x:x["series"])]
        _check(record["views"]==expected and all(type(v) is int for pair in record["views"] for v in pair.values()))
        _check(type(record["pair"]) is list and len(record["pair"])==3)
        permutation = [sorted(order).index(i) for i in order]
        def take(kind, shape):
            v = np.array(_rows(record[kind],kind),float).reshape(-1,*shape)
            return 61.5 + 388.*v[:,permutation]
        pairs = [61.5+388.*np.asarray(_rows(record["pair"][i],"pair"),float).reshape(-1,2,2)
                 for i in permutation]
        rows = [*record["branches"],*record["bone"],*(r for part in record["pair"] for r in part)]
        decisions = Counter(row["decision"] for row in rows)
        clean[lab] = dict(branches=take("branches",(3,2,2)),bone=take("bone",(3,2)),
                          pair=pairs,decision_counts=dict(decisions))
    return clean


def review_same_view(observations):
    """Pure 2D consistency on the candidate DRR. Never shift nominal XA cameras."""
    p = np.asarray(observations,float)
    if p.ndim!=3 or p.shape[1:]!=(2,2) or not np.isfinite(p).all():
        raise ValueError("Need XA/DRR pairs")
    info = dict(count=len(p),status="insufficient",before_px=None,after_px=None,
                correction_magnitude_px=None,worst_px=None)
    if len(p)<3:
        return info
    if min(np.linalg.svd(v-v.mean(axis=0),compute_uv=False)[1]/np.sqrt(len(v)) for v in
           p.transpose(1,0,2))<12:
        return dict(info,status="poor_distribution")
    delta = p[:,0]-p[:,1]
    pred = np.stack([np.median(np.delete(delta,i,axis=0),axis=0) for i in range(len(delta))])
    before,after = np.linalg.norm(delta,axis=1),np.linalg.norm(delta-pred,axis=1)
    ok = np.median(after)<=5 and after.max()<=10 and np.median(before)-np.median(after)>=1
    return dict(info,status="consistent_2d_only" if ok else "no_stable_gain",
                before_px=float(np.median(before)),after_px=float(np.median(after)),
                correction_magnitude_px=float(np.linalg.norm(np.median(delta,axis=0))),
                worst_px=float(after.max()))
