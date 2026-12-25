"""Local consistency of high-attenuation projection features, without exporting points.

These are candidates in the image plane. Projected high density may include
enhanced tissue, superposed edges or hardware. No anatomical identity is inferred.
"""
import numpy as np
from scipy.ndimage import gaussian_filter as _bl_blur, maximum_filter as _bl_max
from scipy.ndimage import uniform_filter as _bl_box
from scipy.signal import fftconvolve as _bl_conv

if __package__:
    from .xa_ct_project import _ct_band, _ct_reference


def _bl_corners(image, raw):
    """Strong two-dimensional gradient changes close to dense DRR structures."""
    a,b = np.gradient(image)
    xx,yy,xy = [_bl_blur(z,2.) for z in (a*a,b*b,a*b)]
    weak = .5*(xx+yy-np.hypot(xx-yy,2*xy))
    mass = _bl_blur(raw,2.)
    ok = ((weak == _bl_max(weak,7)) & (weak > .001) &
          (weak > .08*(xx+yy)) & (mass > np.percentile(mass[16:-16,16:-16],35)))
    yy,xx = np.indices(image.shape)
    ok &= (xx >= 16)&(xx<112)&(yy>=16)&(yy<112)
    sites = np.argwhere(ok)
    chosen = []
    for i in np.argsort(-weak[ok], kind="stable"):
        p = sites[i]
        if all((p-q)@(p-q) >= 10**2 for q in chosen):
            chosen.append(p)
    return chosen


def _bl_energy(image):
    var = _bl_box(image**2,15)-_bl_box(image,15)**2
    return 15*np.sqrt(np.maximum(var,.0025))


def _bl_peak(src, p, dst, energy, center, *, unique=False):
    """Subpixel local NCC peak. Reject borders and competing peaks."""
    i,j = p
    y,x = center
    patch = src[i-7:i+8,j-7:j+8]
    patch = patch-patch.mean()
    norm = np.linalg.norm(patch)
    if norm < 1.2:
        return None
    patch /= norm
    if unique:
        scores = _bl_conv(dst,patch[::-1,::-1],mode="same")/energy
        scores = scores[8:-8,8:-8].copy()
        scores[y-12:y-3,x-12:x-3] = -1
        return bool(scores.max() < .95)
    field = dst[y-14:y+15,x-14:x+15]
    score = _bl_conv(field,patch[::-1,::-1],mode="valid")/energy[y-7:y+8,x-7:x+8]
    u,v = np.unravel_index(score.argmax(),score.shape)
    if u in (0,14) or v in (0,14) or score[u,v] < .58:
        return None
    peak = score[u,v]
    runner = score.copy()
    runner[max(0,u-3):u+4,max(0,v-3):v+4] = -1
    if peak-runner.max() < .065:
        return None
    left = np.array([score[u-1,v],score[u,v-1]])
    right = np.array([score[u+1,v],score[u,v+1]])
    offset = .5*(right-left)/np.maximum(2*peak-left-right,1.e-7)
    return center+np.array([u-7,v-7])+offset


def _bl_reciprocal(source, target, p, center):
    """Keep both ends in the same local window about the original DRR corner."""
    a,ea = source
    b,eb = target
    forward = _bl_peak(a,p,b,eb,center)
    if forward is None:
        return None
    back = _bl_peak(b,np.rint(forward).astype(int),a,ea,center)
    if back is None or np.linalg.norm(back-p) > 1.35:
        return None
    return forward


def _bl_spread(points):
    if not len(points):
        return 0,False
    quadrants = len(np.unique(points>=64,axis=0))
    rank = np.linalg.svd(points-points.mean(axis=0),compute_uv=False)
    return quadrants, bool(quadrants>=3 and len(rank)==2 and rank[-1]/np.sqrt(len(points)) >= 8.)


def _bl_assess(stats, train, held):
    # The robust shift is estimated with early-frame, even-tile candidates only.
    # Validation uses the second half and odd tiles. All distances below are
    # reported on the original 512 x 512 detector rather than the 128 grid.
    stats.update(fit=len(train), held=len(held), fit_quadrants=0, held_quadrants=0,
                 inliers=0, shift_px=None, held_before_px=None, held_after_px=None,
                 held_p90_px=None, supported=False, passed=False)
    a = np.asarray([p for p,d in train])
    b = np.asarray([p for p,d in held])
    stats["held_quadrants"], held_spread = _bl_spread(b)
    if not train:
        return dict(stats,status="insufficient_fit")
    d = np.array([d for p,d in train])
    center = np.median(d,axis=0)
    good = np.linalg.norm(d-center,axis=1)<=1.5
    stats["inliers"] = int(good.sum())
    stats["fit_quadrants"], fit_spread = _bl_spread(a[good])
    if len(train)<4 or good.sum()<4:
        return dict(stats,status="insufficient_fit")
    if good.mean()<.65 or not fit_spread:
        return dict(stats,status="unstable_fit")
    frozen = np.median(d[good],axis=0)
    stats["shift_px"] = float(4*np.linalg.norm(frozen))
    if len(held)<3 or not held_spread:
        return dict(stats,status="insufficient_holdout")
    offsets = np.array([d for p,d in held])
    before = 4*np.linalg.norm(offsets,axis=1)
    after = 4*np.linalg.norm(offsets-frozen,axis=1)
    stats.update(held_before_px=float(np.median(before)), held_after_px=float(np.median(after)),
                 held_p90_px=float(np.percentile(after,90)))
    if stats["shift_px"]>16. or stats["held_after_px"]>4. or stats["held_p90_px"]>6.:
        return dict(stats,status="inconsistent_holdout")
    if stats["held_before_px"]-stats["held_after_px"] < 1. or np.mean(after<before)<.67:
        return dict(stats,status="no_clear_gain",supported=bool(np.median(before)<=4.))
    return dict(stats,status="shift_supported",supported=True,passed=True)


def bone_landmarks(cine,drr,drr_alt):
    """Return scalar counts and holdout errors only. DRRs are positive splats."""
    raw,other = (np.asarray(x,dtype=np.float32) for x in (drr,drr_alt))
    if any(x.shape!=(128,128) or not np.isfinite(x).all() or x.min()<0 for x in (raw,other)):
        raise ValueError("Expected two finite nonnegative bone projections")
    if not np.isfinite(cine).all():
        raise ValueError("Invalid XA intensity")
    images = [_ct_band(raw),_ct_band(other),*_ct_reference(cine)]
    ref,alt,early,late = [(f,_bl_energy(f)) for f in images]
    corners = _bl_corners(ref[0],raw)
    info = dict(corners=len(corners),candidates=0,temporal=0,verified=0)
    fit,held = [],[]
    for p in corners:
        if not _bl_peak(ref[0],p,*ref,p,unique=True):
            continue
        q = _bl_reciprocal(ref,early,p,p)
        if q is None:
            continue
        info["candidates"] += 1
        train = (p//16).sum()%2 == 0
        if train:
            fit.append((p,q-p))
        r = _bl_reciprocal(ref,late,p,p)
        if r is None or np.linalg.norm(r-q)>1.5:
            continue
        info["temporal"] += 1
        # Close a second loop through the independently resampled DRR. The
        # point must denote the same late XA feature in both projections.
        s = _bl_reciprocal(ref,alt,p,p)
        if s is None or np.linalg.norm(s-p)>4.:
            continue
        t = _bl_reciprocal(alt,late,np.rint(s).astype(int),p)
        if t is None or np.linalg.norm(t-r)>1.5:
            continue
        info["verified"] += 1
        if not train:
            held.append((p,r-p))
    return _bl_assess(info,fit,held)
