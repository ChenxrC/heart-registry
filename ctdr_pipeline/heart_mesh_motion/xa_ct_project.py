"""Experimental perspective projection of high-HU samples onto a native XA detector.

Only the source/detector translation is varied. In-memory candidates must
remain separate from the input geometry. This is a bone-weighted numerical
approximation, not a calibrated attenuation or image formation model.
"""
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.signal import fftconvolve


def _ct_basis(cam):
    basis = np.asarray([cam["u"], cam["v"], cam["n"]], float)
    if not np.allclose(basis @ basis.T, np.eye(3), atol=1.e-6):
        raise ValueError("Camera axes")
    if not np.allclose(np.array(cam["source"]) @ basis.T, [0., 0., -810.], atol=.01):
        raise ValueError("Unexpected source model")
    return basis


def _ct_render(samples, focal, shift, size=128):
    """Bilinear forward splatting. Source is at (0,0,-810) before translation."""
    x, y, z, w = samples
    depth = z + (810.-shift[2])
    # Fixed detector pixel centers, 4 x 4 area bins on the native image.
    u = (x-shift[0])*focal[0]/depth + (size-1)*.5
    v = (y-shift[1])*focal[1]/depth + (size-1)*.5
    ok = (u >= 0) & (v >= 0) & (u < size-1) & (v < size-1)
    u, v = u[ok], v[ok]
    a, b = u.astype(np.int32), v.astype(np.int32)
    du, dv = u-a, v-b
    ix = b*size+a
    # Approximate projected volume per unit area at the detector.
    weight = w[ok]*(810./depth[ok])**2
    image = np.zeros(size*size)
    for delta, f in [(0, (1-du)*(1-dv)), (1, du*(1-dv)), (size, (1-du)*dv), (size+1, du*dv)]:
        image += np.bincount(ix+delta, weights=weight*f, minlength=size*size)
    return image.reshape(size, size).astype("f4")


def _ct_band(image):
    # Positive for high attenuation in both modalities.
    band = gaussian_filter(image, 1.7) - gaussian_filter(image, 6.)
    scale = np.sqrt(gaussian_filter(band*band, 8.) + .04*np.mean(band**2) + 1.e-12)
    return np.tanh(.65*band/scale)


def _ct_reference(cine):
    if cine.ndim != 3 or len(cine) < 8 or cine.shape[1:] != (512, 512):
        raise ValueError("Expected native XA")
    out = []
    for half in np.array_split(cine, 2):
        sample = half[np.linspace(0,len(half)-1,min(10,len(half))).round().astype(int)].astype("f4")
        low, high = np.percentile(sample[:,56:456:3,56:456:3], [3,97], axis=(1,2))
        sample = (sample-low[:,None,None])/np.maximum(high-low,.02)[:,None,None]
        bg = np.percentile(sample, 75, axis=0).clip(-.2,1.2)
        out.append(_ct_band(-bg.reshape(128,4,128,4).mean(axis=(1,3)).astype("f4")))
    return out


def _ct_mask(fold):
    y,x = np.indices((128,128))
    return ((x>=16)&(x<112)&(y>=16)&(y<112)&((x//16+y//16)%2 == fold))


def _ct_score(ref, model, mask):
    a, b = ref[mask], model[mask]
    a, b = a-a.mean(), b-b.mean()
    return float(np.dot(a,b)/max(np.linalg.norm(a)*np.linalg.norm(b), 1.e-8))


def _ct_peaks(ref, mask, wide, focal):
    """FFT of masked NCC gives starting translations only, no held tiles used."""
    def conv(x, y):
        return fftconvolve(x, y[::-1,::-1], mode="valid")
    a = np.where(mask, ref - ref[mask].mean(), 0.)
    m = mask.astype("f4")
    var = conv(wide*wide, m) - conv(wide, m)**2/m.sum()
    score = conv(wide, a)/np.sqrt(np.maximum(var*np.sum(a*a), .001))
    good = (score == maximum_filter(score, size=19))
    yy, xx = np.nonzero(good)
    shifts = np.column_stack((xx,yy)) - (len(wide)-128)/2
    return [(float(score[y,x]), np.r_[s*810./focal, 0.]) for y,x,s in zip(yy,xx,shifts)
            if np.max(abs(s*810./focal)) <= 48.]


def _ct_refine(samples, focal, target, mask, start):
    # Reproject with the actual translated source. In particular, lateral
    # translation is not the same as shifting the previously rendered DRR.
    limit = np.array([52.,52.,40.])
    x,y,z,w = samples
    extent = 67*(z+850.)/min(focal) + 16
    ok = (abs(x-start[0]) <= extent) & (abs(y-start[1]) <= extent)
    subset = tuple(t[ok] for t in samples)

    def score(t):
        return _ct_score(target, _ct_band(_ct_render(subset, focal, t)), mask)

    best, shift = score(start), start.copy()
    for h in (5., 2.5, 1.25, .625, .3125):
        for axis in (0,1,2):
            base = shift.copy()
            for sign in (-1, 1):
                cand = base.copy()
                cand[axis] += sign*h*(4 if axis == 2 else 1)
                if np.any(abs(cand) > limit):
                    continue
                value = score(cand)
                if value > best:
                    best, shift = value, cand
    return best, shift


def ct_view(xyz, weights, pivot, cam, cine, *, joint_data=None):
    """Return aggregate diagnostics and a private camera for blind validation."""
    basis = _ct_basis(cam)
    proj = (xyz-np.asarray(pivot, "f4")) @ basis.astype("f4").T
    focal = np.asarray(cam["f"], float)/4
    use = ((abs(proj[:,0]) < 165)&(abs(proj[:,1]) < 165)&(abs(proj[:,2]) <= 230))
    samples = tuple(np.ascontiguousarray(t) for t in (*proj[use].T, weights[use]))
    targets = _ct_reference(cine)
    masks = [_ct_mask(f) for f in (0,1)]
    zero = np.zeros(3)
    wide = _ct_band(_ct_render(samples, focal, zero, size=288))
    initial = _ct_band(_ct_render(samples, focal, zero))
    fits = []
    for ref, mask in zip(targets, masks):
        peaks = sorted(_ct_peaks(ref, mask, wide, focal), key=lambda v:-v[0])
        starts = [zero]
        for _, q in peaks:
            if all(np.linalg.norm(q-s) > 8 for s in starts):
                starts.append(q)
            if len(starts) == 4:
                break
        fits.append(max((_ct_refine(samples, focal, ref, mask, s) for s in starts), key=lambda v:v[0]))
    # Never select the winning model on the later time half. The second
    # optimization is for repeatability only.
    shift, other = fits[0][1], fits[1][1]
    if joint_data is not None:
        joint_data.append(dict(cam=cam, basis=basis, focal=focal, samples=samples,
                               targets=targets, masks=masks, seeds=[shift@basis, other@basis]))
    final = _ct_band(_ct_render(samples, focal, shift))
    base = [_ct_score(t,initial,m) for t,m in zip(targets,masks)]
    post = [_ct_score(t,final,m) for t,m in zip(targets,masks)]
    lateral = float(np.linalg.norm((shift-other)[:2]))
    axial = float(abs(shift[2]-other[2]))
    bounded = any(np.any(abs(s) >= [51,51,39]) for s in (shift, other))
    ok = (not bounded and lateral <= 2. and axial <= 10. and
          post[1] >= .20 and post[1]-base[1] >= .06 and post[0] >= .20)
    stats = dict(train_before=base[0], train_after=post[0], held_before=base[1], held_after=post[1],
                 split_lateral_mm=lateral, split_axial_mm=axial, boundary=bool(bounded), passed=bool(ok))
    # All cameras in the common pivot-relative LPS model. Absolute LPS and
    # displacement vectors never enter the summary.
    candidate = dict(cam, source=(np.asarray(cam["source"]) + shift @ basis).tolist())
    return stats, candidate
