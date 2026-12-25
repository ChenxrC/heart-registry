"""S7 focal deformation in LPS, integrated along each fixed divergent ray.

The backward map y = x - w(x) * B.T @ (t + a * B @ (x - p) / 60)
preserves the coordinate normal to the detector. B has native right/down rows.
This is a bounded, image-conditioned model, with no observable depth parameter.
"""

import ctypes as ct
import os
from pathlib import Path
import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import minimize
from .ray_drr import RayDRR, params
from .bone_drr_fit import make_metric

_SOURCE = r"""
__device__ float tri(const float* im,int X,int Y,int Z,float* q,float* g){
  int x=__float2int_rd(q[0]),y=__float2int_rd(q[1]),z=__float2int_rd(q[2]);
  if(x<0||y<0||z<0||x>=X-1||y>=Y-1||z>=Z-1) return 0;
  float a=q[0]-x,b=q[1]-y,c=q[2]-z,val=0;
  for(int k=0;k<2;k++){
    const float *f=im+((z+k)*Y+y)*X+x;
    float d=f[1]-f[0],e=f[X+1]-f[X],s=k?c:1-c;
    float lo=f[0]+a*d,hi=f[X]+a*e,t=lo+b*(hi-lo);
    val+=s*t;
    if(g){g[0]+=s*(d+b*(e-d));g[1]+=s*(hi-lo);g[2]+=k?t:-t;}
  }
  return val;
}
extern "C" __global__ void shade(const float *im, const float *weight,int X,int Y,int Z,
 const float *p,int N,int steps,float start,float step,float *out){
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=N*N) return;
  float u=(i%N-p[15])*p[17],v=(i/N-p[16])*p[18];
  float ray[3],pos[3],sum[5]={0};
  for(int j=0;j<3;j++){
    ray[j]=p[j+9]+u*p[j+3]+v*p[j+6];
    pos[j]=p[j]+start*ray[j];
  }
  for(int k=0;k<steps;k++){
    float q[3],r=0,d=0;
    for(int j=0;j<3;j++){
      float a=pos[j]+k*step*ray[j]-p[j+12];
      r-=p[j+3]*a/60; d+=p[j+6]*a/60;
      q[j]=p[28+j];
      for(int h=0;h<3;h++) q[j]+=p[19+j*3+h]*(pos[h]+k*step*ray[h]);
    }
    float w=tri(weight,X,Y,Z,q,nullptr);
    if(w==0){sum[0]+=tri(im,X,Y,Z,q,nullptr);continue;}
    for(int j=0;j<3;j++)q[j]-=w*(p[31+j]*(p[37]+r*p[39])+p[34+j]*(p[38]+d*p[40]));
    float g[3]={0},a=0,b=0;
    sum[0]+=tri(im,X,Y,Z,q,g);
    for(int j=0;j<3;j++){a-=w*g[j]*p[31+j];b-=w*g[j]*p[34+j];}
    sum[1]+=a;sum[2]+=b;sum[3]+=r*a;sum[4]+=d*b;
  }
  float len=step*sqrtf(1+u*u+v*v);
  for(int j=0;j<5;j++)out[j*N*N+i]=sum[j]*len;
}
"""


def basis(camera):
    return np.stack([-np.asarray(camera.u_lps), camera.v_lps])


def smoothstep(x):
    z = np.clip(x, 0.0, 1.0)
    return z * z * (3 - 2 * z)


def support(hu, labels, spacing):
    """Cubic taper around chambers and myocardium. Freeze high HU outside them."""
    if hu.shape != labels.shape or hu.ndim != 3:
        raise ValueError("Mismatched CT / masks")
    step = np.asarray(spacing)[::-1]
    core = (labels > 0) & (labels <= 5)
    if not core.any():
        raise ValueError("Empty heart")
    stride = 3
    sl = np.s_[::stride, ::stride, ::stride]
    # Avoid single noisy voxels anchoring a whole neighbourhood.
    dense = ndi.uniform_filter(hu.astype("f4"), size=(3, 5, 5)) > 245
    hard = ndi.maximum_filter((dense & ~core).astype("u1"), size=3)[sl] > 0
    outer = ndi.distance_transform_edt(~core[sl], sampling=stride * step)
    protect = ndi.distance_transform_edt(~hard, sampling=stride * step)
    grid = smoothstep((32 - outer) / 29) * smoothstep((protect - 6) / 28)
    w = ndi.affine_transform(
        grid.astype("f4"),
        np.eye(3) / stride,
        output_shape=hu.shape,
        order=1,
        mode="nearest",
    )
    return w


def factors(positions, weights, pivot, B, t):
    a = np.asarray(t, dtype=float)
    uv = (positions - pivot) @ B.T
    return weights[..., None] * ((a[:2] + uv * (a[2:] / 60.0)) @ B)


def checks(data, q):
    # In the [right, down, depth] basis, row three of D y is (0,0,1).
    xy, w, gw = data
    a, b = q[2:] / 60.0
    tx, ty = (q[:2] + xy * q[2:]).T
    u, v = gw.T
    det = (1 - w * a - tx * u) * (1 - w * b - ty * v) - tx * v * ty * u
    return dict(
        sampled_det_min=float(det.min()),
        sampled_det_max=float(det.max()),
        sampled_peak_mm=float((w * np.hypot(tx, ty)).max()),
    )


class LocalDRR(RayDRR):
    """CUDA 12 driver. Input/return detector images are in native S7 coordinates."""

    def __init__(self, volume, w, m, b):
        self.w = np.ascontiguousarray(w, dtype="f4")
        if (
            w.shape != volume.shape
            or not np.isfinite(w).all()
            or w.min() < 0
            or w.max() > 1
        ):
            raise ValueError("Invalid deformation weights")
        super().__init__(volume, m, b)

    def _init(self):
        folder = Path(os.environ["CUDA_PATH"]) / "bin"
        with os.add_dll_directory(str(folder)):
            rt = ct.WinDLL(str(folder / "nvrtc64_120_0.dll"))
            pr = ct.c_void_p()
            if rt.nvrtcCreateProgram(
                ct.byref(pr), _SOURCE.encode(), b"shade.cu", 0, None, None
            ):
                raise RuntimeError("NVRTC initialization failed")
            try:
                size = ct.c_size_t()
                if rt.nvrtcCompileProgram(pr, 0, None):
                    rt.nvrtcGetProgramLogSize(pr, ct.byref(size))
                    log = ct.create_string_buffer(size.value)
                    rt.nvrtcGetProgramLog(pr, log)
                    raise RuntimeError(log.value.decode())
                if rt.nvrtcGetPTXSize(pr, ct.byref(size)):
                    raise RuntimeError("PTX size unavailable")
                ptx = ct.create_string_buffer(size.value)
                if rt.nvrtcGetPTX(pr, ptx):
                    raise RuntimeError("PTX unavailable")
            finally:
                rt.nvrtcDestroyProgram(ct.byref(pr))
        self.module, self.kernel = ct.c_void_p(), ct.c_void_p()
        self._call("cuModuleLoadData", ct.byref(self.module), ptx)
        self._call("cuModuleGetFunction", ct.byref(self.kernel), self.module, b"shade")
        self.v = self._buffer(self.vol.nbytes)
        self.weight = self._buffer(self.w.nbytes)
        self.p = self._buffer(41 * 4)
        self.out = self._buffer(512 * 512 * 5 * 4)
        self._copy(self.v, self.vol)
        self._copy(self.weight, self.w)

    def render(self, cam, pivot, q, n=512, step=0.8, center=810.0, half=245.0):
        par = np.r_[
            params(cam, pivot, self.m, self.b, n), (basis(cam) @ self.m.T).ravel(), q
        ].astype("f4")
        if (
            not 1 <= n <= 512
            or par.shape != (41,)
            or not np.isfinite(par).all()
            or not np.isfinite([center, step, half]).all()
            or not 0 < step <= 2 * half
        ):
            raise ValueError("Invalid ray settings")
        self._copy(self.p, par)
        args = [
            self.v,
            self.weight,
            *[ct.c_int(s) for s in self.vol.shape[::-1]],
            self.p,
            ct.c_int(n),
            ct.c_int(round(2 * half / step)),
            ct.c_float(center - half + step / 2),
            ct.c_float(step),
            self.out,
        ]
        pointers = (ct.c_void_p * len(args))(*(ct.addressof(z) for z in args))
        self._call(
            "cuLaunchKernel",
            self.kernel,
            (n * n + 127) // 128,
            1,
            1,
            128,
            1,
            1,
            0,
            None,
            pointers,
            None,
        )
        arr = np.empty((5, n, n), dtype="f4")
        self._call(
            "cuMemcpyDtoH_v2",
            ct.c_void_p(arr.ctypes.data),
            self.out,
            ct.c_size_t(arr.nbytes),
        )
        return arr[:, :, ::-1].copy()


def split(card):
    y, x = np.indices(card.shape)
    roi = ndi.distance_transform_edt(card < 2.0) <= 22
    roi &= (x >= 90) & (x < 422) & (y >= 175) & (y < 470)
    roi &= ~(((abs(x - 295) < 11) & (y < 368)) | ((abs(y - 366) < 10) & (x >= 286)))
    hold = roi & (
        ((y >= 285) & (y < 309)) | ((y >= 344) & (y < 366)) | ((y >= 407) & (y < 433))
    )
    train = roi & ~ndi.binary_dilation(hold, iterations=6)
    if min(hold.sum(), train.sum()) < 1500:
        raise ValueError("Insufficient cardiac support")
    return train, hold


def independent(render, frame, train, limits=(8.0, 15.0, 3.0, 3.0)):
    prior = np.asarray(limits, dtype=float)
    q = np.zeros(4)
    for n, step, band in [(160, 1.6, (1.5, 7.5)), (256, 1.2, (1.4, 8.0))]:
        metric = make_metric(frame, train, n, band)

        def fun(z):
            img = render(z * prior, n=n, step=step)
            score, g = metric.value_grad(img[0])
            return -score + 0.009 * (z @ z), -prior * np.einsum(
                "ijk,jk->i", img[1:], g
            ) + 0.018 * z

        fit = minimize(
            fun,
            q / prior,
            jac=True,
            method="L-BFGS-B",
            bounds=[(-1.0, 1.0)] * 4,
            options=dict(maxiter=26, gtol=4.0e-5, ftol=1.0e-7),
        )
        if not np.isfinite(fit.x).all():
            raise ValueError("Nonfinite pose")
        q = fit.x * prior
    return q


def smooth(q, penalty=0.12):
    D = np.diff(np.eye(len(q)), n=2, axis=0)
    return np.linalg.solve(np.eye(len(q)) + penalty * (D.T @ D), q)


def omit(q, i):
    """All input poses were fitted from one frame apiece, without warm starts."""
    if not 0 < i < len(q) - 1:
        raise ValueError("Interior frames only")
    return np.delete(q, i, axis=0).mean(axis=0), (q[i - 1] + q[i + 1]) * 0.5


def high_motion(x, mask, sigma=2.8):
    # Separable over time. Excluded pixels cannot enter the normalized blur.
    m = mask.astype("f4")

    def low(z):
        return cv2.GaussianBlur(z, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)

    z = low(m * x) / np.maximum(low(m), 1.0e-6)
    return (z - z[mask].mean()) * m


def gain(raw, ref, mask):
    metric = make_metric(raw, mask, 512, (2.8, 16.0))
    a = metric.band(ref)[mask]
    b = metric.band(-raw)[mask]
    return float(np.clip(a @ b / (a @ a + 1.0e-6), 0.2, 2.0))


def relative(render, base, delta_gray, train, scale):
    n = 256

    def half(a):
        return cv2.resize(a.astype("f4"), (n, n), interpolation=cv2.INTER_AREA)

    mask = half(train) > 0.999

    def residual(a):
        return high_motion(a, mask, 1.4)

    target = residual(-half(train * delta_gray))
    ref = render(base, n=n, step=1.2)[0]
    size = np.array([3.5, 3.5, 3.5, 3.5])

    def fun(z):
        img = render(base + z * size, n=n, step=1.2)
        err = (scale * residual(img[0] - ref) - target)[mask]
        grad = np.stack([residual(ch)[mask] for ch in img[1:]])
        return 0.5 * np.mean(err**2) + 0.18 * z @ z, (grad @ err) * (
            scale * size / len(err)
        ) + 0.36 * z

    fit = minimize(
        fun,
        np.zeros(4),
        jac=True,
        method="L-BFGS-B",
        bounds=[(-1.0, 1.0)] * 4,
        options=dict(maxiter=20, gtol=0.0001, ftol=1.0e-6),
    )
    if not np.isfinite(fit.x).all():
        raise ValueError("Nonfinite motion")
    return fit.x * size


def motion_scores(real, pred, mask):
    a = np.concatenate([high_motion(x, mask)[mask] for x in real])
    b = np.concatenate([high_motion(x, mask)[mask] for x in pred])
    den = float(np.linalg.norm(a) * np.linalg.norm(b))
    return dict(
        static_rmse=float(np.sqrt(np.mean(a * a))),
        motion_rmse=float(np.sqrt(np.mean((a - b) ** 2))),
        ncc=float(a @ b / den) if den > 1.0e-8 else None,
    )


def full_checks(w, aff, pivot, B, q):
    """Evaluate at every active voxel centre in bounded-size chunks."""
    m, b = aff
    stats = []
    for start in range(0, w.shape[0], 6):
        block = np.column_stack(np.nonzero(w[start : start + 6] > 0))
        if not len(block):
            continue
        block[:, 0] += start
        if np.any((block < 1) | (block >= np.array(w.shape) - 1)):
            raise ValueError("Deformation reaches the volume edge")
        dw = np.stack(
            [
                (w[tuple((block + ds).T)] - w[tuple((block - ds).T)]) * 0.5
                for ds in np.eye(3, dtype=int)
            ],
            axis=1,
        )
        xy = ((block[:, ::-1] - b) @ np.linalg.inv(m).T - pivot) @ B.T
        sample = (xy / 60.0, w[tuple(block.T)], dw[:, ::-1] @ m @ B.T)
        stats.append([checks(sample, t) for t in q])
    if not stats:
        raise ValueError("Empty support")
    return [
        {
            name: float(
                (min if name.endswith("_min") else max)(
                    batch[i][name] for batch in stats
                )
            )
            for name in stats[0][0]
        }
        for i in range(len(q))
    ]
