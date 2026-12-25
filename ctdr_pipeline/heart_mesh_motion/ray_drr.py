"""Cone-beam bone DRR. Midpoint sampling, exact trilinear derivatives, LPS mm.

Camera perturbations move source and detector together. The six derivative
channels are world translations and left rotations around the current pivot.
The reference NumPy/SciPy implementation is also useful for gradient checks.
"""

import ctypes as ct
import os
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial.transform import Rotation

from .attachment import transform_camera
from .geometry import resize_camera

_KERNEL = r"""
extern "C" __global__ void cast(const float *im, int X,int Y,int Z,const float *p,
                               int N,int steps, float start, float step,float *out){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=N*N)return;
    float u=(i%N-p[15])*p[17],v=(i/N-p[16])*p[18];
    float ray[3],pos[3],sum[7]={0};
    for(int j=0;j<3;j++){
        ray[j]=p[j+9]+u*p[j+3]+v*p[j+6];
        pos[j]=p[j]+start*ray[j];
    }
    for(int k=0;k<steps;k++){
        float xyz[3],q[3];
        for(int j=0;j<3;j++){
            xyz[j]=pos[j]+k*step*ray[j];
            q[j]=p[28+j];
            for(int h=0;h<3;h++)q[j]+=p[19+j*3+h]*(pos[h]+k*step*ray[h]);
        }
        int x=__float2int_rd(q[0]),y=__float2int_rd(q[1]),z=__float2int_rd(q[2]);
        if(x<0||y<0||z<0||x>=X-1||y>=Y-1||z>=Z-1)continue;
        float a=q[0]-x,b=q[1]-y,c=q[2]-z;
        const float *f=im+(z*Y+y)*X+x;
        float g[3]={0},val=0;
        for(int m=0;m<2;m++){
            float w=m?c:1-c;
            const float *t=f+m*X*Y;
            float d=t[1]-t[0],e=t[X+1]-t[X];
            float lo=t[0]+a*d,hi=t[X]+a*e;
            float s=lo+b*(hi-lo);
            g[0]+=w*(d+b*(e-d)); g[1]+=w*(hi-lo);g[2]+=m?s:-s;
            val+=s*w;
        }
        sum[0]+=val;
        float t[3];
        for(int j=0;j<3;j++){
            t[j]=p[19+j]*g[0]+p[22+j]*g[1]+p[25+j]*g[2];
            xyz[j]-=p[12+j];
            sum[1+j]+=t[j];
        }
        for(int j=0;j<3;j++){
            int l=(j+1)%3,m=(j+2)%3;
            sum[4+j]+=xyz[l]*t[m]-xyz[m]*t[l];
        }
    }
    float len=step*sqrtf(1+u*u+v*v);
    for(int j=0;j<7;j++)out[j*N*N+i]=sum[j]*len;
}
"""


def pose(cam, pivot, parameters):
    """Translation in world mm then rotation vector in degrees about pivot."""
    p = np.asarray(parameters, float)
    rot = Rotation.from_rotvec(np.deg2rad(p[3:])).as_matrix()
    m = np.eye(4)
    m[:3, :3] = rot
    m[:3, 3] = pivot + p[:3] - rot @ pivot
    return transform_camera(cam, m)


def rotation_jacobian(degrees):
    x, y, z = np.deg2rad(degrees)
    W = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    a = np.linalg.norm([x, y, z])
    if a < 1e-5:
        return np.eye(3) + 0.5 * W + (W @ W) / 6
    return np.eye(3) + (1 - np.cos(a)) / a**2 * W + (a - np.sin(a)) / a**3 * (W @ W)


def affine(image):
    direction = np.asarray(image.GetDirection()).reshape(3, 3)
    m = np.linalg.inv(direction @ np.diag(image.GetSpacing()))
    return m, -m @ image.GetOrigin()


def params(cam, pivot, m, b, n):
    c = resize_camera(cam, (n, n))
    sid = (c.detector_center_lps_mm - c.source_lps_mm) @ c.n_lps
    return np.r_[
        c.source_lps_mm,
        c.u_lps,
        c.v_lps,
        c.n_lps,
        pivot,
        c.principal_xy_px,
        c.spacing_row_col_mm[::-1] / sid,
        m.ravel(),
        b,
    ]


def reference(vol, m, b, cam, pivot, n, steps, start, step):
    p = params(cam, pivot, m, b, n)
    y, x = np.indices((n, n))
    u, v = (x - p[15]) * p[17], (y - p[16]) * p[18]
    ray = p[9:12] + u[..., None] * p[3:6] + v[..., None] * p[6:9]
    image = np.zeros((n, n))
    for t in range(0, steps, 16):
        dist = start + step * np.arange(t, min(t + 16, steps))
        q = (p[:3] + dist[:, None, None, None] * ray) @ m.T + b
        image += map_coordinates(vol, np.moveaxis(q[..., ::-1], -1, 0), order=1).sum(0)
    return image * step * np.linalg.norm(ray, axis=2)


class RayDRR:
    """One CT texture and CUDA driver context per instance. No CUDA Python dependencies."""

    def __init__(self, volume, m, b):
        self.vol = np.ascontiguousarray(volume, dtype="f4")
        self.m, self.b = np.asarray(m), np.asarray(b)
        if self.vol.ndim != 3 or min(self.vol.shape) < 2 or self.vol.size >= 2**31:
            raise ValueError("Expected finite 3D volume")
        if self.m.shape != (3, 3) or self.b.shape != (3,) or not np.isfinite(self.vol).all():
            raise ValueError("Bad CT data or transform")
        self.memory = []
        self.context = ct.c_void_p()
        self.gpu = ct.WinDLL("nvcuda.dll")
        self._call("cuInit", 0)
        self._call("cuCtxCreate_v2", ct.byref(self.context), 0, 0)
        try:
            self._init()
        except Exception:
            self.close()
            raise

    def _call(self, name, *args):
        status = getattr(self.gpu, name)(*args)
        if status:
            raise RuntimeError(f"{name} error {status}")

    def _buffer(self, size):
        ptr = ct.c_void_p()
        self._call("cuMemAlloc_v2", ct.byref(ptr), ct.c_size_t(size))
        self.memory.append(ptr)
        return ptr

    def _copy(self, ptr, data):
        self._call("cuMemcpyHtoD_v2", ptr, ct.c_void_p(data.ctypes.data), ct.c_size_t(data.nbytes))

    def _init(self):
        folder = Path(os.environ["CUDA_PATH"]) / "bin"
        with os.add_dll_directory(str(folder)):
            rt = ct.WinDLL(str(folder / "nvrtc64_120_0.dll"))
            program = ct.c_void_p()
            if rt.nvrtcCreateProgram(ct.byref(program), _KERNEL.encode(), b"drr.cu", 0, None, None):
                raise RuntimeError("NVRTC initialization failed")
            try:
                size = ct.c_size_t()
                if rt.nvrtcCompileProgram(program, 0, None):
                    rt.nvrtcGetProgramLogSize(program, ct.byref(size))
                    log = ct.create_string_buffer(size.value)
                    rt.nvrtcGetProgramLog(program, log)
                    raise RuntimeError(log.value.decode())
                if rt.nvrtcGetPTXSize(program, ct.byref(size)):
                    raise RuntimeError("PTX unavailable")
                ptx = ct.create_string_buffer(size.value)
                if rt.nvrtcGetPTX(program, ptx):
                    raise RuntimeError("PTX unavailable")
            finally:
                rt.nvrtcDestroyProgram(ct.byref(program))
        self.module, self.kernel = ct.c_void_p(), ct.c_void_p()
        self._call("cuModuleLoadData", ct.byref(self.module), ptx)
        self._call("cuModuleGetFunction", ct.byref(self.kernel), self.module, b"cast")
        self.v = self._buffer(self.vol.nbytes)
        self.p = self._buffer(31 * 4)
        self.out = self._buffer(512 * 512 * 7 * 4)
        self._copy(self.v, self.vol)

    def render(self, cam, pivot, n=128, step=2.0, center=810.0, half=245.0):
        if not (
            isinstance(n, int)
            and 1 <= n <= 512
            and step > 0
            and half >= step / 2
            and np.isfinite([step, center, half]).all()
        ):
            raise ValueError("Invalid sampling")
        par = params(cam, pivot, self.m, self.b, n).astype("f4")
        if par.shape != (31,) or not np.isfinite(par).all():
            raise ValueError("Invalid geometry")
        self._copy(self.p, par)
        args = [
            self.v,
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
        arr = np.empty((7, n, n), dtype="f4")
        self._call("cuMemcpyDtoH_v2", ct.c_void_p(arr.ctypes.data), self.out, ct.c_size_t(arr.nbytes))
        return arr

    def close(self):
        if self.context.value:
            self._call("cuCtxDestroy_v2", self.context)
            self.context = ct.c_void_p()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
