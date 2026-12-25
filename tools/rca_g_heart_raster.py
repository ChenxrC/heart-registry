"""Perspective line integrals of a closed organ surface in CTA XYZ millimetres.

Each integer pixel centre defines one ray. Interpolate reciprocal depth twice
in image space (edges then scanlines), pair sorted intersections, and convert
depth intervals into metric lengths along the ray. Even/odd filling handles
concave structures, disconnected parts and cavities independently of winding.
Both implementations use half-open intervals to assign shared edges once.
No image-plane resampling, pose change, density model or file inputs.
"""

from functools import lru_cache
import numpy as np
from scipy import sparse


def _arrays(vertices, faces):
    v = np.asarray(vertices, dtype=float)
    f = np.asarray(faces)
    if (
        v.ndim != 2
        or v.shape[1] != 3
        or len(v) < 4
        or not np.isfinite(v).all()
        or f.ndim != 2
        or f.shape[1] != 3
        or not len(f)
        or f.dtype.kind not in "iu"
        or f.min() < 0
        or f.max() >= len(v)
    ):
        raise ValueError("Expected finite XYZ vertices and indexed triangles")
    return v, np.ascontiguousarray(f, dtype=np.int32)


@lru_cache(maxsize=16)
def _connectivity(n, indices):
    f = np.frombuffer(indices, np.int32).reshape(-1, 3)
    a = f.ravel()
    b = np.roll(f, -1, axis=1).ravel()
    codes = np.minimum(a, b).astype(np.int64) * n + np.maximum(a, b)
    pairs, idx, counts = np.unique(codes, return_inverse=True, return_counts=True)
    winding = np.bincount(idx, weights=np.sign(b - a))
    graph = sparse.csr_matrix(
        (np.ones(len(pairs)), (pairs // n, pairs % n)), shape=(n, n)
    )
    components = sparse.csgraph.connected_components(
        graph, directed=False, return_labels=False
    )
    return dict(
        vertices=n,
        faces=len(f),
        edges=len(pairs),
        components=int(components),
        euler=n - len(pairs) + len(f),
        watertight=bool(np.all(counts == 2) and not np.any(a == b)),
        boundary_edges=int(np.sum(counts == 1)),
        nonmanifold_edges=int(np.sum(counts > 2)),
        consistent_winding=bool(not np.any(winding)),
    )


def topology(vertices, faces):
    """Check edge incidence and winding. Does not rule out self-intersection."""
    v, f = _arrays(vertices, faces)
    a, b, c = (v[j] for j in f.T)
    normal = np.cross(b - a, c - a)
    area = 0.5 * np.linalg.norm(normal, axis=1)
    return dict(
        **_connectivity(len(v), f.tobytes()),
        degenerate_faces=int((area < 1.0e-10).sum()),
        area_mm2=float(area.sum()),
        signed_volume_ml=float(np.sum((a - v.mean(0)) * normal) / 6000.0),
    )


@lru_cache(maxsize=16)
def _ray_scale(width, matrix):
    # Metric distance per homogeneous depth unit on (x,y,1).
    m = np.linalg.inv(np.frombuffer(matrix, float).reshape(3, 3))
    k = np.arange(width)
    rays = k[None, :, None] * m[:, 0] + k[:, None, None] * m[:, 1] + m[:, 2]
    return np.linalg.norm(rays, axis=2)


def _ranges(start, end, width):
    """Expand clipped half-open intervals into (interval, pixel) indices."""
    lo = np.ceil(np.clip(start, 0, width)).astype(np.int64)
    n = np.ceil(np.clip(end, 0, width)).astype(np.int64) - lo
    idx = np.repeat(np.arange(len(n)), n)
    return idx, np.arange(len(idx)) + (lo + n - np.cumsum(n))[idx]


def _numpy(coords, faces, width):
    # Map sorted y ranges to rows. Both edges of a shared triangle are
    # always interpolated in increasing y, avoiding inconsistent round-off.
    order = np.argsort(coords[faces, 1], axis=1)
    a, b, c = coords[np.take_along_axis(faces, order, axis=1)].transpose(1, 0, 2)
    i, y = _ranges(a[:, 1], c[:, 1], width)

    def edge(p, q):
        t = (y - p[:, 1]) / (q[:, 1] - p[:, 1])
        return p[:, 0] + t * (q[:, 0] - p[:, 0]), p[:, 2] + t * (q[:, 2] - p[:, 2])

    x1, h1 = edge(a[i], c[i])
    lower = y[:, None] < b[i, 1, None]
    x2, h2 = edge(np.where(lower, a[i], b[i]), np.where(lower, b[i], c[i]))
    j, x = _ranges(np.minimum(x1, x2), np.maximum(x1, x2), width)
    t = (x - x1[j]) / (x2[j] - x1[j])
    depth = 1.0 / (h1[j] + t * (h2[j] - h1[j]))
    ix = y[j] * width + x
    order = np.lexsort((depth, ix))
    first, last = order[::2], order[1::2]
    if len(first) != len(last) or np.any(ix[first] != ix[last]):
        raise ValueError("Unpaired surface intersections")
    return np.bincount(
        ix[first], weights=depth[last] - depth[first], minlength=width * width
    ).reshape(width, width)


def thickness(vertices, faces, P, width=400, *, backend="auto"):
    """Return float32 (width,width) ray lengths in mm, including clipped views.

    The entire surface must be in front of the camera. A ray that intersects
    two separated lobes includes both intervals, excluding the exterior gap.
    'auto' uses a transient native kernel when available, otherwise NumPy.
    """
    v, f = _arrays(vertices, faces)
    if not _connectivity(len(v), f.tobytes())["watertight"]:
        raise ValueError("Expected a closed triangle surface")
    p = np.asarray(P, float)
    if (
        not isinstance(width, (int, np.integer))
        or width <= 0
        or width**2 > np.iinfo(np.int32).max
        or p.shape != (3, 4)
        or not np.isfinite(p).all()
        or np.linalg.matrix_rank(p[:, :3]) < 3
    ):
        raise ValueError("Expected pinhole matrix and positive image width")
    pts = v @ p[:, :3].T + p[:, 3]
    if np.min(pts[:, 2]) <= 0:
        raise ValueError("Surface must be in front of camera")
    pts[:, 2] = 1.0 / pts[:, 2]
    pts[:, :2] *= pts[:, 2:]
    if not np.isfinite(pts).all():
        raise ValueError("Non-finite projected vertices")
    if backend not in ("auto", "numpy", "native"):
        raise ValueError("Unknown raster backend")
    fn = None if backend == "numpy" else _native()
    if fn is None:
        if backend == "native":
            raise RuntimeError("Native rasterizer unavailable")
        depth = _numpy(pts, f, width)
    else:
        depth = np.zeros((width, width), float)
        code = fn(np.ascontiguousarray(pts), f, len(f), width, depth)
        if code < 0:
            raise RuntimeError("Insufficient rasterizer memory")
        if code:
            raise ValueError("Unpaired surface intersections")
    return (depth * _ray_scale(width, p[:, :3].tobytes())).astype(np.float32)


# Optional acceleration for thousands of organ/time/view combinations. Only
# this fixed kernel is sent to the compiler. All patient arrays stay in RAM.
_CPP = r"""
#include <vector>
#include <algorithm>
#include <cmath>

struct Hit { double depth; int previous; };
static int bound(double x, int w) {
    return x<=0 ? 0 : (x>=w ? w : int(std::ceil(x)));
}
#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif
extern "C" EXPORT int raster(const double *pts, const int *faces, int count, int w, double *out) {
    try {
        std::vector<int> head(w*w,-1);
        std::vector<Hit> hits;
        hits.reserve(w*w*2);
        for(int i=0;i<count;i++) {
            const double *a=pts+3*faces[3*i], *b=pts+3*faces[3*i+1], *c=pts+3*faces[3*i+2];
            if (a[1]>b[1]) std::swap(a,b);
            if (b[1]>c[1]) std::swap(b,c);
            if (a[1]>b[1]) std::swap(a,b);
            const int start=bound(a[1],w), end=bound(c[1],w);
            for(int y=start;y<end;y++) {
                const double *l=y<b[1]?a:b, *r=y<b[1]?b:c;
                const double u=(y-a[1])/(c[1]-a[1]), v=(y-l[1])/(r[1]-l[1]);
                const double x0=a[0]+u*(c[0]-a[0]), x1=l[0]+v*(r[0]-l[0]);
                const double h0=a[2]+u*(c[2]-a[2]), h1=l[2]+v*(r[2]-l[2]);
                const int lo=bound(std::min(x0,x1),w), hi=bound(std::max(x0,x1),w);
                for(int x=lo;x<hi;x++) {
                    const int index=y*w+x;
                    const double t=(x-x0)/(x1-x0);
                    hits.push_back(Hit{1./(h0+t*(h1-h0)),head[index]});
                    head[index]=int(hits.size())-1;
                }
            }
        }
        std::vector<double> depths;
        depths.reserve(8);
        for(int i=0;i<w*w;i++) {
            int a=head[i];
            if(a<0) continue;
            int b=hits[a].previous;
            if(b<0) return 1;
            if(hits[b].previous<0) {
                out[i]=std::abs(hits[a].depth-hits[b].depth);
                continue;
            }
            depths.clear();
            for(int j=a;j>=0;j=hits[j].previous) depths.push_back(hits[j].depth);
            if(depths.size()%2) return 1;
            std::sort(depths.begin(),depths.end());
            for(size_t j=0;j<depths.size();j+=2) out[i]+=depths[j+1]-depths[j];
        }
        return 0;
    } catch(...) {return -1;}
}
"""


@lru_cache(maxsize=1)
def _native():
    import atexit
    import ctypes
    import os
    import shutil
    import subprocess
    import tempfile
    from pathlib import Path

    try:
        env = os.environ.copy()
        if os.name == "nt":
            from setuptools._distutils.compilers.C import msvc
            from setuptools._distutils.errors import DistutilsPlatformError

            try:
                build_env = msvc._get_vc_env("x86_amd64")
            except DistutilsPlatformError:
                return None
            env.update({k.upper(): v for k, v in build_env.items()})
            compiler = shutil.which("cl.exe", path=env["PATH"])
            name = "raster.dll"
            args = [
                "/nologo",
                "/O2",
                "/EHsc",
                "/LD",
                "raster.cpp",
                "/link",
                "/OUT:" + name,
            ]
        else:
            compiler = shutil.which("c++")
            name = "raster.so"
            args = ["-std=c++11", "-O3", "-shared", "-fPIC", "raster.cpp", "-o", name]
        if not compiler:
            return None
        folder = tempfile.TemporaryDirectory(prefix="rca_raster_")
        root = Path(folder.name)
        try:
            (root / "raster.cpp").write_text(_CPP, encoding="ascii")
            subprocess.run(
                [compiler, *args],
                env=env,
                cwd=root,
                capture_output=True,
                check=True,
                timeout=45,
            )
            lib = ctypes.CDLL(str(root / name))
            fn = lib.raster

            def array(dtype):
                return np.ctypeslib.ndpointer(dtype, ndim=2, flags="C_CONTIGUOUS")

            fn.argtypes = [
                array(np.float64),
                array(np.int32),
                ctypes.c_int,
                ctypes.c_int,
                array(np.float64),
            ]
            fn.restype = ctypes.c_int
        except Exception:
            folder.cleanup()
            raise
        if os.name == "nt":
            # Windows locks a loaded DLL until the last handle closes.
            from _ctypes import FreeLibrary

            def release():
                FreeLibrary(lib._handle)
                folder.cleanup()

            atexit.register(release)
        else:
            folder.cleanup()
        return fn
    except (OSError, ImportError, AttributeError, subprocess.SubprocessError):
        return None
