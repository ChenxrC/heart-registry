"""G coupled inverse model. Retain the exact historical scoring traces."""

import json
import numpy as np

import rca_g_4d_run as base
import rca_g_coupled_solid as solid
import rca_g_coupled_edge as edge

fit = base.fit
library = base.model.drr
CORE = base.CORE


def unit(row):
    return row / np.maximum(np.linalg.norm(row, axis=-1, keepdims=True), 1.0e-10)


def score80(prob):
    return np.asarray(prob, dtype=float).reshape(80, 3, 80, 3).mean(axis=(1, 3)).ravel()


class Signal:
    """Cosine against all DeepSA response in the crop, no inferred target centerline."""

    def __init__(self, grid, score):
        self.grid = grid
        self.target = unit(score80(score))

    def __call__(self, xyz):
        image, back = self.grid.forward(xyz)
        size = np.sqrt(image @ image + 1.0e-12)
        cosine = (image @ self.target) / size
        return 1.0 - cosine, back((image * (cosine / size) - self.target) / size)


def weak_weight(q):
    return 0.08 + 0.34 * min(q["coverage"], q["broad_fraction"])


def key(v, t):
    return (t - v * 7, t + (1 - v) * 7)


class Study(base.Experiment):
    def __init__(self, path, review):
        super().__init__(path, review)
        self.baseline = json.loads((self.out / "summary.json").read_bytes())
        self.out = path / "rca_g_coupled_01"
        self.out.mkdir(exist_ok=True)
        self.origin = path / "rca_g_cine_01"
        self.solid = solid.build(self)
        self.vol = np.concatenate(
            [self.solid.modes[str(i)] for i in range(1, 8)], axis=1
        )
        self.volume = self.geo.physical_delta(self.vol).reshape(15, -1)
        self.wide = base.old.extended_pairs(self.segs)
        self.penalty = 0.10
        self.edges = True
        self.quality = json.loads((self.origin / "segments/qc.json").read_bytes())
        with np.load(self.origin / "segments/segments.npz") as z:
            for v in (2, 3):
                for t in range(1, 1 + self.prev["n_images"][v - 2]):
                    self.scores[v, t] = z[f"s{v}_f{t}_score"]
                    if bool(self.quality[str(v)][str(t)]["ok"]) != (
                        (v, t) in self.segs
                    ):
                        raise ValueError("Trace audit out of sync")
        _, self.edge_qc = edge.refine(self, out=self.out)

    def qc(self, v, t):
        return self.quality[str(v + 2)][str(t)]

    def train(
        self, keys, weight=0.65, views=(0, 1), frozen=None, check=False, lock_lag=False
    ):
        allowed = {(2 + v, k[v]) for k in keys for v in views}
        accepted = allowed.intersection(self.segs)
        if self.edges:
            segs, extra = edge.refine(self, available=accepted)
        else:
            segs, extra = self.segs, []
        factors = {(r["view"], r["frame"]): r["weight"] for r in extra}
        marks = {k: self.marks[k] for k in keys if k in self.marks and len(views) == 2}
        if frozen is None:
            fn, cal = fit.calibrate(
                self.x, self.cams, base.old.frames_for(list(marks), self.segs), marks
            )
        else:
            fn, cal = frozen.fn, None
        items = {}
        for k in keys:
            for v in views:
                j = (2 + v, k[v])
                items[k, v] = (
                    segs[j]["obs"] if j in accepted else None,
                    self.scores[j],
                )
        grids = {}

        def evidence(k, v, fn, line, score):
            j = (2 + v, k[v])
            if line is None:
                if v not in grids:
                    grids[v] = library._Grid(library._matrix(fn, v, self.x), self.x, 80)
                return None, Signal(grids[v], score), weak_weight(self.qc(v, k[v]))
            geo = fit.local._image_loss(
                fn(self.x)[v], segs[j].get("fit_segments", [line])
            )
            return geo, library.build(self.x, fn, v, score, line), factors.get(j, 1.0)

        sol = base.model.solve(
            self.x,
            self.modes,
            fn,
            items,
            marks,
            weight,
            frozen,
            check=check,
            lock_lag=lock_lag,
            elastic=self.solid.h * self.penalty,
            evidence=evidence,
        )
        sol.stats.update(
            calibration=cal,
            train_pairs=keys,
            views=[v + 2 for v in views],
            strong=len(accepted),
            weak=len(allowed) - len(accepted),
            edge_training=extra,
        )
        return sol

    def full(self, v, anchor):
        keys = [key(v, t) for t in range(1, self.prev["n_images"][v] + 1)]
        return self.train(keys, views=(v,), frozen=anchor)

    def elastic_frames(self, a, frames, times):
        coeff = a.spline(times)[:, 5:]
        for j in range(0, len(times), 12):
            block = coeff[j : j + 12] @ self.volume
            norms = np.linalg.norm(block.reshape(len(block), -1, 3), axis=2)
            for i, v in enumerate(np.percentile(norms, 95, axis=1), j):
                frames[i].update(elastic=coeff[i], elasticP95=float(v))
        return coeff

    def physical(self, a, times):
        z = a.spline(times)
        co = z[:, 5:]
        near = self.solid.indices
        y, w, shift, res = map(np.stack, zip(*(a.at(t) for t in times)))
        elastic = (co @ self.volume).reshape(len(times), -1, 3)
        base_field = self.geo.physical_delta(
            np.concatenate([self.fields[f"organ{i}"] for i in range(1, 8)], axis=1)
        )
        primary = (w @ base_field.reshape(2, -1)).reshape(elastic.shape)
        field = primary + elastic
        gap0 = res
        gap = res - elastic[:, near]
        np.testing.assert_allclose(
            gap.reshape(len(z), -1), co @ self.solid.gap.T, atol=1.0e-7
        )

        # Differences relative to CTA-interpolated spacing, NOT lumen-to-wall distances.
        def gap95(r):
            return float(np.percentile(np.linalg.norm(r, axis=-1), 95))

        out = dict(
            before_slip=gap95(gap0),
            after_slip=gap95(gap),
            elastic_p95=gap95(elastic),
            primary_p95=gap95(primary),
            with_elastic_p95=gap95(field),
            shape_change_p95=gap95(field - field[:1]),
            max_shift_change=np.max(np.linalg.norm(shift - shift[0], axis=1)),
            residual_det=self.solid.jacobian_samples(co),
            **fit.audit(self.x, y),
        )
        # Compare deformed triangles with their CTA-only counterparts, at identical weights.
        lo = 1.0
        inversions = 0
        p95 = []
        start = 0
        for k, p in enumerate(self.solid.points):
            nxt = start + len(p)
            faces = np.asarray(self.geo.parts[k]["f"]).reshape(-1, 3)

            def normals(a):
                tri = a[faces]
                return np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])

            for i in range(len(z)):
                q = p + primary[i, start:nxt]
                n = normals(q)
                m = normals(q + elastic[i, start:nxt])
                keep = np.linalg.norm(n, axis=1) > 1.0e-7
                ratio = np.linalg.norm(m[keep], axis=1) / np.linalg.norm(
                    n[keep], axis=1
                )
                inversions += int(np.sum(np.einsum("ij,ij->i", m[keep], n[keep]) <= 0))
                lo = min(lo, float(ratio.min()))
                p95.append(np.percentile(np.abs(ratio - 1), 95))
            start = nxt
        out.update(
            area_min_ratio=lo, normal_reversals=inversions, area_worst_p95=max(p95)
        )
        return out
