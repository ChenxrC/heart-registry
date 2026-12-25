"""Reference CTA candidates and cross-phase support. This module sees no XA."""

import numpy as np
from scipy.ndimage import map_coordinates

if __package__:
    from . import rca_g_ct_tree as tree
else:
    import rca_g_ct_tree as tree


def direction(item):
    arm = item["line"]
    delta = tree._sample(arm, tree._arc(arm), 5.0) - arm[0]
    return delta / max(float(np.linalg.norm(delta)), 1.0e-8)


def trunk_screen(fn, trunk, pts, threshold=15.0):
    """Optimistic diagnostic. Both held roots are used, never fed back to a fit."""
    scale = np.arange(64)[:, None] / 64.0
    dense = (trunk[:-1, None] + np.diff(trunk, axis=0)[:, None] * scale).reshape(-1, 3)
    q = np.array(fn(np.vstack([dense, trunk[-1]])))
    out = []
    for target in pts:
        d = np.linalg.norm(q - target[:, None], axis=-1)
        j = np.argmin(d.max(axis=0))
        out.append(
            dict(
                minmax_px=round(float(d[:, j].max()), 4),
                pass_both=bool((d[:, j] <= threshold).all()),
                best_separate_px=d.min(axis=1).round(4).tolist(),
            )
        )
    return out


def links(first, second, arc):
    """Mutual nearest only. Shared trunk sample IDs come from CTA tracking."""
    scores = np.full((len(first), len(second)), np.inf)
    for i, a in enumerate(first):
        for j, b in enumerate(second):
            gap = abs(arc[a["root"]] - arc[b["root"]])
            if gap > 4.0:
                continue
            angle = np.degrees(
                np.arccos(np.clip(direction(a) @ direction(b), -1.0, 1.0))
            )
            if angle <= 40.0:
                scores[i, j] = (gap / 4.0) ** 2 + (angle / 40.0) ** 2

    def best(row, index):
        return (
            np.isclose(row[index], row.min()) and np.isclose(row, row[index]).sum() == 1
        )

    return {
        int(i): int(j)
        for i, j in zip(*np.where(np.isfinite(scores)), strict=True)
        if best(scores[i], j) and best(scores[:, j], i)
    }


def build(vol, pitch, lines, origin):
    series, phases = {}, {}
    for p in (57, 45, 69):
        series[p], phases[p] = tree.extract(vol[p], pitch, lines[p])
    core = sorted(series[57], key=lambda x: (x["root"], -x["votes"]))
    arc = tree._arc(lines[57])
    related = {p: links(core, series[p], arc) for p in (45, 69)}
    public, private = [], []
    for i, arm in enumerate(core):
        support = {p: series[p][r[i]] for p, r in related.items() if i in r}
        reliable = arm["votes"] >= 2 and any(a["votes"] >= 2 for a in support.values())
        item = dict(
            name=f"C{i + 1}",
            primary=reliable,
            votes=arm["votes"],
            other_votes={
                p: support[p]["votes"] if p in support else 0 for p in (45, 69)
            },
            length_mm=round(arm["length_mm"], 2),
            signal_fraction=round(
                float(
                    np.mean(
                        map_coordinates(
                            vol[57], (arm["line"] / pitch).T, order=1, output=float
                        )
                        >= 150
                    )
                ),
                4,
            ),
        )
        public.append(item)
        tracks = {57: arm, **support}
        private.append(
            dict(
                name=item["name"],
                primary=reliable,
                arm=arm,
                paths={p: (a["line"] - origin)[:, ::-1] for p, a in tracks.items()},
            )
        )
    return private, dict(
        phases=phases,
        candidates=public,
        primary=sum(q["primary"] for q in public),
        max_root_gap_mm=4.0,
        max_angle_deg=40.0,
        min_votes=2,
    )
