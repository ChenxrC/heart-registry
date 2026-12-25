"""Angle-only shortlist for static-background checks within one XA study."""
from itertools import permutations
from math import cos, degrees, dist, atan2, radians, sin


def _axis(angles):
    p, s = map(radians, angles)
    return sin(p), -cos(p)*cos(s), cos(p)*sin(s)


def _gap(u, v):
    # Directed central rays. A 180 degree change cannot be treated as a repeat.
    return round(degrees(2*atan2(dist(u, v), dist(u, tuple(-t for t in v)))), 8)


def bridge_plan(runs, start, end, *, exclude=(), min_frames=8, max_intermediate=2):
    """Minimize the largest angular jump, then detour, then number of stops.

    Pass a single study's screen rows and exclude the other assessment views.
    The default frame cutoff mirrors the cine reader. A lower cutoff is for
    separate static review only. Ties favor longer cines at identical angles.
    No vessel identity, bone visibility or pose accuracy is inferred.
    """
    if (type(min_frames) is not int or min_frames < 1 or start == end
            or type(max_intermediate) is not int or not 0 <= max_intermediate <= 2):
        raise ValueError("Invalid endpoints, frame budget or number of intermediate views")
    axes, frames, seen = {}, {}, set()
    for row in runs:
        k, n, a = row["series"], row["frames"], row["angles_deg"]
        if type(k) is not int or k in seen:
            raise ValueError("Expected unique integer series numbers in one study")
        seen.add(k)
        if (set(row.get("flags", ())) - {"short"} or type(n) is not int or n < min_frames
                or not isinstance(a, (list, tuple)) or len(a) != 2
                or not all(type(v) in (int, float) and -180 <= v <= 180 for v in a)):
            continue
        axes[k], frames[k] = _axis(a), n
    pool = sorted(set(axes) - {start, end} - set(exclude))
    if start not in axes or end not in axes:
        raise ValueError("Missing eligible endpoint")
    direct = _gap(axes[start], axes[end])
    best, route, gaps = (direct, direct, 0, (), ()), (start, end), [direct]
    for n in range(1, max_intermediate+1):
        for via in permutations(pool, n):
            path = (start, *via, end)
            steps = [_gap(axes[i], axes[j]) for i,j in zip(path,path[1:])]
            counts = tuple(-k for k in sorted(frames[i] for i in via))
            key = (max(steps), round(sum(steps),8), n, counts, via)
            if max(steps) < direct and key < best:
                best, route, gaps = key, path, steps
    return dict(series=list(route), frames=[frames[k] for k in route], gaps_deg=gaps,
                direct_deg=direct, largest_deg=best[0], improvement_deg=round(direct-best[0],8),
                detour_deg=max(0., round(sum(gaps)-direct,8)))
