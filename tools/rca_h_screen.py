"""Read-only H screening. Header statistics by default, optionally cropped XA thumbnails.

Run from heart-registry with --host HOST --user USER [--previews].
Patient linkage keys, UID values, absolute times and source paths remain remote.
--qc reads sparse CT slices and three XA runs only on the server. Only aggregate
quality checks leave the server. No identity, volume or per-frame traces are exported.
"""

import argparse
import getpass
import inspect
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # These functions are supplied by the G remote source bundle.
    from tools.rca_cycle_headers import (
        _cycle_key,
        _ct_rows,
        _declared,
        _ecg,
        _num,
        _volume,
        scan,
    )
    from tools.rca_g_source import privacy, pixels, send, write_bytes
    from experiments.heart_mesh_dynamic.probes.shade_rca_frames import thumbnail
    from experiments.heart_mesh_dynamic.probes.shade_rca_screen import (
        TAGS,
        best_three,
        case_key,
        view_header,
    )


def _h_screen(root, allowed, previews, qc):
    """This function alone is appended to the existing read-only program."""
    import base64
    from collections import Counter, defaultdict
    from concurrent.futures import ThreadPoolExecutor
    from io import BytesIO
    from pathlib import Path

    import numpy as np
    from PIL import Image
    from scipy.ndimage import gaussian_filter

    phases = (70, 78, 86)
    tags = sorted(
        (
            set(TAGS)
            | {
                "BurnedInAnnotation",
                "RecognizableVisualFeatures",
                "SamplesPerPixel",
                "PhotometricInterpretation",
            }
        )
        - {"WaveformSequence"}
    )

    def inspect_folder(folder):
        counts = Counter()
        ct, xa = defaultdict(list), defaultdict(list)
        keys = set()

        def header(h):
            if qc and h.get("Modality") in {"CT", "XA"}:
                keys.add(_cycle_key(h))
            if h.get("Modality") == "XA":
                xa[h.get("StudyInstanceUID")].append(h)
            elif h.get("Modality") == "CT":
                ct[h.get("StudyInstanceUID"), h.get("SeriesInstanceUID")].append(h)

        # Includes extension-less and non-standard DICOM files handled by the
        # original cycle audit, and never decodes pixels during selection.
        catalog = scan(folder, inspect_header=header, extra_tags=tags)
        if catalog["errors"]:
            counts["header_errors"] += catalog["errors"]
        groups = defaultdict(list)
        for (study, series), batch in ct.items():
            try:
                rows = [r for h in batch for r in _ct_rows(h)]
            except (AttributeError, KeyError, ValueError, TypeError, OverflowError):
                continue
            seen = {r[3] for r in rows if r[2] == "nominal"}
            if not seen.intersection(phases):
                continue
            counts["target_phase_series"] += 1
            who = {_cycle_key(h) for h in batch}
            refs = {h.get("FrameOfReferenceUID") for h in batch}
            sop = {h.get("SOPInstanceUID") for h in batch}
            if not (
                study
                and series
                and len(who) == 1
                and None not in who
                and len(refs) == 1
                and all(refs)
                and len(sop) == len(batch)
                and all(sop)
            ):
                counts["incomplete_or_ambiguous_link"] += 1
                continue
            grid = _volume(rows)
            if grid is None or grid[2] != "nominal" or not seen.issubset(phases):
                counts["invalid_grid_or_phase_set"] += 1
                continue
            # Match _cycle_scan_headers' same-grid pooling including kernel,
            # orientation and every slice position, even for separate series.
            key = (study, next(iter(who)), next(iter(refs)), grid[0], grid[1])
            groups[key].append((seen, batch))

        found = []
        for (_, owner, _, geo, positions), stacks in groups.items():
            layout = sorted(sorted(map(int, seen)) for seen, _ in stacks)
            if set().union(*(set(p) for p in layout)) != set(phases):
                counts["incomplete_phase_grid"] += 1
                continue
            if sum(map(len, layout)) != len(phases):
                counts["duplicate_phase_reconstruction"] += 1
                continue
            orient = np.array(geo[2]).reshape(2, 3)
            z = np.array(list(positions)) @ np.cross(*orient)
            coverage = float(np.ptp(z))
            step = coverage / (len(z) - 1)
            if len(z) < 64 or coverage < 70 or max(step, geo[4]) > 1.5:
                counts["insufficient_coverage_or_thickness"] += 1
                continue
            eligible = [
                v
                for uid, v in xa.items()
                if uid and {_cycle_key(h) for h in v} == {owner}
            ]
            if len(eligible) != 1:
                counts["no_matching_xa" if not eligible else "multiple_xa_studies"] += 1
                continue
            hh = [h for _, batch in stacks for h in batch]
            info = dict(
                phases=list(phases),
                series_phases=layout,
                split_series=len(layout) > 1,
                levels_per_phase=len(z),
                size=[geo[0], geo[1]],
                spacing_mm=list(geo[3]),
                thickness_mm=geo[4],
                step_mm=round(step, 5),
                coverage_mm=round(coverage, 2),
                axial=bool(np.allclose(orient.ravel(), [1, 0, 0, 0, 1, 0], atol=1e-4)),
                single_frame=all(int(h.get("NumberOfFrames", 1)) == 1 for h in hh),
                contrast_hint=any(
                    _declared(h.get("ContrastBolusAgent"))
                    or _declared(h.get("ContrastBolusIngredient"))
                    or (_num(h.get("ContrastBolusVolume")) or 0) > 0
                    for h in hh
                ),
                privacy_ok=all(privacy(h) for h in hh),
            )
            found.append((info, eligible[0], hh, owner))
        return counts, found, keys

    def check(folder):
        try:
            return inspect_folder(folder)
        except Exception:
            return Counter(folder_errors=1), [], set()

    def check_ct(hh):
        # Wide homogeneous bright patches are a screening clue only. No anatomy
        # labels, voxels or positions are kept. Fixed sampling, independent of XA.
        from scipy.ndimage import uniform_filter

        by_phase = defaultdict(list)
        for h in hh:
            rows = _ct_rows(h)
            if len(rows) != 1:
                return []
            by_phase[rows[0][3]].append((rows[0][1], h))
        result = []
        for phase in phases:
            batch = sorted(by_phase[phase], key=lambda x: x[0][-1])
            means = []
            for i in np.rint(np.linspace(0.2, 0.8, 15) * (len(batch) - 1)).astype(int):
                h = batch[i][1]
                ds = pixels(Path(h.filename), h)
                if (
                    ds.PhotometricInterpretation != "MONOCHROME2"
                    or float(ds.RescaleSlope) <= 0
                    or str(ds.get("RescaleType", "HU")).upper() != "HU"
                ):
                    return []
                a = ds.pixel_array.astype(float) * float(ds.RescaleSlope) + float(
                    ds.RescaleIntercept
                )
                y, x = np.array(a.shape) // 5
                crop = a[y:-y, x:-x]
                w = round(5 / float(ds.PixelSpacing[0]))
                mu = uniform_filter(crop, size=2 * w + 1)
                var = uniform_filter(crop**2, size=2 * w + 1) - mu**2
                valid = np.where(var < 70**2, mu, -1024)[w:-w, w:-w]
                means.append(float(valid.max()))
            result.append(
                dict(
                    phase=phase,
                    sampled=len(means),
                    above200=sum(t > 200 for t in means),
                    median_peak_hu=round(float(np.median(means))),
                )
            )
        return result

    def window(h):
        # Relative contrast proxy for preview triage only. Never passed to fitting.
        ds = pixels(Path(h.filename), h)
        scores = []
        for frame in ds.pixel_array:
            a = frame.astype(np.float32)
            if ds.PhotometricInterpretation == "MONOCHROME1":
                a = -a
            y, x = np.ceil(np.array(a.shape) * 0.12).astype(int)
            a = a[y:-y, x:-x]
            a = a[::2, ::2]
            diff = gaussian_filter(a, 3.8) - gaussian_filter(a, 0.85)
            scores.append(float(np.mean(np.maximum(diff - np.percentile(diff, 97), 0))))
        v = np.array(scores)
        low = float(np.percentile(v, 10))
        high = float(np.percentile(v, 90))
        keep = v > low + 0.5 * (high - low)
        spans = np.flatnonzero(np.diff(np.r_[False, keep, False])).reshape(-1, 2)
        if not len(spans):
            return {}
        left, right = max(spans, key=lambda pair: pair[1] - pair[0])
        return dict(
            start=int(left + 1),
            end=int(right),
            length=int(right - left),
            spread=round(high / max(low, 1e-6), 2),
        )

    def representative(h):
        # No intensity information is exported except the single chosen crop.
        d = pixels(Path(h.filename), h)
        a = d.pixel_array
        n = int(h.NumberOfFrames)
        if a.shape != (n, int(h.Rows), int(h.Columns)):
            raise ValueError("geometry")
        best = None
        for i in np.unique(np.rint(np.linspace(0.2, 0.82, 9) * (n - 1)).astype(int)):
            try:
                png, _ = thumbnail(a[i], str(d.PhotometricInterpretation))
                with Image.open(BytesIO(base64.b64decode(png))) as im:
                    if im.mode != "L" or max(im.size) > 240:
                        raise ValueError("thumbnail")
                    img = np.array(im, dtype=np.uint8)
                # Local dark ridges plus a weak preference for the middle bolus.
                x = img.astype(np.float32)
                ridge = gaussian_filter(x, 4.0) - gaussian_filter(x, 0.85)
                score = float(np.mean(np.clip(ridge - 12, 0, 48))) * (
                    1 - 0.22 * abs(i / (n - 1) - 0.55)
                )
                if best is None or score > best[0]:
                    best = (score, int(i) + 1, img)
            except ValueError:
                continue
        if best is None or best[0] <= 0:
            raise ValueError("blank")
        return best[1:]

    folders = [p for p in Path(root).iterdir() if not p.is_symlink() and p.is_dir()]
    report = dict(
        status="not_found", phases=list(phases), requested_previews=bool(previews)
    )
    if not allowed.issubset({case_key(p) for p in folders}):
        send(dict(report, status="inventory_mismatch"))
        return
    previous = [p for p in folders if case_key(p) in allowed]
    folders = [p for p in folders if case_key(p) not in allowed]
    counts, candidates, owners = Counter(), [], []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for stat, matches, identities in pool.map(check, folders):
            counts.update(stat)
            candidates.extend(matches)
            owners.append(identities)
    report.update(folders=len(folders), checks=dict(counts), matches=len(candidates))
    if counts["folder_errors"] or counts["header_errors"]:
        send(dict(report, status="incomplete_scan"))
        return
    if len(candidates) != 1:
        send(dict(report, status="ambiguous" if candidates else "not_found"))
        return
    ct_info, runs, hh, owner = candidates[0]
    if qc:

        def duplicate(folder):
            found = set()

            def collect(h):
                if h.get("Modality") in {"CT", "XA"}:
                    found.add(_cycle_key(h))

            try:
                info = scan(folder, inspect_header=collect)
                return int(owner in found), info["errors"], int(None in found)
            except Exception:
                return 0, 1, 0

        with ThreadPoolExecutor(max_workers=3) as pool:
            stats = list(pool.map(duplicate, previous))
        report["link_qc"] = dict(
            folders=len(owners) + len(previous),
            same_key_folders=sum(owner in s for s in owners) + sum(s[0] for s in stats),
            read_errors=sum(s[1] for s in stats),
            incomplete_keys=sum(None in s for s in owners) + sum(s[2] for s in stats),
        )
        if ct_info["privacy_ok"] and ct_info["axial"]:
            try:
                ct_info["bright_patch_qc"] = check_ct(hh)
            except Exception:
                ct_info["bright_patch_qc"] = []
    rejected = Counter()
    eligible = []
    numbers = Counter(int(h.get("SeriesNumber") or 0) for h in runs)
    for h in runs:
        try:
            shot = view_header(h, {}, 8)
            n = shot["series"]
            if not n or numbers[n] != 1:
                rejected["invalid_or_duplicate_series"] += 1
            elif shot["flags"]:
                rejected.update(shot["flags"])
            elif not privacy(h):
                rejected["privacy"] += 1
            elif (
                min(h.Rows, h.Columns) < 384
                or max(h.Rows, h.Columns) > 2048
                or shot["frames"] > 300
                or h.get("SamplesPerPixel") != 1
                or h.get("PhotometricInterpretation")
                not in ("MONOCHROME1", "MONOCHROME2")
            ):
                rejected["unsupported_geometry"] += 1
            else:
                eligible.append((shot, h))
        except Exception:
            rejected["invalid_header"] += 1
    eligible.sort(key=lambda p: p[0]["series"])
    triple = best_three([s for s, _ in eligible], 15)
    best = (
        {}
        if not triple
        else {k: triple[k] for k in ("series", "min_angle_deg", "pair_angles_deg")}
    )
    # Always retain the geometrically strongest triplet if the preview cap applies.
    priority = best.get("series", [])
    ranked = sorted(
        eligible,
        key=lambda p: (
            p[0]["series"] not in priority,
            p[0]["header_hint"] != "RCA",
            -p[0]["frames"],
            p[0]["series"],
        ),
    )
    selected = {s["series"] for s, _ in ranked[:10]} if previews else set()
    shots, blocks = [], []
    for shot, h in eligible:
        hints = set()
        _ecg(h, hints)
        item = dict(
            series=shot["series"],
            frames=shot["frames"],
            size=[int(h.Rows), int(h.Columns)],
            angles_deg=shot["angles_deg"],
            sid_mm=float(h.DistanceSourceToDetector),
            sod_mm=float(h.DistanceSourceToPatient),
            spacing_mm=list(map(float, h.ImagerPixelSpacing)),
            frame_ms=_num(h.get("FrameTime")),
            cine_rate=_num(h.get("CineRate")),
            timing_tags=shot["timing_tags"],
            ecg=sorted(hints),
            header_hint=shot["header_hint"],
        )
        if qc and item["series"] in (1, 2, 3):
            try:
                item["contrast_window"] = window(h)
            except Exception:
                item["contrast_window"] = {}
        if item["series"] in selected:
            try:
                frame, img = representative(h)
                item.update(preview_frame=frame, preview_hw=list(img.shape))
                blocks.append(img.tobytes())
            except Exception:
                item["preview_failed"] = True
        shots.append(item)
    report.update(
        status="matched" if shots else "no_usable_xa",
        ct=ct_info,
        xa=shots,
        best_three=best,
        rejections=dict(rejected),
        preview_count=len(blocks),
    )
    send(report)
    if blocks:
        write_bytes(blocks)


def program(args):
    """Reuse header, anonymous partition, mount resolution and transport functions."""
    import rca_g_anatomy as anatomy
    import run_rca_g as client

    bundle = anatomy.resolve_mount(client.program(args))
    boundary = b"    ct, cine, pitch, hints = locate(root, allowed, replay)"
    entry = b"\ntry:\n    run_cli("
    if bundle.count(boundary) != 1 or bundle.count(entry) != 1:
        raise ValueError("G remote source has changed")
    source = (
        bundle[: bundle.index(boundary)]
        + f"    return _h_screen(root, allowed, extended, {getattr(args, 'qc', False)!r})\n\n".encode()
        + inspect.getsource(_h_screen).encode("utf8")
        + bundle[bundle.index(entry) :]
    )
    compile(source, "<h-screen>", "exec")
    return source


def receive(stream):
    import run_rca_g as client
    from PIL import Image

    line = stream.readline(128000)
    report = json.loads(line)
    if not isinstance(report, dict) or "error" in report or "status" not in report:
        raise ValueError("Screen aborted")
    selected = [s for s in report.get("xa", []) if "preview_frame" in s]
    if len(selected) != report.get("preview_count", 0) or len(selected) > 10:
        raise ValueError("Unexpected number of previews")
    images = {}
    if selected:
        total = 0
        for s in selected:
            h, w = s["preview_hw"]
            if not (
                0 < h <= 240 and 0 < w <= 240 and 1 <= s["preview_frame"] <= s["frames"]
            ):
                raise ValueError("Invalid preview")
            total += h * w
        buf = client.receive(stream, total, "u1", (total,))
        start = 0
        for s in selected:
            h, w = s["preview_hw"]
            name = f"H_S{int(s['series'])}_F{int(s['preview_frame'])}.png"
            images[name] = Image.fromarray(buf[start : start + h * w].reshape(h, w))
            s["preview"] = name
            start += h * w
    return report, images


def main():
    import paramiko

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True)
    parser.add_argument("--user", required=True)
    parser.add_argument("--previews", action="store_true")
    parser.add_argument(
        "--qc",
        action="store_true",
        help="In-place aggregate QC for the shortlisted trio",
    )
    args = parser.parse_args()
    args.artifacts = Path(__file__).resolve().parents[2] / "artifacts"
    args.remote_root = "/__matching_g_study__"
    args.extended = args.previews
    if not sys.stdin.isatty():
        raise SystemExit("Use a terminal for the non-echoing SSH password prompt.")
    code = program(args)
    with paramiko.SSHClient() as ssh:
        ssh.load_system_host_keys(str(Path.home() / ".ssh/known_hosts"))
        ssh.set_missing_host_key_policy(paramiko.RejectPolicy())
        ssh.connect(
            args.host,
            username=args.user,
            password=getpass.getpass("SSH password: "),
            allow_agent=False,
            look_for_keys=False,
            timeout=12,
            auth_timeout=15,
        )
        ssh.get_transport().set_keepalive(30)
        inp, stream, _ = ssh.exec_command(
            "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B -u -c 'import sys;exec(sys.stdin.buffer.read("
            + str(len(code))
            + "))'",
            timeout=1200,
        )
        inp.write(code)
        inp.flush()
        report, images = receive(stream)
        if stream.channel.recv_exit_status() != 0:
            raise ValueError("Remote process failed")
    out = args.artifacts / "rca_h_screen_01"
    out.mkdir(exist_ok=True)
    for name, image in images.items():
        image.save(out / name, format="PNG")
    filename = (
        "qc.json"
        if args.qc and not args.previews
        else "summary.json"
        if args.previews
        else "headers.json"
    )
    (out / filename).write_text(
        json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2),
        encoding="utf8",
    )
    print(
        report["status"],
        "matches",
        report.get("matches", 0),
        "XA",
        len(report.get("xa", [])),
        "previews",
        len(images),
        "checks",
        report.get("checks", {}),
        flush=True,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit(
            "H screening failed ("
            + type(exc).__name__
            + "). Check host trust, access and source inventory."
        ) from None
