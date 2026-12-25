"""G reference phase only. Render surface labels and the traced RCA in one common frame."""

import html
import json
from pathlib import Path

import numpy as np
from scipy import ndimage
from vtkmodules.util.numpy_support import numpy_to_vtk, vtk_to_numpy
from vtkmodules.vtkCommonDataModel import vtkImageData
from vtkmodules.vtkFiltersCore import (
    vtkFlyingEdges3D,
    vtkQuadricDecimation,
    vtkPolyDataNormals,
)

PARTS = (
    ("heart_myocardium", "心肌", "#dc7975"),
    ("heart_atrium_left", "左心房", "#ffac73"),
    ("heart_ventricle_left", "左心室", "#ff615d"),
    ("heart_atrium_right", "右心房", "#75caf9"),
    ("heart_ventricle_right", "右心室", "#4c8deb"),
    ("aorta", "主动脉", "#ff4653"),
    ("pulmonary_artery", "肺动脉", "#33cfbc"),
    ("rca", "右冠主干", "#ffdc5c"),
)


def surface(mask, pitch):
    # Limit smoothing to the display mesh. The research mask stays unchanged.
    data = ndimage.gaussian_filter(mask.astype(np.float32), 0.65 / pitch)
    im = vtkImageData()
    im.SetDimensions(*mask.shape)
    im.SetSpacing(*pitch)
    im.GetPointData().SetScalars(numpy_to_vtk(data.ravel(order="F"), deep=True))
    contour = vtkFlyingEdges3D()
    contour.SetInputData(im)
    contour.SetValue(0, 0.5)
    contour.ComputeNormalsOff()
    contour.Update()
    n = contour.GetOutput().GetNumberOfCells()
    if n < 100:
        raise ValueError("Unexpectedly small organ surface")
    reduce = vtkQuadricDecimation()
    reduce.SetInputConnection(contour.GetOutputPort())
    reduce.SetTargetReduction(max(0, 1 - 16500 / n))
    reduce.VolumePreservationOn()
    normals = vtkPolyDataNormals()
    normals.SetInputConnection(reduce.GetOutputPort())
    normals.SplittingOff()
    normals.ConsistencyOn()
    normals.AutoOrientNormalsOn()
    normals.Update()
    output = normals.GetOutput()
    points = vtk_to_numpy(output.GetPoints().GetData()).copy()
    faces = vtk_to_numpy(output.GetPolys().GetConnectivityArray()).copy().reshape(-1, 3)
    if not len(faces) or faces.min() < 0 or faces.max() >= len(points):
        raise ValueError("Invalid surface indices")
    return points, faces


def vessel_mesh(line, radius=1.25, sides=18):
    """Fixed display radius, in mm. No inference of actual vessel diameter."""
    import rca_tube_probe as tube

    u, v = tube.bases(line)
    ang = np.arange(sides) * 2 * np.pi / sides
    offsets = (
        u[:, None] * np.cos(ang)[None, :, None]
        + v[:, None] * np.sin(ang)[None, :, None]
    )
    rings = line[:, None] + radius * offsets
    if not np.allclose(rings.mean(axis=1), line, atol=1e-6):
        raise ValueError("Display trace left its centreline")
    points = rings.reshape(-1, 3)
    n = len(points)
    j = np.arange(n - sides)
    k = np.where((j + 1) % sides == 0, j + 1 - sides, j + 1)
    t = np.arange(sides)
    after = (t + 1) % sides
    faces = np.vstack(
        [
            np.c_[j, k, j + sides],
            np.c_[k, k + sides, j + sides],
            np.c_[t * 0 + n, after, t],
            np.c_[t * 0 + n + 1, t + n - sides, after + n - sides],
        ]
    )
    return np.vstack([points, line[0], line[-1]]), faces


def parts_in_reference(mask_zyx, spacing_zyx, line_zyx, offset_zyx):
    """CT and labels share the native grid. Only the trace uses cropped indices."""
    mask = mask_zyx.transpose(2, 1, 0)
    pitch = spacing_zyx[::-1]
    xyz = (line_zyx + offset_zyx * spacing_zyx)[:, ::-1]
    if not (
        np.isfinite(xyz).all() and (xyz >= 0).all() and (xyz / pitch < mask.shape).all()
    ):
        raise ValueError("Trace outside the reference grid")
    bounds = ndimage.find_objects(mask)
    if len(bounds) != 7 or None in bounds:
        raise ValueError("Expected all seven labels")
    meshes = []
    for i, box in enumerate(bounds, 1):
        pts, faces = surface(np.pad(mask[box] == i, 4), pitch)
        pts += (np.array([s.start for s in box]) - 4) * pitch
        meshes.append((pts, faces))
    meshes.append(vessel_mesh(xyz))
    merged = np.vstack([p for p, _ in meshes])
    center = (merged.max(axis=0) + merged.min(axis=0)) / 2
    scale = np.ptp(merged, axis=0).max() / 2
    parts = []
    for i, (points, faces) in enumerate(meshes, 1):
        _, name, color = PARTS[i - 1]
        # LPS to display: patient's left, superior, anterior.
        vertices = ((points - center) / scale)[:, [0, 2, 1]] * [1, 1, -1]
        if not np.isfinite(vertices).all() or np.max(np.abs(vertices)) > 1.0001:
            raise ValueError("Invalid normalized display coordinates")
        parts.append(
            dict(
                id=i,
                name=name,
                color=color,
                v=vertices.round(5).ravel().tolist(),
                f=faces.ravel().tolist(),
            )
        )
    return parts


def save(folder, parts, note):
    template = (
        Path(__file__).with_name("rca_organ_scene.html").read_text(encoding="utf8")
    )
    if any(
        template.count(k) != 1
        for k in ("__PARTS__", "__THREE_PATH__", "__TRACE_NOTE__")
    ):
        raise ValueError("Unexpected scene template")
    if not (folder / "three-local.js").is_file() or [p["id"] for p in parts] != list(
        range(1, 9)
    ):
        raise ValueError("Missing libraries or incomplete case")
    scene = template.replace("__THREE_PATH__", "three-local.js").replace(
        "__TRACE_NOTE__", html.escape(note)
    )
    motion = folder.parent / "rca_g_cine_01"
    link = (
        '<a id="toMotion" target="_top" href="../rca_g_cine_01/cine.html">▶ 右冠动态配准</a>'
        if all((motion / name).is_file() for name in ("cine.html", "index.html"))
        else ""
    )
    scene = scene.replace("__MOTION_LINK__", link)
    scene = scene.replace(
        "__PARTS__",
        json.dumps(parts, ensure_ascii=False, separators=(",", ":"), allow_nan=False),
    )
    target = folder / "organs.html"
    temp = folder / "g57-view.pending"
    temp.write_text(scene, encoding="utf8")
    temp.replace(target)
