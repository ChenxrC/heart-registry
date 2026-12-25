"""Read the reviewed G 57% CTA scene without the CT volume or absolute origin.

rca_organ_viewer.vessel_mesh stored circular rings of known *display* radius.
Their means recover the CPR-assisted retrace to display precision. The radius
is a scale reference, not a measurement of the arterial lumen. Like
rca_validation_ct.build, xyz_mm uses the reference trunk mean as origin.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Geometry:
    parts: list
    centers: np.ndarray  # Display coordinates, at their actual position in the heart
    xyz_mm: np.ndarray  # Centered LPS XYZ in mm, input to rca_e_projection.fit
    vertex_index: np.ndarray  # Sample index per mesh vertex, including cap centers
    scale_mm: float  # mm per normalized display unit

    def display_delta(self, dxyz_mm):
        """CTA LPS displacement to scene (left, superior, anterior), no reflection."""
        delta = np.asarray(dxyz_mm, dtype=float)
        if delta.shape[-1:] != (3,) or not np.isfinite(delta).all():
            raise ValueError("Expected finite CTA XYZ displacements")
        return delta[..., [0, 2, 1]] * [1, 1, -1] / self.scale_mm

    def physical_delta(self, dscene):
        """Inverse rotation and scale for a scene displacement, not an absolute point."""
        return (
            np.asarray(dscene, dtype=float)[..., [0, 2, 1]] * [1, -1, 1] * self.scale_mm
        )


def load_geometry(folder):
    """Read rca_route_01 (or its organs.html) and validate the paired g57_qc.json."""
    source = Path(folder)
    if source.is_dir():
        source = source / "organs.html"
    qc = json.loads(source.with_name("g57_qc.json").read_bytes())
    n, sides = 193, 18
    if not (
        qc["reference_phase"] == 57
        and qc["mode"] == "same_phase_retrace_cpr_assisted"
        and qc["samples"] == qc["grid_check_samples"] == n
        and qc["label_count"] == 7
        and qc["display_radius_mm"] == 1.25
    ):
        raise ValueError("Expected reviewed G 57% CTA retrace")
    scene = source.read_text(encoding="utf8")
    token = "const parts="
    if scene.count(token) != 1:
        raise ValueError("Expected one embedded organ model")
    parts, _ = json.JSONDecoder().raw_decode(scene, scene.index(token) + len(token))
    if [p["id"] for p in parts] != list(range(1, 9)) or parts[-1]["name"] != "右冠主干":
        raise ValueError("Unexpected CTA scene structure")
    vertices = np.asarray(parts[-1]["v"], float).reshape(-1, 3)
    faces = np.asarray(parts[-1]["f"]).reshape(-1, 3)
    total = n * sides
    if (
        vertices.shape != (total + 2, 3)
        or not np.isfinite(vertices).all()
        or faces.shape != (2 * total, 3)
        or faces.dtype.kind not in "iu"
        or faces.min() != 0
        or faces.max() != total + 1
    ):
        raise ValueError("Invalid RCA tube layout")
    vertex_index = np.r_[np.arange(total) // sides, 0, n - 1]
    if np.ptp(vertex_index[faces], axis=1).max() != 1:
        raise ValueError("Unexpected RCA vertex order")
    rings = vertices[:-2].reshape(n, sides, 3)
    centers = rings.mean(axis=1)
    radii = np.linalg.norm(rings - centers[:, None], axis=-1)
    radius_mm = qc["display_radius_mm"]
    rms = np.sqrt(np.mean(radii**2))
    if rms <= 0:
        raise ValueError("Zero RCA tube radius")
    scale_mm = float(radius_mm / rms)
    # Scene vertices were quantized to 1e-5 display units before storage.
    tol = 2 * scale_mm * 1e-5
    if (
        np.max(np.abs(radii * scale_mm - radius_mm)) > tol
        or np.max(np.abs(vertices[-2:] - centers[[0, -1]])) * scale_mm > tol
    ):
        raise ValueError("RCA ring or cap does not match the fixed-radius tube")
    xyz_mm = (centers - centers.mean(0))[:, [0, 2, 1]] * [1, -1, 1] * scale_mm
    length = np.linalg.norm(np.diff(xyz_mm, axis=0), axis=1).sum()
    if not np.isclose(length, qc["length_mm"], rtol=0, atol=0.01):
        raise ValueError("Tube centerline disagrees with G 57% retrace QC")
    return Geometry(parts, centers, xyz_mm, vertex_index, scale_mm)
