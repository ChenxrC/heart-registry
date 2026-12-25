"""Read-only selection of CT, XA and frozen review inputs for the fixed camera study."""

import json
import os
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np

from ctdr_pipeline.heart_mesh_motion.contracts import CameraData
from ctdr_pipeline.heart_mesh_motion.geometry import load_camera
from ctdr_pipeline.heart_mesh_motion.inputs import (
    assert_unchanged,
    read_bytes_snapshot,
    sha256,
)
from ctdr_pipeline.heart_mesh_motion.surface_motion import background_offset

from . import _rca_inputs as local
from .s2_axes import axis_camera
from .s2_reanchor import _mask_mesh, load_authorized_image

VIEWS = (1, 2, 7)
REF = {1: 22, 2: 18, 7: 0}


class Inputs:
    def __init__(self):
        local.require_profile()
        self.sources = {}
        self.xa = local.path("xa")
        self.audit = self.load(local.path("preflight"))
        if self.audit["case_id"] != local.CASE:
            raise ValueError("preflight case")
        self.ax = self.report("s2_axes")
        self.pins = {Path(k): v for k, v in self.ax["input_sha256"].items()}
        s2 = next(
            k for k in self.pins if k.name == "report.json" and k.parent.name.startswith("s2_reanchor_")
        )
        rec2 = self.load(s2, self.pins[s2])["hypotheses"]["T9"]
        s7 = local.stage("conditional_static_s7")
        frozen = self.load(s7 / "checkpoint.json", local.pin("selected_trial"))
        hypotheses = self.load(s7 / "report.json", frozen["output_sha256"][str(s7 / "report.json")])[
            "hypotheses"
        ]
        rec7 = next(h for h in hypotheses if h["id"] == local.hint("s7_hypothesis"))["records"]
        self.records = {2: rec2, 7: rec7}
        for records in self.records.values():
            if [(r["role"], r["structure_id"]) for r in records] != [
                ("holdout", "T8"),
                ("fit", "T9"),
                ("holdout", "T10"),
            ]:
                raise ValueError("Conditional bone groups differ")
        self.meshes = {}
        for name in ("T8", "T9", "T10"):
            path = local.path("depth") / f"vertebrae_masks/vertebrae_{name}.nii.gz"
            self.meshes[name] = _mask_mesh(load_authorized_image(path, self.pins[path], self.sources))
        self.pivot = np.mean(self.meshes["T9"][0], axis=0)
        selected = local.stage("selected_heart_edges_s7")
        sel = self.load(selected / "checkpoint.json", local.pin("selected_checkpoint"))["output_sha256"]
        self.template = self.archive(
            selected / "mesh_reference.npz", sel[str(selected / "mesh_reference.npz")]
        )
        name = selected / "selected_camera_unaccepted.json"
        self.raw, self.offset, self.votes, self.nominal, self.base, self.bg = {}, {}, {}, {}, {}, {}
        self.meta = {}
        for n in VIEWS:

            def asset(file):
                path = self.xa / f"series_{n:02}" / file
                if n == 7:
                    return self.read(path, frozen["input_sha256"][str(path)])
                return self.read(
                    path, self.audit["assets"][f"all_series/series_{n:02}/" + file]["sha256"]
                )

            if n != 7 and self.audit["source_links"][f"series_{n:02}"]["status"] != "verified":
                raise ValueError("Unverified source")
            m = json.loads(asset("series_manifest.json"))["source_record"]
            self.meta[n] = m
            if m["series_number"] != n or (m["rows"], m["columns"]) != (512, 512):
                raise ValueError("XY dimensions")
            self.raw[n] = np.frombuffer(asset("cine_u8.raw"), np.uint8).reshape(
                m["frame_count"], 512, 512
            )
            file = f"series_{n:02}_calibration.json"
            cal = json.loads(asset(file))["calibration"]
            path = self.xa / f"series_{n:02}" / file
            cam = load_camera(path, image_hw=(512, 512), expected_sha256=self.sources[path])
            self.nominal[n] = axis_camera(cam, cal, 1, -1) if n != 7 else cam
            if n == 7:
                seed = CameraData(**self.load(name, sel[str(name)]))
            elif n == 2:
                seed = CameraData(**self.ax["trials"]["both_flip"]["camera"])
            else:
                # Device sign hypothesis from bone study, centre at CT heart. No XA vessels used.
                from dataclasses import replace

                c = self.nominal[n]
                shift = (
                    self.template["vertices_lps_mm"].mean(0)
                    - c.source_lps_mm
                    - m["source_to_patient_mm"] * c.n_lps
                )
                seed = replace(
                    c,
                    source_lps_mm=c.source_lps_mm + shift,
                    detector_center_lps_mm=c.detector_center_lps_mm + shift,
                )
            self.base[n] = seed
            patches = local.hint("patches_s1") if n == 1 else local.hint("patches")[str(n)]
            self.offset[n] = {}
            self.votes[n] = {}
            ref = self.raw[n][REF[n]]
            for j, frame in enumerate(self.raw[n]):
                try:
                    delta, votes = background_offset(frame, ref, patches)
                except ValueError:
                    continue
                self.offset[n][j] = delta
                self.votes[n][j] = votes
            if n == 2:
                # The R2 seed was defined on S2 frame 21, not the native 18 reference.
                from dataclasses import replace

                self.base[n] = replace(seed, principal_xy_px=seed.principal_xy_px - self.offset[n][21])
            ids = range(5) if n != 7 else range(7)

            def stabilize(i):
                x, y = self.offset[n][i]
                return cv2.warpAffine(
                    self.raw[n][i],
                    np.float32([[1, 0, -x], [0, 1, -y]]),
                    (512, 512),
                    borderMode=cv2.BORDER_REFLECT,
                )

            self.bg[n] = np.median([stabilize(i) for i in ids], axis=0).astype("f4")
        if len({m["study_instance_uid"] for m in self.meta.values()}) != 1:
            raise ValueError("Series mix")
        assert_unchanged(self.sources)

    def read(self, path, expected=None):
        path = Path(path)
        data, checksum = read_bytes_snapshot(path, expected_sha256=expected or self.sources.get(path))
        self.sources[path] = checksum
        return data

    def load(self, path, expected=None):
        return json.loads(self.read(path, expected))

    def report(self, key):
        folder = local.stage(key)
        return self.load(folder / "report.json", self.load(folder / "checkpoint.json")["report.json"])

    def archive(self, path, expected):
        with np.load(BytesIO(self.read(path, expected)), allow_pickle=False) as pack:
            return {k: pack[k] for k in pack.files}

    def ct(self):
        path = local.path("depth") / "ct_series4_native_geometry.nii.gz"
        image = load_authorized_image(path, self.pins[path], self.sources)
        return image

    def verify(self):
        assert_unchanged(self.sources)
        if sha256(Path(os.environ["HEART_RCA_PROFILE"])) != local.PROFILE_SHA:
            raise ValueError("Local profile has changed")
