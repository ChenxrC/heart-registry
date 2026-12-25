"""Offline seven-label CT segmentation of an already cropped heart region.

Use infer(ct_zyx, pitch_zyx) in the TotalSegmentator environment. From another
Python with NumPy use infer_subprocess(ct_zyx, pitch_zyx). The worker exchanges
only binary arrays and spacing over anonymous pipes. No image files are used.
This invokes model 301 directly on the supplied crop. It does not apply the
whole-volume TotalSegmentator crop or the coarse anatomical exclusion mask.
"""

from contextlib import redirect_stdout
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np


LABELS = (
    "background",
    "heart_myocardium",
    "heart_atrium_left",
    "heart_ventricle_left",
    "heart_atrium_right",
    "heart_ventricle_right",
    "aorta",
    "pulmonary_artery",
)
_HEADER = struct.Struct("<3I3d")  # ZYX dimensions, then ZYX spacing in mm


def _inputs(ct_zyx, pitch_zyx):
    ct = np.asarray(ct_zyx)
    spacing = np.asarray(pitch_zyx, dtype=float)
    if ct.ndim != 3 or min(ct.shape) < 2 or ct.dtype.kind not in "iuf":
        raise ValueError("Expected a numeric ZYX heart crop in HU")
    if spacing.shape != (3,) or not np.all(np.isfinite(spacing) & (spacing > 0)):
        raise ValueError("Expected three positive finite ZYX spacings in mm")
    ct = np.asarray(ct, dtype="<f4")
    if not np.isfinite(ct).all():
        raise ValueError("Non-finite HU input")
    return ct, spacing.tolist()


def _predictor():
    from totalsegmentator.config import (
        get_config_key,
        get_weights_dir,
        has_valid_license_offline,
    )

    if get_config_key("send_usage_stats") is not False:
        raise RuntimeError("Disable TotalSegmentator usage statistics before inference")
    if has_valid_license_offline()[0] != "yes":
        raise RuntimeError("An active local heartchambers_highres license is required")
    folder = (
        get_weights_dir()
        / "Dataset301_heart_highres_1559subj"
        / "nnUNetTrainer__nnUNetPlans__3d_fullres"
    )
    if not (folder / "fold_0" / "checkpoint_final.pth").is_file():
        raise FileNotFoundError("Local Dataset301 fold 0 is missing")
    dataset = json.loads((folder / "dataset.json").read_bytes())
    plans = json.loads((folder / "plans.json").read_bytes())
    if dataset["labels"] != {label: i for i, label in enumerate(LABELS)}:
        raise ValueError("Unexpected Dataset301 label mapping")
    if plans["image_reader_writer"] != "NibabelIOWithReorient":
        raise ValueError("Model orientation convention changed")

    os.environ["nnUNet_compile"] = "false"
    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the local heart model")
    predictor = nnUNetPredictor(
        device=torch.device("cuda", 0),
        tile_step_size=0.5,
        use_gaussian=True,
        use_mirroring=False,
        perform_everything_on_device=True,
        allow_tqdm=False,
    )
    predictor.initialize_from_trained_model_folder(str(folder), use_folds=(0,))
    return predictor


def infer(ct_zyx, pitch_zyx):
    """Return uint8 labels 0–7 on the input grid, axes +Z superior, +Y posterior, +X left."""
    ct, spacing = _inputs(ct_zyx, pitch_zyx)
    # NibabelIOWithReorient uses RAS arranged as channel, Z, Y, X. Flip Y
    # and X both ways. The axes and their spacing remain in ZYX order.
    image = np.ascontiguousarray(ct[None, :, ::-1, ::-1])
    mask = _predictor().predict_single_npy_array(
        image,
        {"spacing": spacing},
        output_file_truncated=None,
        save_or_return_probabilities=False,
    )
    mask = np.asarray(mask)
    if mask.shape != ct.shape or mask.dtype.kind not in "iu":
        raise ValueError("Unexpected segmentation grid or data type")
    if mask.min() < 0 or mask.max() >= len(LABELS):
        raise ValueError("Unexpected segmentation label")
    return np.ascontiguousarray(mask[:, ::-1, ::-1], dtype=np.uint8)


def infer_subprocess(ct_zyx, pitch_zyx, python_exe=None):
    """Run the CUDA worker in .venv-totalseg and return the same array as infer()."""
    ct, spacing = _inputs(ct_zyx, pitch_zyx)
    script = Path(__file__).resolve()
    if python_exe is None:
        venv = script.parents[2] / ".venv-totalseg"
        python_exe = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    env = os.environ.copy()
    for key in ("PYTHONPATH", "PYTHONHOME"):
        env.pop(key, None)
    # No input on the command line. Leave stderr separate for model diagnostics.
    payload = bytearray(_HEADER.size + ct.nbytes)
    _HEADER.pack_into(payload, 0, *ct.shape, *spacing)
    np.ndarray(ct.shape, "<f4", buffer=payload, offset=_HEADER.size)[:] = ct
    output = subprocess.run(
        [str(python_exe), "-B", "-X", "utf8", str(script), "--worker"],
        input=payload,
        stdout=subprocess.PIPE,
        env=env,
        check=True,
    ).stdout
    if len(output) != ct.size:
        raise RuntimeError("Incomplete or contaminated binary segmentation response")
    return np.frombuffer(output, np.uint8).reshape(ct.shape).copy()


def _offline(event, args):
    if event in {"socket.connect", "socket.sendto", "socket.getaddrinfo"}:
        raise PermissionError("Network access is disabled in the organ worker")


def _worker():
    sys.addaudithook(_offline)
    stream = sys.stdin.buffer
    with redirect_stdout(sys.stderr):
        header = _HEADER.unpack(stream.read(_HEADER.size))
        shape, pitch = header[:3], header[3:]
        data = stream.read()
        if len(data) != math.prod(shape) * 4:
            raise ValueError("Incomplete CT input")
        ct = np.frombuffer(data, dtype="<f4").reshape(shape)
        mask = infer(ct, pitch)
    sys.stdout.buffer.write(mask.data)


if __name__ == "__main__":
    if sys.argv[1:] != ["--worker"]:
        raise SystemExit("Import infer or infer_subprocess from Python")
    _worker()
