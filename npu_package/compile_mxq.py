#!/usr/bin/env python3
"""Compile LipSign ONNX → MXQ with Qubee 0.12 (same recipe as Lab2 DL).

Run INSIDE the instructor Docker image after copying this package to
C:\\NPU_Projects (appears as /NPU_Projects).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from qubee import mxq_compile

# Lab2-style defaults; per-model I/O names match LipSign ONNX export.
MODELS = {
    "pose_to_rgb": {
        "onnx": "pose_to_rgb.onnx",
        "mxq": "pose_to_rgb.mxq",
        "calib": "calibration/pose_to_rgb",
        "feed": {"pose_ref": (1, 6, 256, 256)},
        "formats": {"pose_ref": "NCHW"},
        "calib_shape": (256, 256, 6),
        "expected_calib": 200,
    },
    "gloss_one_step": {
        "onnx": "gloss_one_step.onnx",
        "mxq": "gloss_one_step.mxq",
        "calib": "calibration/gloss_one_step",
        "feed": {"source": (1, 32), "ys": (1, 8)},
        "formats": {},
        "calib_shape": None,
        "expected_calib": 0,
    },
    "pose_encode": {
        "onnx": "pose_encode.onnx",
        "mxq": "pose_encode.mxq",
        "calib": "calibration/pose_encode",
        "feed": {"tokens": (1, 48)},
        "formats": {},
        "calib_shape": None,
        "expected_calib": 0,
    },
    "pose_one_step": {
        "onnx": "pose_one_step.onnx",
        "mxq": "pose_one_step.mxq",
        "calib": "calibration/pose_one_step",
        "feed": {"memory": (1, 48, 256), "history": (1, 16, 274)},
        "formats": {"memory": "NCHW", "history": "NCHW"},
        "calib_shape": None,
        "expected_calib": 0,
    },
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="pose_to_rgb", choices=list(MODELS) + ["all"])
    p.add_argument("--root", type=Path, default=Path("/NPU_Projects"))
    return p.parse_args()


def compile_one(root: Path, name: str) -> None:
    cfg = MODELS[name]
    model_path = (root / cfg["onnx"]).resolve()
    calibration_path = (root / cfg["calib"]).resolve()
    output_path = (root / cfg["mxq"]).resolve()

    if not model_path.is_file():
        raise FileNotFoundError(f"ONNX model not found: {model_path}")

    expected = int(cfg["expected_calib"])
    if expected > 0:
        if not calibration_path.is_dir():
            raise FileNotFoundError(f"Calibration directory not found: {calibration_path}")
        calibration_files = sorted(calibration_path.glob("*.npy"))
        if len(calibration_files) != expected:
            raise ValueError(
                f"{name}: expected {expected} calibration .npy files, found {len(calibration_files)}"
            )
        shape = cfg["calib_shape"]
        first = np.load(calibration_files[0], mmap_mode="r")
        if shape is not None and (tuple(first.shape) != tuple(shape) or first.dtype != np.float32):
            raise ValueError(
                f"{name}: calib must be shape {shape} float32, got {first.shape} {first.dtype}"
            )
        use_random = False
        calib_arg = str(calibration_path)
    else:
        # Transformers: package may ship few samples; allow random if folder empty.
        use_random = True
        calib_arg = str(calibration_path if calibration_path.is_dir() else root / "calibration")
        calibration_path.mkdir(parents=True, exist_ok=True)
        print(f"WARNING {name}: using use_random_calib=True (no 200-sample image calib)")

    feed_dict = {
        k: np.zeros(shape, dtype=np.float32 if "int" not in k else np.int64)
        for k, shape in cfg["feed"].items()
    }
    # integer token inputs
    for k in list(feed_dict):
        if k in ("source", "ys", "tokens"):
            feed_dict[k] = np.zeros(cfg["feed"][k], dtype=np.int64)

    print(f"ONNX model: {model_path}")
    print(f"Calibration: {calib_arg} (random={use_random})")
    print(f"MXQ output: {output_path}")
    print("Starting Qubee compilation on CPU (Lab2 recipe)...")

    kwargs = dict(
        model=str(model_path),
        calib_data_path=calib_arg,
        save_path=str(output_path),
        backend="onnx",
        device="cpu",
        feed_dict=feed_dict,
        inference_scheme="single",
        use_random_calib=use_random,
        cpu_offload=False,
        quantization_method=1,
        quantization_mode=2,
        percentile=0.9999,
        quantization_output=0,
    )
    if cfg["formats"]:
        kwargs["in_dformats"] = cfg["formats"]

    mxq_compile(**kwargs)

    if not output_path.is_file():
        raise RuntimeError(f"Qubee finished without creating {output_path}")
    print(f"Compilation successful: {output_path}")
    print(f"MXQ size: {output_path.stat().st_size / (1024 * 1024):.1f} MB")


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    names = list(MODELS) if args.model == "all" else [args.model]
    for name in names:
        compile_one(root, name)


if __name__ == "__main__":
    main()
