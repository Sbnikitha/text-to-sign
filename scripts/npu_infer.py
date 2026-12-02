"""Run / benchmark NPU sessions (Mobilint maccel or Torch fallback)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.npu_runtime import NpuSession, maccel_available, mxq_path, onnx_path  # noqa: E402


def _dummy_inputs(name: str):
    if name == "pose_to_rgb":
        return [np.random.randn(1, 6, 256, 256).astype(np.float32)]
    if name == "gloss_one_step":
        return [
            np.zeros((1, 32), dtype=np.int64),
            np.ones((1, 8), dtype=np.int64),
        ]
    if name == "pose_encode":
        return [np.zeros((1, 48), dtype=np.int64)]
    if name == "pose_one_step":
        return [
            np.random.randn(1, 48, 256).astype(np.float32),
            np.zeros((1, 16, 274), dtype=np.float32),  # 137*2
        ]
    raise ValueError(name)


def bench(name: str, runs: int = 20):
    sess = NpuSession.prefer_npu(name)
    inputs = _dummy_inputs(name)
    # warmup
    _ = sess.infer(inputs)
    t0 = time.perf_counter()
    for _ in range(runs):
        outs = sess.infer(inputs)
    dt = (time.perf_counter() - t0) / runs * 1000
    shapes = [tuple(o.shape) for o in outs]
    print(
        f"{name:16s}  backend={sess.backend:12s}  "
        f"avg_ms={dt:7.2f}  out={shapes}  "
        f"mxq={mxq_path(name).exists()}  onnx={onnx_path(name).exists()}  "
        f"maccel={maccel_available()}"
    )
    return sess, dt


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--model",
        default="pose_to_rgb",
        choices=["pose_to_rgb", "gloss_one_step", "pose_encode", "pose_one_step", "all"],
    )
    p.add_argument("--bench", action="store_true")
    p.add_argument("--runs", type=int, default=10)
    args = p.parse_args()
    names = (
        ["pose_to_rgb", "gloss_one_step", "pose_encode", "pose_one_step"]
        if args.model == "all"
        else [args.model]
    )
    print("Mobilint NPU available:", maccel_available())
    for name in names:
        if args.bench:
            bench(name, runs=args.runs)
        else:
            sess = NpuSession.prefer_npu(name)
            outs = sess.infer(_dummy_inputs(name))
            print(name, "backend=", sess.backend, "out shapes=", [o.shape for o in outs])


if __name__ == "__main__":
    main()
