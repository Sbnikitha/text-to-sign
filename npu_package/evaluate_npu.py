#!/usr/bin/env python3
"""Evaluate LipSign MXQ on Mobilint NPU (Lab2/Lab3 style).

IMPORTANT: maccel matches inputs as 3D HWC/CHW shapes from the MXQ.
Do NOT assume ONNX (1,32) — probe the MXQ and feed its declared shapes.

  python C:\\NPU_Projects\\evaluate_npu.py --model gloss_one_step
  python C:\\NPU_Projects\\evaluate_npu.py --model all
  python C:\\NPU_Projects\\evaluate_npu.py --model gloss_one_step --probe
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np

ROOT_DEFAULT = Path(r"C:\NPU_Projects")
MODEL_NAMES = ["pose_to_rgb", "gloss_one_step", "pose_encode", "pose_one_step"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="pose_to_rgb", choices=MODEL_NAMES + ["all"])
    p.add_argument("--root", type=Path, default=ROOT_DEFAULT)
    p.add_argument("--runs", type=int, default=50)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--device-id", type=int, default=0)
    p.add_argument(
        "--probe",
        action="store_true",
        help="Only print MXQ input/output shapes (no timing)",
    )
    return p.parse_args()


def summarize(name: str, latencies: list[float]) -> dict:
    arr = np.asarray(latencies, dtype=np.float64)
    return {
        "backend": name,
        "mean_ms": float(arr.mean()),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "fps": float(1000.0 / arr.mean()) if arr.mean() > 0 else 0.0,
    }


def probe_shapes(mxq: Path, device_id: int) -> list[tuple]:
    """Return list of input shapes from variant 0 (as stored in MXQ)."""
    import maccel

    acc = maccel.Accelerator(device_id)
    model = maccel.Model(str(mxq))
    model.launch(acc)
    try:
        print(f"num_variants = {model.get_num_model_variants()}")
        print(f"model.get_model_input_shape()  = {model.get_model_input_shape()}")
        print(f"model.get_model_output_shape() = {model.get_model_output_shape()}")
        shapes = []
        for i in range(model.get_num_model_variants()):
            h = model.get_model_variant_handle(i)
            ish = h.get_model_input_shape()
            osh = h.get_model_output_shape()
            print(f"  variant[{i}] input_shape  = {ish}")
            print(f"  variant[{i}] output_shape = {osh}")
            if i == 0:
                shapes = list(ish)
        return shapes
    finally:
        model.dispose()


def _rand_for_shape(shape, rng: np.random.Generator, dtype=np.float32) -> np.ndarray:
    """Build one contiguous array matching MXQ 3D shape (optionally with batch=1)."""
    shape = tuple(int(s) if int(s) > 0 else 1 for s in shape)
    if dtype == np.float32:
        arr = rng.standard_normal(shape, dtype=np.float32)
    else:
        arr = rng.integers(0, 32, size=shape, dtype=dtype)
    return np.ascontiguousarray(arr)


def _candidate_feeds(shapes: list, rng: np.random.Generator) -> list[list[np.ndarray]]:
    """Try float32 exact shapes, int64 exact shapes, and batch=1 prefixed."""
    cands = []
    # 1) exact 3D float32 (most common after Qubee)
    cands.append([_rand_for_shape(s, rng, np.float32) for s in shapes])
    # 2) exact 3D with leading batch 1
    cands.append(
        [np.ascontiguousarray(_rand_for_shape(s, rng, np.float32)[None, ...]) for s in shapes]
    )
    # 3) int64 exact (token models)
    try:
        cands.append([_rand_for_shape(s, rng, np.int64) for s in shapes])
        cands.append(
            [np.ascontiguousarray(_rand_for_shape(s, rng, np.int64)[None, ...]) for s in shapes]
        )
    except Exception:
        pass
    return cands


def time_npu_auto(mxq: Path, device_id: int, warmup: int, runs: int):
    import maccel

    acc = maccel.Accelerator(device_id)
    model = maccel.Model(str(mxq))
    model.launch(acc)
    try:
        shapes = list(model.get_model_variant_handle(0).get_model_input_shape())
        print(f"MXQ input shapes (variant 0): {shapes}")

        rng = np.random.default_rng(0)
        last_err = None
        working = None
        for cand in _candidate_feeds(shapes, rng):
            try:
                info = [(a.shape, str(a.dtype)) for a in cand]
                model.infer(list(cand))
                working = cand
                print(f"Matched feed: {info}")
                break
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                continue
        if working is None:
            raise RuntimeError(
                f"Could not match MXQ input shapes {shapes}. Last error: {last_err}"
            )

        # rebuild a batch of same shapes/dtypes as working
        batch = []
        for i in range(max(16, warmup + runs)):
            sample = []
            for a in working:
                if a.dtype == np.float32:
                    sample.append(
                        np.ascontiguousarray(
                            rng.standard_normal(a.shape, dtype=np.float32)
                        )
                    )
                else:
                    sample.append(
                        np.ascontiguousarray(
                            rng.integers(0, 32, size=a.shape, dtype=a.dtype)
                        )
                    )
            batch.append(sample)

        for i in range(warmup):
            model.infer(list(batch[i % len(batch)]))

        latencies, outs = [], []
        for i in range(runs):
            feeds = list(batch[i % len(batch)])
            t0 = time.perf_counter()
            y = model.infer(feeds)
            t1 = time.perf_counter()
            latencies.append((t1 - t0) * 1000.0)
            outs.append(np.asarray(y[0]))
        return latencies, outs, shapes
    finally:
        model.dispose()


def eval_one(name: str, root: Path, device_id: int, warmup: int, runs: int, probe: bool):
    mxq = root / f"{name}.mxq"
    if not mxq.is_file():
        raise FileNotFoundError(f"MXQ not found: {mxq}")

    print("=" * 60)
    print(f"MODEL: {name}")
    print(f"MXQ:   {mxq}")

    if probe:
        probe_shapes(mxq, device_id)
        return

    report_dir = root / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)

    latencies, outs, shapes = time_npu_auto(mxq, device_id, warmup, runs)
    stats = summarize("npu_maccel", latencies)
    print(f"Mean latency (NPU): {stats['mean_ms']:.3f} ms")
    print(f"P50 / P95: {stats['p50_ms']:.3f} / {stats['p95_ms']:.3f} ms")
    print(f"FPS: {stats['fps']:.2f}")
    print(f"Output[0] shape: {outs[0].shape} dtype={outs[0].dtype}")

    csv_path = report_dir / f"npu_eval_{name}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "backend",
                "mean_ms",
                "p50_ms",
                "p95_ms",
                "fps",
                "mxq_input_shapes",
            ],
        )
        w.writeheader()
        row = dict(stats)
        row["mxq_input_shapes"] = str(shapes)
        w.writerow(row)
    print(f"Wrote {csv_path}")


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    names = MODEL_NAMES if args.model == "all" else [args.model]
    for name in names:
        eval_one(name, root, args.device_id, args.warmup, args.runs, args.probe)
    print("=" * 60)
    print("Done. Save Mean latency (NPU) lines for the professor.")


if __name__ == "__main__":
    main()
