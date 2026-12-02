"""Professor-facing NPU evaluation report.

Compares backends for each LipSign neural piece:
  1) PyTorch (CPU/CUDA host)
  2) ONNX Runtime (CPU) — portable optimized baseline
  3) Mobilint NPU (maccel + .mxq) — when available

Writes:
  npu/reports/npu_eval_report.md
  npu/reports/npu_eval_report.csv
  npu/reports/npu_eval_report.json

Usage:
  python scripts/npu_eval_report.py --runs 30 --warmup 5
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.npu_runtime import (  # noqa: E402
    NpuSession,
    maccel_available,
    mxq_path,
    onnx_path,
)

REPORT_DIR = ROOT / "npu" / "reports"
MODELS = ["pose_to_rgb", "gloss_one_step", "pose_encode", "pose_one_step"]


def _inputs(name: str):
    if name == "pose_to_rgb":
        rng = np.random.default_rng(0)
        return [rng.standard_normal((1, 6, 256, 256), dtype=np.float32)]
    if name == "gloss_one_step":
        return [
            np.zeros((1, 32), dtype=np.int64),
            np.ones((1, 8), dtype=np.int64),
        ]
    if name == "pose_encode":
        return [np.zeros((1, 48), dtype=np.int64)]
    if name == "pose_one_step":
        rng = np.random.default_rng(1)
        return [
            rng.standard_normal((1, 48, 256), dtype=np.float32),
            np.zeros((1, 16, 274), dtype=np.float32),
        ]
    raise ValueError(name)


def _load_ort(name: str):
    import onnxruntime as ort

    path = onnx_path(name)
    if not path.exists():
        return None
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def _ort_infer(sess, inputs: list[np.ndarray]):
    feeds = {}
    for inp, arr in zip(sess.get_inputs(), inputs):
        feeds[inp.name] = np.asarray(arr)
    return list(sess.run(None, feeds))


def _torch_session(name: str) -> NpuSession:
    # Force torch path even if mxq exists (for fair host baseline)
    from src.npu_runtime import _load_torch

    handle = _load_torch(name)
    if handle is None:
        raise RuntimeError(f"Torch model missing for {name}")
    return NpuSession(name, "torch", handle)


def _time_calls(fn, warmup: int, runs: int) -> dict:
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        out = fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times, dtype=np.float64)
    return {
        "avg_ms": float(arr.mean()),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "min_ms": float(arr.min()),
        "max_ms": float(arr.max()),
        "fps": float(1000.0 / max(arr.mean(), 1e-9)),
        "last_out_shapes": [list(o.shape) for o in out],
    }


def _max_abs_diff(a_list, b_list) -> float:
    diffs = []
    for a, b in zip(a_list, b_list):
        a = np.asarray(a, dtype=np.float32)
        b = np.asarray(b, dtype=np.float32)
        if a.shape != b.shape:
            return float("inf")
        diffs.append(float(np.max(np.abs(a - b))))
    return max(diffs) if diffs else 0.0


def eval_model(name: str, warmup: int, runs: int) -> dict:
    inputs = _inputs(name)
    row = {
        "model": name,
        "onnx_exists": onnx_path(name).exists(),
        "mxq_exists": mxq_path(name).exists(),
        "maccel_available": maccel_available(),
        "torch": None,
        "onnxruntime": None,
        "npu": None,
        "ort_vs_torch_max_abs": None,
        "npu_vs_torch_max_abs": None,
        "speedup_ort_vs_torch": None,
        "speedup_npu_vs_torch": None,
        "notes": [],
    }

    # Torch reference
    torch_sess = _torch_session(name)
    torch_ref = torch_sess.infer(inputs)
    row["torch"] = _time_calls(lambda: torch_sess.infer(inputs), warmup, runs)

    # ONNX Runtime
    ort_sess = _load_ort(name)
    if ort_sess is None:
        row["notes"].append("ONNX missing — run scripts/npu_export_onnx.py")
    else:
        ort_out = _ort_infer(ort_sess, inputs)
        row["ort_vs_torch_max_abs"] = _max_abs_diff(ort_out, torch_ref)
        row["onnxruntime"] = _time_calls(lambda: _ort_infer(ort_sess, inputs), warmup, runs)
        if row["torch"]["avg_ms"] > 0:
            row["speedup_ort_vs_torch"] = round(
                row["torch"]["avg_ms"] / max(row["onnxruntime"]["avg_ms"], 1e-9), 2
            )

    # Mobilint NPU
    if mxq_path(name).exists() and maccel_available():
        try:
            npu_sess = NpuSession.prefer_npu(name)
            if npu_sess.backend != "npu":
                row["notes"].append(f"prefer_npu returned backend={npu_sess.backend}")
            else:
                npu_out = npu_sess.infer(inputs)
                row["npu_vs_torch_max_abs"] = _max_abs_diff(npu_out, torch_ref)
                row["npu"] = _time_calls(lambda: npu_sess.infer(inputs), warmup, runs)
                row["speedup_npu_vs_torch"] = round(
                    row["torch"]["avg_ms"] / max(row["npu"]["avg_ms"], 1e-9), 2
                )
        except Exception as exc:
            row["notes"].append(f"NPU infer failed: {exc}")
    else:
        if not mxq_path(name).exists():
            row["notes"].append("MXQ not compiled yet — run on Mobilint host")
        if not maccel_available():
            row["notes"].append("maccel not installed on this machine")

    return row


def _md_table(rows: list[dict]) -> str:
    lines = [
        "# LipSign Mobilint NPU Evaluation Report",
        "",
        "Goal: show neural pieces run correctly and **faster on NPU** than host Torch.",
        "",
        f"- maccel available: **{maccel_available()}**",
        f"- ONNX dir: `npu/onnx/`",
        f"- MXQ dir: `npu/mxq/`",
        "",
        "## Latency (ms / inference) and speedup vs Torch",
        "",
        "| Model | Torch avg ms | ORT avg ms | NPU avg ms | Speedup ORT | Speedup NPU | ORT max|err| | NPU max|err| |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        t = r["torch"]["avg_ms"] if r["torch"] else None
        o = r["onnxruntime"]["avg_ms"] if r["onnxruntime"] else None
        n = r["npu"]["avg_ms"] if r["npu"] else None

        def fmt(x):
            return f"{x:.2f}" if isinstance(x, (int, float)) else "—"

        lines.append(
            "| {m} | {t} | {o} | {n} | {so} | {sn} | {eo} | {en} |".format(
                m=r["model"],
                t=fmt(t),
                o=fmt(o),
                n=fmt(n),
                so=r["speedup_ort_vs_torch"] if r["speedup_ort_vs_torch"] is not None else "—",
                sn=r["speedup_npu_vs_torch"] if r["speedup_npu_vs_torch"] is not None else "—",
                eo=fmt(r["ort_vs_torch_max_abs"]) if r["ort_vs_torch_max_abs"] is not None else "—",
                en=fmt(r["npu_vs_torch_max_abs"]) if r["npu_vs_torch_max_abs"] is not None else "—",
            )
        )

    lines += [
        "",
        "## How to read this for the professor",
        "",
        "1. **Correctness:** `max|err|` compares backend output to Torch reference (lower is better).",
        "2. **Speed:** `Speedup NPU = Torch_ms / NPU_ms` — values > 1 mean NPU is faster.",
        "3. **ONNX Runtime** is an intermediate optimized CPU path; **Mobilint NPU** is the target accelerator.",
        "",
        "## Models exported for NPU",
        "",
        "| ONNX | Role | Fixed shape |",
        "|---|---|---|",
        "| `pose_to_rgb.onnx` | Pose+ref → RGB UNet | `1×6×256×256` |",
        "| `gloss_one_step.onnx` | Gloss decoder step | src32 / ys8 |",
        "| `pose_encode.onnx` | Text → memory | tokens48 |",
        "| `pose_one_step.onnx` | Pose decoder step | hist16 |",
        "",
        "## Compile on Mobilint host",
        "",
        "```bash",
        "python scripts/npu_compile_mxq.py --model all --target aries-rb",
        "python scripts/npu_eval_report.py --runs 50",
        "```",
        "",
        "## Per-model notes",
        "",
    ]
    for r in rows:
        note = "; ".join(r["notes"]) if r["notes"] else "OK"
        lines.append(f"- **{r['model']}**: {note}")
    lines.append("")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=5)
    args = ap.parse_args()

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    rows = [eval_model(m, args.warmup, args.runs) for m in MODELS]

    md = _md_table(rows)
    (REPORT_DIR / "npu_eval_report.md").write_text(md, encoding="utf-8")
    (REPORT_DIR / "npu_eval_report.json").write_text(
        json.dumps(rows, indent=2), encoding="utf-8"
    )

    csv_path = REPORT_DIR / "npu_eval_report.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "model",
                "torch_avg_ms",
                "ort_avg_ms",
                "npu_avg_ms",
                "speedup_ort",
                "speedup_npu",
                "ort_max_abs_err",
                "npu_max_abs_err",
                "onnx",
                "mxq",
                "maccel",
                "notes",
            ]
        )
        for r in rows:
            w.writerow(
                [
                    r["model"],
                    r["torch"]["avg_ms"] if r["torch"] else "",
                    r["onnxruntime"]["avg_ms"] if r["onnxruntime"] else "",
                    r["npu"]["avg_ms"] if r["npu"] else "",
                    r["speedup_ort_vs_torch"] or "",
                    r["speedup_npu_vs_torch"] or "",
                    r["ort_vs_torch_max_abs"] if r["ort_vs_torch_max_abs"] is not None else "",
                    r["npu_vs_torch_max_abs"] if r["npu_vs_torch_max_abs"] is not None else "",
                    r["onnx_exists"],
                    r["mxq_exists"],
                    r["maccel_available"],
                    "; ".join(r["notes"]),
                ]
            )

    print(md)
    print("\nWrote:")
    print(" ", REPORT_DIR / "npu_eval_report.md")
    print(" ", REPORT_DIR / "npu_eval_report.csv")
    print(" ", REPORT_DIR / "npu_eval_report.json")


if __name__ == "__main__":
    main()
