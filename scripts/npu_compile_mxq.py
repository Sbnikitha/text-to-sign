"""Compile each LipSign ONNX model to Mobilint MXQ (qbcompiler).

On a machine WITHOUT qbcompiler, this still writes professor-ready compile
instructions + shell scripts you can copy to the Mobilint host.
"""

from __future__ import annotations

import argparse
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ONNX = ROOT / "npu" / "onnx"
MXQ = ROOT / "npu" / "mxq"
CALIB = ROOT / "npu" / "calib"
MXQ.mkdir(parents=True, exist_ok=True)

MODELS = ["pose_to_rgb", "gloss_one_step", "pose_encode", "pose_one_step"]


def compile_one(name: str, target: str, device: str):
    onnx = ONNX / f"{name}.onnx"
    out = MXQ / f"{name}.mxq"
    if not onnx.exists():
        print("SKIP", name, "- missing ONNX. Run: python scripts/npu_export_onnx.py --model", name)
        return None

    try:
        from qbcompiler import mxq_compile
    except ImportError:
        cmd = (
            "from qbcompiler import mxq_compile\n"
            f"mxq_compile(\n"
            f"    model=r'{onnx}',\n"
            f"    target_device='{target}',\n"
            f"    calib_data_path=r'{CALIB}',\n"
            f"    save_path=r'{out}',\n"
            f"    backend='onnx',\n"
            f"    device='{device}',\n"
            f"    use_random_calib=True,\n"
            f")\n"
        )
        stub = MXQ / f"{name}.COMPILE.py"
        stub.write_text(cmd, encoding="utf-8")
        readme = MXQ / f"{name}.mxq.README.txt"
        readme.write_text(
            textwrap.dedent(
                f"""
                Mobilint compile instructions for {name}
                ======================================
                Source ONNX : {onnx}
                Output MXQ  : {out}
                Target      : {target}

                On Mobilint host (with qbcompiler installed):
                  python {stub}

                Or one-liner:
                  python -c "exec(open(r'{stub}', encoding='utf-8').read())"

                Then evaluate:
                  python scripts/npu_eval_report.py --runs 50
                """
            ).strip()
            + "\n",
            encoding="utf-8",
        )
        print("qbcompiler missing — wrote", stub.name, "+", readme.name)
        return None

    print("compiling", name, "...")
    mxq_compile(
        model=str(onnx),
        target_device=target,
        calib_data_path=str(CALIB),
        save_path=str(out),
        backend="onnx",
        device=device,
        use_random_calib=True,
    )
    print("wrote", out)
    return out


def write_batch_script(target: str, device: str):
    lines = [
        "#!/usr/bin/env bash",
        "# Run on Mobilint host after copying npu/onnx + npu/calib",
        "set -euo pipefail",
        f"TARGET={target}",
        f"DEVICE={device}",
        "python scripts/npu_export_onnx.py --model all || true",
        "python scripts/npu_compile_mxq.py --model all --target \"$TARGET\" --device \"$DEVICE\"",
        "python scripts/npu_eval_report.py --runs 50 --warmup 10",
        "echo Report: npu/reports/npu_eval_report.md",
    ]
    sh = MXQ / "compile_all_on_mobilint.sh"
    sh.write_text("\n".join(lines) + "\n", encoding="utf-8")
    ps1 = MXQ / "compile_all_on_mobilint.ps1"
    ps1.write_text(
        textwrap.dedent(
            f"""
            # Run on Mobilint Windows host
            $env:PYTHONPATH = (Resolve-Path ..\\..).Path
            python ..\\..\\scripts\\npu_compile_mxq.py --model all --target {target} --device {device}
            python ..\\..\\scripts\\npu_eval_report.py --runs 50 --warmup 10
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )
    print("wrote", sh)
    print("wrote", ps1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="all", choices=MODELS + ["all"])
    p.add_argument("--target", default="aries-rb")
    p.add_argument("--device", default="cpu", help="qbcompiler device cpu|gpu")
    args = p.parse_args()
    names = MODELS if args.model == "all" else [args.model]
    for name in names:
        compile_one(name, args.target, args.device)
    write_batch_script(args.target, args.device)


if __name__ == "__main__":
    main()
