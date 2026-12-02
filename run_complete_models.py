"""Train remaining models and regenerate sample videos."""

from __future__ import annotations

import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = ROOT / ".venv" / "Scripts" / "python.exe"
if not PY.exists():
    PY = Path(sys.executable)
LOG = ROOT / "outputs" / "complete_models.log"


def log(msg: str) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    line = f"[{datetime.now().isoformat(timespec='seconds')}] {msg}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def run(args) -> int:
    log("RUN " + " ".join(str(a) for a in args))
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["PYTHONUNBUFFERED"] = "1"
    proc = subprocess.run([str(PY), *args], cwd=str(ROOT), env=env)
    log(f"EXIT {proc.returncode}")
    return int(proc.returncode)


def main() -> None:
    log("complete models start")
    # Model 1 — refresh gloss transformer
    run(["train_gloss.py", "--epochs", "50"])
    # Model 2 — train fingerspell decoder
    run(["train_fingerspell.py", "--epochs", "50", "--repeats", "400"])
    # Model 3 already trained (progressive_pose.pt) — keep
    log("pose checkpoint kept (already trained 80 epochs)")

    # Samples with all models
    run(["generate_pipeline.py", "The meeting is easy.", "--output", str(ROOT / "outputs" / "pipeline_sign.mp4")])
    run(
        [
            "generate_pipeline.py",
            "The meeting is easy.",
            "--style",
            "heatmap",
            "--output",
            str(ROOT / "outputs" / "pipeline_sign_heatmap.mp4"),
        ]
    )
    run(
        [
            "generate_pipeline.py",
            "Please fingerspell XYZABC for me.",
            "--output",
            str(ROOT / "outputs" / "pipeline_fingerspell_demo.mp4"),
        ]
    )
    run(
        [
            "generate_pipeline.py",
            "We're going to work on a arm drill that will help you have graceful hand movements in front of you.",
            "--output",
            str(ROOT / "outputs" / "pipeline_how2sign_sample.mp4"),
        ]
    )
    log("complete models finished")


if __name__ == "__main__":
    main()
