"""Proper photoreal retrain @256 + rebuild demos when finished."""

from __future__ import annotations

import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = ROOT / ".venv" / "Scripts" / "python.exe"
LOG = ROOT / "outputs" / "photoreal_proper.log"


def log(msg: str) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    line = f"[{datetime.now().isoformat(timespec='seconds')}] {msg}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def run(args) -> int:
    log("RUN " + " ".join(str(a) for a in args))
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)
    env["PYTHONUNBUFFERED"] = "1"
    proc = subprocess.run([str(PY), *args], cwd=str(ROOT), env=env)
    log(f"EXIT {proc.returncode}")
    return int(proc.returncode)


def main() -> None:
    log("proper photoreal retrain start")
    rc = run(
        [
            "train_pose_to_rgb.py",
            "--fresh",
            "--split",
            "train",
            "--image-size",
            "256",
            "--batch-size",
            "4",
            "--epochs",
            "25",
            "--frames-per-clip",
            "3",
            "--max-clips",
            "8000",
            "--lambda-l1",
            "100",
        ]
    )
    if rc == 0:
        run(["scripts/rebuild_photoreal_videos.py"])
        run(["generate_photoreal.py", "The meeting is easy."])
    log("proper photoreal finished")
    sys.exit(rc)


if __name__ == "__main__":
    main()
