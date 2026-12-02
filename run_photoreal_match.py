"""Fine-tune photoreal for closer pose match (high L1, low GAN) then rebuild demos."""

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
LOG = ROOT / "outputs" / "photoreal_match.log"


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
    log("match-focused fine-tune start")
    rc = run(
        [
            "train_pose_to_rgb.py",
            "--split",
            "train",
            "--image-size",
            "256",
            "--batch-size",
            "4",
            "--epochs",
            "12",
            "--frames-per-clip",
            "4",
            "--max-clips",
            "6000",
            "--lambda-l1",
            "300",
            "--lambda-gan",
            "0.25",
        ]
    )
    if rc == 0:
        run(["scripts/rebuild_photoreal_videos.py"])
        run(["generate_photoreal.py", "The meeting is easy."])
        run(["scripts/make_match_strips.py"])
    log("match-focused fine-tune finished")
    sys.exit(rc)


if __name__ == "__main__":
    main()
