"""Lock to ONE signer appearance/colors, train, rebuild videos."""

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
LOG = ROOT / "outputs" / "one_person.log"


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
    log("one-person photoreal start")
    # pick signer with most clips
    if run(["scripts/pick_signer.py"]) != 0:
        sys.exit(1)
    rc = run(
        [
            "train_pose_to_rgb.py",
            "--fresh",
            "--one-person",
            "--split",
            "train",
            "--image-size",
            "256",
            "--batch-size",
            "4",
            "--epochs",
            "40",
            "--frames-per-clip",
            "10",
            "--max-clips",
            "0",
            "--lambda-l1",
            "250",
            "--lambda-gan",
            "0.3",
        ]
    )
    if rc == 0:
        run(["scripts/rebuild_photoreal_videos.py"])
        run(["scripts/make_match_strips.py"])
    log("one-person photoreal finished")
    sys.exit(rc)


if __name__ == "__main__":
    main()
