"""When train_pose_to_rgb finishes, generate photoreal samples."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = ROOT / ".venv" / "Scripts" / "python.exe"
LOG = ROOT / "outputs" / "photoreal_finish.log"


def log(msg: str) -> None:
    line = msg
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def training_alive() -> bool:
    try:
        import psutil
    except ImportError:
        # fallback: look for train_pose_to_rgb in tasklist
        out = subprocess.check_output(["tasklist", "/FI", "IMAGENAME eq python.exe", "/V"], text=True, errors="ignore")
        return "train_pose_to_rgb" in out
    for proc in psutil.process_iter(["cmdline"]):
        cmd = " ".join(proc.info.get("cmdline") or [])
        if "train_pose_to_rgb.py" in cmd:
            return True
    return False


def main() -> None:
    os.chdir(ROOT)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)
    env["PYTHONUNBUFFERED"] = "1"
    log("watching for train_pose_to_rgb exit...")
    while training_alive():
        time.sleep(30)
    log("training not running; generating samples")
    for args in (
        ["generate_photoreal.py", "The meeting is easy."],
        [
            "generate_photoreal.py",
            "We're going to work on a arm drill that will help you have graceful hand movements in front of you.",
            "--output",
            str(ROOT / "outputs" / "photoreal_how2sign_sample.mp4"),
        ],
    ):
        log("RUN " + " ".join(args))
        subprocess.run([str(PY), *args], cwd=str(ROOT), env=env)
    meta = ROOT / "checkpoints" / "pose_to_rgb_meta.json"
    if meta.exists():
        log(meta.read_text(encoding="utf-8"))
    log("done")


if __name__ == "__main__":
    main()
