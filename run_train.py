"""Download real How2Sign train keypoints, pack, and train the pose model."""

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
LOG = ROOT / "outputs" / "train_run.log"
PACKED_TRAIN = ROOT / "Dataset" / "How2sign" / "packed" / "train_index.csv"
BAD = ROOT / "Dataset" / "How2sign" / "_downloads" / "train_2D_keypoints.tar.gz"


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
    log(f"EXIT {proc.returncode} :: {' '.join(str(a) for a in args)}")
    return int(proc.returncode)


def count_index(path: Path) -> int:
    if not path.exists():
        return 0
    return max(0, sum(1 for _ in path.open(encoding="utf-8")) - 1)


def main() -> None:
    log("train run start")
    if BAD.exists() and BAD.stat().st_size < 1_000_000_000:
        log(f"removing bad archive {BAD} ({BAD.stat().st_size} bytes)")
        BAD.unlink()

    rc = run(["scripts/download_how2sign.py", "--what", "train"])
    if rc != 0:
        log("FATAL: train keypoints download failed")
        sys.exit(rc)

    # Rebuild real packed indexes (overnight synthetic overwrote train/val indexes)
    if run(["scripts/pack_keypoints.py", "--split", "val"]) != 0:
        log("WARN: val pack failed")
    if run(["scripts/pack_keypoints.py", "--split", "train"]) != 0:
        log("FATAL: train pack failed")
        sys.exit(1)

    n = count_index(PACKED_TRAIN)
    log(f"packed train clips: {n}")
    if n < 100:
        log("FATAL: too few packed train clips")
        sys.exit(1)

    # Full-ish training; leave running for hours/days
    rc = run(
        [
            "train_pose.py",
            "--epochs",
            "40",
            "--batch-size",
            "4",
            "--max-frames",
            "120",
        ]
    )
    if rc == 0:
        run(["generate_pipeline.py", "The meeting is easy."])
        run(
            [
                "generate_pipeline.py",
                "We're going to work on a arm drill that will help you have graceful hand movements in front of you.",
                "--output",
                str(ROOT / "outputs" / "pipeline_how2sign_sample.mp4"),
            ]
        )
    log("train run finished")
    sys.exit(rc)


if __name__ == "__main__":
    main()
