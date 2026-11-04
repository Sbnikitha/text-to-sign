"""Train pose on real packed How2Sign data already on disk.

Official train keypoints are blocked by Google Drive quota. Until that clears,
use packed test clips as the training set and re-packed val as validation.
"""

from __future__ import annotations

import csv
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = ROOT / ".venv" / "Scripts" / "python.exe"
if not PY.exists():
    PY = Path(sys.executable)
LOG = ROOT / "outputs" / "train_run.log"
PACKED = ROOT / "Dataset" / "How2sign" / "packed"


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


def promote_test_to_train_index() -> int:
    """Copy test_index.csv to train_index.csv so train_pose.py finds real clips."""
    src = PACKED / "test_index.csv"
    dst = PACKED / "train_index.csv"
    if not src.exists():
        raise FileNotFoundError(src)
    rows = list(csv.DictReader(src.open(encoding="utf-8")))
    # Point paths at the existing test/*.npy files
    with dst.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["sentence_name", "sentence", "frames", "path"])
        writer.writeheader()
        writer.writerows(rows)
    log(f"train_index.csv now lists {len(rows)} real test clips (interim until official train downloads)")
    return len(rows)


def main() -> None:
    log("train-on-available start")
    # Rebuild real val index (overnight synthetic overwrote it)
    if run(["scripts/pack_keypoints.py", "--split", "val"]) != 0:
        log("FATAL val pack")
        sys.exit(1)
    n = promote_test_to_train_index()
    if n < 100:
        log("FATAL too few clips")
        sys.exit(1)

    rc = run(
        [
            "train_pose.py",
            "--epochs",
            "30",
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
    # Keep trying official train in the background after training finishes
    log("retry official train keypoints download")
    run(["scripts/download_how2sign.py", "--what", "train"])
    log("train-on-available finished")
    sys.exit(rc)


if __name__ == "__main__":
    main()
