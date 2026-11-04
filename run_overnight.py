"""Unattended overnight runner: download -> pack -> train gloss -> smoke/full pose train.

Safe to leave running while you sleep. Logs to outputs/overnight.log
"""

from __future__ import annotations

import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = ROOT / ".venv" / "Scripts" / "python.exe"
if not PY.exists():
    PY = Path(sys.executable)
LOG = ROOT / "outputs" / "overnight.log"
PACKED_TRAIN = ROOT / "Dataset" / "How2sign" / "packed" / "train_index.csv"
POSE_CKPT = ROOT / "checkpoints" / "progressive_pose.pt"


def log(msg: str) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    line = f"[{datetime.now().isoformat(timespec='seconds')}] {msg}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def run(args, timeout=None) -> int:
    log("RUN " + " ".join(str(a) for a in args))
    env = dict(**{k: v for k, v in __import__("os").environ.items()})
    env["PYTHONPATH"] = str(ROOT) + (__import__("os").pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["PYTHONUNBUFFERED"] = "1"
    proc = subprocess.run(
        [str(PY), *args],
        cwd=str(ROOT),
        timeout=timeout,
        env=env,
    )
    log(f"EXIT {proc.returncode} :: {' '.join(str(a) for a in args)}")
    return int(proc.returncode)


def count_index(path: Path) -> int:
    if not path.exists():
        return 0
    return max(0, sum(1 for _ in path.open(encoding="utf-8")) - 1)


def main() -> None:
    log("overnight start")
    # deps
    run(["-m", "pip", "install", "-q", "gdown", "imageio", "imageio-ffmpeg", "pandas", "pillow"])

    # 1) gloss model (no How2Sign needed)
    gloss_ckpt = ROOT / "checkpoints" / "gloss_transformer.pt"
    if gloss_ckpt.exists():
        log(f"skip gloss train; found {gloss_ckpt}")
    else:
        run(["train_gloss.py", "--epochs", "40"])

    # 2) CSVs + val keypoints first (smaller)
    run(["scripts/download_how2sign.py", "--what", "val"])
    run(["scripts/pack_keypoints.py", "--split", "val"])

    # 3) If still no train pack, make synthetic smoke set so training proceeds tonight
    if count_index(PACKED_TRAIN) < 20:
        log("train pack empty/small; creating synthetic smoke pack")
        run(["scripts/make_synthetic_smoke.py", "--train", "100", "--val", "20"])

    # 4) Smoke pose train
    run(
        [
            "train_pose.py",
            "--epochs",
            "15",
            "--batch-size",
            "4",
            "--limit-train",
            "100",
            "--max-frames",
            "80",
        ]
    )

    # 5) Generate a sample video if checkpoint exists
    if POSE_CKPT.exists():
        run(["generate_pipeline.py", "The meeting is easy."])

    # 6) Start full train keypoints download (large). Then pack and continue training.
    log("starting full train keypoints download (long)")
    rc = run(["scripts/download_how2sign.py", "--what", "train"])
    if rc == 0:
        run(["scripts/pack_keypoints.py", "--split", "train", "--limit", "0"])
        # Full-ish train overnight: more epochs on whatever packed train exists
        n = count_index(PACKED_TRAIN)
        log(f"full pose train on {n} clips")
        if n >= 50:
            run(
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
            if POSE_CKPT.exists():
                run(
                    [
                        "generate_pipeline.py",
                        "We're going to work on a arm drill that will help you have graceful hand movements in front of you.",
                        "--output",
                        str(ROOT / "outputs" / "pipeline_how2sign_sample.mp4"),
                    ]
                )
    else:
        log("train download failed or incomplete; smoke checkpoint kept")

    # Also try test keypoints if time remains
    run(["scripts/download_how2sign.py", "--what", "test"])
    run(["scripts/pack_keypoints.py", "--split", "test"])
    log("overnight finished")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        log(f"FATAL {exc!r}")
        raise
