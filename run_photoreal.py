"""Train pose→RGB on available RGB; download train shards in parallel when possible."""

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
LOG = ROOT / "outputs" / "photoreal.log"


def log(msg: str) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    line = f"[{datetime.now().isoformat(timespec='seconds')}] {msg}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def env_with_path() -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    env["PYTHONUNBUFFERED"] = "1"
    return env


def run(args, check=False) -> int:
    log("RUN " + " ".join(str(a) for a in args))
    proc = subprocess.run([str(PY), *args], cwd=str(ROOT), env=env_with_path())
    log(f"EXIT {proc.returncode}")
    if check and proc.returncode != 0:
        raise SystemExit(proc.returncode)
    return int(proc.returncode)


def count_mp4(folder: Path) -> int:
    if not folder.exists():
        return 0
    return sum(1 for _ in folder.rglob("*.mp4"))


def main() -> None:
    log("photoreal start")
    run(["-m", "pip", "install", "-q", "huggingface_hub", "imageio", "imageio-ffmpeg", "opencv-python-headless"])

    train_rgb = ROOT / "Dataset" / "How2sign" / "train_rgb_front"
    val_rgb = ROOT / "Dataset" / "How2sign" / "val_rgb_front"
    n_train = count_mp4(train_rgb)
    n_val = count_mp4(val_rgb)
    log(f"rgb counts train={n_train} val={n_val}")

    # Kick off train RGB download in background (first 2 shards ~2GB)
    dl_log = ROOT / "outputs" / "rgb_download.log"
    dl_proc = None
    if n_train < 200:
        log("starting background train RGB download (2 shards)")
        with dl_log.open("a", encoding="utf-8") as handle:
            dl_proc = subprocess.Popen(
                [
                    str(PY),
                    "scripts/download_rgb_hf.py",
                    "--split",
                    "train",
                    "--max-files",
                    "2",
                    "--start",
                    "1",
                ],
                cwd=str(ROOT),
                env=env_with_path(),
                stdout=handle,
                stderr=subprocess.STDOUT,
            )
        log(f"download pid={dl_proc.pid} log={dl_log}")

    if n_train >= 50:
        split = "train"
        max_clips = 3000  # cap for overnight I/O; raise later for full train
        epochs = 8
    elif n_val >= 50:
        log("training photoreal on VAL RGB first (train RGB downloading)")
        split = "val"
        max_clips = 500
        epochs = 10
    else:
        log("FATAL: no RGB clips available")
        sys.exit(1)

    rc = run(
        [
            "train_pose_to_rgb.py",
            "--split",
            split,
            "--epochs",
            str(epochs),
            "--batch-size",
            "8",
            "--image-size",
            "128",
            "--frames-per-clip",
            "4",
            "--max-clips",
            str(max_clips),
        ]
    )

    if rc == 0 and (ROOT / "checkpoints" / "pose_to_rgb.pt").exists():
        run(["generate_photoreal.py", "The meeting is easy."])
        run(
            [
                "generate_photoreal.py",
                "We're going to work on a arm drill that will help you have graceful hand movements in front of you.",
                "--output",
                str(ROOT / "outputs" / "photoreal_how2sign_sample.mp4"),
            ]
        )

    if dl_proc is not None:
        log("waiting for RGB download...")
        dl_rc = dl_proc.wait()
        log(f"download exit={dl_rc} train_mp4={count_mp4(train_rgb)}")
        # If train RGB arrived and we trained on val, continue a short train pass
        if count_mp4(train_rgb) >= 50 and split == "val" and rc == 0:
            log("fine-tuning on newly downloaded train RGB")
            rc = run(
                [
                    "train_pose_to_rgb.py",
                    "--split",
                    "train",
                    "--epochs",
                    "8",
                    "--batch-size",
                    "8",
                    "--image-size",
                    "128",
                    "--frames-per-clip",
                    "4",
                    "--max-clips",
                    "3000",
                ]
            )
            if rc == 0:
                run(["generate_photoreal.py", "The meeting is easy."])

    # Keep pulling more shards after first model
    n_train = count_mp4(train_rgb)
    if n_train < 5000:
        log("pulling more train RGB shards")
        run(["scripts/download_rgb_hf.py", "--split", "train", "--max-files", "4", "--start", "3"])

    log("photoreal finished")
    sys.exit(rc)


if __name__ == "__main__":
    main()
