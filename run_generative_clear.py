"""Fine-tune generative pose→RGB (your model) for clearer human-like output, then demos."""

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
LOG = ROOT / "outputs" / "generative_clear.log"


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
    log("generative clear photoreal start")
    run(["scripts/pick_signer.py"])
    run(["scripts/make_synth_appearance.py"])  # replace photo ref with synthetic colors
    # Fine-tune existing one-person generator: more L1, less GAN → clearer, less melted
    rc = run(
        [
            "train_pose_to_rgb.py",
            "--one-person",
            "--split",
            "train",
            "--image-size",
            "256",
            "--batch-size",
            "4",
            "--epochs",
            "20",
            "--frames-per-clip",
            "10",
            "--max-clips",
            "0",
            "--lambda-l1",
            "350",
            "--lambda-gan",
            "0.15",
        ]
    )
    if rc == 0:
        # demos: model generates from keypoints only
        pose = "assets/signer/demo_pose.npy"
        if not (ROOT / pose).exists():
            # fallback: first signer clip pose
            clips = (ROOT / "assets/signer/signer_clips.txt").read_text(encoding="utf-8").splitlines()
            name = next(x for x in clips if x.strip())
            pose = f"Dataset/How2sign/packed/train/{name}.npy"
        run(["generate_photoreal.py", "--from-pose", pose, "--frames", "64", "--output", "outputs/photoreal_one_person.mp4"])
        run(["generate_photoreal.py", "The meeting is easy.", "--frames", "48", "--output", "outputs/photoreal_sign.mp4"])
        run(
            [
                "generate_pipeline.py",
                "The meeting is easy.",
                "--style",
                "photoreal",
                "--frames",
                "48",
                "--output",
                "outputs/pipeline_photoreal.mp4",
            ]
        )
        run(["scripts/make_match_strips.py"])
    log("generative clear photoreal finished")
    sys.exit(rc)


if __name__ == "__main__":
    main()
