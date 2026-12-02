"""Rebuild photoreal demos with GENERATIVE model only (keypoints → RGB)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from generate_photoreal import generate_from_pose  # noqa: E402
from src.pose_condition import render_pose_condition  # noqa: E402
from src.video_io import write_mp4  # noqa: E402
import numpy as np
from PIL import Image

OUT = ROOT / "outputs"


def main():
    pose_path = ROOT / "assets/signer/demo_pose.npy"
    if not pose_path.exists():
        clips = (ROOT / "assets/signer/signer_clips.txt").read_text(encoding="utf-8").splitlines()
        name = next(x for x in clips if x.strip())
        pose_path = ROOT / "Dataset/How2sign/packed/train" / f"{name}.npy"
    pose = np.load(pose_path).astype(np.float32)
    if pose.shape[0] > 72:
        idxs = np.linspace(0, pose.shape[0] - 1, 72).astype(int)
        pose = pose[idxs]

    frames, payload = generate_from_pose(pose, clarify=True)
    print("GENERATIVE rebuild arch=", payload.get("arch"), "in_ch=", payload.get("in_ch"), flush=True)

    write_mp4(OUT / "photoreal_one_person.mp4", frames, fps=12, scale=(1280, 720))
    write_mp4(OUT / "pipeline_photoreal.mp4", frames, fps=12, scale=(1280, 720))

    # compare: pose | synth appearance | generated
    ref = ROOT / "assets/signer/signer_ref.png"
    ref_img = np.asarray(Image.open(ref).convert("RGB").resize((640, 368))) if ref.exists() else None
    combo = []
    for t in range(len(frames)):
        pose_vis = render_pose_condition(pose[t], width=640, height=368)
        gen = np.asarray(Image.fromarray(frames[t]).resize((640, 368), Image.LANCZOS))
        panels = [pose_vis]
        if ref_img is not None:
            panels.append(ref_img)
        panels.append(gen)
        combo.append(np.concatenate(panels, axis=1))
    write_mp4(OUT / "photoreal_recon_compare.mp4", combo, fps=12)
    print("done generative demos", flush=True)


if __name__ == "__main__":
    main()
