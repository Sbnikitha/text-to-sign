"""Render keypoint frames of chosen glosses (start/mid/end) + run the motion checks."""

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.asl_motion_check import check_gloss_motion  # noqa: E402
from src.avatar import poses_to_video  # noqa: E402
from src.fingerspell import lexical_sign  # noqa: E402

glosses = sys.argv[1:] or ["HOW", "YOU"]
rows = []
for g in glosses:
    pose = lexical_sign(g, 24)
    res = check_gloss_motion(g, pose)
    print(g, pose.shape[0], res)
    tmp = ROOT / "outputs" / "pipeline_flow" / f"_sign_{g}.mp4"
    poses_to_video(pose, tmp, frame_captions=[f"SIGN: {g}"] * len(pose), fps=16)
    cap = cv2.VideoCapture(str(tmp))
    fr = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        fr.append(cv2.resize(f, (320, 180)))
    n = len(fr)
    rows.append(np.concatenate([fr[0], fr[n // 2], fr[-1]], axis=1))
out = ROOT / "outputs" / "pipeline_flow" / "_signs_montage.png"
cv2.imwrite(str(out), np.concatenate(rows, axis=0))
print(out)
