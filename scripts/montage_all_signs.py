import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.avatar import poses_to_video  # noqa: E402
from src.fingerspell import SIGN_SPECS, lexical_sign  # noqa: E402

glosses = sorted(SIGN_SPECS)
cells = []
for g in glosses:
    pose = lexical_sign(g, 24)
    tmp = ROOT / "outputs" / "pipeline_flow" / f"_all_{g}.mp4"
    poses_to_video(pose, tmp, frame_captions=[f"SIGN: {g}"] * len(pose), fps=16)
    cap = cv2.VideoCapture(str(tmp))
    ok, f = cap.read()
    cap.release()
    cells.append(cv2.resize(f, (320, 180)))
cols = 8
rows = [np.concatenate(cells[i : i + cols], axis=1) for i in range(0, len(cells), cols)]
out = ROOT / "outputs" / "pipeline_flow" / "_all_signs_montage.png"
cv2.imwrite(str(out), np.concatenate(rows, axis=0))
print(out, len(glosses))
