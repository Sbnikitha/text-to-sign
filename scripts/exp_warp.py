import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pipeline_flow_app as app  # noqa: E402
from src.asl_motion_check import segments_from_captions  # noqa: E402
from src.realistic_person_warp import generate_realistic_person  # noqa: E402

sentence = sys.argv[1] if len(sys.argv) > 1 else "How are you?"
pipe = app.get_pipe()
pose, caps, mode = app._pose_for_sentence(pipe, sentence, 96)
frames = generate_realistic_person(pose, frame_captions=None, size_wh=(960, 540))
segs = segments_from_captions(caps)
rows = []
from src.avatar import poses_to_video  # noqa: E402

tmp = ROOT / "outputs" / "pipeline_flow" / "_chk_kp.mp4"
poses_to_video(pose, tmp, frame_captions=caps, fps=16)
cap = cv2.VideoCapture(str(tmp))
kp = []
while True:
    ok, f = cap.read()
    if not ok:
        break
    kp.append(f)
for s in segs[:3]:
    m = (s["start"] + s["end"]) // 2
    a = cv2.resize(kp[min(m, len(kp) - 1)], (480, 270))
    b = cv2.resize(cv2.cvtColor(frames[m], cv2.COLOR_RGB2BGR), (480, 270))
    rows.append(np.concatenate([a, b], axis=1))
out = ROOT / "outputs" / "pipeline_flow" / "_exp_warp.png"
cv2.imwrite(str(out), np.concatenate(rows, axis=0))
print(out, len(frames), pose.shape)
