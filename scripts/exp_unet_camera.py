import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import generate_photoreal as gp  # noqa: E402
from src.fingerspell import lexical_sign  # noqa: E402
from src.pose_io import camera_from_sequence  # noqa: E402
from src.realistic_person_warp import SRC_POSE  # noqa: E402
from src.unet_photoreal import _load  # noqa: E402

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
g, size, in_ch = _load(dev)


def ref_from(p):
    img = Image.open(p).convert("RGB").resize((size, size), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(dev)


ref_train = ref_from(gp.SIGNER_REF)
src = np.load(SRC_POSE).astype(np.float32)
proc = lexical_sign("HELP", 18)[14]
rows = []
for name, pose, cam, ref in [
    ("real/trainref/nocam", src, None, ref_train),
    ("proc/trainref/nocam", proc, None, ref_train),
    ("proc/trainref/seqcam", proc, camera_from_sequence(proc[None], width=640, height=368, upper_body=True), ref_train),
]:
    with torch.no_grad():
        x = gp.pose_to_tensor(pose, size, dev, ref=ref, camera=cam)
        img = gp.tensor_to_image(g(x))
    img = cv2.resize(img, (480, 270))
    cv2.putText(img, name, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2)
    rows.append(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
out = ROOT / "outputs" / "pipeline_flow" / "_exp_cam2.png"
cv2.imwrite(str(out), np.concatenate(rows, axis=1))
print(out)
