"""Write pose | ref | fake | real strips for one-person QA."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from generate_photoreal import _ref_tensor, pose_to_tensor, tensor_to_image  # noqa: E402
from src.pose_condition import render_pose_condition  # noqa: E402
from src.pose_to_rgb import PoseToRGB  # noqa: E402
from src.rgb_pose_dataset import _read_rgb_frame  # noqa: E402

OUT = ROOT / "outputs" / "debug_match"
SIGNER_CLIPS = ROOT / "assets" / "signer" / "signer_clips.txt"
SIGNER_REF = ROOT / "assets" / "signer" / "signer_ref.png"


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = torch.load(ROOT / "checkpoints" / "pose_to_rgb.pt", map_location=device, weights_only=False)
    in_ch = int(payload.get("in_ch", 3))
    G = PoseToRGB(in_ch=in_ch).to(device)
    G.load_state_dict(payload["G"])
    G.eval()
    size = int(payload.get("image_size", 256))
    ref = _ref_tensor(size, device) if in_ch == 6 else None
    OUT.mkdir(parents=True, exist_ok=True)

    rows = []
    if SIGNER_CLIPS.exists():
        names = [ln.strip() for ln in SIGNER_CLIPS.read_text(encoding="utf-8").splitlines() if ln.strip()]
        with (ROOT / "Dataset/How2sign/packed/train_index.csv").open(encoding="utf-8") as handle:
            all_rows = {r["sentence_name"]: r for r in csv.DictReader(handle)}
        for n in names[:8]:
            if n in all_rows:
                rows.append(all_rows[n])
        rgb_dir = ROOT / "Dataset/How2sign/train_rgb_front"
    else:
        with (ROOT / "Dataset/How2sign/packed/val_index.csv").open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))[:8]
        rgb_dir = ROOT / "Dataset/How2sign/val_rgb_front"

    ref_img = None
    if SIGNER_REF.exists():
        ref_img = np.asarray(Image.open(SIGNER_REF).convert("RGB").resize((320, 320)))

    for i, row in enumerate(rows):
        pose = np.load(ROOT / row["path"]).astype(np.float32)
        t = pose.shape[0] // 2
        video = rgb_dir / f"{row['sentence_name']}.mp4"
        real = _read_rgb_frame(video, t / max(pose.shape[0] - 1, 1))
        cond = render_pose_condition(pose[t], width=size, height=size)
        with torch.no_grad():
            fake = tensor_to_image(G(pose_to_tensor(pose[t], size, device, ref=ref)))
        real_r = np.asarray(Image.fromarray(real).resize((size, size)))
        panels = [
            np.asarray(Image.fromarray(cond).resize((320, 320))),
        ]
        if ref_img is not None:
            panels.append(ref_img)
        panels.extend(
            [
                np.asarray(Image.fromarray(fake).resize((320, 320))),
                np.asarray(Image.fromarray(real_r).resize((320, 320))),
            ]
        )
        strip = np.concatenate(panels, axis=1)
        Image.fromarray(strip).save(OUT / f"match_{i}.png")
        l1 = float(np.abs(fake.astype(np.float32) - real_r.astype(np.float32)).mean() / 255)
        print(f"match_{i} L1={l1:.4f}", flush=True)
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
