"""Photoreal panel = the REAL Pose->RGB U-Net output, frame by frame (blur is expected).

The older `generate_photoreal.generate_from_pose(..., keyframe_continuity=True)` path swaps
in retrieved How2Sign clips / a warped studio photo, so the hands there do NOT come from our
keypoints. This module runs only the trained generator on the same (T,137,2) keypoints, so
what you see is exactly what the model (and the NPU build of it) produces.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
CKPT = ROOT / "checkpoints" / "pose_to_rgb.pt"

_G = None


def _load(device):
    global _G
    if _G is None or _G[0] != str(device):
        from src.pose_to_rgb import PoseToRGB

        payload = torch.load(CKPT, map_location=device, weights_only=False)
        in_ch = int(payload.get("in_ch", 3))
        g = PoseToRGB(in_ch=in_ch).to(device)
        g.load_state_dict(payload["G"])
        g.eval()
        _G = (str(device), g, int(payload.get("image_size", 256)), in_ch)
    return _G[1], _G[2], _G[3]


def unet_frames(pose: np.ndarray, frame_captions=None, out_wh=(960, 540)) -> list[np.ndarray]:
    """Run the trained generator on every keypoint frame. Returns RGB uint8 frames."""
    import generate_photoreal as gp
    from PIL import Image

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    g, size, in_ch = _load(device)
    # MUST match training (train_pose_to_rgb.py / rgb_pose_dataset.py):
    #   * appearance reference = assets/signer/signer_ref.png (NOT signer_real.png)
    #   * pose condition rendered with camera=None (fixed How2Sign packing scale)
    # A per-sequence camera or the other reference photo gives pink garbage.
    ref = None
    if in_ch == 6:
        img = Image.open(gp.SIGNER_REF).convert("RGB").resize((size, size), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 127.5 - 1.0
        ref = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)
    frames = []
    with torch.no_grad():
        for t in range(pose.shape[0]):
            x = gp.pose_to_tensor(pose[t], size, device, ref=ref, camera=None)
            img = gp.tensor_to_image(g(x))
            img = cv2.resize(img, out_wh, interpolation=cv2.INTER_CUBIC)
            if frame_captions and t < len(frame_captions):
                cap = (frame_captions[t] or "").strip()
                if cap:
                    img = np.array(img, dtype=np.uint8, copy=True)
                    cv2.rectangle(img, (0, 0), (out_wh[0], 34), (0, 0, 0), -1)
                    cv2.putText(img, cap[:60], (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            frames.append(img)
    return frames
