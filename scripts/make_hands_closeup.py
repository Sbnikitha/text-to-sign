"""Make a zoomed hands close-up MP4 from photoreal_one_person.mp4 + demo pose."""

from __future__ import annotations

import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pose_io import denormalize_for_draw  # noqa: E402
from src.video_io import write_mp4  # noqa: E402


def sharpen(rgb: np.ndarray) -> np.ndarray:
    img = Image.fromarray(rgb)
    img = img.filter(ImageFilter.UnsharpMask(radius=2, percent=160, threshold=3))
    return np.asarray(img)


def main():
    pose = np.load(ROOT / "assets/signer/demo_pose.npy")
    video = ROOT / "outputs/photoreal_one_person.mp4"
    reader = imageio.get_reader(video)
    n = reader.count_frames()
    idxs = np.linspace(0, pose.shape[0] - 1, n).astype(int)
    zooms = []
    for i in range(n):
        frame = reader.get_data(i)
        pts = denormalize_for_draw(pose[idxs[i] : idxs[i] + 1], frame.shape[1], frame.shape[0])[0]
        xs = [float(pts[j, 0]) for j in (4, 7) if pts[j, 0] > 1]
        ys = [float(pts[j, 1]) for j in (4, 7) if pts[j, 1] > 1]
        if not xs:
            xs = [frame.shape[1] / 2]
            ys = [frame.shape[0] / 2]
        cx, cy = sum(xs) / len(xs), sum(ys) / len(ys)
        bw, bh = 520, 400
        x0 = int(np.clip(cx - bw / 2, 0, frame.shape[1] - bw))
        y0 = int(np.clip(cy - bh / 2, 0, frame.shape[0] - bh))
        crop = frame[y0 : y0 + bh, x0 : x0 + bw]
        crop = sharpen(crop)
        zooms.append(np.asarray(Image.fromarray(crop).resize((1040, 800), Image.LANCZOS)))
    reader.close()
    out = ROOT / "outputs/photoreal_hands_closeup.mp4"
    write_mp4(out, zooms, fps=24, scale=None)
    print("wrote", out, "frames", len(zooms), flush=True)


if __name__ == "__main__":
    main()
