"""Draw a 137-point OpenPose skeleton as an mp4."""

from __future__ import annotations

from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw

from src.pose_io import BODY, BODY_EDGES, FACE, HAND, HAND_EDGES, denormalize_for_draw

WIDTH = 640
HEIGHT = 368
FPS = 12
BG = (18, 92, 48)
BODY_COLOR = (245, 245, 245)
HAND_COLOR = (255, 210, 90)
FACE_COLOR = (230, 180, 160)


def render_frame(pose_frame: np.ndarray) -> np.ndarray:
    """pose_frame: (137, 2) normalized -> RGB uint8 image."""
    pts = denormalize_for_draw(pose_frame[None], WIDTH, HEIGHT)[0]
    image = Image.new("RGB", (WIDTH, HEIGHT), BG)
    draw = ImageDraw.Draw(image)

    def line(a, b, color, width=3):
        ax, ay = pts[a]
        bx, by = pts[b]
        if ax < 1 and ay < 1:
            return
        if bx < 1 and by < 1:
            return
        draw.line([(float(ax), float(ay)), (float(bx), float(by))], fill=color, width=width)

    for a, b in BODY_EDGES:
        line(a, b, BODY_COLOR, 3)

    left0 = BODY + FACE
    right0 = BODY + FACE + HAND
    for a, b in HAND_EDGES:
        line(left0 + a, left0 + b, HAND_COLOR, 2)
        line(right0 + a, right0 + b, HAND_COLOR, 2)

    # Simple face oval from a few face points if present
    face = pts[BODY : BODY + FACE]
    valid = face[np.linalg.norm(face, axis=-1) > 1]
    if len(valid) >= 8:
        xs, ys = valid[:, 0], valid[:, 1]
        box = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]
        draw.ellipse(box, outline=FACE_COLOR, width=2)

    # Joint dots
    for i in range(BODY):
        x, y = pts[i]
        if x > 1 and y > 1:
            draw.ellipse([x - 2, y - 2, x + 2, y + 2], fill=BODY_COLOR)

    return np.asarray(image, dtype=np.uint8)


def poses_to_video(poses: np.ndarray, output_path, fps=FPS) -> Path:
    """poses: (T, 137, 2) normalized. Writes mp4 and returns path."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frames = [render_frame(poses[t]) for t in range(poses.shape[0])]
    imageio.mimsave(output_path, frames, fps=fps)
    return output_path
