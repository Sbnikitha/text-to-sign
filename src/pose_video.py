"""Model 4b: soft joint-heatmap video renderer (pose → denser 'video-like' frames).

Not photoreal RGB synthesis. Produces filled limb heatmaps that look more like a
person silhouette than stick lines alone.
"""

from __future__ import annotations

from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from src.pose_io import BODY, BODY_EDGES, FACE, HAND, HAND_EDGES, denormalize_for_draw

WIDTH = 640
HEIGHT = 368
FPS = 12


def _draw_limb(draw, a, b, color, width):
    ax, ay = float(a[0]), float(a[1])
    bx, by = float(b[0]), float(b[1])
    if ax < 1 and ay < 1:
        return
    if bx < 1 and by < 1:
        return
    draw.line([(ax, ay), (bx, by)], fill=color, width=width)
    r = width // 2 + 1
    draw.ellipse([ax - r, ay - r, ax + r, ay + r], fill=color)
    draw.ellipse([bx - r, by - r, bx + r, by + r], fill=color)


def render_heatmap_frame(pose_frame: np.ndarray) -> np.ndarray:
    pts = denormalize_for_draw(pose_frame[None], WIDTH, HEIGHT)[0]
    layer = Image.new("RGBA", (WIDTH, HEIGHT), (12, 40, 28, 255))
    body = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    hands = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    bd = ImageDraw.Draw(body)
    hd = ImageDraw.Draw(hands)

    for a, b in BODY_EDGES:
        _draw_limb(bd, pts[a], pts[b], (230, 230, 225, 220), 16)

    # torso fill approx from shoulders/hips if present
    rs, ls, rh, lh = pts[2], pts[5], pts[9], pts[12]
    if min(np.linalg.norm(rs), np.linalg.norm(ls), np.linalg.norm(rh), np.linalg.norm(lh)) > 1:
        bd.polygon(
            [
                (float(rs[0]), float(rs[1])),
                (float(ls[0]), float(ls[1])),
                (float(lh[0]), float(lh[1])),
                (float(rh[0]), float(rh[1])),
            ],
            fill=(220, 220, 215, 120),
        )

    left0 = BODY + FACE
    right0 = BODY + FACE + HAND
    for a, b in HAND_EDGES:
        _draw_limb(hd, pts[left0 + a], pts[left0 + b], (255, 200, 80, 230), 8)
        _draw_limb(hd, pts[right0 + a], pts[right0 + b], (255, 200, 80, 230), 8)

    face = pts[BODY : BODY + FACE]
    valid = face[np.linalg.norm(face, axis=-1) > 1]
    if len(valid) >= 8:
        xs, ys = valid[:, 0], valid[:, 1]
        box = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]
        bd.ellipse(box, fill=(235, 185, 160, 160))

    body = body.filter(ImageFilter.GaussianBlur(2))
    hands = hands.filter(ImageFilter.GaussianBlur(1))
    out = Image.alpha_composite(layer, body)
    out = Image.alpha_composite(out, hands)
    return np.asarray(out.convert("RGB"), dtype=np.uint8)


def poses_to_heatmap_video(poses: np.ndarray, output_path, fps=FPS) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frames = [render_heatmap_frame(poses[t]) for t in range(poses.shape[0])]
    imageio.mimsave(output_path, frames, fps=fps)
    return output_path
