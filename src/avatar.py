"""Model 4: draw a 137-point OpenPose skeleton as an mp4 (upgraded soft renderer)."""

from __future__ import annotations

from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from src.pose_io import (
    BODY,
    BODY_EDGES,
    FACE,
    HAND,
    HAND_EDGES,
    apply_camera,
    camera_from_sequence,
    denormalize_for_draw,
)

WIDTH = 640
HEIGHT = 368
FPS = 16
BG = (14, 78, 42)
BODY_COLOR = (248, 248, 245)
HAND_COLOR = (255, 214, 96)
FACE_COLOR = (236, 190, 168)
GLOW = (40, 160, 90)


def _soft_line(draw, a, b, color, width):
    ax, ay = float(a[0]), float(a[1])
    bx, by = float(b[0]), float(b[1])
    if ax < 1 and ay < 1:
        return
    if bx < 1 and by < 1:
        return
    draw.line([(ax, ay), (bx, by)], fill=color, width=width)
    r = max(2, width // 2)
    draw.ellipse([ax - r, ay - r, ax + r, ay + r], fill=color)
    draw.ellipse([bx - r, by - r, bx + r, by + r], fill=color)


def render_frame(pose_frame: np.ndarray, trail=None, camera=None) -> np.ndarray:
    """pose_frame: (137, 2) normalized -> RGB uint8 image.

    Pass a fixed `camera` from camera_from_sequence for smooth clips.
    """
    if camera is not None:
        pts = apply_camera(pose_frame, camera)
    else:
        pts = denormalize_for_draw(pose_frame[None], WIDTH, HEIGHT)[0]
    base = Image.new("RGB", (WIDTH, HEIGHT), BG)
    # subtle vignette ring
    overlay = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    od.ellipse([-40, -60, WIDTH + 40, HEIGHT + 80], outline=(GLOW[0], GLOW[1], GLOW[2], 40), width=18)

    glow = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    ink = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(ink)

    def pt(i):
        return pts[i]

    for a, b in BODY_EDGES:
        _soft_line(gd, pt(a), pt(b), (*BODY_COLOR, 70), 10)
        _soft_line(draw, pt(a), pt(b), (*BODY_COLOR, 255), 4)

    left0 = BODY + FACE
    right0 = BODY + FACE + HAND
    # Hands first / thicker — FS is about the hand, not a giant face overlay.
    for a, b in HAND_EDGES:
        _soft_line(gd, pt(left0 + a), pt(left0 + b), (*HAND_COLOR, 80), 8)
        _soft_line(gd, pt(right0 + a), pt(right0 + b), (*HAND_COLOR, 80), 8)
        _soft_line(draw, pt(left0 + a), pt(left0 + b), (*HAND_COLOR, 255), 4)
        _soft_line(draw, pt(right0 + a), pt(right0 + b), (*HAND_COLOR, 255), 4)
    for i in range(HAND):
        for base_i in (left0, right0):
            x, y = pts[base_i + i]
            if x > 1 and y > 1:
                draw.ellipse([x - 3, y - 3, x + 3, y + 3], fill=(*HAND_COLOR, 255))

    # Face = light landmark cloud only (ASL FS does not require facial grammar).
    face = pts[BODY : BODY + FACE]
    valid = face[np.linalg.norm(face, axis=-1) > 1]
    if len(valid) >= 8:
        face_layer = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
        fd = ImageDraw.Draw(face_layer)
        xs, ys = valid[:, 0], valid[:, 1]
        box = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]
        fd.ellipse(box, outline=(*FACE_COLOR, 140), width=2)
        for x, y in valid[::2]:
            fd.ellipse([float(x) - 1.5, float(y) - 1.5, float(x) + 1.5, float(y) + 1.5], fill=(*FACE_COLOR, 160))
        ink = Image.alpha_composite(ink, face_layer)

    for i in range(BODY):
        x, y = pts[i]
        if x > 1 and y > 1:
            draw.ellipse([x - 3, y - 3, x + 3, y + 3], fill=(*BODY_COLOR, 255))

    if trail is not None:
        trail_img = Image.fromarray(trail).convert("RGBA")
        trail_img.putalpha(70)
        base = Image.alpha_composite(base.convert("RGBA"), trail_img).convert("RGB")

    glow = glow.filter(ImageFilter.GaussianBlur(4))
    composed = Image.alpha_composite(base.convert("RGBA"), overlay)
    composed = Image.alpha_composite(composed, glow)
    composed = Image.alpha_composite(composed, ink)
    return np.asarray(composed.convert("RGB"), dtype=np.uint8)


def poses_to_video(
    poses: np.ndarray,
    output_path,
    fps=FPS,
    motion_trail=True,
    caption: str | None = None,
    frame_captions=None,
) -> Path:
    """poses: (T, 137, 2) normalized. Writes mp4 and returns path.

    Uses ONE camera for the whole sequence so the person does not jump/zoom.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    camera = camera_from_sequence(poses, WIDTH, HEIGHT, upper_body=True)
    frames = []
    prev = None
    for t in range(poses.shape[0]):
        trail = prev if motion_trail else None
        frame = render_frame(poses[t], trail=trail, camera=camera)
        text = None
        if frame_captions is not None and t < len(frame_captions):
            text = frame_captions[t]
        elif caption:
            text = caption
        if text:
            frame = _draw_caption(frame, text)
        frames.append(frame)
        if motion_trail:
            prev = frame
    imageio.mimsave(output_path, frames, fps=fps)
    return output_path


def _load_font(size: int):
    for path in (
        r"C:\Windows\Fonts\arialbd.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\calibri.ttf",
    ):
        try:
            return ImageFont.truetype(path, size)
        except Exception:
            continue
    return ImageFont.load_default()


def _draw_caption(frame: np.ndarray, caption: str) -> np.ndarray:
    """Burn gloss / status text onto the bottom of a skeleton frame."""
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img)
    text = (caption or "").strip()
    letter = None
    if "[" in text and "]" in text:
        try:
            letter = text.split("[", 1)[1].split("]", 1)[0].strip()[:1]
        except Exception:
            letter = None
    if letter:
        font_big = _load_font(64)
        draw.rectangle([WIDTH - 110, 12, WIDTH - 12, 110], fill=(8, 40, 22), outline=(255, 214, 96), width=3)
        draw.text((WIDTH - 92, 22), letter.upper(), fill=(255, 214, 96), font=font_big)
    font_small = _load_font(18)
    if len(text) > 72:
        text = text[:69] + "..."
    bar_h = 42
    draw.rectangle([0, HEIGHT - bar_h, WIDTH, HEIGHT], fill=(8, 40, 22))
    draw.text((12, HEIGHT - bar_h + 10), text, fill=(248, 248, 245), font=font_small)
    return np.asarray(img, dtype=np.uint8)
