"""Readable photoreal-style frames from keypoints.

When the GAN output is unintelligible (common on FS/lexical poses), build a
clear video: locked signer appearance + sharp skeleton + captions.
Still driven by the SAME keypoints as the skeleton video.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.pose_io import (
    BODY,
    BODY_EDGES,
    FACE,
    HAND,
    HAND_EDGES,
    apply_camera,
    camera_from_sequence,
)

ROOT = Path(__file__).resolve().parents[1]
SIGNER_REF = ROOT / "assets" / "signer" / "signer_ref.png"

BODY_COLOR = (245, 245, 245)
HAND_COLOR = (255, 210, 60)
FACE_COLOR = (235, 190, 165)


def _font(size: int):
    for p in (
        r"C:\Windows\Fonts\arialbd.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\calibri.ttf",
    ):
        try:
            return ImageFont.truetype(p, size)
        except Exception:
            continue
    return ImageFont.load_default()


def _appearance_canvas(size_wh, camera_hint_pose=None) -> np.ndarray:
    """Soft person plate from locked signer ref (readable colors, not noise)."""
    w, h = size_wh
    if SIGNER_REF.exists():
        ref = Image.open(SIGNER_REF).convert("RGB")
        # Cover canvas while keeping subject roughly centered
        rw, rh = ref.size
        scale = max(w / rw, h / rh) * 1.05
        nw, nh = int(rw * scale), int(rh * scale)
        ref = ref.resize((nw, nh), Image.LANCZOS)
        canvas = Image.new("RGB", (w, h), (18, 90, 45))
        canvas.paste(ref, ((w - nw) // 2, (h - nh) // 2 - h // 20))
        arr = np.asarray(canvas, dtype=np.uint8)
        # Slight darken so white/yellow skeleton pops; keep face readable
        arr = cv2.convertScaleAbs(arr, alpha=0.78, beta=-8)
        return arr
    return np.full((h, w, 3), (18, 90, 45), dtype=np.uint8)


def _draw_skeleton(rgb: np.ndarray, pose_frame: np.ndarray, camera: dict) -> np.ndarray:
    """Draw thick readable skeleton on RGB frame."""
    h, w = rgb.shape[:2]
    # Map normalized pose into this frame size using camera then rescale 640x368 → wh
    pts640 = apply_camera(pose_frame, camera)
    sx, sy = w / 640.0, h / 368.0
    pts = pts640.copy()
    pts[..., 0] *= sx
    pts[..., 1] *= sy

    img = Image.fromarray(rgb).convert("RGBA")
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    def ok(i):
        return float(pts[i, 0]) > 1 and float(pts[i, 1]) > 1

    def line(i, j, color, width):
        if not (ok(i) and ok(j)):
            return
        draw.line(
            [(float(pts[i, 0]), float(pts[i, 1])), (float(pts[j, 0]), float(pts[j, 1]))],
            fill=(*color, 255),
            width=width,
        )

    for a, b in BODY_EDGES:
        line(a, b, BODY_COLOR, 5)
    left0 = BODY + FACE
    right0 = BODY + FACE + HAND
    for a, b in HAND_EDGES:
        line(left0 + a, left0 + b, HAND_COLOR, 4)
        line(right0 + a, right0 + b, HAND_COLOR, 4)

    # Head ring from nose
    if ok(0):
        x, y = float(pts[0, 0]), float(pts[0, 1])
        r = 22 * min(sx, sy) * 1.2
        draw.ellipse([x - r, y - r * 1.15, x + r, y + r], outline=(*FACE_COLOR, 230), width=3)

    for i in range(BODY):
        if not ok(i):
            continue
        x, y = float(pts[i, 0]), float(pts[i, 1])
        rr = 5 if i in (4, 7) else 3
        draw.ellipse([x - rr, y - rr, x + rr, y + rr], fill=(*BODY_COLOR, 255))

    for base in (left0, right0):
        for i in range(HAND):
            if not ok(base + i):
                continue
            x, y = float(pts[base + i, 0]), float(pts[base + i, 1])
            draw.ellipse([x - 3, y - 3, x + 3, y + 3], fill=(*HAND_COLOR, 255))

    out = Image.alpha_composite(img, overlay).convert("RGB")
    return np.asarray(out, dtype=np.uint8)


def _caption(rgb: np.ndarray, text: str) -> np.ndarray:
    if not text:
        return rgb
    img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(img)
    h, w = rgb.shape[:2]
    font = _font(28)
    font_big = _font(54)
    letter = None
    if "[" in text and "]" in text:
        try:
            letter = text.split("[", 1)[1].split("]", 1)[0].strip()[:1]
        except Exception:
            letter = None
    if letter:
        draw.rectangle([w - 120, 16, w - 16, 120], fill=(10, 40, 20), outline=(255, 210, 60), width=3)
        draw.text((w - 98, 28), letter.upper(), fill=(255, 210, 60), font=font_big)
    bar = 48
    draw.rectangle([0, h - bar, w, h], fill=(8, 35, 18))
    t = text if len(text) < 70 else text[:67] + "..."
    draw.text((14, h - bar + 10), t, fill=(245, 245, 245), font=font)
    return np.asarray(img, dtype=np.uint8)


def _gan_is_garbage(rgb: np.ndarray) -> bool:
    """Detect unreadable GAN frames (pink blob / green mush / stripe noise)."""
    r, g, b = rgb[..., 0].astype(np.float32), rgb[..., 1].astype(np.float32), rgb[..., 2].astype(np.float32)
    pink = float(np.mean((r > 140) & (g > 90) & (b > 110) & (r + 15 > g) & (r + 5 > b)))
    # How2Sign-style green field dominating the frame ⇒ failed person render
    green = float(np.mean((g > r + 12) & (g > b + 8) & (g > 90)))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    # Vertical stripe / comb artifacts inflate Laplacian without real structure
    col = gray.astype(np.float32).mean(axis=0)
    stripe = float(np.std(np.diff(col))) if col.size > 2 else 0.0
    # Usable person frames are rare on FS/lexical poses; reject aggressively
    if green > 0.28:
        return True
    if pink > 0.06 and green > 0.15:
        return True
    if edges > 600.0 and green > 0.18:
        return True
    if stripe > 4.0 and green > 0.20:
        return True
    if edges < 40.0:
        return True
    return False


def generate_readable_photoreal(
    pose: np.ndarray,
    frame_captions=None,
    try_gan: bool = True,
    size_wh=(1280, 720),
):
    """Build readable photoreal-style video from keypoints.

    Prefer GAN when it looks OK; otherwise locked-signer plate + clear skeleton.
    Always overlay skeleton so signs are visible.
    """
    from generate_photoreal import generate_from_pose

    camera = camera_from_sequence(pose, width=640, height=368, upper_body=True)
    base = _appearance_canvas(size_wh)

    gan_frames = None
    if try_gan:
        try:
            gan_frames, _ = generate_from_pose(
                pose, clarify=True, temporal_smooth=0.12, out_scale=size_wh
            )
        except Exception:
            gan_frames = None

    out = []
    for t in range(pose.shape[0]):
        use_gan = False
        if gan_frames is not None and t < len(gan_frames):
            gf = gan_frames[t]
            if not _gan_is_garbage(gf):
                # Blend a bit of appearance for stability
                frame = cv2.addWeighted(gf, 0.78, base, 0.22, 0)
                use_gan = True
            else:
                frame = base.copy()
        else:
            frame = base.copy()

        # Always draw readable skeleton (this is what makes signs intelligible)
        frame = _draw_skeleton(frame, pose[t], camera)
        # Slight boost
        blur = cv2.GaussianBlur(frame, (0, 0), 0.8)
        frame = cv2.addWeighted(frame, 1.25, blur, -0.25, 0)
        frame = np.clip(frame, 0, 255).astype(np.uint8)

        text = ""
        if frame_captions is not None and t < len(frame_captions):
            text = str(frame_captions[t])
        if use_gan:
            text = (text + "  |  GAN+skeleton").strip(" |")
        else:
            text = (text + "  |  clear skeleton + signer look").strip(" |")
        frame = _caption(frame, text)
        out.append(frame)
    return out
