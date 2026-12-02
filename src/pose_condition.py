"""Monochrome dense pose condition (no rainbow) so person colors come only from locked ref."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from src.pose_io import (
    BODY,
    BODY_EDGES,
    FACE,
    HAND,
    HAND_EDGES,
    apply_camera,
    denormalize_for_draw,
)

# Single light color only — identity/colors must come from appearance reference, not pose
_INK = (240, 240, 240)
_SOFT = (180, 180, 180)
_BG = (0, 0, 0)


def _ok(pts, i):
    x, y = pts[i]
    return float(x) > 1 and float(y) > 1


def _thick_limb(draw, a, b, color, stroke):
    draw.line([tuple(a), tuple(b)], fill=color, width=stroke)
    r = max(3, stroke // 2)
    for p in (a, b):
        draw.ellipse([p[0] - r, p[1] - r, p[0] + r, p[1] + r], fill=color)


def render_pose_condition(pose_frame: np.ndarray, width=256, height=256, camera=None) -> np.ndarray:
    """pose_frame (137,2) → grayscale-style RGB condition uint8 (H,W,3).

    Pass a fixed `camera` for video so the person does not jump frame-to-frame.
    """
    base_w, base_h = 640, 368
    if camera is not None:
        pts = apply_camera(pose_frame, camera).astype(np.float32)
    else:
        # fit=False keeps classic How2Sign packing scale used in photoreal training
        pts = denormalize_for_draw(pose_frame[None], base_w, base_h, fit=False)[0].astype(np.float32)

    img = Image.new("RGB", (base_w, base_h), _BG)
    draw = ImageDraw.Draw(img)

    torso_idx = [1, 2, 5, 12, 9, 8]
    poly = []
    for i in torso_idx:
        if i < BODY and _ok(pts, i):
            poly.append((float(pts[i, 0]), float(pts[i, 1])))
    if len(poly) >= 3:
        draw.polygon(poly, fill=_SOFT)

    for a, b in BODY_EDGES:
        if not (_ok(pts, a) and _ok(pts, b)):
            continue
        stroke = 18 if a <= 8 and b <= 8 else 12
        _thick_limb(draw, pts[a], pts[b], _INK, stroke)

    left0 = BODY + FACE
    right0 = BODY + FACE + HAND
    for a, b in HAND_EDGES:
        for base in (left0, right0):
            ia, ib = base + a, base + b
            if _ok(pts, ia) and _ok(pts, ib):
                _thick_limb(draw, pts[ia], pts[ib], _INK, 7)

    for i in range(BODY):
        if not _ok(pts, i):
            continue
        x, y = float(pts[i, 0]), float(pts[i, 1])
        r = 10 if i in (4, 7, 3, 6) else 7
        draw.ellipse([x - r, y - r, x + r, y + r], fill=_INK)

    face = pts[BODY : BODY + FACE]
    valid = face[(face[:, 0] > 1) & (face[:, 1] > 1)]
    if len(valid) >= 6:
        xs, ys = valid[:, 0], valid[:, 1]
        box = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]
        face_layer = Image.new("RGBA", (base_w, base_h), (0, 0, 0, 0))
        ImageDraw.Draw(face_layer).ellipse(box, fill=(220, 220, 220, 160))
        img = Image.alpha_composite(img.convert("RGBA"), face_layer).convert("RGB")
        draw = ImageDraw.Draw(img)
        draw.ellipse(box, outline=_INK, width=3)

    # Keep condition sharp — soft blur was washing hands before the RGB model.
    img = img.filter(ImageFilter.GaussianBlur(radius=0.4))

    side = max(base_w, base_h)
    square = Image.new("RGB", (side, side), _BG)
    square.paste(img, ((side - base_w) // 2, (side - base_h) // 2))
    out = square.resize((width, height), Image.LANCZOS)
    return np.asarray(out, dtype=np.uint8)
