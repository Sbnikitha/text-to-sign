"""Clean animated signer — one cohesive character, same keypoints as skeleton.

No face cutout, no random video, no blocky collage.
"""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from src.pose_io import BODY, FACE, HAND, HAND_EDGES, apply_camera, camera_from_sequence

NOSE, NECK = 0, 1
RSHO, RELB, RWRI = 2, 3, 4
LSHO, LELB, LWRI = 5, 6, 7
MHIP = 8

SHIRT = (232, 78, 148)
SHIRT_HI = (255, 120, 180)
SKIN = (236, 198, 172)
SKIN_HI = (248, 220, 198)
HAIR = (78, 48, 34)
LINE = (255, 255, 255)


def _font(size: int):
    for p in (r"C:\Windows\Fonts\arialbd.ttf", r"C:\Windows\Fonts\arial.ttf"):
        try:
            return ImageFont.truetype(p, size)
        except Exception:
            continue
    return ImageFont.load_default()


def _bg(w, h):
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    for y in range(h):
        t = y / max(h - 1, 1)
        g = int(95 + 40 * np.sin(np.pi * t))
        arr[y, :] = (22 + int(10 * t), g, 42 + int(12 * t))
    # soft light behind person
    yy, xx = np.mgrid[:h, :w]
    cx, cy = w * 0.5, h * 0.42
    glow = np.exp(-(((xx - cx) / (w * 0.35)) ** 2 + ((yy - cy) / (h * 0.4)) ** 2))
    arr = np.clip(arr.astype(np.float32) + glow[..., None] * 28, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def _capsule(layer, a, b, width, color, blur=1.0):
    a = np.asarray(a, np.float32)
    b = np.asarray(b, np.float32)
    if float(np.linalg.norm(b - a)) < 1e-3:
        return
    temp = Image.new("RGBA", layer.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(temp)
    d.line([tuple(a), tuple(b)], fill=(*color, 255), width=max(int(width), 2))
    r = max(int(width * 0.55), 2)
    for p in (a, b):
        x, y = float(p[0]), float(p[1])
        d.ellipse([x - r, y - r, x + r, y + r], fill=(*color, 255))
    if blur > 0:
        temp = temp.filter(ImageFilter.GaussianBlur(blur))
    layer.alpha_composite(temp)


def _hand(layer, hand_pts):
    pts = hand_pts.astype(np.float32)
    temp = Image.new("RGBA", layer.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(temp)
    palm_idx = [0, 1, 5, 9, 13, 17]
    palm = [tuple(map(float, pts[i])) for i in palm_idx if float(np.linalg.norm(pts[i])) > 1]
    if len(palm) >= 3:
        d.polygon(palm, fill=(*SKIN, 255))
    for a, b in HAND_EDGES:
        if float(np.linalg.norm(pts[a])) < 1 or float(np.linalg.norm(pts[b])) < 1:
            continue
        d.line([tuple(pts[a]), tuple(pts[b])], fill=(*SKIN, 255), width=13)
        for p in (pts[a], pts[b]):
            x, y = float(p[0]), float(p[1])
            d.ellipse([x - 6.5, y - 6.5, x + 6.5, y + 6.5], fill=(*SKIN, 255))
    for tip in (4, 8, 12, 16, 20):
        x, y = float(pts[tip, 0]), float(pts[tip, 1])
        if x > 1 and y > 1:
            d.ellipse([x - 7, y - 7, x + 7, y + 7], fill=(*SKIN_HI, 255))
    temp = temp.filter(ImageFilter.GaussianBlur(0.7))
    layer.alpha_composite(temp)


def _head(layer, pts, sho_w):
    """Soft stylized head (no photo cutout)."""
    temp = Image.new("RGBA", layer.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(temp)
    nose = pts[NOSE]
    r = max(sho_w * 0.38, 42)
    x, y = float(nose[0]), float(nose[1])
    # hair back
    d.ellipse([x - r * 1.05, y - r * 1.25, x + r * 1.05, y + r * 0.35], fill=(*HAIR, 255))
    # face
    d.ellipse([x - r * 0.92, y - r * 0.95, x + r * 0.92, y + r * 1.05], fill=(*SKIN, 255))
    # hair bangs
    d.ellipse([x - r * 1.0, y - r * 1.2, x + r * 1.0, y - r * 0.15], fill=(*HAIR, 255))
    # simple eyes / smile — readable, soft
    eye_y = y - r * 0.15
    for ex in (x - r * 0.35, x + r * 0.35):
        d.ellipse([ex - 5, eye_y - 4, ex + 5, eye_y + 4], fill=(40, 30, 28, 255))
    d.arc([x - r * 0.28, y + r * 0.15, x + r * 0.28, y + r * 0.55], 20, 160, fill=(160, 90, 90, 220), width=3)
    temp = temp.filter(ImageFilter.GaussianBlur(0.5))
    layer.alpha_composite(temp)


def _caption(rgb, text):
    if not text:
        return rgb
    img = Image.fromarray(rgb).convert("RGBA")
    h, w = rgb.shape[:2]
    bar = Image.new("RGBA", (w, 46), (8, 24, 16, 210))
    img.paste(bar, (0, h - 46), bar)
    d = ImageDraw.Draw(img)
    d.text((16, h - 34), text[:72], fill=(250, 250, 248), font=_font(24))
    if "[" in text and "]" in text:
        try:
            letter = text.split("[", 1)[1].split("]", 1)[0].strip()[:1]
        except Exception:
            letter = ""
        if letter:
            d.rounded_rectangle(
                [w - 100, 14, w - 16, 98],
                radius=12,
                fill=(10, 32, 20, 230),
                outline=(255, 214, 96),
                width=3,
            )
            d.text((w - 78, 28), letter.upper(), fill=(255, 214, 96), font=_font(46))
    return np.asarray(img.convert("RGB"), dtype=np.uint8)


def generate_keypoint_locked_person(pose, frame_captions=None, size_wh=(1280, 720)):
    w, h = size_wh
    camera = camera_from_sequence(pose, width=w, height=h, upper_body=True)
    left0 = BODY + FACE
    right0 = BODY + FACE + HAND
    frames = []
    prev = None

    for t in range(pose.shape[0]):
        pts = apply_camera(pose[t].astype(np.float32), camera)
        base = _bg(w, h).convert("RGBA")
        body = Image.new("RGBA", (w, h), (0, 0, 0, 0))

        sho_w = float(np.linalg.norm(pts[LSHO] - pts[RSHO]))
        torso_w = max(sho_w * 0.95, 80.0)
        hip = pts[MHIP] if float(np.linalg.norm(pts[MHIP])) > 1 else pts[NECK] + np.array([0.0, sho_w * 1.65])

        # shadow
        sh = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        sd = ImageDraw.Draw(sh)
        cx = float(0.5 * (pts[RSHO, 0] + pts[LSHO, 0]))
        sd.ellipse([cx - torso_w * 0.65, float(hip[1]) + 8, cx + torso_w * 0.65, float(hip[1]) + 48], fill=(0, 0, 0, 50))
        base.alpha_composite(sh.filter(ImageFilter.GaussianBlur(14)))

        # torso
        td = ImageDraw.Draw(body)
        poly = [
            (float(pts[RSHO, 0] - 10), float(pts[RSHO, 1] - 6)),
            (float(pts[LSHO, 0] + 10), float(pts[LSHO, 1] - 6)),
            (float(hip[0] + torso_w * 0.36), float(hip[1])),
            (float(hip[0] - torso_w * 0.36), float(hip[1])),
        ]
        td.polygon(poly, fill=(*SHIRT, 255))
        for p in (pts[RSHO], pts[LSHO]):
            x, y = float(p[0]), float(p[1])
            td.ellipse([x - 30, y - 24, x + 30, y + 28], fill=(*SHIRT, 255))
        # highlight stripe
        td.polygon(
            [
                (float(pts[NECK, 0] - 8), float(pts[NECK, 1])),
                (float(pts[NECK, 0] + 8), float(pts[NECK, 1])),
                (float(hip[0] + 6), float(hip[1] - 10)),
                (float(hip[0] - 6), float(hip[1] - 10)),
            ],
            fill=(*SHIRT_HI, 90),
        )
        body = body.filter(ImageFilter.GaussianBlur(0.5))

        _capsule(body, pts[NECK], pts[NOSE] + np.array([0.0, sho_w * 0.08]), max(sho_w * 0.17, 18), SKIN, 0.8)

        arm_w = max(sho_w * 0.32, 28.0)
        forearm_w = max(sho_w * 0.27, 24.0)
        for a, b, wid in (
            (RSHO, RELB, arm_w),
            (RELB, RWRI, forearm_w),
            (LSHO, LELB, arm_w),
            (LELB, LWRI, forearm_w),
        ):
            _capsule(body, pts[a], pts[b], wid, SHIRT, 1.0)

        _hand(body, pts[right0 : right0 + HAND])
        _hand(body, pts[left0 : left0 + HAND])
        _head(body, pts, sho_w)

        base.alpha_composite(body)
        frame = np.array(base.convert("RGB"), dtype=np.uint8, copy=True)
        # mild clarity
        blur = cv2.GaussianBlur(frame, (0, 0), 0.7)
        frame = np.clip(1.12 * frame.astype(np.float32) - 0.12 * blur.astype(np.float32), 0, 255).astype(np.uint8)

        if prev is not None:
            frame = (0.12 * prev.astype(np.float32) + 0.88 * frame.astype(np.float32)).clip(0, 255).astype(np.uint8)
        prev = frame

        text = ""
        if frame_captions is not None and t < len(frame_captions):
            text = str(frame_captions[t])
        frames.append(_caption(frame, text))
    return frames
