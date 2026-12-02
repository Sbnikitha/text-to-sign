"""Animate a REAL signer photo with target keypoints (mesh warp).

Retrieval freezes on one frame when poses are similar (FS). This warps the
locked How2Sign person so arms/hands follow the SAME keypoints as the skeleton.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.pose_io import BODY, FACE, HAND, apply_camera

ROOT = Path(__file__).resolve().parents[1]
SIGNER_IMG = ROOT / "assets" / "signer" / "signer_real.png"
SIGNER_REF = ROOT / "assets" / "signer" / "signer_ref.png"
SRC_POSE = ROOT / "assets" / "signer" / "signer_src_pose.npy"


def _font(size: int):
    for p in (
        r"C:\Windows\Fonts\arialbd.ttf",
        r"C:\Windows\Fonts\arial.ttf",
    ):
        try:
            return ImageFont.truetype(p, size)
        except Exception:
            continue
    return ImageFont.load_default()


def _person_camera(img: np.ndarray, src_pose: np.ndarray) -> dict:
    """Fit normalized pose into the real photo using green-screen person bbox."""
    h, w = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    green = (
        (hsv[..., 0] >= 35)
        & (hsv[..., 0] <= 85)
        & (hsv[..., 1] > 40)
        & (hsv[..., 2] > 40)
    )
    person = (~green).astype(np.uint8) * 255
    person = cv2.morphologyEx(person, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    person = cv2.morphologyEx(person, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    ys, xs = np.where(person > 0)
    if len(xs) < 100:
        cx, cy = w * 0.5, h * 0.42
        shoulder_w = w * 0.18
        shoulder_y = h * 0.38
    else:
        x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
        cx = 0.5 * (x0 + x1)
        shoulder_y = y0 + 0.22 * (y1 - y0)
        shoulder_w = 0.42 * (x1 - x0)
    center = 0.5 * (src_pose[2] + src_pose[5])
    return {
        "scale": float(max(shoulder_w, 1.0)),
        "center": center.astype(np.float32),
        "canvas_c": np.array([cx, shoulder_y], dtype=np.float32),
    }


def _ctrl_indices():
    """Stable control joints for body + both hands."""
    body = [0, 1, 2, 3, 4, 5, 6, 7, 8, 15, 16, 17, 18]
    left0 = BODY + FACE
    right0 = BODY + FACE + HAND
    # wrists already in body; add finger joints (skip every other for stability)
    hands = []
    for base in (left0, right0):
        hands.extend([base + i for i in (0, 2, 4, 5, 8, 9, 12, 13, 16, 17, 20)])
    return body + hands


def _mesh_tris(n_ctrl: int, n_body: int = 13):
    """Fixed triangle topology over control points + 4 image corners appended."""
    # body block indices in ctrl list
    # 0 nose,1 neck,2 RS,3 RE,4 RW,5 LS,6 LE,7 LW,8 midhip,9-12 face sides
    tris = [
        (0, 1, 2),
        (0, 1, 5),
        (1, 2, 5),
        (1, 2, 8),
        (1, 5, 8),
        (2, 3, 4),
        (2, 3, 1),
        (5, 6, 7),
        (5, 6, 1),
        (2, 4, 8),
        (5, 7, 8),
        (0, 9, 2),
        (0, 10, 5),
        (0, 9, 11),
        (0, 10, 12),
    ]
    # right hand fan (ctrl body… then right hand starts after left hand)
    # layout: body(13) + left(11) + right(11) + corners(4)
    left0 = n_body
    right0 = n_body + 11
    for base in (left0, right0):
        # wrist is index 0 within hand block
        tips = list(range(1, 11))
        for i in range(len(tips) - 1):
            tris.append((base, base + tips[i], base + tips[i + 1]))
        tris.append((base, base + tips[-1], base + tips[0]))
    # corners: n_ctrl, n_ctrl+1, n_ctrl+2, n_ctrl+3 = TL TR BR BL
    c0, c1, c2, c3 = n_ctrl, n_ctrl + 1, n_ctrl + 2, n_ctrl + 3
    # pin torso to frame corners lightly
    tris += [
        (c0, c1, 0),
        (c0, 0, 9),
        (c1, 0, 10),
        (c0, 2, 4),
        (c1, 5, 7),
        (c3, 8, 4),
        (c2, 8, 7),
        (c3, c2, 8),
        (c0, c3, 2),
        (c1, c2, 5),
    ]
    return tris


def _valid_pts(pts: np.ndarray) -> np.ndarray:
    out = pts.astype(np.float32).copy()
    bad = ~np.isfinite(out).all(axis=-1) | (np.linalg.norm(out, axis=-1) < 1e-4)
    if np.any(bad):
        good = out[~bad]
        fill = good.mean(axis=0) if len(good) else np.array([0.0, 0.0], np.float32)
        out[bad] = fill
    return out


def _warp_triangle(src: np.ndarray, dst: np.ndarray, t_src, t_dst) -> None:
    t_src = np.asarray(t_src, dtype=np.float32)
    t_dst = np.asarray(t_dst, dtype=np.float32)
    r1 = cv2.boundingRect(t_src)
    r2 = cv2.boundingRect(t_dst)
    if r1[2] <= 1 or r1[3] <= 1 or r2[2] <= 1 or r2[3] <= 1:
        return
    s_rect = t_src.copy()
    d_rect = t_dst.copy()
    s_rect[:, 0] -= r1[0]
    s_rect[:, 1] -= r1[1]
    d_rect[:, 0] -= r2[0]
    d_rect[:, 1] -= r2[1]
    try:
        mask = np.zeros((r2[3], r2[2]), dtype=np.uint8)
        cv2.fillConvexPoly(mask, np.int32(d_rect), 255)
        patch = src[r1[1] : r1[1] + r1[3], r1[0] : r1[0] + r1[2]]
        if patch.size == 0:
            return
        M = cv2.getAffineTransform(s_rect, d_rect)
        warped = cv2.warpAffine(
            patch,
            M,
            (r2[2], r2[3]),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        roi = dst[r2[1] : r2[1] + r2[3], r2[0] : r2[0] + r2[2]]
        if roi.shape[:2] != mask.shape:
            return
        mask_b = mask.astype(bool)
        roi[mask_b] = warped[mask_b]
        dst[r2[1] : r2[1] + r2[3], r2[0] : r2[0] + r2[2]] = roi
    except cv2.error:
        return


def _control_xy(pose_frame: np.ndarray, camera: dict, w: int, h: int, idxs):
    pts = apply_camera(_valid_pts(pose_frame), camera)
    ctrl = pts[idxs].astype(np.float32)
    # clamp lightly inside frame so subdiv stays valid
    ctrl[:, 0] = np.clip(ctrl[:, 0], 2, w - 3)
    ctrl[:, 1] = np.clip(ctrl[:, 1], 2, h - 3)
    corners = np.array(
        [[2, 2], [w - 3, 2], [w - 3, h - 3], [2, h - 3]], dtype=np.float32
    )
    return np.concatenate([ctrl, corners], axis=0)


def _warp_frame(src_img: np.ndarray, src_xy: np.ndarray, dst_xy: np.ndarray, tris) -> np.ndarray:
    h, w = src_img.shape[:2]
    out = src_img.copy()
    for i, j, k in tris:
        if max(i, j, k) >= len(src_xy):
            continue
        _warp_triangle(src_img, out, src_xy[[i, j, k]], dst_xy[[i, j, k]])
    return out


def _caption(rgb: np.ndarray, text: str) -> np.ndarray:
    if not text:
        return rgb
    img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(img)
    h, w = rgb.shape[:2]
    bar = 44
    draw.rectangle([0, h - bar, w, h], fill=(8, 35, 18))
    draw.text((14, h - bar + 10), text[:72], fill=(245, 245, 245), font=_font(26))
    # letter badge for FS
    if "[" in text and "]" in text:
        try:
            letter = text.split("[", 1)[1].split("]", 1)[0].strip()[:1]
        except Exception:
            letter = ""
        if letter:
            draw.rectangle([w - 110, 14, w - 14, 110], fill=(10, 40, 20), outline=(255, 210, 60), width=3)
            draw.text((w - 88, 28), letter.upper(), fill=(255, 210, 60), font=_font(52))
    return np.asarray(img, dtype=np.uint8)


def generate_realistic_person(
    pose: np.ndarray,
    frame_captions=None,
    size_wh=(1280, 720),
):
    """Real person video: warp locked signer photo with each keypoint frame."""
    if SIGNER_IMG.exists():
        src_img = np.asarray(Image.open(SIGNER_IMG).convert("RGB"), dtype=np.uint8)
    elif SIGNER_REF.exists():
        src_img = np.asarray(Image.open(SIGNER_REF).convert("RGB"), dtype=np.uint8)
    else:
        raise FileNotFoundError("Missing assets/signer/signer_real.png")

    if SRC_POSE.exists():
        src_pose = np.load(SRC_POSE).astype(np.float32)
    else:
        # fallback: first target frame as identity (no warp)
        src_pose = pose[0].astype(np.float32)

    w, h = size_wh
    if src_img.shape[1] != w or src_img.shape[0] != h:
        src_img = cv2.resize(src_img, (w, h), interpolation=cv2.INTER_LANCZOS4)

    camera = _person_camera(src_img, src_pose)
    idxs = _ctrl_indices()
    tris = _mesh_tris(len(idxs))
    src_xy = _control_xy(src_pose, camera, w, h, idxs)

    frames = []
    prev = None
    for t in range(pose.shape[0]):
        dst_xy = _control_xy(pose[t], camera, w, h, idxs)
        # limit extreme hand jumps to reduce tear (still follows pose)
        max_jump = 90.0
        delta = dst_xy - src_xy
        dist = np.linalg.norm(delta, axis=-1, keepdims=True)
        scale = np.minimum(1.0, max_jump / (dist + 1e-3))
        # keep corners unscaled
        scale[-4:] = 1.0
        dst_lim = src_xy + delta * scale
        frame = _warp_frame(src_img, src_xy, dst_lim, tris)
        if prev is not None:
            frame = (
                0.22 * prev.astype(np.float32) + 0.78 * frame.astype(np.float32)
            ).clip(0, 255).astype(np.uint8)
        prev = frame
        text = ""
        if frame_captions is not None and t < len(frame_captions):
            text = str(frame_captions[t])
        frame = _caption(frame, text)
        frames.append(frame)
    return frames
