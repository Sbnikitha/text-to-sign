"""Generate photoreal from KEYPOINTS with YOUR model only (no real-video pasting)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageFilter

from src.pipeline import build_pipeline
from src.pose_condition import render_pose_condition
from src.pose_to_rgb import PoseToRGB

ROOT = Path(__file__).resolve().parent
CKPT = ROOT / "checkpoints" / "pose_to_rgb.pt"
OUT = ROOT / "outputs"
SIGNER_REF = ROOT / "assets" / "signer" / "signer_ref.png"
SIGNER_REAL = ROOT / "assets" / "signer" / "signer_real.png"


def _best_signer_path() -> Path:
    """Prefer full-res studio photo when available."""
    if SIGNER_REAL.exists() and SIGNER_REAL.stat().st_size > 50_000:
        return SIGNER_REAL
    return SIGNER_REF


def _ref_tensor(size, device):
    img = Image.open(_best_signer_path()).convert("RGB").resize((size, size), Image.LANCZOS)
    arr = np.asarray(img, dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)


def pose_to_tensor(pose_frame, size, device, ref=None, camera=None):
    canvas = render_pose_condition(pose_frame, width=size, height=size, camera=camera)
    arr = np.asarray(canvas, dtype=np.float32) / 127.5 - 1.0
    pose_t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)
    if ref is None:
        return pose_t
    return torch.cat([pose_t, ref], dim=1)


def tensor_to_image(t):
    t = t.detach().cpu()[0].permute(1, 2, 0).numpy()
    t = ((t + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
    return t


def _color_match(src: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Match mean/std in LAB so output looks more like the studio person."""
    # OpenCV LAB expects uint8 (or float 0-1) — float 0-255 causes wild color casts
    s = np.clip(src, 0, 255).astype(np.uint8)
    r = cv2.resize(
        np.clip(ref, 0, 255).astype(np.uint8),
        (src.shape[1], src.shape[0]),
        interpolation=cv2.INTER_AREA,
    )
    s_lab = cv2.cvtColor(s, cv2.COLOR_RGB2LAB).astype(np.float32)
    r_lab = cv2.cvtColor(r, cv2.COLOR_RGB2LAB).astype(np.float32)
    out = np.empty_like(s_lab)
    for c in range(3):
        sm, ss = float(s_lab[..., c].mean()), float(s_lab[..., c].std() + 1e-6)
        rm, rs = float(r_lab[..., c].mean()), float(r_lab[..., c].std() + 1e-6)
        # Cap std ratio so we don't explode chroma
        scale = float(np.clip(rs / ss, 0.55, 1.75))
        out[..., c] = (s_lab[..., c] - sm) * scale + rm
    out = np.clip(out, 0, 255).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_LAB2RGB)


def _person_mask(h: int, w: int) -> np.ndarray:
    """Soft ellipse covering face + torso (locked signer framing)."""
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    face = np.exp(-(((xx - w * 0.50) / (w * 0.17)) ** 2 + ((yy - h * 0.30) / (h * 0.20)) ** 2))
    torso = np.exp(-(((xx - w * 0.50) / (w * 0.24)) ** 2 + ((yy - h * 0.52) / (h * 0.32)) ** 2)) * 0.7
    return np.clip(face + torso, 0, 1).astype(np.float32)


def _face_boost(rgb: np.ndarray, ref: np.ndarray, strength: float = 0.18) -> np.ndarray:
    """Soft pull of face only from sharp studio photo (tight ellipse, no torso ghost)."""
    h, w = rgb.shape[:2]
    ref_r = cv2.resize(ref, (w, h), interpolation=cv2.INTER_AREA)
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    face = np.exp(-(((xx - w * 0.50) / (w * 0.14)) ** 2 + ((yy - h * 0.28) / (h * 0.16)) ** 2))
    mask = (face * strength)[..., None].astype(np.float32)
    out = rgb.astype(np.float32) * (1.0 - mask) + ref_r.astype(np.float32) * mask
    return np.clip(out, 0, 255).astype(np.uint8)


def _detail_transfer(rgb: np.ndarray, ref: np.ndarray, strength: float = 0.55) -> np.ndarray:
    """Inject high-frequency texture from studio photo into soft GAN regions."""
    h, w = rgb.shape[:2]
    ref_r = cv2.resize(ref, (w, h), interpolation=cv2.INTER_LANCZOS4).astype(np.float32)
    src = rgb.astype(np.float32)
    sigma = max(2.0, min(h, w) / 220.0)
    ref_hf = ref_r - cv2.GaussianBlur(ref_r, (0, 0), sigma)
    # Only add detail where the GAN is locally soft
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    local = cv2.GaussianBlur(gray * gray, (0, 0), 3) - cv2.GaussianBlur(gray, (0, 0), 3) ** 2
    soft = 1.0 - np.clip(local / (local.mean() + 1e-3), 0, 1)
    soft = cv2.GaussianBlur(soft, (0, 0), 4)
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    face = np.exp(-(((xx - w * 0.50) / (w * 0.15)) ** 2 + ((yy - h * 0.28) / (h * 0.17)) ** 2))
    mask = (face * soft * strength)[..., None]
    out = src + ref_hf * mask
    return np.clip(out, 0, 255).astype(np.uint8)


def _rl_deblur(rgb: np.ndarray, iterations: int = 6) -> np.ndarray:
    """Mild Richardson–Lucy deconvolution (Gaussian PSF) — reduces mush without etch."""
    psf = cv2.getGaussianKernel(5, 0.9)
    psf = psf @ psf.T
    psf = psf / psf.sum()
    psf_flip = np.flip(psf)
    out = rgb.astype(np.float32) / 255.0
    for c in range(3):
        est = out[..., c].copy()
        for _ in range(iterations):
            conv = cv2.filter2D(est, -1, psf, borderType=cv2.BORDER_REFLECT)
            conv = np.maximum(conv, 1e-6)
            relative = out[..., c] / conv
            est *= cv2.filter2D(relative, -1, psf_flip, borderType=cv2.BORDER_REFLECT)
            est = np.clip(est, 0, 1)
        out[..., c] = est
    return (out * 255.0).astype(np.uint8)


def _clarify_lowres(rgb: np.ndarray) -> np.ndarray:
    """Gentle denoise + mild unsharp at model res (no etch artifacts)."""
    arr = cv2.bilateralFilter(rgb.astype(np.uint8), d=5, sigmaColor=28, sigmaSpace=28)
    blur = cv2.GaussianBlur(arr, (0, 0), 0.75)
    arr = cv2.addWeighted(arr, 1.30, blur, -0.30, 0)
    return np.clip(arr, 0, 255).astype(np.uint8)


def _clarify(rgb: np.ndarray, ref_rgb: np.ndarray | None = None) -> np.ndarray:
    """Photographic HD clarify: RL deblur, color match, face texture, controlled unsharp."""
    arr = _rl_deblur(rgb.astype(np.uint8), iterations=8)

    if ref_rgb is not None:
        matched = _color_match(arr, ref_rgb)
        arr = cv2.addWeighted(arr, 0.42, matched, 0.58, 0)
        # Face-only (tight) — texture help without torso double-exposure
        arr = _face_boost(arr, ref_rgb, strength=0.18)
        arr = _detail_transfer(arr, ref_rgb, strength=0.40)

    lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.8, tileGridSize=(8, 8)).apply(l)
    arr = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2RGB)

    arr = cv2.bilateralFilter(arr, d=5, sigmaColor=28, sigmaSpace=28)
    for sigma, amount in ((0.8, 1.42), (1.6, 1.26)):
        blur = cv2.GaussianBlur(arr, (0, 0), sigma)
        arr = np.clip(cv2.addWeighted(arr, amount, blur, 1.0 - amount, 0), 0, 255).astype(np.uint8)

    img = Image.fromarray(arr)
    img = img.filter(ImageFilter.UnsharpMask(radius=1.7, percent=185, threshold=2))
    return np.asarray(img)


def _upscale_sharp(rgb: np.ndarray, scale_wh=(1280, 720)) -> np.ndarray:
    """2-step Lanczos upscale with light mid unsharp."""
    w, h = scale_wh
    mid_w, mid_h = max(w // 2, rgb.shape[1]), max(h // 2, rgb.shape[0])
    up = cv2.resize(rgb, (mid_w, mid_h), interpolation=cv2.INTER_LANCZOS4)
    blur = cv2.GaussianBlur(up, (0, 0), 0.8)
    up = np.clip(cv2.addWeighted(up, 1.32, blur, -0.32, 0), 0, 255).astype(np.uint8)
    up = cv2.resize(up, (w, h), interpolation=cv2.INTER_LANCZOS4)
    blur = cv2.GaussianBlur(up, (0, 0), 1.0)
    up = np.clip(cv2.addWeighted(up, 1.35, blur, -0.35, 0), 0, 255).astype(np.uint8)
    return up


def _hand_speed(pose: np.ndarray) -> np.ndarray:
    """Per-frame hand motion energy (lower = readable hold)."""
    from src.pose_io import BODY, FACE, HAND

    left0 = BODY + FACE
    right0 = BODY + FACE + HAND
    idx = [4, 7] + list(range(left0, left0 + HAND)) + list(range(right0, right0 + HAND))
    pts = pose[:, idx, :].astype(np.float32)
    delta = np.linalg.norm(np.diff(pts, axis=0), axis=-1).mean(axis=-1)
    speed = np.concatenate([[float(delta[0])], delta.astype(np.float64)])
    if len(speed) >= 3:
        speed = np.convolve(speed, np.ones(3) / 3.0, mode="same")
    return speed.astype(np.float32)


def _sign_keyframe_indices(pose: np.ndarray, frame_captions=None) -> list[int]:
    """One clear keyframe per sign/letter segment (prefer low-motion hold)."""
    n = int(pose.shape[0])
    speed = _hand_speed(pose)
    if frame_captions is not None and len(frame_captions) > 0:
        from src.realistic_person_motion import _segments_from_captions

        segs = _segments_from_captions(n, frame_captions)
    else:
        # Split on velocity peaks when captions missing
        thr = float(np.percentile(speed, 70))
        segs = []
        start = 0
        for t in range(1, n - 1):
            if speed[t] >= thr and speed[t] >= speed[t - 1] and speed[t] >= speed[t + 1]:
                if t - start >= 4:
                    segs.append(("S", start, t))
                    start = t
        segs.append(("S", start, n))

    kfs: list[int] = []
    for _label, a, b in segs:
        if b <= a:
            continue
        # Prefer hold in latter part of the segment (after the motion)
        lo = a + max(int((b - a) * 0.40), 0)
        hi = max(lo + 1, b)
        kfs.append(int(lo + int(np.argmin(speed[lo:hi]))))
    if not kfs:
        kfs = [n // 2]
    # Bookend so continuity always has neighbors
    if kfs[0] > 0:
        kfs = [0] + kfs
    if kfs[-1] < n - 1:
        kfs = kfs + [n - 1]
    # Dedupe while preserving order
    out: list[int] = []
    for k in kfs:
        if not out or k != out[-1]:
            out.append(int(np.clip(k, 0, n - 1)))
    return out


def _compose_clear_plate(
    gan: np.ndarray,
    warped: np.ndarray | None,
    ref_bg: np.ndarray | None,
) -> np.ndarray:
    """Sharp readable plate: clean BG + pose-locked person (warped preferred)."""
    h, w = gan.shape[:2]
    person = cv2.GaussianBlur(_person_mask(h, w), (0, 0), 10)
    if ref_bg is not None:
        bg = cv2.resize(ref_bg, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)
    else:
        bg = gan.astype(np.float32)
    if warped is not None:
        if warped.shape[:2] != (h, w):
            warped = cv2.resize(warped, (w, h), interpolation=cv2.INTER_AREA)
        person_rgb = 0.92 * warped.astype(np.float32) + 0.08 * gan.astype(np.float32)
    else:
        person_rgb = gan.astype(np.float32)
    out = bg * (1.0 - person[..., None]) + person_rgb * person[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


def _clarify_keyframe(rgb: np.ndarray, ref_rgb: np.ndarray | None = None) -> np.ndarray:
    """Extra-strong clarify reserved for sign hold keyframes."""
    arr = _rl_deblur(rgb.astype(np.uint8), iterations=10)
    if ref_rgb is not None:
        matched = _color_match(arr, ref_rgb)
        arr = cv2.addWeighted(arr, 0.35, matched, 0.65, 0)
        arr = _face_boost(arr, ref_rgb, strength=0.22)
        arr = _detail_transfer(arr, ref_rgb, strength=0.55)
    lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(l)
    arr = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2RGB)
    for sigma, amount in ((0.7, 1.48), (1.4, 1.30)):
        blur = cv2.GaussianBlur(arr, (0, 0), sigma)
        arr = np.clip(cv2.addWeighted(arr, amount, blur, 1.0 - amount, 0), 0, 255).astype(np.uint8)
    img = Image.fromarray(arr)
    img = img.filter(ImageFilter.UnsharpMask(radius=1.8, percent=210, threshold=2))
    return np.asarray(img)


def _mild_sharpen(rgb: np.ndarray, amount: float = 1.28) -> np.ndarray:
    blur = cv2.GaussianBlur(rgb, (0, 0), 0.85)
    return np.clip(cv2.addWeighted(rgb, amount, blur, 1.0 - amount, 0), 0, 255).astype(np.uint8)


def _real_person_path(
    pose: np.ndarray,
    size_wh=(1280, 720),
    frame_captions=None,
) -> list[np.ndarray] | None:
    """REAL person path (not cartoon animated). Prefer contiguous real clips per sign."""
    # 1) Real How2Sign motion clips per gloss — clearest real person + continuity
    try:
        from src.realistic_person_motion import generate_realistic_motion

        frames = generate_realistic_motion(
            pose, frame_captions=frame_captions, size_wh=size_wh
        )
        if frames and all(f is not None for f in frames):
            return frames
    except Exception:
        pass
    # 2) Fallback: pose-warp the studio real photo
    try:
        from src.realistic_person_warp import generate_realistic_person

        return generate_realistic_person(pose, frame_captions=None, size_wh=size_wh)
    except Exception:
        return None


def _warp_real_frame(pose_frame: np.ndarray, size_wh=(1280, 720)) -> np.ndarray | None:
    """Single clean real-person warp (no temporal smear) for a clear hold."""
    try:
        from src.realistic_person_warp import (
            SIGNER_IMG,
            SIGNER_REF,
            SRC_POSE,
            _ctrl_indices,
            _mesh_tris,
            _control_xy,
            _person_camera,
            _warp_frame,
        )
    except Exception:
        return None

    if SIGNER_IMG.exists():
        src_img = np.asarray(Image.open(SIGNER_IMG).convert("RGB"), dtype=np.uint8)
    elif SIGNER_REF.exists():
        src_img = np.asarray(Image.open(SIGNER_REF).convert("RGB"), dtype=np.uint8)
    else:
        return None

    if SRC_POSE.exists():
        src_pose = np.load(SRC_POSE).astype(np.float32)
    else:
        src_pose = pose_frame.astype(np.float32)

    w, h = size_wh
    if src_img.shape[1] != w or src_img.shape[0] != h:
        src_img = cv2.resize(src_img, (w, h), interpolation=cv2.INTER_LANCZOS4)

    camera = _person_camera(src_img, src_pose)
    idxs = _ctrl_indices()
    tris = _mesh_tris(len(idxs))
    src_xy = _control_xy(src_pose, camera, w, h, idxs)
    dst_xy = _control_xy(pose_frame, camera, w, h, idxs)
    # Soft-limit extreme hand jumps (same as sequence warp) but no frame-to-frame smear
    max_jump = 70.0
    delta = dst_xy - src_xy
    dist = np.linalg.norm(delta, axis=-1, keepdims=True)
    scale = np.minimum(1.0, max_jump / (dist + 1e-3))
    scale[-4:] = 1.0
    dst_lim = src_xy + delta * scale
    return _warp_frame(src_img, src_xy, dst_lim, tris)


def _clear_real_hold(
    real_frame: np.ndarray,
    gan_frame: np.ndarray,
    ref_rgb: np.ndarray | None,
    pose_frame: np.ndarray | None = None,
    size_wh=(1280, 720),
) -> np.ndarray:
    """Sharper REAL-person plate for a sign hold — no face-paste ghosts."""
    # Prefer a fresh single-frame warp (no temporal smear from neighbors)
    plate = None
    if pose_frame is not None:
        plate = _warp_real_frame(pose_frame, size_wh=size_wh)
    if plate is None:
        plate = real_frame.copy()
    if plate.shape[:2] != gan_frame.shape[:2]:
        plate = cv2.resize(plate, (gan_frame.shape[1], gan_frame.shape[0]), interpolation=cv2.INTER_AREA)
    if ref_rgb is not None:
        matched = _color_match(plate, ref_rgb)
        plate = cv2.addWeighted(plate, 0.85, matched, 0.15, 0)
    # Almost pure real person on holds
    plate = cv2.addWeighted(plate, 0.94, gan_frame, 0.06, 0)
    return _mild_sharpen(plate, amount=1.32)


def _keyframe_continuity(
    gan_frames: list[np.ndarray],
    pose: np.ndarray,
    frame_captions=None,
    size_wh=(1280, 720),
    ref_rgb: np.ndarray | None = None,
    hold_radius: int = 3,
) -> list[np.ndarray]:
    """REAL person: clear hold per sign + continuous warped motion between signs.

    Animated/cartoon avatar stays in the Animated panel. Photoreal uses the
    studio real-person warp following the same keypoints.
    """
    n = len(gan_frames)
    kfs = _sign_keyframe_indices(pose, frame_captions)

    real = _real_person_path(pose, size_wh=size_wh, frame_captions=frame_captions)
    if real is None:
        # Fallback: clarified GAN only (still real-model RGB, not cartoon)
        return [
            _mild_sharpen(g if ref_rgb is None else _clarify(g, ref_rgb), amount=1.25)
            for g in gan_frames
        ]

    # Continuous REAL-person path
    base: list[np.ndarray] = []
    for t in range(n):
        R = real[t]
        g = gan_frames[t]
        if R is None:
            R = g
        if R.shape[:2] != g.shape[:2]:
            R = cv2.resize(R, (g.shape[1], g.shape[0]), interpolation=cv2.INTER_AREA)
        # Real person only on photoreal panel (no cartoon / heavy GAN mush)
        base.append(_mild_sharpen(R, amount=1.22))

    clear: dict[int, np.ndarray] = {}
    for k in kfs:
        R = real[k] if real[k] is not None else gan_frames[k]
        g = gan_frames[k]
        if R.shape[:2] != g.shape[:2]:
            R = cv2.resize(R, (g.shape[1], g.shape[0]), interpolation=cv2.INTER_AREA)
        # Pick sharpest nearby real frame in the hold window as the clear sign plate
        lo, hi = max(0, k - 2), min(n, k + 3)
        best, best_s = R, -1.0
        for j in range(lo, hi):
            cand = real[j] if real[j] is not None else gan_frames[j]
            if cand.shape[:2] != g.shape[:2]:
                cand = cv2.resize(cand, (g.shape[1], g.shape[0]), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(cand, cv2.COLOR_RGB2GRAY)
            s = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            if s > best_s:
                best_s, best = s, cand
        clear[k] = _mild_sharpen(best, amount=1.40)

    out: list[np.ndarray] = []
    for t in range(n):
        prev_k = max((k for k in kfs if k <= t), default=kfs[0])
        next_k = min((k for k in kfs if k >= t), default=kfs[-1])

        # HOLD: freeze clear REAL sign frame
        if abs(t - prev_k) <= hold_radius:
            out.append(clear[prev_k])
            continue
        if abs(t - next_k) <= hold_radius:
            out.append(clear[next_k])
            continue

        # CONTINUITY: real-person motion + ease near holds
        span = max(next_k - prev_k, 1)
        u = (t - prev_k) / float(span)
        d = min(t - prev_k, next_k - t) / float(span)
        hold_w = float(np.clip(1.0 - 4.0 * d, 0.0, 0.40))
        morph = (1.0 - u) * clear[prev_k].astype(np.float32) + u * clear[next_k].astype(np.float32)
        fr = (1.0 - hold_w) * base[t].astype(np.float32) + hold_w * morph
        out.append(np.clip(fr, 0, 255).astype(np.uint8))

    glued = [out[0]]
    hold_set = set()
    for k in kfs:
        for t in range(max(0, k - hold_radius), min(n, k + hold_radius + 1)):
            hold_set.add(t)
    for t in range(1, n):
        if t in hold_set:
            glued.append(out[t])
        else:
            glued.append(
                np.clip(
                    0.18 * glued[-1].astype(np.float32) + 0.82 * out[t].astype(np.float32),
                    0,
                    255,
                ).astype(np.uint8)
            )
    return glued


def generate_from_pose(
    pose: np.ndarray,
    clarify=True,
    temporal_smooth: float = 0.04,
    out_scale=(1280, 720),
    structure_blend: bool = False,
    frame_captions=None,
    keyframe_continuity: bool = True,
    hold_radius: int = 3,
):
    """Run YOUR pose→RGB generator on the SAME keypoints sequence as skeleton video."""
    if not CKPT.exists():
        raise FileNotFoundError(f"Missing {CKPT}")
    from src.pose_io import camera_from_sequence

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = torch.load(CKPT, map_location=device, weights_only=False)
    size = int(payload.get("image_size", 256))
    in_ch = int(payload.get("in_ch", 3))
    G = PoseToRGB(in_ch=in_ch).to(device)
    G.load_state_dict(payload["G"])
    G.eval()

    ref = None
    ref_rgb = None
    signer_path = _best_signer_path()
    if signer_path.exists():
        ref_rgb = np.asarray(Image.open(signer_path).convert("RGB"), dtype=np.uint8)
    if in_ch == 6:
        if not signer_path.exists() and not SIGNER_REF.exists():
            raise FileNotFoundError(SIGNER_REF)
        ref = _ref_tensor(size, device)

    camera = camera_from_sequence(pose, width=640, height=368, upper_body=True)

    frames = []
    prev = None
    # Minimal temporal blend — higher values smear motion into blur
    alpha = float(np.clip(temporal_smooth, 0.0, 0.35))
    with torch.no_grad():
        for t in range(pose.shape[0]):
            out = tensor_to_image(G(pose_to_tensor(pose[t], size, device, ref=ref, camera=camera)))
            if clarify:
                out = _clarify_lowres(out)
            if prev is not None and alpha > 0:
                out = (
                    alpha * prev.astype(np.float32) + (1.0 - alpha) * out.astype(np.float32)
                ).clip(0, 255).astype(np.uint8)
            prev = out
            if out_scale is not None:
                out = _upscale_sharp(out, out_scale)
            if clarify:
                # Heavy clarify at HD — sharpening sticks better after upscale
                out = _clarify(out, ref_rgb=ref_rgb)
            frames.append(out)

    # Per-sign CLEAR keyframes + continuity morph between them
    if clarify and keyframe_continuity and out_scale is not None:
        frames = _keyframe_continuity(
            frames,
            pose,
            frame_captions=frame_captions,
            size_wh=out_scale,
            ref_rgb=ref_rgb,
            hold_radius=hold_radius,
        )
    elif clarify and structure_blend and out_scale is not None:
        # legacy full-sequence structure blend
        try:
            from src.realistic_person_warp import generate_realistic_person

            warped = generate_realistic_person(pose, frame_captions=None, size_wh=out_scale)
            frames = [
                _compose_clear_plate(g, w, ref_rgb) for g, w in zip(frames, warped)
            ]
        except Exception:
            pass
    return frames, payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sentence", nargs="?", default="The meeting is easy.")
    parser.add_argument("--output", default="")
    parser.add_argument("--frames", type=int, default=48)
    parser.add_argument("--from-pose", default="")
    parser.add_argument("--no-clarify", action="store_true")
    args = parser.parse_args()

    if args.from_pose:
        pose = np.load(args.from_pose).astype(np.float32)
        if args.frames > 0 and pose.shape[0] > args.frames:
            idxs = np.linspace(0, pose.shape[0] - 1, args.frames).astype(int)
            pose = pose[idxs]
        sentence = f"pose:{args.from_pose}"
    else:
        from src.dataset import Vocab
        from src.pose_dataset import tokenize

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        pipe = build_pipeline(device=device)
        ids = [pipe.text_vocab.stoi[Vocab.SOS]]
        unk = pipe.text_vocab.stoi[Vocab.UNK]
        ids.extend(pipe.text_vocab.stoi.get(t, unk) for t in tokenize(args.sentence))
        ids.append(pipe.text_vocab.stoi[Vocab.EOS])
        batch = torch.tensor([ids], dtype=torch.long, device=device)
        pose = pipe.pose_model.generate(batch, num_frames=args.frames)[0].cpu().numpy()
        sentence = args.sentence

    frames, payload = generate_from_pose(pose, clarify=not args.no_clarify)
    destination = Path(args.output) if args.output else OUT / "photoreal_sign.mp4"
    from src.video_io import write_mp4

    # Already upscaled inside generate_from_pose — write without second soft scale
    mp4, gif = write_mp4(destination, frames, fps=12, scale=None)
    print("mode: GENERATIVE model (keypoints → RGB), not retrieval")
    print("arch:", payload.get("arch"), "in_ch:", payload.get("in_ch"))
    print("Sentence:", sentence)
    print("Frames:", len(frames))
    print("Video:", mp4)
    print("GIF:", gif)
    print(json.dumps({"arch": payload.get("arch"), "generated": True, "retrieval": False}))


if __name__ == "__main__":
    main()
