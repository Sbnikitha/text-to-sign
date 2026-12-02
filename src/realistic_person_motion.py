"""Real-person photoreal with MOTION: play consecutive How2Sign frames per sign.

Nearest-frame retrieval froze on one pose. Here each gloss segment (FS letter or
lexical sign) picks a best-matching clip, then plays a contiguous stretch of
REAL video — so you see an actual person moving through each sign.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.pose_io import BODY, FACE, HAND

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "assets" / "signer" / "pose_index.npz"


def _font(size: int):
    for p in (r"C:\Windows\Fonts\arialbd.ttf", r"C:\Windows\Fonts\arial.ttf"):
        try:
            return ImageFont.truetype(p, size)
        except Exception:
            continue
    return ImageFont.load_default()


def _hand_weighted(pose_frame: np.ndarray) -> np.ndarray:
    w = np.ones((pose_frame.shape[0],), dtype=np.float32)
    for i in (4, 7):
        w[i] = 3.0
    left0 = BODY + FACE
    right0 = BODY + FACE + HAND
    w[left0 : left0 + HAND] = 4.0
    w[right0 : right0 + HAND] = 4.0
    w[BODY : BODY + FACE] = 0.25
    return (pose_frame.astype(np.float32) * w[:, None]).reshape(-1)


def _load_index():
    data = np.load(INDEX, allow_pickle=False)
    feats = data["feats"].astype(np.float32)
    sharp = data["sharp"].astype(np.float32) if "sharp" in data.files else np.ones(len(feats), np.float32)
    meta = json.loads(str(data["meta"]))
    norms = np.linalg.norm(feats, axis=1, keepdims=True) + 1e-6
    feats = feats / norms
    s = (sharp - sharp.min()) / (sharp.max() - sharp.min() + 1e-6)
    return feats, s.astype(np.float32), meta


def _segment_key(caption: str) -> str:
    """Collapse FS letter frames into one word; keep each lexical sign separate."""
    t = (caption or "").strip()
    if not t:
        return "IDLE"
    if t.startswith("->"):
        t = t[2:].strip()
    if "SIGN:" in t:
        return "SIGN:" + t.split("SIGN:", 1)[1].strip().split()[0]
    # NIKITHA [N] (1/7) → FS:NIKITHA
    word = t.split("[", 1)[0].strip() or t.split()[0]
    if word:
        return "FS:" + word.split()[0].upper()
    return t


def _segments_from_captions(n: int, frame_captions):
    """Group frames into motion chunks (one FS word, one lexical sign, …)."""
    if frame_captions is None or len(frame_captions) == 0:
        return [("SIGN", 0, n)]
    segs = []
    cur = _segment_key(str(frame_captions[0]))
    start = 0
    for t in range(1, n):
        lab = _segment_key(str(frame_captions[t]) if t < len(frame_captions) else cur)
        if lab != cur:
            segs.append((cur, start, t))
            cur = lab
            start = t
    segs.append((cur, start, n))
    return segs


def _best_index(feats, sharp, query_pose: np.ndarray, avoid: set | None = None):
    q = _hand_weighted(query_pose)
    q = q / (np.linalg.norm(q) + 1e-6)
    sims = feats @ q
    scores = sims + 0.12 * sharp
    if avoid:
        for i in avoid:
            if 0 <= i < len(scores):
                scores[i] = -1e9
    return int(np.argmax(scores)), float(sims[int(np.argmax(scores))])


def _read_clip_frames(video: Path, t0: int, count: int) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(video))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    out = []
    # Prefer forward playback; if near end, start earlier so we get motion
    t0 = int(np.clip(t0, 0, max(n - 2, 0)))
    if t0 + count > n:
        t0 = max(0, n - count)
    cap.set(cv2.CAP_PROP_POS_FRAMES, t0)
    for _ in range(count):
        ok, frame = cap.read()
        if not ok or frame is None:
            # loop within clip if short
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(t0, 0))
            ok, frame = cap.read()
            if not ok or frame is None:
                break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        blur = cv2.GaussianBlur(rgb, (0, 0), 1.0)
        rgb = np.clip(cv2.addWeighted(rgb, 1.35, blur, -0.35, 0), 0, 255).astype(np.uint8)
        out.append(rgb)
    cap.release()
    # pad by repeating last if clip shorter than needed
    while out and len(out) < count:
        out.append(out[-1].copy())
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
    if "[" in text and "]" in text:
        try:
            letter = text.split("[", 1)[1].split("]", 1)[0].strip()[:1]
        except Exception:
            letter = ""
        if letter:
            draw.rectangle(
                [w - 110, 14, w - 14, 110],
                fill=(10, 40, 20),
                outline=(255, 210, 60),
                width=3,
            )
            draw.text((w - 88, 28), letter.upper(), fill=(255, 210, 60), font=_font(52))
    return np.asarray(img, dtype=np.uint8)


def generate_realistic_motion(
    pose: np.ndarray,
    frame_captions=None,
    size_wh=(1280, 720),
):
    """Real signer video with per-sign contiguous motion."""
    if not INDEX.exists():
        raise FileNotFoundError(f"Missing {INDEX}")
    feats, sharp, meta = _load_index()
    n = pose.shape[0]
    segs = _segments_from_captions(n, frame_captions)
    w, h = size_wh

    frames: list[np.ndarray | None] = [None] * n
    used_starts: set[int] = set()
    prev_video = None

    for label, a, b in segs:
        length = max(b - a, 1)
        mid = a + length // 2
        # query = mean pose over segment (more stable than single frame)
        qpose = pose[a:b].mean(axis=0)
        # try a few alternatives so consecutive segments aren't the same freeze
        avoid = set(used_starts)
        best_i, best_sim = _best_index(feats, sharp, qpose, avoid=avoid)
        # if still same video as previous and segment is a new sign, nudge
        m = meta[best_i]
        video = Path(m["video"])
        t0 = int(m["t"])
        if prev_video is not None and str(video) == prev_video and "SIGN" in label:
            best_i, _ = _best_index(feats, sharp, qpose, avoid=avoid | {best_i})
            m = meta[best_i]
            video = Path(m["video"])
            t0 = int(m["t"])

        used_starts.add(best_i)
        prev_video = str(video)

        clip = _read_clip_frames(video, t0, length)
        if not clip:
            continue
        for i, rgb in enumerate(clip):
            if rgb.shape[1] != w or rgb.shape[0] != h:
                rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
            text = ""
            if frame_captions is not None and a + i < len(frame_captions):
                text = str(frame_captions[a + i])
            elif label:
                text = label
            frames[a + i] = _caption(rgb, text)

    # fill any gaps + light crossfade at segment boundaries
    last = None
    for t in range(n):
        if frames[t] is None:
            frames[t] = last.copy() if last is not None else np.zeros((h, w, 3), np.uint8)
        last = frames[t]

    # short crossfade across segment boundaries for less hard cuts
    for _, a, b in segs[1:]:
        fade = min(4, a, n - a)
        for k in range(fade):
            alpha = (k + 1) / (fade + 1)
            i0 = a - fade + k
            if i0 < 0:
                continue
            frames[i0] = (
                (1 - alpha) * frames[i0].astype(np.float32)
                + alpha * frames[a].astype(np.float32)
            ).clip(0, 255).astype(np.uint8)

    return frames
