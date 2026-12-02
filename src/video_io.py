"""Robust video write helpers (Windows-player-friendly H.264)."""

from __future__ import annotations

from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image


def _even(x: int) -> int:
    return x if x % 2 == 0 else x + 1


def write_mp4(path, frames, fps=12, scale=None):
    """Write RGB uint8 frames with libx264 + yuv420p so Windows players show them."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not frames:
        raise ValueError("no frames")

    cleaned = []
    for fr in frames:
        img = Image.fromarray(np.asarray(fr, dtype=np.uint8))
        if scale is not None:
            w, h = scale
            img = img.resize((_even(w), _even(h)), Image.LANCZOS)
        else:
            w, h = img.size
            if w % 2 or h % 2:
                img = img.resize((_even(w), _even(h)), Image.LANCZOS)
        cleaned.append(np.asarray(img))

    # Prefer ffmpeg writer with explicit player-safe flags
    try:
        writer = imageio.get_writer(
            path,
            fps=fps,
            codec="libx264",
            format="FFMPEG",
            pixelformat="yuv420p",
            ffmpeg_params=["-crf", "17", "-preset", "fast", "-movflags", "+faststart"],
            macro_block_size=1,
        )
        for fr in cleaned:
            writer.append_data(fr)
        writer.close()
    except Exception:
        imageio.mimsave(path, cleaned, fps=fps)

    # GIF preview (larger so hands remain readable)
    gif = path.with_suffix(".gif")
    step = max(1, len(cleaned) // 48)
    gw, gh = cleaned[0].shape[1], cleaned[0].shape[0]
    # keep aspect; cap width at 640
    if gw > 640:
        gh = int(round(gh * (640 / gw)))
        gw = 640
        gh = gh if gh % 2 == 0 else gh + 1
    gif_frames = [
        np.asarray(Image.fromarray(fr).resize((gw, gh), Image.LANCZOS))
        for fr in cleaned[::step]
    ]
    imageio.mimsave(gif, gif_frames, fps=min(fps, 10), loop=0)
    return path, gif
