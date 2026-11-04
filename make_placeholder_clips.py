"""Create labeled placeholder MP4s so the composition path can be viewed.

These clips are for pipeline visualization. Replace them with reviewed
ASL recordings before reporting sign quality.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.template_data import all_pairs


def gloss_tokens():
    tokens = set()
    for pair in all_pairs():
        tokens.update(pair["gloss"].split())
    return sorted(tokens)


def write_clip(path, label):
    import imageio.v2 as imageio

    font, small = _fonts()
    frames = []
    for _ in range(16):
        image = Image.new("RGB", (640, 368), (15, 23, 42))
        draw = ImageDraw.Draw(image)
        draw.rectangle((24, 24, 616, 344), outline=(20, 184, 166), width=4)
        draw.text((320, 150), label, fill=(255, 255, 255), font=font, anchor="mm")
        draw.text((320, 220), "PLACEHOLDER CLIP", fill=(148, 163, 184), font=small, anchor="mm")
        frames.append(np.asarray(image))
    imageio.mimwrite(path, frames, fps=8)


def _fonts():
    candidates = [
        Path(r"C:\Windows\Fonts\arial.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return ImageFont.truetype(str(candidate), 48), ImageFont.truetype(str(candidate), 22)
    default = ImageFont.load_default()
    return default, default


def main():
    parser = argparse.ArgumentParser(description="Write one labeled placeholder MP4 per gloss token.")
    parser.add_argument("--clips", required=True, help="Directory that receives TOKEN.mp4 files.")
    args = parser.parse_args()
    destination = Path(args.clips)
    destination.mkdir(parents=True, exist_ok=True)
    tokens = gloss_tokens()
    for token in tokens:
        write_clip(destination / f"{token}.mp4", token)
    print(f"Wrote {len(tokens)} placeholder clips to {destination}")


if __name__ == "__main__":
    main()
