"""Turn one approved English sentence into a signer video.

Text becomes an ASL gloss, then each gloss token is shown as the same style
of signer, framed from the waist up. The clips play in gloss order.
"""

import argparse
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.clip_composer import compose_clips
from src.text_rules import gloss_to_text, rule_based_gloss

ROOT = Path(__file__).resolve().parent
ASSETS = Path(r"C:\Users\ADS-Research-001\.cursor\projects\c-Users-ADS-Research-001-Desktop-LipSign\assets")
WIDTH = 640
HEIGHT = 368
FPS = 8
FRAMES_PER_SIGN = 16
POSES = {
    "MEETING": ASSETS / "signer_frame_meeting.jpg",
    "EASY": ASSETS / "signer_frame_easy.jpg",
}


def sign_video(sentence, output_path=None):
    """Create a text-to-sign video. Returns the gloss and the video path."""
    gloss = rule_based_gloss(sentence)
    if not gloss:
        raise ValueError(f"That sentence is outside the six approved templates: {sentence}")

    clips = ROOT / "data" / "sign_clips"
    clips.mkdir(parents=True, exist_ok=True)
    for token in gloss:
        _write_clip(clips / f"{token}.mp4", token, sentence)

    destination = Path(output_path) if output_path else ROOT / "outputs" / "text_to_sign.mp4"
    missing = compose_clips(gloss, clips, destination)
    if missing:
        raise RuntimeError(f"Missing signer clips: {missing}")
    return gloss, destination


def _write_clip(path, token, sentence):
    frame = _frame(token, sentence)
    frames = [frame for _ in range(FRAMES_PER_SIGN)]
    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(path, frames, fps=FPS)


def _frame(token, sentence):
    pose = POSES.get(token, POSES["MEETING"])
    image = Image.open(pose).convert("RGB").resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(image)
    _, gloss_font, small_font = _fonts()
    draw.rectangle((0, 0, WIDTH, 36), fill=(15, 23, 42))
    draw.rectangle((0, HEIGHT - 40, WIDTH, HEIGHT), fill=(15, 23, 42))
    draw.text((WIDTH / 2, 18), sentence, fill=(226, 232, 240), font=small_font, anchor="mm")
    draw.text((WIDTH / 2, HEIGHT - 20), token, fill=(255, 255, 255), font=gloss_font, anchor="mm")
    return np.asarray(image)


def _fonts():
    candidates = [
        Path(r"C:\Windows\Fonts\arial.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return (
                ImageFont.truetype(str(candidate), 28),
                ImageFont.truetype(str(candidate), 22),
                ImageFont.truetype(str(candidate), 18),
            )
    default = ImageFont.load_default()
    return default, default, default


def main():
    parser = argparse.ArgumentParser(description="Create a text-to-sign video for one approved sentence.")
    parser.add_argument("sentence", nargs="?", default="The meeting is easy.")
    parser.add_argument("--output", default="")
    args = parser.parse_args()
    gloss, video = sign_video(args.sentence, args.output or None)
    print("English:", args.sentence)
    print("Gloss:", gloss_to_text(gloss))
    print("Video:", video)


if __name__ == "__main__":
    main()
