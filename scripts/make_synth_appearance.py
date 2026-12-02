"""Synthetic appearance board (NOT a real video frame) — colors for generative lock."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "signer" / "signer_ref.png"  # used as generative color prior
PREVIEW = ROOT / "outputs" / "debug_match" / "synth_appearance.png"


def main():
    # Flat, clear palette: green screen + one human (skin + pink shirt + dark pants)
    w = h = 512
    img = Image.new("RGB", (w, h), (46, 160, 70))  # green bg
    d = ImageDraw.Draw(img)

    # torso (pink shirt)
    d.rounded_rectangle([170, 200, 340, 420], radius=30, fill=(220, 70, 140))
    # head (skin)
    d.ellipse([210, 90, 300, 200], fill=(220, 175, 145))
    # hair
    d.ellipse([205, 80, 305, 150], fill=(90, 55, 35))
    # neck
    d.rectangle([240, 185, 270, 215], fill=(220, 175, 145))
    # arms (pink sleeves)
    d.rounded_rectangle([110, 230, 180, 360], radius=20, fill=(220, 70, 140))
    d.rounded_rectangle([330, 230, 400, 360], radius=20, fill=(220, 70, 140))
    # hands (skin)
    d.ellipse([115, 350, 175, 410], fill=(220, 175, 145))
    d.ellipse([335, 350, 395, 410], fill=(220, 175, 145))
    # pants
    d.rounded_rectangle([190, 410, 320, 500], radius=15, fill=(40, 50, 45))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    img.save(OUT)
    PREVIEW.parent.mkdir(parents=True, exist_ok=True)
    img.save(PREVIEW)
    print("wrote synthetic appearance (not real video):", OUT)


if __name__ == "__main__":
    main()
