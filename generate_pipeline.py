"""Generate a sign video from an English sentence (all models)."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.pipeline import OUTPUT_DIR, build_pipeline


def main():
    parser = argparse.ArgumentParser(description="Text to sign video (full pipeline).")
    parser.add_argument("sentence", nargs="?", default="The meeting is easy.")
    parser.add_argument("--output", default="")
    parser.add_argument("--frames", type=int, default=0)
    parser.add_argument(
        "--style",
        choices=["skeleton", "heatmap", "photoreal"],
        default="skeleton",
        help="skeleton=bone avatar; heatmap=soft filled limbs; photoreal=pose→RGB",
    )
    parser.add_argument("--no-spell", action="store_true")
    args = parser.parse_args()
    pipe = build_pipeline()
    destination = Path(args.output) if args.output else OUTPUT_DIR / "pipeline_sign.mp4"
    result = pipe.generate(
        args.sentence,
        output_path=destination,
        num_frames=args.frames or None,
        spell_oov=not args.no_spell,
        style=args.style,
    )
    print("Sentence:", result["sentence"])
    print("Gloss:", result["gloss"])
    print("OOV spelled:", result["oov"])
    print("Fingerspell model:", result["fingerspell_ckpt"])
    print("Gloss model:", result["gloss_ckpt"])
    print("Style:", result["style"])
    print("Frames:", result["frames"])
    print("Video:", result["video"])


if __name__ == "__main__":
    main()
