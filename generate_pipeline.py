"""Generate a skeleton signer video from an English sentence."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.pipeline import OUTPUT_DIR, build_pipeline


def main():
    parser = argparse.ArgumentParser(description="Text to skeleton sign video.")
    parser.add_argument("sentence", nargs="?", default="The meeting is easy.")
    parser.add_argument("--output", default="")
    parser.add_argument("--frames", type=int, default=0)
    args = parser.parse_args()
    pipe = build_pipeline()
    destination = Path(args.output) if args.output else OUTPUT_DIR / "pipeline_sign.mp4"
    result = pipe.generate(
        args.sentence,
        output_path=destination,
        num_frames=args.frames or None,
    )
    print("Sentence:", result["sentence"])
    print("Gloss:", result["gloss"])
    print("OOV spelled:", result["oov"])
    print("Frames:", result["frames"])
    print("Video:", result["video"])


if __name__ == "__main__":
    main()
