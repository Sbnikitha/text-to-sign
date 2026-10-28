"""Generate a How2Sign validation signer video from an English sentence."""

import argparse
from pathlib import Path

from src.text_to_sign_how2sign import OUTPUT_DIR, build

DEFAULT = "We're going to work on a arm drill that will help you have graceful hand movements in front of you."


def main():
    parser = argparse.ArgumentParser(description="Text to a How2Sign validation signer video.")
    parser.add_argument("sentence", nargs="?", default=DEFAULT)
    parser.add_argument("--output", default="")
    args = parser.parse_args()
    model = build()
    destination = Path(args.output) if args.output else OUTPUT_DIR / "how2sign_generated.mp4"
    result = model.write(args.sentence, destination)
    print("Indexed signer videos:", len(model.examples))
    print("Query:", result["query"])
    print("Matched sentence:", result["matched_sentence"])
    print("Score:", round(result["score"], 3))
    print("Source clip:", result["video"])
    print("Generated video:", result["output"])


if __name__ == "__main__":
    main()
