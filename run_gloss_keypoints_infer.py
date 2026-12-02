"""Quick inference: gloss + keypoints only (no photoreal)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.pipeline import build_pipeline

OUT = ROOT / "outputs" / "inference_ui"
OUT.mkdir(parents=True, exist_ok=True)

SENTENCES = [
    "The meeting is easy.",
    "Where is the library?",
    "I need help.",
    "I cannot hear.",
    "The homework is due Monday.",
    "Can you repeat that?",
    "Hello my name is Sam.",
]


def main():
    sentences = sys.argv[1:] or SENTENCES
    pipe = build_pipeline()
    print(f"device={pipe.device}  gloss_ckpt={pipe.gloss_model is not None}  pose_ckpt={pipe.pose_model is not None}")
    print("---")
    for i, sentence in enumerate(sentences, 1):
        stem = f"gk_{i:02d}"
        path = OUT / f"{stem}_keypoints.mp4"
        result = pipe.generate(
            sentence,
            output_path=path,
            num_frames=64,
            spell_oov=True,
            style="skeleton",
        )
        gloss = result["gloss"]
        if isinstance(gloss, list):
            gloss = " ".join(gloss)
        print(f"[{i}] {sentence}")
        print(f"    gloss: {gloss}")
        print(f"    video: {result['video']}")
        print(f"    frames={result['frames']}  oov={result['oov']}")
    print("---")
    print(f"videos in: {OUT}")


if __name__ == "__main__":
    main()
