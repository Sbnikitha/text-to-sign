"""Create a tiny packed pose set so smoke training can run before How2Sign finishes downloading.

Uses procedural body motion driven by sentence length. Not real ASL.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd

import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.fingerspell import letter_pose, spell_word
from src.pose_io import NUM_POINTS
PACKED = ROOT / "Dataset" / "How2sign" / "packed"


def _wave_pose(frames: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = letter_pose("A", hold_frames=1)[0]
    out = np.repeat(base[None], frames, axis=0)
    t = np.linspace(0, 2 * np.pi, frames, dtype=np.float32)
    # Move right wrist / hand in a small arc
    out[:, 4, 0] += 0.15 * np.sin(t)
    out[:, 4, 1] += 0.08 * np.cos(t)
    right0 = 25 + 70 + 21
    out[:, right0 : right0 + 21, 0] += 0.15 * np.sin(t)[:, None]
    out[:, right0 : right0 + 21, 1] += 0.08 * np.cos(t)[:, None]
    out += rng.normal(0, 0.01, size=out.shape).astype(np.float32)
    return out.astype(np.float32)


def write_split(rows, split: str) -> int:
    out_dir = PACKED / split
    out_dir.mkdir(parents=True, exist_ok=True)
    index_rows = []
    for i, row in enumerate(rows):
        name = f"synth_{split}_{i:04d}"
        sentence = row["sentence"]
        frames = int(np.clip(12 + 4 * len(sentence.split()), 24, 96))
        if any(ch.isupper() for ch in sentence) and len(sentence.split()) == 1:
            pose = spell_word(sentence)
        else:
            pose = _wave_pose(frames, seed=i + (0 if split == "train" else 10_000))
        path = out_dir / f"{name}.npy"
        np.save(path, pose)
        index_rows.append(
            {
                "sentence_name": name,
                "sentence": sentence,
                "frames": int(pose.shape[0]),
                "path": str(path.relative_to(ROOT)).replace("\\", "/"),
            }
        )
    index_path = PACKED / f"{split}_index.csv"
    with index_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["sentence_name", "sentence", "frames", "path"]
        )
        writer.writeheader()
        writer.writerows(index_rows)
    print(f"synthetic {split}: {len(index_rows)} -> {index_path}")
    return len(index_rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=int, default=100)
    parser.add_argument("--val", type=int, default=20)
    args = parser.parse_args()

    pairs = ROOT / "data" / "processed" / "template_pairs.csv"
    if pairs.exists():
        frame = pd.read_csv(pairs)
        sentences = frame["text"].astype(str).tolist()
    else:
        sentences = [
            "The meeting is easy.",
            "Where is the library?",
            "I need water.",
            "Can you repeat that?",
        ] * 50

    # Prefer How2Sign val CSV sentences if present
    how2 = ROOT / "Dataset" / "How2sign" / "how2sign_realigned_val.csv"
    if how2.exists():
        h = pd.read_csv(how2, sep="\t")
        if "SENTENCE" in h.columns:
            sentences = h["SENTENCE"].astype(str).tolist() + sentences

    train_rows = [{"sentence": s} for s in sentences[: args.train]]
    val_rows = [{"sentence": s} for s in sentences[args.train : args.train + args.val]]
    if len(val_rows) < args.val:
        val_rows = [{"sentence": s} for s in sentences[: args.val]]
    write_split(train_rows, "train")
    write_split(val_rows, "val")
    assert NUM_POINTS == 137


if __name__ == "__main__":
    main()
