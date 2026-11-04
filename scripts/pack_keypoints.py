"""Pack How2Sign OpenPose JSON clips into normalized (T, 137, 2) .npy files."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pose_io import find_openpose_json_dir, load_clip_json_dir, normalize_pose
DATA = ROOT / "Dataset" / "How2sign"


def _csv_path(split: str) -> Path:
    return DATA / f"how2sign_realigned_{split}.csv"


def _kp_root(split: str) -> Path:
    return DATA / f"{split}_2D_keypoints"


def _packed_dir(split: str) -> Path:
    return DATA / "packed" / split


def load_sentence_rows(split: str):
    path = _csv_path(split)
    rows = []
    with path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            rows.append(
                {
                    "sentence_name": row["SENTENCE_NAME"].strip(),
                    "sentence": row["SENTENCE"].strip(),
                }
            )
    return rows


def pack_split(split: str, limit: int | None = None) -> int:
    rows = load_sentence_rows(split)
    if limit is not None:
        rows = rows[:limit]
    kp_root = _kp_root(split)
    if not kp_root.exists():
        raise FileNotFoundError(f"Missing keypoints folder: {kp_root}")
    out_dir = _packed_dir(split)
    out_dir.mkdir(parents=True, exist_ok=True)
    index_path = DATA / "packed" / f"{split}_index.csv"
    written = []
    for i, row in enumerate(rows):
        name = row["sentence_name"]
        out_npy = out_dir / f"{name}.npy"
        if out_npy.exists():
            pose = np.load(out_npy)
            written.append(
                {
                    "sentence_name": name,
                    "sentence": row["sentence"],
                    "frames": int(pose.shape[0]),
                    "path": str(out_npy.relative_to(ROOT)).replace("\\", "/"),
                }
            )
            continue
        json_dir = find_openpose_json_dir(kp_root, name)
        if json_dir is None:
            print(f"[{i+1}/{len(rows)}] missing JSON for {name}")
            continue
        try:
            pose = normalize_pose(load_clip_json_dir(json_dir))
        except Exception as exc:  # noqa: BLE001
            print(f"[{i+1}/{len(rows)}] fail {name}: {exc}")
            continue
        np.save(out_npy, pose.astype(np.float32))
        written.append(
            {
                "sentence_name": name,
                "sentence": row["sentence"],
                "frames": int(pose.shape[0]),
                "path": str(out_npy.relative_to(ROOT)).replace("\\", "/"),
            }
        )
        if (i + 1) % 25 == 0 or i == 0:
            print(f"[{i+1}/{len(rows)}] packed {name} T={pose.shape[0]}")

    index_path.parent.mkdir(parents=True, exist_ok=True)
    with index_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["sentence_name", "sentence", "frames", "path"]
        )
        writer.writeheader()
        writer.writerows(written)
    print(f"{split}: wrote {len(written)} clips -> {index_path}")
    return len(written)


def main() -> None:
    parser = argparse.ArgumentParser(description="Pack How2Sign keypoints to npy.")
    parser.add_argument("--split", choices=["train", "val", "test", "all"], default="val")
    parser.add_argument("--limit", type=int, default=0, help="0 means all rows")
    args = parser.parse_args()
    splits = ["train", "val", "test"] if args.split == "all" else [args.split]
    limit = args.limit if args.limit > 0 else None
    for split in splits:
        pack_split(split, limit=limit)


if __name__ == "__main__":
    main()
