"""Pick one How2Sign front-view signer and save a locked reference appearance frame."""

from __future__ import annotations

import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.rgb_pose_dataset import _read_rgb_frame  # noqa: E402

PAT = re.compile(r"^(?P<vid>.+)_(?P<utt>\d+)-\d+-rgb_front$")
OUT_DIR = ROOT / "assets" / "signer"
REF_IMG = OUT_DIR / "signer_ref.png"
META = OUT_DIR / "signer_meta.json"
LIST = OUT_DIR / "signer_clips.txt"


def video_id(name: str) -> str | None:
    m = PAT.match(name)
    return m.group("vid") if m else None


def main(preferred: str = ""):
    index = ROOT / "Dataset/How2sign/packed/train_index.csv"
    rgb_dir = ROOT / "Dataset/How2sign/train_rgb_front"
    by_vid = defaultdict(list)
    with index.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            name = row["sentence_name"]
            vid = video_id(name)
            if not vid:
                continue
            pose = ROOT / row["path"]
            video = rgb_dir / f"{name}.mp4"
            if pose.exists() and video.exists():
                by_vid[vid].append(row)

    counts = Counter({k: len(v) for k, v in by_vid.items()})
    if preferred and preferred in by_vid:
        best = preferred
    else:
        best = counts.most_common(1)[0][0]
    rows = by_vid[best]
    print(f"selected signer={best} clips={len(rows)}", flush=True)

    # Reference: early frame of a mid-length clip (more likely neutral)
    rows_sorted = sorted(rows, key=lambda r: int(r.get("frames", 50)))
    row = rows_sorted[len(rows_sorted) // 2]
    name = row["sentence_name"]
    video = rgb_dir / f"{name}.mp4"
    # take ~20% into clip so person is usually settled
    frame = _read_rgb_frame(video, 0.2)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    Image.fromarray(frame).resize((512, 512), Image.BILINEAR).save(REF_IMG)
    LIST.write_text("\n".join(r["sentence_name"] for r in rows) + "\n", encoding="utf-8")
    META.write_text(
        json.dumps(
            {
                "video_id": best,
                "n_clips": len(rows),
                "reference_clip": name,
                "reference_image": str(REF_IMG.relative_to(ROOT)),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("ref:", REF_IMG, flush=True)
    print("meta:", META, flush=True)


if __name__ == "__main__":
    pref = sys.argv[1] if len(sys.argv) > 1 else ""
    main(pref)
