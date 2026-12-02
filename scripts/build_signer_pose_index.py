"""Index locked-signer poses + hand sharpness for clear retrieval."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pose_io import BODY, FACE, HAND  # noqa: E402

SIGNER_CLIPS = ROOT / "assets" / "signer" / "signer_clips.txt"
OUT = ROOT / "assets" / "signer" / "pose_index.npz"


def _hand_weighted(pose_frame: np.ndarray) -> np.ndarray:
    """Weight hand/wrist joints higher so retrieval matches hands."""
    flat = pose_frame.reshape(-1).astype(np.float32)
    flat = np.nan_to_num(flat, nan=0.0)
    w = np.ones((pose_frame.shape[0],), dtype=np.float32)
    # body wrists
    for i in (4, 7):
        if i < BODY:
            w[i] = 3.0
    # both hands
    left0 = BODY + FACE
    right0 = BODY + FACE + HAND
    w[left0 : left0 + HAND] = 4.0
    w[right0 : right0 + HAND] = 4.0
    # face less important for matching
    w[BODY : BODY + FACE] = 0.25
    weighted = pose_frame * w[:, None]
    return weighted.reshape(-1).astype(np.float32)


def _sharpness(frame_bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    # focus on lower-center where hands usually are
    crop = gray[h // 3 : (2 * h) // 3, w // 4 : (3 * w) // 4]
    return float(cv2.Laplacian(crop, cv2.CV_64F).var())


def main():
    names = [ln.strip() for ln in SIGNER_CLIPS.read_text(encoding="utf-8").splitlines() if ln.strip()]
    with (ROOT / "Dataset/How2sign/packed/train_index.csv").open(encoding="utf-8") as handle:
        rows = {r["sentence_name"]: r for r in csv.DictReader(handle)}

    feats = []
    sharp = []
    meta = []
    for name in names:
        row = rows.get(name)
        if not row:
            continue
        pose = np.load(ROOT / row["path"]).astype(np.float32)
        video = ROOT / "Dataset/How2sign/train_rgb_front" / f"{name}.mp4"
        if not video.exists():
            continue
        cap = cv2.VideoCapture(str(video))
        n_vid = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or pose.shape[0]
        for t in range(0, pose.shape[0], 2):
            cap.set(cv2.CAP_PROP_POS_FRAMES, min(t, max(n_vid - 1, 0)))
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            # skip very blurry hand regions
            s = _sharpness(frame)
            if s < 15.0:
                continue
            feats.append(_hand_weighted(pose[t]))
            sharp.append(s)
            meta.append(
                {
                    "name": name,
                    "t": int(t),
                    "n": int(pose.shape[0]),
                    "video": str(video),
                    "sharp": s,
                }
            )
        cap.release()

    feats = np.stack(feats).astype(np.float32)
    sharp = np.asarray(sharp, dtype=np.float32)
    np.savez_compressed(OUT, feats=feats, sharp=sharp, meta=json.dumps(meta))
    print(
        f"indexed {len(feats)} sharp frames from {len(names)} clips "
        f"(sharp mean={float(sharp.mean()):.1f}) -> {OUT}",
        flush=True,
    )


if __name__ == "__main__":
    main()
