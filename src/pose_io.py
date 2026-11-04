"""How2Sign OpenPose layout: 137 points = 25 body + 70 face + 21 left + 21 right."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

BODY = 25
FACE = 70
HAND = 21
NUM_POINTS = BODY + FACE + HAND + HAND  # 137
COORDS = 2

# OpenPose BODY_25 bone pairs (index into body block)
BODY_EDGES = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (1, 5),
    (5, 6),
    (6, 7),
    (1, 8),
    (8, 9),
    (9, 10),
    (10, 11),
    (8, 12),
    (12, 13),
    (13, 14),
    (0, 15),
    (0, 16),
    (15, 17),
    (16, 18),
]

HAND_EDGES = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (0, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (0, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (0, 17),
    (17, 18),
    (18, 19),
    (19, 20),
]


def _xy_from_flat(values, count):
    arr = np.asarray(values, dtype=np.float32)
    if arr.size < count * 3:
        out = np.zeros((count, 2), dtype=np.float32)
        n = min(arr.size // 3, count)
        if n:
            reshaped = arr[: n * 3].reshape(n, 3)
            out[:n] = reshaped[:, :2]
        return out
    reshaped = arr[: count * 3].reshape(count, 3)
    return reshaped[:, :2].astype(np.float32)


def frame_from_openpose_json(path: Path) -> np.ndarray:
    """Return (137, 2) from one OpenPose people[0] JSON frame."""
    with Path(path).open(encoding="utf-8") as handle:
        data = json.load(handle)
    people = data.get("people") or []
    if not people:
        return np.zeros((NUM_POINTS, 2), dtype=np.float32)
    person = people[0]
    body = _xy_from_flat(person.get("pose_keypoints_2d", []), BODY)
    face = _xy_from_flat(person.get("face_keypoints_2d", []), FACE)
    left = _xy_from_flat(person.get("hand_left_keypoints_2d", []), HAND)
    right = _xy_from_flat(person.get("hand_right_keypoints_2d", []), HAND)
    return np.concatenate([body, face, left, right], axis=0)


def load_clip_json_dir(json_dir: Path) -> np.ndarray:
    """Load sorted OpenPose frames into (T, 137, 2)."""
    files = sorted(Path(json_dir).glob("*_keypoints.json"))
    if not files:
        files = sorted(Path(json_dir).glob("*.json"))
    if not files:
        raise FileNotFoundError(f"No OpenPose JSON in {json_dir}")
    frames = [frame_from_openpose_json(path) for path in files]
    return np.stack(frames, axis=0)


def normalize_pose(pose: np.ndarray) -> np.ndarray:
    """Center on mid-shoulder and scale by shoulder width. Pose is (T, 137, 2)."""
    out = pose.astype(np.float32).copy()
    # BODY_25: RShoulder=2, LShoulder=5
    right = out[:, 2]
    left = out[:, 5]
    mid = 0.5 * (right + left)
    width = np.linalg.norm(left - right, axis=-1)
    width = np.maximum(width, 1.0)
    out = (out - mid[:, None, :]) / width[:, None, None]
    # Keep missing joints (near zero in original pixel space after bad detect) as zero
    missing = np.linalg.norm(pose, axis=-1) < 1e-3
    out[missing] = 0.0
    return out


def denormalize_for_draw(pose: np.ndarray, width=640, height=368) -> np.ndarray:
    """Map normalized pose into pixel space for the avatar canvas."""
    out = pose.astype(np.float32).copy()
    scale = min(width, height) * 0.35
    cx, cy = width * 0.5, height * 0.38
    out[..., 0] = out[..., 0] * scale + cx
    out[..., 1] = out[..., 1] * scale + cy
    return out


def find_openpose_json_dir(root: Path, sentence_name: str) -> Path | None:
    """Search common How2Sign extract layouts for one sentence's JSON folder."""
    candidates = [
        root / "openpose_output" / "json" / sentence_name,
        root / "json" / sentence_name,
        root / sentence_name,
    ]
    for path in candidates:
        if path.is_dir() and any(path.glob("*.json")):
            return path
    # Deep search once (extract layouts vary)
    matches = list(root.rglob(sentence_name))
    for path in matches:
        if path.is_dir() and any(path.glob("*.json")):
            return path
    return None
