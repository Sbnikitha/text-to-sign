"""Procedural A-Z / 0-9 hand poses for OOV fingerspelling (not reviewed ASL)."""

from __future__ import annotations

import string

import numpy as np

from src.pose_io import BODY, FACE, HAND, NUM_POINTS

LETTERS = list(string.ascii_uppercase)
DIGITS = list("0123456789")
CHARS = LETTERS + DIGITS


def _base_body() -> np.ndarray:
    """Standing signer in normalized coords."""
    pose = np.zeros((NUM_POINTS, 2), dtype=np.float32)
    # rough BODY_25
    pose[0] = [0.0, -1.6]  # nose
    pose[1] = [0.0, -1.2]  # neck
    pose[2] = [0.35, -1.15]  # RShoulder
    pose[3] = [0.55, -0.55]  # RElbow
    pose[4] = [0.45, 0.05]  # RWrist
    pose[5] = [-0.35, -1.15]  # LShoulder
    pose[6] = [-0.55, -0.55]
    pose[7] = [-0.45, 0.05]
    pose[8] = [0.0, -0.2]  # midhip
    pose[9] = [0.2, 0.5]
    pose[10] = [0.25, 1.2]
    pose[11] = [0.25, 1.55]
    pose[12] = [-0.2, 0.5]
    pose[13] = [-0.25, 1.2]
    pose[14] = [-0.25, 1.55]
    pose[15] = [0.12, -1.7]
    pose[16] = [-0.12, -1.7]
    pose[17] = [0.22, -1.65]
    pose[18] = [-0.22, -1.65]
    # face cloud around nose
    face0 = BODY
    for i in range(FACE):
        ang = 2 * np.pi * i / FACE
        pose[face0 + i] = pose[0] + 0.18 * np.array([np.cos(ang), 0.7 * np.sin(ang)])
    return pose


def _hand_shape(char: str, right=True) -> np.ndarray:
    """Return 21 hand points relative to wrist, crude letter shapes."""
    pts = np.zeros((HAND, 2), dtype=np.float32)
    # wrist at origin; fingers fan upward
    tips = {
        "A": [0.05, -0.35],
        "B": [0.0, -0.55],
        "C": [0.25, -0.25],
        "D": [0.0, -0.6],
        "E": [0.05, -0.25],
        "F": [0.1, -0.45],
        "G": [0.35, -0.05],
        "H": [0.4, -0.15],
        "I": [-0.15, -0.55],
        "J": [-0.2, -0.35],
        "K": [0.15, -0.55],
        "L": [0.25, -0.5],
        "M": [0.0, -0.3],
        "N": [0.0, -0.32],
        "O": [0.12, -0.2],
        "P": [0.2, 0.05],
        "Q": [0.15, 0.1],
        "R": [0.05, -0.5],
        "S": [0.0, -0.28],
        "T": [0.05, -0.3],
        "U": [0.05, -0.55],
        "V": [0.12, -0.55],
        "W": [0.15, -0.55],
        "X": [0.05, -0.35],
        "Y": [-0.2, -0.45],
        "Z": [0.25, -0.2],
    }
    for d in DIGITS:
        tips[d] = tips[LETTERS[int(d) % 26]]
    tip = np.asarray(tips.get(char.upper(), [0.0, -0.4]), dtype=np.float32)
    # OpenPose hand: 0 wrist, then 4 fingers x 4 joints
    pts[0] = [0.0, 0.0]
    finger_dirs = [
        tip * 0.9 + np.array([0.12, 0.0]),
        tip,
        tip * 0.95 + np.array([-0.08, 0.0]),
        tip * 0.85 + np.array([-0.16, 0.05]),
        tip * 0.7 + np.array([-0.22, 0.1]),
    ]
    idx = 1
    for direction in finger_dirs:
        for step in range(1, 5):
            pts[idx] = direction * (step / 4.0)
            idx += 1
    if not right:
        pts[:, 0] *= -1
    return pts


def letter_pose(char: str, hold_frames: int = 6) -> np.ndarray:
    """(hold_frames, 137, 2) for one fingerspelled character."""
    char = char.upper()
    if char not in CHARS:
        char = "A"
    base = _base_body()
    right = _hand_shape(char, right=True)
    # place right hand near chest height
    wrist = np.array([0.25, -0.9], dtype=np.float32)
    base[4] = wrist  # RWrist
    right0 = BODY + FACE + HAND
    base[right0 : right0 + HAND] = right + wrist
    # left hand resting
    left_wrist = np.array([-0.35, 0.05], dtype=np.float32)
    base[7] = left_wrist
    left0 = BODY + FACE
    base[left0 : left0 + HAND] = _hand_shape("A", right=False) * 0.4 + left_wrist
    return np.stack([base.copy() for _ in range(hold_frames)], axis=0)


def spell_word(word: str, hold_frames: int = 6, gap_frames: int = 2) -> np.ndarray:
    """Fingerspell a word; returns (T, 137, 2)."""
    chunks = []
    for ch in word:
        if ch.upper() in CHARS:
            chunks.append(letter_pose(ch, hold_frames=hold_frames))
            if gap_frames:
                chunks.append(np.repeat(chunks[-1][:1], gap_frames, axis=0))
    if not chunks:
        return letter_pose("A", hold_frames=hold_frames)
    return np.concatenate(chunks, axis=0)


def splice_fingerspelling(pose: np.ndarray, words_to_spell, at_frame: int | None = None) -> np.ndarray:
    """Append or insert spelled words after pose. words_to_spell: list[str]."""
    extras = [spell_word(w) for w in words_to_spell if w]
    if not extras:
        return pose
    spelled = np.concatenate(extras, axis=0)
    if at_frame is None:
        return np.concatenate([pose, spelled], axis=0)
    at_frame = int(np.clip(at_frame, 0, pose.shape[0]))
    return np.concatenate([pose[:at_frame], spelled, pose[at_frame:]], axis=0)
