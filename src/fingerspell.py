"""Procedural A-Z / 0-9 hand poses for OOV fingerspelling (demo shapes, not reviewed ASL)."""

from __future__ import annotations

import re
import string

import numpy as np

from src.pose_io import BODY, FACE, HAND, NUM_POINTS
from src.text_rules import normalize_text

LETTERS = list(string.ascii_uppercase)
DIGITS = list("0123456789")
CHARS = LETTERS + DIGITS

# Synonyms → lexical gloss (do not fingerspell these when recognized)
GOOD_SYNONYMS = {
    "good": "GOOD",
    "nice": "GOOD",
    "great": "GOOD",
    "kind": "GOOD",
    "sweet": "GOOD",
}
GIRL_SYNONYMS = {
    "girl": "GIRL",
    "woman": "GIRL",
    "lady": "GIRL",
    "female": "GIRL",
}
# Allow "nikitha is a good girl" and "nikitha is good girl"
_PERSON_DESC = re.compile(r"^([a-z]+) is (?:an? )?([a-z]+) ([a-z]+)$")


def _base_body() -> np.ndarray:
    """Upper-body signer with How2Sign-like shoulder-normalized proportions.

    Shoulder width ≈ 1.0. Face width ≈ 0.45. Hand span should be ≈ 0.40
    (hand ≈ face size on a real person — not tiny fingers).
    """
    pose = np.zeros((NUM_POINTS, 2), dtype=np.float32)
    # BODY_25 (approx standing, mid-shoulder origin style)
    pose[0] = [0.00, -0.55]  # nose
    pose[1] = [0.00, 0.00]  # neck
    pose[2] = [-0.50, 0.00]  # RShoulder (OpenPose: viewer's left = person's right)
    pose[3] = [-0.70, 0.55]  # RElbow
    pose[4] = [-0.35, 0.35]  # RWrist rest (low)
    pose[5] = [0.50, 0.00]  # LShoulder
    pose[6] = [0.70, 0.55]
    pose[7] = [0.35, 0.35]
    pose[8] = [0.00, 0.85]  # midhip
    pose[9] = [-0.20, 1.35]
    pose[10] = [-0.22, 1.90]
    pose[11] = [-0.22, 2.15]
    pose[12] = [0.20, 1.35]
    pose[13] = [0.22, 1.90]
    pose[14] = [0.22, 2.15]
    pose[15] = [-0.12, -0.65]  # REye
    pose[16] = [0.12, -0.65]  # LEye
    pose[17] = [-0.22, -0.55]  # REar
    pose[18] = [0.22, -0.55]  # LEar
    # Face ring ~ real face width (~0.45)
    face0 = BODY
    for i in range(FACE):
        ang = 2 * np.pi * i / FACE
        pose[face0 + i] = pose[0] + 0.22 * np.array([np.cos(ang), 0.85 * np.sin(ang)], dtype=np.float32)
    return pose


def _hand_shape(char: str, right=True) -> np.ndarray:
    """Return 21 hand points relative to wrist; cartoon-distinct letter shapes."""
    pts = np.zeros((HAND, 2), dtype=np.float32)
    pts[0] = [0.0, 0.0]
    ch = char.upper()

    # Tip targets in shoulder-normalized units (real hand length ~0.35–0.42).
    presets = {
        "A": [(0.12, -0.08), (0.04, -0.16), (0.00, -0.18), (-0.04, -0.16), (-0.08, -0.14)],
        "B": [(0.10, -0.14), (0.06, -0.40), (0.00, -0.42), (-0.06, -0.40), (-0.10, -0.36)],
        "I": [(0.10, -0.08), (0.03, -0.12), (-0.01, -0.12), (-0.04, -0.10), (-0.12, -0.42)],
        "K": [(0.12, -0.16), (0.08, -0.42), (-0.02, -0.34), (-0.06, -0.14), (-0.10, -0.12)],
        "N": [(0.10, -0.08), (0.05, -0.14), (0.02, -0.32), (-0.04, -0.32), (-0.10, -0.12)],
        "T": [(0.08, -0.18), (0.04, -0.16), (0.00, -0.14), (-0.04, -0.12), (-0.08, -0.10)],
        "H": [(0.10, -0.08), (0.12, -0.38), (0.04, -0.40), (-0.04, -0.12), (-0.08, -0.10)],
        "V": [(0.10, -0.08), (0.10, -0.42), (-0.04, -0.42), (-0.08, -0.12), (-0.12, -0.10)],
        "L": [(0.22, -0.02), (0.02, -0.42), (-0.04, -0.14), (-0.06, -0.12), (-0.10, -0.10)],
        "O": [(0.08, -0.12), (0.06, -0.20), (0.00, -0.22), (-0.06, -0.20), (-0.08, -0.14)],
        "X": [(0.08, -0.08), (0.03, -0.28), (-0.02, -0.12), (-0.04, -0.10), (-0.08, -0.10)],
        "Y": [(0.20, -0.02), (0.03, -0.12), (-0.01, -0.12), (-0.04, -0.10), (-0.16, -0.36)],
        "C": [(0.14, -0.10), (0.12, -0.28), (0.04, -0.32), (-0.04, -0.28), (-0.10, -0.18)],
        "D": [(0.08, -0.08), (0.02, -0.44), (-0.03, -0.14), (-0.06, -0.12), (-0.10, -0.10)],
        "G": [(0.24, -0.02), (0.20, -0.06), (0.03, -0.12), (-0.03, -0.10), (-0.08, -0.08)],
        "S": [(0.08, -0.10), (0.04, -0.16), (0.00, -0.18), (-0.04, -0.16), (-0.08, -0.14)],
        "U": [(0.08, -0.08), (0.06, -0.40), (-0.02, -0.40), (-0.06, -0.12), (-0.10, -0.10)],
        "W": [(0.08, -0.08), (0.08, -0.38), (0.00, -0.42), (-0.08, -0.38), (-0.12, -0.12)],
        "R": [(0.08, -0.08), (0.04, -0.38), (-0.02, -0.36), (-0.06, -0.12), (-0.10, -0.10)],
        "M": [(0.08, -0.08), (0.05, -0.16), (0.01, -0.24), (-0.04, -0.24), (-0.08, -0.22)],
        "E": [(0.08, -0.08), (0.04, -0.18), (0.00, -0.20), (-0.04, -0.18), (-0.08, -0.14)],
        "F": [(0.10, -0.20), (0.05, -0.36), (0.00, -0.38), (-0.05, -0.34), (-0.10, -0.14)],
        "P": [(0.10, -0.04), (0.06, 0.14), (0.00, -0.30), (-0.06, -0.12), (-0.10, -0.10)],
        "Q": [(0.10, 0.04), (0.06, 0.14), (0.00, 0.06), (-0.06, -0.06), (-0.10, -0.08)],
        "Z": [(0.14, -0.06), (0.16, -0.24), (0.02, -0.14), (-0.04, -0.10), (-0.08, -0.08)],
        "J": [(0.08, -0.08), (0.03, -0.12), (-0.01, -0.12), (-0.04, -0.10), (-0.14, -0.30)],
    }
    tips = presets.get(ch, presets["S"])
    for d in DIGITS:
        if ch == d:
            tips = presets[LETTERS[int(d) % 26]]
    idx = 1
    for tip in tips:
        tip = np.asarray(tip, dtype=np.float32)
        for step in range(1, 5):
            pts[idx] = tip * (step / 4.0)
            idx += 1
    if not right:
        pts[:, 0] *= -1
    return pts


# ASL fingerspelling space: dominant hand BESIDE the face (not on it).
# Right-handed signer → hand on the viewer's left / person's right side.
FS_SHOULDER = np.array([-0.50, 0.00], dtype=np.float32)
# Beside face (more lateral) so fingers never cover the head.
FS_WRIST = np.array([-0.72, -0.28], dtype=np.float32)
# Real How2Sign hand span ≈ 0.40 with face ≈ 0.45 → scale shapes down.
HAND_SCALE = 0.72


def _rest_left(pose: np.ndarray) -> np.ndarray:
    left0 = BODY + FACE
    left_wrist = np.array([0.35, 0.40], dtype=np.float32)
    pose[5] = [0.50, 0.00]
    pose[6] = [0.65, 0.45]
    pose[7] = left_wrist
    pose[left0 : left0 + HAND] = _hand_shape("A", right=False) * 0.45 + left_wrist
    return pose


def _set_right_hand(pose: np.ndarray, wrist: np.ndarray, shape: str, scale: float = HAND_SCALE) -> np.ndarray:
    """Place dominant hand with realistic elbow bend; hand beside face."""
    right0 = BODY + FACE + HAND
    pose[2] = FS_SHOULDER
    # elbow between shoulder and wrist (natural arm)
    pose[3] = 0.45 * FS_SHOULDER + 0.55 * wrist + np.array([-0.12, 0.18], dtype=np.float32)
    pose[4] = wrist
    hand = _hand_shape(shape, right=True) * scale
    pose[right0 : right0 + HAND] = hand + wrist
    return _rest_left(pose)


def letter_pose(char: str, hold_frames: int = 6) -> np.ndarray:
    """Fingerspell one letter: fixed FS space beside face; only handshape changes."""
    char = char.upper()
    if char not in CHARS:
        char = "A"
    base = _set_right_hand(_base_body(), FS_WRIST.copy(), char, scale=HAND_SCALE)
    return np.stack([base.copy() for _ in range(hold_frames)], axis=0)


def _motion_sign(start_wrist, end_wrist, shape="B", hold_frames=18, two_hand=False):
    """One continuous lexical motion for the same signer."""
    left0 = BODY + FACE
    start = _set_right_hand(_base_body(), np.asarray(start_wrist, np.float32), shape, HAND_SCALE)
    end = _set_right_hand(_base_body(), np.asarray(end_wrist, np.float32), shape, HAND_SCALE)
    if two_hand:
        end[7] = [0.35, float(end_wrist[1])]
        end[6] = [0.55, float(end_wrist[1]) + 0.2]
        end[left0 : left0 + HAND] = _hand_shape(shape, False) * 0.7 + end[7]
    n = max(int(hold_frames), 12)
    return np.concatenate([start[None], _lerp_poses(start, end, n - 1)], axis=0)


def _pose_hands(rw, rshape, lw=None, lshape="A") -> np.ndarray:
    """Full pose with BOTH hands placed (wrist xy + handshape). lw=None -> relaxed left hand."""
    p = _base_body()
    right0 = BODY + FACE + HAND
    left0 = BODY + FACE
    rw = np.asarray(rw, np.float32)
    p[2] = FS_SHOULDER
    p[3] = 0.45 * FS_SHOULDER + 0.55 * rw + np.array([-0.12, 0.18], dtype=np.float32)
    p[4] = rw
    p[right0 : right0 + HAND] = _hand_shape(rshape, True) * HAND_SCALE + rw
    if lw is None:
        return _rest_left(p)
    lw = np.asarray(lw, np.float32)
    p[5] = [0.50, 0.00]
    p[6] = 0.45 * p[5] + 0.55 * lw + np.array([0.12, 0.18], dtype=np.float32)
    p[7] = lw
    p[left0 : left0 + HAND] = _hand_shape(lshape, False) * HAND_SCALE + lw
    return p


# Multi-keyframe two-hand signs following the dictionary descriptions in
# src/asl_dictionary_refs.py. Keyframe = (right_wrist, right_shape, left_wrist|None, left_shape).
# Coordinates are shoulder-normalised (neck=0,0; y grows downward; right hand = viewer's left).
# Still a 2-D cartoon: no depth, so "forward"/"palm orientation" can only be approximated.
SIGN_SPECS = {
    # --- Wh / pronouns (Lifeprint) ---
    # HOW: C-hands knuckles touching (Golden Arches), roll forward to palm-up cupping.
    # 2-D proxy: stay close/central, rise slightly, morph C -> B. No depth/palm/brows in (x,y).
    "HOW": [((-0.09, 0.28), "C", (0.09, 0.28), "C"), ((-0.11, 0.22), "C", (0.11, 0.22), "C"),
            ((-0.19, 0.16), "B", (0.19, 0.16), "B")],
    "WHAT": [((-0.30, 0.28), "B", (0.30, 0.28), "B"), ((-0.44, 0.28), "B", (0.44, 0.28), "B"),
             ((-0.30, 0.28), "B", (0.30, 0.28), "B"), ((-0.44, 0.28), "B", (0.44, 0.28), "B")],
    "WHERE": [((-0.40, 0.02), "D", None, "A"), ((-0.58, 0.02), "D", None, "A"),
              ((-0.40, 0.02), "D", None, "A"), ((-0.58, 0.02), "D", None, "A")],
    "WHO": [((-0.15, -0.10), "L", None, "A"), ((-0.05, 0.00), "L", None, "A"),
            ((-0.15, 0.10), "L", None, "A"), ((-0.25, 0.00), "L", None, "A"), ((-0.15, -0.10), "L", None, "A")],
    "WHEN": [((-0.25, 0.20), "D", (0.25, 0.20), "D"), ((0.25, 0.20), "D", (-0.25, 0.20), "D"),
             ((-0.15, 0.20), "D", (0.15, 0.20), "D")],
    "WHY": [((-0.25, -0.35), "F", None, "A"), ((-0.35, 0.10), "Y", None, "A")],
    "I": [((-0.40, 0.20), "D", None, "A"), ((-0.15, 0.30), "D", None, "A")],
    "YOU": [((-0.30, 0.15), "D", None, "A"), ((-0.64, 0.02), "D", None, "A")],
    "WE": [((-0.15, 0.30), "D", None, "A"), ((-0.55, 0.05), "D", None, "A")],
    "THEY": [((-0.40, 0.10), "B", None, "A"), ((-0.65, 0.00), "B", None, "A")],
    "MY": [((-0.45, 0.05), "B", None, "A"), ((-0.12, 0.22), "B", None, "A")],
    # --- greetings / politeness ---
    "HELLO": [((-0.28, -0.32), "B", None, "A"), ((-0.72, -0.28), "B", None, "A")],
    "BYE": [((-0.50, -0.30), "B", None, "A"), ((-0.70, -0.30), "B", None, "A"), ((-0.50, -0.30), "B", None, "A")],
    "THANK-YOU": [((-0.12, -0.08), "B", None, "A"), ((-0.42, 0.20), "B", None, "A")],
    "PLEASE": [((-0.15, 0.15), "B", None, "A"), ((-0.05, 0.25), "B", None, "A"),
               ((-0.15, 0.35), "B", None, "A"), ((-0.25, 0.25), "B", None, "A"), ((-0.15, 0.15), "B", None, "A")],
    "SORRY": [((-0.15, 0.20), "A", None, "A"), ((-0.05, 0.30), "A", None, "A"),
              ((-0.15, 0.40), "A", None, "A"), ((-0.25, 0.30), "A", None, "A"), ((-0.15, 0.20), "A", None, "A")],
    "YES": [((-0.30, 0.10), "S", None, "A"), ((-0.30, -0.05), "S", None, "A"), ((-0.30, 0.10), "S", None, "A")],
    "NO": [((-0.40, 0.10), "B", None, "A"), ((-0.60, 0.10), "B", None, "A")],
    "NOT": [((-0.15, -0.05), "A", None, "A"), ((-0.45, 0.05), "A", None, "A")],
    "MORE": [((-0.30, 0.20), "O", (0.30, 0.20), "O"), ((-0.15, 0.20), "O", (0.15, 0.20), "O"),
             ((-0.30, 0.20), "O", (0.30, 0.20), "O"), ((-0.15, 0.20), "O", (0.15, 0.20), "O")],
    "AGAIN": [((-0.35, 0.10), "B", (0.20, 0.30), "B"), ((-0.35, -0.15), "B", (0.20, 0.30), "B"),
              ((-0.35, 0.25), "B", (0.20, 0.30), "B")],
    "REPEAT": [((-0.35, 0.10), "B", (0.20, 0.30), "B"), ((-0.35, -0.15), "B", (0.20, 0.30), "B"),
               ((-0.35, 0.25), "B", (0.20, 0.30), "B")],
    # --- people / school ---
    "NAME": [((-0.38, 0.02), "H", (0.18, 0.20), "H"), ((-0.14, 0.20), "H", (0.18, 0.20), "H"),
             ((-0.38, 0.02), "H", (0.18, 0.20), "H"), ((-0.14, 0.20), "H", (0.18, 0.20), "H")],
    "SCHOOL": [((-0.30, 0.08), "B", (0.20, 0.25), "B"), ((-0.14, 0.25), "B", (0.20, 0.25), "B"),
               ((-0.30, 0.08), "B", (0.20, 0.25), "B"), ((-0.14, 0.25), "B", (0.20, 0.25), "B")],
    "CLASS": [((-0.25, 0.20), "C", (0.25, 0.20), "C"), ((-0.40, 0.20), "C", (0.40, 0.20), "C"),
              ((-0.25, 0.20), "C", (0.25, 0.20), "C")],
    "CLASSROOM": [((-0.40, -0.10), "C", (0.40, -0.10), "C"), ((-0.25, 0.20), "C", (0.25, 0.20), "C")],
    "HOME": [((-0.18, -0.20), "O", None, "A"), ((-0.28, -0.30), "O", None, "A")],
    "WORK": [((-0.30, 0.25), "S", (0.10, 0.35), "S"), ((-0.30, 0.10), "S", (0.10, 0.35), "S"),
             ((-0.30, 0.25), "S", (0.10, 0.35), "S"), ((-0.30, 0.10), "S", (0.10, 0.35), "S")],
    "HOMEWORK": [((-0.18, -0.20), "O", None, "A"), ((-0.28, -0.30), "O", None, "A"),
                 ((-0.30, 0.25), "S", (0.10, 0.35), "S"), ((-0.30, 0.10), "S", (0.10, 0.35), "S")],
    "LEARN": [((-0.30, 0.35), "B", None, "A"), ((-0.25, -0.30), "B", None, "A")],
    "STUDENT": [((-0.30, 0.35), "B", None, "A"), ((-0.25, -0.30), "B", None, "A")],
    "TEACHER": [((-0.20, -0.30), "O", (0.20, -0.30), "O"), ((-0.40, -0.30), "O", (0.40, -0.30), "O")],
    # STUDY (Lifeprint): non-dominant hand held like a book, dominant fingers wiggle at it.
    "STUDY": [((-0.30, 0.25), "B", (0.25, 0.30), "B"), ((-0.18, 0.25), "B", (0.25, 0.30), "B"),
              ((-0.30, 0.25), "B", (0.25, 0.30), "B"), ((-0.18, 0.25), "B", (0.25, 0.30), "B")],
    "BOOK": [((-0.30, 0.25), "B", (0.30, 0.25), "B"), ((-0.45, 0.25), "B", (0.45, 0.25), "B")],
    "TEST": [((-0.35, 0.05), "X", (0.35, 0.05), "X"), ((-0.35, 0.25), "X", (0.35, 0.25), "X")],
    "EXAM": [((-0.35, 0.05), "X", (0.35, 0.05), "X"), ((-0.35, 0.25), "X", (0.35, 0.25), "X")],
    "MEETING": [((-0.40, 0.20), "O", (0.40, 0.20), "O"), ((-0.15, 0.20), "O", (0.15, 0.20), "O")],
    "EASY": [((-0.30, 0.30), "B", (0.20, 0.20), "B"), ((-0.30, 0.10), "B", (0.20, 0.20), "B"),
             ((-0.30, 0.30), "B", (0.20, 0.20), "B"), ((-0.30, 0.10), "B", (0.20, 0.20), "B")],
    "IMPORTANT": [((-0.15, 0.25), "F", (0.15, 0.25), "F"), ((-0.40, 0.05), "F", (0.40, 0.05), "F"),
                  ((-0.15, 0.25), "F", (0.15, 0.25), "F")],
    "HARD": [((-0.30, 0.10), "V", (0.30, 0.20), "V"), ((-0.30, 0.30), "V", (0.30, 0.20), "V")],
    "LONG": [((-0.30, 0.35), "D", (0.30, 0.30), "B"), ((-0.30, 0.05), "D", (0.30, 0.30), "B")],
    "MORNING": [((0.30, 0.30), "B", (0.30, 0.35), "B"), ((0.30, 0.00), "B", (0.30, 0.35), "B")],
    "CLOSED": [((-0.40, 0.20), "B", (0.40, 0.20), "B"), ((-0.15, 0.20), "B", (0.15, 0.20), "B")],
    "LIBRARY": [((-0.40, -0.05), "L", None, "A"), ((-0.30, 0.05), "L", None, "A"),
                ((-0.40, 0.15), "L", None, "A"), ((-0.50, 0.05), "L", None, "A"), ((-0.40, -0.05), "L", None, "A")],
    "BATHROOM": [((-0.40, 0.10), "T", None, "A"), ((-0.60, 0.10), "T", None, "A"), ((-0.40, 0.10), "T", None, "A")],
    # --- body / family ---
    "GIRL": [((-0.18, -0.25), "A", None, "A"), ((-0.18, 0.05), "A", None, "A")],
    "BOY": [((-0.25, -0.35), "B", None, "A"), ((-0.25, -0.05), "B", None, "A")],
    "FRIEND": [((-0.25, 0.15), "X", (0.25, 0.15), "X"), ((0.25, 0.15), "X", (-0.25, 0.15), "X")],
    "HEAR": [((-0.30, -0.40), "D", None, "A"), ((-0.22, -0.35), "D", None, "A")],
    "SEE": [((-0.15, -0.40), "V", None, "A"), ((-0.50, -0.20), "V", None, "A")],
    "UNDERSTAND": [((-0.25, -0.35), "A", None, "A"), ((-0.25, -0.50), "D", None, "A")],
    # --- actions / feelings ---
    "GOOD": [((-0.10, -0.08), "B", (0.15, 0.28), "B"), ((-0.14, 0.24), "B", (0.15, 0.28), "B")],
    "BAD": [((-0.30, -0.05), "B", None, "A"), ((-0.30, 0.25), "B", None, "A")],
    "GO": [((-0.20, 0.10), "D", (0.20, 0.10), "D"), ((-0.45, 0.00), "D", (0.45, 0.00), "D")],
    "COME": [((-0.55, -0.05), "D", None, "A"), ((-0.35, 0.15), "D", None, "A"),
             ((-0.55, -0.05), "D", None, "A"), ((-0.35, 0.15), "D", None, "A")],
    "HELP": [((-0.18, 0.20), "A", (0.18, 0.28), "B"), ((-0.18, -0.02), "A", (0.18, 0.08), "B")],
    "STOP": [((-0.30, -0.05), "B", (0.20, 0.25), "B"), ((-0.30, 0.20), "B", (0.20, 0.25), "B")],
    "WANT": [((-0.30, 0.35), "C", (0.30, 0.35), "C"), ((-0.30, 0.10), "C", (0.30, 0.10), "C")],
    "NEED": [((-0.45, -0.05), "X", None, "A"), ((-0.45, 0.15), "X", None, "A")],
    "HAVE": [((-0.35, 0.30), "B", (0.35, 0.30), "B"), ((-0.35, 0.05), "B", (0.35, 0.05), "B")],
    "LIKE": [((-0.20, -0.15), "Y", None, "A"), ((-0.45, 0.05), "Y", None, "A")],
    "LOVE": [((-0.20, 0.25), "A", (0.20, 0.25), "A"), ((0.20, 0.25), "A", (-0.20, 0.25), "A"),
             ((-0.20, 0.25), "A", (0.20, 0.25), "A")],
    "KNOW": [((-0.28, -0.30), "B", (0.20, 0.35), "B"), ((-0.20, 0.30), "B", (0.20, 0.35), "B")],
    "CAN": [((-0.30, 0.10), "S", (0.30, 0.10), "S"), ((-0.30, 0.30), "S", (0.30, 0.30), "S")],
    "FINISH": [((-0.30, 0.10), "B", (0.30, 0.10), "B"), ((-0.50, 0.20), "B", (0.50, 0.20), "B")],
    "NOW": [((-0.30, 0.05), "B", (0.30, 0.05), "B"), ((-0.30, 0.25), "B", (0.30, 0.25), "B")],
    "LATER": [((-0.40, 0.10), "L", None, "A"), ((-0.60, 0.10), "L", None, "A"), ((-0.40, 0.10), "L", None, "A")],
    "HERE": [((-0.30, 0.05), "B", (0.30, 0.05), "B"), ((-0.30, 0.25), "B", (0.30, 0.25), "B")],
    "THERE": [((-0.40, 0.05), "B", None, "A"), ((-0.65, -0.05), "B", None, "A")],
    # --- food / daily ---
    "WATER": [((-0.14, -0.08), "W", None, "A"), ((-0.14, 0.02), "W", None, "A"),
              ((-0.14, -0.08), "W", None, "A"), ((-0.14, 0.02), "W", None, "A")],
    "FOOD": [((-0.15, -0.10), "O", (0.20, 0.30), "B"), ((-0.15, 0.10), "O", (0.20, 0.30), "B"),
             ((-0.15, -0.10), "O", (0.20, 0.30), "B"), ((-0.15, 0.10), "O", (0.20, 0.30), "B")],
    "COFFEE": [((-0.25, 0.20), "S", (0.25, 0.30), "S"), ((-0.15, 0.20), "S", (0.25, 0.30), "S"),
               ((-0.25, 0.30), "S", (0.25, 0.30), "S"), ((-0.35, 0.20), "S", (0.25, 0.30), "S")],
    "TIME": [((-0.30, 0.10), "D", (0.25, 0.30), "A"), ((-0.30, -0.05), "D", (0.25, 0.30), "A"),
             ((-0.30, 0.10), "D", (0.25, 0.30), "A"), ((-0.30, -0.05), "D", (0.25, 0.30), "A")],
    "TOMORROW": [((-0.20, -0.20), "A", None, "A"), ((-0.45, 0.10), "A", None, "A")],
    # --- days: initialized hand + small circle (Lifeprint) ---
    "MONDAY": [((-0.35, 0.10), "M", None, "A"), ((-0.25, 0.10), "M", None, "A"),
               ((-0.35, 0.20), "M", None, "A"), ((-0.45, 0.10), "M", None, "A"), ((-0.35, 0.10), "M", None, "A")],
    "TUESDAY": [((-0.35, 0.10), "T", None, "A"), ((-0.25, 0.10), "T", None, "A"),
                ((-0.35, 0.20), "T", None, "A"), ((-0.45, 0.10), "T", None, "A"), ((-0.35, 0.10), "T", None, "A")],
    "WEDNESDAY": [((-0.35, 0.10), "W", None, "A"), ((-0.25, 0.10), "W", None, "A"),
                  ((-0.35, 0.20), "W", None, "A"), ((-0.45, 0.10), "W", None, "A"), ((-0.35, 0.10), "W", None, "A")],
    "FRIDAY": [((-0.35, 0.10), "F", None, "A"), ((-0.25, 0.10), "F", None, "A"),
               ((-0.35, 0.20), "F", None, "A"), ((-0.45, 0.10), "F", None, "A"), ((-0.35, 0.10), "F", None, "A")],
    "SATURDAY": [((-0.35, 0.10), "S", None, "A"), ((-0.25, 0.10), "S", None, "A"),
                 ((-0.35, 0.20), "S", None, "A"), ((-0.45, 0.10), "S", None, "A"), ((-0.35, 0.10), "S", None, "A")],
    "SUNDAY": [((-0.35, 0.10), "S", None, "A"), ((-0.25, 0.10), "S", None, "A"),
               ((-0.35, 0.20), "S", None, "A"), ((-0.45, 0.10), "S", None, "A"), ((-0.35, 0.10), "S", None, "A")],
}


def _spec_sign(spec, hold_frames: int) -> np.ndarray:
    keys = [_pose_hands(*k) for k in spec]
    per = max(int(hold_frames) // max(len(keys) - 1, 1), 6)
    chunks = [keys[0][None]]
    for a, b in zip(keys[:-1], keys[1:]):
        chunks.append(_lerp_poses(a, b, per))
    chunks.append(np.repeat(keys[-1][None], 4, axis=0))
    return np.concatenate(chunks, axis=0).astype(np.float32)


def lexical_sign(gloss: str, hold_frames: int = 18) -> np.ndarray:
    """Demo lexical signs (not certified ASL). Distinct paths per gloss family."""
    g = gloss.upper().replace("_", "-")
    if g in SIGN_SPECS:
        return _spec_sign(SIGN_SPECS[g], hold_frames=max(hold_frames, 24))
    # High-frequency explicit motions
    catalog = {
        "GOOD": (([-0.55, -0.30], [-0.35, -0.05], "A", False)),
        "BAD": (([-0.50, -0.20], [-0.55, 0.15], "B", False)),
        "GIRL": (([-0.60, -0.40], [-0.50, -0.20], "X", False)),
        "BOY": (([-0.55, -0.45], [-0.45, -0.25], "A", False)),
        "GO": (([-0.45, -0.15], [-0.85, -0.05], "B", False)),  # forward/out
        "COME": (([-0.85, -0.05], [-0.45, -0.15], "B", False)),
        "SCHOOL": (([-0.45, -0.05], [-0.35, 0.10], "B", True)),  # clap-ish two hand
        "HOME": (([-0.40, -0.35], [-0.30, -0.15], "O", False)),
        "WORK": (([-0.50, 0.05], [-0.35, 0.20], "S", True)),
        "LEARN": (([-0.55, -0.25], [-0.35, -0.45], "O", False)),
        "STUDY": (([-0.50, -0.10], [-0.40, 0.05], "B", False)),
        "TEACHER": (([-0.50, -0.35], [-0.45, 0.05], "B", False)),
        "STUDENT": (([-0.55, -0.20], [-0.40, -0.05], "O", False)),
        "FRIEND": (([-0.40, -0.05], [0.40, -0.05], "X", True)),
        "HELLO": (([-0.55, -0.45], [-0.70, -0.20], "B", False)),
        "BYE": (([-0.60, -0.25], [-0.70, -0.05], "B", False)),
        "PLEASE": (([-0.35, -0.05], [-0.25, 0.10], "B", False)),
        "THANK-YOU": (([-0.35, -0.40], [-0.55, -0.10], "B", False)),
        "SORRY": (([-0.35, -0.10], [-0.25, 0.05], "A", False)),
        "YES": (([-0.50, -0.20], [-0.50, -0.05], "A", False)),
        "NO": (([-0.55, -0.25], [-0.70, -0.15], "B", False)),
        "NOT": (([-0.45, -0.15], [-0.70, -0.15], "B", False)),
        "WANT": (([-0.40, 0.05], [-0.55, -0.10], "C", True)),
        "NEED": (([-0.45, -0.05], [-0.45, 0.15], "X", False)),
        "HAVE": (([-0.40, -0.20], [-0.30, -0.05], "B", True)),
        "LIKE": (([-0.40, -0.15], [-0.55, -0.05], "B", False)),
        "LOVE": (([-0.30, -0.10], [0.30, -0.10], "A", True)),
        "KNOW": (([-0.50, -0.45], [-0.55, -0.30], "B", False)),
        "WHERE": (([-0.55, -0.20], [-0.40, -0.20], "D", False)),
        "WHAT": (([-0.40, 0.05], [0.40, 0.05], "B", True)),
        "WHO": (([-0.45, -0.40], [-0.45, -0.25], "L", False)),
        "WHEN": (([-0.40, -0.15], [-0.40, 0.05], "D", False)),
        "WHY": (([-0.50, -0.35], [-0.55, -0.15], "Y", False)),
        # NOTE: HOW is defined in SIGN_SPECS above (Lifeprint roll) and takes precedence over this catalog.
        "I": (([-0.25, -0.05], [-0.20, 0.05], "D", False)),
        "YOU": (([-0.55, -0.10], [-0.75, -0.05], "D", False)),
        "WE": (([-0.30, -0.05], [0.30, -0.05], "D", True)),
        "THEY": (([-0.60, -0.05], [-0.80, -0.05], "B", False)),
        "REPEAT": (([-0.50, -0.10], [-0.35, -0.10], "B", False)),
        "AGAIN": (([-0.50, -0.10], [-0.35, -0.10], "B", False)),
        "HELP": (([-0.35, 0.05], [-0.25, 0.15], "A", True)),
        "STOP": (([-0.40, -0.05], [-0.40, 0.15], "B", False)),
        "MORE": (([-0.30, -0.05], [-0.20, 0.05], "O", True)),
        "FINISH": (([-0.45, -0.10], [-0.70, 0.05], "B", True)),
        "NOW": (([-0.35, -0.05], [-0.35, 0.10], "B", True)),
        "LATER": (([-0.50, -0.20], [-0.65, -0.05], "L", False)),
        "HERE": (([-0.30, 0.10], [-0.20, 0.15], "B", False)),
        "THERE": (([-0.60, -0.05], [-0.80, 0.00], "B", False)),
        "LIBRARY": (([-0.45, -0.15], [-0.35, 0.00], "L", False)),
        "CLASS": (([-0.40, -0.10], [0.40, -0.10], "C", True)),
        "CLASSROOM": (([-0.40, -0.10], [0.40, -0.10], "C", True)),
        "BATHROOM": (([-0.50, -0.15], [-0.50, 0.05], "T", False)),
        "WATER": (([-0.50, -0.30], [-0.50, -0.10], "W", False)),
        "BOOK": (([-0.35, -0.05], [0.35, -0.05], "B", True)),
        "TIME": (([-0.40, -0.10], [-0.40, 0.05], "D", False)),
        "FOOD": (([-0.40, -0.35], [-0.40, -0.20], "O", False)),
        "COFFEE": (([-0.35, -0.05], [-0.35, 0.10], "C", False)),
        "NAME": (([-0.45, -0.25], [-0.55, -0.15], "H", False)),
    }
    if g in catalog:
        a, b, shape, two = catalog[g]
        return _motion_sign(a, b, shape=shape, hold_frames=hold_frames, two_hand=two)

    # Stable but distinct fallback from gloss spelling (same person, not FS letters)
    h = abs(hash(g)) % 7
    shapes = ["B", "A", "C", "O", "S", "L", "V"]
    shape = shapes[h]
    x0 = -0.55 + 0.03 * h
    start = [x0, -0.20]
    end = [x0 + 0.15, -0.05 + 0.02 * (h % 3)]
    return _motion_sign(start, end, shape=shape, hold_frames=hold_frames, two_hand=(h % 2 == 0))


def person_compliment_plan(sentence: str):
    """Detect 'NAME is a good/nice girl/woman/…' and return FS + lexical plan."""
    text = normalize_text(sentence)
    match = _PERSON_DESC.match(text)
    if not match:
        return None
    name, adj, noun = match.group(1), match.group(2), match.group(3)
    adj_g = GOOD_SYNONYMS.get(adj)
    noun_g = GIRL_SYNONYMS.get(noun)
    if not adj_g or not noun_g:
        return None
    return {
        "name": name,
        "adj": adj,
        "noun": noun,
        "adj_gloss": adj_g,
        "noun_gloss": noun_g,
        "gloss": f"{name.upper()}(FS) {adj_g} {noun_g}",
        "synonyms": f"{adj}->{adj_g}, {noun}->{noun_g}",
        "segments": [("fs", name), ("lex", adj_g), ("lex", noun_g)],
    }


def _ease(t: float) -> float:
    """Smoothstep ease-in-out for natural transitions."""
    t = float(np.clip(t, 0.0, 1.0))
    return t * t * (3.0 - 2.0 * t)


def _lerp_poses(a: np.ndarray, b: np.ndarray, n: int) -> np.ndarray:
    """Interpolate n frames from pose a -> pose b (exclusive of a, inclusive of b path)."""
    if n <= 0:
        return np.zeros((0,) + a.shape, dtype=np.float32)
    frames = []
    for i in range(1, n + 1):
        w = _ease(i / (n + 1))
        frames.append((1.0 - w) * a + w * b)
    return np.stack(frames, axis=0).astype(np.float32)


def _hold(pose: np.ndarray, n: int) -> np.ndarray:
    return np.repeat(pose[None], max(int(n), 1), axis=0).astype(np.float32)


def compose_segment_pose(
    segments,
    hold_frames: int = 6,
    gap_frames: int = 10,
    word_gap_frames: int = 14,
):
    """Continuous same-person motion: hand stays up for FS, then blends to signs.

    Sequence feel: raise/hold N-I-K-I-T-H-A (handshape morphs at fixed wrist) →
    short pause → GOOD → pause → GIRL. No camera jumps, no teleporting limbs.
    """
    keys = []  # (pose, label, blend_to_next)
    for kind, value in segments:
        if kind == "fs":
            letters = [ch.upper() for ch in value if ch.upper() in CHARS]
            for li, ch in enumerate(letters):
                pose = letter_pose(ch, hold_frames=1)[0]
                keys.append((pose, f"{value.upper()}  [{ch}]  ({li+1}/{len(letters)})", "letter"))
        else:
            lex = lexical_sign(value, hold_frames=max(hold_frames, 14))
            # use full lexical path as a continuous chunk later; mark endpoints for blend-in
            keys.append((lex, f"SIGN: {value}", "lex_clip"))

    if not keys:
        idle = letter_pose("A", hold_frames=hold_frames)
        return idle, ["(empty)"] * idle.shape[0]

    pose_chunks = []
    labels = []
    prev_pose = None
    for i, (item, label, kind) in enumerate(keys):
        if kind == "lex_clip":
            clip = item  # (T,137,2)
            first = clip[0]
            if prev_pose is not None:
                blend = _lerp_poses(prev_pose, first, word_gap_frames)
                pose_chunks.append(blend)
                labels.extend([f"-> {label}"] * blend.shape[0])
            pose_chunks.append(clip)
            labels.extend([label] * clip.shape[0])
            prev_pose = clip[-1]
            # small readable hold at end of sign
            held = _hold(prev_pose, max(hold_frames // 2, 3))
            pose_chunks.append(held)
            labels.extend([label] * held.shape[0])
            continue

        # single letter keyframe
        pose = item
        if prev_pose is not None:
            blend = _lerp_poses(prev_pose, pose, gap_frames)
            pose_chunks.append(blend)
            labels.extend([label] * blend.shape[0])
        held = _hold(pose, hold_frames)
        pose_chunks.append(held)
        labels.extend([label] * held.shape[0])
        prev_pose = pose

    # settle hand slightly at the very end (same person, no cut)
    if prev_pose is not None:
        settle = _set_right_hand(_base_body(), FS_WRIST.copy(), "A", 1.1)
        blend = _lerp_poses(prev_pose, settle, 8)
        pose_chunks.append(blend)
        labels.extend([" "] * blend.shape[0])
        pose_chunks.append(_hold(settle, 4))
        labels.extend([" "] * 4)

    return np.concatenate(pose_chunks, axis=0), labels


def _spell_with_model(word: str, hold_frames: int = 6, gap_frames: int = 2):
    """Use trained Model 2 checkpoint if present."""
    from pathlib import Path

    import torch

    from src.fingerspell_model import FingerspellDecoder

    ckpt = Path(__file__).resolve().parents[1] / "checkpoints" / "fingerspell.pt"
    if not ckpt.exists():
        return None
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    chars = list(payload.get("chars", CHARS))
    char2id = {c: i for i, c in enumerate(chars)}
    model = FingerspellDecoder(num_chars=len(chars))
    model.load_state_dict(payload["model_state"])
    model.eval()
    ids = [char2id[ch.upper()] for ch in word if ch.upper() in char2id]
    if not ids:
        return None
    seq = model.generate_sequence(ids, hold_frames=hold_frames, gap_frames=gap_frames)
    return seq.cpu().numpy().astype(np.float32)


def spell_word(
    word: str,
    hold_frames: int = 6,
    gap_frames: int = 2,
    *,
    prefer_procedural: bool = False,
) -> np.ndarray:
    """Fingerspell a word; returns (T, 137, 2)."""
    if not prefer_procedural:
        learned = _spell_with_model(word, hold_frames=hold_frames, gap_frames=gap_frames)
        if learned is not None:
            return learned
    chunks = []
    for ch in word:
        if ch.upper() in CHARS:
            chunks.append(letter_pose(ch, hold_frames=hold_frames))
            if gap_frames:
                chunks.append(np.repeat(chunks[-1][:1], gap_frames, axis=0))
    if not chunks:
        return letter_pose("A", hold_frames=hold_frames)
    return np.concatenate(chunks, axis=0)


def spell_words_with_labels(
    words,
    hold_frames: int = 10,
    gap_frames: int = 3,
    word_gap_frames: int = 8,
    *,
    prefer_procedural: bool = True,
):
    """Fingerspell words and return (pose, per_frame_labels)."""
    segments = [("fs", w) for w in words if w]
    return compose_segment_pose(
        segments,
        hold_frames=hold_frames,
        gap_frames=gap_frames,
        word_gap_frames=word_gap_frames,
    )


def splice_fingerspelling(pose: np.ndarray, words_to_spell, at_frame: int | None = None) -> np.ndarray:
    """Append or insert spelled words after pose. words_to_spell: list[str]."""
    extras = [spell_word(w, prefer_procedural=True) for w in words_to_spell if w]
    if not extras:
        return pose
    spelled = np.concatenate(extras, axis=0)
    if at_frame is None:
        return np.concatenate([pose, spelled], axis=0)
    at_frame = int(np.clip(at_frame, 0, pose.shape[0]))
    return np.concatenate([pose[:at_frame], spelled, pose[at_frame:]], axis=0)
