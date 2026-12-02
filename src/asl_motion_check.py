"""Heuristic: does the generated hand motion vaguely match a dictionary description?

Not a certified ASL judge — a quick numeric sanity check on (T,137,2) keypoints.
Used by the flow UI to compare "what the model drew" vs "what ASL dictionaries say".
"""

from __future__ import annotations

import re

import numpy as np

R_WRIST, L_WRIST = 4, 7
NOSE, NECK, MID_HIP = 0, 1, 8
BODY, FACE, HAND = 25, 70, 21
R_HAND0 = BODY + FACE + HAND  # 116


def _hand_xy(pose: np.ndarray):
    rw = pose[:, R_WRIST]
    rh = pose[:, R_HAND0 : R_HAND0 + HAND].mean(axis=1)
    return 0.5 * (rw + rh)


def check_gloss_motion(gloss_tok: str, pose: np.ndarray) -> dict:
    g = gloss_tok.upper().replace("_", "-")
    if pose is None or len(pose) < 3:
        return {"gloss": g, "match": None, "reason": "too few frames"}
    hand = _hand_xy(pose)
    rw, lw = pose[:, R_WRIST], pose[:, L_WRIST]
    nose = pose[:, NOSE]
    hip = pose[:, MID_HIP]
    dx = np.diff(hand[:, 0])
    dy = np.diff(hand[:, 1])
    face_band = float(np.abs(hand[:, 1] - nose[:, 1]).mean())
    lateral = float(np.std(hand[:, 0]))
    vertical = float(np.std(hand[:, 1]))
    circ = float(np.std(dx) + np.std(dy))
    upward = float(np.mean(dy < 0))
    downward = float(np.mean(dy > 0))
    forward_spread = lateral + vertical
    chest_dist = float(np.mean(np.abs(hand[:, 0] - hip[:, 0])))
    sep = np.linalg.norm(rw - lw, axis=1)
    sep_mean, sep_min = float(sep.mean()), float(sep.min())
    rev_x = int(np.sum(np.diff(np.sign(np.diff(rw[:, 0]))) != 0))
    rev_y = int(np.sum(np.diff(np.sign(np.diff(rw[:, 1]))) != 0))
    sy, ey = float(hand[0, 1]), float(hand[-1, 1])
    sx, ex = float(hand[0, 0]), float(hand[-1, 0])
    central = float(np.max(np.abs(np.concatenate([rw[:, 0], lw[:, 0]]))))

    ok, reason = None, "placeholder motion — no dictionary heuristic for this gloss (open the Lifeprint video; do not trust this motion as real ASL)"
    if g == "WHERE":
        ok, reason = lateral > 0.02, f"side-to-side spread={lateral:.3f} (need >0.02)"
    elif g == "LIBRARY":
        ok, reason = circ > 0.01 and lateral > 0.015, f"circular≈{circ:.3f}, lateral={lateral:.3f}"
    elif g == "HELP":
        ok, reason = vertical > 0.015 or upward > 0.4, f"vertical={vertical:.3f}, up_frac={upward:.2f}"
    elif g == "PLEASE":
        # chest-circle: wrist stays in chest band (y 0.0..0.45) and circles
        ok, reason = circ > 0.008 and 0.0 < float(hand[:, 1].mean()) < 0.45, f"circ={circ:.3f}, mean hand y={float(hand[:,1].mean()):.2f} (chest)"
    elif g == "WATER":
        ok, reason = sy < 0.05, f"wrist at chin (y={sy:.2f}, need <0.05; nose is -0.55, chest is +0.25)"
    elif g == "SCHOOL":
        ok, reason = sep_mean < 0.45, f"two-hand separation={sep_mean:.2f} (need hands together)"
    elif g in ("THANK-YOU", "GOOD"):
        ok, reason = sy < 0.05 and (downward > 0.35 or vertical > 0.02), f"starts at chin (y={sy:.2f}), down_frac={downward:.2f}"
    elif g in ("I", "ME"):
        ok, reason = chest_dist < 0.35, f"hand near chest line={chest_dist:.2f}"
    elif g == "YOU":
        ok, reason = forward_spread > 0.02, f"pointing spread={forward_spread:.3f}"
    elif g in ("NEED", "MUST"):
        ok, reason = downward > 0.35 or vertical > 0.015, f"down_frac={downward:.2f}, vert={vertical:.3f}"
    elif g == "GO":
        ok, reason = lateral > 0.02 or forward_spread > 0.03, f"outward motion={lateral:.3f}"
    elif g == "HOW":
        # Lifeprint: C-hand arches, knuckles touching, roll forward to palm-up.
        # 2-D check can only verify: hands stay close + central, rise slightly.
        # It CANNOT verify palm orientation, forward roll (depth) or brows.
        k = max(len(sep) // 5, 1)
        s0 = float(sep[:k].mean())
        rise = float(rw[:k, 1].mean() - rw[-k:, 1].mean())
        ok = s0 < 0.30 and sep_mean < 0.40 and central < 0.35 and rise > 0.0
        reason = (
            f"hands stay close/central (start sep {s0:.2f}, mean {sep_mean:.2f}, max|x| {central:.2f}), "
            f"rise {rise:.2f} as 2-D proxy for the forward roll. Palm-up + brows NOT verifiable in (x,y)."
        )
    elif g == "NAME":
        ok, reason = sep_min < 0.45 and rev_x >= 2, f"hands meet (min dist {sep_min:.2f}) and dominant taps twice (reversals={rev_x})"
    elif g == "WHAT":
        ok, reason = float(np.std(rw[:, 0])) > 0.02 and sep_mean > 0.3, f"both hands out, shaking sideways (std={float(np.std(rw[:, 0])):.3f})"
    elif g == "MY":
        ok, reason = abs(ex) < 0.35 and ey > 0.05, f"hand ends on chest at x={ex:.2f}, y={ey:.2f}"
    elif g == "HELLO":
        gain = float(abs(ex) - abs(sx))
        ok, reason = sy < 0.0 and gain > 0.2, f"starts at head (y={sy:.2f}), moves outward {gain:.2f}"
    elif g in ("MEETING", "CLOSED", "IMPORTANT"):
        ok, reason = sep_min < 0.35, f"closest two-hand distance={sep_min:.2f} (two-hand sign needs hands meeting)"
    elif g == "CLASS":
        ok, reason = float(sep.max()) > sep_min + 0.15, f"C-hands circle out and back (sep {sep_min:.2f}->{float(sep.max()):.2f})"
    elif g == "EASY":
        ok, reason = rev_y >= 2, f"bent hands brush up repeatedly (y-reversals={rev_y})"
    # ---- family checks for the other designed signs ----
    elif g == "GIRL":
        ok, reason = sy < 0.0 and ey > sy + 0.1, f"starts at cheek (y={sy:.2f}), moves down to chin {ey:.2f}"
    elif g == "BOY":
        ok, reason = sy < -0.1 and ey > sy + 0.1, f"starts at forehead (y={sy:.2f}), chops down to {ey:.2f}"
    elif g == "HOME":
        ok, reason = face_band < 0.35 and ey < sy, f"cheek touch (face {face_band:.2f}), mouth->ear up {sy:.2f}->{ey:.2f}"
    elif g == "WORK":
        ok, reason = rev_y >= 2 and sep_mean < 0.5, f"dominant wrist taps twice (y-reversals={rev_y})"
    elif g in ("LEARN", "STUDENT"):
        ok, reason = sy > 0.15 and ey < -0.05, f"palm-up low (y={sy:.2f}) to forehead (y={ey:.2f})"
    elif g == "TEACHER":
        ok, reason = abs(float(rw[-1, 0])) > abs(float(rw[0, 0])) + 0.08, "both hands move out from temples"
    elif g == "FRIEND":
        ok, reason = float(rw[0, 0]) < 0 and float(rw[-1, 0]) > 0, f"hands hook + swap: rw x {float(rw[0,0]):.2f}->{float(rw[-1,0]):.2f}"
    elif g in ("BYE", "LATER", "BATHROOM"):
        ok, reason = rev_x >= 2, f"wave/shake side-to-side (x-reversals={rev_x})"
    elif g == "SORRY":
        ok, reason = circ > 0.006, f"fist circles on chest (circ={circ:.3f})"
    elif g == "YES":
        ok, reason = rev_y >= 2, f"fist nods up/down (y-reversals={rev_y})"
    elif g == "NO":
        ok, reason = ex < sx - 0.08, f"hand moves out {sx:.2f}->{ex:.2f}"
    elif g == "NOT":
        ok, reason = sy < 0.05 and ex < sx - 0.1, f"thumb under chin flicks out (y={sy:.2f})"
    elif g == "MORE":
        ok, reason = sep_min < 0.35 and rev_x >= 2, f"fingertips tap together repeatedly (min sep {sep_min:.2f}, reversals={rev_x})"
    elif g in ("AGAIN", "REPEAT"):
        ok, reason = float(np.min(rw[:, 1])) < sy - 0.08 and ey > sy, f"bent hand arcs up ({float(np.min(rw[:,1])):.2f}) then taps down to {ey:.2f}"
    elif g == "BAD":
        ok, reason = ey > sy + 0.12, f"flat hand moves down/forward {sy:.2f}->{ey:.2f}"
    elif g == "COME":
        ok, reason = rev_x >= 2, f"beckoning in/out toward signer (x-reversals={rev_x})"
    elif g == "STOP":
        ok, reason = ey > sy + 0.08, f"flat hand down onto palm {sy:.2f}->{ey:.2f}"
    elif g in ("WANT", "HAVE"):
        ok, reason = ey < sy - 0.08, f"both hands pull toward body (2-D proxy: up) {sy:.2f}->{ey:.2f}"
    elif g == "LIKE":
        ok, reason = ex < sx - 0.08, f"Y-hand at chin moves forward/out {sx:.2f}->{ex:.2f}"
    elif g == "LOVE":
        ok, reason = float(np.max(rw[:, 0])) > 0.1 and float(np.min(rw[:, 0])) < -0.1, f"dominant fist crosses centre (x {float(np.min(rw[:,0])):.2f}..{float(np.max(rw[:,0])):.2f})"
    elif g == "KNOW":
        ok, reason = sy < 0.0 and ey > 0.15, f"temple (y={sy:.2f}) to palm (y={ey:.2f})"
    elif g == "WHO":
        ok, reason = circ > 0.004 and sy < 0.05, f"L circles at mouth (circ={circ:.3f}, y={sy:.2f})"
    elif g == "WHEN":
        ok, reason = rev_x >= 2, f"index fingers circle/swap (x-reversals={rev_x})"
    elif g == "WHY":
        ok, reason = sy < -0.05 and ey > sy + 0.15, f"forehead (y={sy:.2f}) pulls away/down to {ey:.2f}"
    elif g == "WE":
        ok, reason = abs(sx) < 0.3 and ex < sx - 0.15, f"point self (x={sx:.2f}) then out (x={ex:.2f})"
    elif g in ("THEY", "THERE"):
        ok, reason = ex < sx - 0.12, f"points out to side {sx:.2f}->{ex:.2f}"
    elif g == "FINISH":
        ok, reason = abs(float(rw[-1, 0])) > abs(float(rw[0, 0])) + 0.08, "both hands move out to finish"
    elif g in ("NOW", "HERE", "CAN"):
        ok, reason = ey > sy + 0.08, f"moves down {sy:.2f}->{ey:.2f}"
    elif g == "CLASSROOM":
        ok, reason = ey > sy + 0.1, f"compound moves down into room {sy:.2f}->{ey:.2f}"
    elif g == "BOOK":
        ok, reason = sep[-1] > sep[0] + 0.08, f"palms open like a book (sep {sep[0]:.2f}->{sep[-1]:.2f})"
    elif g in ("TEST", "EXAM"):
        ok, reason = ey > sy + 0.08, f"hooked fingers draw down {sy:.2f}->{ey:.2f}"
    elif g == "MORNING":
        ok, reason = ey < sy - 0.12, f"dominant hand rises like sun {sy:.2f}->{ey:.2f}"
    elif g == "HOMEWORK":
        ok, reason = sy < 0.05 and ey > 0.0, f"HOME at cheek (y={sy:.2f}) then WORK tap down to y={ey:.2f}"
    elif g == "HEAR":
        ok, reason = face_band < 0.35, f"index at ear (face {face_band:.2f})"
    elif g == "SEE":
        ok, reason = face_band < 0.4 and abs(ex) > abs(sx) + 0.1, f"V from eyes ({face_band:.2f}) moves out"
    elif g == "UNDERSTAND":
        ok, reason = sy < 0.0 and ey < sy, f"fist at forehead flicks up {sy:.2f}->{ey:.2f}"
    elif g == "LONG":
        ok, reason = ey < sy - 0.12, f"index draws up forearm {sy:.2f}->{ey:.2f}"
    elif g == "HARD":
        ok, reason = ey > sy + 0.08, f"knuckles strike down {sy:.2f}->{ey:.2f}"
    elif g == "FOOD":
        ok, reason = sy < 0.05 and rev_y >= 2, f"mouth-to-palm repeatedly (y={sy:.2f}, y-reversals={rev_y})"
    elif g == "COFFEE":
        ok, reason = circ > 0.004, f"fist grinds in small circle (circ={circ:.3f})"
    elif g == "TIME":
        ok, reason = rev_y >= 2, f"index taps wrist twice (y-reversals={rev_y})"
    elif g == "TOMORROW":
        ok, reason = sy < 0.05 and ex < sx - 0.08, f"thumb at cheek arcs forward (y={sy:.2f})"
    elif g in ("MONDAY", "TUESDAY", "WEDNESDAY", "FRIDAY", "SATURDAY", "SUNDAY"):
        ok, reason = circ > 0.004, f"initialized hand makes small circle (circ={circ:.3f})"
    elif g == "STUDY":
        ok, reason = rev_x >= 2 and sep_mean < 0.7, f"dominant fingers wiggle at book hand (x-reversals={rev_x})"
    return {"gloss": g, "match": (bool(ok) if ok is not None else None), "reason": reason}


_SIGN_RE = re.compile(r"^SIGN:\s*(.+)$")
_FS_RE = re.compile(r"^(.+?)\s+\[(.)\]\s+\((\d+)/(\d+)\)$")


def segments_from_captions(captions):
    """Group per-frame captions → [{'kind','label','start','end', ...}]."""
    out = []
    if not captions:
        return out
    cur = None
    for i, c in enumerate(captions):
        c = (c or "").strip()
        label = c[2:].strip() if c.startswith("->") else c
        m = _SIGN_RE.match(label)
        f = _FS_RE.match(label)
        if m:
            key = ("sign", m.group(1).strip().upper())
        elif f:
            key = ("letter", f.group(1).strip().upper(), f.group(2), int(f.group(3)), int(f.group(4)))
        else:
            cur = None
            continue
        if cur is not None and cur["key"] == key:
            cur["end"] = i + 1
        else:
            cur = {"key": key, "start": i, "end": i + 1}
            out.append(cur)
    res = []
    for seg in out:
        k = seg["key"]
        if k[0] == "sign":
            res.append({"kind": "sign", "label": k[1], "start": seg["start"], "end": seg["end"]})
        else:
            res.append(
                {
                    "kind": "letter",
                    "label": k[1],
                    "letter": k[2],
                    "idx": k[3],
                    "n": k[4],
                    "start": seg["start"],
                    "end": seg["end"],
                }
            )
    return res


def checks_for_sentence(pose: np.ndarray, captions):
    """Return per-sign checks (letters are listed separately)."""
    segs = segments_from_captions(captions)
    signs, letters = [], []
    for s in segs:
        if s["kind"] == "sign":
            r = check_gloss_motion(s["label"], pose[s["start"] : s["end"]])
            r.update(start=s["start"], end=s["end"])
            signs.append(r)
        else:
            letters.append(s)
    return signs, letters
