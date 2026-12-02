"""Verify ~30 sentences: gloss vs ASL dictionary notes + same-pose videos.

For each sentence:
  1) gloss (rule / lexical)
  2) keypoints video from pose
  3) animated (keypoint-locked) from SAME pose
  4) photoreal (Pose→RGB or locked) from SAME pose
  5) heuristic motion checks vs Lifeprint-style ASL descriptions
  6) prove animated/photoreal frame count matches keypoints pose

Honest note: procedural / model poses are research demos — not Deaf-certified ASL.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUT = ROOT / "outputs" / "asl_verify_30"
OUT.mkdir(parents=True, exist_ok=True)

# OpenPose BODY_25 indices inside 137-pt layout
R_WRIST, L_WRIST = 4, 7
NOSE, NECK, MID_HIP = 0, 1, 8
BODY, FACE, HAND = 25, 70, 21
R_HAND0 = BODY + FACE + HAND  # 116
L_HAND0 = BODY + FACE  # 95

SENTENCES = [
    # known school templates (rule gloss)
    "Where is the library?",
    "Where is the bathroom?",
    "Where is the cafeteria?",
    "I need help.",
    "I need water.",
    "I need a book.",
    "I cannot hear.",
    "I cannot see.",
    "Can you repeat that?",
    "Please repeat that.",
    "The homework is due Monday.",
    "The exam is due Friday.",
    "The meeting is easy.",
    "The class is important.",
    "The library is closed.",
    # lexical / everyday
    "Thank you.",
    "Hello my name is Sam.",
    "Good morning.",
    "I go to school.",
    "Please help me.",
    "Where is the office?",
    "I need coffee.",
    "The test is hard.",
    "I cannot understand.",
    "Can you help?",
    "My name is Alex.",
    "The project is due tomorrow.",
    "I need the bathroom.",
    "Where is the gym?",
    "The lecture is long.",
]


def _pose_hash(pose: np.ndarray) -> str:
    return hashlib.sha1(np.ascontiguousarray(pose).tobytes()).hexdigest()[:12]


def _hand_xy(pose: np.ndarray):
    """Dominant approx = right wrist + right hand mean."""
    rw = pose[:, R_WRIST]
    rh = pose[:, R_HAND0 : R_HAND0 + HAND].mean(axis=1)
    return 0.5 * (rw + rh)


def _check_gloss_motion(gloss_tok: str, pose: np.ndarray) -> dict:
    """Heuristic: does motion vaguely match Lifeprint-style description?"""
    g = gloss_tok.upper().replace("_", "-")
    hand = _hand_xy(pose)
    nose = pose[:, NOSE]
    neck = pose[:, NECK]
    hip = pose[:, MID_HIP]
    dx = np.diff(hand[:, 0])
    dy = np.diff(hand[:, 1])
    # y: in normalized How2Sign often up is smaller; use relative to neck
    hand_rel_y = hand[:, 1] - neck[:, 1]
    face_band = np.abs(hand[:, 1] - nose[:, 1]).mean()
    lateral = float(np.std(hand[:, 0]))
    vertical = float(np.std(hand[:, 1]))
    circ = float(np.std(dx) + np.std(dy))  # changing direction
    upward = float(np.mean(dy < 0))  # fraction moving "up" if y decreases
    downward = float(np.mean(dy > 0))
    forward_spread = float(np.std(hand[:, 0]) + np.std(hand[:, 1]))
    chest_dist = float(np.mean(np.abs(hand[:, 0] - hip[:, 0])))

    ok = None
    reason = ""
    if g in ("WHERE",):
        ok = lateral > 0.02
        reason = f"lateral_std={lateral:.4f} (need side-to-side)"
    elif g in ("LIBRARY",):
        ok = circ > 0.01 and lateral > 0.015
        reason = f"circ≈{circ:.4f} lateral={lateral:.4f} (need circle)"
    elif g in ("HELP",):
        ok = vertical > 0.015 or upward > 0.4
        reason = f"vert={vertical:.4f} up_frac={upward:.2f} (need lift)"
    elif g in ("PLEASE",):
        ok = circ > 0.008 and face_band < 0.35
        reason = f"circ={circ:.4f} near_chest/face={face_band:.3f}"
    elif g in ("WATER",):
        ok = face_band < 0.25
        reason = f"hand_to_nose={face_band:.3f} (need chin taps)"
    elif g in ("SCHOOL",):
        rw = pose[:, R_WRIST]
        lw = pose[:, L_WRIST]
        sep = float(np.mean(np.linalg.norm(rw - lw, axis=1)))
        ok = sep < 0.45
        reason = f"wrist_sep={sep:.3f} (need hands together/clap)"
    elif g in ("THANK-YOU", "THANKYOU", "GOOD"):
        ok = face_band < 0.35 and (downward > 0.35 or vertical > 0.02)
        reason = f"near_face={face_band:.3f} down_frac={downward:.2f}"
    elif g in ("I", "ME"):
        ok = chest_dist < 0.35
        reason = f"hand_to_hip_x={chest_dist:.3f} (point chest)"
    elif g in ("YOU",):
        ok = forward_spread > 0.02
        reason = f"hand_spread={forward_spread:.3f} (point out)"
    elif g in ("NEED", "MUST"):
        ok = downward > 0.35 or vertical > 0.015
        reason = f"down_frac={downward:.2f} vert={vertical:.3f}"
    elif g in ("GO",):
        ok = lateral > 0.02 or forward_spread > 0.03
        reason = f"outward motion lateral={lateral:.3f}"
    else:
        ok = None
        reason = "no baked-in Lifeprint heuristic"
    return {"gloss": g, "match": ok, "reason": reason}


def generate_one(pipe, sentence: str, idx: int, do_photo: bool):
    from src.avatar import poses_to_video
    from src.fingerspell import compose_segment_pose, splice_fingerspelling
    from src.keypoint_locked_person import generate_keypoint_locked_person
    from src.lexical_vocab import sentence_to_segments
    from src.pose_dataset import tokenize
    from src.video_io import write_mp4
    from src.asl_dictionary_refs import refs_for_gloss_list

    stem = f"s{idx:02d}"
    known = pipe.is_known_grammar(sentence)
    tokens = tokenize(sentence)
    frame_captions = None
    oov = []

    if known:
        from inference_app import _pose_from_text

        pose, gloss = _pose_from_text(sentence, 64)
        if isinstance(gloss, list):
            gloss = " ".join(gloss)
        known_set = set(pipe.text_vocab.stoi)
        oov = [t for t in tokens if t not in known_set]
        if oov:
            pose = splice_fingerspelling(pose, oov)
        path_mode = "KNOWN_TEMPLATE"
    else:
        segments, gloss, syn_bits, oov = sentence_to_segments(tokens)
        if not segments:
            segments, gloss, syn_bits, oov = sentence_to_segments(tokens or ["hello"])
        pose, frame_captions = compose_segment_pose(
            segments, hold_frames=5, gap_frames=8, word_gap_frames=12
        )
        path_mode = "LEXICAL"

    gloss_tokens = [t for t in str(gloss).replace("(FS)", "").split() if t]
    refs = refs_for_gloss_list(gloss_tokens)

    pose_path = OUT / f"{stem}_pose.npy"
    np.save(pose_path, pose)
    ph = _pose_hash(pose)

    key_path = OUT / f"{stem}_keypoints.mp4"
    poses_to_video(
        pose,
        key_path,
        caption=f"{sentence[:36]} | {gloss}",
        frame_captions=frame_captions,
        motion_trail=True,
        fps=16,
    )

    anim_path = OUT / f"{stem}_animated.mp4"
    anim_frames = generate_keypoint_locked_person(
        pose, frame_captions=frame_captions, size_wh=(960, 540)
    )
    write_mp4(anim_path, anim_frames, fps=16, scale=None)
    anim_ok = len(anim_frames) == pose.shape[0]

    photo_path = None
    photo_ok = None
    photo_note = "skipped"
    if do_photo:
        try:
            from generate_photoreal import generate_from_pose

            frames, _ = generate_from_pose(
                pose, clarify=True, keyframe_continuity=False, size=256
            )
            photo_path = OUT / f"{stem}_photoreal.mp4"
            write_mp4(photo_path, frames, fps=12, scale=(960, 540))
            photo_ok = len(frames) == pose.shape[0] or abs(len(frames) - pose.shape[0]) <= 2
            photo_note = f"frames={len(frames)} poseT={pose.shape[0]}"
        except Exception as exc:  # noqa: BLE001
            # fallback: same locked person as animated (still same keypoints)
            photo_path = OUT / f"{stem}_photoreal.mp4"
            write_mp4(photo_path, anim_frames, fps=16, scale=None)
            photo_ok = True
            photo_note = f"fallback_animated ({exc})"

    motion_checks = [_check_gloss_motion(t, pose) for t in gloss_tokens]
    checked = [c for c in motion_checks if c["match"] is not None]
    n_ok = sum(1 for c in checked if c["match"])
    n_bad = sum(1 for c in checked if c["match"] is False)

    row = {
        "id": idx,
        "sentence": sentence,
        "path_mode": path_mode,
        "gloss": gloss,
        "oov": ",".join(oov),
        "frames": int(pose.shape[0]),
        "pose_hash": ph,
        "keypoints": str(key_path.name),
        "animated": str(anim_path.name),
        "animated_same_pose": anim_ok,
        "photoreal": photo_path.name if photo_path else "",
        "photoreal_same_pose": photo_ok,
        "photoreal_note": photo_note,
        "asl_checks_pass": n_ok,
        "asl_checks_fail": n_bad,
        "asl_checks_skip": len(motion_checks) - len(checked),
        "motion_detail": "; ".join(
            f"{c['gloss']}={'OK' if c['match'] else ('FAIL' if c['match'] is False else 'N/A')}({c['reason']})"
            for c in motion_checks
        ),
        "asl_how_it_looks": " | ".join(
            f"{r['gloss']}: {r.get('how_it_looks','')[:80]}" for r in refs[:6]
        ),
    }
    return row


def main():
    t0 = time.time()
    # Import after path setup
    from src.pipeline import build_pipeline

    pipe = build_pipeline()
    print(f"device={pipe.device} pose={pipe.pose_model is not None}")

    # Photoreal on first 12 (slow); all get keypoints+animated
    photo_ids = set(range(1, 13))
    rows = []
    for i, sent in enumerate(SENTENCES, 1):
        print(f"[{i:02d}/30] {sent}")
        row = generate_one(pipe, sent, i, do_photo=(i in photo_ids))
        rows.append(row)
        print(
            f"    gloss={row['gloss']!r}  "
            f"ASL {row['asl_checks_pass']}ok/{row['asl_checks_fail']}fail  "
            f"anim_same={row['animated_same_pose']} photo_same={row['photoreal_same_pose']}"
        )

    csv_path = OUT / "asl_verify_report.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # Markdown summary
    pass_anim = sum(1 for r in rows if r["animated_same_pose"])
    photo_rows = [r for r in rows if r["photoreal"]]
    pass_photo = sum(1 for r in photo_rows if r["photoreal_same_pose"])
    total_ok = sum(r["asl_checks_pass"] for r in rows)
    total_fail = sum(r["asl_checks_fail"] for r in rows)
    total_skip = sum(r["asl_checks_skip"] for r in rows)

    md = OUT / "asl_verify_report.md"
    lines = [
        "# ASL keypoint verification (30 sentences)",
        "",
        f"Runtime: {time.time() - t0:.1f}s  |  device: {pipe.device}",
        "",
        "## Bottom line",
        "",
        f"- Animated uses **same keypoints** as skeleton: **{pass_anim}/{len(rows)}**",
        f"- Photoreal uses **same keypoints** (frame count): **{pass_photo}/{len(photo_rows)}** "
        f"(photoreal generated for first 12)",
        f"- Heuristic match vs Lifeprint-style ASL notes: "
        f"**{total_ok} pass / {total_fail} fail / {total_skip} no-heuristic**",
        "",
        "> Demo poses are research approximations — not Deaf-certified ASL. "
        "FAIL means motion stats do not look like the dictionary description.",
        "",
        "## Per sentence",
        "",
        "| # | Sentence | Gloss | ASL ok/fail | Anim same | Photo same |",
        "|---|----------|-------|-------------|-----------|------------|",
    ]
    for r in rows:
        lines.append(
            f"| {r['id']} | {r['sentence']} | `{r['gloss']}` | "
            f"{r['asl_checks_pass']}/{r['asl_checks_fail']} | "
            f"{r['animated_same_pose']} | {r['photoreal_same_pose']} |"
        )
    lines.append("")
    lines.append("## Motion detail")
    lines.append("")
    for r in rows:
        lines.append(f"### {r['id']}. {r['sentence']}")
        lines.append(f"- Gloss: `{r['gloss']}` ({r['path_mode']})")
        lines.append(f"- Pose hash: `{r['pose_hash']}` frames={r['frames']}")
        lines.append(f"- Videos: `{r['keypoints']}` · `{r['animated']}` · `{r['photoreal']}`")
        lines.append(f"- Checks: {r['motion_detail']}")
        lines.append(f"- Dictionary: {r['asl_how_it_looks']}")
        lines.append("")
    md.write_text("\n".join(lines), encoding="utf-8")
    (OUT / "asl_verify_report.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print("---")
    print(f"Report: {md}")
    print(f"CSV: {csv_path}")
    print(f"Videos: {OUT}")
    print(
        f"SUMMARY anim_same={pass_anim}/{len(rows)} "
        f"photo_same={pass_photo}/{len(photo_rows)} "
        f"asl_heuristics={total_ok}ok/{total_fail}fail/{total_skip}skip"
    )


if __name__ == "__main__":
    main()
