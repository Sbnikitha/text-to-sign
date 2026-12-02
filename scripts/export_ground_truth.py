"""Export real How2Sign ground-truth videos for known statements (verification)."""

from __future__ import annotations

import csv
import json
import re
import shutil
import sys
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "ground_truth"
OUT.mkdir(parents=True, exist_ok=True)

# Statements we want GT for. Campus grammar often has NO exact How2Sign clip.
QUERIES = [
    "We're going to work on a arm drill that will help you have graceful hand movements in front of you.",
    "I call it painting the wall.",
    "And just let those fingers relax.",
    "Let the wrist do all the leading.",
    "Okay so now that we have our button off.",
    "We have our needle threaded.",
    "So we're going to go up and down; let's switch hands, down and up; down and up.",
    "Do it very mechanically at first and then slowly soften it out as you feel comfortable.",
    "It's real easy to actually get your fingers to lead, so try not to let them do that.",
    "Now together you're going to go opposite.",
    # softer / near matches we still export if score high enough
    "The meeting is easy.",
    "I need water.",
    "Can you repeat that?",
    "I need help.",
    "Where is the library?",
    "The homework is due monday.",
    "I cannot hear.",
    "The class is cancelled.",
    "Hello my name is Sam.",
]


def norm(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def safe_name(s: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "_", s.strip())[:60].strip("_")
    return s or "clip"


def load_rows():
    rows = []
    for split in ("train", "val", "test"):
        idx = ROOT / "Dataset" / "How2sign" / "packed" / f"{split}_index.csv"
        if not idx.exists():
            continue
        rgb_dirs = [
            ROOT / "Dataset" / "How2sign" / f"{split}_rgb_front",
            ROOT / "Dataset" / "How2sign" / "train_rgb_front",
            ROOT / "Dataset" / "How2sign" / "val_rgb_front",
        ]
        with idx.open(encoding="utf-8") as handle:
            for r in csv.DictReader(handle):
                name = r["sentence_name"]
                video = None
                for d in rgb_dirs:
                    p = d / f"{name}.mp4"
                    if p.exists():
                        video = p
                        break
                rows.append(
                    {
                        "split": split,
                        "name": name,
                        "sentence": r["sentence"],
                        "video": video,
                        "pose": ROOT / r["path"],
                    }
                )
    return rows


def best_match(query: str, rows):
    nq = norm(query)
    best = None
    best_sc = -1.0
    for r in rows:
        if r["video"] is None:
            continue
        sc = SequenceMatcher(None, nq, norm(r["sentence"])).ratio()
        if sc > best_sc:
            best_sc = sc
            best = r
    return best, best_sc


def main():
    rows = load_rows()
    print(f"rows={len(rows)} with_video={sum(1 for r in rows if r['video'])}", flush=True)
    manifest = []
    lines = [
        "Ground-truth real sign videos for verification",
        "==============================================",
        "",
        "EXACT = sentence matches How2Sign (use these to verify).",
        "NEAR  = closest How2Sign clip (NOT the same words — campus phrases often missing).",
        "NONE  = no usable RGB on disk.",
        "",
    ]

    for i, q in enumerate(QUERIES, 1):
        best, sc = best_match(q, rows)
        if best is None:
            status = "NONE"
            lines.append(f"{i:02d}. [{status}] QUERY: {q}")
            lines.append("    (no RGB match on disk)")
            lines.append("")
            continue
        status = "EXACT" if sc >= 0.97 else ("NEAR" if sc >= 0.75 else "WEAK")
        folder = OUT / f"{i:02d}_{status}_{safe_name(q)}"
        folder.mkdir(parents=True, exist_ok=True)
        dest_vid = folder / "ground_truth.mp4"
        shutil.copy2(best["video"], dest_vid)
        # copy pose if present
        if best["pose"].exists():
            shutil.copy2(best["pose"], folder / "keypoints.npy")
        (folder / "query.txt").write_text(q + "\n", encoding="utf-8")
        (folder / "gt_sentence.txt").write_text(best["sentence"] + "\n", encoding="utf-8")
        meta = {
            "query": q,
            "status": status,
            "score": round(sc, 4),
            "gt_sentence": best["sentence"],
            "clip_name": best["name"],
            "split": best["split"],
            "video": str(dest_vid.relative_to(ROOT)),
        }
        (folder / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        manifest.append(meta)
        lines.append(f"{i:02d}. [{status} score={sc:.2f}] QUERY: {q}")
        lines.append(f"    GT: {best['sentence']}")
        lines.append(f"    file: {dest_vid.relative_to(ROOT)}")
        lines.append("")
        print(f"{status} {sc:.2f} -> {dest_vid}", flush=True)

    (OUT / "README_GROUND_TRUTH.txt").write_text("\n".join(lines), encoding="utf-8")
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("DONE", OUT, flush=True)


if __name__ == "__main__":
    main()
