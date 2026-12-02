"""School demo pack: actual sign video | keypoints | your photoreal generation."""

from __future__ import annotations

import csv
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from generate_photoreal import generate_from_pose  # noqa: E402
from src.avatar import poses_to_video, render_frame  # noqa: E402
from src.pose_condition import render_pose_condition  # noqa: E402
from src.video_io import write_mp4  # noqa: E402

OUT = ROOT / "outputs" / "school_demo"


def _label_bar(text: str, width: int, height: int = 48) -> np.ndarray:
    img = Image.new("RGB", (width, height), (20, 20, 20))
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arial.ttf", 22)
    except Exception:
        font = ImageFont.load_default()
    draw.text((12, 12), text, fill=(255, 255, 255), font=font)
    return np.asarray(img)


def _resize(frame: np.ndarray, w: int, h: int) -> np.ndarray:
    return np.asarray(Image.fromarray(frame).convert("RGB").resize((w, h), Image.LANCZOS))


def _read_all_frames(video: Path, n_pose: int) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or n_pose
    idxs = np.linspace(0, max(total - 1, 0), n_pose).astype(int)
    frames = []
    for t in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t))
        ok, fr = cap.read()
        if not ok or fr is None:
            fr = np.zeros((720, 1280, 3), dtype=np.uint8)
        else:
            fr = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
        frames.append(fr)
    cap.release()
    return frames


def _pick_clip():
    """Prefer locked signer clip with RGB + pose; else first val pair."""
    clips_file = ROOT / "assets" / "signer" / "signer_clips.txt"
    train_index = ROOT / "Dataset" / "How2sign" / "packed" / "train_index.csv"
    train_rgb = ROOT / "Dataset" / "How2sign" / "train_rgb_front"
    if clips_file.exists() and train_index.exists():
        names = [ln.strip() for ln in clips_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        rows = {r["sentence_name"]: r for r in csv.DictReader(train_index.open(encoding="utf-8"))}
        # Prefer demo_pose source if present
        demo = ROOT / "assets" / "signer" / "demo_pose.npy"
        preferred = [
            "0C_NjyLtHwc_5-8-rgb_front",
            "0C_NjyLtHwc_40-8-rgb_front",
            "0C_NjyLtHwc_0-8-rgb_front",
        ]
        for name in preferred + names:
            row = rows.get(name)
            if not row:
                continue
            pose_path = ROOT / row["path"]
            video = train_rgb / f"{name}.mp4"
            if pose_path.exists() and video.exists():
                return {
                    "name": name,
                    "sentence": row.get("sentence", ""),
                    "pose_path": pose_path,
                    "video_path": video,
                    "split": "train",
                }
    # val fallback
    val_index = ROOT / "Dataset" / "How2sign" / "packed" / "val_index.csv"
    val_rgb = ROOT / "Dataset" / "How2sign" / "val_rgb_front"
    with val_index.open(encoding="utf-8") as handle:
        row = next(csv.DictReader(handle))
    name = row["sentence_name"]
    return {
        "name": name,
        "sentence": row.get("sentence", ""),
        "pose_path": ROOT / row["path"],
        "video_path": val_rgb / f"{name}.mp4",
        "split": "val",
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    clip = _pick_clip()
    pose = np.load(clip["pose_path"]).astype(np.float32)
    # Keep school demo short (~4–5s at 12fps)
    max_frames = 60
    if pose.shape[0] > max_frames:
        idxs = np.linspace(0, pose.shape[0] - 1, max_frames).astype(int)
        pose = pose[idxs]
    else:
        idxs = np.arange(pose.shape[0])

    print("clip:", clip["name"], flush=True)
    print("sentence:", clip["sentence"][:120], flush=True)
    print("pose frames:", pose.shape[0], flush=True)

    # 1) Actual sign-language RGB
    real_frames_full = _read_all_frames(clip["video_path"], n_pose=int(np.load(clip["pose_path"]).shape[0]))
    if len(idxs) != len(real_frames_full):
        real_frames = [real_frames_full[i] for i in idxs]
    else:
        real_frames = real_frames_full
    real_path = OUT / "1_actual_sign_language.mp4"
    write_mp4(real_path, real_frames, fps=12, scale=(1280, 720))
    shutil.copy2(clip["video_path"], OUT / "1_actual_sign_language_source.mp4")

    # 2) Keypoints from the same clip's OpenPose pack (+ model avatar render)
    key_path = OUT / "2_keypoints_skeleton.mp4"
    poses_to_video(pose, key_path)
    # also OpenPose-style condition render video
    cond_frames = [render_pose_condition(pose[t], width=640, height=368) for t in range(pose.shape[0])]
    write_mp4(OUT / "2_keypoints_openpose.mp4", cond_frames, fps=12, scale=(1280, 720))
    np.save(OUT / "2_keypoints.npy", pose)

    # 3) YOUR photoreal generation from those keypoints
    gen_frames, payload = generate_from_pose(pose, clarify=True)
    gen_path = OUT / "3_photoreal_generated.mp4"
    write_mp4(gen_path, gen_frames, fps=12, scale=(1280, 720))

    # 4) Side-by-side: Actual | Keypoints | Photoreal
    panel_w, panel_h = 640, 368
    compare = []
    for t in range(pose.shape[0]):
        a = _resize(real_frames[t], panel_w, panel_h)
        b = _resize(render_frame(pose[t]), panel_w, panel_h)
        c = _resize(gen_frames[t], panel_w, panel_h)
        row = np.concatenate([a, b, c], axis=1)
        bar = np.concatenate(
            [
                _label_bar("1) Actual sign language", panel_w),
                _label_bar("2) Keypoints (skeleton)", panel_w),
                _label_bar("3) Your photoreal model", panel_w),
            ],
            axis=1,
        )
        compare.append(np.concatenate([bar, row], axis=0))
    compare_path = OUT / "0_SCHOOL_COMPARE_actual_keypoints_photoreal.mp4"
    write_mp4(compare_path, compare, fps=12)

    meta = {
        "sentence": clip["sentence"],
        "clip_name": clip["name"],
        "split": clip["split"],
        "frames": int(pose.shape[0]),
        "photoreal_arch": payload.get("arch"),
        "photoreal_epoch": payload.get("epoch"),
        "files": {
            "compare": str(compare_path.relative_to(ROOT)),
            "actual": str(real_path.relative_to(ROOT)),
            "keypoints": str(key_path.relative_to(ROOT)),
            "photoreal": str(gen_path.relative_to(ROOT)),
            "keypoints_npy": "outputs/school_demo/2_keypoints.npy",
        },
    }
    (OUT / "README_SCHOOL.txt").write_text(
        "\n".join(
            [
                "LipSign / Text-to-Sign — School demo",
                "===================================",
                "",
                f"Sentence: {clip['sentence']}",
                f"How2Sign clip: {clip['name']}",
                "",
                "Watch this first:",
                "  0_SCHOOL_COMPARE_actual_keypoints_photoreal.mp4",
                "    Left  = actual sign-language video (How2Sign)",
                "    Middle= keypoints / skeleton from that clip",
                "    Right = YOUR photoreal generation from keypoints",
                "",
                "Individual files:",
                "  1_actual_sign_language.mp4",
                "  2_keypoints_skeleton.mp4",
                "  2_keypoints_openpose.mp4",
                "  2_keypoints.npy",
                "  3_photoreal_generated.mp4",
                "",
                "Note: photoreal = generated by your pose→RGB model (not a copy of the real video).",
                "",
            ]
        ),
        encoding="utf-8",
    )
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2), flush=True)
    print("SCHOOL DEMO READY:", OUT, flush=True)


if __name__ == "__main__":
    main()
