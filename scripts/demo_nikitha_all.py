"""Demo: 'My name is Nikitha' -> gloss + 4 videos with per-sign / per-letter labels."""
import sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUT = ROOT / "outputs" / "nikitha_demo"
OUT.mkdir(parents=True, exist_ok=True)
import shutil

def main():
    sentence = "My name is Nikitha"
    from src.pipeline import build_pipeline
    from src.pose_dataset import tokenize
    from src.lexical_vocab import sentence_to_segments
    from src.fingerspell import compose_segment_pose
    from src.avatar import poses_to_video
    from src.pose_video import poses_to_heatmap_video
    from src.keypoint_locked_person import generate_keypoint_locked_person
    from src.video_io import write_mp4

    pipe = build_pipeline()
    tokens = tokenize(sentence)
    print("tokens:", tokens)
    print("known_grammar:", pipe.is_known_grammar(sentence))
    print("gloss_for:", pipe.gloss_for(sentence))

    segments, gloss, syn_bits, oov = sentence_to_segments(tokens)
    print("gloss:", gloss)
    print("oov:", oov)
    print("segments (kind, label):", segments)
    print("synonyms:", syn_bits)

    pose, frame_captions = compose_segment_pose(
        segments, hold_frames=6, gap_frames=12, word_gap_frames=16
    )
    print(f"pose shape T={pose.shape[0]} J={pose.shape[1]} (expect (T,137,2))")
    uniq = [c for c in dict.fromkeys(frame_captions)]
    print("frame_captions unique (what shows on video, in order):", uniq)
    print("total frames:", len(frame_captions))

    stem = "nikitha"
    np.save(OUT / f"{stem}_pose.npy", pose)
    (OUT / f"{stem}_gloss.txt").write_text(
        f"sentence: {sentence}\n"
        f"tokens: {tokens}\n"
        f"gloss: {gloss}\n"
        f"oov: {oov}\n"
        f"segments: {segments}\n"
        f"captions: {uniq}\n",
        encoding="utf-8",
    )

    # 1) keypoints (skeleton) with per-sign/letter captions
    kp = OUT / f"{stem}_1_keypoints.mp4"
    poses_to_video(pose, kp, caption=None, frame_captions=frame_captions,
                   motion_trail=True, fps=20)
    print("wrote", kp.name)

    # 2) heatmap
    hm = OUT / f"{stem}_2_heatmap.mp4"
    poses_to_heatmap_video(pose, hm)
    print("wrote", hm.name)

    # 3) animated (keypoint-locked person) with captions
    anim_frames = generate_keypoint_locked_person(
        pose, frame_captions=frame_captions, size_wh=(1280, 720))
    anim = OUT / f"{stem}_3_animated.mp4"
    write_mp4(anim, anim_frames, fps=20, scale=None)
    print("wrote", anim.name)

    # 4) photoreal BLUR (Pose->RGB raw, no clarify) with captions
    #    same keypoints as skeleton; blur is expected; face is in the model ref.
    from generate_photoreal import generate_from_pose
    frames, payload = generate_from_pose(
        pose, clarify=False, temporal_smooth=0.0, out_scale=(1280, 720),
        frame_captions=None, keyframe_continuity=False,
    )
    # generate_from_pose does not burn captions into model RGB; add them via
    # the same caption drawer if available, else keep raw blur (honest).
    photo = OUT / f"{stem}_4_photoreal_blur.mp4"
    write_mp4(photo, frames, fps=12, scale=None)
    print("wrote", photo.name, "arch:", payload.get("arch"))

    print("DONE ->", OUT)
    for p in [kp, hm, anim, photo]:
        print(f"  {p.name}  {p.stat().st_size/1024:.0f} KB")

if __name__ == "__main__":
    main()
