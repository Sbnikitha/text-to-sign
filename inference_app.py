"""LipSign inference screen — text → gloss → keypoints → photoreal."""

from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("PYTHONPATH", str(ROOT))

OUT = ROOT / "outputs" / "inference_ui"
OUT.mkdir(parents=True, exist_ok=True)

_pipe = None


def get_pipe():
    global _pipe
    if _pipe is None:
        from src.pipeline import build_pipeline

        _pipe = build_pipeline()
    return _pipe


def _amplify_motion(pose: np.ndarray, gain: float = 4.0) -> np.ndarray:
    """Exaggerate frame-to-frame motion for clearer skeleton playback."""
    mean = pose.mean(axis=0, keepdims=True)
    out = mean + (pose - mean) * float(gain)
    return np.clip(out, -2.5, 2.5).astype(np.float32)


def _pose_from_text(sentence: str, num_frames: int):
    from src.dataset import Vocab
    from src.pose_dataset import tokenize

    pipe = get_pipe()
    if pipe.pose_model is None:
        raise RuntimeError("Missing progressive_pose.pt — train pose model first.")
    ids = [pipe.text_vocab.stoi[Vocab.SOS]]
    unk = pipe.text_vocab.stoi[Vocab.UNK]
    ids.extend(pipe.text_vocab.stoi.get(t, unk) for t in tokenize(sentence))
    ids.append(pipe.text_vocab.stoi[Vocab.EOS])
    batch = torch.tensor([ids], dtype=torch.long, device=pipe.device)
    frames = num_frames or pipe.default_frames
    pose = pipe.pose_model.generate(batch, num_frames=frames)[0].cpu().numpy()
    gloss = pipe.gloss_for(sentence)
    return pose, gloss


def run_inference(sentence: str, style: str, num_frames: int, spell_oov: bool):
    sentence = (sentence or "").strip()
    if not sentence:
        return None, None, None, "Enter an English sentence."

    pipe = get_pipe()
    num_frames = int(num_frames) if num_frames else pipe.default_frames

    from src.avatar import poses_to_video
    from src.fingerspell import compose_segment_pose, splice_fingerspelling
    from src.lexical_vocab import known_vocab_count, sentence_to_segments
    from src.pose_dataset import tokenize

    known_grammar = pipe.is_known_grammar(sentence)
    tokens = tokenize(sentence)
    frame_captions = None
    oov = []
    synonym_note = ""

    if known_grammar:
        # Known school templates: use pose model (+ optional OOV splice).
        pose, gloss = _pose_from_text(sentence, num_frames)
        if isinstance(gloss, list):
            gloss = " ".join(gloss)
        if spell_oov:
            known = set(pipe.text_vocab.stoi)
            oov = [t for t in tokens if t not in known]
            if oov:
                pose = splice_fingerspelling(pose, oov)
        display_pose = pose
        caption = f"{sentence[:40]} | {gloss}"
        grammar_line = "KNOWN template (rule gloss + pose model)"
    else:
        # Lexical vocabulary for most words; fingerspell only unknown (e.g. names).
        segments, gloss, syn_bits, oov = sentence_to_segments(tokens)
        if not segments:
            segments, gloss, syn_bits, oov = sentence_to_segments(tokens or ["hello"])
        pose, frame_captions = compose_segment_pose(
            segments,
            hold_frames=6,
            gap_frames=12,
            word_gap_frames=16,
        )
        synonym_note = ", ".join(dict.fromkeys(syn_bits))
        display_pose = pose
        caption = None
        n_lex = sum(1 for k, _ in segments if k == "lex")
        n_fs = sum(1 for k, _ in segments if k == "fs")
        grammar_line = (
            f"LEXICAL vocab ({known_vocab_count()} words) — "
            f"{n_lex} sign(s), {n_fs} fingerspelled"
        )

    vid_fps = 20 if not known_grammar else 16
    stem = f"ui_{int(time.time() * 1000) % 10_000_000}_{abs(hash(sentence + style)) % 100000}"
    key_path = OUT / f"{stem}_keypoints.mp4"
    np.save(OUT / f"{stem}_pose.npy", pose)
    poses_to_video(
        display_pose,
        key_path,
        caption=caption,
        frame_captions=frame_captions,
        motion_trail=True,
        fps=vid_fps,
    )

    photo_path = None
    if style in ("photoreal", "both"):
        from src.keypoint_locked_person import generate_keypoint_locked_person
        from src.video_io import write_mp4

        # Same keypoints as skeleton: real face/torso + arms/hands driven by pose
        frames = generate_keypoint_locked_person(
            pose,
            frame_captions=frame_captions,
            size_wh=(1280, 720),
        )
        photo_path = OUT / f"{stem}_photoreal.mp4"
        write_mp4(photo_path, frames, fps=vid_fps, scale=None)

    heatmap_path = None
    if style in ("heatmap", "both", "skeleton+heatmap"):
        from src.pose_video import poses_to_heatmap_video

        heatmap_path = OUT / f"{stem}_heatmap.mp4"
        poses_to_heatmap_video(pose, heatmap_path)

    motion = float(np.mean(np.linalg.norm(np.diff(pose, axis=0), axis=-1))) if pose.shape[0] > 1 else 0.0
    syn_line = f"\n\n**Synonyms:** {synonym_note}" if synonym_note else ""
    photo_line = ""
    if photo_path:
        photo_line = (
            f"\n\n**Photoreal:** real person locked to same keypoints "
            f"`{Path(photo_path).name}`"
        )
    info = (
        f"**Sentence:** {sentence}\n\n"
        f"**Grammar:** {grammar_line}\n\n"
        f"**Gloss:** {gloss}\n\n"
        f"**Frames:** {pose.shape[0]}  |  points: {pose.shape[1]}  |  motion={motion:.4f}\n\n"
        f"**Fingerspelled:** {', '.join(oov) if oov else '(none)'}"
        f"{syn_line}"
        f"{photo_line}\n\n"
        f"**Device:** {pipe.device}\n\n"
        f"**Keypoints video:** `{key_path.name}`"
    )
    return str(key_path), (str(photo_path) if photo_path else None), (str(heatmap_path) if heatmap_path else None), info


def _vocab_panel_markdown() -> str:
    """Full lexical vocabulary listed under the inference screen."""
    from src.lexical_vocab import LEXICAL_MAP, VOCAB_FILE, known_vocab_count

    # Group by gloss so synonyms collapse under one sign
    gloss_to_words: dict[str, list[str]] = {}
    for eng, gloss in LEXICAL_MAP.items():
        gloss_to_words.setdefault(gloss, []).append(eng)
    for gloss in gloss_to_words:
        gloss_to_words[gloss] = sorted(set(gloss_to_words[gloss]))

    lines = [
        f"## ASL lexical vocabulary in LipSign ({known_vocab_count()} English forms → {len(gloss_to_words)} glosses)",
        "",
        "Words below become **signs** (not fingerspelled). Names / unknown words are fingerspelled.",
        "This is LipSign’s loaded lexicon for demos — **not** a claim of complete certified ASL.",
        f"Source file: `{VOCAB_FILE.as_posix()}`",
        "",
    ]
    # Compact chips by starting letter of gloss
    for gloss in sorted(gloss_to_words):
        words = ", ".join(gloss_to_words[gloss])
        lines.append(f"- **{gloss}** ← {words}")
    return "\n".join(lines)


def build_ui():
    import gradio as gr

    with gr.Blocks(
        title="LipSign Inference",
        theme=gr.themes.Soft(primary_hue="teal", secondary_hue="gray"),
        css="""
        .title { font-size: 1.8rem; font-weight: 700; margin-bottom: 0.2rem; }
        .sub { opacity: 0.8; margin-bottom: 1rem; }
        .vocab-box textarea { font-family: ui-monospace, Consolas, monospace; font-size: 12px; }
        """,
    ) as demo:
        gr.HTML(
            """
            <div class="title">LipSign — Text → Sign Inference</div>
            <div class="sub">English → gloss → keypoints (your models). Photoreal optional.</div>
            """
        )
        with gr.Row():
            with gr.Column(scale=1):
                sentence = gr.Textbox(
                    label="English sentence",
                    value="The meeting is easy.",
                    lines=2,
                    placeholder="Type a sentence…",
                )
                style = gr.Radio(
                    choices=["keypoints", "photoreal", "both", "heatmap"],
                    value="both",
                    label="Output (photoreal = same keypoints as skeleton)",
                )
                frames = gr.Slider(24, 120, value=64, step=8, label="Pose frames")
                spell = gr.Checkbox(value=True, label="Fingerspell OOV words")
                go = gr.Button("Run inference", variant="primary")
                gloss_box = gr.Textbox(
                    label="Gloss (what the model decided)",
                    lines=2,
                    interactive=False,
                )
                info = gr.Markdown()
            with gr.Column(scale=2):
                with gr.Row():
                    v_key = gr.Video(label="2) Keypoints / skeleton", height=320)
                    v_photo = gr.Video(label="3) Signer (same pose as keypoints)", height=320)
                v_heat = gr.Video(label="Heatmap (optional)", height=240)

        examples = gr.Examples(
            label="Known statements (click to fill)",
            examples=[
                ["The meeting is easy.", "keypoints", 64, True],
                ["Where is the library?", "keypoints", 64, True],
                ["I need help.", "keypoints", 64, True],
                ["I cannot hear.", "keypoints", 64, True],
                ["The homework is due Monday.", "keypoints", 64, True],
                ["Can you repeat that?", "keypoints", 64, True],
                ["nikitha going school", "keypoints", 64, True],
                ["nikitha is a good girl", "keypoints", 64, True],
                ["please help me find the library", "keypoints", 64, True],
            ],
            inputs=[sentence, style, frames, spell],
        )

        # Full vocabulary under the inference screen
        with gr.Accordion("Complete loaded ASL vocabulary (scroll)", open=True):
            gr.Markdown(_vocab_panel_markdown())
            from src.lexical_vocab import LEXICAL_MAP

            vocab_rows = [
                [eng, gloss] for eng, gloss in sorted(LEXICAL_MAP.items(), key=lambda x: (x[1], x[0]))
            ]
            gr.Dataframe(
                headers=["English word", "ASL gloss"],
                value=vocab_rows,
                datatype=["str", "str"],
                interactive=False,
                wrap=True,
                label="Full English → gloss table",
                max_height=420,
            )

        def _wrap(s, st, fr, sp):
            # map UI choices
            st_map = {
                "keypoints": "skeleton",
                "photoreal": "photoreal",
                "both": "both",
                "heatmap": "heatmap",
            }
            k, p, h, msg = run_inference(s, st_map.get(st, "both"), int(fr), bool(sp))
            gloss_line = ""
            for line in (msg or "").splitlines():
                if line.startswith("**Gloss:**"):
                    gloss_line = line.replace("**Gloss:**", "").strip()
                    break
            return k, p, h, gloss_line, msg

        go.click(
            _wrap,
            inputs=[sentence, style, frames, spell],
            outputs=[v_key, v_photo, v_heat, gloss_box, info],
        )

    return demo


def main():
    try:
        import gradio  # noqa: F401
    except ImportError:
        import subprocess

        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "gradio"])
    demo = build_ui()
    demo.queue().launch(server_name="127.0.0.1", server_port=7860, inbrowser=True, show_error=True)


if __name__ == "__main__":
    main()
