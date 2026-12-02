"""Crazy sequential pipeline UI — no stage picking.

Type a sentence → Run Next → screen transforms for each model step.
"""

from __future__ import annotations

import csv
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("PYTHONPATH", str(ROOT))

OUT = ROOT / "outputs" / "pipeline_flow"
OUT.mkdir(parents=True, exist_ok=True)

from src.arch_page import ARCH_CSS  # noqa: E402

# One locked studio person (How2Sign signer used for person_lock photoreal)
STUDIO_CLIP = ROOT / "Dataset/How2sign/train_rgb_front/0C_NjyLtHwc_0-8-rgb_front.mp4"

PIPE = None

# Sequential story screens (auto-advance with Run Next)
STEPS = [
    {
        "title": "STEP 0  ·  INTAKE",
        "subtitle": "English hits the system",
        "color": "#00e5ff",
        "emoji_bar": "████░░░░░░",
    },
    {
        "title": "STEP 1  ·  GLOSS TRANSFORMER",
        "subtitle": "3 encoder + 3 decoder layers · English → ASL gloss",
        "color": "#ff2d95",
        "emoji_bar": "█████░░░░░",
    },
    {
        "title": "STEP 2  ·  POSE ENGINE",
        "subtitle": "Keypoints + heatmap · lexical/fingerspell composer or Progressive Transformer (3+3 layers)",
        "color": "#b8ff3c",
        "emoji_bar": "███████░░░",
    },
    {
        "title": "STEP 3  ·  ANIMATED SIGNER",
        "subtitle": "Soft animated person · same keypoints · studio blonde stays",
        "color": "#ffb020",
        "emoji_bar": "████████░░",
    },
    {
        "title": "STEP 4  ·  MODEL PHOTOREAL",
        "subtitle": "Your Pose→RGB for this sentence (blurry OK) + studio + keypoints + animated",
        "color": "#c77dff",
        "emoji_bar": "██████████",
    },
]


def get_pipe():
    global PIPE
    if PIPE is None:
        from src.pipeline import build_pipeline

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        PIPE = build_pipeline(device=device)
    return PIPE


def _val_index():
    path = ROOT / "Dataset/How2sign/packed/val_index.csv"
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _find_gt(sentence: str):
    s = (sentence or "").strip().lower()
    best = None
    for row in _val_index():
        eng = (row.get("sentence") or "").strip()
        if eng.lower() == s:
            return row
        if s and s in eng.lower() and (best is None or len(eng) < len(best["sentence"])):
            best = row
    return best


def _template_gt_gloss(sentence: str):
    from src.text_rules import rule_based_gloss

    g = rule_based_gloss(sentence)
    if g is None:
        return None
    return " ".join(g) if isinstance(g, list) else str(g)


def _write_pose_video(pose, path: Path, caption: str = None, frame_captions=None):
    from src.avatar import poses_to_video

    poses_to_video(
        pose,
        path,
        caption=caption,
        frame_captions=frame_captions,
        fps=16,
    )
    return str(path)


def _exact_h2s(sentence: str) -> bool:
    s = (sentence or "").strip().lower()
    return any((r.get("sentence") or "").strip().lower() == s for r in _val_index())


def _plan_for(sentence: str) -> dict:
    from src.flow_panels import build_gloss_plan

    return build_gloss_plan(sentence, exact_h2s=_exact_h2s(sentence))


def _pose_for_sentence(pipe, sentence: str, num_frames: int):
    """Template → gloss-aligned signs · open text → lexical signs + fingerspelling
    (per-sign / per-letter labels) · exact How2Sign sentence → Progressive Transformer."""
    from src.dataset import Vocab
    from src.fingerspell import compose_segment_pose
    from src.pose_dataset import tokenize

    plan = _plan_for(sentence)
    if plan["mode"] in ("template", "lexical") and plan["segments"]:
        pose, captions = compose_segment_pose(
            plan["segments"], hold_frames=14, gap_frames=14, word_gap_frames=18
        )
        return pose, captions, ("gloss-aligned" if plan["mode"] == "template" else "lexical")
    toks = tokenize(sentence)
    ids = [pipe.text_vocab.stoi[Vocab.SOS]]
    unk = pipe.text_vocab.stoi[Vocab.UNK]
    ids.extend(pipe.text_vocab.stoi.get(t, unk) for t in toks)
    ids.append(pipe.text_vocab.stoi[Vocab.EOS])
    batch = torch.tensor([ids], dtype=torch.long, device=pipe.device)
    with torch.no_grad():
        pose = pipe.pose_model.generate(batch, num_frames=num_frames)[0].cpu().numpy()
    return pose, None, "progressive"


def _side_by_side(pred_path, gt_path, out_path: Path):
    if not pred_path or not Path(pred_path).exists():
        return None
    cap_p = cv2.VideoCapture(str(pred_path))
    cap_g = cv2.VideoCapture(str(gt_path)) if gt_path and Path(str(gt_path)).exists() else None
    frames = []
    while True:
        ok_p, fp = cap_p.read()
        if not ok_p:
            break
        fp = cv2.resize(fp, (640, 360))
        cv2.putText(fp, "MODEL OUT", (14, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        if cap_g is not None:
            ok_g, fg = cap_g.read()
            if not ok_g:
                fg = np.zeros_like(fp)
            else:
                fg = cv2.resize(fg, (640, 360))
            cv2.putText(fg, "GROUND TRUTH", (14, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 80), 2)
            strip = np.concatenate([fp, fg], axis=1)
        else:
            strip = fp
        frames.append(cv2.cvtColor(strip, cv2.COLOR_BGR2RGB))
    cap_p.release()
    if cap_g is not None:
        cap_g.release()
    if not frames:
        return None
    from src.video_io import write_mp4

    write_mp4(out_path, frames, fps=16, scale=None)
    return str(out_path)


def _hero_html(step_idx: int, pulse: str = "") -> str:
    s = STEPS[step_idx]
    n = len(STEPS)
    dots = "".join(
        f'<span class="dot {"on" if i <= step_idx else ""}"></span>' for i in range(n)
    )
    return f"""
<div class="hero" style="--c:{s['color']}">
  <div class="scan"></div>
  <div class="progress-dots">{dots}</div>
  <div class="bar">{s['emoji_bar']}  {step_idx+1}/{n}</div>
  <h1 class="glitch">{s['title']}</h1>
  <p class="sub">{s['subtitle']}</p>
  <p class="pulse">{pulse}</p>
</div>
"""


def _panel(title: str, body: str, accent: str) -> str:
    return f"""
<div class="panel" style="--c:{accent}">
  <div class="ptitle">{title}</div>
  <div class="pbody">{body}</div>
</div>
"""


def _step_status(trail: list) -> list[bool]:
    """Which STEPS indices already have a trail entry."""
    done = {int(item.get("step", -1)) for item in (trail or [])}
    return [i in done for i in range(len(STEPS))]


def _rail_html(trail: list, selected: int) -> str:
    """Minimized step chips (left). Click via Radio — this is visual only."""
    done = _step_status(trail)
    selected = int(selected or 0)
    chips = []
    for i, s in enumerate(STEPS):
        st = "done" if done[i] else "todo"
        if i == selected:
            st += " open"
        short = s["title"].split("·")[-1].strip()
        chips.append(
            f'<div class="chip {st}" style="--c:{s["color"]}">'
            f'<span class="chip-n">{i}</span>'
            f'<span class="chip-t">{short}</span>'
            f'{"<span class=chip-ok>✓</span>" if done[i] else ""}'
            f"</div>"
        )
    return f'<div class="rail">{"".join(chips)}</div>'


def _detail_for(trail: list, selected: int) -> str:
    """Expanded detail for the selected left step."""
    selected = int(selected or 0)
    selected = max(0, min(selected, len(STEPS) - 1))
    for item in reversed(trail or []):
        if int(item.get("step", -1)) == selected:
            return item.get("panel") or _panel(
                STEPS[selected]["title"], "No detail yet.", STEPS[selected]["color"]
            )
    return _panel(
        STEPS[selected]["title"],
        "Not run yet — lock sentence, then RUN NEXT until this step.",
        STEPS[selected]["color"],
    )


def _write_heatmap(pose: np.ndarray, path: Path, frame_captions=None) -> str:
    """Heatmap video of the SAME keypoints, with the per-sign / per-letter label burned in."""
    from src.pose_video import render_heatmap_frame
    from src.video_io import write_mp4

    frames = []
    for t in range(pose.shape[0]):
        fr = np.array(render_heatmap_frame(pose[t]), dtype=np.uint8, copy=True)
        if frame_captions and t < len(frame_captions):
            cap = (frame_captions[t] or "").strip()
            if cap:
                cv2.rectangle(fr, (0, 0), (fr.shape[1], 34), (0, 0, 0), -1)
                cv2.putText(fr, cap[:60], (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        frames.append(fr)
    write_mp4(path, frames, fps=16, scale=None)
    return str(path)


def _copy_into_out(src: Path, stem: str) -> str | None:
    """Gradio only serves cwd/temp unless allowed_paths — copy into outputs/."""
    import shutil

    if not src.exists():
        return None
    dest = OUT / f"{stem}_{src.name}"
    if not dest.exists() or dest.stat().st_size != src.stat().st_size:
        shutil.copy2(src, dest)
    return str(dest)


def _studio_blonde_video(stem: str = "studio") -> str | None:
    """Always the same locked studio signer (one person, one studio)."""
    return _copy_into_out(STUDIO_CLIP, stem)


def _model_photoreal(pose: np.ndarray, out_path: Path, frame_captions=None) -> str:
    """REAL Pose→RGB U-Net output on the same keypoints (blurry, but it is the model's own pixels).

    The old path swapped in retrieved How2Sign clips / a warped photo, so the person was doing a
    different motion than the keypoints. This one is frame-for-frame the generator (also what the
    NPU build computes) with the training-matched condition (reference signer_ref.png, camera=None).
    """
    from src.unet_photoreal import unet_frames
    from src.video_io import write_mp4

    frames = unet_frames(pose, frame_captions=frame_captions, out_wh=(960, 540))
    write_mp4(out_path, frames, fps=16, scale=None)
    return str(out_path)


VIDEO_KEYS = ("keypoints", "heatmap", "animated", "photoreal")


def _videos_from_trail(trail: list):
    """Latest path per player: keypoints, heatmap, animated, photoreal."""
    out = {k: None for k in VIDEO_KEYS}
    for item in trail or []:
        for k in VIDEO_KEYS:
            if item.get(k):
                out[k] = item[k]
    return tuple(out[k] for k in VIDEO_KEYS)


def _html_from_trail(trail: list, key: str, default: str = ""):
    val = default
    for item in trail or []:
        if item.get(key):
            val = item[key]
    return val


def _empty_gloss_strip() -> str:
    from src.flow_panels import html_gloss_strip

    return html_gloss_strip(None)


def _empty_asl() -> str:
    from src.flow_panels import html_asl_compare

    return html_asl_compare(None)


def _video_out(new_path, old_path=None, force: bool = False):
    """Only push a new Video value when the path actually changed — avoids reload loaders."""
    import gradio as gr

    if force:
        return new_path
    if new_path and new_path != old_path:
        return new_path
    return gr.update()  # keep existing player; no spinner


def _pack(step_idx, sentence, trail, btn, selected=None, prev_videos=None, force_videos: bool = False):
    """step, sent, selected, rail, detail, gloss_strip, keypoints, heatmap, animated, photoreal, asl, btn, trail"""
    selected = int(step_idx if selected is None else selected)
    vids = _videos_from_trail(trail)
    prev = prev_videos or (None, None, None, None)
    return (
        step_idx,
        sentence,
        selected,
        _rail_html(trail, selected),
        _detail_for(trail, selected),
        _html_from_trail(trail, "gloss_html", _empty_gloss_strip()),
        _video_out(vids[0], prev[0], force=force_videos),
        _video_out(vids[1], prev[1], force=force_videos),
        _video_out(vids[2], prev[2], force=force_videos),
        _video_out(vids[3], prev[3], force=force_videos),
        _html_from_trail(trail, "asl_html", _empty_asl()),
        btn,
        trail,
    )


def select_step(selected, trail, step_idx, sentence):
    """Left chip click — expand detail only; videos are not touched."""
    trail = list(trail or [])
    try:
        selected = int(selected)
    except Exception:
        selected = int(step_idx or 0)
    return (
        selected,
        _rail_html(trail, selected),
        _detail_for(trail, selected),
    )


def reset_flow(sentence: str):
    """Start at step 0 after typing sentence."""
    import gradio as gr

    sentence = (sentence or "").strip()
    if not sentence:
        return (
            0,
            "",
            0,
            _rail_html([], 0),
            _detail_for([], 0),
            _empty_gloss_strip(),
            None,  # clear the 4 videos on empty reset
            None,
            None,
            None,
            _empty_asl(),
            gr_update_btn(0, False),
            [],
        )
    from src.pose_dataset import tokenize

    toks = tokenize(sentence)
    gt = _find_gt(sentence)
    body = f"""
<b>INPUT LOCKED</b><br/>
Sentence: <code>{sentence}</code><br/>
Tokens: <code>{' '.join(toks)}</code><br/>
How2Sign GT: <b>{'YES — ' + gt['sentence_name'] if gt else 'No match (still runs)'}</b><br/><br/>
<span class="hint">Right side shows <b>4 videos</b>: keypoints · heatmap · animated · photoreal, plus the gloss and the real-ASL dictionary comparison. Click a left step to open its detail.</span>
"""
    studio0 = _studio_blonde_video(stem=f"lock_{int(time.time()*1000)%10_000_000}")
    trail = [
        {
            "step": 0,
            "panel": _panel("STEP 0 · INTAKE", body, STEPS[0]["color"]),
            "studio": studio0,
            "keypoints": None,
            "heatmap": None,
            "animated": None,
            "photoreal": None,
        }
    ]
    # New sentence: clear the four video players
    return (
        0,
        sentence,
        0,
        _rail_html(trail, 0),
        _detail_for(trail, 0),
        _empty_gloss_strip(),
        None,
        None,
        None,
        None,
        _empty_asl(),
        gr_update_btn(0, True),
        trail,
    )


def gr_update_btn(step_idx: int, has_sentence: bool):
    import gradio as gr

    if not has_sentence:
        return gr.update(value="TYPE A SENTENCE FIRST", interactive=False)
    if step_idx >= len(STEPS) - 1:
        return gr.update(value="PIPELINE COMPLETE — RESTART?", interactive=True)
    nxt = STEPS[step_idx + 1]["title"].split("·")[-1].strip()
    return gr.update(value=f"RUN NEXT →  {nxt}", interactive=True)


def run_next(step_idx: int, sentence: str, num_frames: int, trail: list):
    """Advance one stage; keep every prior step's text + videos visible."""
    sentence = (sentence or "").strip()
    trail = list(trail or [])
    if not sentence:
        return reset_flow("")

    step_idx = int(step_idx or 0)
    if step_idx >= len(STEPS) - 1:
        return reset_flow(sentence)

    next_idx = step_idx + 1
    pipe = get_pipe()
    stem = f"flow_{int(time.time() * 1000) % 10_000_000}"
    num_frames = int(num_frames) or 96
    plan = _plan_for(sentence)
    n_signs = max(len(plan["segments"]), 2)
    num_frames = int(min(120, max(num_frames, 24 * n_signs)))
    accent = STEPS[next_idx]["color"]

    # Carry forward videos already produced (also used to skip reloading unchanged players)
    studio_v = None
    for item in trail:
        if item.get("studio"):
            studio_v = item["studio"]
    keypoints_v, heatmap_v, animated_v, photoreal_v = _videos_from_trail(trail)
    prev_videos = (keypoints_v, heatmap_v, animated_v, photoreal_v)
    if studio_v is None:
        studio_v = _studio_blonde_video(stem=stem)

    def _entry(step: int, title: str, body: str, **extra):
        item = {
            "step": step,
            "panel": _panel(title, body, accent),
            "studio": studio_v,
            "keypoints": keypoints_v,
            "heatmap": heatmap_v,
            "animated": animated_v,
            "photoreal": photoreal_v,
        }
        item.update(extra)
        return item

    # -------- STEP 1 GLOSS --------
    if next_idx == 1:
        from src.dataset import Vocab
        from src.flow_panels import (
            MODE_LABEL,
            html_asl_compare,
            html_gloss_strip,
            html_token_table,
        )
        from src.pose_dataset import tokenize

        toks = tokenize(sentence)
        final_gloss = plan["gloss_text"] or "(nothing to sign)"
        gt = _template_gt_gloss(sentence) or "(no template GT)"
        neural = ""
        if pipe.gloss_model is not None:
            ids = [pipe.source_vocab.stoi[Vocab.SOS]]
            unk = pipe.source_vocab.stoi[Vocab.UNK]
            ids.extend(pipe.source_vocab.stoi.get(w, unk) for w in toks)
            ids.append(pipe.source_vocab.stoi[Vocab.EOS])
            src = torch.tensor([ids], dtype=torch.long, device=pipe.device)
            out = pipe.gloss_model.generate(src)[0].tolist()
            neural = pipe.target_vocab.decode(out)
            if isinstance(neural, list):
                neural = " ".join(neural)
        if plan["mode"] == "template":
            agree = (
                "MATCH ✓ neural agrees with the rules"
                if str(neural).strip().upper() == final_gloss.strip().upper()
                else "DIFFERS — rules win (they are the reference)"
            )
            warn = ""
            right_tag, right_val = "GROUND TRUTH (template)", gt
        else:
            agree = "no template exists for this sentence"
            warn = (
                '<div class="asl-warn">The neural gloss model was trained on school templates. '
                "On open sentences its raw output can be wrong or look the same for different inputs, "
                "so the videos follow the <b>FINAL gloss</b> (lexical vocab + fingerspelling), not the neural line.</div>"
            )
            right_tag, right_val = "NEURAL TRANSFORMER (raw)", neural or "(none)"
        kind_note = ""
        if plan["fs_words"]:
            kind_note = (
                "<p class='arch'>FINGERSPELL = unknown word/name spelled letter by letter "
                f"(<b>{', '.join(w.upper() for w in plan['fs_words'])}</b>). "
                "GLOSS = a whole-word sign. Each letter gets its own label in every video.</p>"
            )
        body = f"""
{warn}
<div class="split">
  <div class="leftbox"><div class="tag">FINAL GLOSS · drives all 4 videos</div><code>{final_gloss}</code></div>
  <div class="rightbox"><div class="tag">{right_tag}</div><code>{right_val}</code></div>
</div>
<p>Neural raw: <code>{neural or '(none)'}</code> · {agree}</p>
<p>Route: <b>{MODE_LABEL[plan['mode']]}</b></p>
{kind_note}
{html_token_table(plan)}
<p class="arch">INSIDE the gloss model: embeddings → <b>3 × Encoder</b> (self-attn 8 heads + feed-forward 192→768→192) →
<b>3 × Decoder</b> (causal self-attn + cross-attn + feed-forward) → Linear → gloss token · 3.23 M params · 0 convolutions.
See SCREEN 2 for the full layer list.</p>
"""
        trail.append(
            _entry(
                1,
                "STEP 1 · GLOSS (kept)",
                body,
                gloss_html=html_gloss_strip(plan),
                asl_html=html_asl_compare(plan),
            )
        )
        return _pack(
            next_idx, sentence, trail, gr_update_btn(next_idx, True),
            selected=next_idx, prev_videos=prev_videos,
        )

    # -------- STEP 2 POSE (keypoints + heatmap, same pose) --------
    if next_idx == 2:
        from src.flow_panels import html_asl_compare
        from src.asl_motion_check import segments_from_captions

        pose, captions, mode = _pose_for_sentence(pipe, sentence, num_frames)
        pred_v = OUT / f"{stem}_pose_pred.mp4"
        _write_pose_video(pose, pred_v, caption=None, frame_captions=captions)
        keypoints_v = str(pred_v)
        heatmap_v = _write_heatmap(pose, OUT / f"{stem}_heatmap.mp4", frame_captions=captions)
        mode_txt = {
            "gloss-aligned": "school-grammar gloss → one labelled sign per gloss",
            "lexical": "lexical signs + fingerspelling (per-sign / per-letter labels)",
            "progressive": "Progressive Transformer English→pose (How2Sign)",
        }[mode]
        segs = segments_from_captions(captions)
        seg_txt = " · ".join(
            f"{s['label']} [{s['letter']}]" if s["kind"] == "letter" else s["label"] for s in segs
        ) or "(no per-frame labels for this mode)"
        body = f"""
<div class="split">
  <div class="leftbox"><div class="tag">KEYPOINTS (T,137,2)</div>{tuple(pose.shape)}<br/>{pose.shape[0]} frames @ 16 fps ≈ {pose.shape[0]/16:.1f}s</div>
  <div class="rightbox"><div class="tag">HEATMAP</div>same keypoints drawn as joint heat blobs</div>
</div>
<p class="arch">Route: <b>{mode_txt}</b></p>
<p>Labels on video: <code>{seg_txt}</code></p>
<p>Compare to the real signs in the box under the videos (✓ / ✗ is a numeric heuristic, not an ASL certificate).</p>
"""
        trail.append(
            _entry(
                2,
                "STEP 2 · KEYPOINTS + HEATMAP (kept)",
                body,
                asl_html=html_asl_compare(plan, pose, captions),
            )
        )
        return _pack(
            next_idx, sentence, trail, gr_update_btn(next_idx, True),
            selected=next_idx, prev_videos=prev_videos,
        )

    # -------- STEP 3 ANIMATED --------
    if next_idx == 3:
        from src.keypoint_locked_person import generate_keypoint_locked_person
        from src.video_io import write_mp4

        pose, captions, _mode = _pose_for_sentence(pipe, sentence, num_frames)
        if keypoints_v is None:
            pred_v = OUT / f"{stem}_av_pred.mp4"
            _write_pose_video(pose, pred_v, frame_captions=captions)
            keypoints_v = str(pred_v)
        if heatmap_v is None:
            heatmap_v = _write_heatmap(pose, OUT / f"{stem}_heatmap.mp4", frame_captions=captions)
        frames = generate_keypoint_locked_person(
            pose, frame_captions=captions, size_wh=(960, 540)
        )
        anim_path = OUT / f"{stem}_animated.mp4"
        write_mp4(anim_path, frames, fps=16, scale=None)
        animated_v = str(anim_path)
        body = f"""
<div class="split">
  <div class="leftbox"><div class="tag">ANIMATED</div>Soft signer driven by the same keypoints ({pose.shape[0]} frames)</div>
  <div class="rightbox"><div class="tag">STUDIO</div>Same studio person (locked)</div>
</div>
<p class="arch">Animated ≠ photoreal model. Next step runs <b>your Pose→RGB U-Net</b> (may be blurry).</p>
"""
        trail.append(_entry(3, "STEP 3 · ANIMATED (kept)", body))
        return _pack(
            next_idx, sentence, trail, gr_update_btn(next_idx, True),
            selected=next_idx, prev_videos=prev_videos,
        )

    # -------- STEP 4 MODEL PHOTOREAL (blurry OK) --------
    if next_idx == 4:
        from src.keypoint_locked_person import generate_keypoint_locked_person
        from src.video_io import write_mp4

        pose, captions, _mode = _pose_for_sentence(pipe, sentence, num_frames)
        if keypoints_v is None:
            kv = OUT / f"{stem}_kp.mp4"
            _write_pose_video(pose, kv, frame_captions=captions)
            keypoints_v = str(kv)
        if heatmap_v is None:
            heatmap_v = _write_heatmap(pose, OUT / f"{stem}_heatmap.mp4", frame_captions=captions)
        if animated_v is None:
            frames = generate_keypoint_locked_person(
                pose, frame_captions=captions, size_wh=(960, 540)
            )
            ap = OUT / f"{stem}_animated.mp4"
            write_mp4(ap, frames, fps=16, scale=None)
            animated_v = str(ap)
        # YOUR model — clear keyframe per sign + continuity between signs
        try:
            photoreal_v = _model_photoreal(
                pose, OUT / f"{stem}_model_photoreal.mp4", frame_captions=captions
            )
            pr_note = (
                "Raw Pose→RGB U-Net output, one generated frame per keypoint frame (no retrieved clips, no photo warp). "
                "Blurry hands are the model's real limit; arms/torso follow the keypoints, finger shapes mostly do not."
            )
        except Exception as exc:
            photoreal_v = animated_v
            pr_note = f"Photoreal failed ({exc}); showing animated fallback"
        body = f"""
<div class="leftbox"><div class="tag">MODEL PHOTOREAL</div>{pr_note}</div>
<p class="arch">All 4 videos use the <b>same</b> {pose.shape[0]}-frame keypoint array.</p>
"""
        trail.append(_entry(4, "STEP 4 · MODEL PHOTOREAL (kept)", body))
        return _pack(
            next_idx, sentence, trail, gr_update_btn(next_idx, True),
            selected=next_idx, prev_videos=prev_videos,
        )

    return reset_flow(sentence)


CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@600;800&family=JetBrains+Mono:wght@400;600&display=swap');

html, body {
  height: 100% !important;
  overflow: hidden !important;
  background: #05060a !important;
}
.gradio-container {
  max-width: 100% !important;
  height: 100vh !important;
  max-height: 100vh !important;
  overflow: hidden !important;
  padding: 8px 12px !important;
  background: #05060a !important;
  font-family: 'JetBrains Mono', monospace !important;
}
.gradio-container .main, .gradio-container .wrap {
  overflow: hidden !important;
}
#app-shell {
  height: calc(100vh - 16px) !important;
  overflow: hidden !important;
}
.brand {
  font-family: Orbitron, sans-serif;
  color: #00e5ff;
  letter-spacing: .18em;
  font-size: .72rem;
  margin: 0 0 6px;
}
.rail {
  display: flex; flex-direction: column; gap: 6px;
}
.chip {
  display: flex; align-items: center; gap: 8px;
  border: 1px solid #2a3548;
  border-radius: 10px;
  padding: 7px 10px;
  background: #0b1018;
  color: #9aabbf;
  font-size: 0.78rem;
}
.chip.done { border-color: color-mix(in srgb, var(--c) 55%, #333); color: #d7e0f0; }
.chip.open {
  border-color: var(--c);
  box-shadow: 0 0 14px color-mix(in srgb, var(--c) 30%, transparent);
  background: #101826;
}
.chip-n {
  width: 22px; height: 22px; border-radius: 50%;
  display: inline-flex; align-items: center; justify-content: center;
  background: #141b2a; color: var(--c); font-weight: 700; font-size: 0.72rem;
}
.chip.open .chip-n { background: var(--c); color: #061018; }
.chip-t { flex: 1; font-family: Orbitron, sans-serif; letter-spacing: .04em; font-size: 0.72rem; }
.chip-ok { color: #b8ff3c; font-size: 0.85rem; }
.panel {
  border: 1px solid color-mix(in srgb, var(--c) 55%, #333);
  border-radius: 12px;
  padding: 10px 12px;
  background: linear-gradient(180deg, #0d121c, #090c12);
  max-height: 38vh;
  overflow: auto;
}
.ptitle {
  font-family: Orbitron, sans-serif;
  color: var(--c);
  font-size: 0.78rem;
  letter-spacing: 0.1em;
  margin-bottom: 6px;
}
.pbody { color: #d7e0f0; font-size: 0.8rem; line-height: 1.4; }
.pbody code {
  background: #141b2a; color: #9ff; padding: 1px 5px; border-radius: 4px; font-size: 0.78rem;
}
.split { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin: 6px 0; }
.leftbox, .rightbox {
  border-radius: 8px; padding: 8px; border: 1px solid #2a3548; background: #0b1018; font-size: 0.78rem;
}
.leftbox { border-color: #00e5ff55; }
.rightbox { border-color: #3cff9055; }
.tag { font-size: 0.65rem; letter-spacing: 0.12em; margin-bottom: 4px; opacity: 0.85; }
.leftbox .tag { color: #00e5ff; }
.rightbox .tag { color: #3cff90; }
.arch { margin-top: 6px; padding: 6px 8px; border-left: 3px solid var(--c); background: #0a1018; font-size: 0.72rem; color: #aebad0; }
.hint { color: #8ef; }
.done { color: #b8ff3c; font-weight: 700; }
.asl-warn { background: #3a1a00; border: 1px solid #ffb020; color: #ffe6b0; padding: 6px 8px; border-radius: 8px; margin-bottom: 8px; font-size: 0.75rem; }
.asl-card { background: #0b1420; border: 1px solid #2a4a3a; border-radius: 8px; padding: 8px; margin-bottom: 6px; }
.asl-gloss { font-family: Orbitron, sans-serif; color: #b8ff3c; letter-spacing: 0.06em; margin-bottom: 4px; font-size: 0.8rem; }
.asl-move { color: #d7e0f0; font-size: 0.75rem; line-height: 1.35; margin-bottom: 4px; }
.asl-links a, .asl-portals a { color: #00e5ff; font-size: 0.72rem; }
#sentence_box textarea {
  font-family: 'JetBrains Mono', monospace !important;
  font-size: 0.85rem !important;
  background: #0a0f18 !important;
  border: 1px solid #2a3a55 !important;
  color: #e8f0ff !important;
  min-height: 42px !important;
  max-height: 56px !important;
}
.run-next button, button.primary {
  font-family: Orbitron, sans-serif !important;
  font-size: 0.85rem !important;
  letter-spacing: 0.06em !important;
  min-height: 42px !important;
  background: linear-gradient(90deg, #ff2d95, #7b5cff, #00e5ff) !important;
  border: none !important;
}
.vid-col .video-container, .vid-col video {
  max-height: 22vh !important;
}
/* Don't flash loaders on videos that aren't changing */
.vid-col .pending, .vid-col .generating, .vid-col .meta-text {
  opacity: 0.35 !important;
}
.step-pick label { color: #aebad0 !important; font-size: 0.72rem !important; }
.step-pick input[type="radio"] + label,
.step-pick .wrap { font-size: 0.78rem !important; }
footer, .footer { display: none !important; }
"""


def build_ui():
    import gradio as gr

    examples = [
        "Where is the library?",
        "Please help me find the library",
        "The meeting is easy.",
        "I need water",
    ]
    h2s = []
    for row in _val_index():
        s = (row.get("sentence") or "").strip()
        name = row.get("sentence_name") or ""
        v = ROOT / "Dataset/How2sign/val_rgb_front" / f"{name}.mp4"
        if 10 <= len(s) <= 55 and v.exists() and s not in examples and s not in h2s:
            h2s.append(s)
        if len(h2s) >= 4:
            break
    examples = (h2s + examples)[:6]

    step_choices = [(f"{i} · {STEPS[i]['title'].split('·')[-1].strip()}", i) for i in range(len(STEPS))]

    with gr.Blocks(title="LipSign FLOW", elem_id="app-shell") as demo:
        step_state = gr.State(0)
        sent_state = gr.State("")
        trail_state = gr.State([])
        selected_state = gr.State(0)

        gr.HTML(
            '<div class="brand">LIPSIGN · SCREEN 1: INFERENCE (4 VIDEOS + GLOSS + REAL ASL) '
            "· SCREEN 2: PIPELINE &amp; MODEL ARCHITECTURE</div>"
        )

        with gr.Tabs():
            # ======================= SCREEN 1 : INFERENCE =======================
            with gr.Tab("1 · INFERENCE"):
                with gr.Row(equal_height=True):
                    # -------- LEFT: controls + mini steps + expanded detail --------
                    with gr.Column(scale=4, min_width=320):
                        sentence = gr.Textbox(
                            label="Sentence",
                            elem_id="sentence_box",
                            placeholder="Type once, then RUN NEXT",
                            lines=1,
                            max_lines=2,
                            value=examples[0],
                        )
                        frames = gr.Slider(48, 120, value=96, step=8, visible=False)
                        with gr.Row():
                            lock = gr.Button("LOCK", variant="secondary", scale=1)
                            nxt = gr.Button(
                                "RUN NEXT →", variant="primary", elem_classes=["run-next"], scale=2
                            )

                        step_pick = gr.Radio(
                            choices=step_choices,
                            value=0,
                            label="Steps (click to open)",
                            elem_classes=["step-pick"],
                        )
                        rail = gr.HTML(_rail_html([], 0))
                        detail = gr.HTML(
                            _panel(
                                "STEP 0 · INTAKE",
                                "Lock a sentence, then RUN NEXT. Click a step to expand.",
                                STEPS[0]["color"],
                            )
                        )
                        gr.Examples(
                            examples=[[e] for e in examples],
                            inputs=[sentence],
                            label="Quick",
                            examples_per_page=3,
                        )

                    # -------- RIGHT: gloss strip, 2x2 videos, real-ASL comparison --------
                    with gr.Column(scale=6, min_width=520, elem_classes=["vid-col"]):
                        gloss_strip = gr.HTML(_empty_gloss_strip())
                        with gr.Row():
                            v_kp = gr.Video(label="1 · KEYPOINTS", height=190, autoplay=True)
                            v_heat = gr.Video(label="2 · HEATMAP", height=190, autoplay=True)
                        with gr.Row():
                            v_anim = gr.Video(label="3 · ANIMATED", height=190, autoplay=True)
                            v_photo = gr.Video(label="4 · PHOTOREAL (blur OK)", height=190, autoplay=True)
                        asl_panel = gr.HTML(_empty_asl())

            # ======================= SCREEN 2 : ARCHITECTURE =======================
            with gr.Tab("2 · PIPELINE & MODELS"):
                from src.arch_page import arch_html

                try:
                    _arch = arch_html()
                except Exception as exc:  # never kill screen 1 because of screen 2
                    _arch = f"<p>Architecture page failed: {exc}</p>"
                gr.HTML(_arch)

        outs = [
            step_state,
            sent_state,
            selected_state,
            rail,
            detail,
            gloss_strip,
            v_kp,
            v_heat,
            v_anim,
            v_photo,
            asl_panel,
            nxt,
            trail_state,
        ]

        def _sync_radio(selected):
            return int(selected or 0)

        # show_progress="minimal" — avoid big loaders on every video while one step runs
        lock.click(
            reset_flow, inputs=[sentence], outputs=outs, show_progress="minimal"
        ).then(_sync_radio, inputs=[selected_state], outputs=[step_pick])
        nxt.click(
            run_next,
            inputs=[step_state, sent_state, frames, trail_state],
            outputs=outs,
            show_progress="minimal",
        ).then(_sync_radio, inputs=[selected_state], outputs=[step_pick])

        step_pick.change(
            select_step,
            inputs=[step_pick, trail_state, step_state, sent_state],
            outputs=[selected_state, rail, detail],
            show_progress="hidden",
        )

    return demo


def main():
    try:
        import gradio  # noqa: F401
    except ImportError:
        import subprocess

        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "gradio"])
    demo = build_ui()
    demo.queue().launch(
        server_name="127.0.0.1",
        server_port=7861,
        inbrowser=True,
        show_error=True,
        css=CUSTOM_CSS + ARCH_CSS,
        theme="base",
        allowed_paths=[
            str(OUT),
            str(ROOT / "Dataset" / "How2sign"),
            str(ROOT / "outputs"),
        ],
    )


if __name__ == "__main__":
    main()
