"""SJSU Group Project Progress Checkup — Text-to-Sign / LipSign."""

from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.oxml import parse_xml
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
FRAMES = ROOT / "assets" / "pptx_frames"
OUT = ROOT / "SJSU_Progress_Checkup_Text_to_Sign.pptx"
VIDEOS = {
    "skel": ROOT / "outputs" / "pipeline_sign.mp4",
    "how2": ROOT / "outputs" / "pipeline_how2sign_sample.mp4",
    "real": ROOT / "outputs" / "how2sign_generated.mp4",
}

INK = RGBColor(0x0B, 0x1F, 0x1A)
PANEL = RGBColor(0x12, 0x2A, 0x22)
MINT = RGBColor(0x3D, 0xDC, 0x97)
AMBER = RGBColor(0xF0, 0xA2, 0x02)
IVORY = RGBColor(0xF7, 0xFA, 0xF8)
MIST = RGBColor(0xA8, 0xDA, 0xDC)
SOFT = RGBColor(0xE6, 0xF2, 0xEC)
TEAL = RGBColor(0x2A, 0x9D, 0x8F)
MUTED = RGBColor(0x8F, 0xB3, 0xA8)
CORAL = RGBColor(0xE7, 0x6F, 0x51)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

W, H = Inches(13.333), Inches(7.5)


def set_bg(slide, color):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_fade(slide):
    tr = parse_xml(
        '<p:transition xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
        'spd="med"><p:fade/></p:transition>'
    )
    sp = slide._element
    for child in list(sp):
        if child.tag == qn("p:transition"):
            sp.remove(child)
    cSld = sp.find(qn("p:cSld"))
    sp.insert(list(sp).index(cSld) + 1, tr)


def box(slide, x, y, w, h, fill, radius=True):
    shape = MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE
    sh = slide.shapes.add_shape(shape, x, y, w, h)
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill
    sh.line.fill.background()
    return sh


def oval(slide, x, y, w, h, fill):
    sh = slide.shapes.add_shape(MSO_SHAPE.OVAL, x, y, w, h)
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill
    sh.line.fill.background()
    return sh


def text(slide, x, y, w, h, content, *, size=18, bold=False, color=IVORY, align=PP_ALIGN.LEFT, font="Calibri"):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = content
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    run.font.name = font
    return tb


def criterion_chip(slide, label):
    box(slide, Inches(0.55), Inches(0.28), Inches(3.4), Inches(0.38), MINT, radius=True)
    text(slide, Inches(0.55), Inches(0.32), Inches(3.4), Inches(0.3), label, size=12, bold=True, color=INK, align=PP_ALIGN.CENTER)


def add_movie(slide, path, x, y, w, h, poster=None):
    if not path.exists():
        return None
    kwargs = {"poster_frame_image": str(poster)} if poster and poster.exists() else {}
    return slide.shapes.add_movie(str(path), x, y, w, h, mime_type="video/mp4", **kwargs)


def build():
    prs = Presentation()
    prs.slide_width = W
    prs.slide_height = H
    blank = prs.slide_layouts[6]

    # ── 1 Title ──
    s = prs.slides.add_slide(blank)
    set_bg(s, INK)
    add_fade(s)
    oval(s, Inches(10), Inches(-1.2), Inches(5), Inches(5), TEAL)
    oval(s, Inches(-1.5), Inches(4.5), Inches(4), Inches(4), MINT)
    text(s, Inches(0.7), Inches(1.35), Inches(12), Inches(0.35), "SJSU  ·  GROUP PROJECT PROGRESS CHECKUP", size=14, bold=True, color=MINT)
    text(s, Inches(0.7), Inches(1.9), Inches(12), Inches(0.95), "Text → Sign", size=52, bold=True, color=IVORY, font="Cambria")
    text(
        s,
        Inches(0.7),
        Inches(3.0),
        Inches(11),
        Inches(0.9),
        "Continuous American Sign Language production from English text\nusing Progressive Transformers on How2Sign",
        size=20,
        color=MIST,
    )
    text(s, Inches(0.7), Inches(5.0), Inches(12), Inches(0.35), "Project: LipSign  ·  Domain: Sign Language Production (Vision + Sequence Models)", size=15, color=MUTED)
    text(s, Inches(0.7), Inches(6.6), Inches(12), Inches(0.3), "Rubric-aligned progress report", size=13, color=MUTED)

    # ── 2 Agenda mapped to rubric ──
    s = prs.slides.add_slide(blank)
    set_bg(s, IVORY)
    add_fade(s)
    text(s, Inches(0.7), Inches(0.35), Inches(12), Inches(0.5), "Agenda  =  grading criteria", size=32, bold=True, color=INK, font="Cambria")
    rows = [
        ("1", "Project Domain / Problem", "Where we sit + what challenges we target"),
        ("2", "Current Baseline", "Existing SLP / NMT work, limits, remaining gaps"),
        ("3", "Dataset & Metrics", "How2Sign splits, pose MSE, what we report"),
        ("4", "Our Approach / Novelty", "From-scratch Progressive Transformer pipeline"),
        ("5", "Demo & Status", "Sample videos + what is done / next"),
    ]
    for i, (n, t, d) in enumerate(rows):
        y = Inches(1.15 + i * 1.1)
        box(s, Inches(0.7), y, Inches(11.9), Inches(0.95), SOFT if i % 2 == 0 else WHITE, radius=True)
        oval(s, Inches(0.95), y + Inches(0.18), Inches(0.6), Inches(0.6), INK)
        text(s, Inches(0.95), y + Inches(0.28), Inches(0.6), Inches(0.4), n, size=18, bold=True, color=MINT, align=PP_ALIGN.CENTER)
        text(s, Inches(1.85), y + Inches(0.15), Inches(10), Inches(0.35), t, size=20, bold=True, color=INK)
        text(s, Inches(1.85), y + Inches(0.52), Inches(10), Inches(0.3), d, size=14, color=TEAL)

    # ═══════════════════════════════════════════════
    # CRITERION 1 — Domain / Problem
    # ═══════════════════════════════════════════════
    s = prs.slides.add_slide(blank)
    set_bg(s, PANEL)
    add_fade(s)
    text(s, Inches(0.7), Inches(2.4), Inches(12), Inches(0.4), "CRITERION 1", size=16, bold=True, color=MINT)
    text(s, Inches(0.7), Inches(3.0), Inches(12), Inches(1.0), "Project Domain / Problem", size=42, bold=True, color=IVORY, font="Cambria")

    s = prs.slides.add_slide(blank)
    set_bg(s, IVORY)
    add_fade(s)
    criterion_chip(s, "1 · DOMAIN / PROBLEM")
    text(s, Inches(0.7), Inches(0.85), Inches(12), Inches(0.5), "Domain: Sign Language Production (SLP)", size=30, bold=True, color=INK, font="Cambria")
    text(
        s,
        Inches(0.7),
        Inches(1.5),
        Inches(12),
        Inches(0.7),
        "We work at the intersection of computer vision, sequence modeling, and accessibility:\nEnglish text → continuous ASL motion → watchable signer video.",
        size=17,
        color=TEAL,
    )
    challenges = [
        ("Language mismatch", "ASL grammar ≠ English word order; word-for-word translation fails."),
        ("Continuous motion", "Signs are trajectories of body, hands, and face — not discrete images."),
        ("Data & annotation", "Large ASL video exists; clean gloss labels are scarce in public How2Sign CSVs."),
        ("Evaluation", "Pixel/pose error ≠ linguistic correctness; Deaf review is the real standard."),
        ("Generation vs lookup", "Retrieval only replays dataset clips; open text needs synthesis."),
        ("Photoreal gap", "Skeleton motion is tractable first; RGB avatar is a later, heavier stage."),
    ]
    for i, (t, d) in enumerate(challenges):
        col, row = i % 3, i // 3
        x = Inches(0.55 + col * 4.2)
        y = Inches(2.5 + row * 2.3)
        box(s, x, y, Inches(4.0), Inches(2.05), INK, radius=True)
        text(s, x + Inches(0.25), y + Inches(0.3), Inches(3.5), Inches(0.45), t, size=16, bold=True, color=MINT)
        text(s, x + Inches(0.25), y + Inches(0.85), Inches(3.5), Inches(0.95), d, size=13, color=MIST)

    # ═══════════════════════════════════════════════
    # CRITERION 2 — Baseline
    # ═══════════════════════════════════════════════
    s = prs.slides.add_slide(blank)
    set_bg(s, PANEL)
    add_fade(s)
    text(s, Inches(0.7), Inches(2.4), Inches(12), Inches(0.4), "CRITERION 2", size=16, bold=True, color=MINT)
    text(s, Inches(0.7), Inches(3.0), Inches(12), Inches(1.0), "Current Baseline", size=42, bold=True, color=IVORY, font="Cambria")

    s = prs.slides.add_slide(blank)
    set_bg(s, IVORY)
    add_fade(s)
    criterion_chip(s, "2 · CURRENT BASELINE")
    text(s, Inches(0.7), Inches(0.85), Inches(12), Inches(0.45), "Existing deep learning baselines", size=28, bold=True, color=INK, font="Cambria")

    baselines = [
        ("Seq2seq NMT (GRU/LSTM + attention)", "English→gloss translation (Bahdanau / Cho). Strong for text, produces no motion."),
        ("Progressive Transformers (ECCV 2020)", "Saunders et al.: gloss/text → continuous pose with a counter. Core SLP baseline."),
        ("How2Sign multimodal corpus (CVPR 2021)", "Duarte et al.: large ASL video + transcripts + OpenPose keypoints."),
        ("Retrieval / dictionary systems", "Nearest-neighbor clip lookup or isolated sign dictionaries (WLASL, ASL Citizen)."),
    ]
    for i, (t, d) in enumerate(baselines):
        y = Inches(1.5 + i * 1.25)
        box(s, Inches(0.7), y, Inches(11.9), Inches(1.1), SOFT if i % 2 == 0 else WHITE, radius=True)
        text(s, Inches(0.95), y + Inches(0.18), Inches(11.4), Inches(0.35), t, size=17, bold=True, color=INK)
        text(s, Inches(0.95), y + Inches(0.55), Inches(11.4), Inches(0.4), d, size=14, color=TEAL)

    s = prs.slides.add_slide(blank)
    set_bg(s, IVORY)
    add_fade(s)
    criterion_chip(s, "2 · LIMITATIONS & GAPS")
    text(s, Inches(0.7), Inches(0.85), Inches(12), Inches(0.45), "What is still missing", size=28, bold=True, color=INK, font="Cambria")
    gaps = [
        ("Open-domain generation", "Many demos only retrieve clips or cover tiny template grammars."),
        ("Gloss scarcity", "Public How2Sign releases emphasize English sentences, not full gloss tiers."),
        ("Off-the-shelf Transformers", "Papers use strong libraries; fewer student-repro from-scratch stacks."),
        ("Pose ≠ language quality", "Low joint MSE does not guarantee correct ASL or non-manual signals."),
        ("Photoreal avatar", "Pose-to-RGB remains expensive (tens of GB RGB + heavy nets)."),
        ("Fair evaluation", "Need DTW / back-translation + Deaf review beyond MSE alone."),
    ]
    for i, (t, d) in enumerate(gaps):
        col, row = i % 3, i // 3
        x = Inches(0.55 + col * 4.2)
        y = Inches(1.6 + row * 2.55)
        box(s, x, y, Inches(4.0), Inches(2.3), INK, radius=True)
        text(s, x + Inches(0.25), y + Inches(0.35), Inches(3.5), Inches(0.5), t, size=16, bold=True, color=AMBER)
        text(s, x + Inches(0.25), y + Inches(1.0), Inches(3.5), Inches(1.0), d, size=14, color=MIST)

    # ═══════════════════════════════════════════════
    # CRITERION 3 — Dataset & Metrics
    # ═══════════════════════════════════════════════
    s = prs.slides.add_slide(blank)
    set_bg(s, PANEL)
    add_fade(s)
    text(s, Inches(0.7), Inches(2.4), Inches(12), Inches(0.4), "CRITERION 3", size=16, bold=True, color=MINT)
    text(s, Inches(0.7), Inches(3.0), Inches(12), Inches(1.0), "Dataset & Evaluation Metrics", size=40, bold=True, color=IVORY, font="Cambria")

    s = prs.slides.add_slide(blank)
    set_bg(s, IVORY)
    add_fade(s)
    criterion_chip(s, "3 · DATASET")
    text(s, Inches(0.7), Inches(0.85), Inches(12), Inches(0.45), "How2Sign (Duarte et al., CVPR 2021)", size=28, bold=True, color=INK, font="Cambria")
    text(s, Inches(0.7), Inches(1.4), Inches(12), Inches(0.4), "Green-screen continuous ASL · English transcripts · OpenPose B-F-H keypoints", size=15, color=TEAL)

    # simple table via boxes
    headers = ["Split", "Sentences (paper)", "Hours", "Our packed poses", "Role"]
    rows = [
        ["Train", "31,128", "69.62", "31,047", "Learn text→pose"],
        ["Val", "1,741", "3.91", "1,739", "Exam / MSE"],
        ["Test", "2,322", "5.59", "2,343 packed", "Held for later"],
    ]
    widths = [1.6, 2.6, 1.6, 2.8, 2.8]
    x0 = 0.7
    y0 = 2.1
    # header
    x = x0
    for j, h in enumerate(headers):
        box(s, Inches(x), Inches(y0), Inches(widths[j]), Inches(0.55), INK, radius=False)
        text(s, Inches(x), Inches(y0 + 0.12), Inches(widths[j]), Inches(0.35), h, size=13, bold=True, color=MINT, align=PP_ALIGN.CENTER)
        x += widths[j]
    for i, row in enumerate(rows):
        x = x0
        y = y0 + 0.55 + i * 0.55
        bg = SOFT if i % 2 == 0 else WHITE
        for j, cell in enumerate(row):
            box(s, Inches(x), Inches(y), Inches(widths[j]), Inches(0.55), bg, radius=False)
            text(s, Inches(x), Inches(y + 0.12), Inches(widths[j]), Inches(0.35), cell, size=13, color=INK, align=PP_ALIGN.CENTER)
            x += widths[j]

    text(
        s,
        Inches(0.7),
        Inches(4.6),
        Inches(12),
        Inches(1.2),
        "Also used: 320-template English↔gloss pairs for Model 1 (grammar-constrained).\n"
        "Auxiliary dictionaries in literature: WLASL2000, ASL Citizen, ChicagoFSWild (fingerspelling) — not required for our current pose run.\n"
        "Pose layout: 137 points/frame = 25 body + 70 face + 21 left + 21 right hand.",
        size=14,
        color=TEAL,
    )

    s = prs.slides.add_slide(blank)
    set_bg(s, IVORY)
    add_fade(s)
    criterion_chip(s, "3 · METRICS & BASELINE NUMBERS")
    text(s, Inches(0.7), Inches(0.85), Inches(12), Inches(0.45), "What we measure now", size=28, bold=True, color=INK, font="Cambria")

    metrics = [
        ("Pose MSE / RMSE", "Primary for Model 3. Val MSE ≈ 0.00698 → RMSE ≈ 0.084 shoulder widths."),
        ("Gloss exact match", "Model 1 on 64 held-out templates ≈ 40/64 exact."),
        ("Fingerspell MSE", "Model 2 on letter poses (trained); geometric fit on A–Z / 0–9."),
        ("Qualitative video", "Skeleton / heatmap MP4 demos for progress review."),
    ]
    for i, (t, d) in enumerate(metrics):
        y = Inches(1.55 + i * 1.15)
        box(s, Inches(0.7), y, Inches(11.9), Inches(1.0), INK if i == 0 else (SOFT if i % 2 else WHITE), radius=True)
        c1, c2 = (MINT, MIST) if i == 0 else (INK, TEAL)
        text(s, Inches(0.95), y + Inches(0.15), Inches(11.4), Inches(0.3), t, size=17, bold=True, color=c1)
        text(s, Inches(0.95), y + Inches(0.5), Inches(11.4), Inches(0.35), d, size=14, color=c2)

    text(
        s,
        Inches(0.7),
        Inches(6.4),
        Inches(12),
        Inches(0.6),
        "Literature also reports DTW on poses, back-translation BLEU, and human/Deaf ratings — planned next, not claimed as finished.",
        size=13,
        color=MUTED,
    )

    # ═══════════════════════════════════════════════
    # CRITERION 4 — Novelty
    # ═══════════════════════════════════════════════
    s = prs.slides.add_slide(blank)
    set_bg(s, PANEL)
    add_fade(s)
    text(s, Inches(0.7), Inches(2.4), Inches(12), Inches(0.4), "CRITERION 4", size=16, bold=True, color=MINT)
    text(s, Inches(0.7), Inches(3.0), Inches(12), Inches(1.0), "Our Approach / Technical Novelty", size=38, bold=True, color=IVORY, font="Cambria")

    s = prs.slides.add_slide(blank)
    set_bg(s, IVORY)
    add_fade(s)
    criterion_chip(s, "4 · APPROACH")
    text(s, Inches(0.7), Inches(0.85), Inches(12), Inches(0.45), "End-to-end pipeline we built", size=28, bold=True, color=INK, font="Cambria")
    stages = [
        ("1 Gloss", "From-scratch Transformer\nEnglish → ASL gloss"),
        ("2 Fingerspell", "Trained char→pose decoder\nfor OOV words"),
        ("3 Pose", "Progressive Transformer\ntext → (T,137,2)"),
        ("4 Avatar", "Skeleton + soft heatmap\nrender to MP4"),
    ]
    for i, (t, d) in enumerate(stages):
        x = Inches(0.55 + i * 3.2)
        box(s, x, Inches(1.6), Inches(3.0), Inches(2.5), INK, radius=True)
        text(s, x, Inches(1.9), Inches(3.0), Inches(0.5), t, size=18, bold=True, color=MINT, align=PP_ALIGN.CENTER)
        text(s, x + Inches(0.15), Inches(2.55), Inches(2.7), Inches(1.2), d, size=14, color=MIST, align=PP_ALIGN.CENTER)
        if i < 3:
            text(s, x + Inches(2.85), Inches(2.5), Inches(0.4), Inches(0.4), "→", size=22, bold=True, color=AMBER)

    box(s, Inches(0.7), Inches(4.5), Inches(11.9), Inches(2.4), SOFT, radius=True)
    text(s, Inches(1.0), Inches(4.75), Inches(11.3), Inches(0.35), "How this attacks the gaps", size=16, bold=True, color=INK)
    text(
        s,
        Inches(1.0),
        Inches(5.25),
        Inches(11.3),
        Inches(1.4),
        "• Generation, not only retrieval — Progressive Transformer emits new motion for typed English.\n"
        "• From-scratch attention stack (src/layers.py) — no nn.Transformer / HuggingFace backbone for the core nets.\n"
        "• Direct text→pose on How2Sign English (avoids missing public gloss file).\n"
        "• Practical engineering: HF mirror for train keypoints when Drive quota blocked; pack→train→infer CLIs.",
        size=14,
        color=TEAL,
    )

    s = prs.slides.add_slide(blank)
    set_bg(s, IVORY)
    add_fade(s)
    criterion_chip(s, "4 · NOVELTY VS BASELINES")
    text(s, Inches(0.7), Inches(0.85), Inches(12), Inches(0.45), "Compared to survey baselines", size=28, bold=True, color=INK, font="Cambria")

    # comparison columns
    box(s, Inches(0.55), Inches(1.55), Inches(6.0), Inches(5.3), INK, radius=True)
    text(s, Inches(0.8), Inches(1.8), Inches(5.5), Inches(0.4), "Typical baseline stack", size=18, bold=True, color=CORAL)
    text(
        s,
        Inches(0.8),
        Inches(2.4),
        Inches(5.5),
        Inches(4.0),
        "• Off-the-shelf Transformer APIs\n"
        "• Often gloss-dependent configs\n"
        "• Research code hard to reproduce\n"
        "• Student demos stop at retrieval\n"
        "• Pose metrics without full local pipeline\n"
        "• Avatar treated as afterthought",
        size=16,
        color=MIST,
    )
    box(s, Inches(6.8), Inches(1.55), Inches(6.0), Inches(5.3), TEAL, radius=True)
    text(s, Inches(7.05), Inches(1.8), Inches(5.5), Inches(0.4), "Our LipSign stack", size=18, bold=True, color=IVORY)
    text(
        s,
        Inches(7.05),
        Inches(2.4),
        Inches(5.5),
        Inches(4.0),
        "• Hand-built MultiHeadAttention blocks\n"
        "• Text→pose primary path on How2Sign\n"
        "• Reproducible scripts + ARCHITECTURE.md\n"
        "• Full generate_pipeline.py inference\n"
        "• Trained pose + gloss + fingerspell ckpts\n"
        "• Skeleton + heatmap renderers shipping",
        size=16,
        color=IVORY,
    )

    # Architecture detail slide
    s = prs.slides.add_slide(blank)
    set_bg(s, IVORY)
    add_fade(s)
    criterion_chip(s, "4 · MODEL 3 SPECS")
    text(s, Inches(0.7), Inches(0.85), Inches(12), Inches(0.45), "Progressive Transformer (implemented)", size=26, bold=True, color=INK, font="Cambria")
    specs = [
        ("256", "d_model"),
        ("8", "heads"),
        ("3 / 3", "enc / dec"),
        ("512", "FFN"),
        ("137×2", "pose dim"),
        ("80 ep", "full train"),
    ]
    for i, (v, lab) in enumerate(specs):
        x = Inches(0.55 + (i % 6) * 2.1)
        y = Inches(1.7)
        box(s, x, y, Inches(2.0), Inches(1.8), INK, radius=True)
        text(s, x, y + Inches(0.4), Inches(2.0), Inches(0.55), v, size=22, bold=True, color=MINT, align=PP_ALIGN.CENTER, font="Cambria")
        text(s, x, y + Inches(1.1), Inches(2.0), Inches(0.4), lab, size=13, color=MIST, align=PP_ALIGN.CENTER)

    box(s, Inches(0.7), Inches(3.9), Inches(11.9), Inches(2.9), SOFT, radius=True)
    text(s, Inches(1.0), Inches(4.15), Inches(11.3), Inches(0.35), "Training outcome (complete)", size=16, bold=True, color=INK)
    text(
        s,
        Inches(1.0),
        Inches(4.65),
        Inches(11.3),
        Inches(1.8),
        "• 31,047 packed train clips · 1,739 val · batch 4 · max_frames 120 · AdamW 1e-4 · CUDA RTX 5080\n"
        "• Best validation MSE ≈ 0.00698 (epoch checkpoint progressive_pose.pt)\n"
        "• Counter embedding drives frame-by-frame autoregressive pose emission\n"
        "• Honest limit: geometric fit ≠ reviewed ASL; photoreal RGB not trained yet",
        size=15,
        color=TEAL,
    )

    # ═══════════════════════════════════════════════
    # CRITERION 5 — Presentation / Demo
    # ═══════════════════════════════════════════════
    s = prs.slides.add_slide(blank)
    set_bg(s, PANEL)
    add_fade(s)
    text(s, Inches(0.7), Inches(2.4), Inches(12), Inches(0.4), "CRITERION 5", size=16, bold=True, color=MINT)
    text(s, Inches(0.7), Inches(3.0), Inches(12), Inches(1.0), "Demo & Progress Status", size=42, bold=True, color=IVORY, font="Cambria")

    s = prs.slides.add_slide(blank)
    set_bg(s, IVORY)
    add_fade(s)
    criterion_chip(s, "5 · DEMO")
    text(s, Inches(0.5), Inches(0.85), Inches(12.3), Inches(0.4), "Generated skeleton — “The meeting is easy.”", size=24, bold=True, color=INK, font="Cambria")
    for i in range(5):
        f = FRAMES / f"skel_{i}.jpg"
        x = Inches(0.4 + i * 2.55)
        if f.exists():
            s.shapes.add_picture(str(f), x, Inches(1.45), Inches(2.4), Inches(1.38))
    poster = FRAMES / "skel_2.jpg"
    add_movie(s, VIDEOS["skel"], Inches(2.4), Inches(3.2), Inches(8.5), Inches(3.7), poster if poster.exists() else None)
    text(s, Inches(0.5), Inches(7.05), Inches(12.3), Inches(0.25), "Click video → Play", size=12, color=MUTED, align=PP_ALIGN.CENTER)

    s = prs.slides.add_slide(blank)
    set_bg(s, IVORY)
    add_fade(s)
    criterion_chip(s, "5 · DEMO")
    text(s, Inches(0.5), Inches(0.8), Inches(12.3), Inches(0.4), "Generated vs real How2Sign signer", size=24, bold=True, color=INK, font="Cambria")
    text(s, Inches(0.5), Inches(1.25), Inches(12), Inches(0.3), "Top: our avatar frames  ·  Bottom: real RGB validation clip", size=13, color=TEAL)
    for i in range(5):
        x = Inches(0.4 + i * 2.55)
        f1, f2 = FRAMES / f"how2_{i}.jpg", FRAMES / f"real_{i}.jpg"
        if f1.exists():
            s.shapes.add_picture(str(f1), x, Inches(1.7), Inches(2.4), Inches(1.3))
        if f2.exists():
            s.shapes.add_picture(str(f2), x, Inches(3.3), Inches(2.4), Inches(1.3))
    text(s, Inches(0.5), Inches(4.8), Inches(12), Inches(0.3), "Real signer video (retrieval baseline for comparison):", size=14, color=INK)
    poster = FRAMES / "real_2.jpg"
    add_movie(s, VIDEOS["real"], Inches(3.4), Inches(5.15), Inches(6.5), Inches(2.0), poster if poster.exists() else None)

    s = prs.slides.add_slide(blank)
    set_bg(s, IVORY)
    add_fade(s)
    criterion_chip(s, "5 · STATUS")
    text(s, Inches(0.7), Inches(0.85), Inches(12), Inches(0.45), "Progress checkup snapshot", size=28, bold=True, color=INK, font="Cambria")
    done = [
        ("Done", "Domain scoped; literature baselines identified"),
        ("Done", "How2Sign train/val keypoints packed; metrics defined"),
        ("Done", "From-scratch Progressive Transformer trained 80 epochs"),
        ("Done", "Gloss Transformer + fingerspell decoder + avatar pipeline"),
        ("Done", "Inference CLI + sample videos + architecture docs"),
        ("Next", "DTW / back-translation metrics + Deaf review protocol"),
        ("Next", "Photoreal pose→RGB (needs large RGB clip train set)"),
        ("Next", "Stronger non-manuals / fingerspelling with ChicagoFSWild"),
    ]
    for i, (tag, line) in enumerate(done):
        y = Inches(1.5 + i * 0.65)
        color = MINT if tag == "Done" else AMBER
        box(s, Inches(0.7), y, Inches(1.3), Inches(0.5), INK if tag == "Done" else SOFT, radius=True)
        text(s, Inches(0.7), y + Inches(0.08), Inches(1.3), Inches(0.35), tag, size=13, bold=True, color=color if tag == "Done" else INK, align=PP_ALIGN.CENTER)
        text(s, Inches(2.2), y + Inches(0.08), Inches(10.3), Inches(0.35), line, size=15, color=INK)

    # Close
    s = prs.slides.add_slide(blank)
    set_bg(s, INK)
    add_fade(s)
    oval(s, Inches(10), Inches(-1), Inches(5), Inches(5), MINT)
    text(s, Inches(0.7), Inches(2.0), Inches(12), Inches(0.35), "SJSU PROGRESS CHECKUP", size=14, bold=True, color=MINT)
    text(s, Inches(0.7), Inches(2.55), Inches(12), Inches(0.8), "Text becomes motion.", size=40, bold=True, color=IVORY, font="Cambria")
    text(
        s,
        Inches(0.7),
        Inches(3.6),
        Inches(11.5),
        Inches(1.5),
        "Questions?\n\nRepo: github.com/Sbnikitha/text-to-sign\nDocs: ARCHITECTURE.md  ·  Demo: generate_pipeline.py",
        size=16,
        color=MIST,
    )

    prs.save(str(OUT))
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    build()
