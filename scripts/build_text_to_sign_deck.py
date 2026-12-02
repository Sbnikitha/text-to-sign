"""Build Text_to_Sign_Presentation.pptx with transitions and embedded sample videos."""

from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.ns import qn
from pptx.oxml import parse_xml
from pptx.util import Inches, Pt, Emu

ROOT = Path(__file__).resolve().parents[1]
FRAMES = ROOT / "assets" / "pptx_frames"
OUT = ROOT / "Text_to_Sign_Presentation.pptx"
VIDEOS = {
    "skel": ROOT / "outputs" / "pipeline_sign.mp4",
    "how2": ROOT / "outputs" / "pipeline_how2sign_sample.mp4",
    "real": ROOT / "outputs" / "how2sign_generated.mp4",
}

# Signal Ink palette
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

W, H = Inches(13.333), Inches(7.5)


def set_bg(slide, color: RGBColor):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_fade(slide):
    """Add a fade transition to the slide."""
    nsmap = {"p": "http://schemas.openxmlformats.org/presentationml/2006/main"}
    tr = parse_xml(
        '<p:transition xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
        'spd="med"><p:fade/></p:transition>'
    )
    sp = slide._element
    # remove existing transition
    for child in list(sp):
        if child.tag == qn("p:transition"):
            sp.remove(child)
    # insert after cSld
    cSld = sp.find(qn("p:cSld"))
    idx = list(sp).index(cSld) + 1
    sp.insert(idx, tr)


def box(slide, x, y, w, h, fill, radius=False):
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


def text(
    slide,
    x,
    y,
    w,
    h,
    content,
    *,
    size=18,
    bold=False,
    color=IVORY,
    align=PP_ALIGN.LEFT,
    font="Calibri",
):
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


def add_movie(slide, path: Path, x, y, w, h, poster: Path | None = None):
    if not path.exists():
        return None
    kwargs = {"poster_frame_image": str(poster)} if poster and poster.exists() else {}
    return slide.shapes.add_movie(
        str(path),
        x,
        y,
        w,
        h,
        mime_type="video/mp4",
        **kwargs,
    )


def build():
    prs = Presentation()
    prs.slide_width = W
    prs.slide_height = H
    blank = prs.slide_layouts[6]

    # 1 Title
    s = prs.slides.add_slide(blank)
    set_bg(s, INK)
    add_fade(s)
    oval(s, Inches(10.2), Inches(-1.2), Inches(5), Inches(5), TEAL)
    oval(s, Inches(-1.4), Inches(4.5), Inches(4), Inches(4), MINT)
    text(s, Inches(0.7), Inches(1.7), Inches(12), Inches(0.4), "LIPSIGN", size=18, bold=True, color=MINT, font="Calibri")
    text(s, Inches(0.7), Inches(2.2), Inches(12), Inches(1.0), "Text → Sign", size=54, bold=True, color=IVORY, font="Cambria")
    text(
        s,
        Inches(0.7),
        Inches(3.4),
        Inches(10),
        Inches(1.0),
        "An English sentence becomes a signing skeleton video —\ngloss, pose, and avatar in one pipeline.",
        size=20,
        color=MIST,
    )
    text(
        s,
        Inches(0.7),
        Inches(6.7),
        Inches(12),
        Inches(0.35),
        "How2Sign  ·  Progressive Transformer  ·  31,047 training clips",
        size=13,
        color=MUTED,
    )

    # 2 Agenda
    s = prs.slides.add_slide(blank)
    set_bg(s, IVORY)
    add_fade(s)
    text(s, Inches(0.7), Inches(0.4), Inches(12), Inches(0.55), "What you will see", size=34, bold=True, color=INK, font="Cambria")
    items = [
        ("01", "The problem", "Why text-to-sign needs motion, not lookup alone"),
        ("02", "Architecture", "Four stages from English to video"),
        ("03", "Pack & pose", "OpenPose JSON → normalized tensors → training"),
        ("04", "Results", "80 epochs on How2Sign, val MSE ≈ 0.007"),
        ("05", "Sample videos", "Generated skeletons + real How2Sign signer"),
    ]
    for i, (n, t, d) in enumerate(items):
        y = Inches(1.25 + i * 1.1)
        box(s, Inches(0.7), y, Inches(11.9), Inches(0.95), SOFT if i % 2 == 0 else IVORY, radius=True)
        text(s, Inches(0.95), y + Inches(0.22), Inches(1), Inches(0.5), n, size=22, bold=True, color=TEAL, font="Cambria")
        text(s, Inches(2.2), y + Inches(0.12), Inches(9.5), Inches(0.35), t, size=20, bold=True, color=INK)
        text(s, Inches(2.2), y + Inches(0.5), Inches(9.5), Inches(0.3), d, size=14, color=TEAL)

    # 3 Section problem
    s = prs.slides.add_slide(blank)
    set_bg(s, PANEL)
    add_fade(s)
    text(s, Inches(0.7), Inches(2.5), Inches(2), Inches(0.4), "01", size=18, bold=True, color=MINT)
    text(s, Inches(0.7), Inches(3.1), Inches(12), Inches(0.9), "The problem", size=46, bold=True, color=IVORY, font="Cambria")

    # 4 Problem cards
    s = prs.slides.add_slide(blank)
    set_bg(s, IVORY)
    add_fade(s)
    text(s, Inches(0.7), Inches(0.4), Inches(12), Inches(0.5), "From words to motion", size=34, bold=True, color=INK, font="Cambria")
    text(
        s,
        Inches(0.7),
        Inches(1.05),
        Inches(12),
        Inches(0.55),
        "Sign language is visual and continuous. A useful system must invent body motion — not only copy a clip.",
        size=17,
        color=TEAL,
    )
    cards = [
        ("1", "Lookup only", "Match text to a stored video. Fast, but stuck inside the dataset.", CORAL),
        ("2", "Generate pose", "Predict 137 joints every frame from English. Any sentence can move.", MINT),
        ("3", "Draw the signer", "Turn those joints into a watchable skeleton video.", AMBER),
    ]
    for i, (n, title, body, accent) in enumerate(cards):
        x = Inches(0.7 + i * 4.15)
        box(s, x, Inches(2.0), Inches(3.9), Inches(4.6), INK, radius=True)
        oval(s, x + Inches(1.4), Inches(2.4), Inches(1.1), Inches(1.1), accent)
        text(s, x + Inches(1.4), Inches(2.6), Inches(1.1), Inches(0.7), n, size=28, bold=True, color=INK, align=PP_ALIGN.CENTER)
        text(s, x + Inches(0.25), Inches(3.8), Inches(3.4), Inches(0.5), title, size=22, bold=True, color=IVORY, align=PP_ALIGN.CENTER, font="Cambria")
        text(s, x + Inches(0.3), Inches(4.5), Inches(3.3), Inches(1.5), body, size=15, color=MIST, align=PP_ALIGN.CENTER)

    # 5 Architecture section
    s = prs.slides.add_slide(blank)
    set_bg(s, PANEL)
    add_fade(s)
    text(s, Inches(0.7), Inches(2.5), Inches(2), Inches(0.4), "02", size=18, bold=True, color=MINT)
    text(s, Inches(0.7), Inches(3.1), Inches(12), Inches(0.9), "Architecture", size=46, bold=True, color=IVORY, font="Cambria")

    # 6 Four stages
    s = prs.slides.add_slide(blank)
    set_bg(s, IVORY)
    add_fade(s)
    text(s, Inches(0.7), Inches(0.35), Inches(12), Inches(0.5), "Four stages, one video", size=34, bold=True, color=INK, font="Cambria")
    stages = [
        ("English", "Any sentence you type"),
        ("Gloss", "Optional ASL order"),
        ("Pose", "137 joints × T frames"),
        ("Avatar", "Skeleton MP4"),
    ]
    for i, (t, d) in enumerate(stages):
        x = Inches(0.55 + i * 3.2)
        box(s, x, Inches(1.2), Inches(2.95), Inches(2.1), INK, radius=True)
        text(s, x, Inches(1.55), Inches(2.95), Inches(0.55), t, size=24, bold=True, color=MINT, align=PP_ALIGN.CENTER, font="Cambria")
        text(s, x + Inches(0.1), Inches(2.25), Inches(2.75), Inches(0.7), d, size=14, color=MIST, align=PP_ALIGN.CENTER)
        if i < 3:
            text(s, x + Inches(2.75), Inches(1.9), Inches(0.5), Inches(0.5), "→", size=28, bold=True, color=AMBER)
    box(s, Inches(0.7), Inches(3.7), Inches(11.9), Inches(3.3), SOFT, radius=True)
    text(s, Inches(1.0), Inches(3.95), Inches(11), Inches(0.4), "Primary path (trained)", size=16, bold=True, color=TEAL)
    text(
        s,
        Inches(1.0),
        Inches(4.5),
        Inches(11.3),
        Inches(2.2),
        "Progressive Transformer — from-scratch attention (not nn.Transformer).\n"
        "Text encoder + counter-driven pose decoder predicts (T, 137, 2).\n\n"
        "Fingerspelling — procedural A–Z / 0–9 for out-of-vocab words.\n"
        "Avatar — OpenPose bone drawing. No photoreal RGB net yet.",
        size=16,
        color=INK,
    )

    # 7 Model specs
    s = prs.slides.add_slide(blank)
    set_bg(s, IVORY)
    add_fade(s)
    text(s, Inches(0.7), Inches(0.35), Inches(12), Inches(0.5), "Progressive Transformer", size=34, bold=True, color=INK, font="Cambria")
    text(s, Inches(0.7), Inches(0.95), Inches(12), Inches(0.35), "Saunders / Camgöz / Bowden style — implemented in src/layers.py", size=15, color=TEAL)
    specs = [
        ("256", "d_model"),
        ("8", "Attention heads"),
        ("3 / 3", "Enc / Dec layers"),
        ("512", "Feed-forward"),
        ("137 × 2", "Pose dimension"),
        ("120 / 80", "Max frames train / infer"),
    ]
    for i, (v, lab) in enumerate(specs):
        col, row = i % 3, i // 3
        x = Inches(0.7 + col * 4.15)
        y = Inches(1.6 + row * 2.5)
        box(s, x, y, Inches(3.95), Inches(2.2), INK, radius=True)
        text(s, x, y + Inches(0.55), Inches(3.95), Inches(0.7), v, size=30, bold=True, color=MINT, align=PP_ALIGN.CENTER, font="Cambria")
        text(s, x, y + Inches(1.4), Inches(3.95), Inches(0.4), lab, size=14, color=MIST, align=PP_ALIGN.CENTER)

    # 8 Pack section
    s = prs.slides.add_slide(blank)
    set_bg(s, PANEL)
    add_fade(s)
    text(s, Inches(0.7), Inches(2.5), Inches(2), Inches(0.4), "03", size=18, bold=True, color=MINT)
    text(s, Inches(0.7), Inches(3.1), Inches(12), Inches(0.9), "Pack & pose", size=46, bold=True, color=IVORY, font="Cambria")

    # 9 Pack steps
    s = prs.slides.add_slide(blank)
    set_bg(s, IVORY)
    add_fade(s)
    text(s, Inches(0.7), Inches(0.35), Inches(12), Inches(0.5), "JSON keypoints → packed pose", size=32, bold=True, color=INK, font="Cambria")
    steps = [
        ("1", "OpenPose JSON", "Per frame: 25 body + 70 face + 21+21 hands. Each joint is x, y, confidence."),
        ("2", "Pack", "Stack frames → (T, 137, 2). Center on shoulders, scale by shoulder width. Save .npy."),
        ("3", "Train pose", "English tokens in → predict those poses. Masked MSE loss."),
        ("4", "Draw", "Denormalize joints and render a skeleton MP4."),
    ]
    for i, (n, t, d) in enumerate(steps):
        y = Inches(1.15 + i * 1.45)
        oval(s, Inches(0.75), y + Inches(0.15), Inches(0.7), Inches(0.7), INK)
        text(s, Inches(0.75), y + Inches(0.28), Inches(0.7), Inches(0.45), n, size=20, bold=True, color=MINT, align=PP_ALIGN.CENTER)
        text(s, Inches(1.7), y, Inches(10.5), Inches(0.4), t, size=20, bold=True, color=INK, font="Cambria")
        text(s, Inches(1.7), y + Inches(0.45), Inches(10.5), Inches(0.6), d, size=15, color=TEAL)

    # 10 Results section
    s = prs.slides.add_slide(blank)
    set_bg(s, PANEL)
    add_fade(s)
    text(s, Inches(0.7), Inches(2.5), Inches(2), Inches(0.4), "04", size=18, bold=True, color=MINT)
    text(s, Inches(0.7), Inches(3.1), Inches(12), Inches(0.9), "Training results", size=46, bold=True, color=IVORY, font="Cambria")

    # 11 Stats
    s = prs.slides.add_slide(blank)
    set_bg(s, IVORY)
    add_fade(s)
    text(s, Inches(0.7), Inches(0.35), Inches(12), Inches(0.5), "Full How2Sign pose run", size=34, bold=True, color=INK, font="Cambria")
    stats = [
        ("31,047", "Train clips packed"),
        ("80", "Epochs on RTX 5080"),
        ("0.00698", "Best val MSE"),
        ("~0.08", "RMSE (shoulder widths)"),
    ]
    for i, (v, lab) in enumerate(stats):
        x = Inches(0.7 + i * 3.15)
        box(s, x, Inches(1.2), Inches(3.0), Inches(2.5), INK, radius=True)
        text(s, x, Inches(1.7), Inches(3.0), Inches(0.9), v, size=28, bold=True, color=MINT, align=PP_ALIGN.CENTER, font="Cambria")
        text(s, x + Inches(0.15), Inches(2.75), Inches(2.7), Inches(0.55), lab, size=14, color=MIST, align=PP_ALIGN.CENTER)
    box(s, Inches(0.7), Inches(4.1), Inches(11.9), Inches(2.8), SOFT, radius=True)
    text(s, Inches(1.0), Inches(4.35), Inches(11), Inches(0.4), "How to read the MSE", size=18, bold=True, color=INK)
    text(
        s,
        Inches(1.0),
        Inches(4.9),
        Inches(11.3),
        Inches(1.6),
        "Poses are normalized to shoulder width. Val MSE 0.00698 means joints are typically within ~8% of a shoulder-width of the real OpenPose track. That is a solid geometric fit for a first model — it does not by itself prove linguistically correct ASL.",
        size=16,
        color=TEAL,
    )

    # 12 Samples section
    s = prs.slides.add_slide(blank)
    set_bg(s, PANEL)
    add_fade(s)
    text(s, Inches(0.7), Inches(2.5), Inches(2), Inches(0.4), "05", size=18, bold=True, color=MINT)
    text(s, Inches(0.7), Inches(3.1), Inches(12), Inches(0.9), "Sample videos", size=46, bold=True, color=IVORY, font="Cambria")

    # 13 Skeleton filmstrip
    s = prs.slides.add_slide(blank)
    set_bg(s, IVORY)
    add_fade(s)
    text(s, Inches(0.5), Inches(0.3), Inches(12.3), Inches(0.45), "Generated skeleton — “The meeting is easy.”", size=26, bold=True, color=INK, font="Cambria")
    text(s, Inches(0.5), Inches(0.8), Inches(12.3), Inches(0.3), "Model 3 pose → Model 4 avatar  ·  outputs/pipeline_sign.mp4", size=13, color=TEAL)
    for i in range(5):
        f = FRAMES / f"skel_{i}.jpg"
        x = Inches(0.4 + i * 2.55)
        if f.exists():
            s.shapes.add_picture(str(f), x, Inches(1.35), Inches(2.4), Inches(1.38))
        box(s, x, Inches(2.9), Inches(2.4), Inches(0.38), INK, radius=True)
        text(s, x, Inches(2.95), Inches(2.4), Inches(0.28), f"Frame {i+1}", size=12, color=MINT, align=PP_ALIGN.CENTER)

    # Embedded video skel
    poster = FRAMES / "skel_2.jpg"
    add_movie(s, VIDEOS["skel"], Inches(2.4), Inches(3.55), Inches(8.5), Inches(3.5), poster if poster.exists() else None)
    text(s, Inches(0.5), Inches(7.1), Inches(12), Inches(0.25), "Click the video and press Play", size=12, color=MUTED, align=PP_ALIGN.CENTER)

    # 14 Comparison filmstrip
    s = prs.slides.add_slide(blank)
    set_bg(s, IVORY)
    add_fade(s)
    text(s, Inches(0.5), Inches(0.25), Inches(12.3), Inches(0.4), "Generated vs real How2Sign signer", size=26, bold=True, color=INK, font="Cambria")
    text(s, Inches(0.5), Inches(0.7), Inches(12.3), Inches(0.3), "Top: our avatar  ·  Bottom: real RGB from How2Sign validation", size=13, color=TEAL)
    for i in range(5):
        x = Inches(0.4 + i * 2.55)
        f1 = FRAMES / f"how2_{i}.jpg"
        f2 = FRAMES / f"real_{i}.jpg"
        if f1.exists():
            s.shapes.add_picture(str(f1), x, Inches(1.2), Inches(2.4), Inches(1.35))
        if f2.exists():
            s.shapes.add_picture(str(f2), x, Inches(3.9), Inches(2.4), Inches(1.35))
    text(s, Inches(0.5), Inches(2.7), Inches(12), Inches(0.3), "Generated pose avatar frames", size=13, color=MUTED)
    text(s, Inches(0.5), Inches(5.4), Inches(12), Inches(0.3), "Real How2Sign signer frames", size=13, color=MUTED)

    # 15 Video how2
    s = prs.slides.add_slide(blank)
    set_bg(s, INK)
    add_fade(s)
    text(s, Inches(0.7), Inches(0.3), Inches(12), Inches(0.3), "VIDEO  ·  pipeline_how2sign_sample.mp4", size=13, bold=True, color=MINT)
    text(s, Inches(0.7), Inches(0.7), Inches(12), Inches(0.45), "Longer generated clip", size=28, bold=True, color=IVORY, font="Cambria")
    poster = FRAMES / "how2_2.jpg"
    add_movie(s, VIDEOS["how2"], Inches(2.15), Inches(1.4), Inches(9.0), Inches(5.2), poster if poster.exists() else None)

    # 16 Video real
    s = prs.slides.add_slide(blank)
    set_bg(s, INK)
    add_fade(s)
    text(s, Inches(0.7), Inches(0.3), Inches(12), Inches(0.3), "VIDEO  ·  how2sign_generated.mp4", size=13, bold=True, color=AMBER)
    text(s, Inches(0.7), Inches(0.7), Inches(12), Inches(0.45), "Real How2Sign signer", size=28, bold=True, color=IVORY, font="Cambria")
    poster = FRAMES / "real_2.jpg"
    add_movie(s, VIDEOS["real"], Inches(2.15), Inches(1.4), Inches(9.0), Inches(5.2), poster if poster.exists() else None)

    # 17 Try it
    s = prs.slides.add_slide(blank)
    set_bg(s, IVORY)
    add_fade(s)
    text(s, Inches(0.7), Inches(0.4), Inches(12), Inches(0.5), "Try it", size=34, bold=True, color=INK, font="Cambria")
    box(s, Inches(0.7), Inches(1.4), Inches(11.9), Inches(2.3), INK, radius=True)
    text(
        s,
        Inches(0.9),
        Inches(2.15),
        Inches(11.5),
        Inches(0.7),
        'python generate_pipeline.py "The meeting is easy."',
        size=22,
        color=MINT,
        align=PP_ALIGN.CENTER,
        font="Courier New",
    )
    text(
        s,
        Inches(0.7),
        Inches(4.2),
        Inches(12),
        Inches(1.8),
        "Docs: ARCHITECTURE.md\nRepo: github.com/Sbnikitha/text-to-sign\nWeights: checkpoints/progressive_pose.pt",
        size=16,
        color=TEAL,
    )

    # 18 Close
    s = prs.slides.add_slide(blank)
    set_bg(s, INK)
    add_fade(s)
    oval(s, Inches(10.2), Inches(-1.0), Inches(5), Inches(5), MINT)
    text(s, Inches(0.7), Inches(2.4), Inches(12), Inches(0.35), "LIPSIGN", size=16, bold=True, color=MINT)
    text(s, Inches(0.7), Inches(2.95), Inches(12), Inches(0.85), "Text becomes motion.", size=42, bold=True, color=IVORY, font="Cambria")
    text(s, Inches(0.7), Inches(4.1), Inches(12), Inches(0.45), "Thank you", size=22, color=MIST)

    prs.save(str(OUT))
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    build()
