/**
 * Text-to-Sign presentation — pptxgenjs
 * Run: node scripts/build_text_to_sign_deck.js
 */
const pptxgen = require("pptxgenjs");
const path = require("path");
const fs = require("fs");

const ROOT = path.resolve(__dirname, "..");
const FRAMES = path.join(ROOT, "assets", "pptx_frames");
const OUT = path.join(ROOT, "Text_to_Sign_Presentation.pptx");
const SKILL_APPLY = path.join(
  process.env.USERPROFILE || "",
  ".claude/skills/synced/985d4004-6e2e-4513-a903-0b87f7e2d171_daa4cb22-ed2a-4c4d-9104-403b2dfb148e/pptx/scripts/apply_theme.js"
);

const THEME = {
  name: "Signal Ink",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "0B1F1A",
    lt1: "F7FAF8",
    dk2: "16352C",
    lt2: "E6F2EC",
    accent1: "3DDC97",
    accent2: "F0A202",
    accent3: "2A9D8F",
    accent4: "E76F51",
    accent5: "264653",
    accent6: "A8DADC",
    hlink: "2A9D8F",
    folHlink: "264653",
  },
};

async function main() {
  const pres = new pptxgen();
  pres.layout = "LAYOUT_WIDE"; // 13.3 x 7.5
  pres.author = "Nikitha Seelam Balaji";
  pres.title = "Text to Sign";
  pres.subject = "Complete text-to-sign pipeline";
  pres.company = "LipSign";
  pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };

  const C = {
    ink: "0B1F1A",
    panel: "122A22",
    mint: "3DDC97",
    amber: "F0A202",
    ivory: "F7FAF8",
    mist: "A8DADC",
    soft: "E6F2EC",
    coral: "E76F51",
    teal: "2A9D8F",
    muted: "8FB3A8",
  };

  const fade = { type: "fade", speed: "medium" };
  const push = { type: "push", speed: "medium" };

  function img(name) {
    return path.join(FRAMES, name);
  }

  // ─── Masters ─────────────────────────────────────────────
  pres.defineSlideMaster({
    title: "DARK_TITLE",
    background: { color: C.ink },
    objects: [],
  });
  pres.defineSlideMaster({
    title: "LIGHT_CONTENT",
    background: { color: C.ivory },
    objects: [],
  });
  pres.defineSlideMaster({
    title: "DARK_SECTION",
    background: { color: C.panel },
    objects: [],
  });

  // ═══════════════════════════════════════════════════════════
  // SECTION: Open
  // ═══════════════════════════════════════════════════════════
  pres.addSection({ title: "Open" });

  // 1 Title
  {
    const s = pres.addSlide({ masterName: "DARK_TITLE", sectionTitle: "Open" });
    s.addNotes("Open with the product name, then the one-line promise.");
    try { s.transition = fade; } catch (_) {}

    s.addShape(pres.shapes.OVAL, {
      x: 9.8, y: -1.2, w: 5, h: 5,
      fill: { color: C.teal, transparency: 70 },
      objectName: "glow",
    });
    s.addShape(pres.shapes.OVAL, {
      x: -1.5, y: 4.2, w: 4, h: 4,
      fill: { color: C.mint, transparency: 82 },
      objectName: "glow2",
    });

    s.addText("LIPSIGN", {
      x: 0.7, y: 1.6, w: 12, h: 0.45,
      fontSize: 18, fontFace: "Calibri", color: C.mint, bold: true,
      charSpacing: 6, margin: 0, isTextBox: true,
    });
    s.addText("Text → Sign", {
      x: 0.7, y: 2.15, w: 12, h: 1.1,
      fontSize: 60, fontFace: "Cambria", color: C.ivory, bold: true,
      margin: 0, isTextBox: true,
    });
    s.addText("An English sentence becomes a signing skeleton video —\ngloss, pose, and avatar in one pipeline.", {
      x: 0.7, y: 3.45, w: 9.5, h: 1,
      fontSize: 20, fontFace: "Calibri", color: C.mist, margin: 0, isTextBox: true,
    });
    s.addText("How2Sign  ·  Progressive Transformer  ·  31,047 training clips", {
      x: 0.7, y: 6.7, w: 12, h: 0.35,
      fontSize: 13, fontFace: "Calibri", color: C.muted, margin: 0, isTextBox: true,
    });
  }

  // 2 Agenda
  {
    const s = pres.addSlide({ masterName: "LIGHT_CONTENT", sectionTitle: "Open" });
    try { s.transition = fade; } catch (_) {}
    s.addText("What you will see", {
      x: 0.7, y: 0.45, w: 12, h: 0.6,
      fontSize: 36, fontFace: "Cambria", color: C.ink, bold: true, margin: 0, isTextBox: true,
    });
    const items = [
      { n: "01", t: "The problem", d: "Why text-to-sign needs motion, not lookup alone" },
      { n: "02", t: "Architecture", d: "Four stages from English to video" },
      { n: "03", t: "How packing works", d: "OpenPose JSON → normalized pose tensors" },
      { n: "04", t: "Training & results", d: "80 epochs on How2Sign, val MSE ≈ 0.007" },
      { n: "05", t: "Live samples", d: "Generated skeleton videos and real signer clip" },
    ];
    items.forEach((it, i) => {
      const y = 1.35 + i * 1.05;
      s.addShape(pres.shapes.ROUNDED_RECTANGLE, {
        x: 0.7, y, w: 11.9, h: 0.9,
        fill: { color: i % 2 === 0 ? C.soft : "FFFFFF" },
        rectRadius: 0.1,
        shadow: { type: "outer", color: "000000", blur: 6, offset: 2, opacity: 0.08 },
        objectName: `row${i}`,
      });
      s.addText(it.n, {
        x: 0.95, y: y + 0.2, w: 1, h: 0.5,
        fontSize: 22, fontFace: "Cambria", color: C.teal, bold: true, margin: 0, isTextBox: true,
      });
      s.addText(it.t, {
        x: 2.2, y: y + 0.12, w: 9.5, h: 0.35,
        fontSize: 20, fontFace: "Calibri", color: C.ink, bold: true, margin: 0, isTextBox: true,
      });
      s.addText(it.d, {
        x: 2.2, y: y + 0.48, w: 9.5, h: 0.3,
        fontSize: 14, fontFace: "Calibri", color: C.teal, margin: 0, isTextBox: true,
      });
    });
  }

  // ═══════════════════════════════════════════════════════════
  // SECTION: Problem
  // ═══════════════════════════════════════════════════════════
  pres.addSection({ title: "Problem" });
  {
    const s = pres.addSlide({ masterName: "DARK_SECTION", sectionTitle: "Problem" });
    try { s.transition = push; } catch (_) {}
    s.addText("01", {
      x: 0.7, y: 2.4, w: 2, h: 0.5,
      fontSize: 18, color: C.mint, bold: true, charSpacing: 4, margin: 0, isTextBox: true,
    });
    s.addText("The problem", {
      x: 0.7, y: 3.0, w: 12, h: 0.9,
      fontSize: 48, fontFace: "Cambria", color: C.ivory, bold: true, margin: 0, isTextBox: true,
    });
  }

  {
    const s = pres.addSlide({ masterName: "LIGHT_CONTENT", sectionTitle: "Problem" });
    try { s.transition = fade; } catch (_) {}
    s.addText("From words to motion", {
      x: 0.7, y: 0.45, w: 12, h: 0.55,
      fontSize: 36, fontFace: "Cambria", color: C.ink, bold: true, margin: 0, isTextBox: true,
    });
    s.addText("Sign language is visual and continuous. A useful system must invent body motion — not only copy a clip from a fixed list.", {
      x: 0.7, y: 1.15, w: 12, h: 0.7,
      fontSize: 18, fontFace: "Calibri", color: C.teal, margin: 0, isTextBox: true,
    });

    const cards = [
      { title: "Lookup only", body: "Match text to a stored video. Fast, but stuck inside the dataset.", color: C.coral },
      { title: "Generate pose", body: "Predict 137 joints every frame from English. Any sentence can move.", color: C.mint },
      { title: "Draw the signer", body: "Turn those joints into a watchable skeleton video.", color: C.amber },
    ];
    cards.forEach((c, i) => {
      const x = 0.7 + i * 4.1;
      s.addShape(pres.shapes.ROUNDED_RECTANGLE, {
        x, y: 2.2, w: 3.85, h: 4.2,
        fill: { color: C.ink },
        rectRadius: 0.12,
        objectName: `card${i}`,
      });
      s.addShape(pres.shapes.OVAL, {
        x: x + 1.35, y: 2.55, w: 1.1, h: 1.1,
        fill: { color: c.color },
        objectName: `dot${i}`,
      });
      s.addText(String(i + 1), {
        x: x + 1.35, y: 2.75, w: 1.1, h: 0.7,
        fontSize: 28, color: C.ink, bold: true, align: "center", margin: 0, isTextBox: true,
      });
      s.addText(c.title, {
        x: x + 0.3, y: 3.9, w: 3.25, h: 0.5,
        fontSize: 22, fontFace: "Cambria", color: C.ivory, bold: true, align: "center", margin: 0, isTextBox: true,
      });
      s.addText(c.body, {
        x: x + 0.35, y: 4.55, w: 3.15, h: 1.4,
        fontSize: 15, fontFace: "Calibri", color: C.mist, align: "center", margin: 0, isTextBox: true,
      });
    });
  }

  // ═══════════════════════════════════════════════════════════
  // SECTION: Architecture
  // ═══════════════════════════════════════════════════════════
  pres.addSection({ title: "Architecture" });
  {
    const s = pres.addSlide({ masterName: "DARK_SECTION", sectionTitle: "Architecture" });
    try { s.transition = push; } catch (_) {}
    s.addText("02", {
      x: 0.7, y: 2.4, w: 2, h: 0.5,
      fontSize: 18, color: C.mint, bold: true, charSpacing: 4, margin: 0, isTextBox: true,
    });
    s.addText("Architecture", {
      x: 0.7, y: 3.0, w: 12, h: 0.9,
      fontSize: 48, fontFace: "Cambria", color: C.ivory, bold: true, margin: 0, isTextBox: true,
    });
  }

  {
    const s = pres.addSlide({ masterName: "LIGHT_CONTENT", sectionTitle: "Architecture" });
    try { s.transition = fade; } catch (_) {}
    s.addText("Four stages, one video", {
      x: 0.7, y: 0.4, w: 12, h: 0.55,
      fontSize: 36, fontFace: "Cambria", color: C.ink, bold: true, margin: 0, isTextBox: true,
    });

    const stages = [
      { t: "English", s: "Any sentence you type" },
      { t: "Gloss", s: "Optional ASL order" },
      { t: "Pose", s: "137 joints × T frames" },
      { t: "Avatar", s: "Skeleton MP4" },
    ];
    stages.forEach((st, i) => {
      const x = 0.6 + i * 3.2;
      s.addShape(pres.shapes.ROUNDED_RECTANGLE, {
        x, y: 1.4, w: 2.85, h: 2.0,
        fill: { color: C.ink },
        rectRadius: 0.1,
        objectName: `st${i}`,
      });
      s.addText(st.t, {
        x, y: 1.75, w: 2.85, h: 0.55,
        fontSize: 24, fontFace: "Cambria", color: C.mint, bold: true, align: "center", margin: 0, isTextBox: true,
      });
      s.addText(st.s, {
        x: x + 0.15, y: 2.45, w: 2.55, h: 0.6,
        fontSize: 14, color: C.mist, align: "center", margin: 0, isTextBox: true,
      });
      if (i < 3) {
        s.addText("→", {
          x: x + 2.7, y: 2.0, w: 0.5, h: 0.5,
          fontSize: 28, color: C.amber, bold: true, margin: 0, isTextBox: true,
        });
      }
    });

    s.addShape(pres.shapes.ROUNDED_RECTANGLE, {
      x: 0.7, y: 3.8, w: 11.9, h: 3.1,
      fill: { color: C.soft },
      rectRadius: 0.1,
      objectName: "detail",
    });
    s.addText("Primary path (trained)", {
      x: 1.0, y: 4.05, w: 11, h: 0.4,
      fontSize: 16, color: C.teal, bold: true, margin: 0, isTextBox: true,
    });
    s.addText([
      { text: "Progressive Transformer", options: { bold: true, breakLine: false } },
      { text: "  — from-scratch attention (not nn.Transformer). Text encoder + counter-driven pose decoder predicts (T, 137, 2).", options: { breakLine: true } },
      { text: "Fingerspelling", options: { bold: true, breakLine: false } },
      { text: "  — procedural A–Z / 0–9 hand poses for out-of-vocab words.", options: { breakLine: true } },
      { text: "Avatar", options: { bold: true, breakLine: false } },
      { text: "  — OpenPose bone drawing on a green stage. No photoreal RGB net yet.", options: { breakLine: false } },
    ], {
      x: 1.0, y: 4.55, w: 11.2, h: 2.0,
      fontSize: 15, fontFace: "Calibri", color: C.ink, margin: 0, isTextBox: true, paraSpaceAfter: 10,
    });
  }

  {
    const s = pres.addSlide({ masterName: "LIGHT_CONTENT", sectionTitle: "Architecture" });
    try { s.transition = fade; } catch (_) {}
    s.addText("Progressive Transformer", {
      x: 0.7, y: 0.4, w: 12, h: 0.55,
      fontSize: 36, fontFace: "Cambria", color: C.ink, bold: true, margin: 0, isTextBox: true,
    });
    s.addText("Saunders, Camgöz, Bowden — ECCV 2020 style, implemented from scratch in src/layers.py", {
      x: 0.7, y: 1.05, w: 12, h: 0.4,
      fontSize: 15, color: C.teal, margin: 0, isTextBox: true,
    });

    const specs = [
      ["d_model", "256"],
      ["Heads", "8"],
      ["Enc / Dec layers", "3 / 3"],
      ["FFN", "512"],
      ["Pose dim", "137 × 2"],
      ["Max frames", "120 train / 80 infer"],
    ];
    specs.forEach((row, i) => {
      const col = i % 3;
      const r = Math.floor(i / 3);
      const x = 0.7 + col * 4.1;
      const y = 1.8 + r * 2.2;
      s.addShape(pres.shapes.ROUNDED_RECTANGLE, {
        x, y, w: 3.85, h: 1.9,
        fill: { color: C.ink },
        rectRadius: 0.1,
        objectName: `sp${i}`,
      });
      s.addText(row[1], {
        x, y: y + 0.45, w: 3.85, h: 0.7,
        fontSize: 32, fontFace: "Cambria", color: C.mint, bold: true, align: "center", margin: 0, isTextBox: true,
      });
      s.addText(row[0], {
        x, y: y + 1.2, w: 3.85, h: 0.4,
        fontSize: 14, color: C.mist, align: "center", margin: 0, isTextBox: true,
      });
    });
  }

  // ═══════════════════════════════════════════════════════════
  // SECTION: Data
  // ═══════════════════════════════════════════════════════════
  pres.addSection({ title: "Data" });
  {
    const s = pres.addSlide({ masterName: "DARK_SECTION", sectionTitle: "Data" });
    try { s.transition = push; } catch (_) {}
    s.addText("03", {
      x: 0.7, y: 2.4, w: 2, h: 0.5,
      fontSize: 18, color: C.mint, bold: true, charSpacing: 4, margin: 0, isTextBox: true,
    });
    s.addText("Pack & pose", {
      x: 0.7, y: 3.0, w: 12, h: 0.9,
      fontSize: 48, fontFace: "Cambria", color: C.ivory, bold: true, margin: 0, isTextBox: true,
    });
  }

  {
    const s = pres.addSlide({ masterName: "LIGHT_CONTENT", sectionTitle: "Data" });
    try { s.transition = fade; } catch (_) {}
    s.addText("JSON keypoints → packed pose", {
      x: 0.7, y: 0.4, w: 12, h: 0.55,
      fontSize: 34, fontFace: "Cambria", color: C.ink, bold: true, margin: 0, isTextBox: true,
    });

    const steps = [
      { n: "1", t: "OpenPose JSON", d: "Per frame: 25 body + 70 face + 21+21 hands. Each joint is x, y, confidence." },
      { n: "2", t: "Pack", d: "Stack frames → (T, 137, 2). Center on shoulders, scale by shoulder width. Save .npy." },
      { n: "3", t: "Train pose", d: "English tokens in → predict those poses. Masked MSE loss." },
      { n: "4", t: "Draw", d: "Denormalize joints and render a skeleton MP4." },
    ];
    steps.forEach((st, i) => {
      const y = 1.2 + i * 1.4;
      s.addShape(pres.shapes.OVAL, {
        x: 0.75, y: y + 0.15, w: 0.7, h: 0.7,
        fill: { color: C.ink },
        objectName: `sn${i}`,
      });
      s.addText(st.n, {
        x: 0.75, y: y + 0.28, w: 0.7, h: 0.45,
        fontSize: 20, color: C.mint, bold: true, align: "center", margin: 0, isTextBox: true,
      });
      s.addText(st.t, {
        x: 1.7, y: y, w: 10.5, h: 0.4,
        fontSize: 20, fontFace: "Cambria", color: C.ink, bold: true, margin: 0, isTextBox: true,
      });
      s.addText(st.d, {
        x: 1.7, y: y + 0.45, w: 10.5, h: 0.55,
        fontSize: 15, color: C.teal, margin: 0, isTextBox: true,
      });
    });
  }

  // ═══════════════════════════════════════════════════════════
  // SECTION: Results
  // ═══════════════════════════════════════════════════════════
  pres.addSection({ title: "Results" });
  {
    const s = pres.addSlide({ masterName: "DARK_SECTION", sectionTitle: "Results" });
    try { s.transition = push; } catch (_) {}
    s.addText("04", {
      x: 0.7, y: 2.4, w: 2, h: 0.5,
      fontSize: 18, color: C.mint, bold: true, charSpacing: 4, margin: 0, isTextBox: true,
    });
    s.addText("Training results", {
      x: 0.7, y: 3.0, w: 12, h: 0.9,
      fontSize: 48, fontFace: "Cambria", color: C.ivory, bold: true, margin: 0, isTextBox: true,
    });
  }

  {
    const s = pres.addSlide({ masterName: "LIGHT_CONTENT", sectionTitle: "Results" });
    try { s.transition = fade; } catch (_) {}
    s.addText("Full How2Sign pose run", {
      x: 0.7, y: 0.4, w: 12, h: 0.55,
      fontSize: 36, fontFace: "Cambria", color: C.ink, bold: true, margin: 0, isTextBox: true,
    });

    const stats = [
      { v: "31,047", l: "Train clips packed" },
      { v: "80", l: "Epochs on RTX 5080" },
      { v: "0.00698", l: "Best val MSE" },
      { v: "~0.08", l: "RMSE (shoulder widths)" },
    ];
    stats.forEach((st, i) => {
      const x = 0.7 + (i % 4) * 3.15;
      s.addShape(pres.shapes.ROUNDED_RECTANGLE, {
        x, y: 1.3, w: 3.0, h: 2.4,
        fill: { color: C.ink },
        rectRadius: 0.1,
        objectName: `stat${i}`,
      });
      s.addText(st.v, {
        x, y: 1.75, w: 3.0, h: 0.9,
        fontSize: 28, fontFace: "Cambria", color: C.mint, bold: true, align: "center", margin: 0, isTextBox: true,
      });
      s.addText(st.l, {
        x: x + 0.15, y: 2.8, w: 2.7, h: 0.55,
        fontSize: 14, color: C.mist, align: "center", margin: 0, isTextBox: true,
      });
    });

    s.addShape(pres.shapes.ROUNDED_RECTANGLE, {
      x: 0.7, y: 4.1, w: 11.9, h: 2.7,
      fill: { color: C.soft },
      rectRadius: 0.1,
      objectName: "note",
    });
    s.addText("How to read the MSE", {
      x: 1.0, y: 4.35, w: 11, h: 0.4,
      fontSize: 18, color: C.ink, bold: true, margin: 0, isTextBox: true,
    });
    s.addText("Poses are normalized to shoulder width. Val MSE 0.00698 means joints are typically within ~8% of a shoulder-width of the real OpenPose track. That is a solid geometric fit for a first model — it does not by itself prove linguistically correct ASL.", {
      x: 1.0, y: 4.9, w: 11.3, h: 1.5,
      fontSize: 16, color: C.teal, margin: 0, isTextBox: true,
    });
  }

  // ═══════════════════════════════════════════════════════════
  // SECTION: Samples
  // ═══════════════════════════════════════════════════════════
  pres.addSection({ title: "Samples" });
  {
    const s = pres.addSlide({ masterName: "DARK_SECTION", sectionTitle: "Samples" });
    try { s.transition = push; } catch (_) {}
    s.addText("05", {
      x: 0.7, y: 2.4, w: 2, h: 0.5,
      fontSize: 18, color: C.mint, bold: true, charSpacing: 4, margin: 0, isTextBox: true,
    });
    s.addText("Sample videos", {
      x: 0.7, y: 3.0, w: 12, h: 0.9,
      fontSize: 48, fontFace: "Cambria", color: C.ivory, bold: true, margin: 0, isTextBox: true,
    });
  }

  // Skeleton filmstrip — meeting is easy
  {
    const s = pres.addSlide({ masterName: "LIGHT_CONTENT", sectionTitle: "Samples" });
    try { s.transition = fade; } catch (_) {}
    s.addText("Generated skeleton — “The meeting is easy.”", {
      x: 0.5, y: 0.35, w: 12.3, h: 0.5,
      fontSize: 28, fontFace: "Cambria", color: C.ink, bold: true, margin: 0, isTextBox: true,
    });
    s.addText("Model 3 pose → Model 4 avatar  ·  outputs/pipeline_sign.mp4", {
      x: 0.5, y: 0.9, w: 12.3, h: 0.35,
      fontSize: 14, color: C.teal, margin: 0, isTextBox: true,
    });
    for (let i = 0; i < 5; i++) {
      const x = 0.45 + i * 2.55;
      const f = img(`skel_${i}.jpg`);
      if (fs.existsSync(f)) {
        s.addImage({ path: f, x, y: 1.5, w: 2.4, h: 1.38, objectName: `skel${i}` });
      }
      s.addShape(pres.shapes.ROUNDED_RECTANGLE, {
        x, y: 3.05, w: 2.4, h: 0.4,
        fill: { color: C.ink },
        rectRadius: 0.06,
        objectName: `cap${i}`,
      });
      s.addText(`Frame ${i + 1}`, {
        x, y: 3.1, w: 2.4, h: 0.3,
        fontSize: 12, color: C.mint, align: "center", margin: 0, isTextBox: true,
      });
    }
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, {
      x: 0.5, y: 3.8, w: 12.3, h: 3.2,
      fill: { color: C.ink },
      rectRadius: 0.1,
      objectName: "box",
    });
    s.addText("Play the embedded video on the next slide", {
      x: 0.8, y: 4.6, w: 11.7, h: 0.5,
      fontSize: 24, fontFace: "Cambria", color: C.ivory, bold: true, align: "center", margin: 0, isTextBox: true,
    });
    s.addText("In PowerPoint: click the video → Play. Companion files also live in the outputs folder.", {
      x: 1.2, y: 5.4, w: 10.9, h: 0.7,
      fontSize: 16, color: C.mist, align: "center", margin: 0, isTextBox: true,
    });
  }

  // Placeholder slide for embedded video 1 (COM will insert)
  {
    const s = pres.addSlide({ masterName: "DARK_TITLE", sectionTitle: "Samples" });
    try { s.transition = fade; } catch (_) {}
    s.addText("VIDEO  ·  pipeline_sign.mp4", {
      x: 0.7, y: 0.4, w: 12, h: 0.4,
      fontSize: 14, color: C.mint, bold: true, charSpacing: 3, margin: 0, isTextBox: true,
    });
    s.addText("Generated signer", {
      x: 0.7, y: 0.9, w: 12, h: 0.55,
      fontSize: 32, fontFace: "Cambria", color: C.ivory, bold: true, margin: 0, isTextBox: true,
    });
    // Marker shape where video will sit
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, {
      x: 2.15, y: 1.7, w: 9.0, h: 5.0,
      fill: { color: "16352C" },
      rectRadius: 0.08,
      objectName: "VIDEO_SLOT_SKEL",
    });
    s.addText("Embedding video…", {
      x: 2.15, y: 3.8, w: 9.0, h: 0.5,
      fontSize: 18, color: C.muted, align: "center", margin: 0, isTextBox: true,
    });
  }

  // How2Sign long sentence filmstrip
  {
    const s = pres.addSlide({ masterName: "LIGHT_CONTENT", sectionTitle: "Samples" });
    try { s.transition = fade; } catch (_) {}
    s.addText("Generated skeleton — How2Sign-style sentence", {
      x: 0.5, y: 0.35, w: 12.3, h: 0.5,
      fontSize: 26, fontFace: "Cambria", color: C.ink, bold: true, margin: 0, isTextBox: true,
    });
    s.addText("“We're going to work on a arm drill…”  ·  outputs/pipeline_how2sign_sample.mp4", {
      x: 0.5, y: 0.9, w: 12.3, h: 0.35,
      fontSize: 13, color: C.teal, margin: 0, isTextBox: true,
    });
    for (let i = 0; i < 5; i++) {
      const x = 0.45 + i * 2.55;
      const f = img(`how2_${i}.jpg`);
      if (fs.existsSync(f)) {
        s.addImage({ path: f, x, y: 1.5, w: 2.4, h: 1.38, objectName: `h${i}` });
      }
    }
    // Real signer comparison
    s.addText("Compare: real How2Sign RGB (retrieval baseline)", {
      x: 0.5, y: 3.2, w: 12.3, h: 0.4,
      fontSize: 18, fontFace: "Cambria", color: C.ink, bold: true, margin: 0, isTextBox: true,
    });
    for (let i = 0; i < 5; i++) {
      const x = 0.45 + i * 2.55;
      const f = img(`real_${i}.jpg`);
      if (fs.existsSync(f)) {
        s.addImage({ path: f, x, y: 3.75, w: 2.4, h: 1.35, objectName: `r${i}` });
      }
    }
    s.addText("Top: our generated pose avatar  ·  Bottom: real recorded signer from How2Sign val", {
      x: 0.5, y: 6.7, w: 12.3, h: 0.35,
      fontSize: 13, color: C.muted, margin: 0, isTextBox: true,
    });
  }

  // Embedded video 2 slot
  {
    const s = pres.addSlide({ masterName: "DARK_TITLE", sectionTitle: "Samples" });
    try { s.transition = fade; } catch (_) {}
    s.addText("VIDEO  ·  pipeline_how2sign_sample.mp4", {
      x: 0.7, y: 0.4, w: 12, h: 0.4,
      fontSize: 14, color: C.mint, bold: true, charSpacing: 3, margin: 0, isTextBox: true,
    });
    s.addText("Longer generated clip", {
      x: 0.7, y: 0.9, w: 12, h: 0.55,
      fontSize: 32, fontFace: "Cambria", color: C.ivory, bold: true, margin: 0, isTextBox: true,
    });
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, {
      x: 2.15, y: 1.7, w: 9.0, h: 5.0,
      fill: { color: "16352C" },
      rectRadius: 0.08,
      objectName: "VIDEO_SLOT_HOW2",
    });
  }

  // Real RGB video slot
  {
    const s = pres.addSlide({ masterName: "DARK_TITLE", sectionTitle: "Samples" });
    try { s.transition = fade; } catch (_) {}
    s.addText("VIDEO  ·  how2sign_generated.mp4", {
      x: 0.7, y: 0.4, w: 12, h: 0.4,
      fontSize: 14, color: C.amber, bold: true, charSpacing: 3, margin: 0, isTextBox: true,
    });
    s.addText("Real How2Sign signer", {
      x: 0.7, y: 0.9, w: 12, h: 0.55,
      fontSize: 32, fontFace: "Cambria", color: C.ivory, bold: true, margin: 0, isTextBox: true,
    });
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, {
      x: 2.15, y: 1.7, w: 9.0, h: 5.0,
      fill: { color: "16352C" },
      rectRadius: 0.08,
      objectName: "VIDEO_SLOT_REAL",
    });
  }

  // ═══════════════════════════════════════════════════════════
  // SECTION: Close
  // ═══════════════════════════════════════════════════════════
  pres.addSection({ title: "Close" });
  {
    const s = pres.addSlide({ masterName: "LIGHT_CONTENT", sectionTitle: "Close" });
    try { s.transition = fade; } catch (_) {}
    s.addText("Try it", {
      x: 0.7, y: 0.45, w: 12, h: 0.55,
      fontSize: 36, fontFace: "Cambria", color: C.ink, bold: true, margin: 0, isTextBox: true,
    });
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, {
      x: 0.7, y: 1.4, w: 11.9, h: 2.2,
      fill: { color: C.ink },
      rectRadius: 0.1,
      objectName: "cmd",
    });
    s.addText("python generate_pipeline.py \"The meeting is easy.\"", {
      x: 1.0, y: 2.15, w: 11.3, h: 0.6,
      fontSize: 22, fontFace: "Courier New", color: C.mint, align: "center", margin: 0, isTextBox: true,
    });
    s.addText([
      { text: "Docs: ", options: { bold: true } },
      { text: "ARCHITECTURE.md   ·   Repo: github.com/Sbnikitha/text-to-sign", options: { breakLine: true } },
      { text: "Weights: ", options: { bold: true } },
      { text: "checkpoints/progressive_pose.pt", options: { breakLine: false } },
    ], {
      x: 0.7, y: 4.0, w: 12, h: 1.2,
      fontSize: 16, color: C.teal, margin: 0, isTextBox: true, paraSpaceAfter: 8,
    });
  }

  {
    const s = pres.addSlide({ masterName: "DARK_TITLE", sectionTitle: "Close" });
    try { s.transition = fade; } catch (_) {}
    s.addShape(pres.shapes.OVAL, {
      x: 10.2, y: -1.0, w: 5, h: 5,
      fill: { color: C.mint, transparency: 78 },
      objectName: "g",
    });
    s.addText("LIPSIGN", {
      x: 0.7, y: 2.3, w: 12, h: 0.4,
      fontSize: 16, color: C.mint, bold: true, charSpacing: 6, margin: 0, isTextBox: true,
    });
    s.addText("Text becomes motion.", {
      x: 0.7, y: 2.9, w: 12, h: 0.9,
      fontSize: 44, fontFace: "Cambria", color: C.ivory, bold: true, margin: 0, isTextBox: true,
    });
    s.addText("Thank you", {
      x: 0.7, y: 4.1, w: 12, h: 0.5,
      fontSize: 22, color: C.mist, margin: 0, isTextBox: true,
    });
  }

  await pres.writeFile({ fileName: OUT });
  console.log("Wrote", OUT);

  if (fs.existsSync(SKILL_APPLY)) {
    try {
      const { applyTheme } = require(SKILL_APPLY);
      await applyTheme(OUT, THEME);
      console.log("Theme applied");
    } catch (e) {
      console.log("Theme apply skipped:", e.message);
    }
  }
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
