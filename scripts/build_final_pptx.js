const pptxgen = require("pptxgenjs");
const { applyTheme } = require("C:/Users/ADS-Research-001/.claude/skills/synced/985d4004-6e2e-4513-a903-0b87f7e2d171_daa4cb22-ed2a-4c4d-9104-403b2dfb148e/pptx/scripts/apply_theme.js");

const THEME = {
  name: "LipSign",
  colors: {
    dk1: "1C1410",
    lt1: "FFFFFF",
    dk2: "3E4A4E",
    lt2: "F3F6F7",
    accent1: "C4512C",
    accent2: "1B4D5C",
    accent3: "2E6B4F",
    accent4: "8C3A24",
    accent5: "C4843A",
    accent6: "5C4A6E",
    hlink: "1B4D5C",
    folHlink: "8C3A24",
  },
};

const pres = new pptxgen();
pres.defineLayout({ name: "WIDE", width: 13.333, height: 7.5 });
pres.layout = "WIDE";
pres.theme = { headFontFace: "Cambria", bodyFontFace: "Calibri" };
pres.title = "LipSign — English to continuous ASL";
pres.subject = "Final presentation";
pres.author = "LipSign";

const C = pres.SchemeColor;

pres.defineSlideMaster({
  title: "Dark",
  background: { color: "1C1410" },
  objects: [
    {
      placeholder: {
        options: {
          name: "title",
          type: "title",
          x: 0.6,
          y: 1.85,
          w: 12.1,
          h: 1.35,
          fontFace: "Cambria",
          fontSize: 48,
          bold: true,
          color: "FFFFFF",
          margin: 0,
        },
        text: "",
      },
    },
  ],
});

pres.defineSlideMaster({
  title: "Content",
  background: { color: "FFFFFF" },
  objects: [
    {
      placeholder: {
        options: {
          name: "title",
          type: "title",
          x: 0.55,
          y: 0.28,
          w: 11.3,
          h: 0.58,
          fontFace: "Cambria",
          fontSize: 32,
          bold: true,
          color: "1C1410",
          margin: 0,
          valign: "middle",
        },
        text: "",
      },
    },
    {
      text: {
        text: "LipSign",
        options: {
          x: 0.55,
          y: 7.12,
          w: 2.2,
          h: 0.26,
          fontFace: "Calibri",
          fontSize: 12,
          color: "3E4A4E",
          margin: 0,
        },
      },
    },
  ],
  slideNumber: { x: 12.15, y: 7.12, w: 0.7, h: 0.26, fontFace: "Calibri", fontSize: 12, color: "3E4A4E" },
});

function dots(slide, x, y, color) {
  for (let i = 0; i < 3; i++) {
    slide.addShape(pres.shapes.OVAL, {
      x: x + i * 0.22,
      y,
      w: 0.13,
      h: 0.13,
      fill: { color },
      objectName: "keypoint " + (i + 1),
    });
  }
}

function card(slide, x, y, w, h, name) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, {
    x,
    y,
    w,
    h,
    fill: { color: "F3F6F7" },
    rectRadius: 0.08,
    objectName: name,
  });
}

function ink(slide, text, opts) {
  slide.addText(text, Object.assign({ isTextBox: true, margin: 0, fontFace: "Calibri", color: C.text1 }, opts));
}

function border() {
  const edge = () => ({ pt: 0.6, color: "E2E7E9" });
  return [edge(), edge(), edge(), edge()];
}

function th(text) {
  return {
    text,
    options: { fill: { color: "1B4D5C" }, color: "FFFFFF", bold: true, align: "center", valign: "middle", margin: 4 },
  };
}
function td(text, opts) {
  return { text, options: Object.assign({ align: "center", valign: "middle", margin: 4, color: "1C1410" }, opts || {}) };
}

// ---------------------------------------------------------------------------
// 1. Hello + achievements
// ---------------------------------------------------------------------------
pres.addSection({ title: "Opening" });
{
  const s = pres.addSlide({ masterName: "Dark", sectionTitle: "Opening" });
  dots(s, 0.6, 0.48, "C4843A");
  s.addText("Hello", {
    placeholder: "title",
  });
  ink(s, "LipSign  ·  English text  →  continuous ASL motion  →  watchable signer video", {
    x: 0.6, y: 3.25, w: 12.0, h: 0.42,
    fontSize: 18, color: "F3F6F7",
  });
  const stats = [
    ["0.00698", "Best validation pose MSE\non How2Sign"],
    ["87%", "Joints within 0.1\nshoulder width"],
    ["30 / 30", "Videos share the\nsame keypoints"],
    ["6.1×", "NPU vs CPU\non pose → RGB"],
  ];
  stats.forEach((pair, i) => {
    const x = 0.6 + i * 3.15;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, {
      x, y: 4.05, w: 2.95, h: 2.15,
      fill: { color: "2A221C" },
      rectRadius: 0.08,
      objectName: "achievement " + (i + 1),
    });
    s.addText(pair[0], {
      x, y: 4.22, w: 2.95, h: 0.85,
      fontFace: "Cambria", fontSize: 32, bold: true, color: "C4843A",
      align: "center", margin: 0, isTextBox: true,
    });
    s.addText(pair[1], {
      x: x + 0.15, y: 5.15, w: 2.65, h: 0.85,
      fontFace: "Calibri", fontSize: 14, color: "F3F6F7",
      align: "center", margin: 0, isTextBox: true,
    });
  });
  s.addNotes("Open with the goal in one sentence: English text becomes a continuous pose, and that pose becomes a signer video. The four numbers are the ones to remember: pose error, keypoint accuracy, motion lock, and NPU speedup.");
}

// ---------------------------------------------------------------------------
// 2. Domain
// ---------------------------------------------------------------------------
pres.addSection({ title: "Domain" });
{
  const s = pres.addSlide({ masterName: "Content", sectionTitle: "Domain" });
  dots(s, 12.15, 0.48, "C4512C");
  s.addText("Domain: continuous sign production", { placeholder: "title" });
  ink(s, "American Sign Language production. The system turns a written English sentence into a motion a person can watch.", {
    x: 0.55, y: 1.05, w: 12.2, h: 0.55,
    fontSize: 16, color: C.text2,
  });
  const problems = [
    ["Motion carries the meaning", "Handshape, location, movement, and the face all change the sign. A still image is not enough."],
    ["Sentences, not flashcards", "How2Sign is continuous signing. The model has to hold a sequence, not one isolated gloss."],
    ["A small joint error matters", "Joints are stored in shoulder widths. A shift of a tenth of that width moves the hand to the wrong place."],
    ["The video must follow the pose", "Skeleton, animated signer, and photoreal frame have to read one motion. A pretty frame with different joints is the wrong sign."],
  ];
  problems.forEach((p, i) => {
    const col = i % 2;
    const row = Math.floor(i / 2);
    const x = 0.55 + col * 6.35;
    const y = 1.85 + row * 2.35;
    card(s, x, y, 6.1, 2.15, "problem " + (i + 1));
    s.addText(String(i + 1), {
      x: x + 0.22, y: y + 0.28, w: 0.5, h: 0.45,
      fontFace: "Cambria", fontSize: 22, bold: true, color: "C4512C",
      margin: 0, isTextBox: true,
    });
    s.addText(p[0], {
      x: x + 0.75, y: y + 0.28, w: 5.05, h: 0.45,
      fontFace: "Cambria", fontSize: 20, bold: true, color: C.text1,
      margin: 0, isTextBox: true,
    });
    s.addText(p[1], {
      x: x + 0.28, y: y + 0.95, w: 5.55, h: 0.95,
      fontFace: "Calibri", fontSize: 15, color: C.text2,
      margin: 0, isTextBox: true,
    });
  });
  s.addNotes("Domain is sign language production, not recognition. The problem is continuous motion: four channels of meaning at once, sentence length, and a video that is not allowed to drift off the predicted joints.");
}

// ---------------------------------------------------------------------------
// 3. Baselines, dataset, metrics
// ---------------------------------------------------------------------------
pres.addSection({ title: "Baselines" });
{
  const s = pres.addSlide({ masterName: "Content", sectionTitle: "Baselines" });
  dots(s, 12.15, 0.48, "C4512C");
  s.addText("Baselines, How2Sign, and the metrics", { placeholder: "title" });

  card(s, 0.55, 1.08, 6.15, 5.75, "baseline card");
  ink(s, "What already existed", {
    x: 0.78, y: 1.22, w: 5.7, h: 0.36,
    fontFace: "Cambria", fontSize: 18, bold: true, color: "1B4D5C",
  });
  const bases = [
    ["Progressive Transformers", "Saunders, Camgöz, Bowden, ECCV 2020. A counter tells the decoder which frame to emit next. This is the pose model we train."],
    ["How2Sign", "Duarte et al., CVPR 2021. Continuous ASL with English and OpenPose. Their paper is the dataset, not a text-to-pose score we can copy."],
    ["Retrieval", "TF-IDF copies the nearest real clip. It looks like a real signer and ignores the predicted joints, so it was dropped."],
    ["Template grammar", "320 English–gloss sentences. Useful for known school phrases. It does not cover open How2Sign text."],
  ];
  bases.forEach((b, i) => {
    const y = 1.7 + i * 1.22;
    ink(s, b[0], { x: 0.82, y, w: 5.6, h: 0.32, fontSize: 15, bold: true });
    ink(s, b[1], { x: 0.82, y: y + 0.32, w: 5.6, h: 0.82, fontSize: 13, color: C.text2 });
  });

  card(s, 6.9, 1.08, 5.9, 2.55, "data card");
  ink(s, "How2Sign, packed", {
    x: 7.12, y: 1.22, w: 5.45, h: 0.32,
    fontFace: "Cambria", fontSize: 18, bold: true, color: "1B4D5C",
  });
  s.addTable(
    [
      [th("Split"), th("Paper"), th("Packed clips")],
      [td("Train"), td("31,128"), td("31,047")],
      [td("Val"), td("1,741"), td("1,739")],
      [td("Test"), td("2,322"), td("2,343")],
    ],
    {
      x: 7.12, y: 1.68, w: 5.45, h: 1.7,
      colW: [1.5, 1.9, 2.05],
      border: border(),
      fontFace: "Calibri",
      fontSize: 13,
      color: "1C1410",
    }
  );

  card(s, 6.9, 3.8, 5.9, 3.03, "metric card");
  ink(s, "How a score is defined", {
    x: 7.12, y: 3.94, w: 5.45, h: 0.32,
    fontFace: "Cambria", fontSize: 18, bold: true, color: "1B4D5C",
  });
  ink(s, "Keypoints. Masked MSE on (x, y) in shoulder widths, then RMSE, then PCK: the share of joints inside 0.1 or 0.2 shoulder widths.\n\nRGB. L1 and PSNR on the full 256×256 frame. No crop.\n\nClips are frame-aligned, so the score is MSE and PCK. Dynamic time warping (DTW) is for two signs at different speeds.", {
    x: 7.12, y: 4.34, w: 5.45, h: 2.3,
    fontSize: 13, color: C.text2,
  });
  s.addNotes("Baselines: Progressive Transformers are the architecture we adopt. How2Sign is the data. Retrieval and the 320-sentence grammar are the baselines we moved past. Metrics: MSE, RMSE, and PCK for keypoints; L1 and PSNR for RGB. DTW means Dynamic Time Warping. We do not report a DTW number because the packed clips are already frame-aligned.");
}

// ---------------------------------------------------------------------------
// 4. Pipeline / novelty
// ---------------------------------------------------------------------------
pres.addSection({ title: "Approach" });
{
  const s = pres.addSlide({ masterName: "Content", sectionTitle: "Approach" });
  dots(s, 12.15, 0.48, "C4512C");
  s.addText("Approach: four models, one pose", { placeholder: "title" });
  ink(s, "English  →  (T, 137, 2)  →  signer video.    T is the frame count.    137 joints.    The last 2 is (x, y). Confidence is dropped.", {
    x: 0.55, y: 1.02, w: 12.2, h: 0.42,
    fontSize: 16, color: C.text2,
  });

  const models = [
    ["1", "Gloss", "Transformer", "4 encoder +\n4 decoder", "0 conv", "English → gloss"],
    ["2", "Pose encode", "Transformer", "3 encoder\nlayers", "0 conv", "Text → memory"],
    ["3", "Pose step", "Transformer", "3 decoder\nlayers", "0 conv", "Next (137, 2)"],
    ["4", "Pose → RGB", "U-Net", "6 down +\n6 up", "12 conv", "Frame → RGB"],
  ];
  models.forEach((m, i) => {
    const x = 0.55 + i * 3.2;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, {
      x, y: 1.62, w: 3.02, h: 3.55,
      fill: { color: i === 3 ? "1B4D5C" : "F3F6F7" },
      rectRadius: 0.08,
      objectName: "model " + m[1],
    });
    const fg = i === 3 ? "FFFFFF" : "1C1410";
    const sub = i === 3 ? "F3F6F7" : "3E4A4E";
    const num = i === 3 ? "C4843A" : "C4512C";
    s.addText(m[0], {
      x: x + 0.16, y: 1.76, w: 2.7, h: 0.38,
      fontFace: "Cambria", fontSize: 20, bold: true, color: num, margin: 0, isTextBox: true,
    });
    s.addText(m[1], {
      x: x + 0.16, y: 2.16, w: 2.7, h: 0.4,
      fontFace: "Cambria", fontSize: 20, bold: true, color: fg, margin: 0, isTextBox: true,
    });
    s.addText(m[2], {
      x: x + 0.16, y: 2.58, w: 2.7, h: 0.32,
      fontFace: "Calibri", fontSize: 14, color: sub, margin: 0, isTextBox: true,
    });
    s.addText(m[3], {
      x: x + 0.16, y: 3.05, w: 2.7, h: 0.85,
      fontFace: "Calibri", fontSize: 16, color: fg, margin: 0, isTextBox: true,
    });
    s.addText(m[4], {
      x: x + 0.16, y: 3.95, w: 2.7, h: 0.32,
      fontFace: "Calibri", fontSize: 15, bold: true, color: num, margin: 0, isTextBox: true,
    });
    s.addText(m[5], {
      x: x + 0.16, y: 4.4, w: 2.7, h: 0.5,
      fontFace: "Calibri", fontSize: 14, color: sub, margin: 0, isTextBox: true,
    });
  });

  card(s, 0.55, 5.35, 12.25, 1.55, "novelty note");
  ink(s, "Models 2 and 3 are one Progressive Transformer, split so the NPU runs a single step. The counter embedding, from Saunders et al., picks the next frame. An out-of-vocabulary word (OOV), such as a name, is fingerspelled into the same (T, 137, 2) stream. Skeleton, animated signer, and photoreal frame all read that tensor.", {
    x: 0.78, y: 5.52, w: 11.8, h: 1.22,
    fontSize: 15, color: C.text1,
  });
  s.addNotes("Four compiled models. Gloss is a transformer. Pose encode and pose step are the Progressive Transformer. Pose to RGB is the only convolutional network, 12 layers. The 2 in (T, 137, 2) is x and y. OOV means out of vocabulary: those words are fingerspelled, not guessed as a gloss.");
}

// ---------------------------------------------------------------------------
// 5. Transformer architectures
// ---------------------------------------------------------------------------
{
  const s = pres.addSlide({ masterName: "Content", sectionTitle: "Approach" });
  dots(s, 12.15, 0.48, "C4512C");
  s.addText("Two transformers, no convolutions", { placeholder: "title" });
  ink(s, "Built from scratch: embedding, multi-head attention, residual, LayerNorm, and a two-linear feed-forward. Not torch.nn.Transformer.", {
    x: 0.55, y: 1.02, w: 12.2, h: 0.4,
    fontSize: 15, color: C.text2,
  });

  // Gloss
  card(s, 0.55, 1.55, 6.2, 5.3, "gloss arch");
  ink(s, "1  ·  Gloss Transformer", {
    x: 0.78, y: 1.7, w: 5.75, h: 0.38,
    fontFace: "Cambria", fontSize: 20, bold: true, color: "C4512C",
  });
  const glossRows = [
    ["Width", "d = 256,  8 heads,  FFN 512"],
    ["Encoder", "4 blocks: self-attention + feed-forward"],
    ["Decoder", "4 blocks: masked self-attention, cross-attention, feed-forward"],
    ["Each block", "attention, residual, LayerNorm, then Linear → ReLU → Linear"],
    ["Convolutions", "0"],
    ["Train", "320-style templates, AdamW, 40 epochs, exact gloss match"],
    ["NPU graph", "gloss_one_step  ·  source 32, target step 8"],
  ];
  glossRows.forEach((r, i) => {
    const y = 2.2 + i * 0.62;
    ink(s, r[0], { x: 0.82, y, w: 1.7, h: 0.5, fontSize: 14, bold: true, color: "1B4D5C" });
    ink(s, r[1], { x: 2.55, y, w: 3.95, h: 0.5, fontSize: 14 });
  });

  card(s, 6.95, 1.55, 5.85, 5.3, "pose arch");
  ink(s, "2 + 3  ·  Progressive Transformer", {
    x: 7.18, y: 1.7, w: 5.4, h: 0.38,
    fontFace: "Cambria", fontSize: 20, bold: true, color: "C4512C",
  });
  const poseRows = [
    ["Width", "d = 256,  8 heads,  FFN 512"],
    ["Encoder", "3 blocks. NPU name: pose_encode, 48 tokens."],
    ["Decoder", "3 blocks. NPU name: pose_one_step."],
    ["Counter", "Frame index embedding, Saunders et al."],
    ["Pose head", "Linear 274 → 256 in,  256 → 274 out"],
    ["274", "137 joints × (x, y)"],
    ["Convolutions", "0"],
    ["Train", "31,047 clips, 80 epochs, masked MSE"],
  ];
  poseRows.forEach((r, i) => {
    const y = 2.18 + i * 0.55;
    ink(s, r[0], { x: 7.18, y, w: 1.45, h: 0.46, fontSize: 14, bold: true, color: "1B4D5C" });
    ink(s, r[1], { x: 8.65, y, w: 3.9, h: 0.46, fontSize: 14 });
  });
  s.addNotes("Say the layer counts out loud. Gloss: 4 and 4, zero convolutions. Progressive: 3 and 3, zero convolutions, output is 137 by 2. The host loops frames. The NPU runs one step.");
}

// ---------------------------------------------------------------------------
// 6. UNet
// ---------------------------------------------------------------------------
{
  const s = pres.addSlide({ masterName: "Content", sectionTitle: "Approach" });
  dots(s, 12.15, 0.48, "C4512C");
  s.addText("Pose → RGB is a 12-layer U-Net", { placeholder: "title" });
  ink(s, "pix2pix-style generator. This is the only convolutional model, and the heavy NPU model. Input 6×256×256 (pose image + reference person). Output 3×256×256.", {
    x: 0.55, y: 1.02, w: 12.2, h: 0.55,
    fontSize: 15, color: C.text2,
  });

  const downs = ["128", "64", "32", "16", "8", "4"];
  downs.forEach((label, i) => {
    const x = 0.7 + i * 1.15;
    const h = 1.7 - i * 0.18;
    const y = 2.55 - h / 2;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, {
      x, y, w: 0.95, h,
      fill: { color: "1B4D5C" },
      rectRadius: 0.06,
      objectName: "down " + label,
    });
    s.addText(label, {
      x, y: y + h / 2 - 0.16, w: 0.95, h: 0.32,
      fontFace: "Calibri", fontSize: 12, bold: true, color: "FFFFFF",
      align: "center", margin: 0, isTextBox: true,
    });
  });
  ink(s, "6× Conv2d  4×4, stride 2   ·   number is the spatial size after that layer", {
    x: 0.7, y: 3.55, w: 7.2, h: 0.32, fontSize: 13, color: C.text2,
  });

  const ups = ["8", "16", "32", "64", "128", "256"];
  ups.forEach((label, i) => {
    const x = 0.7 + i * 1.15;
    const h = 0.7 + i * 0.18;
    const y = 5.15 - h / 2;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, {
      x, y, w: 0.95, h,
      fill: { color: "C4512C" },
      rectRadius: 0.06,
      objectName: "up " + label,
    });
    s.addText(label, {
      x, y: y + h / 2 - 0.16, w: 0.95, h: 0.32,
      fontFace: "Calibri", fontSize: 12, bold: true, color: "FFFFFF",
      align: "center", margin: 0, isTextBox: true,
    });
  });
  ink(s, "6× ConvTranspose2d  4×4, stride 2   ·   5 skip concatenations   ·   ReLU, then Tanh", {
    x: 0.7, y: 6.15, w: 7.4, h: 0.32, fontSize: 13, color: C.text2,
  });

  card(s, 8.15, 1.75, 4.6, 5.05, "unet facts");
  const facts = [
    ["Generator", "12 conv layers"],
    ["Down", "6 Conv2d, channels 64 → 512"],
    ["Up", "6 ConvTranspose2d back to 3"],
    ["Norm", "InstanceNorm, not BatchNorm"],
    ["Attention", "None in this network"],
    ["Discriminator", "PatchGAN, 5 Conv2d, training only"],
    ["Compile", "35.5 GOPS, all supported"],
    ["NPU shape", "1×256×256×6 in, RGB out"],
  ];
  facts.forEach((f, i) => {
    const y = 1.95 + i * 0.58;
    ink(s, f[0], { x: 8.35, y, w: 1.7, h: 0.42, fontSize: 14, bold: true, color: "1B4D5C" });
    ink(s, f[1], { x: 10.05, y, w: 2.5, h: 0.42, fontSize: 14 });
  });
  s.addNotes("Walk the U down then up. Six convolutions down, six transposed convolutions up, five skips. Twelve convolutional layers in the generator. The discriminator is five convolutions and stays off the NPU. 35.5 billion operations, fully supported by the compiler.");
}

// ---------------------------------------------------------------------------
// 7. Quality results
// ---------------------------------------------------------------------------
pres.addSection({ title: "Results" });
{
  const s = pres.addSlide({ masterName: "Content", sectionTitle: "Results" });
  dots(s, 12.15, 0.48, "C4512C");
  s.addText("Results on the metrics that match the task", { placeholder: "title" });
  ink(s, "Keypoint quality is error against How2Sign joints. RGB quality is pixel error on the generated frame. Both are measured, and they measure different things.", {
    x: 0.55, y: 1.0, w: 12.2, h: 0.4,
    fontSize: 15, color: C.text2,
  });

  s.addTable(
    [
      [th("What we measure"), th("LipSign"), th("How to read it")],
      [td("Best val pose MSE", { align: "left" }), td("0.00698"), td("RMSE 0.084 shoulder widths", { align: "left" })],
      [td("Val PCK @ 0.1 / 0.2", { align: "left" }), td("87.0%  /  94.1%"), td("Joints inside 0.1 / 0.2 shoulder widths, 500 clips", { align: "left" })],
      [td("Val PCK @ 0.05", { align: "left" }), td("75.6%"), td("Tighter joint test, same clips", { align: "left" })],
      [td("Gloss exact match", { align: "left" }), td("283 / 283"), td("Template validation. Open text is routed, not this score.", { align: "left" })],
      [td("Same keypoints", { align: "left" }), td("30 / 30"), td("Animated signer uses the predicted pose", { align: "left" })],
      [td("RGB, same signer", { align: "left" }), td("25.1 dB"), td("L1 0.069 · 80% of pixels within 0.1", { align: "left" })],
      [td("RGB, other signers", { align: "left" }), td("15.5 dB"), td("L1 0.227 · the network keeps the training person", { align: "left" })],
    ],
    {
      x: 0.55, y: 1.52, w: 12.25, h: 4.55,
      colW: [3.15, 2.5, 6.6],
      border: border(),
      fontFace: "Calibri",
      fontSize: 13,
      color: "1C1410",
      valign: "middle",
    }
  );
  ink(s, "Retrieval has no pose error to compare: it copies a real clip. The grammar baseline stops at 320 sentences. Phoenix BLEU from Saunders et al. is a different dataset, so it is not placed in this table.", {
    x: 0.55, y: 6.2, w: 12.25, h: 0.75,
    fontSize: 14, color: C.text2,
  });
  s.addNotes("Lead with PCK and MSE for keypoints, L1 and PSNR for RGB. Say the other-signer drop out loud: 25 dB falls to 15 dB. That is the honest RGB result. Do not compare against a BLEU number from a German Sign Language paper.");
}

// ---------------------------------------------------------------------------
// 8. NPU table
// ---------------------------------------------------------------------------
{
  const s = pres.addSlide({ masterName: "Content", sectionTitle: "Results" });
  dots(s, 12.15, 0.48, "C4512C");
  s.addText("CPU, GPU, and NPU for the four models", { placeholder: "title" });
  ink(s, "Mean latency, milliseconds. GPU is the RTX 5080, 50 timed runs with the model on the GPU. CPU is PyTorch. NPU is Mobilint maccel.", {
    x: 0.55, y: 1.0, w: 12.2, h: 0.4,
    fontSize: 15, color: C.text2,
  });

  const npuStats = [
    ["2.12 ms", "Pose → RGB", "GPU · 471 fps"],
    ["4.33 ms", "Gloss step", "GPU · 231 fps"],
    ["1.71 ms", "Pose encode", "GPU · 583 fps"],
    ["2.24 ms", "Pose step", "GPU · 446 fps"],
  ];
  npuStats.forEach((n, i) => {
    const x = 0.55 + i * 3.2;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, {
      x, y: 1.52, w: 3.02, h: 1.35,
      fill: { color: "1B4D5C" },
      rectRadius: 0.08,
      objectName: "npu " + n[1],
    });
    s.addText(n[0], {
      x, y: 1.6, w: 3.02, h: 0.55,
      fontFace: "Cambria", fontSize: 26, bold: true, color: "FFFFFF",
      align: "center", margin: 0, isTextBox: true,
    });
    s.addText(n[1] + "   ·   " + n[2], {
      x: x + 0.1, y: 2.2, w: 2.82, h: 0.45,
      fontFace: "Calibri", fontSize: 13, color: "F3F6F7",
      align: "center", margin: 0, isTextBox: true,
    });
  });

  s.addTable(
    [
      [th("Model"), th("CPU"), th("GPU"), th("NPU"), th("GPU vs CPU"), th("NPU vs CPU")],
      [td("Pose → RGB U-Net"), td("44.7 ms"), td("2.12 ms", { bold: true }), td("7.38 ms"), td("21×"), td("6.1×")],
      [td("Gloss one step"), td("6.80 ms"), td("4.33 ms", { bold: true }), td("0.842 ms"), td("1.6×"), td("8.1×")],
      [td("Pose encode"), td("3.36 ms"), td("1.71 ms", { bold: true }), td("0.539 ms"), td("2.0×"), td("6.2×")],
      [td("Pose one step"), td("3.50 ms"), td("2.24 ms", { bold: true }), td("0.658 ms"), td("1.6×"), td("5.3×")],
    ],
    {
      x: 0.55, y: 3.1, w: 12.25, h: 2.85,
      colW: [2.7, 1.7, 1.7, 1.9, 2.05, 2.2],
      border: border(),
      fontFace: "Calibri",
      fontSize: 14,
      color: "1C1410",
      valign: "middle",
    }
  );
  ink(s, "The greater GPU score is on pose → RGB: 2.12 ms, 471 frames per second, 21× the CPU and faster than the NPU. On the three small transformer steps the NPU is still faster.", {
    x: 0.55, y: 6.15, w: 12.25, h: 0.75,
    fontSize: 15, color: C.text2,
  });
  s.addNotes("GPU times just measured on the RTX 5080, model kept on the GPU, 10 warmup and 50 runs: pose to RGB 2.12 ms, gloss 4.33 ms, pose encode 1.71 ms, pose step 2.24 ms. The U-Net GPU score is the greater one: 21 times the CPU and faster than the 7.38 ms NPU. The NPU still wins the three small steps.");
}

// ---------------------------------------------------------------------------
// 9. Answers, as results
// ---------------------------------------------------------------------------
{
  const s = pres.addSlide({ masterName: "Content", sectionTitle: "Results" });
  dots(s, 12.15, 0.48, "C4512C");
  s.addText("What the tensor and the scores mean", { placeholder: "title" });

  const answers = [
    ["(T, 137, 2)", "T frames. 137 joints: 25 body, 70 face, 21 right hand, 21 left hand. The last dimension is (x, y) in shoulder widths. OpenPose confidence is not kept."],
    ["Keypoint quality", "Masked MSE against How2Sign, teacher-forced. Best validation MSE is 0.00698. On 500 val clips, 87% of joints fall inside 0.1 shoulder width (PCK@0.1), and 94% inside 0.2."],
    ["RGB quality", "L1 and PSNR on the full 256×256 frame. Same signer: 25.1 dB, L1 0.069. Other signers: 15.5 dB, L1 0.227. The checkpoint was chosen at L1 0.021."],
    ["Timing and unknown words", "Packed clips share a frame clock, so the score is MSE and PCK. Dynamic time warping (DTW) aligns signs at different speeds. An out-of-vocabulary word (OOV) is fingerspelled into the same pose."],
  ];
  answers.forEach((a, i) => {
    const col = i % 2;
    const row = Math.floor(i / 2);
    const x = 0.55 + col * 6.4;
    const y = 1.15 + row * 2.85;
    card(s, x, y, 6.15, 2.68, "answer " + (i + 1));
    ink(s, a[0], {
      x: x + 0.25, y: y + 0.18, w: 5.7, h: 0.42,
      fontFace: "Cambria", fontSize: 20, bold: true, color: "C4512C",
    });
    ink(s, a[1], {
      x: x + 0.25, y: y + 0.72, w: 5.7, h: 1.75,
      fontSize: 15, color: C.text1,
    });
  });
  s.addNotes("If asked directly: the 2 is x and y. DTW is Dynamic Time Warping, and we report MSE and PCK because the sequences are frame-aligned. OOV is out of vocabulary, and those words are fingerspelled. Keypoint quality is MSE, RMSE, and PCK. RGB quality is L1 and PSNR.");
}

// ---------------------------------------------------------------------------
// 10. Thank you
// ---------------------------------------------------------------------------
pres.addSection({ title: "Close" });
{
  const s = pres.addSlide({ masterName: "Dark", sectionTitle: "Close" });
  dots(s, 0.6, 0.55, "C4843A");
  s.addText("Thank you", { placeholder: "title" });
  ink(s, "English text  →  continuous ASL motion  →  watchable signer video", {
    x: 0.6, y: 3.4, w: 12.0, h: 0.5,
    fontSize: 22, color: "F3F6F7",
  });
  ink(s, "One pose, (T, 137, 2). Four models. Questions.", {
    x: 0.6, y: 4.15, w: 12.0, h: 0.45,
    fontSize: 18, color: "C4843A",
  });
  s.addNotes("Stop. Take questions on the 2, on PCK versus MSE, on the RGB drop across signers, and on why the NPU claim is versus CPU.");
}

const out = "C:/Users/ADS-Research-001/Desktop/LipSign/LipSign_Final_Presentation_GPU.pptx";
pres.writeFile({ fileName: out }).then(async () => {
  await applyTheme(out, THEME);
  console.log(out);
}).catch((err) => {
  console.error(err);
  process.exit(1);
});
