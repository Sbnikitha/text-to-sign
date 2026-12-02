"""Build IEEE-style Word report (.docx) mirroring Group_2.tex."""
from docx import Document
from docx.shared import Pt, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUB = ROOT / "submission"
FIG = SUB / "figures"
OUT = SUB / "Group 2.docx"

doc = Document()
for s in doc.sections:
    s.top_margin = Inches(0.7); s.bottom_margin = Inches(0.7)
    s.left_margin = Inches(0.7); s.right_margin = Inches(0.7)
style = doc.styles["Normal"]
style.font.name = "Times New Roman"; style.font.size = Pt(10)

t = doc.add_paragraph(); t.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = t.add_run("LipSign: Locked-Keypoint English-to-ASL Production\nwith Mobilint NPU Acceleration")
r.bold = True; r.font.size = Pt(16)

a = doc.add_paragraph(); a.alignment = WD_ALIGN_PARAGRAPH.CENTER
a.add_run("Student Name One, Student Name Two, Student Name Three\nGroup 2, San Jose State University\n[Replace with your names + IDs before submission]").font.size = Pt(10)

doc.add_heading("Abstract", level=1)
doc.add_paragraph("We present LipSign, a locked-keypoint system that converts English into American Sign Language (ASL) videos via gloss, continuous pose, and three synchronized outputs: skeleton keypoints, animated signer, and photoreal signer. A gloss transformer, a counter-guided Progressive Transformer trained on How2Sign, procedural fingerspelling for out-of-vocabulary (OOV) words, and a Pose-to-RGB UNet are combined so that a single pose tensor (T,137,2) drives all videos with no drift. On 30 test sentences, the animated signer shares the exact keypoints in 30/30 cases and photoreal shares them in 12/12 generated cases; heuristic motion agreement with Lifeprint descriptions is 25 pass, 7 fail, 40 no-heuristic. Pose generation achieves validation MSE 0.00698 (RMSE 0.084 shoulder widths). All neural models are exported to fixed-shape ONNX, compiled with Qubee on Docker to Mobilint MXQ, and evaluated with maccel. For pose-to-RGB, NPU latency is 7.38 ms versus 44.69 ms on Torch CPU and 75.44 ms on ONNX Runtime CPU (~6.1x and ~10.2x speedups). LipSign is a research demo, not certified ASL.")

doc.add_picture(str(FIG / "fig_pipeline.png"), width=Inches(6.2))
doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
doc.add_paragraph("Fig. 1: LipSign pipeline. One (T,137,2) pose drives skeleton, animated, and photoreal videos.", style="Caption" if "Caption" in doc.styles else "Normal")

doc.add_heading("I. Introduction", level=1)
doc.add_paragraph("American Sign Language (ASL) is spatial and temporal: handshape, location, movement, and non-manual cues jointly encode meaning. Text-to-sign systems therefore differ fundamentally from speech synthesis — a wrong hand location or missing movement changes the sign. Accessibility, education, and assistive technology motivate automatic English-to-ASL production that is both readable and realistic. The purpose of this work is to build an end-to-end pipeline satisfying three requirements: readability first (skeleton always produced), realism on the same motion (animated/photoreal follow identical keypoints), and NPU acceleration (Mobilint Aries) without breaking correctness. We contribute (i) locked-keypoint triple output, (ii) one-step NPU decomposition for autoregressive transformers, and (iii) a Lab2-matched per-model ONNX/MXQ/maccel protocol.")

doc.add_heading("II. Domain and Problem", level=1)
doc.add_paragraph("The domain is sign language production (input English text, output continuous sign motion video), distinct from recognition and motion-capture avatars. Challenges: (1) representation at joint resolution (body, face, both hands); (2) temporal coherence over tens of frames; (3) OOV names/rare words must be fingerspelled, not hallucinated; (4) rendering consistency across skeleton/animated/photoreal; (5) edge NPU efficiency. We target school/everyday English where a controlled grammar plus large lexical vocabulary covers most utterances.")

doc.add_heading("III. Baselines, Dataset, and Metrics", level=1)
doc.add_paragraph("Baselines: template/grammar rules (narrow coverage); TF-IDF retrieval copying real How2Sign clips (ignores predicted keypoints, breaks locked guarantee); skeleton-on-plate/face-paste photoreal (ghosting, rejected); Pose-to-RGB GAN/UNet (blurry, needs correct pose). Progressive Transformers [Saunders et al.] are adopted as the main pose model. Dataset: How2Sign — 31,128/1,741/2,322 (paper) and 31,047/1,739/2,343 (packed). Gloss from 320 template pairs; lexical vocab for everyday words; OOV fingerspelled. Metrics: pose (T,137,2) where 2=(x,y), 137=25 body+70 face+21+21 hands, normalized in shoulder widths; MSE/RMSE, PCK, DTW (tempo-invariant); RGB L1/PSNR; gloss exact-match/OOV; NPU mean/p50/p95 latency, FPS, max error vs ORT, speedup. OOV = Out-Of-Vocabulary. DTW = Dynamic Time Warping. Torch CPU = PyTorch on CPU; ONNX CPU = ONNX file on CPU (ORT) — both host baselines, neither is the NPU.")

doc.add_heading("IV. Method", level=1)
doc.add_paragraph("English is routed to gloss (rules for school templates, lexical vocab otherwise; neural gloss not used alone for unknowns to avoid hallucination), then encoded by the Progressive Transformer (from-scratch Transformers, 3+3 layers, d_model 256, 8 heads; teacher-forcing train, autoregressive infer; finite -1e4 causal mask for NPU). OOV words are fingerspelled and spliced. Avatar renders skeleton; animated signer is keypoint-locked; photoreal uses Pose-to-RGB UNet (1x6x256x256) with locked warp. Order: readable → animated → photoreal from identical pose. NPU: one fixed-shape ONNX per model (pose_to_rgb, gloss_one_step, pose_encode, pose_one_step); host loops, NPU runs each step; wrappers avoid Equal/Erf and use fixed int64 positions; Qubee compile in Docker, maccel eval on Windows with per-MXQ shape probing.")

doc.add_heading("V. Results", level=1)
doc.add_paragraph("Pose/gloss: 31,047 clips, 80 epochs → val MSE 0.00698, RMSE 0.084 (train 0.00515); gloss ~40/64 exact-match. ASL verification (30 sentences): animated same keypoints 30/30, photoreal 12/12 (first 12; fallback = animated, same pose, not GAN blur); heuristic 25 pass / 7 fail / 40 no-heuristic. Gloss routing correct (LIBRARY WHERE, I NEED WATER, YOU REPEAT PLEASE, SAM(FS)); motion plausible but not certified ASL. NPU (pose_to_rgb, warmup 10/runs 50): Torch CPU 44.69 ms, ORT CPU 75.44 ms, Torch GPU 3.96 ms, NPU 7.38 ms → ~6.1x vs Torch CPU, ~10.2x vs ORT CPU. GPU remains fastest; valid claim is NPU vs CPU. Full NPU tables and per-model commands are in the LaTeX/PDF version and npu/reports/.")
doc.add_picture(str(FIG / "fig_asl_verify.png"), width=Inches(5.0))
doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
doc.add_paragraph("Fig. 2: Left — same-keypoints identity. Right — ASL heuristic (25/7/40).", style="Caption" if "Caption" in doc.styles else "Normal")
doc.add_picture(str(FIG / "fig_npu_latency.png"), width=Inches(5.0))
doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
doc.add_paragraph("Fig. 3: pose_to_rgb mean latency. NPU 7.4 ms beats both CPU paths.", style="Caption" if "Caption" in doc.styles else "Normal")

# Tables
def add_table(headers, rows):
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Light Grid Accent 1"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(headers):
        t.rows[0].cells[i].text = h
        for p in t.rows[0].cells[i].paragraphs:
            for r in p.runs: r.bold = True
    for r in rows:
        cells = t.add_row().cells
        for i, v in enumerate(r):
            cells[i].text = v
    doc.add_paragraph()
    return t

add_table(["Split","Paper","Packed"], [["Train","31,128","31,047"],["Val","1,741","1,739"],["Test","2,322","2,343"]])
add_table(["Backend","Mean ms","p50","p95","FPS"], [["Torch CPU","44.69","43.77","54.21","22.4"],["ORT CPU","75.44","72.52","124.59","13.3"],["Torch GPU","3.96","4.00","5.27","252.7"],["NPU (maccel)","7.38","7.28","7.91","135.4"]])

doc.add_heading("VI. Conclusions", level=1)
doc.add_paragraph("LipSign delivers locked-keypoint English-to-ASL: gloss routing with OOV fingerspelling, How2Sign pose (MSE 0.00698), triple video from one (T,137,2) (30/30, 12/12), and Mobilint NPU at 7.38 ms (~6-10x CPU). Limitations: not certified ASL, photoreal blur/fallback, synthetic calibration, DTW/PCK future work. Next: direct Pose-to-RGB L1/PSNR, real-frame calibration, DTW/PCK, full four-model NPU table, Deaf review.")

doc.add_heading("References", level=1)
doc.add_paragraph("[1] Duarte et al., How2Sign, CVPR 2021.  [2] Saunders et al., Progressive Transformers, ECCV 2020.  [3] Lifeprint / HandSpeak / Signing Savvy (reference descriptions).  [4] Mobilint Qubee 0.12 / maccel 0.30.1 (Lab2/Lab3).")

doc.save(str(OUT))
print("Wrote", OUT)
