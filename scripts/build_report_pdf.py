"""Build LipSign_Final_Report.pdf from the Markdown report (reportlab)."""
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.lib.colors import HexColor
from reportlab.lib.enums import TA_CENTER
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable, PageBreak
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "LipSign_Final_Report.pdf"

TEAL = HexColor("#0f766e")
TEAL_D = HexColor("#134e4a")
LIGHT = HexColor("#f1f5f9")
GREY = HexColor("#64748b")

styles = getSampleStyleSheet()
s_title = ParagraphStyle("t", parent=styles["Title"], fontSize=26, leading=30, textColor=TEAL_D, spaceAfter=6)
s_sub = ParagraphStyle("sub", parent=styles["Normal"], fontSize=11, leading=15, alignment=TA_CENTER, textColor=GREY, spaceAfter=4)
s_h2 = ParagraphStyle("h2", parent=styles["Heading2"], fontSize=16, leading=20, textColor=TEAL, spaceBefore=14, spaceAfter=6, borderPadding=(0,0,4,0))
s_h3 = ParagraphStyle("h3", parent=styles["Heading3"], fontSize=13, leading=16, textColor=TEAL_D, spaceBefore=10, spaceAfter=4)
s_body = ParagraphStyle("b", parent=styles["Normal"], fontSize=10.5, leading=15, spaceAfter=4)
s_bullet = ParagraphStyle("bul", parent=s_body, leftIndent=14, bulletIndent=4, spaceAfter=3)
s_code = ParagraphStyle("code", parent=styles["Code"], fontSize=8.5, leading=11, leftIndent=6, textColor=HexColor("#0f172a"), backColor=LIGHT, borderPadding=(6,6,6,6), spaceAfter=6)
s_cell = ParagraphStyle("cell", parent=styles["Normal"], fontSize=8.5, leading=11)
s_cellh = ParagraphStyle("cellh", parent=s_cell, textColor=HexColor("#ffffff"), fontName="Helvetica-Bold")

def P(text, style=s_body):
    text = text.replace("&", "&amp;")
    text = re.sub(r"`([^`]+)`", r"<font face='Courier' size='8.5'>\1</font>", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"\*([^*]+)\*", r"<i>\1</i>", text)
    return Paragraph(text, style)

def tbl(rows):
    data = [[Paragraph(f"<b>{c}</b>", s_cellh) if i==0 else Paragraph(c, s_cell) for c in r] for i, r in enumerate(rows)]
    t = Table(data, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), TEAL),
        ("TEXTCOLOR", (0,0), (-1,0), HexColor("#ffffff")),
        ("GRID", (0,0), (-1,-1), 0.4, HexColor("#cbd5e1")),
        ("VALIGN", (0,0), (-1,-1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0,1), (-1,-1), [HexColor("#ffffff"), HexColor("#f8fafc")]),
        ("LEFTPADDING", (0,0), (-1,-1), 5), ("RIGHTPADDING", (0,0), (-1,-1), 5),
        ("TOPPADDING", (0,0), (-1,-1), 3), ("BOTTOMPADDING", (0,0), (-1,-1), 3),
    ]))
    return t

story = []
story.append(Spacer(1, 18*mm))
story.append(P("LipSign", s_title))
story.append(P("English → American Sign Language (ASL)", ParagraphStyle("x", parent=s_sub, fontSize=14, textColor=TEAL_D)))
story.append(P("Text → Gloss → Keypoints (T,137,2) → Animated Signer → Photoreal Signer", s_sub))
story.append(P("Final Project Report — Course Submission", ParagraphStyle("x2", parent=s_sub, fontName="Helvetica-Bold", textColor=TEAL)))
story.append(Spacer(1, 4*mm))
story.append(HRFlowable(width="100%", color=TEAL, thickness=1.2))
story.append(Spacer(1, 4*mm))
story.append(P("Pose format (T,137,2) · Gloss Transformer · Progressive Transformer · Pose→RGB UNet · Mobilint NPU (ONNX → MXQ → maccel) · Demo: Gradio flow", s_sub))
story.append(Spacer(1, 6*mm))
story.append(P("<b>Honest scope:</b> Generated motions are research demos from How2Sign-trained models. They are <b>not Deaf-certified ASL</b>. Dictionary checks use Lifeprint / HandSpeak / Signing Savvy descriptions as reference only.", s_body))
story.append(Spacer(1, 4*mm))
story.append(tbl([
    ["Item","Detail"],
    ["Project","LipSign — English → sign (gloss / pose / fingerspelling / avatar / photoreal)"],
    ["Dataset","How2Sign (Duarte et al., CVPR 2021)"],
    ["Pose","(T, 137, 2) — 137 OpenPose points × (x, y)"],
    ["Models","Gloss Transformer · Progressive · Pose→RGB UNet"],
    ["NPU","Mobilint Aries / ARIES-RB via ONNX → MXQ (QUBEE) → maccel"],
    ["Hardware","RTX 5080 Laptop GPU; Mobilint NPU on lab host"],
]))
story.append(P("Executive Summary", s_h2))
story.append(P("LipSign converts English into a signed video through a <b>locked-keypoint pipeline</b>: <b>English → Gloss → (T,137,2) → [keypoints | animated | photoreal]</b>. One pose tensor drives all three — skeleton, animated, photoreal share <b>exact same motion</b>.", s_body))
story.append(P("<b>ASL verification (30):</b> Animated <b>30/30</b> · Photoreal <b>12/12</b> · Heuristic <b>25 pass / 7 fail / 40 no-heuristic</b>. <b>NPU (pose_to_rgb):</b> Torch CPU <b>44.69 ms</b> · ORT <b>75.44 ms</b> · GPU <b>3.96 ms</b> · <b>NPU 7.38 ms</b> (≈6.1× CPU).", s_body))
story.append(P("1. Domain & Problem", s_h2))
story.append(P("ASL is spatial-temporal (handshape, location, movement, face). Problem: English → readable, motion-correct signed video with gloss match, plausible (T,137,2), same keypoints in all videos, NPU-accelerated without breaking correctness. Goals G1–G6: readable → realistic → photoreal, one pose, NPU-ready, honest eval.", s_body))
story.append(P("2. Baseline, Related Work & Novelty", s_h2))
story.append(tbl([
    ["Baseline","What","Verdict"],
    ["Grammar/lexical","School grammar → gloss","Templates only"],
    ["TF-IDF retrieval","Copies real clip","Rejected — ignored keypoints"],
    ["Skeleton-on-plate","Static face paste","Rejected — ghosting"],
    ["Progressive Transformers","Text → pose + counter","Adopted (main)"],
    ["Pose→RGB UNet","Pose → RGB","Adopted (blur disclosed)"],
]))
story.append(P("Related: How2Sign (CVPR 2021); Progressive Transformers (Saunders et al., ECCV 2020); Lab2/Lab3 Mobilint flow. Novelty: locked-keypoint triple output, one-step NPU decomposition, per-MXQ shape probing.", s_body))
story.append(P("3. Dataset", s_h2))
story.append(tbl([["Split","Paper","Packed"],["Train","31,128","31,047"],["Val","1,741","1,739"],["Test","2,322","2,343"]]))
story.append(P("Download: download_how2sign.py + download_train_hf.py (HF aipieces/How2Sign); pack: pack_keypoints.py. Gloss templates 320 pairs (256/64). Lexical vocab routes known words to signs; names → fingerspelling. No WLASL etc. Full How2Sign not uploaded (links only).", s_body))
story.append(P("4. Metrics — (T,137,2), DTW, OOV, RGB, NPU", s_h2))
story.append(P("<b>(T,137,2):</b> T=frames, 137=joints, <b>2=(x,y)</b> (confidence dropped). 137 = 25 body + 70 face + 21 right + 21 left. Normalized: (pose−mid-shoulder)/shoulder-width → units = shoulder widths.", s_body))
story.append(tbl([["Metric","Definition"],["MSE","Mean squared error (normalized x,y)"],["RMSE","√MSE ≈ 0.084 (val MSE 0.00698)"],["PCK","% joints within α×width of GT"],["DTW","Dynamic Time Warping — tempo-invariant alignment"]]))
story.append(P("<b>RGB:</b> L1, PSNR (−10·log10 MSE, 8-bit, full frame). <b>Gloss:</b> exact-match (~40/64), token acc, OOV rate. <b>OOV = Out-Of-Vocabulary → fingerspelled</b>, never hallucinated gloss.", s_body))
story.append(P("<b>NPU metrics:</b> mean_ms (avg), p50 (median), p95 (worst-ish), fps=1000/mean, max_abs_err_vs_ort (correctness), speedup=host/npu. Backends: torch_cpu (PyTorch CPU), torch_gpu (GPU), onnxruntime_cpu (ONNX CPU), npu_maccel (MXQ+maccel). Torch CPU vs ONNX CPU = both host baselines.", s_body))
story.append(P("5. System Architecture", s_h2))
story.append(P("English → Gloss (opt) → Progressive Transformer → (T,137,2) → skeleton → animated (locked) → photoreal (Pose→RGB/locked). Models: Gloss (learned, 320 tmpl), Fingerspell (procedural), Progressive (How2Sign), Avatar (renderer), Pose→RGB UNet. From-scratch Transformers in layers.py (no nn.Transformer*); finite −1e4 causal mask; GELU→ReLU for QUBEE; one-step NPU wrappers avoid Equal/Erf.", s_body))
story.append(P("6. Training & Implementation", s_h2))
story.append(tbl([["Model","Setting → Result"],["Gloss","256/8/4/512, AdamW 3e-4, 40ep → ~40/64 exact"],["Pose","RTX 5080, 31,047 clips, 80ep, bs4, lr1e-4 → val MSE 0.00698, RMSE 0.084"]]))
story.append(P("7. Results — Keypoints & ASL (30 sentences)", s_h2))
story.append(P("Animated same keypoints <b>30/30</b>; Photoreal <b>12/12</b> (first 12); heuristic <b>25/7/40</b>. Script: verify_asl_keypoints_30.py → outputs/asl_verify_30/. 15 templates + 15 lexical. Gloss routing correct (LIBRARY WHERE, I NEED WATER, YOU REPEAT PLEASE, SAM(FS)). Failures: LIBRARY circle, some I chest-point, SCHOOL clap — plausible but not certified ASL. Photoreal fallback = animated (same keypoints, not GAN) — re-run directly for GAN blur.", s_body))
story.append(PageBreak())
story.append(P("8. Results — NPU Acceleration", s_h2))
story.append(P("Lab2 flow: Train → ONNX → npu_package → C:\\NPU_Projects → Docker QUBEE → .mxq → Windows maccel. Docker mobilint/qbcompiler:0.12, Qubee 0.12 aries2, maccel 0.30.1, inference_scheme=single.", s_body))
story.append(P("Compile (Docker, one by one):", s_body))
story.append(Paragraph("pip install /NPU_Projects/qubee-0.12.0.0+aries2-py3-none-any.whl<br/>python /NPU_Projects/compile_mxq.py --model pose_to_rgb<br/>python /NPU_Projects/compile_mxq.py --model gloss_one_step<br/>python /NPU_Projects/compile_mxq.py --model pose_encode<br/>python /NPU_Projects/compile_mxq.py --model pose_one_step", s_code))
story.append(P("Evaluate (Windows): python C:\\NPU_Projects\\evaluate_npu.py --model pose_to_rgb / gloss_one_step / all. One script works for all because it probes each MXQ's own shapes — one driver, not one layout.", s_body))
story.append(tbl([
    ["pose_to_rgb backend","mean_ms","p50","p95","fps","err"],
    ["torch_cpu","44.686","43.774","54.207","22.4","8.6e-06"],
    ["torch_gpu","3.957","4.002","5.266","252.7","0.005"],
    ["onnxruntime_cpu","75.439","72.518","124.590","13.3","0.0"],
    ["npu_maccel","7.383","7.282","7.907","135.4","—"],
]))
story.append(P("<b>NPU ≈6.1× Torch CPU, ≈10.2× ORT CPU.</b> GPU faster — claim is NPU vs CPU.", s_body))
story.append(tbl([
    ["Model","Torch ms","ORT ms","NPU","Speedup ORT"],
    ["pose_to_rgb","33.92","42.16","—","0.8×"],
    ["gloss_one_step","6.80","3.62","—","1.88×"],
    ["pose_encode","3.36","2.90","—","1.16×"],
    ["pose_one_step","3.50","1.56","—","2.24×"],
]))
story.append(P("9. Demo & UI", s_h2))
story.append(P("Flow UI (pipeline_flow_app.py :7861): left steps, right 3 videos only, Run Next, loaders fixed. Inference UI (inference_app.py): gloss/frames/OOV/device. Sample: python generate_pipeline.py \"The meeting is easy.\"", s_body))
story.append(P("10. Limitations", s_h2))
story.append(P("Not certified ASL; photoreal blur/fallback; synthetic calibration (replace with real frames); transformer NPU ops may still reject LayerNorm/Softmax (host embedding fallback); NHWC vs NCHW error empty; DTW/PCK not yet reported; GPU faster than NPU (claim vs CPU only).", s_body))
story.append(P("11. Conclusion & Future Work", s_h2))
story.append(P("Complete locked-keypoint system proved: 30/30 + 12/12 same-keypoints, NPU 7.38 ms (≈6–10× CPU), OOV fingerspelling. Next: direct Pose→RGB L1/PSNR → real calibration → DTW/PCK → full 4-model NPU table → Deaf review.", s_body))
story.append(P("12. Reproducibility — Exact Commands", s_h2))
story.append(Paragraph("python scripts/download_how2sign.py --what val<br/>python scripts/pack_keypoints.py --split val<br/>python train_gloss.py --epochs 40<br/>python train_pose.py --epochs 80 --batch-size 4 --max-frames 120 --lr 1e-4<br/>python scripts/verify_asl_keypoints_30.py<br/>python -m pip install onnx onnxscript<br/>python scripts/npu_export_onnx.py --model all<br/>python scripts/npu_eval_report.py --runs 50 --warmup 10", s_code))
story.append(P("13. References", s_h2))
story.append(P("Duarte et al., How2Sign, CVPR 2021 (https://how2sign.github.io/). Saunders et al., Progressive Transformers, ECCV 2020. Lifeprint / HandSpeak / Signing Savvy (reference only). Mobilint Qubee 0.12 / maccel 0.30.1 (Lab2/Lab3).", s_body))
story.append(P("Appendices — Reviewer one-liners", s_h2))
story.append(tbl([
    ["Q","A"],
    ["(T,137,2)'s 2?","(x, y) — 137 = 25+70+21+21"],
    ["DTW?","Tempo-invariant alignment"],
    ["OOV?","Out-Of-Vocabulary → fingerspelling"],
    ["Torch CPU vs ONNX CPU?","PyTorch CPU vs ONNX CPU"],
    ["Why one eval script?","Probes each MXQ's shapes"],
    ["Certified ASL?","No — research demo"],
]))
story.append(P("Files: LipSign_Final_Report.md/.html/.pdf · submission/Group.pptx (rename Group N.pptx) · ARCHITECTURE.md · npu_package/ · outputs/asl_verify_30/ · npu/reports/. Attribution: How2Sign, Saunders et al., Lab2/Lab3 toolchain, dictionaries as reference only.", s_body))
story.append(P("— End of report —", ParagraphStyle("end", parent=s_sub, spaceBefore=12)))

def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(GREY)
    canvas.drawCentredString(A4[0]/2, 12*mm, "LipSign — Final Project Report · English → ASL (T,137,2) · Mobilint NPU")
    canvas.drawRightString(A4[0]-16*mm, 12*mm, f"Page {doc.page}")
    canvas.restoreState()

doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=16*mm, rightMargin=16*mm, topMargin=14*mm, bottomMargin=16*mm,
                        title="LipSign — Final Project Report", author="LipSign")
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print("Wrote", OUT)
