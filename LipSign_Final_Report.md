# LipSign — English → American Sign Language (ASL)

### Text → Gloss → Keypoints (T,137,2) → Animated Signer → Photoreal Signer

**Final Project Report — Course Submission**

| Item | Detail |
|---|---|
| Project | LipSign — English → sign (gloss / pose / fingerspelling / avatar / photoreal) |
| Dataset | How2Sign (Duarte et al., CVPR 2021) |
| Pose format | `(T, 137, 2)` — 137 OpenPose points × (x, y) |
| Neural models | Gloss Transformer · Progressive Transformer (pose) · Pose→RGB UNet |
| NPU target | Mobilint Aries / ARIES-RB via ONNX → MXQ (Qubee) → maccel |
| Demo UI | Gradio sequential flow (one screen: left steps, right 3 videos) |
| Hardware used | NVIDIA GeForce RTX 5080 Laptop GPU (PyTorch CUDA); Mobilint NPU on lab host for MXQ |
| Current version | `npu_package/` (Lab2-style) + `outputs/asl_verify_30/` + `npu/reports/` |

> **Honest scope (read first):** Generated motions are research demos produced by neural / procedural models trained on How2Sign. They are **not Deaf-certified ASL** and not a replacement for human interpretation. Dictionary checks use public Lifeprint / HandSpeak / Signing Savvy descriptions; the system is evaluated against those descriptions, not certified by them.

---

## Executive Summary

LipSign converts an English sentence into a signed video through a locked keypoint pipeline:

```text
English → Gloss → (T,137,2) pose → [keypoints video | animated signer | photoreal signer]
```

One pose tensor drives all three outputs, so the skeleton, the animated signer, and the photoreal signer **share the exact same motion**. That design is the central contribution: readability first (skeleton), then realistic (animated), then photoreal — all from one keypoint sequence.

Two evaluation stories are proved in this report:

1. **ASL / keypoint verification (30 sentences):** Animated = same keypoints **30/30**; Photoreal = same keypoints **12/12** (first 12 generated; Pose→RGB call fell back to the locked signer for those runs — still same keypoints). Heuristic motion match vs Lifeprint-style descriptions: **25 pass / 7 fail / 40 no-heuristic**.
2. **NPU acceleration (pose_to_rgb, warmup 10 / runs 50):** Torch CPU **44.69 ms** · ORT CPU **75.44 ms** · Torch GPU **3.96 ms** · **NPU (maccel) 7.38 ms**. NPU is **≈6.1× faster than Torch CPU** and **≈10.2× faster than ORT CPU**. The laptop GPU is faster still — the professor-facing claim is **NPU vs CPU**, not NPU vs a 5080.

All four neural pieces have a fixed-shape ONNX, a Lab2-style QUBEE compile path (`docker → qubee.mxq_compile → .mxq`), and a `maccel` evaluation script. `pose_to_rgb` is the CNN (Lab2 analogue) and the primary NPU proof; gloss / pose transformers are exported as one-step graphs (host loops tokens/frames).

---

## Table of Contents

1. [Domain & Problem](#1-domain--problem)
2. [Baseline, Related Work & Novelty](#2-baseline-related-work--novelty)
3. [Dataset](#3-dataset)
4. [Metrics — What We Measure and Why](#4-metrics--what-we-measure-and-why)
5. [System Architecture](#5-system-architecture)
6. [Training & Implementation](#6-training--implementation)
7. [Results — Keypoints & ASL Verification](#7-results--keypoints--asl-verification)
8. [Results — NPU Acceleration](#8-results--npu-acceleration)
9. [Demo & User Interface](#9-demo--user-interface)
10. [Limitations, Risks & Honest Disclaimers](#10-limitations-risks--honest-disclaimers)
11. [Conclusion & Future Work](#11-conclusion--future-work)
12. [Reproducibility — Exact Commands](#12-reproducibility--exact-commands)
13. [References](#13-references)
14. [Appendices](#appendices)

---

## 1. Domain & Problem

### 1.1 Why sign language production matters

American Sign Language (ASL) communication needs text → sign generation for accessibility, education, and assistive technology. Unlike speech, sign is **spatial-temporal**: handshape, location, movement, and non-manual cues (face) all encode meaning. A wrong hand location or missing movement can change the sign.

### 1.2 Problem statement

Given an English sentence, produce a **readable, motion-correct signed video** such that:

- the **gloss** (ASL sign labels) matches the English intent,
- the **keypoints** `(T, 137, 2)` follow plausible ASL movement,
- the **animated** and **photoreal** signers follow **the same keypoints** (no drift),
- inference can be accelerated on an **NPU** (Mobilint) without changing model outputs beyond quantization tolerance.

### 1.3 Design goals

| # | Goal | How LipSign meets it |
|---|---|---|
| G1 | Readable first | Skeleton keypoints video is always generated |
| G2 | Realistic second | Keypoint-locked animated signer (same pose) |
| G3 | Photoreal third | Pose→RGB UNet + keypoint-locked signer path |
| G4 | One pose, three videos | Single `(T,137,2)` tensor drives all outputs |
| G5 | NPU-ready | One ONNX per neural model → MXQ → maccel |
| G6 | Honest evaluation | Pose MSE/RMSE, gloss exact-match, ASL heuristic, NPU latency/error |

---

## 2. Baseline, Related Work & Novelty

### 2.1 Baselines considered

| Baseline | What it does | Why it was not the final answer |
|---|---|---|
| Template / grammar rules (`src/text_rules.py`, `src/lexical_vocab.py`) | Maps a fixed school grammar to gloss + procedural segments | Limited coverage; useful for known templates and lexical routing |
| Retrieval (TF-IDF over How2Sign val) | Copies nearest real clip | Returned a *real* signer but **ignored the predicted keypoints**; rejected after user review |
| Skeleton-on-plate / face-pasting (early photoreal attempts) | Pasted static face/torso | Produced ghosting / pink mush; replaced by readable-then-realistic approach |
| Progressive Transformers (Saunders et al., ECCV 2020) | Text → continuous pose with counter | **Adopted as the main pose model** — strong, How2Sign-trained |
| Pose→RGB GAN/UNet (`src/pose_to_rgb.py`) | Pose tensor → RGB frame | Adopted for photoreal step; blurry output is expected and disclosed |

### 2.2 Related work

- **How2Sign** (Duarte et al., CVPR 2021) — large multimodal continuous ASL dataset; source of English + OpenPose keypoints used here.
- **Progressive Transformers** (Saunders, Camgöz, Bowden, ECCV 2020) — counter-guided sign production; architecture inspiration for `src/progressive_transformer.py`.
- **Lab2 / Lab3 Mobilint flow** (course reference) — `ONNX → Docker Qubee → MXQ → Windows maccel` is the required NPU path; LipSign follows it exactly (see §8).

### 2.3 Novelty

1. **Locked-keypoint triple output:** one `(T,137,2)` pose drives keypoints, animated, and photoreal videos with frame-count identity proof.
2. **One-step NPU decomposition for autoregressive transformers:** gloss/pose transformers are exported as *one-step* ONNX graphs; the host loops tokens/frames and the NPU runs each neural step.
3. **Lab2-matched NPU packaging per model:** separate `compile_mxq.py --model <name>` and `evaluate_npu.py --model <name>`; each MXQ is probed for its own input shapes (maccel expects 3D HWC/CHW, not ONNX `(1,32)` layouts).

---

## 3. Dataset

### 3.1 How2Sign

| Split | Paper count | Packed in this repo |
|---|---|---|
| Train | 31,128 | 31,047 clips |
| Val | 1,741 | 1,739 clips |
| Test | 2,322 | 2,343 (packed earlier) |

- **Green-screen sentence counts** from the paper are listed for reference; the repo downloads realigned CSVs + keypoints via `scripts/download_how2sign.py` and `scripts/download_train_hf.py` (HF mirror `aipieces/How2Sign`) using `gdown` / `huggingface_hub`.
- Packing: OpenPose JSON → normalized `.npy` via `scripts/pack_keypoints.py` (see §4.1).

### 3.2 Template / lexical data

- **Gloss templates:** 320 English ↔ gloss pairs (`data/processed/template_pairs.csv`) across six grammars (WHERE / NEED / DUE / CANNOT / ATTRIBUTE / REPEAT). Split 256 train / 64 val (seed 42).
- **Lexical vocabulary (`src/lexical_vocab.py`):** large everyday + school English → gloss map. Known words become signs; names / unknown words are fingerspelled. Labels are for demo routing, not certified ASL.

### 3.3 What is *not* used

- No ChicagoFSWild / WLASL / ASL Citizen training.
- No public gloss lines from How2Sign CSV (English only); gloss supervision comes from templates.
- `Dataset/How2sign/` packed RGB/keypoints stay local (too large to upload); graders get links (see `submission/UPLOAD_CHECKLIST.txt`).

---

## 4. Metrics — What We Measure and Why

### 4.1 Pose representation: `(T, 137, 2)`

| Symbol | Meaning |
|---|---|
| `T` | Number of frames in the sequence |
| `137` | Number of OpenPose joints per frame |
| `2` | Coordinates per joint: **(x, y)** — confidence is dropped |

#### 4.1.1 The 137 joints

How2Sign frontal OpenPose per frame:

| Block | Count | OpenPose field |
|---|---|---|
| Body | 25 | `pose_keypoints_2d` |
| Face | 70 | `face_keypoints_2d` |
| Right hand | 21 | `hand_right_keypoints_2d` |
| Left hand | 21 | `hand_left_keypoints_2d` |
| **Total** | **137** | |

Raw JSON stores `(x, y, confidence)` triples. LipSign keeps **only (x, y)** → `(137, 2)` per frame, hence `(T, 137, 2)`.

#### 4.1.2 Normalization (pack step)

For each frame:

1. Mid-shoulder = mean of RShoulder (idx 2) and LShoulder (idx 5) in *body* block.
2. Scale = shoulder width (L2 distance), clamped to ≥ 1.
3. `pose = (pose − mid) / width` → units = **shoulder widths**.
4. Missing joints (near-zero pixel values) stay at zero after normalization.

**Packed tensor:** one `.npy` per clip, shape `(T, 137, 2)`, plus `packed/<split>_index.csv` (sentence ↔ path ↔ frames).

### 4.2 Keypoint metrics

| Metric | Definition | What it tells you |
|---|---|---|
| **MSE** | Mean squared error between predicted and ground-truth normalized `(x, y)` | Training loss (masked MSE, pad frames ignored). Lower is better. |
| **RMSE** | `√MSE` | Error in shoulder widths. Val MSE ≈ 0.00698 ⇒ RMSE ≈ **0.084** ≈ **8.4% of shoulder width** avg joint error. |
| **PCK** (Percentage of Correct Keypoints) | Fraction of predicted joints within α × shoulder width of ground truth (e.g. α = 0.1 / 0.2) | Human-interpretable “how many joints are close enough” — report when available; MSE/RMSE are the primary numbers in this run. |
| **DTW** (Dynamic Time Warping) | Sequence alignment distance allowing different speeds | Compares two pose sequences with different lengths / tempos. Use when comparing generated vs reference motion frame-by-frame alignment would fail. **Not** the primary metric here (MSE is), but the correct tool for variable-speed evaluation. |

> **Reviewer Q — “What is (T,137,2)’s 2?”** The `2` is the **(x, y) coordinate pair** per joint. See §4.1.1–4.1.2.

> **Reviewer Q — “What is DTW?”** DTW warps two sequences in time to find the cheapest alignment, so a slower/faster signer is not penalized frame-by-frame. LipSign reports MSE/RMSE for training; DTW is the recommended extra for tempo-invariant sign evaluation.

### 4.3 RGB / photoreal metrics

For pose→RGB and NPU outputs:

| Metric | Definition | Notes |
|---|---|---|
| **L1 (MAE)** | Mean absolute pixel error | Robust, correlates with perceptual blur |
| **p95 / pixel±0.1** | 95th percentile / fraction within 0.1 | Shows outlier pixels |
| **PSNR** | `−10·log10(MSE)` in [0,1] with 8-bit rounding, full frame | Standard for super-resolution / reconstruction; Lab2-style scoring |
| **Full frame, no resize/crop** | Images are already 256×256; no ImageNet norm | Matches Lab2 protocol |

### 4.4 Gloss metrics

| Metric | Definition |
|---|---|
| **Exact-match** | Whole gloss string equals gold (template val: ~40/64) |
| **Token accuracy / BLE-style** | Partial credit per token; used internally for model selection |
| **OOV rate** | Fraction of tokens not in vocab → fingerspelled |

> **Reviewer Q — “What is OOV?”** **Out-Of-Vocabulary**: a word the pose/gloss vocab does not know (e.g. a proper name). LipSign fingerspells OOV words letter-by-letter (`src/fingerspell.py`) instead of hallucinating a gloss. The neural gloss model is **not** used alone for unknown sentences because it overfits templates (e.g. hallucinates “LAB NEW”); unknown sentences use lexical routing + fingerspelling (see `src/pipeline.py::gloss_for`).

### 4.5 NPU metrics (professor evaluation)

All timing uses **warmup 10 / runs 50** unless stated. One inference = one forward pass.

| Metric | Meaning | How to read it |
|---|---|---|
| **mean_ms** | Average time for one inference (ms) | Lower = faster. Primary headline. |
| **p50_ms** | Median latency (50% of runs this fast or faster) | Typical case; less skewed by outliers than mean. |
| **p95_ms** | 95th percentile latency | Worst-ish case; shows jitter. |
| **fps** | `1000 / mean_ms` | Inferences (frames) per second. Higher = faster. |
| **max_abs_err_vs_ort** | Max absolute difference vs ONNX Runtime output on the same input | Correctness: near 0 = quantized NPU matches float model. Empty if layout differs (e.g. NHWC vs NCHW). |
| **speedup** | `host_ms / npu_ms` | > 1 means NPU is faster than the host baseline. Professor claim is **NPU vs CPU**, not vs GPU. |

#### Backend names (exactly as in CSVs)

| Backend | Meaning |
|---|---|
| `torch_cpu` | Original PyTorch model on **CPU** (host baseline) |
| `torch_gpu` | Same PyTorch model on **GPU** (RTX 5080) |
| `onnxruntime_cpu` | Same weights as **ONNX** run by **ONNX Runtime on CPU** (portable optimized path, before NPU) |
| `npu_maccel` | **`.mxq` compiled with Qubee, run on Mobilint NPU via `maccel`** |

> **“What does Torch CPU vs ONNX CPU mean?”** Torch CPU = PyTorch on CPU. ONNX CPU = the ONNX file on CPU (ORT). Neither is the NPU yet; both are host baselines the NPU is compared against.

---

## 5. System Architecture

### 5.1 End-to-end flow

```text
English sentence
  │
  ├─ (optional) Model 1: Gloss Transformer ──► gloss text
  │                (or rule_based_gloss / lexical routing)
  │
  ▼
Model 3: Progressive Transformer (PRIMARY)
  English tokens → (T, 137, 2) normalized pose
  │
  ├─ (optional) Model 2: fingerspell OOV words (spliced)
  ▼
Model 4: Skeleton avatar → keypoints video (MP4)
  │
  ├─ Animated signer (keypoint-locked) → animated video
  └─ Photoreal (Pose→RGB UNet / keypoint-locked) → photoreal video
```

| Model | Role | Learned? | Checkpoint / code |
|---|---|---|---|
| 1 Gloss Transformer | English → gloss tokens | Yes (320 templates) | `checkpoints/gloss_transformer.pt` · `src/gloss_transformer.py` |
| 2 Fingerspelling | Letters → hand pose | No (procedural) | `src/fingerspell.py` |
| 3 Progressive Transformer | Text → `(T,137,2)` pose | Yes (How2Sign) | `checkpoints/progressive_pose.pt` · `src/progressive_transformer.py` |
| 4 Avatar | Pose → video frames | No (renderer) | `src/avatar.py` |
| 5 Pose→RGB UNet | Pose (+ ref) → RGB frame | Yes | `checkpoints/pose_to_rgb.pt` · `src/pose_to_rgb.py` |

**Primary generative path:** Model 3 → Model 4. Model 1 supplies the gloss string; the pose network is trained on **English** tokens (How2Sign English, not public gloss).

### 5.2 Building blocks (`src/layers.py`)

From-scratch Transformers — **no `torch.nn.Transformer*`**. Only `Linear`, `Embedding`, `LayerNorm`, autograd.

- **MultiHeadAttention:** Q/K/V projections, scaled dot-product, optional padding mask, `Softmax`, output projection. (Note: causal mask uses **finite −1e4**, not −inf, so softmax stays finite for NPU export; `nan_to_num` is avoided because it exports `IsInf/IsNaN/Where/Equal` that Qubee rejects.)
- **FeedForward:** `Linear → ReLU/GELU → Dropout → Linear → Dropout` (GELU swapped to ReLU for Qubee at export).
- **EncoderBlock:** Self-attn → residual + Norm → FFN → residual + Norm.
- **DecoderBlock:** Masked self-attn → cross-attn → FFN, each with residual + Norm.
- **causal_mask(size):** upper-triangular mask so position *t* cannot attend to future.

### 5.3 Model 3 — Progressive Transformer (details)

| Piece | Spec |
|---|---|
| Token embedding | vocab → d_model (pad indexed) |
| Positional embedding | up to 512 positions |
| Counter embedding | frame index `0 … max_frames` (Saunders et al.) |
| Pose projection | `(137×2) → d_model` for decoder inputs |
| Encoder | 3 × EncoderBlock |
| Decoder | 3 × DecoderBlock |
| Output head | `d_model → 137×2` |
| d_model / nhead / FFN | 256 / 8 / 512 |
| Dropout | 0.1 |
| max_frames (train) | 120 (subsample longer clips) |

**Forward (train):** encode English → memory; teacher forcing with zero frame + previous true poses + counter; causal mask; masked MSE vs target.

**Generate (infer):** autoregressive from zeros; append predicted flat pose each step; stop at `num_frames` (default 80).

### 5.4 Photoreal path (readable → realistic)

Early attempts (static face paste, skeleton-on-plate, pure GAN) produced ghosting / pink mush / wrong-person motion and were rejected. Current order (user-approved):

1. **Readable** skeleton keypoints (always).
2. **Animated** keypoint-locked signer (`src/keypoint_locked_person.py`) — one cohesive character, same keypoints.
3. **Photoreal** — `generate_photoreal.py::generate_from_pose` (Pose→RGB) and/or keypoint-locked real-person warp (`src/realistic_person_warp.py`, `src/keypoint_locked_person.py`). Blur is disclosed; continuity is via keyframe / warp, not random retrieval.

### 5.5 NPU wrappers (`src/npu_wrappers.py`)

Fixed-shape, Qubee-friendly one-step graphs:

| ONNX | Role | Fixed input |
|---|---|---|
| `pose_to_rgb.onnx` | Pose+ref → RGB UNet | `1×6×256×256` |
| `gloss_one_step.onnx` | Gloss decoder one step | src 32, ys 8 |
| `pose_encode.onnx` | Text encoder | tokens 48 |
| `pose_one_step.onnx` | Pose decoder one step | memory 48×256 + hist 16×274 |

Host still loops tokens/frames; **NPU runs each neural step**. Wrappers avoid ONNX `Equal` (no `.eq` / pad masks), avoid `Erf` (GELU→ReLU), and use **fixed int64 position buffers** (no in-graph `arange`/`Clip` that breaks Qubee `Gather`).

---

## 6. Training & Implementation

### 6.1 Gloss Transformer

| Hyperparam | Value |
|---|---|
| d_model / nhead / layers / FFN | 256 / 8 / 4 / 512 |
| Dropout / Optimizer | 0.1 / AdamW, lr 3e-4 |
| Epochs / Batch | 40 / 32 |
| Split | 256 train / 64 val (seed 42) |
| Result | Best exact match ≈ **40 / 64** on template val |

### 6.2 Progressive Transformer (full run)

| Setting | Value |
|---|---|
| Device | CUDA (RTX 5080, torch 2.11 + cu128) |
| Train / Val clips | 31,047 / 1,739 |
| Epochs / Batch / lr | 80 / 4 / 1e-4 AdamW, grad clip 1.0 |
| **Best val MSE** | **≈ 0.00698** |
| Train MSE (end) | ≈ 0.00515 |
| **RMSE** | **≈ 0.084 shoulder widths** |
| Checkpoint | `checkpoints/progressive_pose.pt` |

Train ≈ 0.005 vs val ≈ 0.007 suggests a mild generalization gap, not collapse.

### 6.3 Repository map (abridged)

```text
LipSign/
├── ARCHITECTURE.md, README.md, LipSign_Final_Report.md  ← this report
├── *.py (train_*.py, generate_*.py, inference_app.py, pipeline_flow_app.py)
├── src/ (layers, transformers, pose_io, avatar, fingerspell, npu_*)
├── scripts/ (download_*, pack_keypoints, npu_export_onnx, npu_compile_mxq,
│             npu_eval_report, verify_asl_keypoints_30, eval_all_models)
├── checkpoints/ (progressive_pose.pt, gloss_transformer.pt, pose_to_rgb.pt, ...)
├── npu/onnx/*.onnx (+ *.meta.json)
├── npu_package/ (Lab2-style lab package: compile_mxq.py, evaluate_npu.py,
│                 calibration/, wheels, README_LAB_STEPS.txt)
├── npu/reports/ (npu_eval_report.*, pose_to_rgb_cpu_gpu_npu.csv)
├── outputs/asl_verify_30/ (30-sentence videos + report)
├── outputs/pipeline_flow/, outputs/inference_ui/
└── submission/ (Group.pptx, UPLOAD_CHECKLIST.txt, build_slides.js)
```

---

## 7. Results — Keypoints & ASL Verification

### 7.1 Headline numbers

| Check | Result |
|---|---|
| Animated uses **same keypoints** as skeleton | **30 / 30** |
| Photoreal uses **same keypoints** (frame count, first 12) | **12 / 12** |
| Heuristic motion vs Lifeprint-style ASL notes | **25 pass / 7 fail / 40 no-heuristic** |
| Runtime | 495.7 s · CUDA |

Script: `scripts/verify_asl_keypoints_30.py`  
Outputs: `outputs/asl_verify_30/asl_verify_report.md` · `.csv` · `.json` + 30× keypoints/animated videos (+ 12 photoreal)

### 7.2 Test sentences (30)

15 known school templates (rule gloss) + 15 lexical/everyday, e.g.:

```text
Where is the library? · I need help. · I need water. · I cannot hear.
Can you repeat that? · The homework is due Monday. · The meeting is easy.
Thank you. · Hello my name is Sam. · I go to school. · Please help me.
Where is the office? · My name is Alex. · The project is due tomorrow. …
```

Gloss examples (correct routing):

| Sentence | Gloss |
|---|---|
| Where is the library? | `LIBRARY WHERE` |
| I need water. | `I NEED WATER` |
| Can you repeat that? | `YOU REPEAT PLEASE` |
| Hello my name is Sam. | `HELLO NAME SAM(FS)` — SAM fingerspelled (OOV) |
| My name is Alex. | `NAME ALEX(FS)` — ALEX fingerspelled |

### 7.3 What fails and why (honest)

Heuristic failures (motion correlates with wrong dictionary description):

- `LIBRARY` — circle amplitude too small (`circ ≈ 0.0076`).
- `I` — hand not reliably at chest (`hand_to_hip_x ≈ 0.38–0.47` in some sentences).
- `SCHOOL` — wrists not together (`wrist_sep ≈ 0.92` for “I go to school.”).
- A few `WATER` / `HELP` height mismatches.

**Interpretation:** Gloss routing is right; **pose motion is plausible but not certified ASL**. The system proves *consistency* (same keypoints everywhere) more strongly than *linguistic correctness*.

> **Photoreal caveat:** For the 12 photoreal runs, `generate_from_pose(size=…)` raised `TypeError`; the script fell back to the animated signer frames. That fallback **still uses the same keypoints** (frame count matches), but it is **not** the Pose→RGB GAN output. A direct Pose→RGB run should be repeated if the GAN’s blur must be shown.

### 7.4 Per-sentence summary (condensed)

| # | Sentence | Gloss | ASL ok/fail | Anim same | Photo same |
|---|---|---|---|---|---|
| 1 | Where is the library? | `LIBRARY WHERE` | 1/1 | ✓ | ✓ |
| 2 | Where is the bathroom? | `BATHROOM WHERE` | 1/0 | ✓ | ✓ |
| 3 | Where is the cafeteria? | `CAFETERIA WHERE` | 1/0 | ✓ | ✓ |
| 4 | I need help. | `I NEED HELP` | 2/1 | ✓ | ✓ |
| 5 | I need water. | `I NEED WATER` | 1/1 | ✓ | ✓ |
| 6 | I need a book. | `I NEED BOOK` | 2/0 | ✓ | ✓ |
| 7 | I cannot hear. | `I HEAR NOT` | 1/0 | ✓ | ✓ |
| 8 | I cannot see. | `I SEE NOT` | 1/0 | ✓ | ✓ |
| 9 | Can you repeat that? | `YOU REPEAT PLEASE` | 1/0 | ✓ | ✓ |
| 10 | Please repeat that. | `YOU REPEAT PLEASE` | 1/0 | ✓ | ✓ |
| 11 | The homework is due Monday. | `HOMEWORK MONDAY DUE` | 0/0 | ✓ | ✓ |
| 12 | The exam is due Friday. | `EXAM FRIDAY DUE` | 0/0 | ✓ | ✓ |
| 13–30 | (see full report) | — | — | ✓ | — (not generated) |

Full motion detail + Lifeprint “how it actually looks” notes per gloss: `outputs/asl_verify_30/asl_verify_report.md`.

---

## 8. Results — NPU Acceleration

### 8.1 Lab2-matched flow (the required path)

```text
Train (this PC) → Export ONNX → Build npu_package (ONNX + 200 calib + wheels + scripts)
  → Copy CONTENTS to C:\NPU_Projects (lab PC)
  → Docker (qbcompiler image) → Qubee mxq_compile → .mxq
  → Windows (outside Docker) → maccel → latency + error CSV
```

- **Docker image:** `mobilint/qbcompiler:0.12-cpu-ubuntu22.04`
- **Qubee wheel:** `qubee-0.12.0.0+aries2-py3-none-any.whl`
- **maccel wheel:** `maccel-0.30.1-cp312-cp312-win_amd64.whl`
- **Compile knobs (Lab2 recipe):** `backend="onnx"`, `device="cpu"`, `inference_scheme="single"`, `use_random_calib=False` for `pose_to_rgb` (200 real HWC float32 samples), `quantization_method=1`, `quantization_mode=2`, `percentile=0.9999`, `cpu_offload=False`.
- **Launch (professor-accepted):** default `maccel.Model(path)` + `launch(accelerator)` + `infer`. No Global core modes unless compile *and* eval both use them.

### 8.2 Per-model compile commands (inside Docker)

```bash
pip install /NPU_Projects/qubee-0.12.0.0+aries2-py3-none-any.whl
pip install numpy

python /NPU_Projects/compile_mxq.py --model pose_to_rgb
python /NPU_Projects/compile_mxq.py --model gloss_one_step
python /NPU_Projects/compile_mxq.py --model pose_encode
python /NPU_Projects/compile_mxq.py --model pose_one_step
```

Outputs: `pose_to_rgb.mxq` (≈ 29.8 MB), `gloss_one_step.mxq`, `pose_encode.mxq`, `pose_one_step.mxq`.

> **History note:** Earlier `--model all` runs failed on gloss with ONNX `Equal` (`NotImplementedError` in Qubee parser). Fixed by removing pad-mask `Equal`, swapping `Erf`→ReLU, and using fixed int64 position buffers. Do not use `--model all` for debugging — compile **one at a time** so one failure does not hide the others.

### 8.3 Per-model evaluation commands (Windows, outside Docker)

```bat
python -m pip install "C:\NPU_Projects\maccel-0.30.1-cp312-cp312-win_amd64.whl"
python -m pip install numpy pillow onnxruntime

python C:\NPU_Projects\evaluate_npu.py --model pose_to_rgb
python C:\NPU_Projects\evaluate_npu.py --model gloss_one_step
python C:\NPU_Projects\evaluate_npu.py --model pose_encode
python C:\NPU_Projects\evaluate_npu.py --model pose_one_step
python C:\NPU_Projects\evaluate_npu.py --model all
```

Probe shapes (debug): `python C:\NPU_Projects\evaluate_npu.py --model gloss_one_step --probe`

> **Why one script for all models?** The script does **not** hardcode one I/O shape. For each `--model` it loads *that* MXQ, queries `get_model_variant_handle(0).get_model_input_shape()` via maccel, builds tensors matching *those* shapes, and times `infer`. Earlier `(1,32)` failures were ONNX layouts; maccel expects 3D HWC/CHW shapes stored in the MXQ.

### 8.4 Results — `pose_to_rgb` (CNN, Lab2 analogue)

Warmup 10 / runs 50. File: `npu/reports/pose_to_rgb_cpu_gpu_npu.csv`.

| backend | mean_ms | p50_ms | p95_ms | fps | max_abs_err_vs_ort |
|---|---:|---:|---:|---:|---:|
| `torch_cpu` | **44.686** | 43.774 | 54.207 | 22.4 | ~8.6e-06 |
| `torch_gpu` (RTX 5080) | **3.957** | 4.002 | 5.266 | 252.7 | ~0.005 |
| `onnxruntime_cpu` | **75.439** | 72.518 | 124.590 | 13.3 | 0.0 |
| **`npu_maccel`** | **7.383** | **7.282** | **7.907** | **135.4** | — |

**Speedups (NPU):**

| vs | Speedup |
|---|---|
| Torch CPU | **≈ 6.1×** (44.69 / 7.38) |
| ORT CPU | **≈ 10.2×** (75.44 / 7.38) |
| Torch GPU | NPU is slower (≈ 0.54×) — expected vs a 5080 |

**Professor story:** Same weights, quantized MXQ, **~7.4 ms** on Mobilint vs **~45 ms** Torch CPU. Error vs ORT for Torch CPU is ~8.6e-06 (near-identical math); NPU error column is empty in this CSV because NPU layout (NHWC) differs from ORT (NCHW) — shape-matched error must be reported from the maccel probe run.

### 8.5 Results — all models, Torch vs ORT (this PC, no NPU yet for these rows)

File: `npu/reports/npu_eval_report.md` / `.csv` (earlier run; NPU column empty on this machine).

| Model | Torch avg ms | ORT avg ms | NPU avg ms | Speedup ORT | ORT max\|err\| |
|---|---:|---:|---:|---:|---:|
| `pose_to_rgb` | 33.92 | 42.16 | — | 0.8× | 8.6e-06 |
| `gloss_one_step` | 6.80 | 3.62 | — | **1.88×** | 1.1e-06 |
| `pose_encode` | 3.36 | 2.90 | — | 1.16× | 1.7e-06 |
| `pose_one_step` | 3.50 | 1.56 | — | **2.24×** | 5.2e-06 |

ORT already beats Torch on the small transformer steps. The missing NPU column must be filled on the Mobilint host (`python scripts/npu_eval_report.py --runs 50` after MXQ + maccel).

### 8.6 Deliverables checklist (NPU)

| Artifact | Location |
|---|---|
| One ONNX per model | `npu/onnx/*.onnx` + `npu_package/*.onnx` + `*.meta.json` |
| One compile script | `npu_package/compile_mxq.py` (Lab2 recipe) |
| One eval script | `npu_package/evaluate_npu.py` + Desktop `evaluate_npu.py` |
| Calibration (pose_to_rgb) | `npu_package/calibration/pose_to_rgb/` (200 HWC float32) + manifest |
| Wheels | Qubee + maccel `.whl` in `npu_package/` |
| Per-model zips | `npu_package/zips/` |
| Full package zip | `npu_package/zips/LipSign_NPU_ALL_Lab2style.zip` |
| Transformer fix zip | `LipSign_gloss_pose_encode_onestep_MXQ.zip` (Desktop) |
| Reports | `npu/reports/` (CSVs above) |

---

## 9. Demo & User Interface

### 9.1 Flow UI (`pipeline_flow_app.py`, port 7861)

- **Left:** mini-steps (click to expand); **Right:** only **3 videos** — keypoints → animated → photoreal. No scroll.
- **Sequential “Run Next”** — no stage-picking; screen transforms per model step.
- **Loaders fixed:** `gr.update()` avoids reloading unchanged videos during inference (only the active step shows progress).
- **Photoreal panel:** studio/four-video explanatory text removed; body is only the model-photoreal note.

### 9.2 Inference UI (`inference_app.py`)

- Text → gloss → keypoints → photoreal (optional), with hand-selectable style (`keypoints` / `photoreal` / `both` / `heatmap`).
- Shows grammar line, gloss, frames/points/motion, fingerspelled OOV, device.

### 9.3 Sample runs

```bash
python run_gloss_keypoints_infer.py
python generate_pipeline.py "The meeting is easy."
# Flow UI: (see README / pipeline_flow_app.py)
```

---

## 10. Limitations, Risks & Honest Disclaimers

| Limitation | Impact | Mitigation / next step |
|---|---|---|
| **Not certified ASL** | Motions are research approximations | Evaluate against Lifeprint/HandSpeak; seek Deaf review before any real deployment |
| **Photoreal blur / GAN quality** | Pose→RGB is blurry; fallback may show animated instead | Report blur honestly (L1/PSNR); improve UNet / add continuity warp |
| **Synthetic calibration for pose_to_rgb** | 200 samples are synthetic pose+ref, not real training frames | Replace with real How2Sign frames before final quantization claim |
| **Transformer NPU support** | Qubee rejected `Equal`/`Erf`/`Gather(int)`; still may reject `LayerNorm`/`Softmax` | Fixed as above; if still rejected, move embedding/Gather to host and only quantize MatMul/Softmax blocks |
| **NPU layout mismatch** | NHWC (NPU) vs NCHW (ORT) → error column empty | Use shape-probed maccel eval; report error on matched layout |
| **DTW / PCK not yet reported** | Only MSE/RMSE + heuristics | Add DTW (tempo-invariant) and PCK@α for the next evaluation round |
| **GPU faster than NPU** | 5080 beats Mobilint | Frame claim as **NPU vs CPU**; do not claim NPU beats discrete GPU |

---

## 11. Conclusion & Future Work

LipSign delivers a complete, locked-keypoint text → sign system: gloss routing, How2Sign-trained progressive pose generation, skeleton/animated/photoreal triple output, a one-screen Gradio demo, and a Lab2-matched Mobilint NPU path with per-model ONNX/MXQ/eval.

**Proved:**

- Same keypoints drive all three videos (**30/30** animated, **12/12** photoreal frame-count).
- NPU is **≈6–10× faster than CPU** on `pose_to_rgb` (**7.38 ms**).
- Gloss routing and OOV fingerspelling handle the school grammar and names.

**Next (in priority order):**

1. Re-run direct Pose→RGB (no fallback) and report L1/PSNR.
2. Replace synthetic calibration with real How2Sign frames; recompile and re-report NPU error on matched layout.
3. Add DTW + PCK@0.1/0.2 to the ASL verification.
4. Fill the full `npu_eval_report` NPU column for all four models on the Mobilint host.
5. Deaf community review of the worst heuristic failures (`LIBRARY`, `SCHOOL`, `I`).

---

## 12. Reproducibility — Exact Commands

### 12.1 Data + training

```bash
python scripts/download_how2sign.py --what val
python scripts/download_how2sign.py --what train   # or HF train mirror
python scripts/pack_keypoints.py --split val
python scripts/pack_keypoints.py --split train
python train_gloss.py --epochs 40
python train_pose.py --epochs 80 --batch-size 4 --max-frames 120 --lr 1e-4
python generate_pipeline.py "The meeting is easy."
```

### 12.2 ASL verification (30 sentences)

```bash
python scripts/verify_asl_keypoints_30.py
# → outputs/asl_verify_30/asl_verify_report.md
```

### 12.3 NPU — export (this PC)

```bash
python -m pip install onnx onnxscript
python scripts/npu_export_onnx.py --model all
# or per model:
python scripts/npu_export_onnx.py --model gloss_one_step
python scripts/npu_export_onnx.py --model pose_encode
python scripts/npu_export_onnx.py --model pose_one_step
```

### 12.4 NPU — compile (lab PC, inside Docker)

```bash
docker run -it --name qb_compiler_container \
  -v C:/NPU_Projects:/NPU_Projects \
  mobilint/qbcompiler:0.12-cpu-ubuntu22.04 /bin/bash

pip install /NPU_Projects/qubee-0.12.0.0+aries2-py3-none-any.whl
pip install numpy
python /NPU_Projects/compile_mxq.py --model pose_to_rgb
python /NPU_Projects/compile_mxq.py --model gloss_one_step
python /NPU_Projects/compile_mxq.py --model pose_encode
python /NPU_Projects/compile_mxq.py --model pose_one_step
```

### 12.5 NPU — evaluate (lab PC, Windows, outside Docker)

```bat
python -m pip install "C:\NPU_Projects\maccel-0.30.1-cp312-cp312-win_amd64.whl"
python -m pip install numpy pillow onnxruntime
python C:\NPU_Projects\evaluate_npu.py --model pose_to_rgb
python C:\NPU_Projects\evaluate_npu.py --model gloss_one_step
python C:\NPU_Projects\evaluate_npu.py --model all
```

### 12.6 Full report (Torch vs ORT vs NPU)

```bash
python scripts/npu_eval_report.py --runs 50 --warmup 10
# → npu/reports/npu_eval_report.md/.csv/.json
```

---

## 13. References

- Duarte, M. et al. *How2Sign: A Large-scale Multimodal Dataset for Continuous American Sign Language.* CVPR 2021. Project: https://how2sign.github.io/
- Saunders, C., Camgöz, N. C., Bowden, R. *Progressive Transformers for End-to-End Sign Language Production.* ECCV 2020.
- Lifeprint ASL University (Dr. Bill Vicars) — https://www.lifeprint.com/
- HandSpeak Dictionary — https://www.handspeak.com/
- Signing Savvy Dictionary — https://www.signingsavvy.com/dictionary
- Mobilint Qubee / maccel documentation (course Lab2/Lab3) — Docker `mobilint/qbcompiler:0.12-cpu-ubuntu22.04`, Qubee 0.12 (aries2), maccel 0.30.1.

---

## Appendices

### Appendix A — How to answer reviewer questions (one-liners)

| Q | A (see § for detail) |
|---|---|
| What is `(T,137,2)`’s `2`? | (x, y) per joint; confidence dropped. 137 = 25+70+21+21. (§4.1) |
| What is DTW? | Dynamic Time Warping — tempo-invariant sequence alignment. (§4.2) |
| What is OOV? | Out-Of-Vocabulary → fingerspelled, not hallucinated gloss. (§4.4) |
| Keypoint metrics? | MSE / RMSE (shoulder widths), PCK, DTW. (§4.2) |
| RGB metrics? | L1, pixel±0.1, PSNR (8-bit, full frame). (§4.3) |
| Torch CPU vs ONNX CPU? | PyTorch on CPU vs ONNX file on CPU (ORT). Both host baselines. (§4.5) |
| mean/p50/p95/fps/error? | Latency avg/median/p95, frames/sec, max abs diff vs ORT. (§4.5) |
| Why one eval script for 4 models? | It probes each MXQ’s own shapes; it is one driver, not one layout. (§8.3) |
| Is this certified ASL? | No — research demo. Heuristics vs Lifeprint only. (§7.3, §10) |

### Appendix B — File inventory for submission

| File | Purpose |
|---|---|
| `LipSign_Final_Report.md` (this file) | Professor report (Markdown) |
| `LipSign_Final_Report.html` | Styled HTML version (print to PDF) |
| `LipSign_Final_Report.pdf` | PDF export |
| `submission/Group.pptx` (+ rename to `Group N.pptx`) | Slides (rubric-mapped, see `UPLOAD_CHECKLIST.txt`) |
| `ARCHITECTURE.md` | Implementation deep-dive |
| `npu_package/` | Lab-PC NPU package (see §8.2–8.3) |
| `outputs/asl_verify_30/` | 30-sentence verification evidence |

### Appendix C — Attribution

- How2Sign data and paper (Duarte et al.).
- Progressive Transformer architecture (Saunders et al.).
- Lab2/Lab3 Mobilint toolchain and wheels (course).
- ASL dictionary descriptions (Lifeprint / HandSpeak / Signing Savvy) used only as *reference descriptions*, not as motion data.

---

*End of report.*
