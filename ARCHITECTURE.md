# Text-to-Sign: Complete Implementation and Architecture

This document describes the full LipSign / text-to-sign system as implemented: data, models, training, inference, files, and results.

**Papers**

- Duarte et al., *How2Sign: A Large-scale Multimodal Dataset for Continuous American Sign Language*, CVPR 2021.
- Saunders, Camgöz, Bowden, *Progressive Transformers for End-to-End Sign Language Production*, ECCV 2020.

**Honest scope:** generated motion is research output (skeleton avatar). It is not Deaf-reviewed ASL and not photoreal RGB synthesis.

---

## 1. Goal

```
English sentence  →  sign motion  →  skeleton signer video (MP4)
```

Open-domain text is supported by a learned text→pose model on How2Sign. An optional gloss model and procedural fingerspelling sit beside the main path.

---

## 2. End-to-end architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        INFERENCE PIPELINE                         │
│                                                                   │
│   English sentence                                                │
│         │                                                         │
│         ├──── optional Model 1: Gloss Transformer ──► gloss text  │
│         │     (or rule_based_gloss / uppercase tokens)            │
│         │                                                         │
│         ▼                                                         │
│   Model 3: Progressive Transformer (PRIMARY)                      │
│   English tokens → (T, 137, 2) normalized pose                    │
│         │                                                         │
│         ├──── optional Model 2: fingerspell OOV words             │
│         │     (procedural hand poses spliced into sequence)       │
│         ▼                                                         │
│   Model 4: Skeleton avatar                                        │
│   Draw body / face / hands → 640×368 MP4 @ 12 fps                 │
└─────────────────────────────────────────────────────────────────┘
```

| Model | Role | Learned? | Checkpoint / code |
| --- | --- | --- | --- |
| 1 Gloss Transformer | English → ASL gloss tokens | Yes (320 templates) | `checkpoints/gloss_transformer.pt` |
| 2 Fingerspelling | Letter/digit → hand pose | No (procedural) | `src/fingerspell.py` |
| 3 Progressive Transformer | Text → continuous pose | Yes (How2Sign) | `checkpoints/progressive_pose.pt` |
| 4 Avatar | Pose → video frames | No (renderer) | `src/avatar.py` |

**Primary generative path:** Model 3 → Model 4.  
Model 1 is used for a gloss string in logs / UI; the pose network is trained on **English** sentence tokens (How2Sign has English, not public gloss lines in the CSV we use).

---

## 3. Pose representation (137 keypoints)

How2Sign frontal OpenPose JSON per frame:

| Block | Count | OpenPose field |
| --- | --- | --- |
| Body | 25 | `pose_keypoints_2d` |
| Face | 70 | `face_keypoints_2d` |
| Left hand | 21 | `hand_left_keypoints_2d` |
| Right hand | 21 | `hand_right_keypoints_2d` |
| **Total** | **137** | |

Raw JSON stores `(x, y, confidence)` per joint. We drop confidence and keep `(x, y)`.

**Packed tensor shape:** `(T, 137, 2)`

**Normalization (pack step):**

1. Mid-shoulder = average of RShoulder (index 2) and LShoulder (index 5).
2. Scale = shoulder width (L2 distance), clamped to ≥ 1.
3. `pose = (pose - mid) / width`
4. Missing joints (near-zero in pixel space) stay zero after normalize.

**Interpretation of errors:** coordinates are in “shoulder widths.” Val MSE ≈ 0.00698 ⇒ RMSE ≈ 0.084 ≈ ~8% of shoulder width average joint error.

---

## 4. What “pack” means

**Pack** = convert OpenPose JSON folders into training-ready NumPy files.

```
Dataset/How2sign/{train,val,test}_2D_keypoints/
    openpose_output/json/<SENTENCE_NAME>/*_keypoints.json
                │
                ▼  scripts/pack_keypoints.py
Dataset/How2sign/packed/{split}/<SENTENCE_NAME>.npy    # (T, 137, 2)
Dataset/How2sign/packed/{split}_index.csv              # sentence ↔ path ↔ frames
```

Steps per clip:

1. Find JSON directory for `SENTENCE_NAME`.
2. Sort frames, load 137×2 each.
3. Normalize.
4. Save `.npy`.
5. Append row to index CSV.

**Packed counts used in the full run**

| Split | Packed clips |
| --- | --- |
| Train | 31,047 |
| Val | 1,739 |
| Test | 2,343 (packed earlier; not used as official train) |

How2Sign paper green-screen sentence counts: train 31,128 / val 1,741 / test 2,322.

---

## 5. Building blocks (from scratch)

File: `src/layers.py`  
**Not** using `torch.nn.Transformer*`. PyTorch provides tensors, `Linear`, `Embedding`, `LayerNorm`, autograd only.

### MultiHeadAttention
- Project Q, K, V with `Linear`
- Split heads, scaled dot-product attention
- Optional key padding mask (`-inf`) and causal additive mask
- Output projection

### FeedForward
`Linear → GELU → Dropout → Linear → Dropout`

### EncoderBlock
`x + SelfAttn(x)` → LayerNorm → `x + FFN(x)` → LayerNorm

### DecoderBlock
1. Masked self-attention (causal)
2. Cross-attention to encoder memory
3. Feed-forward  
Each with residual + LayerNorm.

### causal_mask
Upper-triangular `-inf` so position *t* cannot attend to future frames/tokens.

---

## 6. Model 1 — Gloss Transformer

**File:** `src/gloss_transformer.py`  
**Train:** `train_gloss.py`  
**Data:** `data/processed/template_pairs.csv` (320 English↔gloss pairs from six grammars)

| Hyperparameter | Value |
| --- | --- |
| d_model | 256 |
| nhead | 8 |
| num_layers | 4 |
| dim_feedforward | 512 |
| dropout | 0.1 |
| Optimizer | AdamW, lr 3e-4 |
| Epochs | 40 |
| Batch | 32 |
| Split | 80/20, seed 42 → 256 train / 64 val |

**IO**

| Phase | Input | Output |
| --- | --- | --- |
| Train | English ids + teacher-forced gloss ids | Softmax over gloss vocab; CE ignore pad |
| Val | English ids | Greedy decode; exact-match string score |
| Inference | Any sentence | Gloss token string |

**Result:** best exact match about **40 / 64** on the template val set.  
Checkpoint: `checkpoints/gloss_transformer.pt`

**Also in repo (older):** `src/model.py` residual multi-scale Conv1d + GRU encoder with Bahdanau attention decoder (notebook path). Not the main How2Sign generative path.

---

## 7. Model 2 — Fingerspelling

**File:** `src/fingerspell.py`

- Procedural A–Z and 0–9 right-hand shapes on a standing body template.
- Not trained; not reviewed ASL handshapes.
- At inference, OOV English tokens (relative to pose vocab) can be spelled and **spliced** after the predicted pose sequence.

---

## 8. Model 3 — Progressive Transformer (main)

**File:** `src/progressive_transformer.py`  
**Dataset:** `src/pose_dataset.py` → `How2SignPoseDataset`  
**Train:** `train_pose.py`

Inspired by Saunders et al. (ECCV 2020): a **counter** tells the decoder which frame index to emit next.

### Architecture

| Piece | Spec |
| --- | --- |
| Token embedding | vocab → d_model, pad indexed |
| Positional embedding | up to 512 token positions |
| Counter embedding | frame index 0…max_frames |
| Pose projection | `(137×2) → d_model` for decoder inputs |
| Encoder | 3 × EncoderBlock |
| Decoder | 3 × DecoderBlock |
| Output head | `d_model → 137×2` |
| d_model | 256 |
| nhead | 8 |
| dim_feedforward | 512 |
| dropout | 0.1 |
| max_frames (train) | 120 (subsample longer clips) |

### Forward (train)
1. Encode English token ids → memory `(B, S, D)`.
2. Teacher forcing: decoder input = zero frame + previous true poses, plus counter emb.
3. Causal mask over time.
4. Predict pose `(B, T, 137, 2)`.
5. Loss = masked MSE vs target (pad frames ignored).

### Generate (inference)
Autoregressive: start from zeros; at step *t* append predicted flat pose; stop at `num_frames` (default 80).

### Full training run (completed)

| Setting | Value |
| --- | --- |
| Device | CUDA (RTX 5080, torch 2.11+cu128) |
| Train clips | 31,047 packed How2Sign train |
| Val clips | 1,739 |
| Epochs | 80 |
| Batch size | 4 |
| lr | 1e-4 AdamW |
| Grad clip | 1.0 |
| Best val MSE | **≈ 0.00698** |
| Checkpoint | `checkpoints/progressive_pose.pt` |
| Meta | `checkpoints/progressive_pose_meta.json` |

Train MSE at end ≈ 0.00515; val MSE ≈ 0.0074 (best checkpoint selected by lowest val during run).

---

## 9. Model 4 — Skeleton avatar

**File:** `src/avatar.py`

- Denormalize poses to 640×368 canvas.
- Draw BODY_25 edges, both hands, face ellipse.
- Green-screen-style background.
- Write MP4 via imageio (12 fps).

No weights. Photoreal pose→RGB is **out of scope** for this implementation.

---

## 10. Inference pipeline

**Files:** `src/pipeline.py`, `generate_pipeline.py`

```bash
python generate_pipeline.py "The meeting is easy."
python generate_pipeline.py "Your sentence here." --output outputs/my_sign.mp4 --frames 80
```

Steps inside `TextToSignPipeline.generate`:

1. Load pose (+ optional gloss) checkpoints.
2. Build gloss string (rules → gloss model → uppercase tokens fallback).
3. Tokenize English; map through pose text vocab (UNK for OOV).
4. `ProgressiveTransformer.generate` → `(T, 137, 2)`.
5. Optionally splice fingerspelling for OOV words.
6. `poses_to_video` → MP4.

**Sample outputs after full train**

- `outputs/pipeline_sign.mp4`
- `outputs/pipeline_how2sign_sample.mp4`

---

## 11. Data download paths

| Asset | Source used |
| --- | --- |
| Realigned CSVs | Google Drive IDs via `scripts/download_how2sign.py` |
| Val / test 2D keypoints | Google Drive (gdown) |
| **Train** 2D keypoints (~22.6 GB) | Hugging Face `aipieces/How2Sign` … `train_2D_keypoints.tar.gz` (`scripts/download_train_hf.py`) because Drive returned quota / HTML stubs |

Orchestrator for the full job: `run_complete_train.py`  
(download HF → pack val/train → `train_pose.py` 80 epochs → generate samples).

---

## 12. Repository map

```
LipSign/
├── ARCHITECTURE.md              ← this file
├── README.md
├── text-to-sign-architecture.html
├── generate_pipeline.py         # main inference CLI
├── train_pose.py                # Model 3 training
├── train_gloss.py               # Model 1 training
├── run_complete_train.py        # unattended full train
├── check_status.bat / watch_logs.bat
├── src/
│   ├── layers.py                # from-scratch attention / blocks
│   ├── progressive_transformer.py
│   ├── gloss_transformer.py
│   ├── pose_io.py               # 137 layout, normalize, JSON load
│   ├── pose_dataset.py
│   ├── fingerspell.py
│   ├── avatar.py
│   ├── pipeline.py
│   ├── text_rules.py / template_data.py / dataset.py
│   ├── model.py                 # older residual conv-GRU
│   └── text_to_sign_how2sign.py # TF-IDF retrieval baseline
├── scripts/
│   ├── download_how2sign.py
│   ├── download_train_hf.py
│   └── pack_keypoints.py
├── Dataset/How2sign/
│   ├── how2sign_realigned_{train,val,test}.csv
│   ├── {train,val,test}_2D_keypoints/
│   └── packed/
├── checkpoints/
│   ├── progressive_pose.pt
│   ├── progressive_pose_meta.json
│   ├── gloss_transformer.pt
│   └── text_to_gloss_residual.pt   # older GRU path
└── outputs/
    ├── pipeline_sign.mp4
    ├── pipeline_how2sign_sample.mp4
    └── complete_train_*.txt / .log
```

---

## 13. Side baselines (still in repo)

### A. Grammar + illustrated clips
`text_to_sign.py` + `src/text_rules.py`  
Only 320 template sentences; composites illustrated person frames per gloss token.

### B. How2Sign retrieval
`generate_sign.py` + `src/text_to_sign_how2sign.py`  
TF-IDF cosine over val sentences; **copies** nearest real RGB clip. Not Models 1–4.

### C. Notebook GRU / residual encoder
`Lip2Sign_Part2_Text_to_ASL_GPU.ipynb` + `src/model.py`  
English→gloss on templates; does not emit pixels.

---

## 14. Train / test / inference IO (all models)

### Model 1 Gloss
| | Input | Output |
| --- | --- | --- |
| Train | English + gold gloss | Gloss distribution; CE loss |
| Test | Held-out English | Gloss; exact match / token metrics |
| Infer | Any English | Gloss string |

### Model 2 Fingerspell
| | Input | Output |
| --- | --- | --- |
| Train | — | — |
| Infer | Letters / OOV word | Short `(T, 137, 2)` hand motion |

### Model 3 Pose
| | Input | Output |
| --- | --- | --- |
| Train | English tokens + gold `(T,137,2)` | Predicted pose; masked MSE |
| Test | Val English | Predicted pose; val MSE |
| Infer | English tokens | `(T,137,2)` motion |

### Model 4 Avatar
| | Input | Output |
| --- | --- | --- |
| Train | — | — |
| Infer | Pose tensor | MP4 skeleton video |

---

## 15. Implementation timeline (what was executed)

1. Project package, GPU Jupyter env, template gloss smoke tests.
2. Residual conv-GRU gloss model + sample grammar videos.
3. Architecture HTML / GitHub `text-to-sign` private repo.
4. From-scratch Transformer layers; gloss + progressive pose models; avatar; pipeline CLI.
5. Download val/test keypoints; HF train keypoints; pack to npy.
6. Smoke pose train, then **full 80-epoch** train on 31,047 clips.
7. Final samples written under `outputs/`.

---

## 16. How to reproduce

```bash
# Status
check_status.bat
# or
Get-Content outputs\complete_train_stdout.txt -Tail 20

# Inference (after checkpoint exists)
.\.venv\Scripts\python.exe generate_pipeline.py "The meeting is easy."

# Retrain gloss (templates)
.\.venv\Scripts\python.exe train_gloss.py --epochs 40

# Retrain pose (needs packed train index)
.\.venv\Scripts\python.exe train_pose.py --epochs 80 --batch-size 4 --max-frames 120 --lr 1e-4

# Full pipeline from scratch (long)
.\.venv\Scripts\python.exe run_complete_train.py
```

Requires project `.venv` with PyTorch CUDA, imageio, pillow, pandas, huggingface_hub, gdown.

---

## 17. Limits and next steps

**Done:** text→pose→skeleton video; from-scratch Transformers; How2Sign train pose learning.

**Not done**

- Photoreal pose-to-RGB network
- ChicagoFSWild / WLASL / ASL Citizen training
- True ASL gloss supervision on How2Sign (not in public CSV)
- Deaf community review / linguistic evaluation
- DTW / back-translation metrics beyond MSE

**Suggested next**

1. Stronger Progressive Transformer (deeper, longer context, continuous counter).
2. Gloss annotations or pseudo-gloss if available.
3. Pose-to-video on How2Sign RGB clips (large download).
4. Human / Deaf evaluation protocol.

---

## 18. Metric note (val MSE ≈ 0.00698)

- Loss is mean squared error in **normalized** joint space.
- RMSE ≈ √0.00698 ≈ **0.084 shoulder widths**.
- Useful for training curves; **not** a guarantee of correct ASL.
- Train≈0.005 vs val≈0.007 suggests mild generalization gap, not collapse.
