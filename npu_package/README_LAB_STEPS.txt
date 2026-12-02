LIPSIGN — NPU PACKAGE (same steps as Lab2 DL / DATA-255)
=========================================================

Lab2 DL did this for SRNet. We do the same for LipSign neural models.
Primary NPU model (CNN like SRNet): pose_to_rgb
Also included (transformers — may need host loop / may hit unsupported ops):
  gloss_one_step, pose_encode, pose_one_step

=========================================================
WHAT WAS ALREADY DONE ON THIS SYSTEM (home / research PC)
=========================================================
  [DONE] Trained LipSign models (checkpoints/)
  [DONE] Exported ONNX for each model (models/*.onnx)
  [DONE] Built this lab package (ONNX + calib + compile + evaluate stubs + wheels)
  [NOT DONE HERE] Docker qbcompiler → .mxq   (needs lab PC + Docker)
  [NOT DONE HERE] maccel NPU eval            (needs Mobilint NPU on lab PC)

=========================================================
WHAT HAPPENS NEXT (lab computer — same as Lab2)
=========================================================

1. Copy this folder's CONTENTS to:

   C:\NPU_Projects

2. Confirm Docker Desktop is running.

3. Open Windows Command Prompt and run:

   docker run -it --name qb_compiler_container ^
     -v C:/NPU_Projects:/NPU_Projects ^
     mobilint/qbcompiler:0.12-cpu-ubuntu22.04 /bin/bash

4. Inside Docker, run:

   pip install /NPU_Projects/qubee-0.12.0.0+aries2-py3-none-any.whl
   pip install numpy
   python /NPU_Projects/compile_mxq.py --model pose_to_rgb
   # optional later:
   # python /NPU_Projects/compile_mxq.py --model all

5. Confirm "Compilation successful" and that this file exists:

   C:\NPU_Projects\pose_to_rgb.mxq

6. Exit Docker:

   exit

7. Back in Windows Command Prompt, use Python 3.12:

   python -m pip install "C:\NPU_Projects\maccel-0.30.1-cp312-cp312-win_amd64.whl"
   python -m pip install numpy pillow
   python C:\NPU_Projects\evaluate_npu.py --model pose_to_rgb

8. Save for the professor:

   Mean latency: X.XXX ms
   Max abs error vs ORT (or Torch): ...
   (CSV written under C:\NPU_Projects\reports\)

Notes (same rules as Lab2)
--------------------------
- Docker is ONLY for compiling ONNX → MXQ (qubee).
- NPU inference runs in Windows, OUTSIDE Docker (maccel).
- Calibration uses real float32 samples, NOT use_random_calib.
- Use inference_scheme="single" + default maccel.Model(path) (Lab3 lesson).
- pose_to_rgb is the fair Lab2 analog (Conv UNet, image tensors).
- Gloss/pose transformers are autoregressive: NPU runs ONE step; host loops.

Model interfaces
----------------
  pose_to_rgb.onnx
    ONNX input:  pose_ref   NCHW float32 [1, 6, 256, 256]
    ONNX output: rgb        NCHW float32 [1, 3, 256, 256]
    Calib:       200 HWC float32 [256, 256, 6]

  gloss_one_step / pose_encode / pose_one_step
    Fixed-shape one-step graphs (see models/*.meta.json)
    May fail Qubee if transformers/attention ops unsupported — try after pose_to_rgb.
