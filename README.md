# text to sign

English sentence -> gloss (optional) -> Progressive Transformer pose -> skeleton avatar video.

**Complete implementation and detailed architecture:** [`ARCHITECTURE.md`](ARCHITECTURE.md).

Open `text-to-sign-architecture.html` for the four-model plan overview. How2Sign counts: 31,128 train / 1,741 val / 2,322 test.

## What runs today

| Step | Command |
| --- | --- |
| Overnight (download + train + sample) | `python run_overnight.py` |
| Download CSVs + keypoints | `python scripts/download_how2sign.py --what val` then `--what train` |
| Pack OpenPose JSON to npy | `python scripts/pack_keypoints.py --split val` |
| Train gloss Transformer | `python train_gloss.py` |
| Train pose model | `python train_pose.py --limit-train 100 --epochs 15` |
| Generate skeleton video | `python generate_pipeline.py "The meeting is easy."` |

Old retrieval baseline (copies a real How2Sign val clip): `python generate_sign.py`

Generated motion is research output, not reviewed ASL. Photoreal RGB synthesis is not in this pass.

## Layout

- `src/progressive_transformer.py` — Model 3 text to 137-point pose
- `src/gloss_transformer.py` — Model 1 English to gloss
- `src/fingerspell.py` — Model 2 procedural letters
- `src/avatar.py` — Model 4 skeleton drawer
- `src/pipeline.py` — end-to-end glue
- `Dataset/How2sign/` — CSVs and keypoints (large files stay local)
