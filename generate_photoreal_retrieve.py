"""One-person photoreal via pose NN retrieval — full-res, sharp-hand aware."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
INDEX = ROOT / "assets" / "signer" / "pose_index.npz"
OUT = ROOT / "outputs"

from src.pose_io import BODY, FACE, HAND  # noqa: E402


def _hand_weighted(pose_frame: np.ndarray) -> np.ndarray:
    flat = np.nan_to_num(pose_frame.astype(np.float32), nan=0.0)
    w = np.ones((pose_frame.shape[0],), dtype=np.float32)
    for i in (4, 7):
        if i < BODY:
            w[i] = 3.0
    left0 = BODY + FACE
    right0 = BODY + FACE + HAND
    w[left0 : left0 + HAND] = 4.0
    w[right0 : right0 + HAND] = 4.0
    w[BODY : BODY + FACE] = 0.25
    return (pose_frame * w[:, None]).reshape(-1).astype(np.float32)


def _load_index():
    data = np.load(INDEX, allow_pickle=False)
    feats = data["feats"]
    sharp = data["sharp"] if "sharp" in data.files else np.ones(len(feats), dtype=np.float32)
    meta = json.loads(str(data["meta"]))
    norms = np.linalg.norm(feats, axis=1, keepdims=True) + 1e-6
    feats = feats / norms
    # normalize sharpness 0..1
    s = (sharp - sharp.min()) / (sharp.max() - sharp.min() + 1e-6)
    return feats, s.astype(np.float32), meta


def _read_frame_exact(video: Path, t: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(t, 0))
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise RuntimeError(f"failed read {video} t={t}")
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    # Mild unsharp on full frame helps hand edges without inventing structure
    blur = cv2.GaussianBlur(rgb, (0, 0), 1.2)
    sharp = cv2.addWeighted(rgb, 1.45, blur, -0.45, 0)
    return np.clip(sharp, 0, 255).astype(np.uint8)


def retrieve_frames(pose: np.ndarray, temporal_blend: float = 0.35):
    """Map a pose sequence to sharp full-res RGB frames of the locked signer.

    Each frame is a REAL How2Sign video frame of the same person, chosen by
    nearest pose (hands weighted). Light temporal blend reduces flicker.
    """
    if not INDEX.exists():
        raise FileNotFoundError(f"Missing {INDEX}. Run scripts/build_signer_pose_index.py")
    feats, sharp, meta = _load_index()
    frames = []
    last_i = 0
    prev = None
    alpha = float(np.clip(temporal_blend, 0.0, 0.7))
    for t in range(pose.shape[0]):
        q = _hand_weighted(pose[t])
        q = q / (np.linalg.norm(q) + 1e-6)
        sims = feats @ q
        # Prefer nearby index entries for temporal continuity, but allow
        # global search when local match is weak (FS / unusual poses).
        if t > 0:
            window = np.arange(max(0, last_i - 80), min(len(sims), last_i + 81))
            local = np.full_like(sims, -1e9)
            local[window] = sims[window]
            best_local = float(local.max()) if local.size else -1e9
            best_global = float(sims.max())
            cand_sims = local if best_local >= best_global - 0.08 else sims
        else:
            cand_sims = sims
        k = min(16, len(cand_sims))
        topk = np.argpartition(-cand_sims, k - 1)[:k]
        scores = cand_sims[topk] + 0.18 * sharp[topk]
        # Prefer staying near last pick when scores are close (less jump-cut)
        if t > 0:
            dist = np.abs(topk.astype(np.float32) - float(last_i))
            scores = scores - 0.002 * dist
        i = int(topk[int(np.argmax(scores))])
        last_i = i
        m = meta[i]
        rgb = _read_frame_exact(Path(m["video"]), int(m["t"]))
        if prev is not None and alpha > 0 and prev.shape == rgb.shape:
            rgb = (
                alpha * prev.astype(np.float32) + (1.0 - alpha) * rgb.astype(np.float32)
            ).clip(0, 255).astype(np.uint8)
        prev = rgb
        frames.append(rgb)
    return frames


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sentence", nargs="?", default="The meeting is easy.")
    parser.add_argument("--output", default="")
    parser.add_argument("--frames", type=int, default=64)
    parser.add_argument("--from-pose", default="")
    parser.add_argument("--fps", type=int, default=24)
    args = parser.parse_args()

    if args.from_pose:
        pose = np.load(args.from_pose).astype(np.float32)
        if args.frames > 0 and pose.shape[0] > args.frames:
            idxs = np.linspace(0, pose.shape[0] - 1, args.frames).astype(int)
            pose = pose[idxs]
    else:
        from src.dataset import Vocab
        from src.pipeline import build_pipeline
        from src.pose_dataset import tokenize

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        pipe = build_pipeline(device=device)
        ids = [pipe.text_vocab.stoi[Vocab.SOS]]
        unk = pipe.text_vocab.stoi[Vocab.UNK]
        ids.extend(pipe.text_vocab.stoi.get(t, unk) for t in tokenize(args.sentence))
        ids.append(pipe.text_vocab.stoi[Vocab.EOS])
        batch = torch.tensor([ids], dtype=torch.long, device=device)
        pose = pipe.pose_model.generate(batch, num_frames=args.frames)[0].cpu().numpy()

    frames = retrieve_frames(pose)
    destination = Path(args.output) if args.output else OUT / "photoreal_one_person.mp4"
    from src.video_io import write_mp4

    mp4, gif = write_mp4(destination, frames, fps=args.fps, scale=None)
    print("mode: retrieval one-person sharp-hands")
    print("frame shape:", frames[0].shape)
    print("frames:", len(frames))
    print("video:", mp4)
    print("gif:", gif)


if __name__ == "__main__":
    main()
