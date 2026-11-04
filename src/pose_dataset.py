"""How2Sign packed pose dataset for Progressive Transformer training."""

from __future__ import annotations

import csv
import re
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from src.dataset import Vocab
from src.pose_io import NUM_POINTS

ROOT = Path(__file__).resolve().parents[1]


def tokenize(text: str):
    return re.findall(r"[a-z0-9']+", text.lower())


class How2SignPoseDataset(Dataset):
    def __init__(self, index_csv, vocab, max_frames=160, max_tokens=48):
        self.vocab = vocab
        self.max_frames = max_frames
        self.max_tokens = max_tokens
        self.rows = []
        with Path(index_csv).open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                path = ROOT / row["path"]
                if path.exists():
                    self.rows.append(
                        {
                            "sentence": row["sentence"],
                            "path": path,
                            "frames": int(row["frames"]),
                        }
                    )
        if not self.rows:
            raise FileNotFoundError(f"No packed poses listed in {index_csv}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        pose = np.load(row["path"]).astype(np.float32)
        if pose.ndim != 3 or pose.shape[1] != NUM_POINTS:
            raise ValueError(f"Bad pose shape {pose.shape} in {row['path']}")
        if pose.shape[0] > self.max_frames:
            # Uniform subsample to max_frames
            idx = np.linspace(0, pose.shape[0] - 1, self.max_frames).astype(np.int64)
            pose = pose[idx]
        tokens = tokenize(row["sentence"])[: self.max_tokens]
        ids = _encode(tokens, self.vocab)
        return {
            "tokens": torch.tensor(ids, dtype=torch.long),
            "pose": torch.from_numpy(pose),
            "pose_length": pose.shape[0],
            "sentence": row["sentence"],
        }


def build_text_vocab(index_paths):
    tokens = []
    for path in index_paths:
        with Path(path).open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                tokens.extend(tokenize(row["sentence"]))
    return Vocab(tokens)


def pad_pose_batch(batch, pad_id=0):
    tokens = [item["tokens"] for item in batch]
    poses = [item["pose"] for item in batch]
    lengths = torch.tensor([item["pose_length"] for item in batch], dtype=torch.long)
    max_t = max(t.numel() for t in tokens)
    max_f = int(lengths.max().item())
    token_batch = torch.full((len(batch), max_t), pad_id, dtype=torch.long)
    pose_batch = torch.zeros(len(batch), max_f, NUM_POINTS, 2, dtype=torch.float32)
    for i, (tok, pose) in enumerate(zip(tokens, poses)):
        token_batch[i, : tok.numel()] = tok
        pose_batch[i, : pose.shape[0]] = pose
    return token_batch, pose_batch, lengths


def _encode(tokens, vocab):
    ids = [vocab.stoi[vocab.SOS]]
    unk = vocab.stoi[vocab.UNK]
    ids.extend(vocab.stoi.get(token, unk) for token in tokens)
    ids.append(vocab.stoi[vocab.EOS])
    return ids
