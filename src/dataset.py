"""Vocabularies, splits, and padded batches for the gloss notebook."""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.text_rules import normalize_text


class Vocab:
    """Word-to-id map with the special tokens the notebook expects."""

    PAD = "<pad>"
    SOS = "<sos>"
    EOS = "<eos>"
    UNK = "<unk>"

    def __init__(self, tokens):
        specials = [self.PAD, self.SOS, self.EOS, self.UNK]
        self.itos = specials + sorted(set(tokens))
        self.stoi = {token: index for index, token in enumerate(self.itos)}

    def __len__(self):
        return len(self.itos)

    def to_dict(self):
        return {"itos": list(self.itos)}

    def decode(self, ids):
        tokens = []
        for index in ids:
            token = self.itos[int(index)]
            if token == self.EOS:
                break
            if token in (self.PAD, self.SOS, self.UNK):
                continue
            tokens.append(token)
        return tokens


class TextGlossDataset(Dataset):
    """One English sentence and its ASL gloss, both wrapped with SOS and EOS."""

    def __init__(self, frame, source_vocab, target_vocab):
        self.frame = frame.reset_index(drop=True)
        self.source_vocab = source_vocab
        self.target_vocab = target_vocab

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        words = normalize_text(row["text"]).split()
        gloss = str(row["gloss"]).split()
        source = _encode(words, self.source_vocab)
        target = _encode(gloss, self.target_vocab)
        return source, target


def build_vocabularies(frame):
    """Build the English vocab and the ASL gloss vocab from the full table."""
    source_tokens = []
    target_tokens = []
    for _, row in frame.iterrows():
        source_tokens.extend(normalize_text(row["text"]).split())
        target_tokens.extend(str(row["gloss"]).split())
    return Vocab(source_tokens), Vocab(target_tokens)


def split_frame(frame, validation_fraction=0.2, seed=42, stratify_col="template"):
    """Hold out a validation slice, stratified by template when available."""
    rng = np.random.default_rng(seed)
    if stratify_col not in frame.columns:
        order = rng.permutation(len(frame))
        cut = int(len(frame) * (1.0 - validation_fraction))
        train_frame = frame.iloc[order[:cut]].reset_index(drop=True)
        valid_frame = frame.iloc[order[cut:]].reset_index(drop=True)
        return train_frame, valid_frame

    train_parts = []
    valid_parts = []
    for _, group in frame.groupby(stratify_col, sort=False):
        order = rng.permutation(len(group))
        shuffled = group.iloc[order]
        if len(shuffled) == 1:
            train_parts.append(shuffled)
            continue
        n_valid = max(1, int(round(len(shuffled) * validation_fraction)))
        n_valid = min(n_valid, len(shuffled) - 1)
        valid_parts.append(shuffled.iloc[:n_valid])
        train_parts.append(shuffled.iloc[n_valid:])

    train_frame = (
        pd.concat(train_parts, ignore_index=True)
        .sample(frac=1.0, random_state=seed)
        .reset_index(drop=True)
        if train_parts
        else frame.iloc[0:0]
    )
    valid_frame = (
        pd.concat(valid_parts, ignore_index=True)
        .sample(frac=1.0, random_state=seed)
        .reset_index(drop=True)
        if valid_parts
        else frame.iloc[0:0]
    )
    return train_frame, valid_frame


def pad_batch(batch, pad_id):
    """Pad a list of (source, target) id lists into batch tensors."""
    sources, targets = zip(*batch)
    source_lengths = torch.tensor([len(item) for item in sources], dtype=torch.long)
    target_lengths = torch.tensor([len(item) for item in targets], dtype=torch.long)
    source_batch = _pad(sources, pad_id)
    target_batch = _pad(targets, pad_id)
    return source_batch, source_lengths, target_batch, target_lengths


def _encode(tokens, vocab):
    ids = [vocab.stoi[vocab.SOS]]
    unk = vocab.stoi[vocab.UNK]
    ids.extend(vocab.stoi.get(token, unk) for token in tokens)
    ids.append(vocab.stoi[vocab.EOS])
    return ids


def _pad(sequences, pad_id):
    width = max(len(sequence) for sequence in sequences)
    padded = torch.full((len(sequences), width), pad_id, dtype=torch.long)
    for row, sequence in enumerate(sequences):
        padded[row, : len(sequence)] = torch.tensor(sequence, dtype=torch.long)
    return padded
