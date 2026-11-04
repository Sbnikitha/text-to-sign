"""Progressive Transformer text -> 137-point pose, from scratch (src/layers.py).

Saunders / Camgöz / Bowden style: a counter drives each next frame.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from src.layers import DecoderBlock, EncoderBlock, causal_mask
from src.pose_io import NUM_POINTS


class ProgressiveTransformer(nn.Module):
    def __init__(
        self,
        vocab_size,
        pad_id=0,
        d_model=256,
        nhead=8,
        num_encoder_layers=3,
        num_decoder_layers=3,
        dim_feedforward=512,
        dropout=0.1,
        max_frames=200,
        pose_dim=None,
    ):
        super().__init__()
        self.pad_id = pad_id
        self.d_model = d_model
        self.max_frames = max_frames
        self.pose_dim = pose_dim or (NUM_POINTS * 2)

        self.token_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos_emb = nn.Embedding(512, d_model)
        self.counter_emb = nn.Embedding(max_frames + 1, d_model)
        self.pose_proj = nn.Linear(self.pose_dim, d_model)
        self.encoder_layers = nn.ModuleList(
            [
                EncoderBlock(d_model, nhead, dim_feedforward, dropout)
                for _ in range(num_encoder_layers)
            ]
        )
        self.decoder_layers = nn.ModuleList(
            [
                DecoderBlock(d_model, nhead, dim_feedforward, dropout)
                for _ in range(num_decoder_layers)
            ]
        )
        self.out = nn.Linear(d_model, self.pose_dim)
        self._reset()

    def _reset(self):
        nn.init.normal_(self.token_emb.weight, std=0.02)
        if self.pad_id is not None:
            with torch.no_grad():
                self.token_emb.weight[self.pad_id].zero_()
        nn.init.normal_(self.pos_emb.weight, std=0.02)
        nn.init.normal_(self.counter_emb.weight, std=0.02)

    def encode(self, tokens):
        mask = tokens.eq(self.pad_id)
        positions = torch.arange(tokens.size(1), device=tokens.device).unsqueeze(0)
        positions = positions.clamp(max=self.pos_emb.num_embeddings - 1)
        x = self.token_emb(tokens) * math.sqrt(self.d_model) + self.pos_emb(positions)
        for layer in self.encoder_layers:
            x = layer(x, key_padding_mask=mask)
        return x, mask

    def forward(self, tokens, pose, pose_lengths):
        memory, memory_pad = self.encode(tokens)
        batch, frames, points, coords = pose.shape
        flat = pose.reshape(batch, frames, points * coords)
        zeros = torch.zeros(batch, 1, self.pose_dim, device=pose.device, dtype=pose.dtype)
        shifted = torch.cat([zeros, flat[:, :-1]], dim=1)
        counters = torch.arange(frames, device=pose.device).unsqueeze(0).expand(batch, -1)
        counters = counters.clamp(max=self.max_frames)
        tgt = self.pose_proj(shifted) + self.counter_emb(counters)
        mask = causal_mask(frames, pose.device)
        pose_pad = _lengths_to_mask(pose_lengths, frames)
        for layer in self.decoder_layers:
            tgt = layer(
                tgt,
                memory,
                tgt_mask=mask,
                tgt_key_padding_mask=pose_pad,
                memory_key_padding_mask=memory_pad,
            )
        pred = self.out(tgt).reshape(batch, frames, points, coords)
        return pred

    @torch.no_grad()
    def generate(self, tokens, num_frames=80):
        self.eval()
        memory, memory_pad = self.encode(tokens)
        batch = tokens.size(0)
        device = tokens.device
        frames = min(int(num_frames), self.max_frames)
        current = torch.zeros(batch, 1, self.pose_dim, device=device)
        outputs = []
        for t in range(frames):
            counters = torch.arange(t + 1, device=device).unsqueeze(0).expand(batch, -1)
            counters = counters.clamp(max=self.max_frames)
            tgt = self.pose_proj(current) + self.counter_emb(counters)
            mask = causal_mask(t + 1, device)
            y = tgt
            for layer in self.decoder_layers:
                y = layer(y, memory, tgt_mask=mask, memory_key_padding_mask=memory_pad)
            step = self.out(y[:, -1:])
            outputs.append(step)
            current = torch.cat([current, step], dim=1)
        flat = torch.cat(outputs, dim=1)
        return flat.reshape(batch, frames, NUM_POINTS, 2)


def pose_mse_loss(pred, target, lengths):
    batch, frames, points, coords = pred.shape
    mask = ~_lengths_to_mask(lengths, frames)
    mask = mask[:, :, None, None]
    diff = (pred - target) ** 2
    denom = mask.sum().clamp(min=1.0) * points * coords
    return (diff * mask).sum() / denom


def _lengths_to_mask(lengths, max_len):
    device = lengths.device
    arange = torch.arange(max_len, device=device).unsqueeze(0)
    return arange >= lengths.unsqueeze(1)
