"""From-scratch Transformer building blocks (no nn.Transformer*)."""

from __future__ import annotations

import math

import torch
from torch import nn


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, nhead, dropout=0.1):
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError("d_model must divide nhead")
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.q = nn.Linear(d_model, d_model)
        self.k = nn.Linear(d_model, d_model)
        self.v = nn.Linear(d_model, d_model)
        self.out = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value, key_padding_mask=None, attn_mask=None):
        # query/key/value: (B, T, D); key_padding_mask True = ignore
        batch, t_q, _ = query.shape
        t_k = key.size(1)

        def split(x):
            x = x.view(batch, -1, self.nhead, self.head_dim).transpose(1, 2)
            return x

        q = split(self.q(query))
        k = split(self.k(key))
        v = split(self.v(value))
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if attn_mask is not None:
            scores = scores + attn_mask
        if key_padding_mask is not None:
            scores = scores.masked_fill(key_padding_mask[:, None, None, :], float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        # Avoid nan_to_num here: it exports IsInf/IsNaN/Where/Equal that Qubee rejects.
        # Causal masks use large finite negatives (see causal_mask) so softmax stays finite.
        weights = self.dropout(weights)
        mixed = torch.matmul(weights, v)
        mixed = mixed.transpose(1, 2).contiguous().view(batch, t_q, self.nhead * self.head_dim)
        return self.out(mixed)


class FeedForward(nn.Module):
    def __init__(self, d_model, dim_feedforward, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class EncoderBlock(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, nhead, dropout)
        self.ff = FeedForward(d_model, dim_feedforward, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, key_padding_mask=None):
        h = self.self_attn(x, x, x, key_padding_mask=key_padding_mask)
        x = self.norm1(x + self.dropout(h))
        x = self.norm2(x + self.ff(x))
        return x


class DecoderBlock(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, nhead, dropout)
        self.cross_attn = MultiHeadAttention(d_model, nhead, dropout)
        self.ff = FeedForward(d_model, dim_feedforward, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, memory, tgt_mask=None, tgt_key_padding_mask=None, memory_key_padding_mask=None):
        h = self.self_attn(
            x, x, x, key_padding_mask=tgt_key_padding_mask, attn_mask=tgt_mask
        )
        x = self.norm1(x + self.dropout(h))
        h = self.cross_attn(x, memory, memory, key_padding_mask=memory_key_padding_mask)
        x = self.norm2(x + self.dropout(h))
        x = self.norm3(x + self.ff(x))
        return x


def causal_mask(size, device, fill: float = -1e4):
    # (1, 1, T, T) additive mask: future = large negative (finite for NPU/ONNX)
    mask = torch.triu(torch.ones(size, size, device=device), diagonal=1).bool()
    additive = torch.zeros(size, size, device=device)
    additive = additive.masked_fill(mask, float(fill))
    return additive.unsqueeze(0).unsqueeze(0)
