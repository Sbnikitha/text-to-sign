"""ONNX-friendly fixed-shape wrappers for Mobilint NPU export.

Qubee 0.12 issues we avoid:
  - Equal (from .eq / pad masks)
  - Erf (GELU) — swapped to ReLU at export
  - Gather with float indices — do NOT clamp/arange in-graph;
    register fixed int64 position / counter buffers
"""

from __future__ import annotations

import math

import torch
from torch import nn

from src.layers import causal_mask


def _float_causal(size: int) -> torch.Tensor:
    return causal_mask(size, torch.device("cpu")).contiguous()


class PoseToRGBOnnx(nn.Module):
    def __init__(self, G: nn.Module):
        super().__init__()
        self.G = G

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.G(x)


class GlossOneStep(nn.Module):
    """(source int64, ys int64) -> logits. Fixed src_len / ys_len."""

    def __init__(self, model: nn.Module, src_len: int = 32, ys_len: int = 8):
        super().__init__()
        self.model = model
        self.register_buffer("tgt_mask", _float_causal(ys_len), persistent=False)
        # Fixed int64 positions — no arange/Clip in ONNX (Qubee Gather needs int index)
        max_pos = int(model.pos_emb.num_embeddings) - 1
        src_pos = torch.arange(src_len, dtype=torch.long).clamp(max=max_pos)
        ys_pos = torch.arange(ys_len, dtype=torch.long).clamp(max=max_pos)
        self.register_buffer("src_pos", src_pos.view(1, src_len), persistent=False)
        self.register_buffer("ys_pos", ys_pos.view(1, ys_len), persistent=False)
        self.scale = math.sqrt(model.d_model)

    def _emb(self, ids: torch.Tensor, emb: nn.Embedding, pos: torch.Tensor) -> torch.Tensor:
        return emb(ids) * self.scale + self.model.pos_emb(pos)

    def forward(self, source: torch.Tensor, ys: torch.Tensor) -> torch.Tensor:
        x = self._emb(source, self.model.src_emb, self.src_pos)
        for layer in self.model.encoder_layers:
            x = layer(x, key_padding_mask=None)
        memory = x
        y = self._emb(ys, self.model.tgt_emb, self.ys_pos)
        for layer in self.model.decoder_layers:
            y = layer(y, memory, tgt_mask=self.tgt_mask, memory_key_padding_mask=None)
        return self.model.out(y[:, -1, :])


class PoseEncode(nn.Module):
    """tokens int64 -> memory float. Fixed tok_len."""

    def __init__(self, model: nn.Module, tok_len: int = 48):
        super().__init__()
        self.model = model
        max_pos = int(model.pos_emb.num_embeddings) - 1
        pos = torch.arange(tok_len, dtype=torch.long).clamp(max=max_pos)
        self.register_buffer("pos", pos.view(1, tok_len), persistent=False)
        self.scale = math.sqrt(model.d_model)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.model.token_emb(tokens) * self.scale + self.model.pos_emb(self.pos)
        for layer in self.model.encoder_layers:
            x = layer(x, key_padding_mask=None)
        return x


class PoseOneStep(nn.Module):
    """memory float + history float -> next_pose. Fixed hist."""

    def __init__(self, model: nn.Module, hist: int = 16):
        super().__init__()
        self.model = model
        self.pose_dim = model.pose_dim
        self.register_buffer("tgt_mask", _float_causal(hist), persistent=False)
        counters = torch.arange(hist, dtype=torch.long).clamp(max=model.max_frames)
        self.register_buffer("counters", counters.view(1, hist), persistent=False)

    def forward(self, memory: torch.Tensor, history: torch.Tensor) -> torch.Tensor:
        cemb = self.model.counter_emb(self.counters)
        tgt = self.model.pose_proj(history) + cemb
        y = tgt
        for layer in self.model.decoder_layers:
            y = layer(y, memory, tgt_mask=self.tgt_mask, memory_key_padding_mask=None)
        return self.model.out(y[:, -1, :])
