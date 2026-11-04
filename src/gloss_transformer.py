"""English -> ASL gloss Transformer built from scratch (src/layers.py)."""

from __future__ import annotations

import math

import torch
from torch import nn

from src.layers import DecoderBlock, EncoderBlock, causal_mask


class GlossTransformer(nn.Module):
    def __init__(
        self,
        source_vocab_size,
        target_vocab_size,
        source_pad_id=0,
        target_sos_id=1,
        target_eos_id=2,
        d_model=256,
        nhead=8,
        num_layers=4,
        dim_feedforward=512,
        dropout=0.1,
        max_len=64,
    ):
        super().__init__()
        self.source_pad_id = source_pad_id
        self.target_sos_id = target_sos_id
        self.target_eos_id = target_eos_id
        self.d_model = d_model
        self.max_len = max_len

        self.src_emb = nn.Embedding(source_vocab_size, d_model, padding_idx=source_pad_id)
        self.tgt_emb = nn.Embedding(target_vocab_size, d_model, padding_idx=source_pad_id)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.encoder_layers = nn.ModuleList(
            [EncoderBlock(d_model, nhead, dim_feedforward, dropout) for _ in range(num_layers)]
        )
        self.decoder_layers = nn.ModuleList(
            [DecoderBlock(d_model, nhead, dim_feedforward, dropout) for _ in range(num_layers)]
        )
        self.out = nn.Linear(d_model, target_vocab_size)
        self._reset()

    def _reset(self):
        nn.init.normal_(self.src_emb.weight, std=0.02)
        nn.init.normal_(self.tgt_emb.weight, std=0.02)
        nn.init.normal_(self.pos_emb.weight, std=0.02)
        with torch.no_grad():
            self.src_emb.weight[self.source_pad_id].zero_()
            self.tgt_emb.weight[self.source_pad_id].zero_()

    def _embed(self, ids, emb):
        positions = torch.arange(ids.size(1), device=ids.device).unsqueeze(0)
        positions = positions.clamp(max=self.max_len - 1)
        return emb(ids) * math.sqrt(self.d_model) + self.pos_emb(positions)

    def encode(self, source):
        pad = source.eq(self.source_pad_id)
        x = self._embed(source, self.src_emb)
        for layer in self.encoder_layers:
            x = layer(x, key_padding_mask=pad)
        return x, pad

    def forward(self, source, target):
        memory, src_pad = self.encode(source)
        tgt_in = target[:, :-1]
        tgt_pad = tgt_in.eq(self.source_pad_id)
        y = self._embed(tgt_in, self.tgt_emb)
        mask = causal_mask(tgt_in.size(1), source.device)
        for layer in self.decoder_layers:
            y = layer(
                y,
                memory,
                tgt_mask=mask,
                tgt_key_padding_mask=tgt_pad,
                memory_key_padding_mask=src_pad,
            )
        return self.out(y)

    @torch.no_grad()
    def generate(self, source, max_len=32):
        self.eval()
        batch = source.size(0)
        device = source.device
        memory, src_pad = self.encode(source)
        ys = torch.full((batch, 1), self.target_sos_id, dtype=torch.long, device=device)
        finished = torch.zeros(batch, dtype=torch.bool, device=device)
        for _ in range(max_len):
            y = self._embed(ys, self.tgt_emb)
            mask = causal_mask(ys.size(1), device)
            for layer in self.decoder_layers:
                y = layer(y, memory, tgt_mask=mask, memory_key_padding_mask=src_pad)
            next_id = self.out(y[:, -1:]).argmax(dim=-1)
            ys = torch.cat([ys, next_id], dim=1)
            finished = finished | next_id.squeeze(1).eq(self.target_eos_id)
            if bool(finished.all()):
                break
        return ys
