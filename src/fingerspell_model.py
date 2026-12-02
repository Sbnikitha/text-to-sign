"""Model 2: character → full-body pose with fingerspelled right hand (from scratch)."""

from __future__ import annotations

import torch
from torch import nn

from src.pose_io import NUM_POINTS


class FingerspellDecoder(nn.Module):
    """Embed a character id and decode a full 137-point pose."""

    def __init__(self, num_chars=36, d_model=128, hidden=256):
        super().__init__()
        self.emb = nn.Embedding(num_chars, d_model)
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, NUM_POINTS * 2),
        )
        nn.init.normal_(self.emb.weight, std=0.02)

    def forward(self, char_ids):
        # char_ids: (B,)
        h = self.emb(char_ids)
        flat = self.net(h)
        return flat.view(char_ids.size(0), NUM_POINTS, 2)

    @torch.no_grad()
    def generate_sequence(self, char_ids, hold_frames=6, gap_frames=2):
        """char_ids: list[int] → (T, 137, 2) numpy-ready tensor on same device."""
        self.eval()
        if not char_ids:
            char_ids = [0]
        device = next(self.parameters()).device
        ids = torch.tensor(char_ids, dtype=torch.long, device=device)
        poses = self.forward(ids)
        chunks = []
        for i in range(poses.size(0)):
            hold = poses[i : i + 1].repeat(hold_frames, 1, 1)
            chunks.append(hold)
            if gap_frames and i < poses.size(0) - 1:
                chunks.append(poses[i : i + 1].repeat(gap_frames, 1, 1))
        return torch.cat(chunks, dim=0)
