"""Residual multi-scale convolutional encoder with an attentive GRU decoder.

The encoder keeps the full token length for attention, and also runs a
stride-2 branch that looks at a coarser scale. Those two scales are added
back onto the block input, which is the residual path. The decoder is still
one GRU step per gloss token.
"""

import torch
from torch import nn
from torch.nn import functional as F


class ResidualMultiScaleBlock(nn.Module):
    """One residual block with a stride-1 path and a stride-2 path.

    The stride-2 path downsamples, then a transposed convolution restores the
    original length so the residual add lines up with every token.
    """

    def __init__(self, channels):
        super().__init__()
        groups = 8 if channels % 8 == 0 else 1
        self.norm = nn.GroupNorm(groups, channels)
        self.local = nn.Conv1d(channels, channels, kernel_size=3, stride=1, padding=1)
        self.down = nn.Conv1d(channels, channels, kernel_size=3, stride=2, padding=1)
        self.up = nn.ConvTranspose1d(
            channels, channels, kernel_size=3, stride=2, padding=1, output_padding=1
        )
        self.mix = nn.Conv1d(channels * 2, channels, kernel_size=1)
        nn.init.zeros_(self.mix.weight)
        nn.init.zeros_(self.mix.bias)

    def forward(self, features):
        normalized = self.norm(features)
        local = F.gelu(self.local(normalized))
        coarse = F.gelu(self.down(normalized))
        restored = self._match_length(self.up(coarse), features.size(-1))
        mixed = self.mix(torch.cat((local, restored), dim=1))
        return features + mixed

    @staticmethod
    def _match_length(tensor, length):
        current = tensor.size(-1)
        if current == length:
            return tensor
        if current > length:
            return tensor[..., :length]
        return F.pad(tensor, (0, length - current))


class Encoder(nn.Module):
    def __init__(self, vocab_size, embedding_size, hidden_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_size, padding_idx=0)
        self.project = nn.Conv1d(embedding_size, hidden_size, kernel_size=1)
        self.scale1 = ResidualMultiScaleBlock(hidden_size)
        self.scale2 = ResidualMultiScaleBlock(hidden_size)
        # Starts near zero so the GRU reads each word before the conv branch opens.
        self.scale_gate = nn.Parameter(torch.tensor(-4.0))
        self.gru = nn.GRU(hidden_size, hidden_size, batch_first=True)

    def forward(self, source, lengths):
        embedded = self.embedding(source)
        positions = torch.arange(source.size(1), device=source.device).unsqueeze(0)
        pad_mask = positions >= lengths.to(source.device).unsqueeze(1)
        embedded = embedded.masked_fill(pad_mask.unsqueeze(-1), 0.0)

        tokens = self.project(embedded.transpose(1, 2))
        mixed = self.scale2(self.scale1(tokens))
        gate = torch.sigmoid(self.scale_gate)
        features = (tokens + gate * (mixed - tokens)).transpose(1, 2)

        packed = nn.utils.rnn.pack_padded_sequence(
            features, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        packed_outputs, hidden = self.gru(packed)
        outputs, _ = nn.utils.rnn.pad_packed_sequence(packed_outputs, batch_first=True)
        return outputs, hidden


class Attention(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.energy = nn.Linear(hidden_size * 2, hidden_size)
        self.score = nn.Linear(hidden_size, 1, bias=False)

    def forward(self, hidden, encoder_outputs, mask):
        sequence_length = encoder_outputs.size(1)
        hidden_steps = hidden.unsqueeze(1).expand(-1, sequence_length, -1)
        energy = torch.tanh(self.energy(torch.cat((hidden_steps, encoder_outputs), dim=2)))
        scores = self.score(energy).squeeze(2)
        scores = scores.masked_fill(mask, float("-inf"))
        weights = torch.softmax(scores, dim=1)
        context = torch.bmm(weights.unsqueeze(1), encoder_outputs).squeeze(1)
        return context


class Decoder(nn.Module):
    def __init__(self, vocab_size, embedding_size, hidden_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_size)
        self.attention = Attention(hidden_size)
        self.gru = nn.GRU(embedding_size + hidden_size, hidden_size, batch_first=True)
        self.output = nn.Linear(hidden_size * 2, vocab_size)

    def forward(self, token, hidden, encoder_outputs, mask):
        embedded = self.embedding(token).unsqueeze(1)
        context = self.attention(hidden.squeeze(0), encoder_outputs, mask)
        gru_input = torch.cat((embedded, context.unsqueeze(1)), dim=2)
        gru_output, hidden = self.gru(gru_input, hidden)
        logits = self.output(torch.cat((gru_output.squeeze(1), context), dim=1))
        return logits, hidden


class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder, source_pad_id, target_sos_id):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.source_pad_id = source_pad_id
        self.target_sos_id = target_sos_id

    def encode(self, source):
        lengths = (source != self.source_pad_id).sum(dim=1).clamp(min=1)
        encoder_outputs, hidden = self.encoder(source, lengths)
        mask = source.eq(self.source_pad_id)
        return encoder_outputs, hidden, mask

    def forward(self, source, target, teacher_forcing_ratio=0.5):
        batch_size, target_length = target.shape
        vocab_size = self.decoder.output.out_features
        outputs = source.new_zeros((batch_size, target_length, vocab_size), dtype=torch.float)
        encoder_outputs, hidden, mask = self.encode(source)
        input_token = target[:, 0]

        for step in range(target_length):
            logits, hidden = self.decoder(input_token, hidden, encoder_outputs, mask)
            outputs[:, step] = logits
            if step + 1 >= target_length:
                break
            use_gold = step == 0 or torch.rand(1, device=source.device).item() < teacher_forcing_ratio
            if use_gold:
                input_token = target[:, step]
            else:
                input_token = logits.argmax(dim=1)
        return outputs


def greedy_decode(model, source, sos_id, eos_id, max_length=20):
    """Decode one gloss sequence per source row, including the EOS id."""
    encoder_outputs, hidden, mask = model.encode(source)
    input_token = torch.full((source.size(0),), sos_id, dtype=torch.long, device=source.device)
    predictions = []
    finished = torch.zeros(source.size(0), dtype=torch.bool, device=source.device)

    for _ in range(max_length):
        logits, hidden = model.decoder(input_token, hidden, encoder_outputs, mask)
        input_token = logits.argmax(dim=1)
        input_token = torch.where(finished, torch.full_like(input_token, eos_id), input_token)
        predictions.append(input_token)
        finished = finished | input_token.eq(eos_id)
        if bool(finished.all()):
            break

    return torch.stack(predictions, dim=1)
