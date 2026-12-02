"""Train Model 1: English -> gloss Transformer on template pairs."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.dataset import TextGlossDataset, Vocab, build_vocabularies, pad_batch, split_frame
from src.gloss_transformer import GlossTransformer
from src.template_data import write_pairs

ROOT = Path(__file__).resolve().parent
PAIRS = ROOT / "data" / "processed" / "template_pairs.csv"
CKPT = ROOT / "checkpoints" / "gloss_transformer.pt"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--d-model", type=int, default=192)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--rebuild-pairs", action="store_true", default=True)
    parser.add_argument("--no-rebuild-pairs", action="store_false", dest="rebuild_pairs")
    args = parser.parse_args()

    if args.rebuild_pairs:
        n = write_pairs(PAIRS)
        print(f"wrote {n} pairs -> {PAIRS}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    frame = pd.read_csv(PAIRS)
    source_vocab, target_vocab = build_vocabularies(frame)
    train_frame, valid_frame = split_frame(frame, 0.2, seed=42)
    print(
        f"split train={len(train_frame)} val={len(valid_frame)} "
        f"src_vocab={len(source_vocab)} tgt_vocab={len(target_vocab)}"
    )
    train_ds = TextGlossDataset(train_frame, source_vocab, target_vocab)
    valid_ds = TextGlossDataset(valid_frame, source_vocab, target_vocab)
    pad_id = source_vocab.stoi[Vocab.PAD]
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=lambda b: pad_batch(b, pad_id)
    )
    valid_loader = DataLoader(
        valid_ds, batch_size=args.batch_size, shuffle=False, collate_fn=lambda b: pad_batch(b, pad_id)
    )

    model_kwargs = {
        "d_model": args.d_model,
        "nhead": 8 if args.d_model % 8 == 0 else 6,
        "num_layers": args.layers,
        "dim_feedforward": args.d_model * 4,
        "dropout": args.dropout,
    }
    model = GlossTransformer(
        len(source_vocab),
        len(target_vocab),
        source_pad_id=pad_id,
        target_sos_id=source_vocab.stoi[Vocab.SOS],
        target_eos_id=source_vocab.stoi[Vocab.EOS],
        **model_kwargs,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loss_fn = nn.CrossEntropyLoss(ignore_index=pad_id, label_smoothing=args.label_smoothing)

    best_exact = -1
    bad_epochs = 0
    CKPT.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        steps = 0
        for source, _, target, _ in train_loader:
            source, target = source.to(device), target.to(device)
            logits = model(source, target)
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), target[:, 1:].reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss.item())
            steps += 1
        sched.step()

        exact = _exact_match(model, valid_loader, target_vocab, device)
        print(
            f"epoch {epoch} train_loss={total/max(steps,1):.4f} "
            f"val_exact={exact}/{len(valid_ds)} "
            f"({100.0 * exact / max(len(valid_ds), 1):.1f}%)"
        )
        if exact > best_exact:
            best_exact = exact
            bad_epochs = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "source_vocab": source_vocab.to_dict(),
                    "target_vocab": target_vocab.to_dict(),
                    "model_kwargs": model_kwargs,
                    "best_exact": best_exact,
                    "val_n": len(valid_ds),
                    "train_n": len(train_ds),
                    "pair_n": len(frame),
                },
                CKPT,
            )
            print(f"saved {CKPT} (best_exact={best_exact})")
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"early stop at epoch {epoch} (best_exact={best_exact}/{len(valid_ds)})")
                break

    print(f"done best_val_exact={best_exact}/{len(valid_ds)}")


@torch.no_grad()
def _exact_match(model, loader, target_vocab, device):
    model.eval()
    correct = 0
    for source, _, target, _ in loader:
        source = source.to(device)
        pred = model.generate(source)
        for row_pred, row_true in zip(pred, target):
            if target_vocab.decode(row_pred.tolist()) == target_vocab.decode(row_true.tolist()):
                correct += 1
    return correct


if __name__ == "__main__":
    main()
