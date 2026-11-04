"""Train Model 3: Progressive Transformer text -> pose on packed How2Sign."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from src.pose_dataset import How2SignPoseDataset, build_text_vocab, pad_pose_batch
from src.progressive_transformer import ProgressiveTransformer, pose_mse_loss
from src.dataset import Vocab

ROOT = Path(__file__).resolve().parent
PACKED = ROOT / "Dataset" / "How2sign" / "packed"
CKPT = ROOT / "checkpoints" / "progressive_pose.pt"
META = ROOT / "checkpoints" / "progressive_pose_meta.json"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--max-frames", type=int, default=120)
    parser.add_argument("--limit-train", type=int, default=0, help="0 = all packed train")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--save-every", type=int, default=1)
    args = parser.parse_args()

    train_index = PACKED / "train_index.csv"
    val_index = PACKED / "val_index.csv"
    if not train_index.exists():
        raise FileNotFoundError(
            f"Missing {train_index}. Run scripts/pack_keypoints.py --split train first."
        )
    # Val index optional for smoke; create empty-safe path
    index_paths = [train_index]
    if val_index.exists():
        index_paths.append(val_index)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    vocab = build_text_vocab(index_paths)
    train_ds = How2SignPoseDataset(train_index, vocab, max_frames=args.max_frames)
    if args.limit_train > 0:
        train_ds = Subset(train_ds, list(range(min(args.limit_train, len(train_ds)))))
    print("train clips:", len(train_ds), "vocab:", len(vocab))

    pad_id = vocab.stoi[Vocab.PAD]
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=lambda b: pad_pose_batch(b, pad_id),
    )
    valid_loader = None
    if val_index.exists():
        valid_ds = How2SignPoseDataset(val_index, vocab, max_frames=args.max_frames)
        valid_loader = DataLoader(
            valid_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            collate_fn=lambda b: pad_pose_batch(b, pad_id),
        )
        print("val clips:", len(valid_ds))

    model_kwargs = {
        "d_model": args.d_model,
        "nhead": 8,
        "num_encoder_layers": args.layers,
        "num_decoder_layers": args.layers,
        "dim_feedforward": args.d_model * 2,
        "dropout": 0.1,
        "max_frames": args.max_frames,
    }
    model = ProgressiveTransformer(
        vocab_size=len(vocab),
        pad_id=pad_id,
        **model_kwargs,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    CKPT.parent.mkdir(parents=True, exist_ok=True)

    best_val = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        steps = 0
        for tokens, pose, lengths in train_loader:
            tokens = tokens.to(device)
            pose = pose.to(device)
            lengths = lengths.to(device)
            pred = model(tokens, pose, lengths)
            loss = pose_mse_loss(pred, pose, lengths)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss.item())
            steps += 1
        train_loss = total / max(steps, 1)

        val_loss = None
        if valid_loader is not None:
            val_loss = _eval(model, valid_loader, device)
            print(f"epoch {epoch} train_mse={train_loss:.6f} val_mse={val_loss:.6f}")
        else:
            print(f"epoch {epoch} train_mse={train_loss:.6f}")

        score = val_loss if val_loss is not None else train_loss
        if score <= best_val or epoch % args.save_every == 0:
            best_val = min(best_val, score)
            payload = {
                "model_state": model.state_dict(),
                "text_vocab": vocab.to_dict(),
                "model_kwargs": model_kwargs,
                "default_frames": min(80, args.max_frames),
                "best_val": best_val,
                "epoch": epoch,
            }
            torch.save(payload, CKPT)
            META.write_text(json.dumps({"best_val": best_val, "epoch": epoch}, indent=2), encoding="utf-8")
            print(f"saved {CKPT}")


@torch.no_grad()
def _eval(model, loader, device):
    model.eval()
    total = 0.0
    steps = 0
    for tokens, pose, lengths in loader:
        tokens = tokens.to(device)
        pose = pose.to(device)
        lengths = lengths.to(device)
        pred = model(tokens, pose, lengths)
        total += float(pose_mse_loss(pred, pose, lengths).item())
        steps += 1
    return total / max(steps, 1)


if __name__ == "__main__":
    main()
