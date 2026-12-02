"""Evaluate gloss, pose, photoreal: accuracy / precision-recall / overfitting gaps."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.dataset import TextGlossDataset, Vocab, build_vocabularies, pad_batch, split_frame  # noqa: E402
from src.gloss_transformer import GlossTransformer  # noqa: E402
from src.pose_dataset import How2SignPoseDataset, pad_pose_batch  # noqa: E402
from src.progressive_transformer import ProgressiveTransformer, pose_mse_loss  # noqa: E402

OUT = ROOT / "outputs" / "metrics"
OUT.mkdir(parents=True, exist_ok=True)


def _load_vocab(payload_key):
    vocab = Vocab([])
    vocab.itos = list(payload_key["itos"])
    vocab.stoi = {t: i for i, t in enumerate(vocab.itos)}
    return vocab


# ---------------- Gloss ----------------
@torch.no_grad()
def eval_gloss(device):
    ckpt = ROOT / "checkpoints" / "gloss_transformer.pt"
    pairs = ROOT / "data" / "processed" / "template_pairs.csv"
    payload = torch.load(ckpt, map_location=device, weights_only=False)
    source_vocab = _load_vocab(payload["source_vocab"])
    target_vocab = _load_vocab(payload["target_vocab"])
    frame = pd.read_csv(pairs)
    train_frame, valid_frame = split_frame(frame, 0.2, seed=42)
    pad_id = source_vocab.stoi[Vocab.PAD]
    model = GlossTransformer(
        len(source_vocab),
        len(target_vocab),
        source_pad_id=pad_id,
        target_sos_id=source_vocab.stoi[Vocab.SOS],
        target_eos_id=source_vocab.stoi[Vocab.EOS],
        **payload.get("model_kwargs", {}),
    ).to(device)
    model.load_state_dict(payload["model_state"])
    model.eval()

    def run_split(df, name):
        ds = TextGlossDataset(df, source_vocab, target_vocab)
        loader = DataLoader(
            ds, batch_size=32, shuffle=False, collate_fn=lambda b: pad_batch(b, pad_id)
        )
        exact = 0
        tp = fp = fn = 0
        token_correct = token_total = 0
        for source, _, target, _ in loader:
            source = source.to(device)
            pred = model.generate(source)
            for row_pred, row_true in zip(pred, target):
                pred_toks = target_vocab.decode(row_pred.tolist())
                true_toks = target_vocab.decode(row_true.tolist())
                if isinstance(pred_toks, str):
                    pred_toks = pred_toks.split()
                if isinstance(true_toks, str):
                    true_toks = true_toks.split()
                if pred_toks == true_toks:
                    exact += 1
                # multiset token PR
                pc, tc = Counter(pred_toks), Counter(true_toks)
                for t, c in pc.items():
                    matched = min(c, tc.get(t, 0))
                    tp += matched
                    fp += c - matched
                for t, c in tc.items():
                    fn += c - pc.get(t, 0)
                # position-wise on min length
                for a, b in zip(pred_toks, true_toks):
                    token_total += 1
                    if a == b:
                        token_correct += 1
        n = len(ds)
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-9)
        return {
            "split": name,
            "n": n,
            "exact_match": exact,
            "exact_match_accuracy": exact / max(n, 1),
            "token_precision": precision,
            "token_recall": recall,
            "token_f1": f1,
            "positional_token_accuracy": token_correct / max(token_total, 1),
            "ckpt_best_exact": payload.get("best_exact"),
        }

    train_m = run_split(train_frame, "train")
    val_m = run_split(valid_frame, "val")
    gap = train_m["exact_match_accuracy"] - val_m["exact_match_accuracy"]
    return {
        "model": "gloss_transformer",
        "train": train_m,
        "val": val_m,
        "overfitting": {
            "exact_acc_gap_train_minus_val": gap,
            "flag": "likely_overfit" if gap > 0.15 else ("mild_gap" if gap > 0.05 else "ok"),
            "note": "Large train>>val exact-match gap suggests memorizing templates.",
        },
    }


# ---------------- Pose ----------------
@torch.no_grad()
def eval_pose(device):
    ckpt = ROOT / "checkpoints" / "progressive_pose.pt"
    payload = torch.load(ckpt, map_location=device, weights_only=False)
    text_vocab = _load_vocab(payload["text_vocab"])
    model = ProgressiveTransformer(
        vocab_size=len(text_vocab),
        pad_id=text_vocab.stoi[Vocab.PAD],
        **payload.get("model_kwargs", {}),
    ).to(device)
    model.load_state_dict(payload["model_state"])
    model.eval()

    train_index = ROOT / "Dataset/How2sign/packed/train_index.csv"
    val_index = ROOT / "Dataset/How2sign/packed/val_index.csv"

    def run_split(index_csv, name, max_rows=600):
        ds = How2SignPoseDataset(index_csv, text_vocab, max_frames=120)
        if len(ds) > max_rows:
            ds.rows = ds.rows[:max_rows]
        pad_id = text_vocab.stoi[Vocab.PAD]
        loader = DataLoader(
            ds,
            batch_size=4,
            shuffle=False,
            collate_fn=lambda b: pad_pose_batch(b, pad_id),
        )
        total_mse = 0.0
        steps = 0
        thr_hits = {0.05: 0, 0.1: 0, 0.2: 0}
        thr_tot = 0
        for tokens, pose, lengths in loader:
            tokens = tokens.to(device)
            pose = pose.to(device)
            lengths = lengths.to(device)
            # teacher-forced forward (same objective as training)
            pred = model(tokens, pose, lengths)
            mse = pose_mse_loss(pred, pose, lengths)
            total_mse += float(mse.item())
            steps += 1
            err = torch.linalg.norm(pred - pose, dim=-1)  # B,T,J
            for b in range(err.size(0)):
                L = int(lengths[b].item())
                e = err[b, :L].reshape(-1)
                thr_tot += int(e.numel())
                for thr in thr_hits:
                    thr_hits[thr] += int((e <= thr).sum().item())
        mse_mean = total_mse / max(steps, 1)
        pck = {f"pck@{k}": thr_hits[k] / max(thr_tot, 1) for k in thr_hits}
        return {
            "split": name,
            "n_batches": steps,
            "approx_clips": len(ds),
            "mse": mse_mean,
            "rmse": float(mse_mean ** 0.5),
            **pck,
            "ckpt_best_val_mse": payload.get("best_val"),
            "ckpt_epoch": payload.get("epoch"),
        }

    train_m = run_split(train_index, "train", max_rows=500)
    val_m = run_split(val_index, "val", max_rows=500)
    gap = val_m["mse"] - train_m["mse"]
    return {
        "model": "progressive_pose",
        "train": train_m,
        "val": val_m,
        "overfitting": {
            "mse_gap_val_minus_train": gap,
            "flag": "likely_overfit" if gap > 0.002 and train_m["mse"] < 0.004 else (
                "mild_gap" if gap > 0.001 else "ok"
            ),
            "note": "If train MSE much lower than val MSE, pose model may overfit How2Sign phrasing.",
        },
    }


# ---------------- Photoreal ----------------
@torch.no_grad()
def eval_photoreal(device):
    from src.pose_to_rgb import PoseToRGB
    from src.rgb_pose_dataset import PoseRGBDataset

    ckpt = ROOT / "checkpoints" / "pose_to_rgb.pt"
    payload = torch.load(ckpt, map_location=device, weights_only=False)
    in_ch = int(payload.get("in_ch", 3))
    size = int(payload.get("image_size", 256))
    G = PoseToRGB(in_ch=in_ch).to(device)
    G.load_state_dict(payload["G"])
    G.eval()

    video_id = payload.get("video_id") or ""
    ref = ROOT / "assets/signer/signer_ref.png"
    train_index = ROOT / "Dataset/How2sign/packed/train_index.csv"
    train_rgb = ROOT / "Dataset/How2sign/train_rgb_front"
    val_index = ROOT / "Dataset/How2sign/packed/val_index.csv"
    val_rgb = ROOT / "Dataset/How2sign/val_rgb_front"

    def run_loader(ds, name):
        loader = DataLoader(ds, batch_size=4, shuffle=False)
        l1_sum = 0.0
        mse_sum = 0.0
        n = 0
        # crude "pixel accuracy": fraction of pixels within 0.1 in [-1,1]
        close = 0
        total = 0
        for batch in loader:
            cond = batch["pose"].to(device)
            real = batch["rgb"].to(device)
            fake = G(cond)
            l1 = torch.mean(torch.abs(fake - real)).item()
            mse = torch.mean((fake - real) ** 2).item()
            l1_sum += l1
            mse_sum += mse
            n += 1
            close += int((torch.abs(fake - real) < 0.1).sum().item())
            total += int(fake.numel())
            if n >= 80:  # cap steps
                break
        return {
            "split": name,
            "steps": n,
            "l1": l1_sum / max(n, 1),
            "mse": mse_sum / max(n, 1),
            "psnr_approx": float(10 * np.log10(4.0 / max(mse_sum / max(n, 1), 1e-9))),  # peak range ~2
            "pixel_within_0.1_accuracy": close / max(total, 1),
            "ckpt_best_l1": payload.get("best_l1"),
            "ckpt_epoch": payload.get("epoch"),
            "arch": payload.get("arch"),
        }

    results = {"model": "pose_to_rgb", "arch": payload.get("arch"), "in_ch": in_ch}
    # Train domain: same signer if one-person model
    try:
        train_ds = PoseRGBDataset(
            train_index,
            train_rgb,
            image_size=size,
            frames_per_clip=2,
            max_clips=80,
            random_frame=False,
            video_id=video_id if in_ch == 6 else "",
            ref_image=ref if in_ch == 6 and ref.exists() else None,
        )
        results["train"] = run_loader(train_ds, "train_same_domain")
    except Exception as exc:  # noqa: BLE001
        results["train"] = {"error": str(exc)}

    # Held-out: val RGB (different signers) — true generalization stress test
    try:
        val_ds = PoseRGBDataset(
            val_index,
            val_rgb,
            image_size=size,
            frames_per_clip=2,
            max_clips=80,
            random_frame=False,
            video_id="",
            ref_image=ref if in_ch == 6 and ref.exists() else None,
        )
        results["val_other_signers"] = run_loader(val_ds, "val_other_signers")
    except Exception as exc:  # noqa: BLE001
        results["val_other_signers"] = {"error": str(exc)}

    if "l1" in results.get("train", {}) and "l1" in results.get("val_other_signers", {}):
        gap = results["val_other_signers"]["l1"] - results["train"]["l1"]
        results["overfitting"] = {
            "l1_gap_val_minus_train": gap,
            "flag": "domain_overfit" if gap > 0.05 else ("mild_gap" if gap > 0.02 else "ok"),
            "note": (
                "Photoreal was largely trained on one signer; large val gap means "
                "it memorizes that person/colors and does not generalize to other signers."
            ),
        }
    return results


# ---------------- Fingerspell (bonus) ----------------
@torch.no_grad()
def eval_fingerspell(device):
    ckpt = ROOT / "checkpoints" / "fingerspell.pt"
    if not ckpt.exists():
        return {"model": "fingerspell", "skipped": True}
    payload = torch.load(ckpt, map_location=device, weights_only=False)
    return {
        "model": "fingerspell",
        "ckpt_best_val_mse": payload.get("best_val"),
        "ckpt_epoch": payload.get("epoch"),
        "note": "Letter-pose geometric MSE; low MSE ≠ linguistic correctness.",
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, flush=True)
    report = {
        "gloss": eval_gloss(device),
        "pose": eval_pose(device),
        "photoreal": eval_photoreal(device),
        "fingerspell": eval_fingerspell(device),
    }
    (OUT / "metrics_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Human-readable summary
    g, p, r = report["gloss"], report["pose"], report["photoreal"]
    lines = [
        "LipSign model metrics (evaluated on disk checkpoints)",
        "====================================================",
        "",
        "1) GLOSS model (English -> ASL gloss)",
        f"   Train exact-match accuracy: {g['train']['exact_match_accuracy']*100:.1f}% "
        f"({g['train']['exact_match']}/{g['train']['n']})",
        f"   Val exact-match accuracy:   {g['val']['exact_match_accuracy']*100:.1f}% "
        f"({g['val']['exact_match']}/{g['val']['n']})",
        f"   Val token precision: {g['val']['token_precision']*100:.1f}%",
        f"   Val token recall:    {g['val']['token_recall']*100:.1f}%",
        f"   Val token F1:        {g['val']['token_f1']*100:.1f}%",
        f"   Overfit flag: {g['overfitting']['flag']} "
        f"(train-val exact gap={g['overfitting']['exact_acc_gap_train_minus_val']*100:.1f}%)",
        "",
        "2) POSE model (text -> keypoints)  [force = pose]",
        f"   Train MSE: {p['train']['mse']:.6f}   RMSE: {p['train']['rmse']:.6f}",
        f"   Val MSE:   {p['val']['mse']:.6f}   RMSE: {p['val']['rmse']:.6f}",
        f"   Val PCK@0.05: {p['val']['pck@0.05']*100:.1f}%   "
        f"PCK@0.1: {p['val']['pck@0.1']*100:.1f}%   PCK@0.2: {p['val']['pck@0.2']*100:.1f}%",
        f"   CKPT best val MSE: {p['train']['ckpt_best_val_mse']}",
        f"   Overfit flag: {p['overfitting']['flag']} "
        f"(val-train MSE gap={p['overfitting']['mse_gap_val_minus_train']:.6f})",
        "",
        "3) PHOTOREAL model (pose -> RGB)",
    ]
    if "l1" in r.get("train", {}):
        lines.append(f"   Train-domain L1: {r['train']['l1']:.4f}   pixel±0.1 acc: {r['train']['pixel_within_0.1_accuracy']*100:.1f}%")
    if "l1" in r.get("val_other_signers", {}):
        lines.append(
            f"   Val other-signers L1: {r['val_other_signers']['l1']:.4f}   "
            f"pixel±0.1 acc: {r['val_other_signers']['pixel_within_0.1_accuracy']*100:.1f}%"
        )
    if "overfitting" in r:
        lines.append(
            f"   Overfit/domain flag: {r['overfitting']['flag']} "
            f"(L1 gap={r['overfitting']['l1_gap_val_minus_train']:.4f})"
        )
        lines.append(f"   Note: {r['overfitting']['note']}")
    lines += [
        "",
        "4) FINGERSPELL (extra)",
        f"   Best val MSE: {report['fingerspell'].get('ckpt_best_val_mse')}",
        "",
        "How to read overfitting:",
        "- Gloss: train exact >> val exact → memorizing templates.",
        "- Pose: val MSE >> train MSE → weaker generalization.",
        "- Photoreal: good on one signer, bad on others → appearance/domain overfit.",
        "",
        f"Full JSON: {OUT / 'metrics_report.json'}",
    ]
    text = "\n".join(lines)
    (OUT / "METRICS_SUMMARY.txt").write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
