"""Export LipSign neural pieces to ONNX for Mobilint qbcompiler → MXQ."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.dataset import Vocab  # noqa: E402
from src.npu_wrappers import GlossOneStep, PoseEncode, PoseOneStep, PoseToRGBOnnx  # noqa: E402

OUT = ROOT / "npu" / "onnx"
CALIB = ROOT / "npu" / "calib"
OUT.mkdir(parents=True, exist_ok=True)
CALIB.mkdir(parents=True, exist_ok=True)


def _replace_gelu_with_relu(module: torch.nn.Module) -> None:
    """Qubee often rejects Erf (GELU). Swap for ReLU before ONNX export."""
    for name, child in list(module.named_children()):
        if isinstance(child, torch.nn.GELU):
            setattr(module, name, torch.nn.ReLU())
        else:
            _replace_gelu_with_relu(child)


def _export(model, path: Path, args, input_names, output_names, dynamic_axes=None):
    model.eval()
    _replace_gelu_with_relu(model)
    dummy = args if len(args) > 1 else args[0]
    # Prefer legacy exporter (more stable for Mobilint / Windows consoles)
    kwargs = dict(
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=17,
        do_constant_folding=True,
    )
    try:
        torch.onnx.export(model, dummy, str(path), dynamo=False, **kwargs)
    except TypeError:
        torch.onnx.export(model, dummy, str(path), **kwargs)
    print("wrote", path, "size_mb", round(path.stat().st_size / 1e6, 2))


def export_pose_to_rgb():
    from src.pose_to_rgb import PoseToRGB

    ckpt = ROOT / "checkpoints" / "pose_to_rgb.pt"
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    in_ch = int(payload.get("in_ch", 6))
    size = int(payload.get("image_size", 256))
    G = PoseToRGB(in_ch=in_ch)
    G.load_state_dict(payload["G"])
    wrap = PoseToRGBOnnx(G)
    x = torch.randn(1, in_ch, size, size)
    path = OUT / "pose_to_rgb.onnx"
    _export(wrap, path, (x,), ["pose_ref"], ["rgb"])
    # calib sample
    np.save(CALIB / "pose_to_rgb_0.npy", x.numpy().astype(np.float32))
    meta = {"in_ch": in_ch, "image_size": size, "inputs": ["pose_ref"], "shape": list(x.shape)}
    (OUT / "pose_to_rgb.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return path


def export_gloss_one_step(src_len=32, ys_len=8):
    from src.gloss_transformer import GlossTransformer

    ckpt = ROOT / "checkpoints" / "gloss_transformer.pt"
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    src = Vocab([])
    src.itos = list(payload["source_vocab"]["itos"])
    src.stoi = {t: i for i, t in enumerate(src.itos)}
    tgt = Vocab([])
    tgt.itos = list(payload["target_vocab"]["itos"])
    tgt.stoi = {t: i for i, t in enumerate(tgt.itos)}
    model = GlossTransformer(
        len(src),
        len(tgt),
        source_pad_id=src.stoi[Vocab.PAD],
        target_sos_id=src.stoi[Vocab.SOS],
        target_eos_id=src.stoi[Vocab.EOS],
        **payload.get("model_kwargs", {}),
    )
    model.load_state_dict(payload["model_state"])
    wrap = GlossOneStep(model, src_len=src_len, ys_len=ys_len)
    source = torch.zeros(1, src_len, dtype=torch.long)
    ys = torch.full((1, ys_len), src.stoi[Vocab.SOS], dtype=torch.long)
    path = OUT / "gloss_one_step.onnx"
    _export(wrap, path, (source, ys), ["source", "ys"], ["logits"])
    np.savez(
        CALIB / "gloss_one_step_0.npz",
        source=source.numpy().astype(np.int64),
        ys=ys.numpy().astype(np.int64),
    )
    meta = {
        "src_len": src_len,
        "ys_len": ys_len,
        "vocab_out": len(tgt),
        "pad_id": src.stoi[Vocab.PAD],
        "sos_id": src.stoi[Vocab.SOS],
        "eos_id": src.stoi[Vocab.EOS],
    }
    (OUT / "gloss_one_step.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return path


def export_pose_encode(tok_len=48):
    from src.progressive_transformer import ProgressiveTransformer

    ckpt = ROOT / "checkpoints" / "progressive_pose.pt"
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    vocab = Vocab([])
    vocab.itos = list(payload["text_vocab"]["itos"])
    vocab.stoi = {t: i for i, t in enumerate(vocab.itos)}
    model = ProgressiveTransformer(
        len(vocab), pad_id=vocab.stoi[Vocab.PAD], **payload.get("model_kwargs", {})
    )
    model.load_state_dict(payload["model_state"])
    wrap = PoseEncode(model, tok_len=tok_len)
    tokens = torch.zeros(1, tok_len, dtype=torch.long)
    path = OUT / "pose_encode.onnx"
    _export(wrap, path, (tokens,), ["tokens"], ["memory"])
    np.save(CALIB / "pose_encode_0.npy", tokens.numpy().astype(np.int64))
    meta = {
        "tok_len": tok_len,
        "d_model": model.d_model,
        "pad_id": vocab.stoi[Vocab.PAD],
        "pose_dim": model.pose_dim,
    }
    (OUT / "pose_encode.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return path


def export_pose_one_step(tok_len=48, hist=16):
    from src.progressive_transformer import ProgressiveTransformer

    ckpt = ROOT / "checkpoints" / "progressive_pose.pt"
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    vocab = Vocab([])
    vocab.itos = list(payload["text_vocab"]["itos"])
    vocab.stoi = {t: i for i, t in enumerate(vocab.itos)}
    model = ProgressiveTransformer(
        len(vocab), pad_id=vocab.stoi[Vocab.PAD], **payload.get("model_kwargs", {})
    )
    model.load_state_dict(payload["model_state"])
    wrap = PoseOneStep(model, hist=hist)
    memory = torch.randn(1, tok_len, model.d_model)
    history = torch.zeros(1, hist, model.pose_dim)
    path = OUT / "pose_one_step.onnx"
    _export(wrap, path, (memory, history), ["memory", "history"], ["next_pose"])
    np.savez(
        CALIB / "pose_one_step_0.npz",
        memory=memory.numpy().astype(np.float32),
        history=history.numpy().astype(np.float32),
    )
    meta = {"tok_len": tok_len, "hist": hist, "pose_dim": model.pose_dim, "d_model": model.d_model}
    (OUT / "pose_one_step.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return path


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--model",
        choices=["pose_to_rgb", "gloss_one_step", "pose_encode", "pose_one_step", "all"],
        default="all",
    )
    args = p.parse_args()
    mapping = {
        "pose_to_rgb": export_pose_to_rgb,
        "gloss_one_step": export_gloss_one_step,
        "pose_encode": export_pose_encode,
        "pose_one_step": export_pose_one_step,
    }
    names = list(mapping) if args.model == "all" else [args.model]
    for name in names:
        print("exporting", name, "...")
        mapping[name]()
    print("done →", OUT)


if __name__ == "__main__":
    main()
