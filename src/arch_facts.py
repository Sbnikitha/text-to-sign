"""Read real architecture facts straight from the trained checkpoints (cached)."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CK = ROOT / "checkpoints"

_CACHE: dict | None = None


def _n_params(sd) -> int:
    return int(sum(v.numel() for v in sd.values()))


def _layer_ids(sd, prefix: str) -> int:
    ids = {int(m.group(1)) for k in sd for m in [re.match(rf"{prefix}\.(\d+)\.", k)] if m}
    return len(ids)


def _linear_shapes(sd, skip=("emb",)):
    out = []
    for k, v in sd.items():
        if k.endswith(".weight") and v.ndim == 2 and not any(s in k for s in skip):
            out.append((k[:-7], tuple(v.shape)))
    # state dicts of from-scratch layers store weight/bias under k.weight
    return out


def _count_4d(sd):
    conv = tconv = 0
    for k, v in sd.items():
        if k.endswith("weight") and v.ndim == 4:
            # Conv2d: (out, in, kh, kw); ConvTranspose2d: (in, out, kh, kw). Names tell us.
            if k.startswith("down") or k.startswith("net") or k.startswith("conv"):
                conv += 1
            else:
                tconv += 1
    return conv, tconv


def _transformer_facts(path: Path, key="model_state"):
    import torch

    p = torch.load(path, map_location="cpu", weights_only=False)
    sd = p[key]
    mk = p.get("model_kwargs", {})
    enc = _layer_ids(sd, "encoder_layers")
    dec = _layer_ids(sd, "decoder_layers")
    lin = _linear_shapes(sd)
    emb = {k: tuple(v.shape) for k, v in sd.items() if "emb" in k and v.ndim == 2}
    return {
        "params": _n_params(sd),
        "kwargs": mk,
        "enc": enc,
        "dec": dec,
        "mha": enc + 2 * dec,
        "ffn_blocks": enc + dec,
        "linear_layers": len(lin),
        "layernorms": sum(1 for k in sd if re.search(r"norm\d\.weight$", k)),
        "embeddings": emb,
        "payload": {k: v for k, v in p.items() if k in ("best_val", "best_exact", "epoch", "val_n", "train_n")},
        "source_vocab": len(p["source_vocab"]["itos"]) if isinstance(p.get("source_vocab"), dict) and "itos" in p["source_vocab"] else None,
        "target_vocab": len(p["target_vocab"]["itos"]) if isinstance(p.get("target_vocab"), dict) and "itos" in p["target_vocab"] else None,
        "text_vocab": len(p["text_vocab"]["itos"]) if isinstance(p.get("text_vocab"), dict) and "itos" in p["text_vocab"] else None,
    }


def _unet_facts(path: Path):
    import torch

    p = torch.load(path, map_location="cpu", weights_only=False)
    G, D = p["G"], p["D"]
    down = [(k, tuple(v.shape)) for k, v in G.items() if k.startswith("down") and v.ndim == 4]
    up = [(k, tuple(v.shape)) for k, v in G.items() if k.startswith("up") and v.ndim == 4]
    final_up = [(k, tuple(v.shape)) for k, v in G.items() if k.startswith("up6") and v.ndim == 4]
    d_conv = [(k, tuple(v.shape)) for k, v in D.items() if v.ndim == 4]
    norms = sum(1 for k, v in G.items() if k.endswith("net.1.weight") and v.ndim == 1)
    return {
        "g_params": _n_params(G),
        "d_params": _n_params(D),
        "down": down,
        "up": up,
        "up_all": up + [x for x in final_up if x not in up],
        "d_conv": d_conv,
        "instance_norms": norms,
        "in_ch": p.get("in_ch", 6),
        "image_size": p.get("image_size", 256),
        "best_l1": p.get("best_l1"),
        "epoch": p.get("epoch"),
    }


def _fs_facts(path: Path):
    import torch

    p = torch.load(path, map_location="cpu", weights_only=False)
    sd = p["model_state"]
    return {
        "params": _n_params(sd),
        "chars": len(p.get("chars", [])),
        "linear": [(k, tuple(v.shape)) for k, v in sd.items() if k.endswith("weight") and v.ndim == 2 and "emb" not in k],
        "best_val": p.get("best_val"),
        "epoch": p.get("epoch"),
    }


def get_facts(force: bool = False) -> dict:
    global _CACHE
    if _CACHE is not None and not force:
        return _CACHE
    out: dict = {}
    for name, fn in (
        ("gloss", lambda: _transformer_facts(CK / "gloss_transformer.pt")),
        ("progressive", lambda: _transformer_facts(CK / "progressive_pose.pt")),
        ("unet", lambda: _unet_facts(CK / "pose_to_rgb.pt")),
        ("fingerspell", lambda: _fs_facts(CK / "fingerspell.pt")),
    ):
        try:
            out[name] = fn()
        except Exception as exc:  # keep the page alive without a checkpoint
            out[name] = {"error": str(exc)}
    _CACHE = out
    return out


if __name__ == "__main__":
    import json

    print(json.dumps(get_facts(), indent=1, default=str))
