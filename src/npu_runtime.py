"""Mobilint NPU runtime with automatic Torch CPU/CUDA fallback."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ONNX_DIR = ROOT / "npu" / "onnx"
MXQ_DIR = ROOT / "npu" / "mxq"


def maccel_available() -> bool:
    try:
        import maccel  # noqa: F401

        return True
    except Exception:
        return False


def mxq_path(name: str) -> Path:
    return MXQ_DIR / f"{name}.mxq"


def onnx_path(name: str) -> Path:
    return ONNX_DIR / f"{name}.onnx"


class NpuSession:
    """Infer with Mobilint maccel if MXQ exists; else Torch (or ONNX Runtime)."""

    def __init__(self, name: str, backend: str, handle: Any):
        self.name = name
        self.backend = backend  # "npu" | "torch" | "onnxruntime"
        self._handle = handle

    @classmethod
    def prefer_npu(cls, name: str) -> "NpuSession":
        mxq = mxq_path(name)
        if mxq.exists() and maccel_available():
            import maccel

            acc = maccel.Accelerator(0)
            model = maccel.Model(str(mxq))
            model.launch(acc)
            return cls(name, "npu", model)

        # Torch fallback (always available in this project)
        torch_model = _load_torch(name)
        if torch_model is not None:
            return cls(name, "torch", torch_model)

        # Optional ORT
        onx = onnx_path(name)
        if onx.exists():
            try:
                import onnxruntime as ort

                sess = ort.InferenceSession(str(onx), providers=["CPUExecutionProvider"])
                return cls(name, "onnxruntime", sess)
            except Exception:
                pass
        raise FileNotFoundError(
            f"No runnable backend for '{name}'. Export ONNX first: "
            f"python scripts/npu_export_onnx.py --model {name}"
        )

    def infer(self, inputs):
        """inputs: np.ndarray or list[np.ndarray] matching export order."""
        if not isinstance(inputs, (list, tuple)):
            inputs = [inputs]

        if self.backend == "npu":
            outs = self._handle.infer([np.asarray(x) for x in inputs])
            return outs if isinstance(outs, list) else [outs]

        if self.backend == "onnxruntime":
            feeds = {}
            for inp, arr in zip(self._handle.get_inputs(), inputs):
                feeds[inp.name] = np.asarray(arr)
            outs = self._handle.run(None, feeds)
            return list(outs)

        # torch
        import torch

        self._handle.eval()
        with torch.no_grad():
            tensors = [torch.from_numpy(np.asarray(x)) for x in inputs]
            # dtypes
            fixed = []
            for t in tensors:
                if t.dtype == torch.int64 or t.dtype == torch.int32:
                    fixed.append(t.long())
                else:
                    fixed.append(t.float())
            out = self._handle(*fixed)
            if isinstance(out, (list, tuple)):
                return [o.detach().cpu().numpy() for o in out]
            return [out.detach().cpu().numpy()]


def _load_torch(name: str):
    import torch

    from src.npu_wrappers import GlossOneStep, PoseEncode, PoseOneStep, PoseToRGBOnnx

    if name == "pose_to_rgb":
        from src.pose_to_rgb import PoseToRGB

        ckpt = ROOT / "checkpoints" / "pose_to_rgb.pt"
        payload = torch.load(ckpt, map_location="cpu", weights_only=False)
        G = PoseToRGB(in_ch=int(payload.get("in_ch", 6)))
        G.load_state_dict(payload["G"])
        G.eval()
        return PoseToRGBOnnx(G)

    if name == "gloss_one_step":
        from src.dataset import Vocab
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
        model.eval()
        return GlossOneStep(model)

    if name in ("pose_encode", "pose_one_step"):
        from src.dataset import Vocab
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
        model.eval()
        return PoseEncode(model) if name == "pose_encode" else PoseOneStep(model)

    return None
