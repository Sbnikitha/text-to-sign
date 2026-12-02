"""End-to-end English -> gloss -> pose -> fingerspell -> avatar / heatmap video."""

from __future__ import annotations

from pathlib import Path

import torch

from src.avatar import poses_to_video
from src.dataset import Vocab
from src.fingerspell import splice_fingerspelling
from src.gloss_transformer import GlossTransformer
from src.pose_dataset import tokenize
from src.pose_video import poses_to_heatmap_video
from src.progressive_transformer import ProgressiveTransformer
from src.text_rules import rule_based_gloss

ROOT = Path(__file__).resolve().parents[1]
POSE_CKPT = ROOT / "checkpoints" / "progressive_pose.pt"
GLOSS_CKPT = ROOT / "checkpoints" / "gloss_transformer.pt"
FINGER_CKPT = ROOT / "checkpoints" / "fingerspell.pt"
RGB_CKPT = ROOT / "checkpoints" / "pose_to_rgb.pt"
OUTPUT_DIR = ROOT / "outputs"


def _load_vocab(payload):
    vocab = Vocab([])
    vocab.itos = list(payload["itos"])
    vocab.stoi = {token: i for i, token in enumerate(vocab.itos)}
    return vocab


class TextToSignPipeline:
    def __init__(self, device=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.pose_model = None
        self.text_vocab = None
        self.gloss_model = None
        self.source_vocab = None
        self.target_vocab = None
        self.default_frames = 80
        if POSE_CKPT.exists():
            payload = torch.load(POSE_CKPT, map_location=self.device, weights_only=False)
            self.text_vocab = _load_vocab(payload["text_vocab"])
            self.pose_model = ProgressiveTransformer(
                vocab_size=len(self.text_vocab),
                pad_id=self.text_vocab.stoi[Vocab.PAD],
                **payload.get("model_kwargs", {}),
            ).to(self.device)
            self.pose_model.load_state_dict(payload["model_state"])
            self.pose_model.eval()
            self.default_frames = int(payload.get("default_frames", 80))
        if GLOSS_CKPT.exists():
            payload = torch.load(GLOSS_CKPT, map_location=self.device, weights_only=False)
            self.source_vocab = _load_vocab(payload["source_vocab"])
            self.target_vocab = _load_vocab(payload["target_vocab"])
            kwargs = dict(payload.get("model_kwargs", {}))
            self.gloss_model = GlossTransformer(
                source_vocab_size=len(self.source_vocab),
                target_vocab_size=len(self.target_vocab),
                source_pad_id=self.source_vocab.stoi[Vocab.PAD],
                target_sos_id=self.source_vocab.stoi[Vocab.SOS],
                target_eos_id=self.source_vocab.stoi[Vocab.EOS],
                **kwargs,
            ).to(self.device)
            self.gloss_model.load_state_dict(payload["model_state"])
            self.gloss_model.eval()

    def is_known_grammar(self, sentence: str) -> bool:
        """True only for controlled school templates (rule-based gloss)."""
        return rule_based_gloss(sentence) is not None

    def gloss_for(self, sentence: str, *, allow_neural: bool = False) -> str:
        """Return ASL gloss for a sentence.

        Known templates use the rule grammar (and optional neural confirm).
        Unknown sentences must NOT use the neural gloss model alone — it
        overfits templates and hallucinates (e.g. "LAB NEW"). Instead we
        uppercase tokens and mark OOV words for fingerspelling.
        """
        ruled = rule_based_gloss(sentence)
        if ruled is not None:
            return " ".join(ruled) if isinstance(ruled, list) else str(ruled)

        words = tokenize(sentence)
        if allow_neural and self.gloss_model is not None:
            ids = [self.source_vocab.stoi[Vocab.SOS]]
            unk = self.source_vocab.stoi[Vocab.UNK]
            ids.extend(self.source_vocab.stoi.get(w, unk) for w in words)
            ids.append(self.source_vocab.stoi[Vocab.EOS])
            source = torch.tensor([ids], dtype=torch.long, device=self.device)
            out = self.gloss_model.generate(source)[0].tolist()
            tokens = self.target_vocab.decode(out)
            if isinstance(tokens, list):
                return " ".join(tokens)
            return str(tokens)

        # Honest unknown path: no hallucinated gloss
        known = set(self.text_vocab.stoi) if self.text_vocab is not None else set()
        parts = []
        for w in words:
            if known and w not in known:
                parts.append(f"{w.upper()}(FS)")
            else:
                parts.append(w.upper())
        return " ".join(parts) if parts else ""

    def generate(
        self,
        sentence: str,
        output_path=None,
        num_frames=None,
        spell_oov=True,
        style="skeleton",
    ):
        if self.pose_model is None:
            raise FileNotFoundError(
                f"Missing pose checkpoint {POSE_CKPT}. Train with train_pose.py first."
            )
        gloss = self.gloss_for(sentence)
        tokens = tokenize(sentence)
        ids = [self.text_vocab.stoi[Vocab.SOS]]
        unk = self.text_vocab.stoi[Vocab.UNK]
        ids.extend(self.text_vocab.stoi.get(t, unk) for t in tokens)
        ids.append(self.text_vocab.stoi[Vocab.EOS])
        batch = torch.tensor([ids], dtype=torch.long, device=self.device)
        frames = num_frames or self.default_frames
        pose = self.pose_model.generate(batch, num_frames=frames)[0].cpu().numpy()

        oov = []
        if spell_oov:
            known = set(self.text_vocab.stoi)
            oov = [t for t in tokens if t not in known]
            if oov:
                # Spell each OOV token separately
                pose = splice_fingerspelling(pose, oov)

        destination = Path(output_path) if output_path else OUTPUT_DIR / "pipeline_sign.mp4"
        if style == "photoreal":
            if not RGB_CKPT.exists():
                raise FileNotFoundError(
                    f"Missing {RGB_CKPT}. Train with train_pose_to_rgb.py first."
                )
            # YOUR model generates RGB from keypoints (no real-video pasting)
            from generate_photoreal import generate_from_pose
            from src.video_io import write_mp4

            frames, _payload = generate_from_pose(pose, clarify=True)
            write_mp4(destination, frames, fps=12, scale=(1280, 720))
            video = destination
        elif style == "heatmap":
            video = poses_to_heatmap_video(pose, destination)
        else:
            video = poses_to_video(pose, destination)
        return {
            "sentence": sentence,
            "gloss": gloss,
            "oov": oov,
            "frames": int(pose.shape[0]),
            "video": video,
            "fingerspell_ckpt": FINGER_CKPT.exists(),
            "gloss_ckpt": GLOSS_CKPT.exists(),
            "style": style,
        }


def build_pipeline(device=None):
    return TextToSignPipeline(device=device)
