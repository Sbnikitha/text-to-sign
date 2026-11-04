"""End-to-end English -> (optional gloss) -> pose -> avatar video."""

from __future__ import annotations

from pathlib import Path

import torch

from src.avatar import poses_to_video
from src.dataset import Vocab
from src.fingerspell import splice_fingerspelling
from src.gloss_transformer import GlossTransformer
from src.pose_dataset import tokenize
from src.progressive_transformer import ProgressiveTransformer
from src.text_rules import rule_based_gloss

ROOT = Path(__file__).resolve().parents[1]
POSE_CKPT = ROOT / "checkpoints" / "progressive_pose.pt"
GLOSS_CKPT = ROOT / "checkpoints" / "gloss_transformer.pt"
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
            self.gloss_model = GlossTransformer(
                source_vocab_size=len(self.source_vocab),
                target_vocab_size=len(self.target_vocab),
                source_pad_id=self.source_vocab.stoi[Vocab.PAD],
                target_sos_id=self.source_vocab.stoi[Vocab.SOS],
                target_eos_id=self.source_vocab.stoi[Vocab.EOS],
                **payload.get("model_kwargs", {}),
            ).to(self.device)
            self.gloss_model.load_state_dict(payload["model_state"])
            self.gloss_model.eval()

    def gloss_for(self, sentence: str):
        ruled = rule_based_gloss(sentence)
        if ruled is not None:
            return ruled
        if self.gloss_model is None:
            return " ".join(t.upper() for t in tokenize(sentence))
        words = tokenize(sentence)
        ids = [self.source_vocab.stoi[Vocab.SOS]]
        unk = self.source_vocab.stoi[Vocab.UNK]
        ids.extend(self.source_vocab.stoi.get(w, unk) for w in words)
        ids.append(self.source_vocab.stoi[Vocab.EOS])
        source = torch.tensor([ids], dtype=torch.long, device=self.device)
        out = self.gloss_model.generate(source)[0].tolist()
        return " ".join(self.target_vocab.decode(out))

    def generate(self, sentence: str, output_path=None, num_frames=None, spell_oov=True):
        if self.pose_model is None:
            raise FileNotFoundError(
                f"Missing pose checkpoint {POSE_CKPT}. Train with train_pose.py first."
            )
        gloss = self.gloss_for(sentence)
        # Pose model is trained on English text; feed the original sentence tokens.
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
                pose = splice_fingerspelling(pose, ["".join(oov)])

        destination = Path(output_path) if output_path else OUTPUT_DIR / "pipeline_sign.mp4"
        video = poses_to_video(pose, destination)
        return {
            "sentence": sentence,
            "gloss": gloss,
            "oov": oov,
            "frames": int(pose.shape[0]),
            "video": video,
        }


def build_pipeline(device=None):
    return TextToSignPipeline(device=device)
