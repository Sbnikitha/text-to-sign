"""Text-to-sign over the How2Sign validation videos.

Architecture:
  English sentence
    -> word TF-IDF encoder
    -> nearest How2Sign validation sentence
    -> that sentence's real frontal RGB signer video

The sign is the recorded validation clip. This does not invent a new body.
"""

import csv
import math
import re
import shutil
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "Dataset" / "How2sign" / "how2sign_realigned_val.csv"
CLIP_DIR = ROOT / "Dataset" / "How2sign" / "val_rgb_front"
OUTPUT_DIR = ROOT / "outputs"


def load_examples(csv_path=CSV_PATH, clip_dir=CLIP_DIR):
    """Keep validation rows whose signer video is on disk."""
    examples = []
    with Path(csv_path).open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            name = row["SENTENCE_NAME"]
            video = Path(clip_dir) / f"{name}.mp4"
            if video.exists():
                examples.append(
                    {
                        "sentence": row["SENTENCE"].strip(),
                        "sentence_name": name,
                        "video": video,
                    }
                )
    if not examples:
        raise FileNotFoundError(f"No signer videos found in {clip_dir}")
    return examples


def _tokens(text):
    return re.findall(r"[a-z0-9']+", text.lower())


class TextToSign:
    """Retrieve the How2Sign validation sign for an English sentence."""

    def __init__(self, examples):
        self.examples = examples
        documents = [_tokens(item["sentence"]) for item in examples]
        document_frequency = Counter()
        for tokens in documents:
            document_frequency.update(set(tokens))
        self.idf = {
            token: math.log((len(documents) + 1) / (count + 1)) + 1.0
            for token, count in document_frequency.items()
        }
        self.vectors = [_tfidf(tokens, self.idf) for tokens in documents]

    def generate(self, sentence):
        """Return the closest validation sign and its similarity score."""
        query = _tfidf(_tokens(sentence), self.idf)
        best_index = 0
        best_score = -1.0
        for index, vector in enumerate(self.vectors):
            score = _cosine(query, vector)
            if score > best_score:
                best_score = score
                best_index = index
        chosen = self.examples[best_index]
        return {
            "query": sentence,
            "matched_sentence": chosen["sentence"],
            "sentence_name": chosen["sentence_name"],
            "video": chosen["video"],
            "score": best_score,
        }

    def write(self, sentence, output_path):
        """Copy the chosen signer video to the output path."""
        result = self.generate(sentence)
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(result["video"], destination)
        result["output"] = destination
        return result


def _tfidf(tokens, idf):
    counts = Counter(tokens)
    total = max(1, sum(counts.values()))
    return {token: (count / total) * idf.get(token, 0.0) for token, count in counts.items()}


def _cosine(left, right):
    if not left or not right:
        return 0.0
    shared = set(left) & set(right)
    dot = sum(left[token] * right[token] for token in shared)
    left_norm = math.sqrt(sum(value * value for value in left.values()))
    right_norm = math.sqrt(sum(value * value for value in right.values()))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return dot / (left_norm * right_norm)


def build():
    return TextToSign(load_examples())
