"""Build controlled English-to-gloss training pairs (canonical + paraphrases)."""

import csv
from pathlib import Path

from src.text_rules import (
    ATTRIBUTE_ADJECTIVES,
    ATTRIBUTE_NOUNS,
    CANNOT_VERBS,
    DAYS,
    DUE_NOUNS,
    NEED_ITEMS,
    PLACES,
    rule_based_gloss,
)


def all_pairs():
    """Yield each approved sentence, its gloss, and its template name."""
    for place in PLACES:
        for text in (
            f"Where is the {place}?",
            f"Where's the {place}?",
            f"Where is {place}?",
        ):
            yield _pair(text, "where_place")

    for text in (
        "Can you repeat that?",
        "Please repeat that.",
        "Could you repeat that?",
        "Can you say that again?",
        "Please say that again.",
    ):
        yield _pair(text, "repeat")

    for item in NEED_ITEMS:
        texts = [
            f"I need {item}.",
            f"I need a {item}.",
            f"I need some {item}.",
            f"I need the {item}.",
        ]
        if item[0] in "aeiou":
            texts.append(f"I need an {item}.")
        for text in texts:
            yield _pair(text, "need")

    for noun in DUE_NOUNS:
        for day in DAYS:
            for text in (
                f"The {noun} is due {day.capitalize()}.",
                f"{noun.capitalize()} is due {day.capitalize()}.",
            ):
                yield _pair(text, "due")

    for verb in CANNOT_VERBS:
        for text in (
            f"I cannot {verb}.",
            f"I can't {verb}.",
            f"I can not {verb}.",
        ):
            yield _pair(text, "cannot")

    for noun in ATTRIBUTE_NOUNS:
        for adjective in ATTRIBUTE_ADJECTIVES:
            for text in (
                f"The {noun} is {adjective}.",
                f"{noun.capitalize()} is {adjective}.",
            ):
                yield _pair(text, "attribute")


def write_pairs(path):
    """Write the controlled pairs to CSV and return the row count."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Deduplicate identical text rows while keeping first template tag.
    seen = {}
    for row in all_pairs():
        seen.setdefault(row["text"], row)
    rows = list(seen.values())
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["text", "gloss", "template"])
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def _pair(text, template):
    gloss = rule_based_gloss(text)
    if gloss is None:
        raise ValueError(f"Template sentence is outside the grammar: {text}")
    return {"text": text, "gloss": " ".join(gloss), "template": template}
