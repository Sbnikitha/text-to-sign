"""Build the 320 controlled English-to-gloss training pairs."""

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
        text = f"Where is the {place}?"
        yield _pair(text, "where_place")

    yield _pair("Can you repeat that?", "repeat")

    for item in NEED_ITEMS:
        text = f"I need {item}."
        yield _pair(text, "need")

    for noun in DUE_NOUNS:
        for day in DAYS:
            text = f"The {noun} is due {day.capitalize()}."
            yield _pair(text, "due")

    for verb in CANNOT_VERBS:
        text = f"I cannot {verb}."
        yield _pair(text, "cannot")

    for noun in ATTRIBUTE_NOUNS:
        for adjective in ATTRIBUTE_ADJECTIVES:
            text = f"The {noun} is {adjective}."
            yield _pair(text, "attribute")


def write_pairs(path):
    """Write the controlled pairs to CSV and return the row count."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    rows = list(all_pairs())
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
