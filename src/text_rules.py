"""Grammar-constrained English to ASL gloss rules.

Only the approved sentence templates produce a gloss. Anything outside that
grammar returns None so the notebook can reject it before training.
"""

import re
import string

PLACES = (
    "library", "bathroom", "classroom", "office", "cafeteria",
    "gym", "lab", "dorm", "bookstore", "clinic",
    "parking", "elevator", "auditorium", "hallway", "desk",
)
NEED_ITEMS = (
    "water", "help", "paper", "pen", "book", "time", "food", "coffee",
    "rest", "directions", "charger", "key", "laptop", "notebook",
    "chair", "bag", "phone", "password", "receipt", "map",
    "ticket", "form", "id", "jacket", "umbrella", "medicine",
    "towel", "soap", "snack", "drink", "marker", "eraser",
)
DUE_NOUNS = (
    "assignment", "homework", "paper", "project",
    "quiz", "exam", "essay", "report",
)
DAYS = (
    "monday", "tuesday", "wednesday", "thursday",
    "friday", "saturday", "sunday",
)
CANNOT_VERBS = (
    "hear", "see", "speak", "come", "stay", "wait", "find", "open",
    "read", "write", "sign", "understand", "attend", "finish",
    "start", "remember", "forget", "pay", "drive", "walk",
    "talk", "listen", "focus", "reply",
)
ATTRIBUTE_NOUNS = (
    "class", "meeting", "test", "lecture", "course", "workshop",
    "seminar", "tutorial", "lesson", "session", "presentation", "review",
)
ATTRIBUTE_ADJECTIVES = (
    "important", "required", "optional", "closed", "open", "full",
    "cancelled", "moved", "online", "recorded", "long", "short",
    "hard", "easy", "new", "old",
)

_WHERE = re.compile(r"^where is the ([a-z]+)$")
_REPEAT = re.compile(r"^can you repeat that$")
_NEED = re.compile(r"^i need ([a-z]+)$")
_DUE = re.compile(r"^the ([a-z]+) is due ([a-z]+)$")
_CANNOT = re.compile(r"^i cannot ([a-z]+)$")
_ATTRIBUTE = re.compile(r"^the ([a-z]+) is ([a-z]+)$")


def normalize_text(text):
    """Lowercase the sentence and drop punctuation."""
    cleaned = text.lower().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\s+", " ", cleaned).strip()


def gloss_to_text(gloss):
    """Join gloss tokens into one display string."""
    if gloss is None:
        return ""
    if isinstance(gloss, str):
        return gloss
    return " ".join(gloss)


def rule_based_gloss(sentence):
    """Map one approved English sentence to ASL gloss tokens.

    Returns None when the sentence is outside the controlled grammar.
    """
    text = normalize_text(sentence)

    match = _WHERE.match(text)
    if match and match.group(1) in PLACES:
        return [match.group(1).upper(), "WHERE"]

    if _REPEAT.match(text):
        return ["YOU", "REPEAT", "PLEASE"]

    match = _NEED.match(text)
    if match and match.group(1) in NEED_ITEMS:
        return ["I", "NEED", match.group(1).upper()]

    match = _DUE.match(text)
    if match and match.group(1) in DUE_NOUNS and match.group(2) in DAYS:
        return [match.group(1).upper(), match.group(2).upper(), "DUE"]

    match = _CANNOT.match(text)
    if match and match.group(1) in CANNOT_VERBS:
        return ["I", match.group(1).upper(), "NOT"]

    match = _ATTRIBUTE.match(text)
    if match and match.group(1) in ATTRIBUTE_NOUNS and match.group(2) in ATTRIBUTE_ADJECTIVES:
        return [match.group(1).upper(), match.group(2).upper()]

    return None
